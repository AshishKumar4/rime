//! A program as one function, in which every value is computed in one place.
//!
//! Calls are written out, each time with values of its own. What a loop hands from turn to turn as it was is no state
//! of it but a value from around it. Composites keep their definitions, each its own.

use std::collections::{HashMap, HashSet};

use crate::Error;
use crate::number::{Class, Element, Number};
use crate::program::{Binary, Body, Compare, Composite, Function, Literal, Node, Op, Program, Shape, Unary, Value};

/// `program` in that form.
pub(crate) fn flat(program: &Program) -> Result<Program, Error> {
    let main = program.main();
    let mut to = program.empty_like();
    let from_ordered = crate::simplify::order_dependent_values(program);
    let mut writer = Writer {
        from: program,
        to: &mut to,
        names: HashMap::new(),
        within: false,
        bodies: Vec::new(),
        from_ordered,
        order_dependent: HashSet::new(),
    };
    // The function comes first, and its body once it is written.
    writer.to.functions.push(Function { body: 0, ..main.clone() });
    let body = writer.body(main.body);
    writer.to.functions[0].body = body;
    to.checked()
}

/// Nodes written again: what each value is called now, and each body that their operations have with its copy.
pub(crate) struct Copied {
    pub(crate) nodes: Vec<Node>,
    pub(crate) names: HashMap<Value, Value>,
    pub(crate) bodies: Vec<(usize, usize)>,
}

/// `nodes` of `from` written again into `to`, which is `from` with more in it, each value of them a new one: those that
/// `names` has are called so, and the others that they use from around them are themselves.
pub(crate) fn copy(from: &Program, to: &mut Program, nodes: &[Node], names: HashMap<Value, Value>) -> Copied {
    let from_ordered = crate::simplify::order_dependent_values(from);
    let mut order_dependent = crate::simplify::order_dependent_values(to);
    for (&old, &mapped) in &names {
        if from_ordered.contains(&old) {
            order_dependent.insert(mapped);
        }
    }
    let mut writer = Writer { from, to, names, within: true, bodies: Vec::new(), from_ordered, order_dependent };
    let mut copied = Vec::with_capacity(nodes.len());
    writer.write(nodes, &mut copied);
    Copied { nodes: copied, names: writer.names, bodies: writer.bodies }
}

struct Writer<'p> {
    from: &'p Program,
    to: &'p mut Program,
    /// What the values of the program as it was are called now. Those of a function are others for each call.
    names: HashMap<Value, Value>,
    /// Whether `to` is `from` with more in it, so that a value with no other name is itself.
    within: bool,
    /// Each body written so far, with the body it was written of.
    bodies: Vec<(usize, usize)>,
    /// Values in `from` carrying a non-pure ordering dependency across all bodies and captures.
    from_ordered: HashSet<Value>,
    /// Output values in `to` that carry a non-pure ordering dependency (e.g. `Barrier`), so
    /// whole-slice `Gather` projection never drops an order-dependent `starts` edge.
    order_dependent: HashSet<Value>,
}

impl Writer<'_> {
    fn define(&mut self, value: Value) -> Value {
        self.to.values.push(self.from.values[value].clone());
        let new = self.to.values.len() - 1;
        self.names.insert(value, new);
        if self.from_ordered.contains(&value) {
            self.order_dependent.insert(new);
        }
        if let Some(origin) = self.from.origins.get(&value) {
            self.to.origins.insert(new, origin.clone());
        }
        new
    }

    fn named(&self, values: &[Value]) -> Vec<Value> {
        let name = |value: &Value| match self.names.get(value) {
            Some(name) => *name,
            None if self.within => *value,
            None => panic!("value {value} is used before it is defined"),
        };
        values.iter().map(name).collect()
    }

    /// Writes body `of` with values of its own, and says which it is.
    fn body(&mut self, of: usize) -> usize {
        let args = self.from.bodies[of].args.iter().map(|arg| self.define(*arg)).collect();
        let mut nodes = Vec::with_capacity(self.from.bodies[of].nodes.len());
        self.nodes(of, &mut nodes);
        let results = self.named(&self.from.bodies[of].results);
        self.to.bodies.push(Body { args, nodes, results });
        let new = self.to.bodies.len() - 1;
        self.bodies.push((of, new));
        new
    }

    /// Adds the operations of body `of`, whose arguments have names, to `nodes`.
    fn nodes(&mut self, of: usize, nodes: &mut Vec<Node>) {
        let from = self.from;
        self.write(&from.bodies[of].nodes, nodes);
    }

    /// Adds `these`, whose operands have names, to `nodes`.
    fn write(&mut self, these: &[Node], nodes: &mut Vec<Node>) {
        let from = self.from;
        for node in these {
            let mut operands = self.named(&node.operands);
            if matches!(node.op, Op::Same) || matches!(&node.op, Op::Exchange(what) if what.identity()) {
                self.names.extend(node.results.iter().copied().zip(operands));
                continue;
            }
            let op = match &node.op {
                Op::Unary(part @ (Unary::Real | Unary::Imag))
                    if from.values[node.operands[0]].element.class() == Class::Float =>
                {
                    if *part == Unary::Real {
                        self.names.insert(node.results[0], operands[0]);
                        continue;
                    }
                    operands.clear();
                    splat(from.values[node.results[0]].element, 0)
                }
                Op::Call { function } => {
                    let body = &from.bodies[from.functions[*function].body];
                    self.names.extend(body.args.iter().copied().zip(operands));
                    self.nodes(from.functions[*function].body, nodes);
                    let results = self.named(&body.results);
                    self.names.extend(node.results.iter().copied().zip(results));
                    continue;
                }
                Op::Gather(gather) if !self.order_dependent.contains(&operands[1]) => {
                    let (source, target) = (&from.values[node.operands[0]], &from.values[node.results[0]]);
                    if let Some(dims) = crate::simplify::projection(gather, source, target) {
                        let (op, operand) =
                            crate::simplify::project_gather(&mut self.to.values, operands[0], &target.dims, dims, nodes);
                        operands = vec![operand];
                        op
                    } else { node.op.clone() }
                }
                Op::Composite(composite) => {
                    let function = &from.functions[composite.function];
                    let body = self.body(function.body);
                    self.to.functions.push(Function { body, ..function.clone() });
                    Op::Composite(Composite { function: self.to.functions.len() - 1, ..composite.clone() })
                }
                Op::While { condition, body } => {
                    let (condition, body) = (self.body(*condition), self.body(*body));
                    self.turns([condition, body], operands, &node.results, nodes);
                    continue;
                }
                Op::Case { bodies } => Op::Case { bodies: bodies.iter().map(|body| self.body(*body)).collect() },
                Op::Reduce { dims, body } => Op::Reduce { dims: dims.clone(), body: self.body(*body) },
                Op::Sort { dim, body } => Op::Sort { dim: *dim, body: self.body(*body) },
                Op::Manual { body, inputs, outputs, manual } => {
                    let (inputs, outputs, manual) = (inputs.clone(), outputs.clone(), manual.clone());
                    Op::Manual { body: self.body(*body), inputs, outputs, manual }
                }
                op => op.clone(),
            };
            let results = node.results.iter().map(|value| self.define(*value)).collect();
            let pushed = Node { op, operands, results, captures: Vec::new() };
            crate::simplify::mark_order_dependent(&pushed, &mut self.order_dependent);
            nodes.push(pushed);
        }
    }

    /// Adds a loop of `bodies`, its condition and its turn, to `nodes`, without the state that every turn leaves as it is.
    fn turns(&mut self, bodies: [usize; 2], inits: Vec<Value>, results: &[Value], nodes: &mut Vec<Node>) {
        let [condition, body] = bodies;
        let turn = &self.to.bodies[body];
        let kept: Vec<bool> = turn.args.iter().zip(&turn.results).map(|(arg, result)| arg == result).collect();
        let mut same = HashMap::new();
        for of in bodies {
            let args = self.to.bodies[of].args.iter().zip(&inits).zip(&kept);
            same.extend(args.filter(|(_, kept)| **kept).map(|((arg, init), _)| (*arg, *init)));
            let mut changes = kept.iter().map(|kept| !kept);
            self.to.bodies[of].args.retain(|_| changes.next().unwrap_or(true));
        }
        let mut changes = kept.iter().map(|kept| !kept);
        self.to.bodies[body].results.retain(|_| changes.next().unwrap_or(true));
        if !same.is_empty() {
            rename(self.to, &bodies, &same);
        }
        let mut state = Vec::new();
        let mut ends = Vec::new();
        for ((init, result), kept) in inits.into_iter().zip(results).zip(kept) {
            if kept {
                self.names.insert(*result, init);
            } else {
                state.push(init);
                ends.push(self.define(*result));
            }
        }
        let pushed = Node { op: Op::While { condition, body }, operands: state, results: ends, captures: Vec::new() };
        crate::simplify::mark_order_dependent(&pushed, &mut self.order_dependent);
        nodes.push(pushed);
    }
}

/// Has everything in `bodies`, and in the bodies within them, use the values that `same` has in place of others.
pub(crate) fn rename(program: &mut Program, bodies: &[usize], same: &HashMap<Value, Value>) {
    let is = |value: &mut Value| {
        while let Some(other) = same.get(value) {
            *value = *other;
        }
    };
    let mut open = bodies.to_vec();
    while let Some(body) = open.pop() {
        let body = &mut program.bodies[body];
        body.results.iter_mut().for_each(is);
        for node in &mut body.nodes {
            node.operands.iter_mut().chain(&mut node.captures).for_each(is);
            // A function uses nothing from around it.
            open.extend(node.op.bodies());
        }
    }
}

/// Bind a composite's definition or a single iteration to the node that calls it.
pub(crate) fn definition(node: &Node, body: &Body) -> (Vec<Node>, HashMap<Value, Value>) {
    // Its results are called what they are inside, and its arguments what they are outside.
    let results = node.results.iter().copied().zip(body.results.iter().copied());
    (body.nodes.clone(), body.args.iter().copied().zip(node.operands.iter().copied()).chain(results).collect())
}

/// The integers of `program`, which is flat, that are the same in every run.
pub(crate) fn constants(program: &Program) -> HashMap<Value, i128> {
    let nodes = program.bodies.iter().flat_map(|body| &body.nodes);
    let constant = nodes.filter_map(|node| match (&node.op, &node.results[..]) {
        (Op::Constant(literal), [value]) if literal.splat && program.values[*value].element.is_integer() => {
            let element = program.values[*value].element;
            Some((*value, Number::read(element, &literal.bytes).integer(element)))
        }
        _ => None,
    });
    constant.collect()
}

/// The values that `turn` computes of nothing but its count, its argument `counter`, and what is around it.
pub(crate) fn steady(turn: &Body, counter: usize) -> Vec<Value> {
    let inside: HashSet<Value> = turn.args.iter().chain(turn.nodes.iter().flat_map(|node| &node.results)).copied().collect();
    let mut steady = HashSet::from([turn.args[counter]]);
    let mut found = Vec::new();
    for node in &turn.nodes {
        if !matches!(node.op, Op::Barrier | Op::After | Op::Send { .. } | Op::Recv { .. })
            && node.operands.iter().chain(&node.captures).all(|of| !inside.contains(of) || steady.contains(of))
        {
            steady.extend(&node.results);
            found.extend(&node.results);
        }
    }
    found
}

/// Of the values of `turn` that depend on nothing that changes from turn to turn but the count ([`steady`]), those that
/// depend on the count, its argument `counter` among them: what depends on nothing at all is the same in every turn.
pub(crate) fn counted_on(turn: &Body, counter: usize) -> HashSet<Value> {
    let steady: HashSet<Value> = steady(turn, counter).into_iter().collect();
    let mut counted_on = HashSet::from([turn.args[counter]]);
    for node in turn.nodes.iter().filter(|node| node.results.iter().all(|at| steady.contains(at))) {
        if node.operands.iter().chain(&node.captures).any(|of| counted_on.contains(of)) {
            counted_on.extend(&node.results);
        }
    }
    counted_on
}

/// A new value of `program` of `shape`.
pub(crate) fn value(program: &mut Program, shape: Shape) -> Value {
    program.values.push(shape);
    program.values.len() - 1
}

fn splat(element: Element, val: i64) -> Op {
    let mut bytes = vec![0; element.bytes()];
    Number::Int(val).write(element, &mut bytes);
    Op::Constant(Literal { bytes, splat: true })
}

/// A scalar of the type of `like` that is `val`, and the node that makes it.
pub(crate) fn constant(program: &mut Program, like: Value, val: i128) -> (Value, Node) {
    let element = program.values[like].element;
    let at = value(program, Shape { element, dims: Vec::new() });
    (at, Node { op: splat(element, val as i64), results: vec![at], ..Node::default() })
}

/// The turns of a loop that counts to a limit, where both ends and the step are known: `inits` is what its state
/// starts as, and `fixed` are the integers that are known.
pub(crate) fn turns(
    program: &Program,
    bodies: (usize, usize),
    inits: &[Value],
    fixed: &HashMap<Value, i128>,
) -> Option<u32> {
    counted(program, bodies, inits, fixed).map(|counted| counted.turns)
}

/// How a loop counts: the place of its counter in its state, what that starts as, what each turn adds, and how many turns
/// there are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Counted {
    pub(crate) nth: usize,
    pub(crate) first: i128,
    pub(crate) step: i128,
    pub(crate) turns: u32,
}

/// Constant displacement of a loop-carried integer on every turn.
/// An index used in the body need not be the loop's condition counter.
pub(crate) fn induction(body: &Body, nth: usize, fixed: &HashMap<Value, i128>) -> Option<i128> {
    let next = body.nodes.iter().find(|node| node.results.contains(&body.results[nth]))?;
    match (&next.op, &next.operands[..]) {
        (Op::Binary(Binary::Add), [counter, step]) if *counter == body.args[nth] => fixed.get(step).copied(),
        (Op::Binary(Binary::Add), [step, counter]) if *counter == body.args[nth] => fixed.get(step).copied(),
        (Op::Binary(Binary::Subtract), [counter, step]) if *counter == body.args[nth] => Some(-*fixed.get(step)?),
        _ => None,
    }
}

/// [`turns`], and how the loop counts them.
pub(crate) fn counted(
    program: &Program,
    (condition, body): (usize, usize),
    inits: &[Value],
    fixed: &HashMap<Value, i128>,
) -> Option<Counted> {
    if crate::frames::transfers_in(program, &[condition]) {
        return None;
    }
    let (condition, body) = (&program.bodies[condition], &program.bodies[body]);
    let value = condition.results.first()?;
    let test = condition.nodes.iter().find(|node| node.results.contains(value))?;
    let (Op::Compare(direction), [a, b]) = (&test.op, &test.operands[..]) else {
        return None;
    };
    let (counter, limit) = if fixed.contains_key(b) { (a, b) } else { (b, a) };
    let nth = condition.args.iter().position(|arg| arg == counter)?;
    let ascending = matches!(direction, Compare::Lt | Compare::Le) == (counter == a);
    let (first, limit) = (*fixed.get(&inits[nth])?, *fixed.get(limit)?);
    let step = induction(body, nth, fixed)?;
    let count = match direction {
        Compare::Eq if first != limit => 0,
        Compare::Eq if step != 0 => 1,
        Compare::Eq => return None,
        Compare::Ne if first == limit => 0,
        Compare::Ne if step != 0 && (limit - first) % step == 0 => (limit - first) / step,
        Compare::Ne => return None,
        Compare::Lt | Compare::Le | Compare::Gt | Compare::Ge => {
            let inclusive = i128::from(matches!(direction, Compare::Le | Compare::Ge));
            let distance = if ascending { limit - first } else { first - limit } + inclusive;
            let stride = if ascending { step } else { -step };
            if distance <= 0 { 0 } else if stride > 0 { (distance + stride - 1) / stride } else { return None }
        }
    };
    let turns = u32::try_from(count).ok()?;
    // A wrapping induction variable can cross the bound without stopping.
    let ty = program.values[inits[nth]].element;
    if !ty.represents(first + count * step) { return None; }
    Some(Counted { nth, first, step, turns })
}
