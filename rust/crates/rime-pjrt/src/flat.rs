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
    let mut order_dependent = HashSet::new();
    let mut writer = Writer {
        from: Some(program),
        to: &mut to,
        names: HashMap::new(),
        bodies: Vec::new(),
        from_ordered: Some(&from_ordered),
        order_dependent: &mut order_dependent,
        force_no_fusion: false,
        in_scalar_combiner: false,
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

/// Body copied for a single inlined composite call site.
pub(crate) struct Inlined {
    pub(crate) nodes: Vec<Node>,
    pub(crate) results: Vec<(Value, Value)>,
    pub(crate) bodies: Vec<(usize, usize)>,
}

/// Copies nodes within one `Program` without cloning the whole program or re-scanning
/// `order_dependent_values` on every unrolled turn. Unrolled `rime.*` composites keep their
/// shared fallback function; any call site that expands or inlines that fallback (`fusion::Read`,
/// `frames::Writer`) freshens internal values lazily.
pub(crate) struct Copier {
    order_dependent: HashSet<Value>,
}

impl Copier {
    pub(crate) fn new(program: &Program) -> Self {
        Self { order_dependent: crate::simplify::order_dependent_values(program) }
    }

    pub(crate) fn copy(
        &mut self,
        program: &mut Program,
        nodes: &[Node],
        names: HashMap<Value, Value>,
    ) -> Copied {
        self.copy_with(program, nodes, names, false)
    }

    fn copy_with(
        &mut self,
        program: &mut Program,
        nodes: &[Node],
        names: HashMap<Value, Value>,
        force_no_fusion: bool,
    ) -> Copied {
        let mapped_ordered: Vec<Value> = names
            .iter()
            .filter_map(|(&old, &mapped)| self.order_dependent.contains(&old).then_some(mapped))
            .collect();
        self.order_dependent.extend(mapped_ordered);
        let mut writer = Writer {
            from: None,
            to: program,
            names,
            bodies: Vec::new(),
            from_ordered: None,
            order_dependent: &mut self.order_dependent,
            force_no_fusion,
            in_scalar_combiner: false,
        };
        let mut copied = Vec::with_capacity(nodes.len());
        writer.write(nodes, &mut copied);
        Copied { nodes: copied, names: writer.names, bodies: writer.bodies }
    }

    /// Freshens a composite's definition body in-place for a single call site whose `node.operands`
    /// already refer to outer values, returning the freshly numbered nodes, `(outer_result, inner_result)`
    /// bindings, and any `(old_body, new_body)` nested bodies created.
    pub(crate) fn inline_body(
        &mut self,
        program: &mut Program,
        node: &Node,
        function: usize,
        force_no_fusion: bool,
    ) -> Inlined {
        let (src_args, src_nodes, src_results) = {
            let body = program.body_of(function);
            (body.args.clone(), body.nodes.clone(), body.results.clone())
        };
        let names: HashMap<Value, Value> = src_args.into_iter().zip(node.operands.iter().copied()).collect();
        let mut copied = self.copy_with(program, &src_nodes, names, force_no_fusion);
        if !copied.bodies.is_empty() {
            crate::program::populate_captures(&mut program.bodies, &mut copied.nodes, copied.bodies.iter().map(|&(_, id)| id));
        }
        let results = node
            .results
            .iter()
            .copied()
            .zip(src_results.iter().map(|v| copied.names.get(v).copied().unwrap_or(*v)))
            .collect();
        Inlined { nodes: copied.nodes, results, bodies: copied.bodies }
    }
}

struct Writer<'p> {
    /// Source program when writing into a fresh `Program` (`flat`), or `None` when copying
    /// in-place within `to` (`Copier`).
    from: Option<&'p Program>,
    to: &'p mut Program,
    /// What the values of the program as it was are called now. Those of a function are others for each call.
    names: HashMap<Value, Value>,
    /// Each body written so far, with the body it was written of.
    bodies: Vec<(usize, usize)>,
    /// Values in `from` carrying a non-pure ordering dependency when `from` is a distinct `Program`.
    from_ordered: Option<&'p HashSet<Value>>,
    /// Output values in `to` that carry a non-pure ordering dependency (e.g. `Barrier`), so
    /// whole-slice `Gather` projection never drops an order-dependent `starts` edge.
    order_dependent: &'p mut HashSet<Value>,
    /// Marks every newly defined value as `no_fusion` when inlining a `rime_no_fusion = "1"` call/composite.
    force_no_fusion: bool,
    /// True while flattening a scalar `reduce`/`sort` combiner body, allowing trivial empty rank-0
    /// `Op::Constrain` nodes inlined from helper `func.call`s to elide cleanly.
    in_scalar_combiner: bool,
}

impl Writer<'_> {
    fn source(&self) -> &Program {
        self.from.unwrap_or(self.to)
    }

    fn define(&mut self, value: Value) -> Value {
        let shape = self.source().values[value].clone();
        let origin = self.source().origins.get(&value).cloned();
        let dyn_dim0 = self.source().dynamic_dim0.get(&value).cloned();
        let is_no_fusion = self.force_no_fusion || self.source().no_fusion.contains(&value);
        let was_ordered = match self.from_ordered {
            Some(ordered) => ordered.contains(&value),
            None => self.order_dependent.contains(&value),
        };
        self.to.values.push(shape);
        let new = self.to.values.len() - 1;
        self.names.insert(value, new);
        if was_ordered {
            self.order_dependent.insert(new);
        }
        if let Some(origin) = origin {
            self.to.origins.insert(new, origin);
        }
        if let Some(expr) = dyn_dim0 {
            self.to.dynamic_dim0.insert(new, expr);
        }
        if is_no_fusion {
            self.to.no_fusion.insert(new);
        }
        new
    }

    fn named(&self, values: &[Value]) -> Vec<Value> {
        let within = self.from.is_none();
        let name = |value: &Value| match self.names.get(value) {
            Some(name) => *name,
            None if within => *value,
            None => panic!("value {value} is used before it is defined"),
        };
        values.iter().map(name).collect()
    }

    /// Writes body `of` with values of its own, and says which it is.
    fn body(&mut self, of: usize) -> usize {
        let (src_args, src_nodes, src_results) = {
            let body = &self.source().bodies[of];
            (body.args.clone(), body.nodes.clone(), body.results.clone())
        };
        let args = src_args.into_iter().map(|arg| self.define(arg)).collect();
        let mut nodes = Vec::with_capacity(src_nodes.len());
        self.write(&src_nodes, &mut nodes);
        let results = self.named(&src_results);
        self.to.bodies.push(Body { args, nodes, results });
        let new = self.to.bodies.len() - 1;
        self.bodies.push((of, new));
        new
    }

    /// Writes body `of` inside a scalar `reduce`/`sort` combiner context.
    fn scalar_body(&mut self, of: usize) -> usize {
        let prev = std::mem::replace(&mut self.in_scalar_combiner, true);
        let new = self.body(of);
        self.in_scalar_combiner = prev;
        new
    }

    /// Adds `these`, whose operands have names, to `nodes`.
    fn write(&mut self, these: &[Node], nodes: &mut Vec<Node>) {
        for node in these {
            let mut operands = self.named(&node.operands);
            if matches!(node.op, Op::Same)
                || matches!(&node.op, Op::Exchange(what) if what.identity())
                || (self.in_scalar_combiner
                    && matches!(
                        &node.op,
                        Op::Constrain(s)
                            if crate::program::is_trivial_scalar_sharding(&self.source().values[node.results[0]], s)
                    ))
            {
                self.names.extend(node.results.iter().copied().zip(operands));
                continue;
            }
            let op = match &node.op {
                Op::Unary(part @ (Unary::Real | Unary::Imag))
                    if self.source().values[node.operands[0]].element.class() == Class::Float =>
                {
                    if *part == Unary::Real {
                        self.names.insert(node.results[0], operands[0]);
                        continue;
                    }
                    operands.clear();
                    splat(self.source().values[node.results[0]].element, 0)
                }
                Op::Call { function } => {
                    let (src_args, src_nodes, src_results) = {
                        let body = &self.source().bodies[self.source().functions[*function].body];
                        (body.args.clone(), body.nodes.clone(), body.results.clone())
                    };
                    let prev_no_fusion = self.force_no_fusion;
                    self.force_no_fusion |= self.source().is_no_fusion(node);
                    self.names.extend(src_args.into_iter().zip(operands));
                    self.write(&src_nodes, nodes);
                    self.force_no_fusion = prev_no_fusion;
                    let results = self.named(&src_results);
                    self.names.extend(node.results.iter().copied().zip(results));
                    continue;
                }
                Op::Gather(gather) if !self.order_dependent.contains(&operands[1]) => {
                    let (source, target) = (
                        self.source().values[node.operands[0]].clone(),
                        self.source().values[node.results[0]].clone(),
                    );
                    if let Some(dims) = crate::simplify::projection(gather, &source, &target) {
                        let (op, operand) =
                            crate::simplify::project_gather(&mut self.to.values, operands[0], &target.dims, dims, nodes);
                        operands = vec![operand];
                        op
                    } else { node.op.clone() }
                }
                Op::Composite(composite) if self.from.is_none() && composite.name.starts_with("rime.") => {
                    Op::Composite(composite.clone())
                }
                Op::Composite(composite) => {
                    let function = self.source().functions[composite.function].clone();
                    let prev_no_fusion = self.force_no_fusion;
                    self.force_no_fusion |= self.source().is_no_fusion(node);
                    let body = self.body(function.body);
                    self.force_no_fusion = prev_no_fusion;
                    self.to.functions.push(Function { body, ..function });
                    Op::Composite(Composite { function: self.to.functions.len() - 1, ..composite.clone() })
                }
                Op::While { condition, body } => {
                    let (condition, body) = (self.body(*condition), self.body(*body));
                    self.turns([condition, body], operands, &node.results, nodes);
                    continue;
                }
                Op::Case { bodies } => Op::Case { bodies: bodies.iter().map(|body| self.body(*body)).collect() },
                Op::Reduce { dims, body } => Op::Reduce { dims: dims.clone(), body: self.scalar_body(*body) },
                Op::Sort { dim, body } => Op::Sort { dim: *dim, body: self.scalar_body(*body) },
                Op::Manual { body, inputs, outputs, manual } => {
                    let (inputs, outputs, manual) = (inputs.clone(), outputs.clone(), manual.clone());
                    Op::Manual { body: self.body(*body), inputs, outputs, manual }
                }
                op => op.clone(),
            };
            let results = node.results.iter().map(|value| self.define(*value)).collect();
            let pushed = Node { op, operands, results, captures: Vec::new() };
            crate::simplify::mark_order_dependent(&pushed, self.order_dependent);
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
        crate::simplify::mark_order_dependent(&pushed, self.order_dependent);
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

/// Records every splat integer constant in `nodes` into `fixed`.
pub(crate) fn record_constants(program: &Program, nodes: &[Node], fixed: &mut HashMap<Value, i128>) {
    for node in nodes {
        if let (Op::Constant(literal), [value]) = (&node.op, &node.results[..])
            && literal.splat
            && program.values[*value].element.is_integer()
        {
            let element = program.values[*value].element;
            fixed.insert(*value, Number::read(element, &literal.bytes).integer(element));
        }
    }
}

/// The integers of `program`, which is flat, that are the same in every run.
pub(crate) fn constants(program: &Program) -> HashMap<Value, i128> {
    let mut fixed = HashMap::new();
    for body in &program.bodies {
        record_constants(program, &body.nodes, &mut fixed);
    }
    fixed
}

/// The values that `turn` computes of nothing but its count, its argument `counter`, and what is around it.
pub(crate) fn steady(turn: &Body, counter: usize) -> Vec<Value> {
    let inside: HashSet<Value> = turn.args.iter().chain(turn.nodes.iter().flat_map(|node| &node.results)).copied().collect();
    let mut steady = HashSet::from([turn.args[counter]]);
    let mut found = Vec::new();
    for node in &turn.nodes {
        if !matches!(node.op, Op::Barrier | Op::After | Op::Send { .. } | Op::Recv { .. } | Op::CustomCall(_))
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

/// Match a loop whose induction variable runs from zero to a captured
/// runtime extent. Keeping the dimension slot avoids launching a separate
/// comparison and conversion before every turn.
pub(crate) fn extent_turns(
    program: &Program,
    condition: usize,
    body: usize,
    inits: &[Value],
    fixed: &HashMap<Value, i128>,
) -> Option<usize> {
    let test = &program.bodies[condition];
    let [node] = test.nodes.as_slice() else { return None };
    let [a, b] = node.operands[..] else { return None };
    let (counter, limit) = match node.op {
        Op::Compare(Compare::Lt) => (a, b),
        Op::Compare(Compare::Gt) => (b, a),
        _ => return None,
    };
    let nth = test.args.iter().position(|&v| v == counter)?;
    if fixed.get(&inits[nth]) != Some(&0) || induction(&program.bodies[body], nth, fixed) != Some(1) {
        return None;
    }
    program.bodies.iter().flat_map(|body| &body.nodes).find_map(|def| {
        match def.op {
            Op::DynamicDim { slot, .. } if def.results == [limit] => Some(slot),
            _ => None,
        }
    })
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
