//! A program as work in order: `main`, and what each turn of its loops does, with every call written out.
//!
//! On a device that runs Rime's kernels, composites Rime knows and plain matrix products stay whole and become
//! kernels, and the rest is their definition. Loops and branches are frames of their own there. Where operations are
//! computed by their definition, they stay as they are.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use rime_xla::loops::Loops;

use crate::Error;
use crate::kernel::{Found, Kernel};
use crate::number::{Element, Number};
use crate::program::{Binary, Compare, Composite, Literal, Node, Op, Program, Shape, Value};

/// Work in order, done once or in each turn of a loop.
#[derive(Clone, Debug, Default)]
pub(crate) struct Frame {
    /// What it starts from, which whoever runs it has.
    pub(crate) args: Vec<Value>,
    pub(crate) work: Vec<Work>,
    pub(crate) results: Vec<Value>,
}

#[derive(Clone, Debug)]
pub(crate) struct Work {
    pub(crate) reads: Vec<Value>,
    pub(crate) writes: Vec<Value>,
    pub(crate) doing: Doing,
}

#[derive(Clone, Debug)]
pub(crate) enum Doing {
    /// One operation. It reads its operands, then what its bodies know as its captures.
    Node(Node),
    Kernel(Arc<Kernel>),
    Loops(Box<Loops>),
    /// Turns that each make of the state, which is what it writes, the next. It reads what the state starts as, then
    /// what its frames use of the values around them.
    Loop { turns: Turns, body: Frame },
    /// The frame of each flag that is not zero, which are among what it reads, as is what the frames use of the values
    /// around them. Each has the results, then what its flag is to be after it.
    Choose { flags: Vec<Value>, frames: Vec<Frame> },
}

#[derive(Clone, Debug)]
pub(crate) enum Turns {
    Count(u32),
    /// As long as the one result of this frame, a `U32` that it computes of the state, is not zero.
    While(Frame),
}

impl Work {
    /// Each of what it writes that takes the memory of something it reads.
    pub(crate) fn updates(&self) -> Vec<(usize, usize)> {
        match &self.doing {
            Doing::Kernel(kernel) => kernel.updates.clone(),
            Doing::Loops(loops) => loops.in_place.clone(),
            Doing::Loop { .. } => (0..self.writes.len()).map(|nth| (nth, nth)).collect(),
            Doing::Node(_) | Doing::Choose { .. } => Vec::new(),
        }
    }

    fn constant(&self) -> Option<&Literal> {
        match &self.doing {
            Doing::Node(Node { op: Op::Constant(literal), .. }) => Some(literal),
            _ => None,
        }
    }
}

/// `program`'s `main` for `device`, or by the definition of each operation where there is none. What no kernel could
/// be found for, and why, is added to `without`.
pub(crate) fn frames(
    program: &mut Program,
    device: Option<&rime_xla::wire::DeviceTarget>,
    without: &mut BTreeSet<String>,
) -> Result<Frame, Error> {
    let main = program.functions[program.main].body;
    let mut writer = Writer { program, device, without, same: HashMap::new(), fixed: HashMap::new() };
    writer.frame(main, None)
}

struct Writer<'p> {
    program: &'p mut Program,
    device: Option<&'p rime_xla::wire::DeviceTarget>,
    without: &'p mut BTreeSet<String>,
    /// Values that are others by another name: what a call returns.
    same: HashMap<Value, Value>,
    /// Integers that are the same in every run.
    fixed: HashMap<Value, i128>,
}

/// Operations of one function still to be written out, with what its values are called outside.
struct Open {
    nodes: std::vec::IntoIter<Node>,
    names: HashMap<Value, Value>,
    /// The function's results, and the values they become.
    results: Vec<(Value, Value)>,
}

impl Writer<'_> {
    /// A value like `value` and apart from it.
    fn another(&mut self, value: Value) -> Value {
        self.value(self.program.values[value].clone())
    }

    fn value(&mut self, shape: Shape) -> Value {
        self.program.values.push(shape);
        self.program.values.len() - 1
    }

    /// Writes out body `of`: `main`'s, or one of an operation's, where `names` has what it uses of the values around
    /// it. That may happen to one body many times, so all its values are new ones then.
    fn frame(&mut self, of: usize, names: Option<HashMap<Value, Value>>) -> Result<Frame, Error> {
        let body = self.program.bodies[of].clone();
        let main = names.is_none();
        let mut names = names.unwrap_or_default();
        let mut args = body.args;
        for arg in args.iter_mut().filter(|_| !main) {
            let new = self.another(*arg);
            names.insert(*arg, new);
            *arg = new;
        }
        let mut open = vec![Open { nodes: body.nodes.into_iter(), names, results: Vec::new() }];
        let mut work = Vec::new();
        let results = loop {
            let deepest = open.len() == 1;
            let Some(around) = open.last_mut() else {
                return Err(Error::internal("a body has no operations"));
            };
            let same = &self.same;
            let outside = |names: &HashMap<Value, Value>, value: &Value| {
                let named = names.get(value).copied().unwrap_or(*value);
                same.get(&named).copied().unwrap_or(named)
            };
            let Some(mut node) = around.nodes.next() else {
                if deepest {
                    break body.results.iter().map(|value| outside(&around.names, value)).collect();
                }
                let results: Vec<(Value, Value)> = std::mem::take(&mut around.results);
                let results: Vec<_> =
                    results.into_iter().map(|(inside, to)| (to, outside(&around.names, &inside))).collect();
                self.same.extend(results);
                open.pop();
                continue;
            };
            let captured: Vec<Value> = node.captures.iter().map(|value| outside(&around.names, value)).collect();
            node.operands = node.operands.iter().map(|value| outside(&around.names, value)).collect();
            for value in node.results.iter_mut().filter(|_| !(main && deepest)) {
                self.program.values.push(self.program.values[*value].clone());
                let new = self.program.values.len() - 1;
                around.names.insert(*value, new);
                *value = new;
            }
            if let Some(device) = self.device {
                match Kernel::for_node(self.program, &node, device)? {
                    Found::Kernel(kernel) => {
                        let Node { operands: reads, results: writes, .. } = node;
                        work.push(Work { reads, writes, doing: Doing::Kernel(Arc::from(kernel)) });
                        continue;
                    }
                    // Its definition may do without, and is what is refused where it does not.
                    Found::Nothing(why) => self.without.extend(why),
                }
            }
            match node.op {
                Op::Call { function } | Op::Composite(Composite { function, .. }) => {
                    let body = self.program.body_of(function).clone();
                    let names = body.args.iter().copied().zip(node.operands).collect();
                    let results = body.results.into_iter().zip(node.results).collect();
                    open.push(Open { nodes: body.nodes.into_iter(), names, results });
                }
                Op::Same => self.same.extend(node.results.into_iter().zip(node.operands)),
                Op::While { condition, body } if self.device.is_some() => {
                    let around: HashMap<Value, Value> = node.captures.iter().copied().zip(captured.clone()).collect();
                    let condition = self.frame(condition, Some(around.clone()))?;
                    let body = self.frame(body, Some(around))?;
                    let turns = self.turns(condition, &body, &node.operands);
                    if matches!(turns, Turns::Count(0)) {
                        self.same.extend(node.results.into_iter().zip(node.operands));
                        continue;
                    }
                    let reads = [node.operands, captured].concat();
                    work.push(Work { reads, writes: node.results, doing: Doing::Loop { turns, body } });
                }
                Op::Case { bodies } if self.device.is_some() => {
                    let around: HashMap<Value, Value> = node.captures.iter().copied().zip(captured.clone()).collect();
                    let (flags, mut decide) = self.flags(node.operands[0], bodies.len());
                    work.append(&mut decide);
                    let mut frames = Vec::with_capacity(bodies.len());
                    for body in bodies {
                        let mut frame = self.frame(body, Some(around.clone()))?;
                        let over = self.constant(Element::U32, 0);
                        frame.results.push(over.writes[0]);
                        frame.work.push(over);
                        frames.push(frame);
                    }
                    let reads = [flags.clone(), captured].concat();
                    work.push(Work { reads, writes: node.results, doing: Doing::Choose { flags, frames } });
                }
                _ => {
                    if let (Op::Constant(literal), [value]) = (&node.op, &node.results[..]) {
                        let shape = &self.program.values[*value];
                        if literal.splat && shape.element.is_integer() {
                            self.fixed.insert(*value, Number::read(shape.element, &literal.bytes).integer(shape.element));
                        }
                    }
                    let (reads, writes) = ([&node.operands[..], &captured].concat(), node.results.clone());
                    work.push(Work { reads, writes, doing: Doing::Node(node) });
                }
            }
        };
        let mut frame = Frame { args, work, results };
        frame.drop_unused();
        Ok(frame)
    }

    /// One operation of new values of these types, all of them scalars.
    fn scalar(&mut self, op: Op, reads: &[Value], element: Element) -> Work {
        let result = self.value(Shape { element, dims: Vec::new() });
        let node = Node { op, operands: reads.to_vec(), results: vec![result], captures: Vec::new() };
        Work { reads: reads.to_vec(), writes: vec![result], doing: Doing::Node(node) }
    }

    fn constant(&mut self, element: Element, val: i64) -> Work {
        let mut bytes = vec![0; element.bytes()];
        Number::Int(val).write(element, &mut bytes);
        self.scalar(Op::Constant(Literal { bytes, splat: true }), &[], element)
    }

    /// A flag for each of `count` branches, of which the one that `index` names is 1 and the others 0, and the work
    /// that computes them.
    fn flags(&mut self, index: Value, count: usize) -> (Vec<Value>, Vec<Work>) {
        let mut work = vec![self.scalar(Op::Convert, &[index], Element::S32)];
        let index = work[0].writes[0];
        let mut compare = |writer: &mut Self, op: Compare, to: usize| {
            let to = writer.constant(Element::S32, to as i64);
            let is = writer.scalar(Op::Compare(op), &[index, to.writes[0]], Element::Pred);
            let found = is.writes[0];
            work.extend([to, is]);
            found
        };
        let last = count - 1;
        let mut chosen: Vec<Value> = (0..last).map(|nth| compare(self, Compare::Eq, nth)).collect();
        // The last is for all that the others are not for.
        let (below, above) = (compare(self, Compare::Lt, 0), compare(self, Compare::Ge, last));
        let either = self.scalar(Op::Binary(Binary::Or), &[below, above], Element::Pred);
        chosen.push(either.writes[0]);
        work.push(either);
        let flags: Vec<Work> = chosen.iter().map(|pred| self.scalar(Op::Convert, &[*pred], Element::U32)).collect();
        let found = flags.iter().map(|flag| flag.writes[0]).collect();
        work.extend(flags);
        (found, work)
    }

    /// How long a loop goes on whose state starts as `inits`.
    fn turns(&mut self, mut condition: Frame, body: &Frame, inits: &[Value]) -> Turns {
        if let Some(count) = self.count(&condition, body, inits) {
            return Turns::Count(count);
        }
        let flag = self.scalar(Op::Convert, &condition.results, Element::U32);
        condition.results.clone_from(&flag.writes);
        condition.work.push(flag);
        Turns::While(condition)
    }

    /// The turns of a loop that counts up to a limit, where both ends and the step are known.
    fn count(&self, condition: &Frame, body: &Frame, inits: &[Value]) -> Option<u32> {
        let made = |frame: &Frame, value: Value| {
            let work = frame.work.iter().find(|work| work.writes.contains(&value))?;
            if let Doing::Node(node) = &work.doing { Some(node.clone()) } else { None }
        };
        // A part of the state is known if it starts so and stays as it is.
        let known = |frame: &Frame, value: Value| {
            let kept = |nth: usize| body.results[nth] == body.args[nth];
            let start = frame.args.iter().position(|arg| *arg == value).filter(|nth| kept(*nth)).map(|nth| inits[nth]);
            self.fixed.get(&start.unwrap_or(value)).copied()
        };
        let test = made(condition, *condition.results.first()?)?;
        let (Op::Compare(Compare::Lt), [counter, limit]) = (&test.op, &test.operands[..]) else {
            return None;
        };
        let nth = condition.args.iter().position(|arg| arg == counter)?;
        let (first, limit) = (*self.fixed.get(&inits[nth])?, known(condition, *limit)?);
        let next = made(body, body.results[nth])?;
        let step = match (&next.op, &next.operands[..]) {
            (Op::Binary(Binary::Add), [counter, step]) if *counter == body.args[nth] => known(body, *step)?,
            (Op::Binary(Binary::Add), [step, counter]) if *counter == body.args[nth] => known(body, *step)?,
            _ => return None,
        };
        if first >= limit {
            return Some(0);
        }
        // The last count is to be one that the type has, or it would start over.
        let count = if step > 0 { (limit - first + step - 1) / step } else { return None };
        let most = self.program.values[inits[nth]].element.most()?;
        (first + count * step <= most).then_some(u32::try_from(count).ok()).flatten()
    }
}

impl Frame {
    /// Drops the work whose results nothing needs.
    fn drop_unused(&mut self) {
        let mut needed: BTreeSet<Value> = self.results.iter().copied().collect();
        let mut kept: Vec<Work> = Vec::with_capacity(self.work.len());
        for work in std::mem::take(&mut self.work).into_iter().rev() {
            if work.writes.iter().any(|value| needed.contains(value)) {
                needed.extend(&work.reads);
                kept.push(work);
            }
        }
        kept.reverse();
        self.work = kept;
    }

    /// The values it has that are the same in every run.
    pub(crate) fn constants(&self) -> impl Iterator<Item = (Value, &Literal)> {
        self.work.iter().filter_map(|work| Some((*work.writes.first()?, work.constant()?)))
    }
}

/// An operation and its shapes, for whoever has to do without it.
pub(crate) fn name_of(program: &Program, node: &Node) -> String {
    let shapes = |values: &[Value]| -> String {
        let shown = values.iter().map(|value| {
            let Shape { element, dims } = &program.values[*value];
            let dims: String = dims.iter().map(|size| format!("{size}x")).collect();
            format!("{dims}{element}")
        });
        shown.collect::<Vec<_>>().join(", ")
    };
    let op = format!("{:?}", node.op);
    let op = op.split([' ', '{', '(']).next().unwrap_or_default().to_lowercase();
    let op = match &node.op {
        Op::Unary(op) => format!("{op:?}").to_lowercase(),
        Op::Binary(op) => format!("{op:?}").to_lowercase(),
        _ => op,
    };
    format!("{op} of ({}) into ({})", shapes(&node.operands), shapes(&node.results))
}
