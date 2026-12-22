//! A program as work in order: `main`, and what each turn of its loops does, with every call written out.
//!
//! On a device that runs Rime's kernels, composites Rime knows and plain matrix products stay whole and become
//! kernels, and the rest is their definition. Loops and branches are frames of their own there. Where operations are
//! computed by their definition, they stay as they are.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use rime_xla::loops::Loops;

use crate::Error;
use crate::exchange::{Exchange, Kind, reduced_as, together};
use crate::kernel::{Found, Kernel};
use crate::number::{Element, Number};
use crate::program::{Binary, Compare, Composite, Literal, Node, Op, Program, Shape, Value};
use crate::sharding::Split;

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
    /// Each of what it writes is what this device gets of what it reads at that place. All of a tensor is one row of
    /// elements here: parts of or for other devices lie one after the other.
    Exchange(Exchange),
    /// The largest of a condition among devices that go by it and meet where it leads: it has to be the same for all of
    /// them already, but only what comes from an exchange shows them that it is.
    Agreed(Exchange),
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
    /// An operation that has no bodies.
    fn of(node: Node) -> Self {
        Self { reads: node.operands.clone(), writes: node.results.clone(), doing: Doing::Node(node) }
    }

    /// Each of what it writes that takes the memory of something it reads.
    pub(crate) fn updates(&self) -> Vec<(usize, usize)> {
        match &self.doing {
            Doing::Kernel(kernel) => kernel.updates.clone(),
            Doing::Loops(loops) => loops.in_place.clone(),
            Doing::Loop { .. } => (0..self.writes.len()).map(|nth| (nth, nth)).collect(),
            Doing::Node(_) | Doing::Exchange(_) | Doing::Agreed(_) | Doing::Choose { .. } => Vec::new(),
        }
    }

    fn constant(&self) -> Option<Constant> {
        match &self.doing {
            Doing::Node(Node { op: Op::Constant(literal), .. }) => Some(Constant::Literal(literal.clone())),
            Doing::Node(Node { op: Op::PartitionId, .. }) => Some(Constant::Device),
            _ => None,
        }
    }
}

/// What a tensor holds before any step.
#[derive(Clone, Debug)]
pub enum Constant {
    Literal(Literal),
    /// The number of the device, among those that run the program together.
    Device,
}

/// What one device does of a program, and which part it has of each argument and result, where that is not all.
pub(crate) struct Whole {
    pub(crate) main: Frame,
    pub(crate) inputs: Vec<Option<Split>>,
    pub(crate) outputs: Vec<Option<Split>>,
}

/// `program`'s `main` for `device`, or by the definition of each operation where there is none. `without` gets what no
/// kernel could be found for, and why, and `refused` what cannot be done over several devices.
pub(crate) fn frames(
    program: &mut Program,
    device: Option<&rime_xla::wire::DeviceTarget>,
    without: &mut BTreeSet<String>,
    refused: &mut BTreeSet<String>,
) -> Result<Whole, Error> {
    let main = program.main().clone();
    let args = program.bodies[main.body].args.clone();
    let mut writer = Writer {
        inside: program.partitions == 1,
        program: &mut *program,
        device,
        without,
        refused: &mut *refused,
        same: HashMap::new(),
        fixed: HashMap::new(),
        split: HashMap::new(),
        open: BTreeSet::new(),
    };
    for (arg, param) in args.iter().zip(&main.params) {
        match &param.sharding {
            Some(sharding) => {
                if let Some(split) = sharding.split(writer.program.partitions)? {
                    writer.program.values[*arg] = sharding.part(&writer.program.values[*arg])?;
                    writer.split.insert(*arg, split);
                }
            }
            None => {
                writer.open.insert(*arg);
            }
        }
    }
    let mut frame = writer.frame(main.body, None)?;
    for (result, sharding) in frame.results.iter_mut().zip(&main.results) {
        if let Some(sharding) = sharding {
            let split = sharding.split(writer.program.partitions)?;
            *result = writer.as_split(*result, split, &mut frame.work);
        }
    }
    frame.drop_unused();
    let split = |values: &[Value]| values.iter().map(|value| writer.split.get(value).cloned()).collect();
    let (inputs, outputs): (Vec<_>, Vec<_>) = (split(&frame.args), split(&frame.results));
    crate::alike::check(program, &frame, &inputs, refused);
    Ok(Whole { main: frame, inputs, outputs })
}

struct Writer<'p> {
    program: &'p mut Program,
    device: Option<&'p rime_xla::wire::DeviceTarget>,
    without: &'p mut BTreeSet<String>,
    refused: &'p mut BTreeSet<String>,
    /// Values that are others by another name: what a call returns.
    same: HashMap<Value, Value>,
    /// Integers that are the same in every run.
    fixed: HashMap<Value, i128>,
    /// Whether what is being written out is for one device. Around that, values are of all devices: each has all of
    /// them, but for those that are `split`, which are the device's own parts.
    inside: bool,
    split: HashMap<Value, Split>,
    /// Arguments that nobody has said how to split, or used, yet.
    open: BTreeSet<Value>,
}

/// Operations of one function still to be written out, with what its values are called outside.
struct Open {
    nodes: std::vec::IntoIter<Node>,
    names: HashMap<Value, Value>,
    /// The function's results, and the values they become.
    results: Vec<(Value, Value)>,
    /// How those are split, where this is what each device does by itself.
    splits: Option<Vec<Option<Split>>>,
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
        let mut open = vec![Open { nodes: body.nodes.into_iter(), names, results: Vec::new(), splits: None }];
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
                let results: Vec<(Value, Value)> =
                    results.into_iter().map(|(inside, to)| (to, outside(&around.names, &inside))).collect();
                let splits = open.pop().and_then(|ended| ended.splits);
                let Some(splits) = splits else {
                    self.same.extend(results);
                    continue;
                };
                self.inside = false;
                for ((to, value), split) in results.into_iter().zip(splits) {
                    // One value may be split in several ways, by what each stands for.
                    let part = self.another(value);
                    let node = Node { op: Op::Reshape, operands: vec![value], results: vec![part], captures: Vec::new() };
                    work.push(Work::of(node));
                    self.same.insert(to, part);
                    self.split.extend(split.map(|split| (part, split)));
                }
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
            // Calls are written out, and the rest of these say themselves how their operands are split.
            let is_open = matches!(node.op, Op::Call { .. } | Op::Composite(_));
            let mut kernels = self.device;
            if !self.inside {
                let is_split = node.operands.iter().chain(&captured).any(|value| self.split.contains_key(value));
                if is_split {
                    kernels = None;
                }
                if !is_open && !matches!(node.op, Op::Same | Op::Constrain(_) | Op::Manual { .. }) {
                    for value in node.operands.iter().chain(&captured) {
                        self.open.remove(value);
                    }
                    let exchanges = |op: &Op| matches!(op, Op::Exchange(_));
                    if is_split || exchanges(&node.op) || within(self.program, &node, &exchanges) {
                        let name = name_of(self.program, &node);
                        self.refused.insert(format!("{name}, outside `shard_map`, of what is split over devices"));
                    }
                }
            }
            if !is_open && within(self.program, &node, &|op| matches!(op, Op::Manual { .. })) {
                self.refused.insert("`shard_map` inside a loop, a branch or another `shard_map`".into());
                continue;
            }
            if let Some(device) = kernels {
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
                    open.push(Open { nodes: body.nodes.into_iter(), names, results, splits: None });
                }
                Op::Same => self.same.extend(node.results.into_iter().zip(node.operands)),
                Op::Constrain(sharding) => {
                    let mut value = node.operands[0];
                    if !self.inside {
                        value = self.as_split(value, sharding.split(self.program.partitions)?, &mut work);
                    }
                    self.same.insert(node.results[0], value);
                }
                Op::Manual { body, inputs, outputs } => {
                    let devices = self.program.partitions;
                    let mut names = HashMap::new();
                    let args = self.program.bodies[body].args.clone();
                    for ((arg, value), sharding) in args.into_iter().zip(node.operands).zip(inputs) {
                        names.insert(arg, self.as_split(value, sharding.split(devices)?, &mut work));
                    }
                    let splits = outputs.iter().map(|sharding| sharding.split(devices));
                    let splits: Vec<Option<Split>> = splits.collect::<Result<_, _>>()?;
                    let body = self.program.bodies[body].clone();
                    let results = body.results.into_iter().zip(node.results).collect();
                    let splits = (!self.inside).then_some(splits);
                    self.inside = true;
                    open.push(Open { nodes: body.nodes.into_iter(), names, results, splits });
                }
                Op::Exchange(what) if self.device.is_some() => {
                    self.exchange(&what, &node.operands, node.results, &mut work);
                }
                Op::While { condition, body } if self.device.is_some() => {
                    let among = self.partners(&[condition, body]);
                    let around: HashMap<Value, Value> = node.captures.iter().copied().zip(captured.clone()).collect();
                    let condition = self.frame(condition, Some(around.clone()))?;
                    let body = self.frame(body, Some(around))?;
                    let turns = self.turns(condition, &body, &node.operands, &among);
                    if matches!(turns, Turns::Count(0)) {
                        self.same.extend(node.results.into_iter().zip(node.operands));
                        continue;
                    }
                    let reads = [node.operands, captured].concat();
                    work.push(Work { reads, writes: node.results, doing: Doing::Loop { turns, body } });
                }
                Op::Case { bodies } if self.device.is_some() => {
                    let among: Vec<Vec<Vec<u32>>> = bodies.iter().map(|body| self.partners(&[*body])).collect();
                    let around: HashMap<Value, Value> = node.captures.iter().copied().zip(captured.clone()).collect();
                    let (mut flags, mut decide) = self.flags(node.operands[0], bodies.len());
                    for (flag, among) in flags.iter_mut().zip(&among) {
                        *flag = self.agreed(*flag, among, &mut decide);
                    }
                    work.append(&mut decide);
                    let mut frames = Vec::with_capacity(bodies.len());
                    for (body, among) in bodies.into_iter().zip(&among) {
                        let mut frame = self.frame(body, Some(around.clone()))?;
                        let over = self.constant(Element::U32, 0);
                        let flag = over.writes[0];
                        frame.work.push(over);
                        let flag = self.agreed(flag, among, &mut frame.work);
                        frame.results.push(flag);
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
                    let reads = [&node.operands[..], &captured].concat();
                    work.push(Work { reads, writes: node.results.clone(), doing: Doing::Node(node) });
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
        Work::of(Node { op, operands: reads.to_vec(), results: vec![result], ..Node::default() })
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

    /// How long a loop goes on whose state starts as `inits`, and in which the devices of each group of `among` exchange
    /// tensors.
    fn turns(&mut self, mut condition: Frame, body: &Frame, inits: &[Value], among: &[Vec<u32>]) -> Turns {
        if let Some(count) = self.count(&condition, body, inits) {
            return Turns::Count(count);
        }
        let flag = self.scalar(Op::Convert, &condition.results, Element::U32);
        condition.results.clone_from(&flag.writes);
        condition.work.push(flag);
        condition.results[0] = self.agreed(condition.results[0], among, &mut condition.work);
        Turns::While(condition)
    }

    /// The groups of devices that exchange tensors with each other in `bodies`, in one step or through others. All of a
    /// group have to go the same way through these, and each group may go its own.
    fn partners(&self, bodies: &[usize]) -> Vec<Vec<u32>> {
        let mut groups = Vec::new();
        visit(self.program, bodies, &mut |op| {
            if let Op::Exchange(what) = op {
                groups.extend(what.groups.iter().cloned());
            }
        });
        together(self.program.partitions, groups.iter().map(Vec::as_slice))
    }

    /// `flag` as each group of `among` has it.
    fn agreed(&mut self, flag: Value, among: &[Vec<u32>], work: &mut Vec<Work>) -> Value {
        if among.iter().all(|group| group.len() == 1) {
            return flag;
        }
        let result = self.another(flag);
        let kind = Kind::AllReduce(Binary::Maximum);
        let doing = Doing::Agreed(Exchange { kind, groups: among.to_vec() });
        work.push(Work { reads: vec![flag], writes: vec![result], doing });
        result
    }

    /// `value`, of which a device has all or a part, as the part that `split` says, or all for none. What only other
    /// devices have would have to be fetched, which is refused.
    fn as_split(&mut self, value: Value, split: Option<Split>, work: &mut Vec<Work>) -> Value {
        let (has, open) = (self.split.get(&value), self.open.remove(&value));
        if has == split.as_ref() {
            return value;
        }
        let shape = self.program.values[value].clone();
        let Some(split) = split.filter(|_| has.is_none()) else {
            let (dims, element) = (&shape.dims, shape.element);
            self.refused.insert(format!("parts of {dims:?} {element} of a tensor as other parts, outside `shard_map`"));
            return value;
        };
        let dims: Vec<u64> = shape.dims.iter().zip(&split.counts).map(|(size, count)| size / count).collect();
        if open {
            self.program.values[value].dims = dims;
            self.split.insert(value, split);
            return value;
        }
        // Where its own part starts, by the number of the device.
        let device = self.scalar(Op::PartitionId, &[], Element::U32);
        let own = device.writes[0];
        work.push(device);
        let mut operands = vec![value];
        for (dim, size) in dims.iter().enumerate() {
            let starts = split.places.iter().flat_map(|places| (places[dim] * size).to_le_bytes()).collect();
            let count = split.places.len() as u64;
            let table = self.value(Shape { element: Element::S64, dims: vec![count] });
            let one = self.value(Shape { element: Element::S64, dims: vec![1] });
            let start = self.value(Shape { element: Element::S64, dims: Vec::new() });
            let literal = Literal { bytes: starts, splat: false };
            work.push(Work::of(Node { op: Op::Constant(literal), results: vec![table], ..Node::default() }));
            let from = vec![table, own];
            work.push(Work::of(Node { op: Op::DynamicSlice, operands: from, results: vec![one], ..Node::default() }));
            work.push(Work::of(Node { op: Op::Reshape, operands: vec![one], results: vec![start], ..Node::default() }));
            operands.push(start);
        }
        let part = self.value(Shape { element: shape.element, dims });
        work.push(Work::of(Node { op: Op::DynamicSlice, operands, results: vec![part], ..Node::default() }));
        self.split.insert(part, split);
        part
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

// --- exchanges ----------------------------------------------------------------------------------

impl Writer<'_> {
    /// One operation on `from`, whose result is of `dims` and `element`.
    fn node(&mut self, op: Op, from: Value, (element, dims): (Element, Vec<u64>), work: &mut Vec<Work>) -> Value {
        let result = self.value(Shape { element, dims });
        work.push(Work::of(Node { op, operands: vec![from], results: vec![result], ..Node::default() }));
        result
    }

    /// `from` with its dimension `dim` in `count` parts, one after the other in memory.
    fn parts(&mut self, from: Value, dim: usize, count: u64, work: &mut Vec<Work>) -> Value {
        let Shape { element, dims } = self.program.values[from].clone();
        let mut each = dims.clone();
        each[dim] /= count;
        let apart = [&dims[..dim], &[count], &each[dim..]].concat();
        let apart = self.node(Op::Reshape, from, (element, apart), work);
        let order = [&[dim][..], &(0..dim).collect::<Vec<_>>(), &(dim + 1..=dims.len()).collect::<Vec<_>>()].concat();
        self.node(Op::Transpose { dims: order }, apart, (element, [&[count], &each[..]].concat()), work)
    }

    /// The other way: the first dimension of `from` counts parts, which become one along `dim` of the rest.
    fn joined(&mut self, from: Value, dim: usize, result: Value, work: &mut Vec<Work>) {
        let Shape { element, dims } = self.program.values[from].clone();
        let order = [&(1..=dim).collect::<Vec<_>>()[..], &[0], &(dim + 1..dims.len()).collect::<Vec<_>>()].concat();
        let to = order.iter().map(|dim| dims[*dim]).collect();
        let apart = self.node(Op::Transpose { dims: order }, from, (element, to), work);
        let node = Node { op: Op::Reshape, operands: vec![apart], results: vec![result], ..Node::default() };
        work.push(Work::of(node));
    }

    /// Writes an exchange out as one of rows of elements, with what brings its operands and results in that form.
    fn exchange(&mut self, what: &Exchange, operands: &[Value], results: Vec<Value>, work: &mut Vec<Work>) {
        let count = what.groups.first().map_or(1, |group| group.len() as u64);
        // A device alone gets what it gives, unless a permutation says that it gets nothing.
        if count == 1 && !matches!(what.kind, Kind::Permute(_)) {
            self.same.extend(results.into_iter().zip(operands.iter().copied()));
            return;
        }
        let (mut given, mut got) = (Vec::new(), Vec::new());
        let mut after = Vec::new();
        for (from, to) in operands.iter().copied().zip(results) {
            let (of, element) = (self.program.values[from].clone(), self.program.values[from].element);
            let mut own = from;
            match what.kind {
                Kind::ReduceScatter { dim, .. } => own = self.parts(from, dim, count, work),
                Kind::AllToAll { split, .. } => own = self.parts(from, split, count, work),
                _ => {}
            }
            let by = match what.kind {
                Kind::AllReduce(by) | Kind::ReduceScatter { by, .. } => reduced_as(element, by).map(|(of, _)| of),
                _ => Some(element),
            };
            let Some(sum) = by else {
                self.refused.insert(format!("{:?} of {:?} {element} over devices", what.kind, of.dims));
                return;
            };
            if sum != element {
                let dims = self.program.values[own].dims.clone();
                own = self.node(Op::Convert, own, (sum, dims), work);
            }
            given.push(own);
            let dims = self.program.values[to].dims.clone();
            let theirs = match what.kind {
                Kind::AllGather { .. } => Some([&[count], &of.dims[..]].concat()),
                Kind::AllToAll { .. } => Some(self.program.values[own].dims.clone()),
                _ if sum != element => Some(dims),
                _ => None,
            };
            let Some(theirs) = theirs else {
                got.push(to);
                continue;
            };
            let raw = self.value(Shape { element: sum, dims: theirs });
            got.push(raw);
            match what.kind {
                Kind::AllGather { dim } | Kind::AllToAll { concat: dim, .. } => self.joined(raw, dim, to, &mut after),
                _ => {
                    let node = Node { op: Op::Convert, operands: vec![raw], results: vec![to], ..Node::default() };
                    after.push(Work::of(node));
                }
            }
        }
        let mut exchange = what.clone();
        if let Kind::AllReduce(by) | Kind::ReduceScatter { by, .. } = &mut exchange.kind {
            let element = self.program.values[operands[0]].element;
            *by = reduced_as(element, *by).map_or(*by, |(_, by)| by);
        }
        work.push(Work { reads: given, writes: got, doing: Doing::Exchange(exchange) });
        work.append(&mut after);
    }
}

/// The bodies that `op` has, or calls.
fn bodies_of(program: &Program, op: &Op) -> Vec<usize> {
    match op {
        Op::Call { function } | Op::Composite(Composite { function, .. }) => vec![program.functions[*function].body],
        Op::While { condition, body } => vec![*condition, *body],
        Op::Case { bodies } => bodies.clone(),
        Op::Manual { body, .. } => vec![*body],
        _ => Vec::new(),
    }
}

/// Calls `see` with every operation in `bodies`, and in the bodies that those have or call.
fn visit(program: &Program, bodies: &[usize], see: &mut dyn FnMut(&Op)) {
    let mut open = bodies.to_vec();
    let mut seen = BTreeSet::new();
    while let Some(body) = open.pop() {
        if !seen.insert(body) {
            continue;
        }
        for node in &program.bodies[body].nodes {
            see(&node.op);
            open.extend(bodies_of(program, &node.op));
        }
    }
}

/// Whether any operation in the bodies of `node`, or in what those call, `is`.
fn within(program: &Program, node: &Node, is: &dyn Fn(&Op) -> bool) -> bool {
    let mut found = false;
    visit(program, &bodies_of(program, &node.op), &mut |op| found |= is(op));
    found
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
    pub(crate) fn constants(&self) -> impl Iterator<Item = (Value, Constant)> {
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
