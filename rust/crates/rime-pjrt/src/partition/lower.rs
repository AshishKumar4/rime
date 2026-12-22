//! What one device does of a program whose tensors and operations are split as a [`Layout`] has it.
//!
//! Every operation is done on the device's part of its operands, which are exchanged first where they are split in
//! another way, and what it makes is exchanged where the layout has that otherwise. The exchanges are those that send
//! the least, as [`plan_reshard`] finds and checks them. A tensor that is needed in some way more than once is exchanged
//! once, as far out as it is known.

use std::collections::{BTreeSet, HashMap};

use rime_algebra::sharding::{CollectiveOp, ShardingSpec, plan_reshard};

use super::choose::{Layout, Site, Spec, joined, own_axes, spec};
use super::rules::{Dims, Role, combined_by};
use crate::Error;
use crate::composed::Maker;
use crate::exchange::{Exchange, Kind};
use crate::number::{Element, Number};
use crate::program::{
    Along, Binary, Body, Compare, Composite, Function, Gather, Literal, Node, Op, Program, Scatter, Shape, Value,
    is_worth_nothing, nothing,
};
use crate::sharding::{Axis, Grid, name};

/// `program`, which is flat, as each device does it, and the conditions that are the same on all devices because the
/// program says so and not each device: by the first body of the loop or branch.
pub(super) fn lower(program: &Program, layout: &Layout, grid: &Grid) -> Result<(Program, BTreeSet<usize>), Error> {
    let main = program.main();
    let to = Program {
        name: program.name.clone(),
        values: Vec::new(),
        functions: Vec::new(),
        main: 0,
        bodies: Vec::new(),
        replicas: program.replicas,
        partitions: program.partitions,
    };
    let mut writer =
        Writer { from: program, layout, grid, to, scopes: Vec::new(), numbers: HashMap::new(), alone: Vec::new(), shared: BTreeSet::new() };
    let results = vec![None; main.results.len()];
    writer.to.functions.push(Function { name: main.name.clone(), body: 0, params: main.params.clone(), results });
    writer.to.functions[0].params.iter_mut().for_each(|param| param.sharding = None);
    let body = writer.body(main.body, &|nth| layout.results[nth])?;
    writer.to.functions[0].body = body;
    // A result can take over an argument's memory only if the parts of both are of one size.
    let bytes = |value: &Value| writer.to.values[*value].bytes();
    let Body { args, results, .. } = &writer.to.bodies[body];
    for (param, arg) in writer.to.functions[0].params.iter_mut().zip(args) {
        param.alias = param.alias.filter(|result| bytes(&results[*result]) == bytes(arg));
    }
    let shared = writer.shared;
    Ok((writer.to.checked()?, shared))
}

struct Writer<'p> {
    from: &'p Program,
    layout: &'p Layout,
    grid: &'p Grid,
    to: Program,
    /// The bodies being written, each inside the one before.
    scopes: Vec<Scope>,
    /// Integers that depend on the device alone, by what each device has and by their extents.
    numbers: HashMap<(Vec<Vec<u64>>, Vec<u64>), Value>,
    /// The axes along which devices do on their own what is being written, for each such part around it.
    alone: Vec<Vec<Axis>>,
    shared: BTreeSet<usize>,
}

/// A body so far.
#[derive(Default)]
struct Scope {
    nodes: Vec<Node>,
    /// The values of the program that are known here, by how they are split, and what they are called.
    known: HashMap<(Value, Spec), Value>,
}

impl Writer<'_> {
    fn value(&mut self, element: Element, dims: Vec<u64>) -> Value {
        self.to.values.push(Shape { element, dims });
        self.to.values.len() - 1
    }

    /// Adds an operation with one result to body `scope` of those being written.
    fn op(&mut self, scope: usize, op: Op, operands: &[Value], (element, dims): (Element, Vec<u64>)) -> Value {
        let result = self.value(element, dims);
        let node = Node { op, operands: operands.to_vec(), results: vec![result], captures: Vec::new() };
        self.scopes[scope].nodes.push(node);
        result
    }

    fn innermost(&self) -> usize {
        self.scopes.len() - 1
    }

    /// The part of a tensor of `shape` that a device has.
    fn part(&self, shape: &Shape, spec: &Spec) -> Vec<u64> {
        shape.dims.iter().zip(spec).map(|(size, axes)| size / self.grid.count(axes)).collect()
    }

    fn spec(&self, value: Value) -> &Spec {
        &self.layout.classes[self.layout.of[&value]].spec
    }

    /// Writes body `of`, whose results are to be of the classes that `results` says by their places.
    fn body(&mut self, of: usize, results: &dyn Fn(usize) -> usize) -> Result<usize, Error> {
        let Body { args, results: ends, .. } = &self.from.bodies[of];
        self.scopes.push(Scope::default());
        let args = args.iter().map(|arg| self.define(*arg)).collect();
        self.nodes(of)?;
        let ends = ends.iter().enumerate().map(|(nth, value)| {
            let spec = self.layout.classes[results(nth)].spec.clone();
            self.get(*value, &spec)
        });
        let results = ends.collect::<Result<_, _>>()?;
        let Scope { nodes, .. } = self.scopes.pop().unwrap_or_default();
        self.to.bodies.push(Body { args, nodes, results });
        Ok(self.to.bodies.len() - 1)
    }

    /// A value for the device's part of `value`, which is known from here on.
    fn define(&mut self, value: Value) -> Value {
        let spec = self.spec(value).clone();
        let shape = &self.from.values[value];
        let (element, dims) = (shape.element, self.part(shape, &spec));
        let own = self.value(element, dims);
        self.know(value, spec, own);
        own
    }

    fn know(&mut self, value: Value, spec: Spec, own: Value) {
        let innermost = self.innermost();
        self.scopes[innermost].known.insert((value, spec), own);
    }

    /// The device's part of `value` where that is split as `spec`.
    fn get(&mut self, value: Value, spec: &Spec) -> Result<Value, Error> {
        let key = (value, spec.clone());
        if let Some(own) = self.scopes.iter().rev().find_map(|scope| scope.known.get(&key)) {
            return Ok(*own);
        }
        let has = (value, self.spec(value).clone());
        let found = self.scopes.iter().rposition(|scope| scope.known.contains_key(&has));
        let scope = found.ok_or_else(|| Error::internal("a program uses a value that is not known"))?;
        let own = self.scopes[scope].known[&has];
        let shape = self.from.values[value].clone();
        let own = self.exchanged(scope, own, &shape, (&has.1, spec), &[], Binary::Add)?;
        self.scopes[scope].known.insert(key, own);
        Ok(own)
    }

    /// What `value`, the device's part of a tensor of `shape` that is split as the first of `specs`, is where that is
    /// split as the second. Devices along the axes `folded` each have something of every element, to be combined by `by`.
    fn exchanged(
        &mut self,
        scope: usize,
        mut value: Value,
        shape: &Shape,
        (from, to): (&Spec, &Spec),
        folded: &[usize],
        by: Binary,
    ) -> Result<Value, Error> {
        if from == to && folded.is_empty() {
            return Ok(value);
        }
        let named = |spec: &Spec| spec.iter().map(|axes| axes.iter().map(|axis| name(*axis)).collect()).collect();
        let source = ShardingSpec { dims: named(from), unreduced: folded.iter().map(|axis| name(*axis)).collect(), reduced: BTreeSet::new() };
        let target = ShardingSpec { dims: named(to), unreduced: BTreeSet::new(), reduced: BTreeSet::new() };
        let plan = plan_reshard(&self.grid.mesh()?, &shape.dims, shape.element.bytes() as u64, &source, &target);
        let plan = plan.map_err(|why| Error::internal(format!("no exchange of {:?}: {why}", shape.dims)))?;
        for op in plan.ops {
            let Shape { element, mut dims } = self.to.values[value].clone();
            let numbers = |axes: &[String]| -> Vec<usize> { axes.iter().filter_map(|axis| axis.parse().ok()).collect() };
            let (kind, axes) = match &op {
                CollectiveOp::MarkReduced { .. } => continue,
                CollectiveOp::LocalSlice { axes, slice_dim } => {
                    value = self.slice(scope, value, *slice_dim, &numbers(axes));
                    continue;
                }
                CollectiveOp::AllReduce { axes, .. } => (Kind::AllReduce(by), numbers(axes)),
                CollectiveOp::ReduceScatter { axes, scatter_dim, .. } => {
                    dims[*scatter_dim] /= self.grid.count(&numbers(axes));
                    (Kind::ReduceScatter { by, dim: *scatter_dim }, numbers(axes))
                }
                CollectiveOp::AllGather { axes, gather_dim, .. } => {
                    dims[*gather_dim] *= self.grid.count(&numbers(axes));
                    (Kind::AllGather { dim: *gather_dim }, numbers(axes))
                }
                CollectiveOp::AllToAll { axes, concat_dim, split_dim, .. } => {
                    dims[*concat_dim] *= self.grid.count(&numbers(axes));
                    dims[*split_dim] /= self.grid.count(&numbers(axes));
                    (Kind::AllToAll { split: *split_dim, concat: *concat_dim }, numbers(axes))
                }
            };
            let what = Exchange { kind, groups: self.grid.groups(&axes) };
            value = self.op(scope, Op::Exchange(what), &[value], (element, dims));
        }
        Ok(value)
    }

    /// The device's own part of `value`, of which it has more, by where it is along `axes`.
    fn slice(&mut self, scope: usize, value: Value, dim: usize, axes: &[usize]) -> Value {
        let Shape { element, mut dims } = self.to.values[value].clone();
        dims[dim] /= self.grid.count(axes);
        let starts = self.starts(axes, dims[dim]);
        let start = self.number(starts);
        let zero = self.constant(scope, Element::S64, 0);
        let mut operands = vec![value];
        operands.extend((0..dims.len()).map(|other| if other == dim { start } else { zero }));
        self.op(scope, Op::DynamicSlice, &operands, (element, dims))
    }

    /// Where each device's part starts along a dimension that is split over `axes` into parts of `size`.
    fn starts(&self, axes: &[usize], size: u64) -> Vec<u64> {
        self.grid.places(axes).into_iter().map(|place| place * size).collect()
    }

    /// An integer that is, on each device, the one that `each` has for it.
    fn number(&mut self, each: Vec<u64>) -> Value {
        self.numbers(each.into_iter().map(|number| vec![number]).collect(), Vec::new())
    }

    /// A tensor of integers of the extents `dims` that has, on each device, what `each` has for it. It is known everywhere.
    fn numbers(&mut self, each: Vec<Vec<u64>>, dims: Vec<u64>) -> Value {
        let key = (each, dims);
        if let Some(value) = self.numbers.get(&key) {
            return *value;
        }
        let (each, dims) = key;
        let count = each.first().map_or(0, Vec::len) as u64;
        let bytes = each.iter().flatten().flat_map(|number| number.to_le_bytes()).collect();
        let table = Op::Constant(Literal { bytes, splat: false });
        let table = self.op(0, table, &[], (Element::S64, vec![each.len() as u64, count]));
        let device = self.op(0, Op::PartitionId, &[], (Element::U32, Vec::new()));
        let first = self.constant(0, Element::U32, 0);
        let own = self.op(0, Op::DynamicSlice, &[table, device, first], (Element::S64, vec![1, count]));
        let own = self.op(0, Op::Reshape, &[own], (Element::S64, dims.clone()));
        self.numbers.insert((each, dims), own);
        own
    }

    fn constant(&mut self, scope: usize, element: Element, val: i64) -> Value {
        let mut bytes = vec![0; element.bytes()];
        Number::Int(val).write(element, &mut bytes);
        self.op(scope, Op::Constant(Literal { bytes, splat: true }), &[], (element, Vec::new()))
    }

    fn nodes(&mut self, of: usize) -> Result<(), Error> {
        for (nth, node) in self.from.bodies[of].nodes.iter().enumerate() {
            if let Some(site) = self.layout.site.get(&(of, nth)) {
                self.site(node, &self.layout.sites[*site])?;
                continue;
            }
            match &node.op {
                // The value itself is split so, and what uses it gets it.
                Op::Constrain(_) => {
                    let spec = self.spec(node.results[0]).clone();
                    let own = self.get(node.operands[0], &spec)?;
                    self.know(node.results[0], spec, own);
                }
                Op::While { condition, body } => {
                    let args = &self.from.bodies[*body].args;
                    let state = |nth: usize| self.layout.of[&args[nth]];
                    let mut operands = Vec::with_capacity(args.len());
                    for (init, arg) in node.operands.iter().zip(args) {
                        operands.push(self.get(*init, &self.spec(*arg).clone())?);
                    }
                    let last = self.from.bodies[*condition].results[0];
                    let condition = self.body(*condition, &|_| self.layout.of[&last])?;
                    let body = self.body(*body, &state)?;
                    if self.alone.is_empty() {
                        self.shared.insert(condition);
                    }
                    self.finish(Op::While { condition, body }, operands, &node.results);
                }
                Op::Case { bodies } => {
                    let index = self.get(node.operands[0], &Vec::new())?;
                    let result = |nth: usize| self.layout.of[&node.results[nth]];
                    let bodies: Vec<usize> = bodies.iter().map(|body| self.body(*body, &result)).collect::<Result<_, _>>()?;
                    if self.alone.is_empty() {
                        self.shared.extend(bodies.first());
                    }
                    self.finish(Op::Case { bodies }, vec![index], &node.results);
                }
                Op::Manual { body, inputs, outputs, manual } => {
                    let Body { args, results, .. } = &self.from.bodies[*body];
                    for ((value, arg), sharding) in node.operands.iter().zip(args).zip(inputs) {
                        let inner = self.spec(*arg).clone();
                        let own = self.get(*value, &joined(&own_axes(sharding, manual, self.grid), &inner))?;
                        self.know(*arg, inner, own);
                    }
                    self.alone.push(manual.clone());
                    self.nodes(*body)?;
                    self.alone.pop();
                    for ((value, result), sharding) in results.iter().zip(&node.results).zip(outputs) {
                        let said = self.layout.classes[self.layout.said[result]].spec.clone();
                        let own = self.get(*value, &said)?;
                        let has = joined(&own_axes(sharding, manual, self.grid), &said);
                        // One value may be a part of several tensors.
                        let shape = self.from.values[*result].clone();
                        let to = self.spec(*result).clone();
                        let scope = self.innermost();
                        let own = self.exchanged(scope, own, &shape, (&has, &to), &[], Binary::Add)?;
                        self.know(*result, to, own);
                    }
                }
                _ => return Err(Error::internal("an operation has no rule")),
            }
        }
        Ok(())
    }

    /// Adds an operation whose results are split as the layout has them.
    fn finish(&mut self, op: Op, operands: Vec<Value>, results: &[Value]) {
        let results = results.iter().map(|value| self.define(*value)).collect();
        let innermost = self.innermost();
        self.scopes[innermost].nodes.push(Node { op, operands, results, captures: Vec::new() });
    }

    /// Writes an operation on parts of its operands.
    fn site(&mut self, node: &Node, site: &Site) -> Result<(), Error> {
        let scope = self.innermost();
        if self.alone.is_empty() && self.grid.devices > 1 && matches!(node.op, Op::Exchange(_) | Op::PartitionId) {
            let name = if matches!(node.op, Op::PartitionId) { "partition_id" } else { "an exchange between devices" };
            return Err(Error::unimplemented(format!("{name} outside `shard_map`")));
        }
        let needs: Vec<Spec> = site.rule.operands.iter().map(|dims| spec(dims, &site.along)).collect();
        let mut operands: Vec<Value> =
            node.operands.iter().zip(&needs).map(|(value, spec)| self.get(*value, spec)).collect::<Result<_, _>>()?;
        let made: Vec<Spec> = site.rule.results.iter().map(|dims| spec(dims, &site.along)).collect();
        let folded = site.folded(&site.along);
        let by = combined_by(self.from, node);
        // What each start of a fold is worth once, where every device would count it.
        let mut inits = Vec::new();
        // Whether what is looked up is here.
        let mut found = None;
        // Whether a scatter is put into nothing first, and then into what it is to be.
        let mut apart = false;
        let op = match &node.op {
            Op::Gather(gather) => {
                let (op, has) = self.look(scope, node, gather, site, &mut operands);
                found = has;
                op
            }
            Op::Reduce { dims, body } => {
                let body = self.copy(*body, &HashMap::new(), &site.along);
                if !folded.is_empty() {
                    let count = node.results.len();
                    for (nth, by) in by.iter().enumerate() {
                        let init = node.operands[count + nth];
                        let element = self.from.values[init].element;
                        // The largest or least of all may count one more than once.
                        if matches!(by, Binary::Add | Binary::Multiply) && !self.is_worth_nothing(init, *by) {
                            let none = self.nothing(scope, *by, (element, Vec::new()))?;
                            inits.push((nth, std::mem::replace(&mut operands[count + nth], none)));
                        }
                    }
                }
                Op::Reduce { dims: dims.clone(), body }
            }
            Op::Sort { dim, body } => Op::Sort { dim: *dim, body: self.copy(*body, &HashMap::new(), &site.along) },
            Op::Scatter(scatter) => {
                let whole = self.from.values[node.operands[0]].dims.clone();
                let part = self.to.values[operands[0]].dims.clone();
                let places = (&scatter.to[..], &scatter.starts[..]);
                operands[1] = self.counted_from_here(scope, places, site, (&whole, operands[0], operands[1])).0;
                // What is there already is combined once, by all, with what all devices put.
                if let (Some(by), false) = (scatter.by, folded.is_empty())
                    && matches!(by, Binary::Add | Binary::Multiply)
                {
                    let Shape { element, dims } = self.to.values[operands[0]].clone();
                    operands[0] = self.nothing(scope, by, (element, dims))?;
                    apart = true;
                }
                Op::Scatter(Scatter { to: whole_slices(&scatter.to, &whole, &part), ..scatter.clone() })
            }
            Op::Composite(composite) => {
                let function = &self.from.functions[composite.function];
                let body = self.copy(function.body, &site.rule.inside, &site.along);
                self.to.functions.push(Function { body, ..function.clone() });
                Op::Composite(Composite { function: self.to.functions.len() - 1, ..composite.clone() })
            }
            op => op.clone(),
        };
        let parts = |writer: &mut Self, spec: &Spec, value: &Value| {
            let shape = &writer.from.values[*value];
            let (element, dims) = (shape.element, writer.part(shape, spec));
            writer.value(element, dims)
        };
        let results: Vec<Value> = made.iter().zip(&node.results).map(|(spec, value)| parts(self, spec, value)).collect();
        self.scopes[scope].nodes.push(Node { op, operands: operands.clone(), results: results.clone(), captures: Vec::new() });
        for (nth, (value, mut own)) in node.results.iter().zip(results).enumerate() {
            let (shape, to) = (self.from.values[*value].clone(), self.spec(*value).clone());
            if let (Op::Gather(gather), Some(has)) = (&node.op, found) {
                let dims = self.to.values[own].dims.clone();
                let places = gather.starts.iter().flatten().copied().collect();
                let has = self.op(scope, Op::Broadcast { dims: places }, &[has], (Element::Pred, dims));
                own = self.brought(scope, (own, has), shape, (made[nth].clone(), to.clone()), &folded)?;
                self.know(*value, to, own);
                continue;
            }
            if let Op::Iota { dim } = &node.op {
                own = self.count_on(scope, own, *dim, &made[nth][*dim]);
            }
            let by = by.get(nth).copied().unwrap_or(Binary::Add);
            let mut own = self.exchanged(scope, own, &shape, (&made[nth], &to), &folded, by)?;
            if apart {
                // It is split as the operand was to be, which is as the operation made it.
                let before = self.get(node.operands[0], &to)?;
                let Shape { element, dims } = self.to.values[own].clone();
                own = self.op(scope, Op::Binary(by), &[before, own], (element, dims));
            }
            if let Some((_, init)) = inits.iter().find(|(of, _)| *of == nth) {
                let Shape { element, dims } = self.to.values[own].clone();
                let init = self.op(scope, Op::Broadcast { dims: Vec::new() }, &[*init], (element, dims.clone()));
                own = self.op(scope, Op::Binary(by), &[own, init], (element, dims));
            }
            self.know(*value, to, own);
        }
        Ok(())
    }

    /// What was looked up, a tensor like `shape` split as `made`, split as `to` on all devices. Each has of `own` what is
    /// true in `has`, and one of them has each element. Its bits are added up as integers with the zeros of the others,
    /// which leaves them as they are, as no sum of floats would.
    fn brought(
        &mut self,
        scope: usize,
        (own, has): (Value, Value),
        mut shape: Shape,
        (mut made, mut to): (Spec, Spec),
        folded: &[usize],
    ) -> Result<Value, Error> {
        let Shape { element, dims } = self.to.values[own].clone();
        let (bits, by) = match (element, element.bytes()) {
            (Element::Pred, _) => (Element::Pred, Binary::Or),
            (_, 1) => (Element::U8, Binary::Add),
            (_, 2) => (Element::U16, Binary::Add),
            (_, 4) => (Element::U32, Binary::Add),
            _ => (Element::U64, Binary::Add),
        };
        let own = if bits == element { own } else { self.op(scope, Op::Bitcast, &[own], (bits, dims.clone())) };
        let none = self.nothing(scope, by, (bits, dims.clone()))?;
        let mut own = self.op(scope, Op::Select, &[has, own, none], (bits, dims.clone()));
        shape.element = bits;
        if bits == Element::U16 {
            // NCCL adds up no integers of 16 bits, but bytes, of which there are no more to send.
            shape = Shape { element: Element::U8, dims: [&shape.dims[..], &[2]].concat() };
            own = self.resized(scope, own, (Element::U8, [&dims[..], &[2]].concat()));
            made.push(Vec::new());
            to.push(Vec::new());
        }
        own = self.exchanged(scope, own, &shape, (&made, &to), folded, by)?;
        let mut dims = self.to.values[own].dims.clone();
        if bits == Element::U16 {
            dims.pop();
            own = self.resized(scope, own, (bits, dims.clone()));
        }
        Ok(if bits == element { own } else { self.op(scope, Op::Bitcast, &[own], (element, dims)) })
    }

    /// The bits of `value` as elements of another size.
    fn resized(&mut self, scope: usize, value: Value, (element, dims): (Element, Vec<u64>)) -> Value {
        let result = self.value(element, dims);
        let mut maker = Maker { values: &mut self.to.values, bodies: &mut self.to.bodies, nodes: Vec::new() };
        maker.resized(value, result);
        let mut nodes = maker.nodes;
        self.scopes[scope].nodes.append(&mut nodes);
        result
    }

    /// A tensor that changes nothing of what it is combined with by `by`.
    fn nothing(&mut self, scope: usize, by: Binary, shape: (Element, Vec<u64>)) -> Result<Value, Error> {
        let none = nothing(shape.0, by).ok_or_else(|| Error::internal(format!("{by:?} of {} always changes it", shape.0)))?;
        Ok(self.op(scope, Op::Constant(Literal { bytes: none, splat: true }), &[], shape))
    }

    /// Whether a fold by `by` may start from the scalar `value` any number of times instead of once.
    fn is_worth_nothing(&self, value: Value, by: Binary) -> bool {
        let mut nodes = self.from.bodies.iter().flat_map(|body| &body.nodes);
        let made = nodes.find(|node| node.results.contains(&value));
        let element = self.from.values[value].element;
        matches!(made, Some(Node { op: Op::Constant(literal), .. }) if is_worth_nothing(element, by, &literal.bytes))
    }

    /// Body `of`, which uses nothing from around it, as it is but for the extents of its values, whose dimensions are the
    /// factors that `inside` has.
    fn copy(&mut self, of: usize, inside: &HashMap<Value, Dims>, along: &[Vec<usize>]) -> usize {
        self.copy_in(of, &mut HashMap::new(), inside, along)
    }

    /// The same of a body in others, whose values have `names` already.
    fn copy_in(
        &mut self,
        of: usize,
        names: &mut HashMap<Value, Value>,
        inside: &HashMap<Value, Dims>,
        along: &[Vec<usize>],
    ) -> usize {
        let Body { args, nodes, results } = &self.from.bodies[of];
        let mut define = |writer: &mut Self, value: &Value| {
            let shape = &writer.from.values[*value];
            let (element, dims) = (shape.element, match inside.get(value) {
                Some(factors) => writer.part(shape, &spec(factors, along)),
                None => shape.dims.clone(),
            });
            let own = writer.value(element, dims);
            names.insert(*value, own);
            own
        };
        let args = args.iter().map(|arg| define(self, arg)).collect();
        let ends: Vec<Vec<Value>> =
            nodes.iter().map(|node| node.results.iter().map(|value| define(self, value)).collect()).collect();
        let mut written = Vec::with_capacity(nodes.len());
        for (node, results) in nodes.iter().zip(ends) {
            let op = match &node.op {
                Op::While { condition, body } => {
                    let condition = self.copy_in(*condition, names, inside, along);
                    Op::While { condition, body: self.copy_in(*body, names, inside, along) }
                }
                Op::Case { bodies } => Op::Case { bodies: bodies.iter().map(|body| self.copy_in(*body, names, inside, along)).collect() },
                Op::Reduce { dims, body } => Op::Reduce { dims: dims.clone(), body: self.copy(*body, inside, along) },
                Op::Sort { dim, body } => Op::Sort { dim: *dim, body: self.copy(*body, inside, along) },
                Op::Composite(composite) => {
                    let function = &self.from.functions[composite.function];
                    let body = self.copy(function.body, inside, along);
                    self.to.functions.push(Function { body, ..function.clone() });
                    Op::Composite(Composite { function: self.to.functions.len() - 1, ..composite.clone() })
                }
                Op::Gather(gather) => {
                    let of = &self.to.values[names[&node.operands[0]]].dims;
                    let was = &self.from.values[node.operands[0]].dims;
                    Op::Gather(Gather { from: whole_slices(&gather.from, was, of), ..gather.clone() })
                }
                Op::Scatter(scatter) => {
                    let of = &self.to.values[names[&node.operands[0]]].dims;
                    let was = &self.from.values[node.operands[0]].dims;
                    Op::Scatter(Scatter { to: whole_slices(&scatter.to, was, of), ..scatter.clone() })
                }
                op => op.clone(),
            };
            let operands = node.operands.iter().map(|value| names[value]).collect();
            written.push(Node { op, operands, results, captures: Vec::new() });
        }
        let results = results.iter().map(|value| names[value]).collect();
        self.to.bodies.push(Body { args, nodes: written, results });
        self.to.bodies.len() - 1
    }

    /// What an iota has along `dim` in the device's part, like `own`. It is counted in integers and converted once: a sum of
    /// two numbers that were rounded would be rounded again.
    fn count_on(&mut self, scope: usize, own: Value, dim: usize, axes: &[usize]) -> Value {
        if axes.is_empty() {
            return own;
        }
        let Shape { element, dims } = self.to.values[own].clone();
        let counted = (Element::S64, dims.clone());
        let here = self.op(scope, Op::Iota { dim }, &[], counted.clone());
        let starts = self.starts(axes, dims[dim]);
        let start = self.number(starts);
        let start = self.op(scope, Op::Convert, &[start], (Element::S64, Vec::new()));
        let start = self.op(scope, Op::Broadcast { dims: Vec::new() }, &[start], counted.clone());
        let all = self.op(scope, Op::Binary(Binary::Add), &[here, start], counted);
        self.op(scope, Op::Convert, &[all], (element, dims))
    }

    /// The gather of a device's part, and for a table of which each device has only some rows, whether each start names
    /// one that it has: starts are counted from its first row then.
    fn look(&mut self, scope: usize, node: &Node, gather: &Gather, site: &Site, operands: &mut [Value]) -> (Op, Option<Value>) {
        let whole = self.from.values[node.operands[0]].dims.clone();
        let part = self.to.values[operands[0]].dims.clone();
        let op = Op::Gather(Gather { from: whole_slices(&gather.from, &whole, &part), ..gather.clone() });
        let dims = self.to.values[operands[1]].dims.clone();
        let along = gather.starts.iter().position(Option::is_none);
        let places = (&gather.from[..], &gather.starts[..]);
        let (starts, rows) = self.counted_from_here(scope, places, site, (&whole, operands[0], operands[1]));
        operands[1] = starts;
        let Some(rows) = rows else {
            return (op, None);
        };
        let truth = |dims: &Vec<u64>| (Element::Pred, dims.clone());
        let least = self.given(scope, &rows, (&dims, along), i64::MIN, &|_| 0);
        let last = self.given(scope, &rows, (&dims, along), i64::MAX, &|rows| rows.here as i64 - 1);
        let after = self.op(scope, Op::Compare(Compare::Ge), &[starts, least], truth(&dims));
        let before = self.op(scope, Op::Compare(Compare::Le), &[starts, last], truth(&dims));
        let mut has = self.op(scope, Op::Binary(Binary::And), &[after, before], truth(&dims));
        if let Some(dim) = along {
            let mut kept = dims;
            kept.remove(dim);
            let body = self.pair(Element::Pred, Binary::And);
            let all = self.constant(scope, Element::Pred, 1);
            has = self.op(scope, Op::Reduce { dims: vec![dim], body }, &[has, all], truth(&kept));
        }
        (op, Some(has))
    }

    /// A number for each number of a start, as a tensor like the starts, which are of the extents `dims` and have their
    /// numbers `along` one of them: what `of` says of the rows that number is of, and `others` where it is of none.
    fn given(
        &mut self,
        scope: usize,
        rows: &HashMap<usize, Rows>,
        (dims, along): (&[u64], Option<usize>),
        others: i64,
        of: &dyn Fn(&Rows) -> i64,
    ) -> Value {
        let count = along.map_or(1, |dim| dims[dim]);
        let bytes = (0..count as usize).flat_map(|nth| rows.get(&nth).map_or(others, of).to_le_bytes()).collect();
        let shape = (Element::S64, if along.is_some() { vec![count] } else { Vec::new() });
        let each = self.op(scope, Op::Constant(Literal { bytes, splat: false }), &[], shape);
        self.op(scope, Op::Broadcast { dims: along.into_iter().collect() }, &[each], (Element::S64, dims.to_vec()))
    }

    /// The numbers of `starts`, which name rows of a tensor of the extents `whole` of which the device has `part`, counted
    /// from the first row that it has. By their place, the numbers for which that is another row. `places` are where a
    /// slice is along each dimension of the tensor, and the dimensions of the starts.
    fn counted_from_here(
        &mut self,
        scope: usize,
        (along, places): (&[Along], &[Option<usize>]),
        site: &Site,
        (whole, part, starts): (&[u64], Value, Value),
    ) -> (Value, Option<HashMap<usize, Rows>>) {
        let part = self.to.values[part].dims.clone();
        let mut rows: HashMap<usize, Rows> = HashMap::new();
        // One that is outside of the whole names the last row there is where it is looked up, and none where it is put.
        let mut looks = false;
        for (dim, factors) in site.rule.operands[0].iter().enumerate() {
            if let [factor] = factors[..]
                && let (Role::Look | Role::Keep, Some(nth)) = (site.rule.factors[factor].role, along[dim].start)
                && !site.along[factor].is_empty()
            {
                looks |= site.rule.factors[factor].role == Role::Look;
                rows.insert(nth, Rows { all: whole[dim], here: part[dim], axes: site.along[factor].clone() });
            }
        }
        if rows.is_empty() {
            return (starts, None);
        }
        let dims = self.to.values[starts].dims.clone();
        let numbers = places.iter().position(Option::is_none);
        let count = numbers.map_or(1, |dim| dims[dim]);
        let shape = (Element::S64, dims.clone());
        let mut starts = self.op(scope, Op::Convert, &[starts], shape.clone());
        if looks {
            let least = self.given(scope, &rows, (&dims, numbers), i64::MIN, &|_| 0);
            let most = self.given(scope, &rows, (&dims, numbers), i64::MAX, &|rows| rows.all as i64 - 1);
            starts = self.op(scope, Op::Clamp, &[least, starts, most], shape.clone());
        }
        let devices = self.grid.devices as usize;
        let firsts: Vec<Vec<u64>> = (0..count as usize).map(|nth| {
            rows.get(&nth).map_or_else(|| vec![0; devices], |rows| self.starts(&rows.axes, rows.here))
        }).collect();
        let firsts = (0..devices).map(|device| firsts.iter().map(|each| each[device]).collect()).collect();
        let firsts = self.numbers(firsts, if numbers.is_some() { vec![count] } else { Vec::new() });
        let firsts = self.op(scope, Op::Broadcast { dims: numbers.into_iter().collect() }, &[firsts], shape.clone());
        (self.op(scope, Op::Binary(Binary::Subtract), &[starts, firsts], shape), Some(rows))
    }

    /// A body that combines two scalars by `by`.
    fn pair(&mut self, element: Element, by: Binary) -> usize {
        let [a, b, both] = [(); 3].map(|()| self.value(element, Vec::new()));
        let node = Node { op: Op::Binary(by), operands: vec![a, b], results: vec![both], captures: Vec::new() };
        self.to.bodies.push(Body { args: vec![a, b], nodes: vec![node], results: vec![both] });
        self.to.bodies.len() - 1
    }
}

/// The rows of a table that is split.
struct Rows {
    all: u64,
    /// How many each device has.
    here: u64,
    axes: Vec<usize>,
}

/// Slices of a tensor of the extents `own` that had the extents `was`: those that were all of a dimension are.
fn whole_slices(slices: &[Along], was: &[u64], own: &[u64]) -> Vec<Along> {
    let sizes = slices.iter().zip(was.iter().zip(own));
    sizes.map(|(along, (was, own))| Along { size: if along.size == *was { *own } else { along.size }, ..*along }).collect()
}
