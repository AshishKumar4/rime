//! What one device does of a program whose tensors and operations are split as a [`Layout`] has it.
//!
//! Every operation is done on the device's part of its operands, which are exchanged first where they are split in
//! another way, and what it makes is exchanged where the layout has that otherwise. The exchanges are those that send
//! the least, as [`plan_reshard`] finds and checks them. A tensor that is needed in some way more than once is exchanged
//! once, as far out as it is known.

use std::collections::{BTreeSet, HashMap};

use rime_algebra::sharding::{CollectiveOp, DeviceMesh, ShardingSpec, plan_reshard};

use super::choose::{Held, Layout, Site, Spec, own_axes, spec};
use super::composite::scaled_composite_attrs;
use super::rules::{Dims, Role};
use crate::Error;
use crate::composed::Maker;
use crate::exchange::{Exchange, Kind};
use crate::number::{Element, Number};
use crate::program::{
    Along, Binary, Body, Compare, Composite, Function, Gather, Literal, Node, Op, Origin, Program, Scatter, Shape, Value,
    is_worth_nothing, nothing,
};
use crate::sharding::{Grid, Placement, Sharding, name};

/// `program`, which is flat, as each device does it, and the conditions that are the same on all devices because the
/// program says so and not each device: by the first body of the loop or branch.
pub(super) fn lower(program: &Program, layout: &Layout, grid: &Grid, per_rank: bool) -> Result<(Program, BTreeSet<usize>), Error> {
    let main = program.main();
    let to = program.empty_like();
    let constants: HashMap<Value, &Literal> = program
        .bodies
        .iter()
        .flat_map(|body| &body.nodes)
        .filter_map(|node| match (&node.op, &node.results[..]) {
            (Op::Constant(lit), &[v]) => Some((v, lit)),
            _ => None,
        })
        .collect();
    let mut writer = Writer {
        from: program,
        layout,
        grid,
        to,
        scopes: Vec::new(),
        numbers: HashMap::new(),
        per_rank,
        shared: BTreeSet::new(),
        constants,
        mesh: None,
        reshards: HashMap::new(),
    };
    let results = vec![None; main.results.len()];
    let (params, spaces) = (main.params.clone(), main.spaces.clone());
    writer.to.functions.push(Function { name: main.name.clone(), body: 0, params, results, spaces });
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

type ReshardKey = (Vec<u64>, u64, Held, Held);

#[derive(Clone)]
enum ReshardStep {
    LocalSlice { axes: Vec<usize>, slice_dim: usize },
    AllReduce { axes: Vec<usize> },
    ReduceScatter { axes: Vec<usize>, scatter_dim: usize },
    AllGather { axes: Vec<usize>, gather_dim: usize },
    AllToAll { axes: Vec<usize>, concat_dim: usize, split_dim: usize },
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
    /// Device-local control flow requires evidence that each group of
    /// exchanging ranks takes the same branch and number of turns.
    per_rank: bool,
    shared: BTreeSet<usize>,
    /// Preindexed constant definitions in `from` for O(1) `is_worth_nothing` checks.
    constants: HashMap<Value, &'p Literal>,
    /// Lazily constructed `DeviceMesh` shared across `plan_reshard` calls.
    mesh: Option<DeviceMesh>,
    /// Memoized lowered `plan_reshard` plans keyed by `(dims, elem_bytes, from, to)`.
    reshards: HashMap<ReshardKey, Vec<ReshardStep>>,
}

/// A body so far.
#[derive(Default)]
struct Scope {
    nodes: Vec<Node>,
    /// The values of the program that are known here, by what a device has of them, and what they are called.
    known: HashMap<Value, Vec<(Held, Value)>>,
}

impl Scope {
    fn get(&self, value: Value, held: &Held) -> Option<Value> {
        self.known
            .get(&value)?
            .iter()
            .find_map(|(k, v)| (k == held).then_some(*v))
    }

    fn insert(&mut self, value: Value, held: Held, own: Value) {
        let entries = self.known.entry(value).or_default();
        if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| *k == held) {
            *existing = own;
        } else {
            entries.push((held, own));
        }
    }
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

    fn held(&self, value: Value) -> &Held {
        &self.layout.classes[self.layout.of[&value]].held
    }

    /// Writes body `of`, whose results are to be of the classes that `results` says by their places.
    fn body(&mut self, of: usize, results: &dyn Fn(usize) -> usize) -> Result<usize, Error> {
        let Body { args, results: ends, .. } = &self.from.bodies[of];
        self.scopes.push(Scope::default());
        let entry = of == self.from.main().body;
        let args = args.iter().enumerate().map(|(nth, &arg)| {
            let own = self.define(arg);
            if entry {
                let decl = self.from.main().params[nth].sharding.as_ref();
                let distributed = self.broadcast_owner(own, decl)?;
                if distributed != own { self.know(arg, self.held(arg).clone(), distributed); }
            }
            Ok(own)
        }).collect::<Result<Vec<_>, Error>>()?;
        self.nodes(of)?;
        let ends = ends.iter().enumerate().map(|(nth, value)| {
            let class = results(nth);
            let held = self.layout.classes[class].held.clone();
            if let Some(order) = self.layout.local_results.get(&class).filter(|order| !order.is_empty()) {
                let whole = self.get(*value, &Held::whole(held.dims.len()))?;
                let Shape { element, mut dims } = self.to.values[whole].clone();
                let grid = self.grid;
                let places = |axes: &[usize]| {
                    let places = grid.places(axes);
                    order.iter().map(|&r| places[r as usize]).collect::<Vec<_>>()
                };
                let mut inputs = vec![whole];
                for (dim, axes) in dims.iter_mut().zip(&held.dims) {
                    *dim /= self.grid.count(axes);
                    let start = places(axes).into_iter().map(|p| p * *dim).collect();
                    inputs.push(self.number(start));
                }
                let tile = self.op(0, Op::DynamicSlice, &inputs, (element, dims));
                if held.shares.is_empty() { return Ok(tile); }
                let shares = places(&held.shares.keys().copied().collect::<Vec<_>>());
                return self.first_share(0, tile, shares);
            }
            let own = self.get(*value, &held)?;
            if entry && self.layout.local_results.contains_key(&class) {
                return self.broadcast_owner(own, self.from.main().results[nth].as_ref());
            }
            Ok(own)
        });
        let results = ends.collect::<Result<_, _>>()?;
        let Scope { nodes, .. } = self.scopes.pop().unwrap_or_default();
        self.to.bodies.push(Body { args, nodes, results });
        Ok(self.to.bodies.len() - 1)
    }

    /// A value for what the device has of `value`, which is known from here on.
    fn define(&mut self, value: Value) -> Value {
        let held = self.held(value).clone();
        let shape = &self.from.values[value];
        let (element, dims) = (shape.element, self.part(shape, &held.dims));
        let own = self.value(element, dims);
        self.know(value, held, own);
        own
    }

    /// Transfers `from`'s origin metadata (source location, remat path, checkpoint labels) and
    /// `no_fusion` opt-out onto `to`.
    fn copy_origin(&mut self, from: Value, to: Value) {
        if let Some(origin) = self.from.origins.get(&from) {
            self.to.origins.entry(to).or_insert_with(|| origin.clone());
        }
        if let Some(expr) = self.from.dynamic_dim0.get(&from)
            && self.to.values[to].dims.first() == self.from.values[from].dims.first()
        {
            self.to.dynamic_dim0.entry(to).or_insert_with(|| expr.clone());
        }
        if self.from.no_fusion.contains(&from) {
            self.to.no_fusion.insert(to);
        }
    }

    /// That what the device has of `value`, split as `held` says, is `own`, which was made where `value` was, unless it
    /// is what was made before.
    fn know(&mut self, value: Value, held: Held, own: Value) {
        let innermost = self.innermost();
        self.scopes[innermost].insert(value, held, own);
        self.copy_origin(value, own);
    }

    /// What `held` says that the device has of `value`.
    fn get(&mut self, value: Value, held: &Held) -> Result<Value, Error> {
        if let Some(own) = self.scopes.iter().rev().find_map(|scope| scope.get(value, held)) {
            return Ok(own);
        }
        let has = self.held(value).clone();
        let found = self.scopes.iter().rev().enumerate().find_map(|(rev_idx, scope)| {
            scope.get(value, &has).map(|own| (self.scopes.len() - 1 - rev_idx, own))
        });
        let (scope, own) = found.ok_or_else(|| Error::internal("a program uses a value that is not known"))?;
        let shape = self.from.values[value].clone();
        let own = self.exchanged(scope, own, &shape, &has, held)?;
        self.scopes[scope].insert(value, held.clone(), own);
        Ok(own)
    }

    /// What a device has of a tensor of `shape` as `to` says, where `value` is what it has of it as `from` says.
    fn exchanged(&mut self, scope: usize, mut value: Value, shape: &Shape, from: &Held, to: &Held) -> Result<Value, Error> {
        let kept = from.kept(to);
        let between = Held { dims: to.dims.clone(), shares: kept.clone() };
        if *from != between {
            value = self.combined(scope, value, shape, from, &between)?;
        }
        // Where there are new shares, the first device has all, and the others nothing.
        let new: Vec<usize> = to.shares.keys().copied().filter(|axis| !kept.contains_key(axis)).collect();
        if new.is_empty() {
            return Ok(value);
        }
        self.first_share(scope, value, self.grid.places(&new))
    }

    /// A maximal value is supplied by one partition of each replica.
    /// Select integer payloads before reducing, preserving NaNs and
    /// negative zero, including for byte widths without a collective.
    fn broadcast_owner(&mut self, value: Value, decl: Option<&Sharding>) -> Result<Value, Error> {
        let Some(Placement::Maximal(owner)) = decl.map(|s| s.placement) else { return Ok(value) };
        let n = self.from.partitions;
        if n == 1 || self.to.values[value].bytes() == 0 { return Ok(value); }
        let scope = self.innermost();
        let Shape { element, dims } = self.to.values[value].clone();
        let (word, cast, mut shape) = match element.bytes() {
            4 => (Element::U32, Op::Bitcast, dims.clone()),
            1 if element.width() == 8 => (Element::U8, Op::Bitcast, dims.clone()),
            _ => (Element::U8, Op::BitcastBytes, dims.clone()),
        };
        if matches!(cast, Op::BitcastBytes) { shape.push(element.bytes() as u64); }
        let raw = self.op(scope, cast.clone(), &[value], (word, shape.clone()));
        let places = (0..n).map(|p| u64::from(p != owner)).collect();
        let masked = self.first_share(scope, raw, places)?;
        let groups = crate::exchange::replicate_groups(vec![(0..n).collect()], self.from.replicas, n);
        let sum = Op::Exchange(Exchange { kind: Kind::AllReduce(Binary::Add), groups });
        let received = self.op(scope, sum, &[masked], (word, shape));
        Ok(self.op(scope, cast, &[received], (element, dims)))
    }

    fn first_share(&mut self, scope: usize, value: Value, places: Vec<u64>) -> Result<Value, Error> {
        let Shape { element, dims } = self.to.values[value].clone();
        let place = self.number(places);
        let zero = self.constant(scope, Element::S64, 0);
        let is_first = self.op(scope, Op::Compare(Compare::Eq), &[place, zero], (Element::Pred, Vec::new()));
        let is_first = self.op(scope, Op::Broadcast { dims: Vec::new() }, &[is_first], (Element::Pred, dims.clone()));
        let none = self.nothing(scope, Binary::Add, (element, dims.clone()))?;
        Ok(self.op(scope, Op::Select, &[is_first, value, none], (element, dims)))
    }

    /// The same as [`Self::exchanged`], where `to` has no shares that `from` has not.
    fn combined(&mut self, scope: usize, mut value: Value, shape: &Shape, from: &Held, to: &Held) -> Result<Value, Error> {
        let by = from.shares.values().next().copied().unwrap_or(Binary::Add);
        let key: ReshardKey = (shape.dims.clone(), shape.element.bytes() as u64, from.clone(), to.clone());
        let steps = if let Some(cached) = self.reshards.get(&key) {
            cached.clone()
        } else {
            let spec = |held: &Held| ShardingSpec {
                dims: held.dims.iter().map(|axes| axes.iter().map(|axis| name(*axis)).collect()).collect(),
                unreduced: held.shares.keys().map(|axis| name(*axis)).collect(),
                reduced: BTreeSet::new(),
            };
            if self.mesh.is_none() {
                self.mesh = Some(self.grid.mesh()?);
            }
            let mesh = self.mesh.as_ref().expect("mesh initialized");
            let plan = plan_reshard(mesh, &shape.dims, shape.element.bytes() as u64, &spec(from), &spec(to))
                .map_err(|why| Error::internal(format!("no exchange of {:?}: {why}", shape.dims)))?;
            let numbers = |axes: &[String]| -> Vec<usize> { axes.iter().filter_map(|axis| axis.parse().ok()).collect() };
            let steps: Vec<ReshardStep> = plan
                .ops
                .iter()
                .filter_map(|op| match op {
                    CollectiveOp::MarkReduced { .. } => None,
                    CollectiveOp::LocalSlice { axes, slice_dim } => {
                        Some(ReshardStep::LocalSlice { axes: numbers(axes), slice_dim: *slice_dim })
                    }
                    CollectiveOp::AllReduce { axes, .. } => Some(ReshardStep::AllReduce { axes: numbers(axes) }),
                    CollectiveOp::ReduceScatter { axes, scatter_dim, .. } => {
                        Some(ReshardStep::ReduceScatter { axes: numbers(axes), scatter_dim: *scatter_dim })
                    }
                    CollectiveOp::AllGather { axes, gather_dim, .. } => {
                        Some(ReshardStep::AllGather { axes: numbers(axes), gather_dim: *gather_dim })
                    }
                    CollectiveOp::AllToAll { axes, concat_dim, split_dim, .. } => Some(ReshardStep::AllToAll {
                        axes: numbers(axes),
                        concat_dim: *concat_dim,
                        split_dim: *split_dim,
                    }),
                })
                .collect();
            self.reshards.insert(key, steps.clone());
            steps
        };
        for step in steps {
            let Shape { element, mut dims } = self.to.values[value].clone();
            let (kind, axes) = match step {
                ReshardStep::LocalSlice { axes, slice_dim } => {
                    value = self.slice(scope, value, slice_dim, &axes);
                    continue;
                }
                ReshardStep::AllReduce { axes } => (Kind::AllReduce(by), axes),
                ReshardStep::ReduceScatter { axes, scatter_dim } => {
                    dims[scatter_dim] /= self.grid.count(&axes);
                    (Kind::ReduceScatter { by, dim: scatter_dim }, axes)
                }
                ReshardStep::AllGather { axes, gather_dim } => {
                    dims[gather_dim] *= self.grid.count(&axes);
                    (Kind::AllGather { dim: gather_dim }, axes)
                }
                ReshardStep::AllToAll { axes, concat_dim, split_dim } => {
                    dims[concat_dim] *= self.grid.count(&axes);
                    dims[split_dim] /= self.grid.count(&axes);
                    (Kind::AllToAll { split: split_dim, concat: concat_dim }, axes)
                }
            };
            let groups = crate::exchange::replicate_groups(
                self.grid.groups(&axes),
                self.from.replicas,
                self.from.partitions,
            );
            let what = Exchange { kind, groups };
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
                Op::Constrain(_) | Op::PropagationBarrier { .. } => {
                    let held = self.held(node.results[0]).clone();
                    let own = self.get(node.operands[0], &held)?;
                    let own = match &node.op {
                        Op::Constrain(decl) => self.broadcast_owner(own, Some(decl))?,
                        _ => own,
                    };
                    self.know(node.results[0], held, own);
                }
                Op::Barrier => {
                    // Fence each operand at its incoming sharding first so no collective
                    // (e.g. an AllGather of a replicated barrier output) can be hoisted
                    // into an operand's defining scope before other fenced operands finish.
                    let scope = self.innermost();
                    let mut incoming = Vec::with_capacity(node.operands.len());
                    let mut from_held = Vec::with_capacity(node.operands.len());
                    let mut fenced = Vec::with_capacity(node.operands.len());
                    for &operand in &node.operands {
                        let held = self.held(operand).clone();
                        let own = self.get(operand, &held)?;
                        let shape = self.to.values[own].clone();
                        let out = self.value(shape.element, shape.dims);
                        incoming.push(own);
                        from_held.push(held);
                        fenced.push(out);
                    }
                    self.scopes[scope].nodes.push(Node {
                        op: Op::Barrier,
                        operands: incoming,
                        results: fenced.clone(),
                        captures: Vec::new(),
                    });
                    for ((&result, from), fenced_val) in node.results.iter().zip(from_held).zip(fenced) {
                        let to = self.held(result).clone();
                        let own = if from == to {
                            fenced_val
                        } else {
                            let shape = self.from.values[result].clone();
                            self.exchanged(scope, fenced_val, &shape, &from, &to)?
                        };
                        self.know(result, to, own);
                    }
                }
                Op::While { condition, body } => {
                    let args = &self.from.bodies[*body].args;
                    let state = |nth: usize| self.layout.of[&args[nth]];
                    let mut operands = Vec::with_capacity(args.len());
                    for (init, arg) in node.operands.iter().zip(args) {
                        operands.push(self.get(*init, &self.held(*arg).clone())?);
                    }
                    let last = self.from.bodies[*condition].results[0];
                    let condition = self.body(*condition, &|_| self.layout.of[&last])?;
                    let body = self.body(*body, &state)?;
                    if !self.per_rank && self.from.replicas == 1 {
                        self.shared.insert(condition);
                    }
                    self.finish(Op::While { condition, body }, operands, &node.results);
                }
                Op::Case { bodies } => {
                    let index = self.get(node.operands[0], &Held::default())?;
                    let result = |nth: usize| self.layout.of[&node.results[nth]];
                    let bodies: Vec<usize> = bodies.iter().map(|body| self.body(*body, &result)).collect::<Result<_, _>>()?;
                    if !self.per_rank && self.from.replicas == 1 {
                        self.shared.extend(bodies.first());
                    }
                    self.finish(Op::Case { bodies }, vec![index], &node.results);
                }
                Op::Manual { body, inputs, outputs, manual } => {
                    let Body { args, results, .. } = &self.from.bodies[*body];
                    for ((value, arg), sharding) in node.operands.iter().zip(args).zip(inputs) {
                        let inner = self.held(*arg).clone();
                        let own = self.get(*value, &inner.inside(&own_axes(sharding, manual, self.grid)))?;
                        self.know(*arg, inner, own);
                    }
                    let outer = std::mem::replace(&mut self.per_rank, true);
                    self.nodes(*body)?;
                    self.per_rank = outer;
                    for ((value, result), sharding) in results.iter().zip(&node.results).zip(outputs) {
                        let said = self.layout.classes[self.layout.said[result]].held.clone();
                        let own = self.get(*value, &said)?;
                        let has = said.inside(&own_axes(sharding, manual, self.grid));
                        // One value may be a part of several tensors.
                        let shape = self.from.values[*result].clone();
                        let to = self.held(*result).clone();
                        let scope = self.innermost();
                        let own = self.exchanged(scope, own, &shape, &has, &to)?;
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
        let (division, by) = (&site.division, &site.rule.by);
        let along = &division.along;
        let operands = node.operands.iter().enumerate().map(|(nth, value)| self.get(*value, &site.needs(nth, division)));
        let mut operands: Vec<Value> = operands.collect::<Result<_, _>>()?;
        let made: Vec<Held> = (0..node.results.len()).map(|nth| site.makes(nth, division)).collect();
        let folds = site.folds(division);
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
                let body = self.copy(*body, &HashMap::new(), along, &[]);
                if folds {
                    let count = node.results.len();
                    for (nth, by) in by.iter().enumerate() {
                        let init = node.operands[count + nth];
                        let element = self.from.values[init].element;
                        // The largest or least of all may count one more than once.
                        if matches!(by, Binary::Add | Binary::Multiply) && !self.is_worth_nothing(init, *by) {
                            operands[count + nth] = self.nothing(scope, *by, (element, Vec::new()))?;
                            inits.push((nth, init));
                        }
                    }
                }
                Op::Reduce { dims: dims.clone(), body }
            }
            Op::Sort { dim, body } => Op::Sort { dim: *dim, body: self.copy(*body, &HashMap::new(), along, &[]) },
            Op::Scatter(scatter) => {
                let whole = self.from.values[node.operands[0]].dims.clone();
                let part = self.to.values[operands[0]].dims.clone();
                let places = (&scatter.to[..], &scatter.starts[..]);
                operands[1] = self.counted_from_here(scope, places, site, (&whole, operands[0], operands[1])).0;
                // What is there already is combined once, by all, with what all devices put.
                if let Some(by @ (Binary::Add | Binary::Multiply)) = scatter.by
                    && folds
                {
                    let Shape { element, dims } = self.to.values[operands[0]].clone();
                    operands[0] = self.nothing(scope, by, (element, dims))?;
                    apart = true;
                }
                Op::Scatter(Scatter { to: whole_slices(&scatter.to, &whole, &part), ..scatter.clone() })
            }
            Op::Composite(composite) => {
                let sizes: Vec<u64> = site.rule.factors.iter().map(|f| f.size).collect();
                let function = &self.from.functions[composite.function];
                let orig_body = &self.from.bodies[function.body];
                let body = self.copy(function.body, &site.rule.inside, along, &sizes);
                let attrs = scaled_composite_attrs(
                    composite,
                    orig_body,
                    &node.operands,
                    &operands,
                    &self.from.values,
                    &self.to.values,
                    &site.rule.inside,
                    along,
                    &sizes,
                    self.grid,
                );
                self.to.functions.push(Function { body, ..function.clone() });
                Op::Composite(Composite { function: self.to.functions.len() - 1, attrs, ..composite.clone() })
            }
            op => op.clone(),
        };
        // Keep narrow (`Bf16`/`F16`) folded grouped products and their contracting reduction in F32
        // (sharing `Site::folded_result_element` with PBQP pricing) so partial sums never round or
        // overflow in 16-bit before reducing across ranks; narrow once after contracted axes reduce.
        let widen_to = (node.results.len() == 1)
            .then(|| site.folded_result_element(division, &made[0], self.held(node.results[0])))
            .flatten();
        let parts = |writer: &mut Self, held: &Held, value: &Value| {
            let shape = &writer.from.values[*value];
            let element = widen_to.unwrap_or(shape.element);
            let dims = writer.part(shape, &held.dims);
            writer.value(element, dims)
        };
        let results: Vec<Value> = made.iter().zip(&node.results).map(|(held, value)| parts(self, held, value)).collect();
        self.scopes[scope].nodes.push(Node { op, operands: operands.clone(), results: results.clone(), captures: Vec::new() });
        for (nth, (value, local_res)) in node.results.iter().zip(results).enumerate() {
            let (shape, to) = (self.from.values[*value].clone(), self.held(*value).clone());
            // As it is to be, but for what are to be shares and are none yet.
            let between = Held { dims: to.dims.clone(), shares: made[nth].kept(&to) };
            let mut own = local_res;
            if let Op::Iota { dim } = &node.op {
                own = self.count_on(scope, own, *dim, &made[nth].dims[*dim]);
            }
            let exchange_shape = match widen_to {
                Some(element) => Shape { element, dims: shape.dims.clone() },
                None => shape.clone(),
            };
            own = match (&node.op, found) {
                (Op::Gather(gather), Some(has)) => {
                    let dims = self.to.values[own].dims.clone();
                    let places = gather.starts.iter().flatten().copied().collect();
                    let has = self.op(scope, Op::Broadcast { dims: places }, &[has], (Element::Pred, dims));
                    self.brought(scope, (own, has), shape.clone(), &made[nth], &between)?
                }
                _ => self.exchanged(scope, own, &exchange_shape, &made[nth], &between)?,
            };
            if widen_to.is_some() {
                let dims = self.to.values[own].dims.clone();
                own = self.op(scope, Op::Convert, &[own], (shape.element, dims));
            }
            if apart {
                // It is split as the operand was to be, which is as the operation made it.
                let before = self.get(node.operands[0], &between)?;
                let Shape { element, dims } = self.to.values[own].clone();
                own = self.op(scope, Op::Binary(by[nth]), &[before, own], (element, dims));
            }
            if let Some((_, init)) = inits.iter().find(|(of, _)| *of == nth) {
                let Shape { element, dims } = self.to.values[own].clone();
                let init = self.get(*init, &Held { dims: Spec::new(), shares: between.shares.clone() })?;
                let init = self.op(scope, Op::Broadcast { dims: Vec::new() }, &[init], (element, dims.clone()));
                own = self.op(scope, Op::Binary(by[nth]), &[own, init], (element, dims));
            }
            own = self.exchanged(scope, own, &shape, &between, &to)?;
            if own != local_res {
                if self.from.no_fusion.contains(value) {
                    self.to.no_fusion.insert(local_res);
                }
                if let Some(origin) = self.from.origins.get(value) {
                    let work_origin = Origin {
                        name: origin.name.clone(),
                        source: origin.source.clone(),
                        names: Vec::new(),
                    };
                    if work_origin != Origin::default() {
                        self.to.origins.entry(local_res).or_insert(work_origin);
                    }
                }
            }
            self.know(*value, to, own);
        }
        Ok(())
    }

    /// What was looked up, a tensor like `shape` that devices have as `made` says, as `to` does, which has no shares. Each
    /// has of `own` what is true in `has`, and one of them has each element. Its bits are added up as integers with the
    /// zeros of the others, which leaves them as they are, as no sum of floats would.
    fn brought(
        &mut self,
        scope: usize,
        (own, has): (Value, Value),
        mut shape: Shape,
        made: &Held,
        to: &Held,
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
        let (mut made, mut to) = (made.clone(), to.clone());
        made.shares.values_mut().for_each(|own| *own = by);
        shape.element = bits;
        if bits == Element::U16 {
            // NCCL adds up no integers of 16 bits, but bytes, of which there are no more to send.
            shape = Shape { element: Element::U8, dims: [&shape.dims[..], &[2]].concat() };
            own = self.resized(scope, own, (Element::U8, [&dims[..], &[2]].concat()));
            made.dims.push(Vec::new());
            to.dims.push(Vec::new());
        }
        own = self.exchanged(scope, own, &shape, &made, &to)?;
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
        self.constants
            .get(&value)
            .is_some_and(|literal| is_worth_nothing(self.from.values[value].element, by, &literal.bytes))
    }

    /// Body `of`, which uses nothing from around it, as it is but for the extents of its values, whose dimensions are the
    /// factors that `inside` has.
    fn copy(&mut self, of: usize, inside: &HashMap<Value, Dims>, along: &[Vec<usize>], sizes: &[u64]) -> usize {
        self.copy_in(of, &mut HashMap::new(), inside, along, sizes)
    }

    /// The same of a body in others, whose values have `names` already.
    fn copy_in(
        &mut self,
        of: usize,
        names: &mut HashMap<Value, Value>,
        inside: &HashMap<Value, Dims>,
        along: &[Vec<usize>],
        sizes: &[u64],
    ) -> usize {
        let Body { args, nodes, results } = &self.from.bodies[of];
        let mut define = |writer: &mut Self, value: &Value| {
            let shape = &writer.from.values[*value];
            let (element, dims) = (shape.element, match inside.get(value) {
                Some(factors) => writer.part(shape, &spec(factors, along)),
                None => shape.dims.clone(),
            });
            let own = writer.value(element, dims);
            writer.copy_origin(*value, own);
            names.insert(*value, own);
            own
        };
        let args = args.iter().map(|arg| define(self, arg)).collect();
        let ends: Vec<Vec<Value>> =
            nodes.iter().map(|node| node.results.iter().map(|value| define(self, value)).collect()).collect();
        let mut written = Vec::with_capacity(nodes.len());
        for (node, results) in nodes.iter().zip(ends) {
            let operands: Vec<Value> = node.operands.iter().map(|value| names[value]).collect();
            let op = match &node.op {
                Op::While { condition, body } => {
                    let condition = self.copy_in(*condition, names, inside, along, sizes);
                    Op::While { condition, body: self.copy_in(*body, names, inside, along, sizes) }
                }
                Op::Case { bodies } => Op::Case {
                    bodies: bodies.iter().map(|body| self.copy_in(*body, names, inside, along, sizes)).collect(),
                },
                Op::Reduce { dims, body } => Op::Reduce { dims: dims.clone(), body: self.copy(*body, inside, along, sizes) },
                Op::Sort { dim, body } => Op::Sort { dim: *dim, body: self.copy(*body, inside, along, sizes) },
                Op::Composite(composite) => {
                    let function = &self.from.functions[composite.function];
                    let orig_body = &self.from.bodies[function.body];
                    let body = self.copy(function.body, inside, along, sizes);
                    let attrs = scaled_composite_attrs(
                        composite,
                        orig_body,
                        &node.operands,
                        &operands,
                        &self.from.values,
                        &self.to.values,
                        inside,
                        along,
                        sizes,
                        self.grid,
                    );
                    self.to.functions.push(Function { body, ..function.clone() });
                    Op::Composite(Composite { function: self.to.functions.len() - 1, attrs, ..composite.clone() })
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
                && !site.division.along[factor].is_empty()
            {
                looks |= site.rule.factors[factor].role == Role::Look;
                rows.insert(nth, Rows { all: whole[dim], here: part[dim], axes: site.division.along[factor].clone() });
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
