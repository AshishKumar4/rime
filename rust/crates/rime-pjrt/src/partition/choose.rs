//! How each tensor of a program is split, and which part of each operation each device does.
//!
//! What the program says is kept. An axis of the mesh gets to other tensors through operations whose rules put their
//! dimensions together with one that is split over it, and nowhere else. Of all the places that an axis can get to so,
//! those are taken that have the program done in the least time: its work, by what each device reads, writes and
//! multiplies, and its exchanges, by what each device sends. Axes are placed one after the other, each at the least cost
//! given the others ([`pbqp`](super::pbqp)), until none has a better place.
//!
//! Any choice is right, since what has to be exchanged for it is ([`lower`](super::lower)). Only the time depends on it.

use std::collections::{BTreeSet, HashMap};

use rime_facts::TargetSm;
use rime_facts::catalog::{TargetSpec, target_for_sm};
use rime_xla::wire::DeviceTarget;

use super::pbqp::Choices;
use super::rules::{Dims, Role, Rule, rule};
use crate::Error;
use crate::flat::{constants, turns};
use crate::program::{Body, Dot, Node, Op, Program, Shape, Value};
use crate::sharding::{Axis, Grid, Sharding};

/// The axes, by their numbers in the grid, over which each dimension of a tensor is split. Neighbouring parts are next
/// to each other along the last.
pub(super) type Spec = Vec<Vec<usize>>;

/// Values that are split alike, such as the state of a loop in all its turns.
#[derive(Clone, Debug)]
pub(super) struct Class {
    pub(super) shape: Shape,
    pub(super) spec: Spec,
    /// How many of the axes of each dimension are given, which are its first.
    given: Vec<usize>,
    /// The dimensions that may be split further.
    open: Vec<bool>,
    /// Axes that it is not split over.
    barred: BTreeSet<usize>,
    /// How often it is another. As often, at most, it is exchanged.
    times: f64,
}

/// An operation, and how often it is done.
#[derive(Clone, Debug)]
pub(super) struct Site {
    /// Its body, and its place in that.
    place: (usize, usize),
    pub(super) rule: Rule,
    /// The classes of its operands, then of its results.
    tensors: Vec<usize>,
    /// The axes over which devices split each factor of the rule.
    pub(super) along: Vec<Vec<usize>>,
    barred: BTreeSet<usize>,
    times: f64,
    /// What all devices together multiply and add.
    products: f64,
    /// How large each tensor is.
    bytes: Vec<f64>,
}

/// A value that becomes another, which is the same tensor. Each may be the part that a device has along some axes, which
/// come before those of its class.
#[derive(Clone, Debug)]
struct Flow {
    from: (usize, Spec),
    to: (usize, Spec),
}

#[derive(Clone, Debug, Default)]
pub(super) struct Layout {
    pub(super) classes: Vec<Class>,
    pub(super) of: HashMap<Value, usize>,
    pub(super) sites: Vec<Site>,
    /// By body, and by the place of the operation in it.
    pub(super) site: HashMap<(usize, usize), usize>,
    flows: Vec<Flow>,
    /// The class that each result of what devices do by themselves has as they return it.
    pub(super) said: HashMap<Value, usize>,
    /// The class of each result of the program.
    pub(super) results: Vec<usize>,
    /// Where each axis comes among those of one dimension, where nothing says.
    order: Vec<usize>,
}

/// Why a program is to be looked at again.
pub(super) enum Again {
    /// An axis has to be split, so that the first part is of this size.
    Axis(usize, u64),
    /// These composites, by body and place, are to be taken apart: they would not leave a tensor split as it is.
    Composites(BTreeSet<(usize, usize)>),
}

/// Turns of a loop, where nobody can say how many there will be.
pub(crate) const SOME: f64 = 16.0;

/// The devices' speeds, in bytes and in products per second, and the seconds it takes to start an exchange.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Speeds {
    pub(crate) memory: f64,
    pub(crate) products: f64,
    pub(crate) link: f64,
    pub(crate) start: f64,
}

impl Speeds {
    /// Those of `device`, or where a program is only run by its definition, those of a B200, so that it is split the same.
    /// So are speeds of `device` that are not known.
    pub(crate) fn of(device: Option<&DeviceTarget>) -> Self {
        let sm = device.and_then(|device| device.to_target_sm()).unwrap_or(TargetSm::Sm100a);
        let facts = [sm, TargetSm::Sm100a].map(|sm| target_for_sm(sm).ok());
        // What is known of neither costs nothing.
        let known = |of: &dyn Fn(&TargetSpec) -> Option<f64>| {
            facts.iter().flatten().find_map(of).filter(|speed| *speed > 0.0).unwrap_or(f64::INFINITY)
        };
        let peak = |target: &TargetSpec| {
            let peaks = target.dense_peaks.values().filter_map(|peaks| peaks.get("bf16").copied());
            peaks.reduce(f64::max)
        };
        // One way, which is half of what NVIDIA says of both together: 600 GB/s of NVLink for an A100, 900 for an H100 and
        // 1.8 TB/s for a B200 or B300, and PCI Express for those that have none, of generation 5 or 4 with 16 lanes.
        let link = match sm {
            TargetSm::Sm80 => 300e9,
            TargetSm::Sm90 | TargetSm::Sm90a => 450e9,
            TargetSm::Sm100 | TargetSm::Sm100a | TargetSm::Sm103 | TargetSm::Sm103a => 900e9,
            TargetSm::Sm120 | TargetSm::Sm120a | TargetSm::Sm121 | TargetSm::Sm121a => 64e9,
            _ => 32e9,
        };
        // A peak counts a product and a sum as two. NCCL expects 7 to 14 microseconds before a ring or a tree sends
        // anything (`baseLatencies` in its `src/tuning/cost_model.cc`).
        Self { memory: known(&|target| target.memory_bandwidth), products: known(&peak) / 2.0, link, start: 1e-5 }
    }
}

/// The bytes that `device` sends in the time it takes to start an exchange.
pub(crate) fn sent_at_start(device: Option<&DeviceTarget>) -> u64 {
    let speeds = Speeds::of(device);
    (speeds.link * speeds.start) as u64
}

/// What is said of a program's arguments and results: whether those of which nothing is may be split.
pub(super) struct Open<'o> {
    pub(super) inputs: &'o dyn Fn(usize) -> bool,
    pub(super) outputs: &'o dyn Fn(usize) -> bool,
}

impl Layout {
    /// The tensors and operations of `program`, which is flat, split as it says and no further.
    pub(super) fn new(program: &Program, grid: &Grid, open: &Open<'_>) -> Result<Self, Error> {
        let mut layout = Self { order: order(program, grid), ..Self::default() };
        let main = program.main();
        let body = &program.bodies[main.body];
        for (nth, (param, value)) in main.params.iter().zip(&body.args).enumerate() {
            let class = layout.class(program, *value, &BTreeSet::new(), 1.0);
            match &param.sharding {
                Some(sharding) => layout.give(class, sharding, grid, &[])?,
                None if !(open.inputs)(nth) => layout.classes[class].open.fill(false),
                None => {}
            }
        }
        let reader = Reader { program, grid, fixed: constants(program) };
        reader.body(&mut layout, main.body, &BTreeSet::new(), 1.0)?;
        for (nth, (sharding, value)) in main.results.iter().zip(&body.results).enumerate() {
            let from = layout.of[value];
            let to = match sharding {
                None if (open.outputs)(nth) => from,
                _ => {
                    let class = layout.another(program.values[*value].clone(), &BTreeSet::new(), 1.0);
                    match sharding {
                        Some(sharding) => layout.give(class, sharding, grid, &[])?,
                        None => layout.classes[class].open.fill(false),
                    }
                    layout.flow(from, class);
                    class
                }
            };
            layout.results.push(to);
        }
        Ok(layout)
    }

    fn another(&mut self, shape: Shape, barred: &BTreeSet<usize>, times: f64) -> usize {
        let rank = shape.dims.len();
        self.classes.push(Class {
            shape,
            spec: vec![Vec::new(); rank],
            given: vec![0; rank],
            open: vec![true; rank],
            barred: barred.clone(),
            times,
        });
        self.classes.len() - 1
    }

    /// The class of `value`, a new one where it has none.
    fn class(&mut self, program: &Program, value: Value, barred: &BTreeSet<usize>, times: f64) -> usize {
        if let Some(class) = self.of.get(&value) {
            return *class;
        }
        let class = self.another(program.values[value].clone(), barred, times);
        self.of.insert(value, class);
        class
    }

    /// Has `class` split as `sharding` says, but for the axes `manual`. An axis that would make parts of different sizes
    /// is left out, with those after it.
    fn give(&mut self, class: usize, sharding: &Sharding, grid: &Grid, manual: &[Axis]) -> Result<(), Error> {
        let class = &mut self.classes[class];
        if sharding.dims.len() != class.shape.dims.len() {
            return Err(Error::invalid(format!("a tensor of {:?} is to be split otherwise", class.shape.dims)));
        }
        let is_free = |axis: &&Axis| !manual.iter().any(|manual| axis.is_in(*manual));
        for (nth, dim) in sharding.dims.iter().enumerate() {
            let axes: Vec<usize> = dim.axes.iter().filter(is_free).flat_map(|axis| grid.along(*axis)).collect();
            let fits = (0..=axes.len()).rev().find(|count| class.shape.dims[nth].is_multiple_of(grid.count(&axes[..*count])));
            class.spec[nth] = axes[..fits.unwrap_or(0)].to_vec();
            class.given[nth] = class.spec[nth].len();
            class.open[nth] = dim.open;
        }
        class.barred.extend(sharding.replicated.iter().filter(is_free).flat_map(|axis| grid.along(*axis)));
        Ok(())
    }

    fn flow(&mut self, from: usize, to: usize) {
        let none = vec![Vec::new(); self.classes[from].shape.dims.len()];
        self.flows.push(Flow { from: (from, none.clone()), to: (to, none) });
    }

    /// Where the axes that are given can get to: by class and dimension.
    fn reach(&self, grid: &Grid) -> Result<Vec<Vec<BTreeSet<usize>>>, Again> {
        let mut reach: Vec<Vec<BTreeSet<usize>>> =
            self.classes.iter().map(|class| vec![BTreeSet::new(); class.spec.len()]).collect();
        let mut near: Vec<(Vec<usize>, Vec<usize>)> = vec![Default::default(); self.classes.len()];
        for (nth, site) in self.sites.iter().enumerate() {
            site.tensors.iter().for_each(|class| near[*class].0.push(nth));
        }
        for (nth, flow) in self.flows.iter().enumerate() {
            near[flow.from.0].1.push(nth);
            near[flow.to.0].1.push(nth);
        }
        let mut apart = BTreeSet::new();
        let mut open = Vec::new();
        for (class, of) in self.classes.iter().enumerate() {
            for (dim, axes) in of.spec.iter().enumerate() {
                open.extend(axes[..of.given[dim]].iter().map(|axis| (class, dim, *axis)));
            }
        }
        // What a device has of its own on one side is a part of the tensor on the other.
        for Flow { from: (from, before), to: (to, after) } in &self.flows {
            for (class, own) in [(*to, before), (*from, after)] {
                open.extend(own.iter().enumerate().flat_map(|(dim, axes)| axes.iter().map(move |axis| (class, dim, *axis))));
            }
        }
        while let Some((class, dim, axis)) = open.pop() {
            let of = &self.classes[class];
            let size = grid.axes[axis].size;
            let given = |dim: usize| of.spec[dim][..of.given[dim]].contains(&axis);
            let elsewhere = (0..of.spec.len()).any(|other| other != dim && given(other));
            let may = given(dim) || of.open[dim] && !of.barred.contains(&axis) && !elsewhere;
            if !may || !of.shape.dims[dim].is_multiple_of(size) || !reach[class][dim].insert(axis) {
                continue;
            }
            for nth in &near[class].1 {
                let flow = &self.flows[*nth];
                let other = if flow.from.0 == class { flow.to.0 } else { flow.from.0 };
                open.push((other, dim, axis));
            }
            for nth in &near[class].0 {
                let site = &self.sites[*nth];
                if site.barred.contains(&axis) {
                    continue;
                }
                for (of, dims) in site.tensors.iter().zip(site.rule.tensors()).filter(|(of, _)| **of == class) {
                    let sizes = dims[dim].iter().map(|factor| site.rule.factors[*factor].size);
                    // One that would be along several is one axis along each.
                    if let Some(first) = sizes.clone().find(|size| *size > 1)
                        && !sizes.clone().any(|own| own.is_multiple_of(size))
                    {
                        let part = common(first, size);
                        if part > 1 {
                            return Err(Again::Axis(axis, part));
                        }
                    }
                    if dims[dim].is_empty() && !site.rule.inside.is_empty() && self.classes[*of].shape.dims[dim] > 1 {
                        apart.insert(site.place);
                    }
                    for factor in dims[dim].iter().filter(|factor| site.rule.factors[**factor].size.is_multiple_of(size)) {
                        for (other, dims) in site.tensors.iter().zip(site.rule.tensors()) {
                            let with = dims.iter().enumerate().filter(|(_, factors)| factors.contains(factor));
                            open.extend(with.map(|(dim, _)| (*other, dim, axis)));
                        }
                    }
                }
            }
        }
        if apart.is_empty() { Ok(reach) } else { Err(Again::Composites(apart)) }
    }

    /// Splits everything that is open at the least cost.
    pub(super) fn settle(&mut self, grid: &Grid, speeds: &Speeds) -> Result<(), Again> {
        let reach = self.reach(grid)?;
        let used: BTreeSet<usize> = reach.iter().flatten().flatten().copied().collect();
        let costs = Costs { grid, speeds };
        loop {
            let mut better = false;
            for axis in &used {
                better |= self.place(*axis, &reach, &costs);
            }
            if !better {
                return Ok(());
            }
        }
    }

    /// The places that `class` has for `axis`, first those where it splits something.
    fn places(&self, class: usize, axis: usize, reach: &[Vec<BTreeSet<usize>>], grid: &Grid) -> Vec<Option<usize>> {
        let of = &self.classes[class];
        if let Some(dim) = (0..of.spec.len()).find(|dim| of.spec[*dim][..of.given[*dim]].contains(&axis)) {
            return vec![Some(dim)];
        }
        let fits = |dim: &usize| {
            let others = of.spec[*dim].iter().copied().filter(|other| *other != axis);
            let all: Vec<usize> = others.chain([axis]).collect();
            reach[class][*dim].contains(&axis) && of.shape.dims[*dim].is_multiple_of(grid.count(&all))
        };
        (0..of.spec.len()).filter(fits).map(Some).chain([None]).collect()
    }

    /// `class` with `axis` in dimension `at` and in no other.
    fn placed(&self, class: usize, axis: usize, at: Option<usize>) -> Spec {
        let of = &self.classes[class];
        let mut spec = of.spec.clone();
        spec.iter_mut().for_each(|axes| axes.retain(|other| *other != axis));
        if let Some(dim) = at {
            let fixed = &of.spec[dim][..of.given[dim]];
            if fixed.contains(&axis) {
                return of.spec.clone();
            }
            spec[dim].push(axis);
            spec[dim][fixed.len()..].sort_by_key(|axis| self.order[*axis]);
        }
        spec
    }

    /// The axes of each factor of `site` with `axis` along the factor `at` and no other.
    fn along(&self, site: &Site, axis: usize, at: Option<usize>) -> Vec<Vec<usize>> {
        let mut along = site.along.clone();
        along.iter_mut().for_each(|axes| axes.retain(|other| *other != axis));
        if let Some(factor) = at {
            along[factor].push(axis);
            along[factor].sort_by_key(|axis| self.order[*axis]);
        }
        along
    }

    /// Puts `axis` where it costs the least, and says whether that is less than before.
    fn place(&mut self, axis: usize, reach: &[Vec<BTreeSet<usize>>], costs: &Costs<'_>) -> bool {
        let mut choices = Choices::default();
        let mut now = Vec::new();
        let places: Vec<Vec<Option<usize>>> =
            (0..self.classes.len()).map(|class| self.places(class, axis, reach, costs.grid)).collect();
        let specs: Vec<Vec<Spec>> = places
            .iter()
            .enumerate()
            .map(|(class, places)| places.iter().map(|at| self.placed(class, axis, *at)).collect())
            .collect();
        for (class, places) in places.iter().enumerate() {
            choices.add(vec![0.0; places.len()]);
            let at = self.classes[class].spec.iter().position(|axes| axes.contains(&axis));
            now.push(places.iter().position(|place| *place == at).unwrap_or_default());
        }
        let mut factors = Vec::with_capacity(self.sites.len());
        for site in &self.sites {
            let can = |factor: &usize| {
                let has = |(class, dims): (&usize, &Dims)| {
                    let with = dims.iter().enumerate().filter(|(_, factors)| factors.contains(factor));
                    with.into_iter().any(|(dim, _)| reach[*class][dim].contains(&axis))
                };
                !site.barred.contains(&axis) && site.tensors.iter().zip(site.rule.tensors()).any(has)
            };
            let all: Vec<Option<usize>> = (0..site.rule.factors.len()).filter(can).map(Some).chain([None]).collect();
            let along: Vec<Vec<Vec<usize>>> = all.iter().map(|at| self.along(site, axis, *at)).collect();
            let own = along.iter().map(|along| site.times * costs.work(site, along)).collect();
            let one = choices.add(own);
            let at = site.along.iter().position(|axes| axes.contains(&axis));
            now.push(all.iter().position(|factor| *factor == at).unwrap_or_default());
            let inputs = site.rule.operands.len();
            for (nth, (class, dims)) in site.tensors.iter().zip(site.rule.tensors()).enumerate() {
                let bytes = self.classes[*class].shape.bytes() as f64;
                let folded: Vec<Vec<usize>> = along.iter().map(|along| if nth < inputs { Vec::new() } else { site.folded(along) }).collect();
                let own: Vec<Spec> = along.iter().map(|along| spec(dims, along)).collect();
                choices.pair(one, *class, |by, to| {
                    let theirs = &specs[*class][to];
                    let (from, to) = if nth < inputs { (theirs, &own[by]) } else { (&own[by], theirs) };
                    let times = if nth < inputs { self.classes[*class].times.min(site.times) } else { site.times };
                    times * costs.exchange(bytes, from, to, &folded[by])
                });
            }
            factors.push(all);
        }
        for Flow { from: (from, before), to: (to, after) } in &self.flows {
            let times = self.classes[*from].times;
            let bytes = self.classes[*from].shape.bytes() as f64 * costs.grid.count(&before.concat()) as f64;
            let cost = |a: usize, b: usize| {
                let (a, b) = (joined(before, &specs[*from][a]), joined(after, &specs[*to][b]));
                times * costs.exchange(bytes, &a, &b, &[])
            };
            if from != to {
                choices.pair(*from, *to, cost);
            }
        }
        let before = choices.total(&now);
        let (taken, _) = choices.clone().solve();
        // Less by what is more than a rounding.
        if choices.total(&taken) >= before * (1.0 - 1e-9) {
            return false;
        }
        let (of_classes, of_sites) = taken.split_at(self.classes.len());
        for ((class, choice), specs) in self.classes.iter_mut().zip(of_classes).zip(specs) {
            class.spec.clone_from(&specs[*choice]);
        }
        for nth in 0..self.sites.len() {
            self.sites[nth].along = self.along(&self.sites[nth], axis, factors[nth][of_sites[nth]]);
        }
        true
    }
}

const fn common(mut a: u64, mut b: u64) -> u64 {
    while b > 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The axes of `first`, then those of `then`, along each dimension.
pub(super) fn joined(first: &Spec, then: &Spec) -> Spec {
    first.iter().zip(then).map(|(first, then)| [&first[..], then].concat()).collect()
}

/// How a tensor whose dimensions are the factors `dims` is split where each of those is along `along`.
pub(super) fn spec(dims: &Dims, along: &[Vec<usize>]) -> Spec {
    dims.iter().map(|factors| factors.iter().flat_map(|factor| along[*factor].iter().copied()).collect()).collect()
}

impl Site {
    /// The axes over which devices have only a part of each result's elements.
    pub(super) fn folded(&self, along: &[Vec<usize>]) -> Vec<usize> {
        let folds = self.rule.factors.iter().zip(along).filter(|(factor, _)| matches!(factor.role, Role::Fold | Role::Look));
        folds.flat_map(|(_, axes)| axes.iter().copied()).collect()
    }
}

/// Where the axes of a dimension come if a tensor is split over several of them and nothing says how: as some tensor of
/// the program has them, or else those with the largest strides first.
fn order(program: &Program, grid: &Grid) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::new();
    let mut add = |sharding: &Sharding| {
        for dim in &sharding.dims {
            let axes: Vec<usize> = dim.axes.iter().flat_map(|axis| grid.along(*axis)).collect();
            // The first that is known already has its place, and the others come after it.
            let mut at = axes.iter().filter_map(|axis| order.iter().position(|known| known == axis)).min().unwrap_or(order.len());
            for axis in axes {
                match order.iter().position(|known| *known == axis) {
                    Some(known) => at = at.max(known + 1),
                    None => {
                        order.insert(at, axis);
                        at += 1;
                    }
                }
            }
        }
    };
    let main = program.main();
    main.params.iter().filter_map(|param| param.sharding.as_ref()).for_each(&mut add);
    for node in program.bodies.iter().flat_map(|body| &body.nodes) {
        match &node.op {
            Op::Constrain(sharding) => add(sharding),
            Op::Manual { inputs, outputs, .. } => inputs.iter().chain(outputs).for_each(&mut add),
            _ => {}
        }
    }
    main.results.iter().flatten().for_each(&mut add);
    let mut places = vec![usize::MAX; grid.axes.len()];
    order.iter().enumerate().for_each(|(place, axis)| places[*axis] = place);
    let known = order.len();
    places.iter_mut().enumerate().filter(|(_, place)| **place == usize::MAX).for_each(|(axis, place)| *place = known + axis);
    places
}

// --- reading a program --------------------------------------------------------------------------

struct Reader<'p> {
    program: &'p Program,
    grid: &'p Grid,
    fixed: HashMap<Value, i128>,
}

impl Reader<'_> {
    /// Adds what is in body `of`, which is done `times` times, by devices each on its own along the axes `barred`.
    fn body(&self, layout: &mut Layout, of: usize, barred: &BTreeSet<usize>, times: f64) -> Result<(), Error> {
        let program = self.program;
        let Body { nodes, .. } = &program.bodies[of];
        for (nth, node) in nodes.iter().enumerate() {
            match &node.op {
                Op::While { condition, body } => {
                    let inside = [*condition, *body].map(|body| &program.bodies[body]);
                    let count = turns(program, (*condition, *body), &node.operands, &self.fixed).map_or(SOME, f64::from);
                    for (nth, init) in node.operands.iter().enumerate() {
                        let from = layout.class(program, *init, barred, times);
                        let state = layout.another(program.values[*init].clone(), barred, times * count);
                        layout.of.extend([inside[0].args[nth], inside[1].args[nth], node.results[nth]].map(|value| (value, state)));
                        layout.flow(from, state);
                    }
                    self.body(layout, *condition, barred, times * count)?;
                    self.body(layout, *body, barred, times * count)?;
                    for (result, arg) in inside[1].results.iter().zip(&inside[1].args) {
                        let from = layout.class(program, *result, barred, times * count);
                        layout.flow(from, layout.of[arg]);
                    }
                }
                Op::Case { bodies } => {
                    for body in bodies {
                        self.body(layout, *body, barred, times)?;
                        for (from, to) in program.bodies[*body].results.iter().zip(&node.results) {
                            let from = layout.class(program, *from, barred, times);
                            let to = layout.class(program, *to, barred, times);
                            layout.flow(from, to);
                        }
                    }
                }
                Op::Constrain(sharding) => {
                    let from = layout.class(program, node.operands[0], barred, times);
                    let to = layout.class(program, node.results[0], barred, times);
                    // Along what a device does by itself there is nothing to say.
                    let own: Vec<Axis> = barred.iter().map(|axis| self.grid.axes[*axis]).collect();
                    layout.give(to, sharding, self.grid, &own)?;
                    layout.flow(from, to);
                }
                Op::Manual { body, inputs, outputs, manual } => {
                    let more = manual.iter().flat_map(|axis| self.grid.along(*axis));
                    let inner: BTreeSet<usize> = barred.iter().copied().chain(more).collect();
                    let Body { args, results, .. } = &program.bodies[*body];
                    let given = |sharding: &Sharding| own_axes(sharding, manual, self.grid);
                    for ((value, arg), sharding) in node.operands.iter().zip(args).zip(inputs) {
                        let from = layout.class(program, *value, barred, times);
                        let to = layout.class(program, *arg, &inner, times);
                        layout.give(to, sharding, self.grid, manual)?;
                        let none = vec![Vec::new(); sharding.dims.len()];
                        layout.flows.push(Flow { from: (from, none), to: (to, given(sharding)) });
                    }
                    self.body(layout, *body, &inner, times)?;
                    for ((value, result), sharding) in results.iter().zip(&node.results).zip(outputs) {
                        let from = layout.class(program, *value, &inner, times);
                        let to = layout.class(program, *result, barred, times);
                        // In between it is as is said here.
                        let said = layout.another(program.values[*value].clone(), &inner, times);
                        layout.give(said, sharding, self.grid, manual)?;
                        layout.flow(from, said);
                        layout.said.entry(*result).or_insert(said);
                        let none = vec![Vec::new(); sharding.dims.len()];
                        layout.flows.push(Flow { from: (said, given(sharding)), to: (to, none) });
                    }
                }
                _ => self.site(layout, (of, nth), node, barred, times),
            }
        }
        // A value that is only returned has a class too.
        for value in &program.bodies[of].results {
            layout.class(program, *value, barred, times);
        }
        Ok(())
    }

    fn site(&self, layout: &mut Layout, place: (usize, usize), node: &Node, barred: &BTreeSet<usize>, times: f64) {
        let program = self.program;
        let values = node.operands.iter().chain(&node.results);
        let tensors = values.map(|value| layout.class(program, *value, barred, times)).collect();
        let rule = rule(program, node);
        let products = match &node.op {
            Op::Dot(dot) => products(dot, &program.values[node.operands[0]], &program.values[node.results[0]]),
            _ => 0.0,
        };
        let along = vec![Vec::new(); rule.factors.len()];
        let bytes = node.operands.iter().chain(&node.results).map(|value| program.values[*value].bytes() as f64).collect();
        layout.site.insert(place, layout.sites.len());
        layout.sites.push(Site { place, rule, tensors, along, barred: barred.clone(), times, products, bytes });
    }
}

/// The axes of `sharding` along which each device has a part of its own, by dimension.
pub(super) fn own_axes(sharding: &Sharding, manual: &[Axis], grid: &Grid) -> Spec {
    let is_own = |axis: &&Axis| manual.iter().any(|manual| axis.is_in(*manual));
    sharding.dims.iter().map(|dim| dim.axes.iter().filter(is_own).flat_map(|axis| grid.along(*axis)).collect()).collect()
}

fn products(dot: &Dot, a: &Shape, to: &Shape) -> f64 {
    let over = dot.contract.iter().map(|(dim, _)| a.dims[*dim] as f64);
    to.count() as f64 * over.product::<f64>()
}

// --- costs --------------------------------------------------------------------------------------

struct Costs<'c> {
    grid: &'c Grid,
    speeds: &'c Speeds,
}

impl Costs<'_> {
    /// The seconds that `site` takes with its factors along `along`, or no time where that cannot be.
    fn work(&self, site: &Site, along: &[Vec<usize>]) -> f64 {
        let parts: Vec<u64> = along.iter().map(|axes| self.grid.count(axes)).collect();
        let sizes: Vec<u64> = site.rule.factors.iter().map(|factor| factor.size).collect();
        // What is next to each other in a dimension is so only if all before it is split up.
        let is_whole = |factors: &Vec<usize>| {
            let split = factors.iter().rposition(|factor| parts[*factor] > 1).unwrap_or(0);
            factors.iter().take(split).all(|factor| parts[*factor] == sizes[*factor])
        };
        let fits = parts.iter().zip(&sizes).all(|(parts, size)| size.is_multiple_of(*parts));
        if !fits || !site.rule.tensors().flatten().all(is_whole) {
            return f64::INFINITY;
        }
        let part = |factors: &mut dyn Iterator<Item = usize>| factors.map(|factor| parts[factor] as f64).product::<f64>();
        let bytes: f64 = site.bytes.iter().zip(site.rule.tensors()).map(|(bytes, dims)| {
            bytes / part(&mut dims.iter().flatten().copied())
        }).sum();
        let products = site.products / part(&mut (0..parts.len()));
        (bytes / self.speeds.memory).max(products / self.speeds.products)
    }

    /// The seconds it takes to have a tensor of `bytes` that is split as `from` as `to` says, where devices along the axes
    /// `folded` each have something of every element.
    fn exchange(&self, bytes: f64, from: &Spec, to: &Spec, folded: &[usize]) -> f64 {
        if from == to && folded.is_empty() {
            return 0.0;
        }
        let (mut gone, mut new) = (Vec::new(), Vec::new());
        for (from, to) in from.iter().zip(to) {
            let same = from.iter().zip(to).take_while(|(a, b)| a == b).count();
            gone.extend(&from[same..]);
            new.extend(&to[same..]);
        }
        let count = |axes: Vec<usize>| self.grid.count(&axes) as f64;
        let among = |some: &[usize], others: &[usize], both: bool| -> Vec<usize> {
            some.iter().copied().filter(|axis| others.contains(axis) == both).collect()
        };
        let Speeds { link, start, memory, .. } = *self.speeds;
        // Taking a part of what is there costs nothing, and first.
        let known = [&gone[..], folded].concat();
        let mut held = bytes / count(from.concat()) / count(among(&new, &known, false));
        let mut seconds = 0.0;
        let mut send = |axes: Vec<usize>, share: fn(f64) -> f64, held: f64| {
            let devices = self.grid.count(&axes) as f64;
            if devices > 1.0 {
                seconds += start + held * share(devices) / link;
            }
            devices
        };
        held /= send(among(folded, &new, true), |devices| 1.0 - 1.0 / devices, held);
        send(among(folded, &new, false), |devices| 2.0 * (1.0 - 1.0 / devices), held);
        send(among(&gone, &new, true), |devices| 1.0 - 1.0 / devices, held);
        held *= send(among(&gone, &new, false), |devices| devices - 1.0, held);
        seconds + held / memory
    }
}
