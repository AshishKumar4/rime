//! How each tensor of a program is split, and which part of each operation each device does.
//!
//! What the program says is kept. An axis of the mesh gets to other tensors through operations whose rules put their
//! dimensions together with one that is split over it, and nowhere else. Of all the places that an axis can get to so,
//! those are taken that have the program done in the least time: its work, by what each device reads, writes and
//! multiplies, and its exchanges, by what each device sends. Axes are placed one after the other, each at the least cost
//! given the others ([`pbqp`](super::pbqp)), until none has a better place.
//!
//! An axis can also be one along which devices have shares of a tensor's elements, whose sums they are, as those have that
//! each multiply a part of two matrices. Shares can be added up later, at once with all that was added to them before:
//! after a loop that sums gradients, and not in each of its turns.
//!
//! Any choice is right, since what has to be exchanged for it is ([`lower`](super::lower)). Only the time depends on it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use rime_facts::TargetSm;
use rime_facts::catalog::{TargetSpec, peer_link_rate, pinned_facts_for, target_by_sku, target_for_sm};

use super::pbqp::Choices;
use super::rules::{Dims, Floats, Role, Rule, rule, shares};
use crate::Error;
use crate::compile::Target;
use crate::exchange::reduced_as;
use crate::flat::{constants, counted, steady, turns};
use crate::number::Element;
use crate::program::{Binary, Body, Node, Op, Program, Shape, Value};
use crate::sharding::{Axis, Grid, Sharding};

/// The axes, by their numbers in the grid, over which each dimension of a tensor is split. Neighbouring parts are next
/// to each other along the last.
pub(super) type Spec = Vec<Vec<usize>>;

/// What devices have of a tensor.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Held {
    pub(super) dims: Spec,
    /// The axes along which each has only a share of every element of its part, and what makes the element of them. Only
    /// sums are ever left so.
    pub(super) shares: BTreeMap<usize, Binary>,
}

/// Where an axis is in a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum At {
    /// The dimension is split over it.
    Dim(usize),
    /// Devices along it have shares to be added up.
    Shares,
}

/// How devices divide an operation.
#[derive(Clone, Debug, Default)]
pub(super) struct Division {
    /// The axes over which they split each factor of its rule.
    pub(super) along: Vec<Vec<usize>>,
    /// The axes along which each device does all of it, for its shares of some operands, with the choice of these among
    /// those that the rule has.
    shares: BTreeMap<usize, usize>,
}

/// What an axis is for an operation: one over which a factor is split, or one along which operands are shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Over {
    Factor(usize),
    Shares(usize),
}

/// Values that are split alike, such as the state of a loop in all its turns.
#[derive(Clone, Debug)]
pub(super) struct Class {
    pub(super) shape: Shape,
    pub(super) held: Held,
    /// How many of the axes of each dimension are given, which are its first.
    given: Vec<usize>,
    /// The dimensions that may be split further.
    open: Vec<bool>,
    /// Whether devices may have shares of it.
    may_share: bool,
    /// Shares inferred at a higher user priority.
    fixed_shares: BTreeSet<usize>,
    /// Axes that it is not split over.
    barred: BTreeSet<usize>,
    /// How often it is another. As often, at most, it is exchanged.
    times: f64,
    /// Of a value that a turn of a loop computes of nothing but its count and what the loop leaves as it is: that loop's
    /// turn, and how many turns it takes. Such a value is gathered during the turn before ([`crate::next`]), so that
    /// only the first exchange of it and what the turn's own work does not hide are waited for.
    ahead: Option<(usize, f64)>,
}

#[derive(Clone, Debug)]
struct Matrix {
    rows: std::ops::Range<usize>,
    result_dims: Vec<u64>,
}

/// An operation, and how often it is done.
#[derive(Clone, Debug)]
pub(super) struct Site {
    /// Its body, and its place in that.
    place: (usize, usize),
    pub(super) rule: Rule,
    /// The classes of its operands, then of its results.
    tensors: Vec<usize>,
    pub(super) division: Division,
    barred: BTreeSet<usize>,
    times: f64,
    /// What all devices together multiply and add.
    products: f64,
    /// Row dimensions and full result extents of a tensor-core candidate's result.
    /// Dimensions before `rows` are batch/groups, after them columns.
    matrix: Option<Matrix>,
    /// `(wide, narrow)` element pair for a narrow (`Bf16`/`F16`) `Op::Grouped` whose folded
    /// partial sums and reduction stay in `wide` (`F32`) before narrowing once (`folded_result_element`).
    widen_folded: Option<(Element, Element)>,
    /// How large each tensor is.
    bytes: Vec<f64>,
}

/// A value that becomes another, which is the same tensor. Each may be the part that a device has along some axes, which
/// come before those of its class.
#[derive(Clone, Debug)]
struct Flow {
    from: (usize, Held),
    to: (usize, Held),
    /// Whether the resharding exchange may execute in `from`'s defining scope (`true`) or must
    /// run in `to`'s own scope after a barrier (`false`).
    hoistable: bool,
    /// Allowed sharding-propagation directions across this edge (`sdy.propagation_barrier`).
    forward: bool,
    backward: bool,
}

impl Class {
    fn fixed(&self, axis: usize) -> Option<At> {
        if self.fixed_shares.contains(&axis) || !self.may_share && self.held.shares.contains_key(&axis) {
            return Some(At::Shares);
        }
        self.held.dims.iter().zip(&self.given)
            .position(|(axes, n)| axes[..*n].contains(&axis)).map(At::Dim)
    }
}

/// Compact per-class reachability bitmasks across mesh axes (every valid `Grid` has `<= 31` modes
/// because `devices: u32` and every mode has `shape >= 2`).
struct Reach {
    offsets: Vec<usize>,
    dims: Vec<u32>,
    shares: Vec<u32>,
    any: Vec<u32>,
    used: u32,
}

impl Reach {
    fn new(classes: &[Class]) -> Self {
        let mut offsets = Vec::with_capacity(classes.len() + 1);
        let mut total_dims = 0usize;
        for class in classes {
            offsets.push(total_dims);
            total_dims += class.shape.dims.len();
        }
        offsets.push(total_dims);
        Self {
            offsets,
            dims: vec![0; total_dims],
            shares: vec![0; classes.len()],
            any: vec![0; classes.len()],
            used: 0,
        }
    }

    fn insert(&mut self, class: usize, at: At, axis: usize) -> bool {
        let bit = 1u32 << axis;
        let slot = match at {
            At::Dim(dim) => &mut self.dims[self.offsets[class] + dim],
            At::Shares => &mut self.shares[class],
        };
        if (*slot & bit) != 0 {
            return false;
        }
        *slot |= bit;
        self.any[class] |= bit;
        self.used |= bit;
        true
    }

    fn has_dim(&self, class: usize, dim: usize, axis: usize) -> bool {
        (self.dims[self.offsets[class] + dim] & (1u32 << axis)) != 0
    }

    fn has_shares(&self, class: usize, axis: usize) -> bool {
        (self.shares[class] & (1u32 << axis)) != 0
    }

    fn has_axis(&self, class: usize, axis: usize) -> bool {
        (self.any[class] & (1u32 << axis)) != 0
    }
}

impl Held {
    pub(super) fn whole(rank: usize) -> Self {
        Self { dims: vec![Vec::new(); rank], ..Self::default() }
    }

    fn is_whole(&self) -> bool {
        self.shares.is_empty() && self.dims.iter().all(Vec::is_empty)
    }

    fn has_axis(&self, axis: usize) -> bool {
        self.shares.contains_key(&axis) || self.dims.iter().any(|axes| axes.contains(&axis))
    }

    fn has_kept_shares(&self, to: &Self) -> bool {
        self.shares.iter().any(|(axis, by)| to.shares.get(axis) == Some(by))
    }

    /// The same of a tensor of which that one is the part that a device has along the axes `own`.
    pub(super) fn inside(&self, own: &Self) -> Self {
        let dims = own.dims.iter().zip(&self.dims).map(|(first, then)| [&first[..], then].concat()).collect();
        let mut shares = self.shares.clone();
        shares.extend(&own.shares);
        Self { dims, shares }
    }

    /// Those of its shares that are the same in `to`.
    pub(super) fn kept(&self, to: &Self) -> BTreeMap<usize, Binary> {
        self.shares.iter().filter(|(axis, by)| to.shares.get(axis) == Some(by)).map(|(axis, by)| (*axis, *by)).collect()
    }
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
    /// Rank-local outputs already are distinct summands on these
    /// axes. They are part of the return contract only, not a request
    /// for the compiler to split one replicated value into summands.
    pub(super) contributions: BTreeMap<usize, Vec<usize>>,
    /// A local result cannot be sent to another device to change its
    /// mesh order. Instead index that device's own value by the tile
    /// the caller requests. Empty orders are already in place.
    pub(super) local_results: BTreeMap<usize, Vec<u32>>,
    /// Where each axis comes among those of one dimension, where nothing says.
    order: Vec<usize>,
    /// User priorities of explicit dimensions, omitting priority zero.
    priorities: BTreeMap<(usize, usize), u64>,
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
#[derive(Clone, Debug)]
pub(crate) struct Speeds {
    pub(crate) memory: f64,
    pub(crate) products: f64,
    /// The operations each second of the device's own cores, a multiply and add as one.
    pub(crate) cores: f64,
    /// The bytes a second that each way of a link between two devices carries, as rime-facts has it of their kind.
    pub(crate) link: f64,
    /// That of the links along each axis that the program says it of, as its caller measured them.
    pub(crate) links: Vec<(Vec<u32>, f64)>,
    pub(crate) start: f64,
}

impl Speeds {
    /// Fraction of a uniformly distributed result arriving from other
    /// devices. Each receiver supplies its own interval locally.
    pub(crate) fn remote(devices: f64) -> f64 {
        (devices - 1.0) / devices
    }

    /// Online compilation knows the actual card. Offline targets may
    /// name just an architecture. The definition interpreter models a B200.
    pub(crate) fn of(target: &Target, links: &[(Vec<u32>, f64)]) -> Self {
        let sm = target.device.map_or(Some(TargetSm::Sm100a), |device| device.to_target_sm());
        // The ISA used by a card's facts describes its hardware even
        // when the executable uses only the base instruction set.
        let exact = target.sku().and_then(|sku| {
            let isa = pinned_facts_for(&sku).and_then(|p| p.target_isa.as_deref()).or_else(|| sm?.ptx_arch_name())?;
            target_by_sku(&sku, isa).ok()
        });
        let part = exact.or_else(|| target_for_sm(sm?).ok());
        let rate = |of: fn(&TargetSpec) -> Option<f64>| part.as_ref().and_then(of).unwrap_or(f64::INFINITY);
        // A peak counts a product and a sum as two. Use the actual SM
        // count even on a partition of a card.
        let active = target.device.map(|d| d.sm_count).filter(|count| *count > 0);
        let cores = part.as_ref().and_then(|facts| {
            let per_clock = facts.architecture().rates.vector_per_clock?;
            let count = active.or_else(|| facts.multiprocessors.map(|n| n.get()))?;
            Some(per_clock * f64::from(count) * facts.clock_hz? / 2.0)
        }).unwrap_or(f64::INFINITY);
        let products = part.as_ref().and_then(|facts| {
            let fraction = active.zip(facts.multiprocessors)
                .map_or(1.0, |(n, all)| f64::from(n) / f64::from(all.get()));
            Some(facts.bf16_peak()? * fraction / 2.0)
        }).unwrap_or(cores);
        let context = rime_facts::quote::PlanningContext::current();
        let measured = context.profile().filter(|p| target.sku().is_some_and(|sku| sku.eq_ignore_ascii_case(p.sku())));
        // NCCL's baseLatencies in src/tuning/cost_model.cc give 7 to 14 us.
        Self {
            memory: rate(|facts| facts.memory_bandwidth.or_else(|| facts.memory_rate()))
                * measured.map_or(1.0, |p| p.dram_scale()),
            products: products * measured.map_or(1.0, |p| p.tensor_scale()),
            cores: cores * measured.map_or(1.0, |p| p.clock_scale()),
            link: peer_link_rate(&target.model).unwrap_or_else(|| rate(TargetSpec::peer_link_rate)),
            links: links.to_vec(),
            start: 1e-5,
        }
    }

    /// How much the slowest link can send while another exchange starts.
    pub(crate) fn sent_at_start(&self) -> u64 {
        (self.slowest() * self.start) as u64
    }

    /// A measured link belongs to the physical ranks in the caller's
    /// mesh. A new basis can cross several original coordinates at once.
    pub(crate) fn link_rate(&self, groups: &[Vec<u32>]) -> f64 {
        self.links.iter().filter_map(|(axis, speed)| {
            let n = axis.len();
            if n == 0 {
                return None;
            }
            let crosses = groups.iter().any(|g| {
                g.windows(2).any(|pair| axis[pair[0] as usize % n] != axis[pair[1] as usize % n])
            });
            crosses.then_some(*speed)
        }).reduce(f64::min).unwrap_or(self.link)
    }

    /// The bytes a second of the slowest link that an exchange may go over, where nothing says which: of those the
    /// program says, which its caller measured, or else the devices' own.
    pub(crate) fn slowest(&self) -> f64 {
        self.links.iter().map(|(_, speed)| *speed).reduce(f64::min).unwrap_or(self.link)
    }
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
            layout.classes[class].may_share = false;
            match &param.sharding {
                Some(sharding) => layout.give(class, sharding, grid, &[])?,
                None if !(open.inputs)(nth) => layout.classes[class].open.fill(false),
                None => {}
            }
        }
        let reader = Reader { program, grid, fixed: constants(program), floats: Floats::of(program) };
        reader.body(&mut layout, main.body, &BTreeSet::new(), 1.0)?;
        for (nth, (sharding, value)) in main.results.iter().zip(&body.results).enumerate() {
            let to = layout.another(program.values[*value].clone(), &BTreeSet::new(), 1.0);
            layout.classes[to].may_share = false;
            match sharding {
                Some(sharding) => layout.give(to, sharding, grid, &[])?,
                None if !(open.outputs)(nth) => layout.classes[to].open.fill(false),
                None => {}
            }
            layout.flow(layout.of[value], to);
            layout.results.push(to);
        }
        Ok(layout)
    }

    fn another(&mut self, shape: Shape, barred: &BTreeSet<usize>, times: f64) -> usize {
        let rank = shape.dims.len();
        let may_share = shape.element != Element::Pred && reduced_as(shape.element, Binary::Add).is_some();
        self.classes.push(Class {
            shape,
            held: Held::whole(rank),
            given: vec![0; rank],
            open: vec![true; rank],
            may_share,
            fixed_shares: BTreeSet::new(),
            barred: barred.clone(),
            times,
            ahead: None,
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
        for (dim, part) in sharding.dims.iter().enumerate() {
            if part.priority != 0 { self.priorities.insert((class, dim), part.priority); }
        }
        let class = &mut self.classes[class];
        if sharding.dims.len() != class.shape.dims.len() {
            return Err(Error::invalid(format!("a tensor of {:?} is to be split otherwise", class.shape.dims)));
        }
        let is_free = |axis: &&Axis| !manual.iter().any(|manual| axis.is_in(*manual));
        for (nth, dim) in sharding.dims.iter().enumerate() {
            let axes: Vec<usize> = dim.axes.iter().filter(is_free).flat_map(|axis| grid.along(*axis)).collect();
            let fits = (0..=axes.len()).rev().find(|count| class.shape.dims[nth].is_multiple_of(grid.count(&axes[..*count])));
            class.held.dims[nth] = axes[..fits.unwrap_or(0)].to_vec();
            class.given[nth] = class.held.dims[nth].len();
            class.open[nth] = dim.open;
        }
        class.may_share = false;
        class.held.shares = sharding.unreduced.iter().filter(is_free)
            .flat_map(|axis| grid.along(*axis)).map(|axis| (axis, Binary::Add)).collect();
        class.barred.extend(sharding.replicated.iter().chain(&sharding.manual).filter(is_free).flat_map(|axis| grid.along(*axis)));
        Ok(())
    }

    fn flow(&mut self, from: usize, to: usize) {
        let none = Held::whole(self.classes[from].shape.dims.len());
        self.flows.push(Flow {
            from: (from, none.clone()),
            to: (to, none),
            hoistable: true,
            forward: true,
            backward: true,
        });
    }

    fn fenced_flow(&mut self, from: usize, to: usize) {
        let none = Held::whole(self.classes[from].shape.dims.len());
        self.flows.push(Flow {
            from: (from, none.clone()),
            to: (to, none),
            hoistable: false,
            forward: true,
            backward: true,
        });
    }

    fn directed_flow(&mut self, from: usize, to: usize, forward: bool, backward: bool) {
        let none = Held::whole(self.classes[from].shape.dims.len());
        self.flows.push(Flow { from: (from, none.clone()), to: (to, none), hoistable: true, forward, backward });
    }

    /// A native SPMD tensor is a different logical value on ranks
    /// that disagree. Splitting a consumer across such an axis would
    /// assemble pieces of different values. Propagate through state
    /// cycles and branch decisions, stopping where an exchange makes
    /// the result equal across an entire line of the grid.
    pub(super) fn rank_local(
        &mut self, program: &Program, grid: &Grid, local_inputs: &BTreeSet<usize>, moved: &super::Moved,
    ) -> Result<(), Error> {
        let main = program.body_of(program.main);
        let mut next = vec![Vec::new(); self.classes.len()];
        for flow in &self.flows { next[flow.from.0].push(flow.to.0); }
        for body in super::live(program) {
            for node in &program.bodies[body].nodes {
                let control = match node.op {
                    Op::Case { .. } => node.operands[0],
                    Op::While { condition, .. } => program.bodies[condition].results[0],
                    _ => continue,
                };
                if let Some(&condition) = self.of.get(&control) {
                    next[condition].extend(node.results.iter().filter_map(|v| self.of.get(v).copied()));
                }
            }
        }
        let mut groups = vec![vec![0; grid.devices as usize]; self.classes.len()];
        let distinct: Vec<_> = (0..grid.devices).collect();
        let mut open = Vec::new();
        for &i in local_inputs {
            let s = program.main().params[i].sharding.as_ref();
            let ranks = if let Some(s) = s.filter(|s| !s.manual.is_empty()) {
                let axes: Vec<_> = s.manual.iter().flat_map(|&a| grid.along(a)).collect();
                grid.places(&axes).into_iter().map(|n| n as u32).collect()
            } else {
                distinct.clone()
            };
            open.push((self.of[&main.args[i]], ranks));
        }
        for site in &self.sites {
            let node = &program.bodies[site.place.0].nodes[site.place.1];
            let (reads, writes) = site.tensors.split_at(node.operands.len());
            let partition = match &node.op {
                Op::PartitionId | Op::Recv { .. } | Op::CustomCall(_) => distinct.clone(),
                Op::Exchange(what) if !what.is_uniform_cross_replica(grid.devices) => {
                    let recv = crate::alike::received(what, program.devices());
                    if program.replicas == 1 {
                        recv
                    } else {
                        let p = grid.devices;
                        crate::alike::by((0..p).map(|part| {
                            (0..program.replicas).map(|r| recv[(r * p + part) as usize]).collect::<Vec<_>>()
                        }))
                    }
                }
                _ => {
                    for &class in reads { next[class].extend_from_slice(writes); }
                    continue;
                }
            };
            open.extend(writes.iter().map(|&class| (class, partition.clone())));
        }
        // Refine the equivalence classes of physical ranks, independent
        // of which mesh will ultimately project the value.
        while let Some((class, incoming)) = open.pop() {
            let merged = crate::alike::both(incoming, &groups[class]);
            if groups[class] != merged {
                open.extend(next[class].iter().map(|&c| (c, merged.clone())));
                groups[class] = merged;
            }
        }
        let outputs: BTreeMap<_, _> = self.results.iter().copied().enumerate()
            .filter(|&(_, class)| groups[class].iter().any(|&group| group != 0))
            .map(|(nth, class)| (class, nth)).collect();
        self.local_results.extend(outputs.iter().map(|(&class, &nth)| (class, moved.result_order(nth, false))));
        for axis in 0..grid.layout.modes.len() {
            let lines = grid.groups(&[axis]);
            let mut varies = vec![false; self.classes.len()];
            for (class, group) in groups.iter().enumerate() {
                let differs = |i: u32, j: u32| group[i as usize] != group[j as usize];
                let different = lines.iter().any(|line| line.windows(2).any(|pair| differs(pair[0], pair[1])));
                if let Some(&nth) = outputs.get(&class) {
                    if self.classes[class].fixed(axis) == Some(At::Shares) {
                        let caller = moved.result_order(nth, true);
                        let physical = if caller.is_empty() { different } else {
                            lines.iter().any(|line| line.windows(2).any(|p| differs(caller[p[0] as usize], caller[p[1] as usize])))
                        };
                        if physical {
                            self.classes[class].held.shares.remove(&axis);
                            self.contributions.entry(class).or_default().push(axis);
                            self.classes[class].barred.insert(axis);
                        }
                    }
                } else if different && self.classes[class].fixed(axis).is_some() {
                    return Err(Error::invalid(format!(
                        "a rank-local value of shape {:?} cannot share a sharding across ranks {lines:?}",
                        self.classes[class].shape.dims,
                    )));
                }
                varies[class] = different;
                if different { self.classes[class].barred.insert(axis); }
            }
            for site in &mut self.sites {
                if site.tensors.iter().any(|&class| varies[class]) {
                    site.barred.insert(axis);
                }
            }
        }
        Ok(())
    }

    /// Where the axes that are given can get to, by class.
    fn reach(&self, grid: &Grid, priority: u64) -> Result<Reach, Again> {
        assert!(grid.layout.modes.len() <= 32, "mesh axis count exceeds u32 bitmask capacity");
        let mut reach = Reach::new(&self.classes);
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
            open.extend(of.held.shares.keys().map(|&axis| (class, At::Shares, axis)));
            for (dim, axes) in of.held.dims.iter().enumerate() {
                open.extend(axes[..of.given[dim]].iter().map(|axis| (class, At::Dim(dim), *axis)));
            }
        }
        // What a device has of its own on one side is a part of the tensor on the other.
        for Flow { from: (from, before), to: (to, after), forward, backward, .. } in &self.flows {
            for (allowed, class, own) in [(*forward, *to, before), (*backward, *from, after)] {
                if !allowed {
                    continue;
                }
                let dims = own.dims.iter().enumerate();
                open.extend(dims.flat_map(|(dim, axes)| axes.iter().map(move |axis| (class, At::Dim(dim), *axis))));
                open.extend(own.shares.keys().map(|&axis| (class, At::Shares, axis)));
            }
        }
        while let Some((class, at, axis)) = open.pop() {
            if let At::Dim(dim) = at
                && self.priorities.get(&(class, dim)).is_some_and(|&level| level > priority)
            {
                continue;
            }
            if !self.may(class, at, axis, grid) || !reach.insert(class, at, axis) {
                continue;
            }
            for nth in &near[class].1 {
                let flow = &self.flows[*nth];
                if flow.from.0 == class && flow.forward {
                    open.push((flow.to.0, at, axis));
                }
                if flow.to.0 == class && flow.backward {
                    open.push((flow.from.0, at, axis));
                }
            }
            let size = grid.layout.modes[axis].shape;
            for nth in &near[class].0 {
                let site = &self.sites[*nth];
                if site.barred.contains(&axis) {
                    continue;
                }
                let dim = match at {
                    At::Dim(dim) => dim,
                    At::Shares => {
                        let with = (0..site.rule.shares.len()).filter(|nth| site.sharing(*nth).any(|own| own == class));
                        open.extend(with.flat_map(|nth| site.sharing(nth)).map(|other| (other, at, axis)));
                        continue;
                    }
                };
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
                            open.extend(with.map(|(dim, _)| (*other, At::Dim(dim), axis)));
                        }
                        if site.rule.factors[*factor].role == Role::Fold {
                            let results = site.tensors[site.rule.operands.len()..].iter().zip(&site.rule.by);
                            let sums = results.filter(|(_, by)| **by == Binary::Add);
                            open.extend(sums.map(|(result, _)| (*result, At::Shares, axis)));
                        }
                    }
                }
            }
        }
        if apart.is_empty() { Ok(reach) } else { Err(Again::Composites(apart)) }
    }

    /// Whether `class` may have `axis` there, as far as itself goes.
    fn may(&self, class: usize, at: At, axis: usize, grid: &Grid) -> bool {
        let of = &self.classes[class];
        if let Some(fixed) = of.fixed(axis) { return fixed == at; }
        if of.barred.contains(&axis) { return false; }
        match at {
            At::Dim(dim) => of.open[dim] && of.shape.dims[dim].is_multiple_of(grid.layout.modes[axis].shape),
            At::Shares => of.may_share,
        }
    }

    /// Whether something made before a loop is exchanged once for all of its turns, which could be done in each instead.
    pub(super) fn hoists(&self) -> bool {
        self.sites.iter().any(|site| {
            (0..site.rule.operands.len()).any(|nth| {
                let class = &self.classes[site.tensors[nth]];
                class.times < site.times && class.held != site.needs(nth, &site.division)
            })
        })
    }

    pub(super) fn settle(&mut self, grid: &Grid, speeds: &Speeds, hoist: bool) -> Result<(), Again> {
        // What a turn of each loop does besides what it computes of its count alone, which is what hides the exchanges of
        // that: all devices' work, split evenly, the same however it ends up split, so that there is one sum to make least.
        let mut hidden: HashMap<usize, f64> = HashMap::new();
        let links = (0..grid.layout.modes.len()).map(|axis| {
            if speeds.links.is_empty() { speeds.link } else { speeds.link_rate(&grid.groups(&[axis])) }
        }).collect();
        let whole = Costs { grid, speeds, links, hoist, hidden: HashMap::new() };
        for site in &self.sites {
            let results = &site.tensors[site.rule.operands.len()..];
            if results.iter().any(|class| self.classes[*class].ahead.is_none()) {
                let work = whole.work(site, &vec![Vec::new(); site.rule.factors.len()], 1.0) / f64::from(grid.devices);
                *hidden.entry(site.place.0).or_default() += if work.is_finite() { work } else { 0.0 };
            }
        }
        let costs = Costs { hidden, ..whole };
        // Shardy propagates user priorities incrementally. Later
        // explicit constraints are reserved by give but cannot seed
        // a placement until their turn. Keep earlier inferred prefixes.
        let levels = self.priorities.values().copied().collect::<BTreeSet<_>>();
        for level in std::iter::once(0).chain(levels) {
            if level != 0 {
                for class in &mut self.classes {
                    for (n, axes) in class.given.iter_mut().zip(&class.held.dims) { *n = axes.len(); }
                    class.fixed_shares.extend(class.held.shares.keys().copied());
                }
            }
            let reach = self.reach(grid, level)?;
            let used = reach.used;
            loop {
                let mut better = false;
                let mut mask = used;
                while mask != 0 {
                    let axis = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    better |= self.place(axis, &reach, &costs);
                }
                if !better { break; }
            }
        }
        Ok(())
    }

    /// What devices can hold of `class` for `axis`, first every place where it splits something.
    fn held_choices(&self, class: usize, axis: usize, reach: &Reach, grid: &Grid) -> Vec<Held> {
        let of = &self.classes[class];
        if of.fixed(axis).is_some() {
            return vec![of.held.clone()];
        }
        let mut base = of.held.clone();
        base.dims.iter_mut().for_each(|axes| axes.retain(|other| *other != axis));
        base.shares.remove(&axis);
        let mut out = Vec::new();
        let axis_size = grid.layout.modes[axis].shape;
        for dim in 0..of.given.len() {
            if !reach.has_dim(class, dim, axis) {
                continue;
            }
            if !of.shape.dims[dim].is_multiple_of(grid.count(&base.dims[dim]) * axis_size) {
                continue;
            }
            let mut held = base.clone();
            held.dims[dim].push(axis);
            held.dims[dim][of.given[dim]..].sort_by_key(|a| self.order[*a]);
            out.push(held);
        }
        if reach.has_shares(class, axis) {
            let mut held = base.clone();
            held.shares.insert(axis, Binary::Add);
            out.push(held);
        }
        out.push(base);
        out
    }

    /// The division of `site` with `axis` over that and nothing else.
    fn divided(&self, site: &Site, axis: usize, over: Option<Over>) -> Division {
        let Division { mut along, mut shares } = site.division.clone();
        along.iter_mut().for_each(|axes| axes.retain(|other| *other != axis));
        shares.remove(&axis);
        match over {
            Some(Over::Factor(factor)) => {
                along[factor].push(axis);
                along[factor].sort_by_key(|axis| self.order[*axis]);
            }
            Some(Over::Shares(nth)) => {
                shares.insert(axis, nth);
            }
            None => {}
        }
        Division { along, shares }
    }

    /// Puts `axis` where it costs the least, and says whether that is less than before.
    fn place(&mut self, axis: usize, reach: &Reach, costs: &Costs<'_>) -> bool {
        let mut choices = Choices::default();
        let mut now = Vec::with_capacity(self.classes.len() + self.sites.len());
        let mut held_many: Vec<Option<Vec<Held>>> = Vec::with_capacity(self.classes.len());
        for (class, of) in self.classes.iter().enumerate() {
            if of.fixed(axis).is_some() || (!reach.has_axis(class, axis) && !of.held.has_axis(axis)) {
                held_many.push(None);
                choices.add(std::iter::once(0.0));
                now.push(0);
            } else {
                let options = self.held_choices(class, axis, reach, costs.grid);
                choices.add(std::iter::repeat_n(0.0, options.len()));
                now.push(options.iter().position(|held| *held == of.held).unwrap_or_default());
                held_many.push(Some(options));
            }
        }
        let class_held = |class: usize| -> &[Held] {
            match &held_many[class] {
                Some(v) => v.as_slice(),
                None => std::slice::from_ref(&self.classes[class].held),
            }
        };
        // How often an exchange of `class` that takes `seconds` is waited for, where it is done `times` times.
        let waited = |class: &Class, times: f64, seconds: f64| match class.ahead {
            Some((turn, count)) if seconds > 0.0 => {
                let hidden = costs.hidden.get(&turn).copied().unwrap_or_default();
                times / count * (1.0 + (count - 1.0) * (1.0 - hidden / seconds).max(0.0))
            }
            _ => times,
        };
        let mut overs = Vec::with_capacity(self.sites.len());
        let mut site_current = Vec::with_capacity(self.sites.len());
        let mut scratch_own: Vec<Held> = Vec::new();
        for site in &self.sites {
            let at = site.division.along.iter().position(|axes| axes.contains(&axis)).map(Over::Factor)
                .or_else(|| site.division.shares.get(&axis).copied().map(Over::Shares));
            site_current.push(at);
            let all: Vec<Option<Over>> = if site.barred.contains(&axis)
                || !site.tensors.iter().any(|&c| reach.has_axis(c, axis))
            {
                vec![None]
            } else {
                let can = |factor: &usize| {
                    let has = |(class, dims): (&usize, &Dims)| {
                        let with = dims.iter().enumerate().filter(|(_, factors)| factors.contains(factor));
                        with.into_iter().any(|(dim, _)| reach.has_dim(*class, dim, axis))
                    };
                    site.tensors.iter().zip(site.rule.tensors()).any(has)
                };
                let shares = |nth: &usize| site.sharing(*nth).any(|class| reach.has_shares(class, axis));
                let factors = (0..site.rule.factors.len()).filter(can).map(Over::Factor);
                let shares = (0..site.rule.shares.len()).filter(shares).map(Over::Shares);
                factors.chain(shares).map(Some).chain([None]).collect()
            };
            let owned_divisions: Vec<Division>;
            let divisions: &[Division] = if all.len() == 1 && at.is_none() {
                std::slice::from_ref(&site.division)
            } else {
                owned_divisions = all.iter().map(|over| self.divided(site, axis, *over)).collect();
                &owned_divisions
            };
            let inputs = site.rule.operands.len();
            if scratch_own.len() < divisions.len() {
                scratch_own.resize_with(divisions.len(), Held::default);
            }
            let one = choices.add(divisions.iter().map(|division| {
                let scale = if site.widen_folded.is_some() && site.rule.results.len() == 1 {
                    site.makes_into(0, division, &mut scratch_own[0]);
                    site.folded_result_scale(
                        division,
                        &scratch_own[0],
                        &self.classes[site.tensors[inputs]].held,
                    )
                } else {
                    1.0
                };
                site.times * costs.work(site, &division.along, scale)
            }));
            now.push(if all.len() == 1 && at.is_none() {
                0
            } else {
                all.iter().position(|over| *over == at).unwrap_or_default()
            });
            for (nth, class) in site.tensors.iter().enumerate() {
                let bytes = self.classes[*class].shape.bytes() as f64;
                for (slot, division) in scratch_own[..divisions.len()].iter_mut().zip(divisions) {
                    if nth < inputs {
                        site.needs_into(nth, division, slot);
                    } else {
                        site.makes_into(nth - inputs, division, slot);
                    }
                }
                let own_slice = &scratch_own[..divisions.len()];
                let class_options = class_held(*class);
                choices.pair(one, *class, |by, to| {
                    let theirs = &class_options[to];
                    let own_held = &own_slice[by];
                    let (from, to) = if nth < inputs { (theirs, own_held) } else { (own_held, theirs) };
                    // What is made before a loop is exchanged there once for all its turns, if that may be.
                    let once = self.classes[*class].times.min(site.times);
                    let times = if nth < inputs && costs.hoist { once } else { site.times };
                    let seconds = if nth < inputs {
                        costs.exchange(bytes, from, to)
                    } else {
                        costs.result_exchange(site, &divisions[by], bytes, from, to)
                    };
                    waited(&self.classes[*class], times, seconds) * seconds
                });
            }
            overs.push(all);
        }
        for Flow { from: (from, before), to: (to, after), hoistable, .. } in &self.flows {
            if from == to {
                continue;
            }
            let times = if *hoistable {
                self.classes[*from].times.min(self.classes[*to].times)
            } else {
                self.classes[*to].times
            };
            let before_whole = before.is_whole();
            let after_whole = after.is_whole();
            let before_count: u64 = if before_whole {
                1
            } else {
                before.dims.iter().flatten().map(|&a| costs.grid.layout.modes[a].shape).product()
            };
            let bytes = self.classes[*from].shape.bytes() as f64 * before_count as f64;
            let from_options = class_held(*from);
            let to_options = class_held(*to);
            let cost = |a: usize, b: usize| {
                let fa = if before_whole { Cow::Borrowed(&from_options[a]) } else { Cow::Owned(from_options[a].inside(before)) };
                let tb = if after_whole { Cow::Borrowed(&to_options[b]) } else { Cow::Owned(to_options[b].inside(after)) };
                times * costs.exchange(bytes, &fa, &tb)
            };
            choices.pair(*from, *to, cost);
        }
        let before = choices.total(&now);
        let (taken, after) = choices.solve_and_total();
        // Less by what is more than a rounding.
        if after >= before * (1.0 - 1e-9) {
            return false;
        }
        let (of_classes, of_sites) = taken.split_at(self.classes.len());
        for ((class, choice), held) in self.classes.iter_mut().zip(of_classes).zip(held_many) {
            if let Some(options) = held {
                class.held.clone_from(&options[*choice]);
            }
        }
        for nth in 0..self.sites.len() {
            let chosen = overs[nth][of_sites[nth]];
            if chosen != site_current[nth] {
                self.sites[nth].division = self.divided(&self.sites[nth], axis, chosen);
            }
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

/// How a tensor whose dimensions are the factors `dims` is split where each of those is along `along`.
pub(super) fn spec(dims: &Dims, along: &[Vec<usize>]) -> Spec {
    let mut out = Vec::with_capacity(dims.len());
    spec_into(dims, along, &mut out);
    out
}

fn spec_into(dims: &Dims, along: &[Vec<usize>], out: &mut Spec) {
    out.resize_with(dims.len(), Vec::new);
    out.truncate(dims.len());
    for (dst, factors) in out.iter_mut().zip(dims) {
        dst.clear();
        for &factor in factors {
            dst.extend_from_slice(&along[factor]);
        }
    }
}

impl Site {
    fn needs_into(&self, nth: usize, division: &Division, out: &mut Held) {
        spec_into(&self.rule.operands[nth], &division.along, &mut out.dims);
        out.shares.clear();
        for (&axis, &of) in &division.shares {
            if self.rule.shares[of].contains(&nth) {
                out.shares.insert(axis, Binary::Add);
            }
        }
    }

    /// What a device needs of the operand `nth` in `division`.
    pub(super) fn needs(&self, nth: usize, division: &Division) -> Held {
        let mut out = Held::default();
        self.needs_into(nth, division, &mut out);
        out
    }

    /// The axes over which devices have only a part of each result's elements to fold or to look up.
    fn folded(&self, division: &Division) -> impl Iterator<Item = usize> {
        let folds = self.rule.factors.iter().zip(&division.along);
        let folds = folds.filter(|(factor, _)| matches!(factor.role, Role::Fold | Role::Look));
        folds.flat_map(|(_, axes)| axes).copied()
    }

    /// Whether there are such axes.
    pub(super) fn folds(&self, division: &Division) -> bool {
        self.folded(division).next().is_some()
    }

    fn folded_result_pair(&self, division: &Division, from: &Held, to: &Held) -> Option<(Element, Element)> {
        self.widen_folded.filter(|_| self.folds(division) && !from.has_kept_shares(to))
    }

    /// Wider element type (`F32`) used by a narrow (`Bf16`/`F16`) `Op::Grouped` when `division`
    /// folds contracted axes into a reduced target (`from.kept(to).is_empty()`), shared between
    /// PBQP cost pricing and lowering.
    pub(super) fn folded_result_element(&self, division: &Division, from: &Held, to: &Held) -> Option<Element> {
        self.folded_result_pair(division, from, to).map(|(wide, _)| wide)
    }

    fn folded_result_scale(&self, division: &Division, from: &Held, to: &Held) -> f64 {
        self.folded_result_pair(division, from, to)
            .map_or(1.0, |(wide, narrow)| wide.bytes() as f64 / narrow.bytes() as f64)
    }

    fn makes_into(&self, nth: usize, division: &Division, out: &mut Held) {
        spec_into(&self.rule.results[nth], &division.along, &mut out.dims);
        out.shares.clear();
        for axis in self.folded(division) {
            out.shares.insert(axis, self.rule.by[nth]);
        }
        for &axis in division.shares.keys() {
            out.shares.insert(axis, Binary::Add);
        }
    }

    /// What a device makes of the result `nth` in `division`.
    pub(super) fn makes(&self, nth: usize, division: &Division) -> Held {
        let mut out = Held::default();
        self.makes_into(nth, division, &mut out);
        out
    }

    /// The classes of the operands that are shares together by the choice `nth` of the rule, and those of all results.
    fn sharing(&self, nth: usize) -> impl Iterator<Item = usize> {
        let operands = self.rule.shares[nth].iter().copied();
        operands.chain(self.rule.operands.len()..self.tensors.len()).map(|nth| self.tensors[nth])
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
    for node in super::live(program).into_iter().flat_map(|body| &program.bodies[body].nodes) {
        match &node.op {
            Op::Constrain(sharding) => add(sharding),
            Op::Manual { inputs, outputs, .. } => inputs.iter().chain(outputs).for_each(&mut add),
            _ => {}
        }
    }
    main.results.iter().flatten().for_each(&mut add);
    let mut places = vec![usize::MAX; grid.layout.modes.len()];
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
    floats: Floats,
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
                    // Only a loop of two turns or more has a turn before another to gather in.
                    let counted = counted(program, (*condition, *body), &node.operands, &self.fixed);
                    if let Some(counted) = counted.filter(|counted| counted.turns >= 2) {
                        for value in steady(&program.bodies[*body], counted.nth) {
                            let class = layout.class(program, value, barred, times * count);
                            layout.classes[class].ahead = Some((*body, count));
                        }
                    }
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
                    let own: Vec<Axis> = barred.iter().map(|axis| self.grid.axis(*axis)).collect();
                    layout.give(to, sharding, self.grid, &own)?;
                    layout.flow(from, to);
                }
                Op::PropagationBarrier { forward, backward } => {
                    let from = layout.class(program, node.operands[0], barred, times);
                    let to = layout.class(program, node.results[0], barred, times);
                    layout.directed_flow(from, to, *forward, *backward);
                }
                Op::Barrier => {
                    // A scheduling fence carries each operand independently with its own sharding
                    // and unreduced shares, avoiding the single-factor-per-axis site constraint.
                    // Any resharding runs after the barrier in its own scope, never hoisted ahead.
                    for (&operand, &result) in node.operands.iter().zip(&node.results) {
                        let from = layout.class(program, operand, barred, times);
                        let to = layout.class(program, result, barred, times);
                        layout.fenced_flow(from, to);
                    }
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
                        let none = Held::whole(sharding.dims.len());
                        layout.flows.push(Flow {
                            from: (from, none),
                            to: (to, given(sharding)),
                            hoistable: true,
                            forward: true,
                            backward: true,
                        });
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
                        let none = Held::whole(sharding.dims.len());
                        layout.flows.push(Flow {
                            from: (said, given(sharding)),
                            to: (to, none),
                            hoistable: true,
                            forward: true,
                            backward: true,
                        });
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
        let tensors: Vec<usize> = values.map(|value| layout.class(program, *value, barred, times)).collect();
        let mut rule = rule(program, node);
        rule.shares = shares(program, node, &rule.by, &self.floats);
        let (products, matrix, widen_folded) = match &node.op {
            Op::Dot(dot) => {
                let [a, b, to] = [node.operands[0], node.operands[1], node.results[0]].map(|v| &program.values[v]);
                let types = crate::composed::device_dot_types(dot, [a.element, b.element, to.element]);
                let matrix = crate::kernel::tensor_arithmetic(dot, types)
                    .then(|| Matrix { rows: dot.batch.len()..a.dims.len() - dot.contract.len(), result_dims: to.dims.clone() });
                (dot.products(a, to), matrix, None)
            }
            Op::Grouped(kind) => {
                use crate::program::Grouped;
                let [a, b, to] = [node.operands[0], node.operands[1], node.results[0]].map(|v| &program.values[v]);
                // A narrow (`Bf16`/`F16`) folded grouped product reduces its F32 partials and
                // narrows once at the product, never carrying rounded narrow shares downstream.
                let widen_folded = matches!(to.element, Element::Bf16 | Element::F16).then(|| {
                    layout.classes[tensors[node.operands.len()]].may_share = false;
                    (Element::F32, to.element)
                });
                let (m, n, k, rows) = match kind {
                    Grouped::Forward => (a.dims[0], b.dims[2], a.dims[1], 0..1),
                    Grouped::Input => (a.dims[0], b.dims[1], a.dims[1], 0..1),
                    Grouped::Weight => (a.dims[0], b.dims[1], a.dims[1], 1..2),
                };
                let tensor = a.element == b.element
                    && matches!(a.element, Element::Bf16 | Element::F16 | Element::F32)
                    && matches!(to.element, Element::Bf16 | Element::F16 | Element::F32);
                let matrix = tensor.then(|| Matrix { rows, result_dims: to.dims.clone() });
                ((m as f64) * (n as f64) * (k as f64), matrix, widen_folded)
            }
            _ => (0.0, None, None),
        };
        let division = Division { along: vec![Vec::new(); rule.factors.len()], shares: BTreeMap::new() };
        let bytes = node.operands.iter().chain(&node.results).map(|value| program.values[*value].bytes() as f64).collect();
        layout.site.insert(place, layout.sites.len());
        let mut barred = barred.clone();
        if let Op::Exchange(what) = &node.op {
            // A collective combines complete local shards. Only axes
            // constant throughout each group may shard it further.
            let parts = self.grid.devices;
            for axis in 0..self.grid.layout.modes.len() {
                if barred.contains(&axis) { continue; }
                let places = self.grid.places(&[axis]);
                if what.groups.iter().any(|group| {
                    group
                        .windows(2)
                        .any(|pair| places[(pair[0] % parts) as usize] != places[(pair[1] % parts) as usize])
                }) {
                    barred.insert(axis);
                }
            }
        }
        layout.sites.push(Site { place, rule, tensors, division, barred, times, products, matrix, widen_folded, bytes });
    }
}

/// The axes of `sharding` along which each device has a part of its own, by dimension.
pub(super) fn own_axes(sharding: &Sharding, manual: &[Axis], grid: &Grid) -> Held {
    let is_own = |axis: &&Axis| manual.iter().any(|manual| axis.is_in(*manual));
    let axes = |axes: &[Axis]| axes.iter().filter(is_own).flat_map(|axis| grid.along(*axis)).collect::<Vec<_>>();
    let dims = sharding.dims.iter().map(|dim| axes(&dim.axes)).collect();
    let shares = axes(&sharding.unreduced).into_iter().map(|axis| (axis, Binary::Add)).collect();
    Held { dims, shares }
}

// --- costs --------------------------------------------------------------------------------------

struct Costs<'c> {
    grid: &'c Grid,
    speeds: &'c Speeds,
    links: Vec<f64>,
    /// Whether what is made before a loop and used in its turns may be exchanged once before it, or is exchanged in each.
    hoist: bool,
    /// By the turn of each loop, the seconds of its work that hide what it exchanges of its count alone.
    hidden: HashMap<usize, f64>,
}

impl Costs<'_> {
    /// The seconds that `site` takes with its factors along `along`, or no time where that cannot be.
    fn work(&self, site: &Site, along: &[Vec<usize>], result_scale: f64) -> f64 {
        let mut stack_parts = [1u64; 16];
        let mut heap_parts = Vec::new();
        let parts: &mut [u64] = if along.len() <= stack_parts.len() {
            &mut stack_parts[..along.len()]
        } else {
            heap_parts.resize(along.len(), 1);
            &mut heap_parts
        };
        let factors = &site.rule.factors;
        for (dst, (axes, factor)) in parts.iter_mut().zip(along.iter().zip(factors)) {
            let p = self.grid.count(axes);
            if !factor.size.is_multiple_of(p) {
                return f64::INFINITY;
            }
            *dst = p;
        }
        // What is next to each other in a dimension is so only if all before it is split up.
        let is_whole = |dims: &Vec<usize>| {
            let split = dims.iter().rposition(|&factor| parts[factor] > 1).unwrap_or(0);
            dims.iter().take(split).all(|&factor| parts[factor] == factors[factor].size)
        };
        if !site.rule.tensors().flatten().all(is_whole) {
            return f64::INFINITY;
        }
        let inputs = site.rule.operands.len();
        let bytes: f64 = site.bytes.iter().zip(site.rule.tensors()).enumerate().map(|(nth, (bytes, dims))| {
            let scale = if nth == inputs { result_scale } else { 1.0 };
            let divisor: f64 = dims.iter().flatten().map(|&factor| parts[factor] as f64).product();
            bytes * scale / divisor
        }).sum();
        let all_parts: f64 = parts.iter().map(|&p| p as f64).product();
        let products = site.products / all_parts;
        let tensor = site.matrix.as_ref().is_some_and(|matrix| {
            let result = &site.rule.results[0];
            let span = |dims: std::ops::Range<usize>| -> u64 {
                dims.map(|d| {
                    if result[d].is_empty() {
                        matrix.result_dims[d]
                    } else {
                        result[d].iter().map(|&i| factors[i].size / parts[i]).product()
                    }
                })
                .product()
            };
            crate::kernel::matrix_product(span(matrix.rows.clone()), span(matrix.rows.end..result.len()))
        });
        let rate = if tensor { self.speeds.products } else { self.speeds.cores };
        (bytes / self.speeds.memory).max(products / rate)
    }

    /// Exchange plus optional post-reduction narrowing cost for a site's result.
    /// Narrow folded `Op::Grouped` results reduce in F32 (`wide_bytes`) and narrow once via `Convert`;
    /// non-folded results keep narrow bytes.
    fn result_exchange(&self, site: &Site, division: &Division, bytes: f64, from: &Held, to: &Held) -> f64 {
        let scale = site.folded_result_scale(division, from, to);
        if scale == 1.0 {
            return self.exchange(bytes, from, to);
        }
        let wide_bytes = bytes * scale;
        let between = Held { dims: to.dims.clone(), shares: from.kept(to) };
        let reduce_s = self.exchange(wide_bytes, from, &between);
        let local_parts: u64 = between
            .dims
            .iter()
            .flatten()
            .map(|&axis| self.grid.layout.modes[axis].shape)
            .product();
        let convert_s = (wide_bytes + bytes) / (local_parts as f64) / self.speeds.memory;
        reduce_s + convert_s + self.exchange(bytes, &between, to)
    }

    /// The seconds it takes to have a tensor of `bytes` as `to` says of what devices have of it as `from` says.
    fn exchange(&self, bytes: f64, from: &Held, to: &Held) -> f64 {
        if from == to {
            return 0.0;
        }
        let modes = &self.grid.layout.modes;
        debug_assert!(modes.len() <= 32);
        let mut folded_mask = 0u32;
        for (&axis, &by) in &from.shares {
            if to.shares.get(&axis) != Some(&by) {
                folded_mask |= 1u32 << axis;
            }
        }
        let mut from_count = 1u64;
        let mut gone_mask = 0u32;
        let mut new_mask = 0u32;
        for (f, t) in from.dims.iter().zip(&to.dims) {
            for &axis in f {
                from_count *= modes[axis].shape;
            }
            let same = f.iter().zip(t).take_while(|(a, b)| a == b).count();
            for &axis in &f[same..] {
                gone_mask |= 1u32 << axis;
            }
            for &axis in &t[same..] {
                new_mask |= 1u32 << axis;
            }
        }
        let count_mask = |mut mask: u32| -> f64 {
            let mut prod = 1u64;
            while mask != 0 {
                let axis = mask.trailing_zeros() as usize;
                prod *= modes[axis].shape;
                mask &= mask - 1;
            }
            prod as f64
        };
        let Speeds { start, memory, .. } = *self.speeds;
        // Taking a part of what is there costs nothing, and first.
        let known_mask = gone_mask | folded_mask;
        let mut held = bytes / (from_count as f64) / count_mask(new_mask & !known_mask);
        let mut seconds = 0.0;
        let mut send = |mut mask: u32, share: fn(f64) -> f64, held: f64| -> f64 {
            if mask == 0 {
                return 1.0;
            }
            let mut prod = 1u64;
            let mut link = f64::INFINITY;
            while mask != 0 {
                let axis = mask.trailing_zeros() as usize;
                prod *= modes[axis].shape;
                link = link.min(self.links[axis]);
                mask &= mask - 1;
            }
            let devices = prod as f64;
            if devices > 1.0 {
                seconds += start + held * share(devices) / link;
            }
            devices
        };
        held /= send(folded_mask & new_mask, Speeds::remote, held);
        send(folded_mask & !new_mask, |devices| 2.0 * Speeds::remote(devices), held);
        send(gone_mask & new_mask, Speeds::remote, held);
        held *= send(gone_mask & !new_mask, |devices| devices - 1.0, held);
        seconds + held / memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuse::tests::{B200, Maker};
    use crate::program::Grouped;
    use crate::sharding::Dim;

    #[test]
    fn narrow_folded_grouped_prices_f32_work_exchange_and_convert() {
        let tp = Axis { stride: 1, size: 2 };
        let over2 = |dims: Vec<Dim>| Sharding { devices: vec![0, 1], dims, ..Sharding::default() };
        let along = |axes: &[Axis]| Dim { axes: axes.to_vec(), ..Dim::default() };

        let mut maker = Maker::new(207400);
        let a = maker.param(Element::Bf16, &[128, 256]);
        let w = maker.param(Element::Bf16, &[2, 256, 128]);
        let offs = maker.param(Element::S32, &[3]);
        let y = maker.op(0, Op::Grouped(Grouped::Forward), &[a, w, offs], (Element::Bf16, &[128, 128]));
        let mut program = maker.returns(&[y]);
        program.partitions = 2;
        program.functions[0].params[0].sharding = Some(over2(vec![along(&[]), along(&[tp])]));
        program.functions[0].params[1].sharding = Some(over2(vec![along(&[]), along(&[tp]), along(&[])]));
        program.functions[0].params[2].sharding = Some(over2(vec![along(&[])]));
        program.functions[0].results[0] = Some(over2(vec![along(&[]), along(&[])]));

        let grid = Grid::new(2, program.functions[0].params.iter().filter_map(|p| p.sharding.as_ref()), []).unwrap();
        let open = Open { inputs: &|_| false, outputs: &|_| false };
        let layout = Layout::new(&program, &grid, &open).unwrap();
        // Use full 148-SM B200 rates (not 1-SM test fixture) so the [128,128] product is
        // memory-bound and directly verifies the 32,768 B -> 65,536 B write delta.
        let full_b200 = rime_xla::wire::DeviceTarget { sm_count: 148, ..B200 };
        let target = Target { device: Some(full_b200), devices: vec![0, 1], ..Target::default() };
        let speeds = Speeds::of(&target, &[]);
        let costs = Costs { grid: &grid, speeds: &speeds, links: vec![speeds.link], hoist: false, hidden: HashMap::new() };

        let site = &layout.sites[0];
        let narrow_bytes = 128.0 * 128.0 * 2.0; // 32,768 B (BF16)
        let wide_bytes = 128.0 * 128.0 * 4.0; // 65,536 B (F32)
        let replicated = Held::whole(2);
        // Factor 0 = free N (Role::Each), factor 1 = contracting K (Role::Fold).
        let fold_k = Division { along: vec![vec![], vec![0]], shares: BTreeMap::new() };
        let split_n = Division { along: vec![vec![0], vec![]], shares: BTreeMap::new() };

        let made_fold = site.makes(0, &fold_k);
        assert_eq!(site.folded_result_element(&fold_k, &made_fold, &replicated), Some(Element::F32));
        let want_fold_exch =
            costs.exchange(wide_bytes, &made_fold, &replicated) + (wide_bytes + narrow_bytes) / speeds.memory;
        let got_fold_exch = costs.result_exchange(site, &fold_k, narrow_bytes, &made_fold, &replicated);
        assert_eq!(got_fold_exch, want_fold_exch);
        assert!(got_fold_exch > costs.exchange(narrow_bytes, &made_fold, &replicated));
        let work_wide = costs.work(site, &fold_k.along, site.folded_result_scale(&fold_k, &made_fold, &replicated));
        let work_narrow = costs.work(site, &fold_k.along, 1.0);
        let want_delta = (wide_bytes - narrow_bytes) / speeds.memory;
        assert!(
            ((work_wide - work_narrow) - want_delta).abs() <= want_delta * 1e-12,
            "folded F32 write delta got {}, want {want_delta}",
            work_wide - work_narrow
        );

        let made_split = site.makes(0, &split_n);
        assert_eq!(site.folded_result_element(&split_n, &made_split, &replicated), None);
        assert_eq!(
            costs.result_exchange(site, &split_n, narrow_bytes, &made_split, &replicated),
            costs.exchange(narrow_bytes, &made_split, &replicated)
        );
    }

    #[test]
    fn bitmask_exchange_cost_matches_axis_formula_across_all_collective_arms() {
        let a0 = Axis { stride: 4, size: 2 };
        let a1 = Axis { stride: 2, size: 2 };
        let a2 = Axis { stride: 1, size: 2 };
        let grid = Grid::new(8, std::iter::empty(), [a0, a1, a2]).expect("2x2x2 grid");
        let full_b200 = rime_xla::wire::DeviceTarget { sm_count: 148, ..B200 };
        let target = Target { device: Some(full_b200), devices: (0..8).collect(), ..Target::default() };
        let speeds = Speeds::of(&target, &[]);
        let links = vec![1e10, 4e10, 1.6e11];
        let costs = Costs { grid: &grid, speeds: &speeds, links: links.clone(), hoist: false, hidden: HashMap::new() };
        let bytes = 65536.0;
        let s = speeds.start;
        let mem = speeds.memory;

        // 1. Simultaneous:
        //    - axis 0: in `from.shares` and `to.dims[0]` (`folded & new`, ReduceScatter on link[0])
        //    - axis 1: in `from.dims[0]` and `to.dims[1]` (`gone & new`, AllToAll on link[1])
        //    - axis 2: only in `to.dims[1]` (`new & !known`, free local slice by 2)
        let from = Held {
            dims: vec![vec![1], vec![]],
            shares: BTreeMap::from([(0, Binary::Add)]),
        };
        let to = Held {
            dims: vec![vec![0], vec![1, 2]],
            shares: BTreeMap::new(),
        };
        // held starts at bytes / 2 (from_count=2) / 2 (local slice axis 2) = bytes / 4 = 16384.
        // ReduceScatter (axis 0, d=2, link[0]): +s + held * 0.5 / link[0]; held /= 2 -> 8192.
        // AllToAll (axis 1, d=2, link[1]): +s + held * 0.5 / link[1].
        // Tail memory: +held / mem.
        let want_1 = (s + 16384.0 * 0.5 / links[0]) + (s + 8192.0 * 0.5 / links[1]) + 8192.0 / mem;
        let got_1 = costs.exchange(bytes, &from, &to);
        assert!((got_1 - want_1).abs() <= want_1 * 1e-12, "case 1: got {got_1} want {want_1}");

        // 2. Simultaneous AllReduce (`folded & !new`, axis 0) + AllGather (`gone & !new`, axis 2),
        //    while keeping axis 1 prefix unchanged on dim 0.
        let from2 = Held {
            dims: vec![vec![1, 2], vec![]],
            shares: BTreeMap::from([(0, Binary::Add)]),
        };
        let to2 = Held {
            dims: vec![vec![1], vec![]],
            shares: BTreeMap::new(),
        };
        // from_count = 4, held = 16384.
        // AllReduce (axis 0, d=2, link[0]): +s + 16384 * (2 * 0.5) / link[0].
        // AllGather (axis 2, d=2, link[2]): +s + 16384 * (2 - 1) / link[2]; held *= 2 -> 32768.
        let want_2 = (s + 16384.0 / links[0]) + (s + 16384.0 / links[2]) + 32768.0 / mem;
        let got_2 = costs.exchange(bytes, &from2, &to2);
        assert!((got_2 - want_2).abs() <= want_2 * 1e-12, "case 2: got {got_2} want {want_2}");

        // 3. Reordered axes `[0, 1] -> [1, 0]` on one dim triggers 4-rank AllToAll at min(link[0], link[1]).
        let from3 = Held { dims: vec![vec![0, 1], vec![]], shares: BTreeMap::new() };
        let to3 = Held { dims: vec![vec![1, 0], vec![]], shares: BTreeMap::new() };
        // from_count = 4, held = 16384, gone & new = {0, 1} -> d=4, remote(4)=0.75, min link = links[0].
        let want_3 = (s + 16384.0 * 0.75 / links[0]) + 16384.0 / mem;
        let got_3 = costs.exchange(bytes, &from3, &to3);
        assert!((got_3 - want_3).abs() <= want_3 * 1e-12, "case 3: got {got_3} want {want_3}");
    }
}
