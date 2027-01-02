//! What each device does of a program over several.
//!
//! A program says how some of its tensors are split over devices, and what it computes as if there were one. Here it
//! becomes what one device computes of parts, with the exchanges that this takes:
//!
//! 1. [`rules`] says of every operation which dimensions go together.
//! 2. [`choose`] has every tensor split, and every operation divided among devices, at the least cost.
//! 3. [`lower`] writes the operations on parts, and the exchanges between them.
//!
//! What devices do by themselves in a program, as `shard_map` has it, goes through the same steps: such a part is as any
//! other along the axes of the mesh that it does not name.

mod choose;
mod composite;
mod lower;
mod pbqp;
mod rules;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};

use crate::Error;
use crate::compile::Target;
use crate::exchange::{Exchange, Kind, together};
use crate::flat::{definition, flat, rename};
use crate::frames::within;
use crate::options::Options;
use crate::number::Element;
use crate::program::{Composite, Literal, Node, Op, Program, Shape};
use crate::sharding::{Basis, Grid, Sharding, Split, device, moved};
use choose::{Again, Layout, Open};
pub(crate) use choose::{SOME, Speeds};

/// What one device does, and which part it has of each argument and result, where that is not all.
#[derive(Clone)]
pub(crate) struct Local {
    pub(crate) program: Program,
    pub(crate) speeds: Speeds,
    pub(crate) inputs: Vec<Option<Split>>,
    pub(crate) outputs: Vec<Option<Split>>,
    /// Loops and branches whose condition is the same on all devices because the program says so, by their first body.
    pub(crate) shared: BTreeSet<usize>,
    /// Unannotated inputs of an already partitioned program can differ
    /// on every device even though their shapes agree.
    pub(crate) local_inputs: BTreeSet<usize>,
    /// Whether something made before a loop is exchanged once for all of its turns, where it could be in each instead.
    pub(crate) hoists: bool,
}

/// What each device does of `program`, for which `target` says how fast devices are. What a turn of a loop computes of its
/// count alone is exchanged ahead, in the turn before, behind as much of that turn's other work as there is. Where it may
/// `hoist`, what is made before a loop and used in its turns may also be exchanged once before it, where that is less.
pub(crate) fn partition(
    program: &Program,
    options: &Options,
    target: &Target,
    hoist: bool,
) -> Result<Local, Error> {
    let boundary = program.main();
    let mut program = flat(program)?;
    composite::validate_composite_contracts(&program)?;
    // One may be in another's definition.
    loop {
        let places = over_devices(&program);
        if places.is_empty() {
            break;
        }
        take_apart(&mut program, &places);
    }
    let per_rank = rank_operations(&program, program.main().body);
    let mut local_inputs = BTreeSet::new();
    for (i, p) in program.main().params.iter().enumerate() {
        if p.sharding.as_ref().map_or(per_rank, Sharding::rank_local) {
            local_inputs.insert(i);
        }
    }
    let per_rank = per_rank || !local_inputs.is_empty();
    let mut moved = one_order(&mut program);
    let mut grid = match grid(&program) {
        Some(grid) => grid,
        None => {
            moved.refine(&mut program)?;
            grid(&program).expect("all axes consist of the same prime digits")
        }
    };
    let speeds = Speeds::of(target, &program.links);
    let open = Open { inputs: &|nth| options.inputs.has(nth), outputs: &|nth| options.outputs.has(nth) };
    let layout = loop {
        let mut layout = Layout::new(&program, &grid, &open)?;
        if per_rank { layout.rank_local(&program, &grid, &local_inputs, &moved)?; }
        match layout.settle(&grid, &speeds, hoist) {
            Ok(()) => break layout,
            Err(Again::Axis(axis, size)) => grid.divide(axis, size),
            Err(Again::Composites(places)) => take_apart(&mut program, &places),
        }
    };
    let split = |class: &usize| {
        let held = &layout.classes[*class].held;
        let mut shares = held.shares.keys().copied().collect::<Vec<_>>();
        if let Some(local) = layout.contributions.get(class) {
            shares.extend_from_slice(local);
            shares.sort_unstable();
        }
        grid.split(&held.dims, &shares)
    };
    let args = program.bodies[program.main().body].args.iter().map(|arg| layout.of[arg]);
    let mut inputs: Vec<Option<Split>> = args.map(|class| split(&class)).collect();
    let mut outputs: Vec<Option<Split>> = layout.results.iter().map(split).collect();
    moved.results.retain(|(nth, theirs)| {
        if !layout.local_results.contains_key(&layout.results[*nth]) { return true; }
        if let Some(split) = &mut outputs[*nth] {
            split.reorder(&moved.order, theirs);
        }
        false
    });
    let hoists = layout.hoists();
    let (mut program, shared) = lower::lower(&program, &layout, &grid, per_rank)?;
    moved.place(&mut program, &mut inputs, &mut outputs);
    // Preserve the caller's coordinates, before any basis changes. The
    // entry signature carries placement and subgroup kinds that counts
    // and physical tile offsets alone cannot recover.
    let main = &mut program.functions[program.main];
    for (param, original) in main.params.iter_mut().zip(&boundary.params) {
        param.sharding.clone_from(&original.sharding);
    }
    main.results.clone_from(&boundary.results);
    Ok(Local { program, speeds, inputs, outputs, shared, local_inputs, hoists })
}

/// A manual region already defines its own per-rank boundary. Native
/// StableHLO can express the same operations directly in the entry
/// point, including in loops and branches.
fn rank_operations(program: &Program, body: usize) -> bool {
    program.bodies[body].nodes.iter().any(|node| match &node.op {
        Op::PartitionId => true,
        Op::Exchange(what) => !what.is_uniform_cross_replica(program.partitions),
        Op::Manual { .. } => false,
        op => op.bodies().into_iter().any(|nested| rank_operations(program, nested)),
    })
}

/// The arguments and results that the caller has over the program's devices in another order than the program's
/// own, by their places, with that order: the devices of each number of their mesh.
struct Moved {
    order: Vec<u32>,
    params: Vec<(usize, Vec<u32>)>,
    results: Vec<(usize, Vec<u32>)>,
}

impl Moved {
    fn result_order(&self, nth: usize, to_caller: bool) -> Vec<u32> {
        let Some((_, theirs)) = self.results.iter().find(|(i, _)| *i == nth) else { return Vec::new() };
        let (from, to) = if to_caller { (&self.order, theirs) } else { (theirs, &self.order) };
        let mut order = vec![0; from.len()];
        for (&a, &b) in from.iter().zip(to) { order[a as usize] = b; }
        order
    }

    /// Factor each independent declaration, preserving the original
    /// caller order when an earlier normalization already moved it.
    fn refine(&mut self, program: &mut Program) -> Result<(), Error> {
        let count = program.partitions;
        let reorder = |nth, s: &mut Sharding, moves: &mut Vec<(usize, Vec<u32>)>| -> Result<(), Error> {
            let basis = Basis::new(count, s.axes())?;
            let old = moves.iter().position(|(slot, _)| *slot == nth);
            let before = old.map_or(&self.order, |at| &moves[at].1);
            let theirs = basis.devices(before, count);
            basis.rewrite(s, &self.order);
            if let Some(at) = old { moves.swap_remove(at); }
            if theirs != self.order { moves.push((nth, theirs)); }
            Ok(())
        };
        let main = &mut program.functions[program.main];
        for (nth, param) in main.params.iter_mut().enumerate() {
            if let Some(s) = &mut param.sharding { reorder(nth, s, &mut self.params)?; }
        }
        for (nth, out) in main.results.iter_mut().enumerate() {
            if let Some(s) = out { reorder(nth, s, &mut self.results)?; }
        }
        // Manual inputs and outputs share one coordinate system. Play
        // their device identities and rank groups through that same map.
        for body in live(program) {
            for nth in 0..program.bodies[body].nodes.len() {
                match &mut program.bodies[body].nodes[nth].op {
                    Op::Constrain(s) => Basis::new(count, s.axes())?.rewrite(s, &self.order),
                    Op::Manual { inputs, outputs, manual, body: inside } => {
                        let axes = inputs.iter().chain(&*outputs).flat_map(Sharding::axes);
                        let basis = Basis::new(count, axes.chain(manual.iter().copied()))?;
                        let theirs = basis.devices(&order_of(inputs, outputs), count);
                        *manual = basis.axes(manual);
                        for s in inputs.iter_mut().chain(outputs) { basis.rewrite(s, &self.order); }
                        let inside = *inside;
                        if theirs != self.order {
                            play_between(program, inside, &theirs, &self.order);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Has each argument and result of local `program` that the caller has in another order of the devices be as it
    /// has them: split so, its parts moved to where the program has them as it starts, and back as it ends.
    fn place(&self, program: &mut Program, inputs: &mut [Option<Split>], outputs: &mut [Option<Split>]) {
        let (main, replicas, partitions) = (program.main().body, program.replicas, program.partitions);
        // Of each number of the mesh, the device that gives its part and the one that gets it.
        let exchange = |from: &[u32], to: &[u32]| {
            let pairs: Vec<(u32, u32)> = (0..replicas)
                .flat_map(|r| from.iter().copied().zip(to.iter().copied()).map(move |(a, b)| (r * partitions + a, r * partitions + b)))
                .collect();
            let joined: Vec<[u32; 2]> = pairs.iter().map(|&(from, to)| [from, to]).collect();
            let groups = together(replicas * partitions, joined.iter().map(|pair| &pair[..]));
            Op::Exchange(Exchange { kind: Kind::Permute(pairs), groups })
        };
        for (nth, theirs) in &self.params {
            let Some(split) = &mut inputs[*nth] else { continue };
            split.reorder(&self.order, theirs);
            let arg = program.bodies[main].args[*nth];
            let shape = program.values[arg].clone();
            program.values.push(shape);
            let ours = program.values.len() - 1;
            rename(program, &[main], &HashMap::from([(arg, ours)]));
            let op = exchange(theirs, &self.order);
            program.bodies[main].nodes.insert(0, Node { op, operands: vec![arg], results: vec![ours], captures: Vec::new() });
        }
        for (nth, theirs) in &self.results {
            let Some(split) = &mut outputs[*nth] else { continue };
            split.reorder(&self.order, theirs);
            let ours = program.bodies[main].results[*nth];
            let shape = program.values[ours].clone();
            program.values.push(shape);
            let given = program.values.len() - 1;
            let op = exchange(&self.order, theirs);
            program.bodies[main].nodes.push(Node { op, operands: vec![ours], results: vec![given], captures: Vec::new() });
            program.bodies[main].results[*nth] = given;
        }
    }
}

impl Split {
    /// Move both a tile and its summand into the caller's mesh order.
    fn reorder(&mut self, order: &[u32], theirs: &[u32]) {
        let before = self.clone();
        for (&ours, &theirs) in order.iter().zip(theirs) {
            self.places[theirs as usize].clone_from(&before.places[ours as usize]);
            if !self.shares.is_empty() {
                self.shares[theirs as usize] = before.shares[ours as usize];
            }
        }
    }
}

/// Has all shardings of `program` be by axes of the numbers that the first mesh gives the devices. Where a mesh has
/// them in an order that shares no axes with it, the same axes are taken of the first mesh's numbers, which only says
/// where parts are: those of arguments and results are moved there and back as the program starts and ends
/// ([`Moved`]). What devices do by themselves over such a mesh is done by the device of each number in the first mesh,
/// for the device of that number in its own, which it plays ([`play_between`]); outer ones first, as an inner one is then over
/// the devices that play its own.
fn one_order(program: &mut Program) -> Moved {
    // One that names no axes is for devices in any order.
    let mut orders = said(program).into_iter().filter(|sharding| sharding.axes().next().is_some()).map(|sharding| &sharding.devices);
    let nodes = live(program).into_iter().flat_map(|body| &program.bodies[body].nodes);
    let mut manual = nodes.filter_map(|node| match &node.op {
        Op::Manual { inputs, outputs, manual, .. } if !manual.is_empty() => Some(order_of(inputs, outputs)),
        _ => None,
    });
    let order = orders.next().cloned().or_else(|| manual.next()).unwrap_or_default();
    let devices = program.partitions;
    // The same axes of the first mesh's numbers, and the order the sharding had, where none of its axes are.
    let ordered = |sharding: &mut Sharding| -> Option<Vec<u32>> {
        match sharding.in_order(&order, devices) {
            Some(found) => {
                *sharding = found;
                None
            }
            None => Some(std::mem::replace(&mut sharding.devices, order.clone())),
        }
    };
    let every = |order: &[u32]| numbered(order, devices);
    let mut given = Moved { order: every(&order), params: Vec::new(), results: Vec::new() };
    let main = &mut program.functions[program.main];
    for (nth, param) in main.params.iter_mut().enumerate() {
        given.params.extend(param.sharding.as_mut().and_then(ordered).map(|theirs| (nth, every(&theirs))));
    }
    for (nth, result) in main.results.iter_mut().enumerate() {
        given.results.extend(result.as_mut().and_then(ordered).map(|theirs| (nth, every(&theirs))));
    }
    for body in live(program) {
        for nth in 0..program.bodies[body].nodes.len() {
            let mut played = None;
            match &mut program.bodies[body].nodes[nth].op {
                Op::Constrain(sharding) => drop(ordered(sharding)),
                Op::Manual { body: inside, inputs, outputs, manual } => {
                    let theirs = order_of(inputs, outputs);
                    let found: Option<Vec<Sharding>> =
                        inputs.iter().chain(outputs.iter()).map(|sharding| sharding.in_order(&order, devices)).collect();
                    match moved(manual, (&theirs, &order), devices).zip(found) {
                        Some((axes, found)) => {
                            *manual = axes;
                            inputs.iter_mut().chain(outputs.iter_mut()).zip(found).for_each(|(sharding, found)| *sharding = found);
                        }
                        // Its axes are of the numbers of the first mesh, whose device of each plays that of its own.
                        None => {
                            inputs.iter_mut().chain(outputs.iter_mut()).for_each(|sharding| sharding.devices.clone_from(&order));
                            played = Some((*inside, every(&theirs)));
                        }
                    }
                }
                _ => {}
            }
            if let Some((inside, theirs)) = played {
                play_between(program, inside, &theirs, &given.order);
            }
        }
    }
    given
}

/// The device of each number in `order` of `devices` devices, where a mesh in the devices' own order names none.
fn numbered(order: &[u32], devices: u32) -> Vec<u32> {
    (0..u64::from(devices)).map(|number| device(order, number)).collect()
}

/// The bodies that the program runs: not the definition of a composite that was taken apart, whose bodies its operations
/// still name, so that nothing is done to those twice, or said of the program as it no longer is. Each comes before those
/// within it.
pub(super) fn live(program: &Program) -> Vec<usize> {
    within(program, &[program.main().body])
}

/// Has what devices do in `body`, and within it, be done by those that play them: `plays` has, by device, the one that
/// does what it did. They exchange with each other's players and in their places in groups, are split as their mesh says
/// of those, and the number of each is that of the one it plays.
fn play_between(program: &mut Program, body: usize, theirs: &[u32], ours: &[u32]) {
    let devices = program.partitions;
    let mut plays = vec![0; devices as usize];
    for (&theirs, &ours) in theirs.iter().zip(ours) { plays[theirs as usize] = ours; }
    let mut played = vec![0u32; plays.len()];
    plays.iter().enumerate().for_each(|(device, player)| played[*player as usize] = device as u32);
    let table: Vec<u8> = played.iter().flat_map(|device| device.to_le_bytes()).collect();
    let player = |device: &mut u32| *device = plays[*device as usize];
    let global_player = |device: &mut u32| *device = (*device / devices) * devices + plays[(*device % devices) as usize];
    for body in within(program, &[body]) {
        let mut nodes = Vec::with_capacity(program.bodies[body].nodes.len());
        for mut node in std::mem::take(&mut program.bodies[body].nodes) {
            match &mut node.op {
                Op::Exchange(Exchange { kind, groups }) => {
                    groups.iter_mut().flatten().for_each(global_player);
                    if let Kind::Permute(pairs) = kind {
                        pairs.iter_mut().for_each(|(from, to)| [from, to].into_iter().for_each(global_player));
                    }
                }
                Op::Constrain(sharding) => {
                    sharding.devices = numbered(&sharding.devices, devices);
                    sharding.devices.iter_mut().for_each(player);
                }
                Op::Manual { inputs, outputs, .. } => {
                    for sharding in inputs.iter_mut().chain(outputs.iter_mut()) {
                        sharding.devices = numbered(&sharding.devices, devices);
                        sharding.devices.iter_mut().for_each(player);
                    }
                }
                // Looked up by its own number.
                Op::PartitionId => {
                    let mut value = |dims: Vec<u64>| {
                        program.values.push(Shape { element: Element::U32, dims });
                        program.values.len() - 1
                    };
                    let (numbers, own, one) = (value(vec![u64::from(devices)]), value(Vec::new()), value(vec![1]));
                    let numbers_op = Op::Constant(Literal { bytes: table.clone(), splat: false });
                    for (op, operands, result) in
                        [(numbers_op, vec![], numbers), (Op::PartitionId, vec![], own), (Op::DynamicSlice, vec![numbers, own], one)]
                    {
                        nodes.push(Node { op, operands, results: vec![result], captures: Vec::new() });
                    }
                    node = Node { op: Op::Reshape, operands: vec![one], results: node.results, captures: Vec::new() };
                }
                _ => {}
            }
            nodes.push(node);
        }
        program.bodies[body].nodes = nodes;
    }
}

/// The device of each number in the mesh that the shardings `inputs` and `outputs` are over, and so the axes along which
/// devices do something by themselves.
fn order_of(inputs: &[Sharding], outputs: &[Sharding]) -> Vec<u32> {
    let mut all = inputs.iter().chain(outputs);
    let first = all.clone().next();
    all.find(|sharding| sharding.axes().next().is_some()).or(first).map(|sharding| sharding.devices.clone()).unwrap_or_default()
}

/// All shardings that `program` has.
fn said(program: &Program) -> Vec<&Sharding> {
    let main = program.main();
    let mut shardings: Vec<&Sharding> = main.params.iter().filter_map(|param| param.sharding.as_ref()).collect();
    shardings.extend(main.results.iter().flatten());
    for node in live(program).into_iter().flat_map(|body| &program.bodies[body].nodes) {
        match &node.op {
            Op::Constrain(sharding) => shardings.push(sharding),
            Op::Manual { inputs, outputs, .. } => shardings.extend(inputs.iter().chain(outputs)),
            _ => {}
        }
    }
    shardings
}

/// The axes of all shardings that `program` has.
fn grid(program: &Program) -> Option<Grid> {
    let nodes = live(program).into_iter().flat_map(|body| &program.bodies[body].nodes);
    let manual = nodes.filter_map(|node| if let Op::Manual { manual, .. } = &node.op { Some(manual) } else { None });
    Grid::new(program.partitions, said(program), manual.flatten().copied())
}

fn body_has_device_ops(program: &Program, body: usize, cache: &mut HashMap<usize, bool>) -> bool {
    if let Some(&found) = cache.get(&body) {
        return found;
    }
    cache.insert(body, false);
    let mut found = false;
    for node in &program.bodies[body].nodes {
        if matches!(node.op, Op::Manual { .. } | Op::Exchange(_) | Op::PartitionId) {
            found = true;
            break;
        }
        if let Op::Composite(Composite { function, .. }) = node.op
            && body_has_device_ops(program, program.functions[function].body, cache)
        {
            found = true;
            break;
        }
        if node.op.bodies().into_iter().any(|nested| body_has_device_ops(program, nested, cache)) {
            found = true;
            break;
        }
    }
    cache.insert(body, found);
    found
}

/// The composites whose definitions have devices do something by themselves or with each other, by body and place in it.
/// Nothing stands for one of these.
fn over_devices(program: &Program) -> BTreeSet<(usize, usize)> {
    let mut found = BTreeSet::new();
    let mut cache = HashMap::new();
    for body in live(program) {
        for (nth, node) in program.bodies[body].nodes.iter().enumerate() {
            if let Op::Composite(Composite { function, .. }) = node.op
                && body_has_device_ops(program, program.functions[function].body, &mut cache)
            {
                found.insert((body, nth));
            }
        }
    }
    found
}

/// Puts the definitions of the composites at `places`, by body and place in it, where they are.
fn take_apart(program: &mut Program, places: &BTreeSet<(usize, usize)>) {
    let mut names = HashMap::new();
    // The last first, so that the places of the others stay.
    for (body, nth) in places.iter().rev() {
        let node = program.bodies[*body].nodes[*nth].clone();
        if let Op::Composite(Composite { function, .. }) = node.op {
            let (nodes, same) = definition(&node, program.body_of(function));
            program.bodies[*body].nodes.splice(*nth..=*nth, nodes);
            names.extend(same);
        }
    }
    let bodies: Vec<usize> = program.functions.iter().map(|function| function.body).collect();
    rename(program, &bodies, &names);
}
