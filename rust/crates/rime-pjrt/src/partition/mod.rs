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
mod lower;
mod pbqp;
mod rules;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};

use rime_xla::wire::DeviceTarget;

use crate::Error;
use crate::exchange::{Exchange, Kind, together};
use crate::flat::{definition, flat, rename};
use crate::frames::visit;
use crate::options::Options;
use crate::program::{Composite, Node, Op, Program};
use crate::sharding::{Grid, Sharding, Split, device, moved};
use choose::{Again, Layout, Open};
pub(crate) use choose::{SOME, Speeds, sent_at_start};

/// What one device does, and which part it has of each argument and result, where that is not all.
#[derive(Clone)]
pub(crate) struct Local {
    pub(crate) program: Program,
    pub(crate) inputs: Vec<Option<Split>>,
    pub(crate) outputs: Vec<Option<Split>>,
    /// Loops and branches whose condition is the same on all devices because the program says so, by their first body.
    pub(crate) shared: BTreeSet<usize>,
    /// Whether something made before a loop is exchanged once for all of its turns, where it could be in each instead.
    pub(crate) hoists: bool,
}

/// What each device does of `program`, for which `device` says how fast devices are. What a turn of a loop computes of its
/// count alone is exchanged ahead, in the turn before, behind as much of that turn's other work as there is. Where it may
/// `hoist`, what is made before a loop and used in its turns may also be exchanged once before it, where that is less.
pub(crate) fn partition(
    program: &Program,
    options: &Options,
    device: Option<&DeviceTarget>,
    hoist: bool,
) -> Result<Local, Error> {
    let mut program = flat(program)?;
    // One may be in another's definition.
    loop {
        let places = over_devices(&program);
        if places.is_empty() {
            break;
        }
        take_apart(&mut program, &places);
    }
    let moved = one_order(&mut program)?;
    let mut grid = grid(&program)?;
    let speeds = Speeds::of(device);
    let open = Open { inputs: &|nth| options.inputs.has(nth), outputs: &|nth| options.outputs.has(nth) };
    let layout = loop {
        let mut layout = Layout::new(&program, &grid, &open)?;
        match layout.settle(&grid, &speeds, hoist) {
            Ok(()) => break layout,
            Err(Again::Axis(axis, size)) => grid.divide(axis, size),
            Err(Again::Composites(places)) => take_apart(&mut program, &places),
        }
    };
    let split = |class: &usize| grid.split(&layout.classes[*class].held.dims);
    let args = program.bodies[program.main().body].args.iter().map(|arg| layout.of[arg]);
    let mut inputs: Vec<Option<Split>> = args.map(|class| split(&class)).collect();
    let mut outputs: Vec<Option<Split>> = layout.results.iter().map(split).collect();
    let hoists = layout.hoists();
    let (mut program, shared) = lower::lower(&program, &layout, &grid)?;
    moved.place(&mut program, &mut inputs, &mut outputs);
    Ok(Local { program, inputs, outputs, shared, hoists })
}

/// The arguments and results that the caller has over the program's devices in another order than the program's
/// own, by their places, with that order: the devices of each number of their mesh.
struct Moved {
    order: Vec<u32>,
    params: Vec<(usize, Vec<u32>)>,
    results: Vec<(usize, Vec<u32>)>,
}

impl Moved {
    /// Has each argument and result of local `program` that the caller has in another order of the devices be as it
    /// has them: split so, its parts moved to where the program has them as it starts, and back as it ends.
    fn place(&self, program: &mut Program, inputs: &mut [Option<Split>], outputs: &mut [Option<Split>]) {
        let (main, devices) = (program.main().body, program.partitions);
        // Of each number of the mesh, the device that gives its part and the one that gets it.
        let exchange = |from: &[u32], to: &[u32]| {
            let pairs: Vec<(u32, u32)> = from.iter().copied().zip(to.iter().copied()).collect();
            let joined: Vec<[u32; 2]> = pairs.iter().map(|(from, to)| [*from, *to]).collect();
            let groups = together(devices, joined.iter().map(|pair| &pair[..]));
            Op::Exchange(Exchange { kind: Kind::Permute(pairs), groups })
        };
        for (nth, theirs) in &self.params {
            let Some(split) = &mut inputs[*nth] else { continue };
            split.places = moved_places(&split.places, (&self.order, theirs));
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
            split.places = moved_places(&split.places, (&self.order, theirs));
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

/// The places of the parts that devices have in `order`, of which the device of each number of the mesh is the one
/// there, as devices have them in `theirs`.
fn moved_places(places: &[Vec<u64>], (order, theirs): (&[u32], &[u32])) -> Vec<Vec<u64>> {
    let mut moved = places.to_vec();
    for (ours, theirs) in order.iter().zip(theirs) {
        moved[*theirs as usize].clone_from(&places[*ours as usize]);
    }
    moved
}

/// Has all shardings of `program` be by axes of the numbers that the first mesh gives the devices. Where a mesh has
/// them in an order that shares no axes with it, the same axes are taken of the first mesh's numbers, which only says
/// where parts are: those of arguments and results are moved there and back as the program starts and ends
/// ([`Moved`]). Devices by themselves are for the numbers of one mesh.
fn one_order(program: &mut Program) -> Result<Moved, Error> {
    // One that names no axes is for devices in any order.
    let mut orders = said(program).into_iter().filter(|sharding| sharding.axes().next().is_some()).map(|sharding| &sharding.devices);
    let nodes = program.bodies.iter().flat_map(|body| &body.nodes);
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
    // Each order with every device of its numbers, where a mesh in the devices' own order names none.
    let every = |order: &[u32]| (0..u64::from(devices)).map(|number| device(order, number)).collect::<Vec<u32>>();
    let mut given = Moved { order: every(&order), params: Vec::new(), results: Vec::new() };
    let main = &mut program.functions[program.main];
    for (nth, param) in main.params.iter_mut().enumerate() {
        given.params.extend(param.sharding.as_mut().and_then(ordered).map(|theirs| (nth, every(&theirs))));
    }
    for (nth, result) in main.results.iter_mut().enumerate() {
        given.results.extend(result.as_mut().and_then(ordered).map(|theirs| (nth, every(&theirs))));
    }
    let refused = || Error::unimplemented("devices by themselves over meshes that have the same devices in orders that share no axes");
    for node in program.bodies.iter_mut().flat_map(|body| &mut body.nodes) {
        match &mut node.op {
            Op::Constrain(sharding) => drop(ordered(sharding)),
            Op::Manual { inputs, outputs, manual, .. } => {
                *manual = moved(manual, (&order_of(inputs, outputs), &order), devices).ok_or_else(refused)?;
                let each = |sharding: &mut Sharding| sharding.in_order(&order, devices).map(|found| *sharding = found);
                inputs.iter_mut().chain(outputs).try_for_each(|sharding| each(sharding).ok_or_else(refused))?;
            }
            _ => {}
        }
    }
    Ok(given)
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
    for node in program.bodies.iter().flat_map(|body| &body.nodes) {
        match &node.op {
            Op::Constrain(sharding) => shardings.push(sharding),
            Op::Manual { inputs, outputs, .. } => shardings.extend(inputs.iter().chain(outputs)),
            _ => {}
        }
    }
    shardings
}

/// The axes of all shardings that `program` has.
fn grid(program: &Program) -> Result<Grid, Error> {
    let nodes = program.bodies.iter().flat_map(|body| &body.nodes);
    let manual = nodes.filter_map(|node| if let Op::Manual { manual, .. } = &node.op { Some(manual) } else { None });
    Grid::new(program.partitions, said(program), manual.flatten().copied())
}

/// The composites whose definitions have devices do something by themselves or with each other, by body and place in it.
/// Nothing stands for one of these.
fn over_devices(program: &Program) -> BTreeSet<(usize, usize)> {
    let mut found = BTreeSet::new();
    for (body, of) in program.bodies.iter().enumerate() {
        for (nth, node) in of.nodes.iter().enumerate() {
            if let Op::Composite(Composite { function, .. }) = node.op {
                visit(program, &[program.functions[function].body], &mut |op| {
                    if matches!(op, Op::Manual { .. } | Op::Exchange(_) | Op::PartitionId) {
                        found.insert((body, nth));
                    }
                });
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
            let (nodes, same) = definition(program, &node, function);
            program.bodies[*body].nodes.splice(*nth..=*nth, nodes);
            names.extend(same);
        }
    }
    let bodies: Vec<usize> = program.functions.iter().map(|function| function.body).collect();
    rename(program, &bodies, &names);
}
