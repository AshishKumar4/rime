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
use crate::flat::{definition, flat, rename};
use crate::frames::visit;
use crate::options::Options;
use crate::program::{Composite, Op, Program};
use crate::sharding::{Grid, Sharding, Split, moved};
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
    /// Whether a loop's turn computes something of its count alone, which may be exchanged before the loop or in each turn.
    pub(crate) steady: bool,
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
    one_order(&mut program)?;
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
    let (inputs, outputs) = (args.map(|class| split(&class)).collect(), layout.results.iter().map(split).collect());
    let steady = layout.has_steady();
    let (program, shared) = lower::lower(&program, &layout, &grid)?;
    Ok(Local { program, inputs, outputs, shared, steady })
}

/// Has all shardings of `program` be by axes of the numbers that the first mesh gives the devices.
fn one_order(program: &mut Program) -> Result<(), Error> {
    // One that names no axes is for devices in any order.
    let mut orders = said(program).into_iter().filter(|sharding| sharding.axes().next().is_some()).map(|sharding| &sharding.devices);
    let nodes = program.bodies.iter().flat_map(|body| &body.nodes);
    let mut manual = nodes.filter_map(|node| match &node.op {
        Op::Manual { inputs, outputs, manual, .. } if !manual.is_empty() => Some(order_of(inputs, outputs)),
        _ => None,
    });
    let order = orders.next().cloned().or_else(|| manual.next()).unwrap_or_default();
    let devices = program.partitions;
    let refused = || Error::unimplemented("shardings over meshes that have the same devices in orders that share no axes");
    let ordered = |sharding: &mut Sharding| -> Result<(), Error> {
        *sharding = sharding.in_order(&order, devices).ok_or_else(refused)?;
        Ok(())
    };
    let main = &mut program.functions[program.main];
    main.params.iter_mut().filter_map(|param| param.sharding.as_mut()).try_for_each(ordered)?;
    main.results.iter_mut().flatten().try_for_each(ordered)?;
    for node in program.bodies.iter_mut().flat_map(|body| &mut body.nodes) {
        match &mut node.op {
            Op::Constrain(sharding) => ordered(sharding)?,
            Op::Manual { inputs, outputs, manual, .. } => {
                *manual = moved(manual, (&order_of(inputs, outputs), &order), devices).ok_or_else(refused)?;
                inputs.iter_mut().chain(outputs).try_for_each(ordered)?;
            }
            _ => {}
        }
    }
    Ok(())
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
