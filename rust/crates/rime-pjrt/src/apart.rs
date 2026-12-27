//! Loops of a known number of turns whose products take a slice, at the turn's count, of an argument in the device's
//! memory, as a scan over a model's layers takes each layer's weights and cache: written out turn by turn. Each turn's
//! layer is then a slice of the argument at a place known before the program runs, which a kernel reads where it is
//! (a view, `compile`), where a loop's turn would copy it out before its product could read it. A slice of what the
//! program computes has no such view: a loop that takes only those stays a loop, whose turns are one kernel each,
//! where turns written out would each be kernels of their own, reading at places of their own.
//!
//! Loops whose turns exchange what they slice so, as a layer's weights gathered from other devices, stay loops: `next`
//! gathers each turn's ahead in the one before it.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::Error;
use crate::fuse::view_bytes;
use rime_cute::FlatLayout;
use crate::flat::{Copied, Counted, constant, constants, copy, counted, counted_on, rename};
use crate::partition::Local;
use crate::program::{Body, Node, Op, Program, Shape, Value};

/// Has each loop of `local` that takes its products' operands from slices, at its count, of one of `viewable` (the
/// arguments in the device's memory) written out turn by turn.
pub(crate) fn write_out(local: &mut Local, viewable: &HashSet<Value>) -> Result<(), Error> {
    let viewable = &named(&local.program, viewable);
    let mut tried = BTreeSet::new();
    while let Some((at, nth)) = untried(&local.program, &tried) {
        let Op::While { body, .. } = local.program.bodies[at].nodes[nth].op else {
            return Err(Error::internal("an untried loop is no loop"));
        };
        tried.insert(body);
        if written(local, (at, nth), viewable) {
            local.program = local.program.clone().checked()?;
        }
    }
    Ok(())
}

/// The body and the place in it of a loop of `program` that is run and whose turn is not among `tried`.
fn untried(program: &Program, tried: &BTreeSet<usize>) -> Option<(usize, usize)> {
    let mut open = vec![program.main().body];
    let mut seen = HashSet::new();
    while let Some(body) = open.pop() {
        if !seen.insert(body) {
            continue;
        }
        for (nth, node) in program.bodies[body].nodes.iter().enumerate() {
            if let Op::While { body: turn, .. } = node.op
                && !tried.contains(&turn)
            {
                return Some((body, nth));
            }
            open.extend(node.op.bodies());
            if let Op::Composite(composite) = &node.op {
                open.push(program.functions[composite.function].body);
            }
        }
    }
    None
}

/// The operand of `node` whose bytes its result is, as they are, where it only names them otherwise: a reshape, a bitcast,
/// or a broadcast that only adds dimensions of one.
pub(crate) fn renamed(node: &Node, values: &[Shape]) -> Option<Value> {
    let count = |value: Value| values[value].dims.iter().product::<u64>();
    match &node.op {
        Op::Reshape | Op::Bitcast | Op::BitcastBytes => Some(node.operands[0]),
        Op::Broadcast { dims } if dims.is_sorted() && count(node.operands[0]) == count(node.results[0]) => Some(node.operands[0]),
        _ => None,
    }
}

/// `viewable` and what anywhere in `program` only names one of them otherwise ([`renamed`]), as the stack a scan takes
/// is often its argument without the leading dimension of one that the argument has.
fn named(program: &Program, viewable: &HashSet<Value>) -> HashSet<Value> {
    let mut named = viewable.clone();
    let mut grew = true;
    while grew {
        grew = false;
        for node in program.bodies.iter().flat_map(|body| &body.nodes) {
            if renamed(node, &program.values).is_some_and(|of| named.contains(&of)) {
                grew |= named.insert(node.results[0]);
            }
        }
    }
    named
}

/// Whether a product of `turn`, whose counter is its argument `counter`, takes an operand that is a slice, at a place
/// that depends on the count, of one of `viewable`, where nothing of the turn exchanges what depends on the count
/// alone: a product of its own, or a composite, as a frontend's `rime.gemm` is, which a kernel takes whole operands of.
fn takes_layers(turn: &Body, counter: usize, (viewable, values): (&HashSet<Value>, &[Shape])) -> bool {
    let counted_on = counted_on(turn, counter);
    let gathers = |node: &Node| matches!(node.op, Op::Exchange(_)) && node.results.iter().all(|at| counted_on.contains(at));
    if turn.nodes.iter().any(gathers) {
        return false;
    }
    let made: HashMap<Value, &Node> = turn.nodes.iter().flat_map(|node| node.results.iter().map(move |at| (*at, node))).collect();
    // What a value is the bytes of, through what only names them otherwise.
    let source = |mut value: Value| {
        while let Some(of) = made.get(&value).and_then(|node| renamed(node, values)) {
            value = of;
        }
        value
    };
    let layer = |value: Value| match made.get(&source(value)) {
        Some(Node { op: Op::DynamicSlice, operands, results, .. }) => {
            let (of, starts) = (operands[0], &operands[1..]);
            let viewed = viewed_slice(&values[of], &values[results[0]].dims);
            viewable.contains(&of) && viewed && starts.iter().any(|start| counted_on.contains(start))
        }
        _ => false,
    };
    turn.nodes.iter().any(|node| crate::kernel::product(&node.op) && node.operands.iter().any(|operand| layer(*operand)))
}

/// Whether a slice of `of` of extents `sizes`, wherever it starts, is bytes side by side of it from a place where any
/// tensor may start: what the fuser makes a view of a copy of (`Fuser::finish`, `rime_graph::ALIGN`), as a layer of a
/// stack is. Its extents are the whole of `of`'s past the innermost one that is not, and one before that.
fn viewed_slice(of: &Shape, sizes: &[u64]) -> bool {
    let Some(cut) = (0..of.dims.len()).rfind(|dim| sizes[*dim] != of.dims[*dim]) else {
        return true;
    };
    // A nonempty row-major slice preserves order. Its layout must cover
    // consecutive elements, and every shift of the innermost variable
    // counter must start on a tensor boundary. All other shifts are
    // multiples of that stride.
    if sizes.contains(&0) { return false; }
    let mut slice = FlatLayout::compact_row_major(&of.dims).expect("a nonempty tensor fits in memory");
    let stride = slice.modes[cut].stride;
    for (mode, &size) in slice.modes.iter_mut().zip(sizes) { mode.shape = size; }
    slice.is_contiguous().expect("a slice fits its source") && view_bytes(stride, of.element.bytes() as u64).is_some()
}

/// Writes out the loop at place `nth` of body `at`, turn by turn, if its turns take layers of one of `viewable`; and says
/// whether it did. The bodies within copies of its turn are as those they are copies of in whether all devices agree on
/// them.
fn written(local: &mut Local, (at, nth): (usize, usize), viewable: &HashSet<Value>) -> bool {
    let program = &local.program;
    let node = program.bodies[at].nodes[nth].clone();
    let Op::While { condition, body } = node.op else {
        return false;
    };
    let Some(Counted { nth: slot, first, step, turns }) = counted(program, (condition, body), &node.operands, &constants(program))
    else {
        return false;
    };
    let turn = &program.bodies[body];
    if !takes_layers(turn, slot, (viewable, &program.values)) {
        return false;
    }
    let (args, nodes, results) = (turn.args.clone(), turn.nodes.clone(), turn.results.clone());
    let from = local.program.clone();
    let program = &mut local.program;
    let mut shared = Vec::new();
    let mut written = Vec::new();
    let mut state = node.operands.clone();
    for nth in 0..turns {
        let (count, made) = constant(program, args[slot], first + i128::from(nth) * step);
        written.push(made);
        let mut names: HashMap<Value, Value> = args.iter().copied().zip(state.iter().copied()).collect();
        names.insert(args[slot], count);
        let Copied { nodes: copied, names, bodies } = copy(&from, program, &nodes, names);
        shared.extend(bodies.into_iter().filter(|(of, _)| local.shared.contains(of)).map(|(_, new)| new));
        written.extend(copied);
        state = results.iter().map(|of| names.get(of).copied().unwrap_or(*of)).collect();
    }
    let same: HashMap<Value, Value> = node.results.iter().copied().zip(state).collect();
    program.bodies[at].nodes.splice(nth..=nth, written).for_each(drop);
    rename(program, &[at], &same);
    local.shared.extend(shared);
    true
}
