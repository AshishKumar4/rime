//! Which values are in the host's memory: what `annotate_device_placement` offloads there (`Op::Place`), and what is made
//! of that by moving it alone, until it is placed on the device again. XLA's host offloading keeps them so: JAX writes
//! it for what is kept for the way back, and under a scan puts each turn's part into one tensor that the loop hands on.

use std::collections::HashSet;

use crate::Error;
use crate::frames::name_of;
use crate::program::{Node, Op, Program, Space, Value};

/// Values of `program` residing in pinned host memory (`Space::PinnedHost`), propagated through
/// pure movement and loop state without rejecting invalid compute users yet.
pub(crate) fn pinned(program: &Program) -> HashSet<Value> {
    let main = program.main();
    let args = &program.bodies[main.body].args;
    let mut hosted: HashSet<_> = args.iter().zip(&main.params)
        .filter_map(|(&arg, param)| (param.space == Space::PinnedHost).then_some(arg))
        .collect();
    // What a loop's turn makes of it may be what an earlier operation hands on: until nothing more is found.
    loop {
        let before = hosted.len();
        for node in program.bodies.iter().flat_map(|body| &body.nodes) {
            spread(program, node, &mut hosted);
        }
        if hosted.len() == before {
            break;
        }
    }
    hosted
}

/// The values of `program`, which is as `flat` has it, that are in the host's memory. Only what moves them reads one: its
/// placement elsewhere, a reshape, transpose, broadcast or slice of it, an update of it or into it, or a loop that hands
/// it on. Anything else
/// would compute with the host's memory, over the bus, where the program says it is to be brought back first.
pub(crate) fn hosted(program: &Program) -> Result<HashSet<Value>, Error> {
    let hosted = pinned(program);
    for node in program.bodies.iter().flat_map(|body| &body.nodes) {
        let read = node.operands.iter().enumerate().find(|(nth, value)| hosted.contains(value) && !moves(&node.op, *nth));
        if let Some((nth, _)) = read {
            return Err(Error::unimplemented(format!(
                "{}, whose operand {nth} is in the host's memory: it is to be placed on the device first",
                name_of(program, node)
            )));
        }
    }
    Ok(hosted)
}

/// Adds to `hosted` what `node` makes in the host's memory, of what is there already.
pub(crate) fn spread(program: &Program, node: &Node, hosted: &mut HashSet<Value>) {
    let is = |hosted: &HashSet<Value>, value: &Value| hosted.contains(value);
    match &node.op {
        Op::Place(Space::PinnedHost) => {
            hosted.insert(node.results[0]);
        }
        op if (op.is_move() || matches!(op, Op::Bitcast | Op::BitcastBytes | Op::Constrain(_) | Op::PropagationBarrier { .. })) && is(hosted, &node.operands[0]) => {
            hosted.insert(node.results[0]);
        }
        Op::Same | Op::Barrier => {
            let moved = node.operands.iter().zip(&node.results).filter(|(operand, _)| is(hosted, operand));
            let moved: Vec<Value> = moved.map(|(_, result)| *result).collect();
            hosted.extend(moved);
        }
        // What is put into it, or what it is put into.
        Op::DynamicUpdateSlice if is(hosted, &node.operands[0]) || is(hosted, &node.operands[1]) => {
            hosted.insert(node.results[0]);
        }
        // A state that starts there, or that a turn leaves there, is there in every turn and after the last.
        Op::While { condition, body } => {
            let (condition, body) = (&program.bodies[*condition], &program.bodies[*body]);
            for nth in 0..node.results.len() {
                if is(hosted, &node.operands[nth]) || is(hosted, &body.results[nth]) {
                    hosted.extend([body.args[nth], condition.args[nth], node.results[nth]]);
                }
            }
        }
        Op::Case { bodies } => {
            for nth in 0..node.results.len() {
                if bodies.iter().any(|body| is(hosted, &program.bodies[*body].results[nth])) {
                    hosted.insert(node.results[nth]);
                }
            }
        }
        _ => {}
    }
}

/// Whether `op` only moves its operand number `nth`, without computing with its elements.
const fn moves(op: &Op, nth: usize) -> bool {
    match op {
        Op::Place(_) | Op::Bitcast | Op::BitcastBytes | Op::Constrain(_) | Op::PropagationBarrier { .. } | Op::Same | Op::Barrier | Op::While { .. } => true,
        Op::DynamicUpdateSlice => nth < 2,
        op => op.is_move() && nth == 0,
    }
}
