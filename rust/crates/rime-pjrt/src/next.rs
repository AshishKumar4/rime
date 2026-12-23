//! Loops whose turns gather what they use from other devices, as the layers of a model in a scan gather their weights:
//! each turn gathers for the one after it, behind its own work.
//!
//! In a loop of a known number of turns, `E` is what a turn computes of nothing but its count and what the loop leaves as
//! it is, where an exchange is among it: a layer's slice of the weights, its cast, its gather. `R` is the rest. Before the
//! loop, `E` is done for the first turn. A turn of the new loop is two turns of the old one: `E` of the second beside `R`
//! of the first, then `E` of the next turn's first beside `R` of the second. That one goes where the first's was, as the
//! first's is used up by then, so nothing is copied, and the loop holds two layers' weights at a time. After the loop, the
//! one or two turns that are left gather no more than they use, so each layer is gathered once. This is what XLA's
//! collective pipeliner and its unrolling of loops for two buffers do together.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::Error;
use crate::flat::{Copied, Counted, constants, copy, counted, rename, steady};
use crate::number::{Element, Number};
use crate::partition::Local;
use crate::program::{Binary, Body, Compare, Literal, Node, Op, Program, Shape, Value};

/// Has each loop of `local` that can gather for its next turn do so, and says whether there was one.
pub(crate) fn ahead(local: &mut Local) -> Result<bool, Error> {
    let mut tried = BTreeSet::new();
    let mut changed = false;
    while let Some((at, nth)) = untried(&local.program, &tried) {
        let Op::While { body, .. } = local.program.bodies[at].nodes[nth].op else {
            return Err(Error::internal("an untried loop is no loop"));
        };
        tried.insert(body);
        if pipeline(local, at, nth, &mut tried) {
            // What the bodies of copies use from around them, for the loops among them that are still to come.
            local.program = local.program.clone().checked()?;
            changed = true;
        }
    }
    Ok(changed)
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

fn value(program: &mut Program, shape: Shape) -> Value {
    program.values.push(shape);
    program.values.len() - 1
}

/// A scalar of the type of `like` that is `val`, and the node that makes it.
fn constant(program: &mut Program, like: Value, val: i128) -> (Value, Node) {
    let element = program.values[like].element;
    let mut bytes = vec![0; element.bytes()];
    Number::Int(val as i64).write(element, &mut bytes);
    let at = value(program, Shape { element, dims: Vec::new() });
    (at, Node { op: Op::Constant(Literal { bytes, splat: true }), results: vec![at], ..Node::default() })
}

/// `a + b`, and the node that makes it.
fn sum(program: &mut Program, a: Value, b: Value) -> (Value, Node) {
    let at = value(program, program.values[a].clone());
    (at, Node { op: Op::Binary(Binary::Add), operands: vec![a, b], results: vec![at], ..Node::default() })
}

/// Has the loop at place `nth` of body `at` gather ahead, with what comes before and after it, if it gathers at all and
/// turns at least twice; and says whether it does. Its new turn joins `tried`.
fn pipeline(local: &mut Local, at: usize, nth: usize, tried: &mut BTreeSet<usize>) -> bool {
    let program = &local.program;
    let node = program.bodies[at].nodes[nth].clone();
    let Op::While { condition, body } = node.op else {
        return false;
    };
    let Some(Counted { nth: slot, first, step, turns }) =
        counted(program, (condition, body), &node.operands, &constants(program)).filter(|counted| counted.turns >= 2)
    else {
        return false;
    };
    let turn = &program.bodies[body];
    let counter = turn.args[slot];
    // What depends on nothing that changes from turn to turn but the count, and of that what depends on the count: what
    // depends on nothing at all is the same in every turn, and is not made again for each.
    let steady: HashSet<Value> = steady(turn, slot).into_iter().collect();
    let mut counted_on = HashSet::from([counter]);
    for node in turn.nodes.iter().filter(|node| node.results.iter().all(|at| steady.contains(at))) {
        if node.operands.iter().chain(&node.captures).any(|of| counted_on.contains(of)) {
            counted_on.extend(&node.results);
        }
    }
    // What exchanges of that need, but for what needs nothing, which each copy makes for itself.
    let made: HashMap<Value, usize> =
        turn.nodes.iter().enumerate().flat_map(|(nth, node)| node.results.iter().map(move |at| (*at, nth))).collect();
    let is_exchange = |node: &Node| matches!(node.op, Op::Exchange(_)) && node.results.iter().all(|at| counted_on.contains(at));
    let mut open: Vec<usize> = (0..turn.nodes.len()).filter(|nth| is_exchange(&turn.nodes[*nth])).collect();
    let mut early = BTreeSet::new();
    while let Some(nth) = open.pop() {
        let node = &turn.nodes[nth];
        let reads = || node.operands.iter().chain(&node.captures);
        if reads().next().is_none() || !early.insert(nth) {
            continue;
        }
        open.extend(reads().filter_map(|of| made.get(of)));
    }
    if early.is_empty() {
        return false;
    }
    // What the rest of the turn uses of it: what the loop holds from one turn for the next.
    let is_early = |of: &Value| made.get(of).is_some_and(|nth| early.contains(nth));
    let late = (0..turn.nodes.len()).filter(|nth| !early.contains(nth)).map(|nth| &turn.nodes[nth]);
    let mut held = Vec::new();
    for of in late.flat_map(|node| node.operands.iter().chain(&node.captures)).chain(&turn.results) {
        if is_early(of) && !held.contains(of) {
            held.push(*of);
        }
    }
    let gathers: Vec<Node> =
        (0..turn.nodes.len()).filter(|nth| early.contains(nth) || turn.nodes[*nth].operands.is_empty()).map(|nth| turn.nodes[nth].clone()).collect();
    let rest: Vec<Node> = (0..turn.nodes.len()).filter(|nth| !early.contains(nth)).map(|nth| turn.nodes[nth].clone()).collect();
    let (args, results) = (turn.args.clone(), turn.results.clone());

    let from = local.program.clone();
    // Loops and branches in copies whose conditions are the same on all devices, as those they are copies of.
    let (was_shared, shared) = (local.shared.clone(), std::cell::RefCell::new(BTreeSet::new()));
    let copied = |program: &mut Program, nodes: &[Node], names: HashMap<Value, Value>| {
        let Copied { nodes, names, bodies } = copy(&from, program, nodes, names);
        shared.borrow_mut().extend(bodies.into_iter().filter(|(of, _)| was_shared.contains(of)).map(|(_, new)| new));
        (nodes, names)
    };
    // `E` for the turn whose count is `count`, into `nodes`; what the rest uses of it.
    let gather = |program: &mut Program, count: Value, nodes: &mut Vec<Node>| -> Vec<Value> {
        let (copied, names) = copied(program, &gathers, HashMap::from([(counter, count)]));
        nodes.extend(copied);
        held.iter().map(|of| names[of]).collect()
    };
    // `R` of a turn given `state` and what `E` made, into `nodes`; what it leaves.
    let work = |program: &mut Program, state: &[Value], made: &[Value], nodes: &mut Vec<Node>| -> Vec<Value> {
        let names = args.iter().copied().zip(state.iter().copied()).chain(held.iter().copied().zip(made.iter().copied()));
        let (copied, names) = copied(program, &rest, names.collect());
        nodes.extend(copied);
        results.iter().map(|of| names.get(of).copied().unwrap_or(*of)).collect()
    };
    let program = &mut local.program;
    let mut before = Vec::new();
    let first_held = gather(program, node.operands[slot], &mut before);
    // Each pair of turns but the last one or two.
    let pairs = if turns % 2 == 1 { (turns - 1) / 2 } else { turns / 2 - 1 };
    let mut ends: Vec<Value> = node.operands.iter().copied().chain(first_held).collect();
    if pairs > 0 {
        let shapes: Vec<Shape> = ends.iter().map(|of| program.values[*of].clone()).collect();
        let turn_args: Vec<Value> = shapes.iter().map(|shape| value(program, shape.clone())).collect();
        let count = turn_args[slot];
        let (state, mine) = turn_args.split_at(args.len());
        let mut nodes = Vec::new();
        let (one, made_one) = constant(program, count, step);
        let (second, made_second) = sum(program, count, one);
        nodes.extend([made_one, made_second]);
        let other = gather(program, second, &mut nodes);
        let mut left = work(program, state, mine, &mut nodes);
        let (two, made_two) = constant(program, count, 2 * step);
        let (next, made_next) = sum(program, count, two);
        nodes.extend([made_two, made_next]);
        let mine_next = gather(program, next, &mut nodes);
        left[slot] = second;
        let mut left = work(program, &left, &other, &mut nodes);
        left[slot] = next;
        left.extend(mine_next);
        program.bodies.push(Body { args: turn_args, nodes, results: left });
        let turn_body = program.bodies.len() - 1;
        // As many pairs as are to be taken, which `counted` reads back.
        let condition_args: Vec<Value> = shapes.iter().map(|shape| value(program, shape.clone())).collect();
        let (limit, made_limit) = constant(program, condition_args[slot], first + i128::from(pairs) * 2 * step);
        let more = value(program, Shape { element: Element::Pred, dims: Vec::new() });
        let test = Node { op: Op::Compare(Compare::Lt), operands: vec![condition_args[slot], limit], results: vec![more], ..Node::default() };
        program.bodies.push(Body { args: condition_args, nodes: vec![made_limit, test], results: vec![more] });
        let condition_body = program.bodies.len() - 1;
        if local.shared.contains(&condition) {
            local.shared.insert(condition_body);
        }
        let program = &mut local.program;
        let loop_ends: Vec<Value> = shapes.into_iter().map(|shape| value(program, shape)).collect();
        before.push(Node {
            op: Op::While { condition: condition_body, body: turn_body },
            operands: ends,
            results: loop_ends.clone(),
            ..Node::default()
        });
        ends = loop_ends;
        tried.insert(turn_body);
    }
    let program = &mut local.program;
    let (state, mine) = ends.split_at(args.len());
    let left = if turns % 2 == 1 {
        work(program, state, mine, &mut before)
    } else {
        let (one, made_one) = constant(program, state[slot], step);
        let (second, made_second) = sum(program, state[slot], one);
        before.extend([made_one, made_second]);
        let other = gather(program, second, &mut before);
        let mut left = work(program, state, mine, &mut before);
        left[slot] = second;
        work(program, &left, &other, &mut before)
    };
    let same: HashMap<Value, Value> = node.results.iter().copied().zip(left).collect();
    program.bodies[at].nodes.splice(nth..=nth, before).for_each(drop);
    rename(program, &[at], &same);
    local.shared.extend(shared.into_inner());
    true
}
