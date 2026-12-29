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
use crate::flat::{Copied, Copier, Counted, constant, constants, counted, counted_on, rename, value};
use crate::number::Element;
use crate::partition::Local;
use crate::program::{Binary, Body, Compare, Node, Op, Program, Shape, Value};

/// Has each loop of `local` that can gather for its next turn do so, and says whether there was one.
pub(crate) fn ahead(local: &mut Local) -> Result<bool, Error> {
    let mut tried = BTreeSet::new();
    let mut changed = false;
    let mut copier = Copier::new(&local.program);
    let mut fixed = constants(&local.program);
    let mut open = vec![local.program.main().body];
    let mut seen = HashSet::new();
    while let Some(at) = open.pop() {
        if !seen.insert(at) {
            continue;
        }
        let mut todo: Vec<Node> = std::mem::take(&mut local.program.bodies[at].nodes).into_iter().rev().collect();
        let mut done: Vec<Node> = Vec::with_capacity(todo.len());
        let mut body_same: HashMap<Value, Value> = HashMap::new();
        while let Some(mut node) = todo.pop() {
            if !body_same.is_empty() {
                if node.captures.iter().any(|v| body_same.contains_key(v)) {
                    let child_bodies = node.op.bodies();
                    if !child_bodies.is_empty() {
                        rename(&mut local.program, &child_bodies, &body_same);
                    }
                }
                let resolve = |value: &mut Value| {
                    while let Some(&other) = body_same.get(value) {
                        *value = other;
                    }
                };
                node.operands.iter_mut().chain(&mut node.captures).for_each(resolve);
            }
            if let Op::While { body, .. } = node.op
                && tried.insert(body)
                && let Some((before, same)) = pipeline(local, &node, &mut tried, &mut copier, &mut fixed)
            {
                body_same.extend(same);
                todo.extend(before.into_iter().rev());
                changed = true;
                continue;
            }
            open.extend(node.op.bodies());
            if let Op::Composite(composite) = &node.op
                && !composite.name.starts_with("rime.")
            {
                open.push(local.program.functions[composite.function].body);
            }
            done.push(node);
        }
        if !body_same.is_empty() {
            for value in &mut local.program.bodies[at].results {
                while let Some(&other) = body_same.get(value) {
                    *value = other;
                }
            }
        }
        local.program.bodies[at].nodes = done;
    }
    if changed {
        local.program.check_in_place()?;
    }
    Ok(changed)
}

/// Advance either direction without encoding a negative unsigned stride.
fn advance(program: &mut Program, count: Value, step: i128, nodes: &mut Vec<Node>) -> Value {
    let (stride, literal) = constant(program, count, step.abs());
    let at = value(program, program.values[count].clone());
    let op = Op::Binary(if step < 0 { Binary::Subtract } else { Binary::Add });
    nodes.extend([literal, Node { op, operands: vec![count, stride], results: vec![at], ..Node::default() }]);
    at
}

/// Has the loop `node` gather ahead, with what comes before and after it, if it gathers at all and
/// turns at least twice; returns replacement nodes (with captures populated) and result renamings.
/// Its new turn joins `tried`.
fn pipeline(
    local: &mut Local,
    node: &Node,
    tried: &mut BTreeSet<usize>,
    copier: &mut Copier,
    fixed: &mut HashMap<Value, i128>,
) -> Option<(Vec<Node>, HashMap<Value, Value>)> {
    let program = &local.program;
    let Op::While { condition, body } = node.op else {
        return None;
    };
    let Counted { nth: slot, first, step, turns } =
        counted(program, (condition, body), &node.operands, fixed).filter(|counted| counted.turns >= 2)?;
    let turn = &program.bodies[body];
    let counter = turn.args[slot];
    // What depends on the count and on nothing else that changes from turn to turn: what depends on nothing at all is the
    // same in every turn, and is not made again for each.
    let counted_on = counted_on(turn, slot);
    // What exchanges of that need, but for what needs nothing, which each copy makes for itself.
    let made: HashMap<Value, usize> =
        turn.nodes.iter().enumerate().flat_map(|(nth, node)| node.results.iter().map(move |at| (*at, nth))).collect();
    let is_exchange = |node: &Node| matches!(node.op, Op::Exchange(_))
        && node.results.iter().all(|at| counted_on.contains(at));
    let mut open: Vec<usize> = (0..turn.nodes.len()).filter(|nth| is_exchange(&turn.nodes[*nth])).collect();
    let mut early = BTreeSet::new();
    let mut sources = BTreeSet::new();
    while let Some(nth) = open.pop() {
        let node = &turn.nodes[nth];
        let reads = || node.operands.iter().chain(&node.captures);
        if reads().next().is_none() {
            sources.insert(nth);
            continue;
        }
        if !early.insert(nth) {
            continue;
        }
        open.extend(reads().filter_map(|of| made.get(of)));
    }
    if early.is_empty() {
        return None;
    }
    // What the rest of the turn uses of it: what the loop holds from one turn for the next.
    let is_early = |of: &Value| made.get(of).is_some_and(|nth| early.contains(nth));
    let late = (0..turn.nodes.len()).filter(|nth| !early.contains(nth)).map(|nth| &turn.nodes[nth]);
    let mut held = Vec::new();
    let mut held_seen = HashSet::new();
    for of in late.flat_map(|node| node.operands.iter().chain(&node.captures)).chain(&turn.results) {
        if is_early(of) && held_seen.insert(*of) {
            held.push(*of);
        }
    }
    let gathers: Vec<Node> = early.union(&sources).map(|&nth| turn.nodes[nth].clone()).collect();
    let rest: Vec<Node> = (0..turn.nodes.len()).filter(|nth| !early.contains(nth)).map(|nth| turn.nodes[nth].clone()).collect();
    let (args, results) = (turn.args.clone(), turn.results.clone());

    // Loops and branches in copies whose conditions are the same on all devices, as those they are copies of.
    let (was_shared, shared, copier, new_bodies) = (
        local.shared.clone(),
        std::cell::RefCell::new(BTreeSet::new()),
        std::cell::RefCell::new(copier),
        std::cell::RefCell::new(Vec::<(usize, usize)>::new()),
    );
    let copied = |program: &mut Program, nodes: &[Node], names: HashMap<Value, Value>| {
        let Copied { nodes, names, bodies } = copier.borrow_mut().copy(program, nodes, names);
        shared.borrow_mut().extend(bodies.iter().filter(|(of, _)| was_shared.contains(of)).map(|(_, new)| *new));
        new_bodies.borrow_mut().extend(bodies);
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
    let prev_bodies = program.bodies.len();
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
        let second = advance(program, count, step, &mut nodes);
        let other = gather(program, second, &mut nodes);
        let mut left = work(program, state, mine, &mut nodes);
        let next = advance(program, count, 2 * step, &mut nodes);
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
        let direction = if step > 0 { Compare::Lt } else { Compare::Gt };
        let test = Node { op: Op::Compare(direction), operands: vec![condition_args[slot], limit], results: vec![more], ..Node::default() };
        program.bodies.push(Body { args: condition_args, nodes: vec![made_limit, test], results: vec![more] });
        let condition_body = program.bodies.len() - 1;
        new_bodies.borrow_mut().push((body, turn_body));
        new_bodies.borrow_mut().push((condition, condition_body));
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
        let second = advance(program, state[slot], step, &mut before);
        let other = gather(program, second, &mut before);
        let mut left = work(program, state, mine, &mut before);
        left[slot] = second;
        work(program, &left, &other, &mut before)
    };
    let same: HashMap<Value, Value> = node.results.iter().copied().zip(left).collect();
    let new_bodies = new_bodies.into_inner();
    crate::program::populate_captures(program, &mut before, &new_bodies);
    crate::flat::record_constants(program, &before, fixed);
    for b in prev_bodies..program.bodies.len() {
        crate::flat::record_constants(program, &program.bodies[b].nodes, fixed);
    }
    local.shared.extend(shared.into_inner());
    Some((before, same))
}
