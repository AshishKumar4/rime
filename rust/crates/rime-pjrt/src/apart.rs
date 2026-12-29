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
use crate::flat::{Copied, Copier, Counted, constant, constants, counted, counted_on, rename};
use crate::partition::Local;
use crate::program::{Body, Node, Op, Program, Shape, Value};

struct ApartState {
    fixed: HashMap<Value, i128>,
    hosted: HashSet<Value>,
    constants: HashSet<Value>,
    known: HashMap<Value, (bool, usize)>,
}

impl ApartState {
    fn new(program: &Program) -> Self {
        let fixed = constants(program);
        let hosted = crate::spaces::pinned(program);
        let const_roots: HashSet<Value> = program
            .bodies
            .iter()
            .flat_map(|b| &b.nodes)
            .filter(|n| matches!(n.op, Op::Constant(_) | Op::PartitionId))
            .flat_map(|n| n.results.iter().copied())
            .collect();
        let constants = named(program, &const_roots);
        let known = program
            .bodies
            .iter()
            .flat_map(|b| &b.nodes)
            .filter_map(|n| match (&n.op, &n.results[..]) {
                (Op::Constant(lit), &[v]) => Some((v, (lit.splat, lit.bytes.len()))),
                _ => None,
            })
            .collect();
        Self { fixed, hosted, constants, known }
    }

    fn ingest(&mut self, program: &Program, nodes: &[Node], new_bodies: std::ops::Range<usize>) {
        let mut scan_node = |n: &Node| {
            match (&n.op, &n.results[..]) {
                (Op::Constant(lit), &[v]) => {
                    self.known.insert(v, (lit.splat, lit.bytes.len()));
                    self.constants.insert(v);
                    if lit.splat && program.values[v].element.is_integer() {
                        let element = program.values[v].element;
                        let val = crate::number::Number::read(element, &lit.bytes).integer(element);
                        self.fixed.insert(v, val);
                    }
                }
                (Op::PartitionId, &[v]) => {
                    self.constants.insert(v);
                }
                _ => {
                    propagate_named(program, n, &mut self.constants);
                }
            }
        };
        for n in nodes {
            scan_node(n);
        }
        for b in new_bodies {
            for n in &program.bodies[b].nodes {
                scan_node(n);
            }
        }
        if !self.hosted.is_empty() {
            self.hosted = crate::spaces::pinned(program);
        }
    }
}

/// Has each loop of `local` that takes its products' operands from slices, at its count, of one of `viewable` (the
/// arguments in the device's memory) or a loop-invariant device tensor feeding a tensor-core/composite product
/// written out turn by turn.
pub(crate) fn write_out(local: &mut Local, viewable: &HashSet<Value>) -> Result<(), Error> {
    let viewable = &named(&local.program, viewable);
    let mut tried = BTreeSet::new();
    let mut copier = Copier::new(&local.program);
    let mut state = ApartState::new(&local.program);
    while let Some((at, nth)) = local.program.untried_loop(&tried) {
        let Op::While { body, .. } = local.program.bodies[at].nodes[nth].op else {
            return Err(Error::internal("an untried loop is no loop"));
        };
        tried.insert(body);
        if written(local, (at, nth), viewable, &mut copier, &mut state) {
            local.program.check_in_place()?;
        }
    }
    Ok(())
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

fn propagate_named(program: &Program, node: &Node, set: &mut HashSet<Value>) -> bool {
    if renamed(node, &program.values).is_some_and(|of| set.contains(&of)) {
        return set.insert(node.results[0]);
    }
    let mut grew = false;
    if matches!(node.op, Op::Barrier) {
        for (&of, &to) in node.operands.iter().zip(&node.results) {
            if set.contains(&of) {
                grew |= set.insert(to);
            }
        }
    }
    grew
}

/// `viewable` and what anywhere in `program` only names one of them otherwise ([`renamed`] or
/// through `Op::Barrier` for provenance only), as the stack a scan takes is often its argument
/// without the leading dimension of one that the argument has.
fn named(program: &Program, viewable: &HashSet<Value>) -> HashSet<Value> {
    let mut named = viewable.clone();
    let mut grew = true;
    while grew {
        grew = false;
        for node in program.bodies.iter().flat_map(|body| &body.nodes) {
            grew |= propagate_named(program, node, &mut named);
        }
    }
    named
}

/// Whether a product of `turn`, whose counter is its argument `counter`, takes an operand that is a slice, at a place
/// that resolves statically from the count (and constants) on every sliced axis and varies with the count on at least
/// one sliced axis, of one of `viewable` (or a loop-invariant device workspace tensor feeding a hardware
/// tensor-core/composite product), where nothing of the turn exchanges what depends on the count alone.
fn takes_layers(
    program: &Program,
    node: &Node,
    turn: &Body,
    counter: usize,
    viewable: &HashSet<Value>,
    state: &ApartState,
) -> bool {
    if !turn.nodes.iter().any(|n| matches!(n.op, Op::DynamicSlice)) {
        return false;
    }
    let values = &program.values;
    let counted_on = counted_on(turn, counter);
    let gathers = |node: &Node| matches!(node.op, Op::Exchange(_)) && node.results.iter().all(|at| counted_on.contains(at));
    if turn.nodes.iter().any(gathers) {
        return false;
    }
    let made: HashMap<Value, &Node> = turn.nodes.iter().flat_map(|node| node.results.iter().map(move |at| (*at, node))).collect();
    // Values in `turn` guaranteed to fold to compile-time literals under `simplify::folded` once
    // `turn.args[counter]` is substituted with each iteration's scalar literal, plus the subset
    // that actually varies with the loop counter. Only seed constants actually referenced by `turn`.
    let mut known: HashMap<Value, (bool, usize)> = HashMap::new();
    for n in &turn.nodes {
        for &v in n.operands.iter().chain(&n.captures) {
            if let Some(&info) = state.known.get(&v) {
                known.insert(v, info);
            }
        }
    }
    let counter_val = turn.args[counter];
    known.insert(counter_val, (true, values[counter_val].element.bytes()));
    let mut varies: HashSet<Value> = HashSet::from([counter_val]);
    for n in &turn.nodes {
        if let Some(folded) = crate::simplify::folds_to_literals(program, n, &known) {
            for (&res, info) in n.results.iter().zip(folded) {
                known.insert(res, info);
            }
            if n.operands.iter().chain(&n.captures).any(|of| varies.contains(of)) {
                varies.extend(&n.results);
            }
        }
    }
    // What a value is the bytes of, through what only names them otherwise (including `Op::Barrier`
    // for provenance only; the barrier node and its ordering stay intact).
    let source = |mut value: Value| {
        while let Some(node) = made.get(&value) {
            if let Some(of) = renamed(node, values) {
                value = of;
            } else if matches!(node.op, Op::Barrier)
                && let Some(pos) = node.results.iter().position(|&r| r == value)
                && let Some(&of) = node.operands.get(pos)
            {
                value = of;
            } else {
                break;
            }
        }
        value
    };
    let outer_invariant = |of: Value| -> Option<Value> {
        let base = source(of);
        if made.contains_key(&base) {
            return None;
        }
        if let Some(pos) = turn.args.iter().position(|&a| a == base) {
            (turn.results[pos] == base).then_some(node.operands[pos])
        } else {
            Some(base)
        }
    };
    let hardware_product = |n: &Node| match &n.op {
        Op::Grouped(_) | Op::Composite(_) => crate::kernel::product(&n.op),
        Op::Dot(dot) => {
            crate::kernel::on_tensor_cores(dot, &values[n.operands[0]], &values[n.operands[1]], &values[n.results[0]])
        }
        _ => false,
    };
    let layer = |value: Value, hw_prod: bool| match made.get(&source(value)) {
        Some(Node { op: Op::DynamicSlice, operands, results, .. }) => {
            let (of, starts) = (operands[0], &operands[1..]);
            let of_dims = &values[of].dims;
            let res_dims = &values[results[0]].dims;
            if !viewed_slice(&values[of], res_dims) {
                return false;
            }
            let mut any_varying = false;
            for (dim, &start) in starts.iter().enumerate() {
                if res_dims[dim] != of_dims[dim] {
                    if !known.contains_key(&start) {
                        return false;
                    }
                    any_varying |= varies.contains(&start);
                }
            }
            if !any_varying {
                return false;
            }
            if viewable.contains(&of) {
                return true;
            }
            hw_prod
                && outer_invariant(of)
                    .is_some_and(|outer| !state.hosted.contains(&outer) && !state.constants.contains(&outer))
        }
        _ => false,
    };
    turn.nodes.iter().any(|n| {
        let is_prod = crate::kernel::product(&n.op);
        if !is_prod {
            return false;
        }
        let hw = hardware_product(n);
        n.operands.iter().any(|operand| layer(*operand, hw))
    })
}

/// Whether a slice of `of` of extents `sizes`, wherever it starts, is bytes side by side of it from a place where any
/// tensor may start: what the fuser makes a view of a copy of (`Fuser::finish`, `rime_graph::ALIGN`), as a layer of a
/// stack is. Its extents are the whole of `of`'s past the innermost one that is not, and one before that.
fn viewed_slice(of: &Shape, sizes: &[u64]) -> bool {
    let Some(cut) = (0..of.dims.len()).rfind(|dim| sizes[*dim] != of.dims[*dim]) else {
        return false;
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

/// Whether `turn` builds at least one stack via `DynamicUpdateSlice` along axis 0 at the loop
/// counter whose result in `parent` is exclusively unpacked by static stride-1 axis-0 slices
/// covering at least `turns` distinct positions. Unrolling such a loop lets `simplify` resolve
/// each slice directly to its turn's producer and eliminates the entire intermediate stack buffer.
fn builds_sliced_stacks(
    program: &Program,
    parent_idx: usize,
    node: &Node,
    turn: &Body,
    counter: usize,
    turns: u64,
) -> bool {
    if turns == 0 {
        return false;
    }
    let counted = counted_on(turn, counter);
    let gathers =
        |n: &Node| matches!(n.op, Op::Exchange(_)) && n.results.iter().all(|at| counted.contains(at));
    if turn.nodes.iter().any(gathers) {
        return false;
    }
    let made: HashMap<Value, &Node> =
        turn.nodes.iter().flat_map(|n| n.results.iter().map(move |&at| (at, n))).collect();
    let parent = &program.bodies[parent_idx];
    for (slot, (&arg, &res_in_turn)) in turn.args.iter().zip(&turn.results).enumerate() {
        let res = node.results[slot];
        let res_shape = &program.values[res];
        if res_shape.count() == 0 || res_shape.dims.is_empty() {
            continue;
        }
        let Some(Node { op: Op::DynamicUpdateSlice, operands, .. }) = made.get(&res_in_turn) else {
            continue;
        };
        let [old, upd, starts @ ..] = operands.as_slice() else { continue };
        if *old != arg
            || starts.is_empty()
            || !counted.contains(&starts[0])
            || program.values[*upd].dims[1..] != res_shape.dims[1..]
        {
            continue;
        }
        if parent.results.contains(&res) {
            continue;
        }
        let mut distinct = BTreeSet::new();
        let mut all_slices = true;
        for user in &parent.nodes {
            if user.captures.contains(&res) {
                all_slices = false;
                break;
            }
            if !user.operands.contains(&res) {
                continue;
            }
            let (Op::Slice { start, stride }, [src]) = (&user.op, user.operands.as_slice()) else {
                all_slices = false;
                break;
            };
            let out_dims = &program.values[user.results[0]].dims;
            let full_inner = (1..res_shape.dims.len())
                .all(|d| start[d] == 0 && out_dims[d] == res_shape.dims[d]);
            if *src != res || !stride.iter().all(|&s| s == 1) || !full_inner {
                all_slices = false;
                break;
            }
            distinct.insert(start[0]);
        }
        if all_slices && distinct.len() as u64 >= turns {
            return true;
        }
    }
    false
}

/// Writes out the loop at place `nth` of body `at`, turn by turn, if its turns take layers of one of `viewable`
/// or build stacks that the parent unpacks statically; and says whether it did. The bodies within copies of its
/// turn are as those they are copies of in whether all devices agree on them.
fn written(
    local: &mut Local,
    (at, nth): (usize, usize),
    viewable: &HashSet<Value>,
    copier: &mut Copier,
    state: &mut ApartState,
) -> bool {
    let program = &local.program;
    let node = program.bodies[at].nodes[nth].clone();
    let Op::While { condition, body } = node.op else {
        return false;
    };
    let Some(Counted { nth: slot, first, step, turns }) = counted(program, (condition, body), &node.operands, &state.fixed)
    else {
        return false;
    };
    let turn = &program.bodies[body];
    if turns != 1
        && !takes_layers(program, &node, turn, slot, viewable, state)
        && !builds_sliced_stacks(program, at, &node, turn, slot, u64::from(turns))
    {
        return false;
    }
    let (args, nodes, results) = (turn.args.clone(), turn.nodes.clone(), turn.results.clone());
    let program = &mut local.program;
    let prev_bodies = program.bodies.len();
    let mut shared = Vec::new();
    let mut written = Vec::new();
    let mut state_vals = node.operands.clone();
    for nth in 0..turns {
        let (count, made) = constant(program, args[slot], first + i128::from(nth) * step);
        written.push(made);
        let mut names: HashMap<Value, Value> = args.iter().copied().zip(state_vals.iter().copied()).collect();
        names.insert(args[slot], count);
        let Copied { nodes: copied, names, bodies } = copier.copy(program, &nodes, names);
        shared.extend(bodies.into_iter().filter(|(of, _)| local.shared.contains(of)).map(|(_, new)| new));
        written.extend(copied);
        state_vals = results.iter().map(|of| names.get(of).copied().unwrap_or(*of)).collect();
    }
    let same: HashMap<Value, Value> = node.results.iter().copied().zip(state_vals).collect();
    let added_len = written.len();
    program.bodies[at].nodes.splice(nth..=nth, written).for_each(drop);
    rename(program, &[at], &same);
    let new_bodies = prev_bodies..program.bodies.len();
    let spliced: Vec<Node> = program.bodies[at].nodes[nth..nth + added_len].to_vec();
    state.ingest(program, &spliced, new_bodies);
    local.shared.extend(shared);
    true
}
