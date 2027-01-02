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
            .filter(|n| matches!(n.op, Op::Constant(_) | Op::PartitionId | Op::ReplicaId | Op::DynamicDim { .. } | Op::Work(_)))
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
                (Op::PartitionId | Op::ReplicaId | Op::DynamicDim { .. } | Op::Work(_), &[v]) => {
                    self.constants.insert(v);
                }
                _ => {
                    propagate_named(program, n, &mut self.constants);
                }
            }
        };
        let all_nodes = || {
            nodes
                .iter()
                .chain(new_bodies.clone().flat_map(|b| program.bodies[b].nodes.iter()))
        };
        for n in all_nodes() {
            scan_node(n);
        }
        if !self.hosted.is_empty() {
            loop {
                let before = self.hosted.len();
                for n in all_nodes() {
                    crate::spaces::spread(program, n, &mut self.hosted);
                }
                if self.hosted.len() == before {
                    break;
                }
            }
        }
    }
}

enum StackUse {
    Slices(BTreeSet<u64>),
    Other,
}

/// Tracks remaining users and body results for a single body during `write_out` so
/// `builds_sliced_stacks` queries stay `O(1)` per stack loop even across lazy `same` merges.
struct BodyUses {
    results: HashSet<Value>,
    uses: HashMap<Value, StackUse>,
}

impl BodyUses {
    fn build(body: &Body, values: &[Shape]) -> Self {
        let mut this = Self {
            results: body.results.iter().copied().collect(),
            uses: HashMap::new(),
        };
        for node in &body.nodes {
            this.record_node(node, values);
        }
        this
    }

    fn record_node(&mut self, node: &Node, values: &[Shape]) {
        for &v in &node.captures {
            self.uses.insert(v, StackUse::Other);
        }
        if let (Op::Slice { start, stride }, [src]) = (&node.op, node.operands.as_slice()) {
            let src_dims = &values[*src].dims;
            let out_dims = &values[node.results[0]].dims;
            let valid = !src_dims.is_empty()
                && stride.iter().all(|&s| s == 1)
                && (1..src_dims.len()).all(|d| start[d] == 0 && out_dims[d] == src_dims[d]);
            if valid {
                match self.uses.entry(*src) {
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        if let StackUse::Slices(set) = e.get_mut() {
                            set.insert(start[0]);
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(StackUse::Slices(BTreeSet::from([start[0]])));
                    }
                }
                return;
            }
        }
        for &v in &node.operands {
            self.uses.insert(v, StackUse::Other);
        }
    }

    fn merge_same(&mut self, new_same: &[(Value, Value)]) {
        for &(old, new) in new_same {
            if old == new {
                continue;
            }
            if self.results.remove(&old) {
                self.results.insert(new);
            }
            let Some(moved) = self.uses.remove(&old) else {
                continue;
            };
            match (self.uses.get_mut(&new), moved) {
                (Some(StackUse::Other), _) => {}
                (Some(StackUse::Slices(dst)), StackUse::Slices(src)) => dst.extend(src),
                (Some(slot), StackUse::Other) => *slot = StackUse::Other,
                (None, moved) => {
                    self.uses.insert(new, moved);
                }
            }
        }
    }

    fn unpacked_by_at_least(&self, value: Value, turns: u64) -> bool {
        if self.results.contains(&value) {
            return false;
        }
        matches!(self.uses.get(&value), Some(StackUse::Slices(distinct)) if distinct.len() as u64 >= turns)
    }
}

struct Unrolled {
    nodes: Vec<Node>,
    same: Vec<(Value, Value)>,
}

fn resolve_same(same: &HashMap<Value, Value>, mut value: Value) -> Value {
    while let Some(&other) = same.get(&value) {
        value = other;
    }
    value
}

fn apply_same(node: &mut Node, same: &HashMap<Value, Value>) {
    for v in node.operands.iter_mut().chain(&mut node.captures) {
        *v = resolve_same(same, *v);
    }
}

fn recompute_node_hosted(program: &Program, node: &Node, hosted: &mut HashSet<Value>) {
    for &r in &node.results {
        hosted.remove(&r);
    }
    let sub = node.op.bodies();
    if sub.is_empty() {
        crate::spaces::spread(program, node, hosted);
        return;
    }
    let mut stack = sub;
    let mut bodies = Vec::new();
    while let Some(b) = stack.pop() {
        bodies.push(b);
        let body = &program.bodies[b];
        for &a in &body.args {
            hosted.remove(&a);
        }
        for n in &body.nodes {
            for &r in &n.results {
                hosted.remove(&r);
            }
            stack.extend(n.op.bodies());
        }
    }
    loop {
        let before = hosted.len();
        crate::spaces::spread(program, node, hosted);
        for &b in &bodies {
            for n in &program.bodies[b].nodes {
                crate::spaces::spread(program, n, hosted);
            }
        }
        if hosted.len() == before {
            break;
        }
    }
}

/// Has each loop of `local` that takes its products' operands from slices, at its count, of one of `viewable` (the
/// arguments in the device's memory) or a loop-invariant device tensor feeding a tensor-core/composite product
/// written out turn by turn.
pub(crate) fn write_out(local: &mut Local, viewable: &HashSet<Value>) -> Result<(), Error> {
    let viewable = &named(&local.program, viewable);
    let mut copier = Copier::new(&local.program);
    let mut state = ApartState::new(&local.program);
    let mut open = vec![local.program.main().body];
    let mut seen = HashSet::new();
    let mut any_written = false;

    while let Some(at) = open.pop() {
        if !seen.insert(at) {
            continue;
        }
        let mut body_uses = BodyUses::build(&local.program.bodies[at], &local.program.values);
        let mut todo: Vec<(Node, usize)> = std::mem::take(&mut local.program.bodies[at].nodes)
            .into_iter()
            .rev()
            .map(|n| (n, 0usize))
            .collect();
        let mut out = Vec::with_capacity(todo.len());
        let mut same: HashMap<Value, Value> = HashMap::new();
        let mut demote_epoch = 0usize;

        while let Some((mut node, epoch)) = todo.pop() {
            if epoch < same.len() {
                apply_same(&mut node, &same);
                let sub = node.op.bodies();
                if !sub.is_empty() {
                    rename(&mut local.program, &sub, &same);
                }
            }
            if epoch < demote_epoch {
                recompute_node_hosted(&local.program, &node, &mut state.hosted);
            }
            if matches!(node.op, Op::While { .. })
                && let Some(Unrolled { nodes: written, same: new_same }) =
                    unroll(local, &body_uses, &node, viewable, &mut copier, &mut state)
            {
                let mut demoted = false;
                for &(old, new) in &new_same {
                    if state.hosted.contains(&old) && !state.hosted.contains(&new) {
                        state.hosted.remove(&old);
                        demoted = true;
                    }
                }
                body_uses.merge_same(&new_same);
                for n in &written {
                    body_uses.record_node(n, &local.program.values);
                }
                same.extend(new_same);
                let cur_epoch = same.len();
                if demoted {
                    demote_epoch = cur_epoch;
                }
                todo.extend(written.into_iter().rev().map(|n| (n, cur_epoch)));
                any_written = true;
                continue;
            }
            out.push(node);
        }

        if !same.is_empty() {
            for r in &mut local.program.bodies[at].results {
                *r = resolve_same(&same, *r);
            }
        }
        for node in &out {
            open.extend(node.op.bodies());
            if let Op::Composite(composite) = &node.op
                && !composite.name.starts_with("rime.")
            {
                open.push(local.program.functions[composite.function].body);
            }
        }
        local.program.bodies[at].nodes = out;
    }

    if any_written {
        local.program.check_in_place()?;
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
    uses: &BodyUses,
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
        if uses.unpacked_by_at_least(res, turns) {
            return true;
        }
    }
    false
}

/// Writes out `node` (an `Op::While`), turn by turn, if its turns take layers of one of `viewable`
/// or build stacks that the parent unpacks statically, returning the unrolled nodes and
/// `(old_result, final_state_val)` renamings. The bodies within copies of its turn are as those
/// they are copies of in whether all devices agree on them.
fn unroll(
    local: &mut Local,
    uses: &BodyUses,
    node: &Node,
    viewable: &HashSet<Value>,
    copier: &mut Copier,
    state: &mut ApartState,
) -> Option<Unrolled> {
    let program = &local.program;
    let Op::While { condition, body } = node.op else {
        return None;
    };
    let Counted { nth: slot, first, step, turns } = counted(program, (condition, body), &node.operands, &state.fixed)?;
    let turn = &program.bodies[body];
    if turns != 1
        && !takes_layers(program, node, turn, slot, viewable, state)
        && !builds_sliced_stacks(program, uses, node, turn, slot, u64::from(turns))
    {
        return None;
    }
    let (args, turn_nodes, results) = (turn.args.clone(), turn.nodes.clone(), turn.results.clone());
    let program = &mut local.program;
    let prev_bodies = program.bodies.len();
    let mut shared = Vec::new();
    let mut written = Vec::new();
    let mut state_vals = node.operands.clone();
    for turn_idx in 0..turns {
        let (count, made) = constant(program, args[slot], first + i128::from(turn_idx) * step);
        written.push(made);
        let mut names: HashMap<Value, Value> = args.iter().copied().zip(state_vals.iter().copied()).collect();
        names.insert(args[slot], count);
        let Copied { mut nodes, names, bodies } = copier.copy(program, &turn_nodes, names);
        if !bodies.is_empty() {
            crate::program::populate_captures(&mut program.bodies, &mut nodes, bodies.iter().map(|&(_, id)| id));
        }
        shared.extend(bodies.into_iter().filter(|(of, _)| local.shared.contains(of)).map(|(_, new)| new));
        written.extend(nodes);
        state_vals = results.iter().map(|of| names.get(of).copied().unwrap_or(*of)).collect();
    }
    let new_same: Vec<(Value, Value)> = node.results.iter().copied().zip(state_vals).collect();
    let new_bodies = prev_bodies..program.bodies.len();
    state.ingest(program, &written, new_bodies);
    local.shared.extend(shared);
    Some(Unrolled { nodes: written, same: new_same })
}
