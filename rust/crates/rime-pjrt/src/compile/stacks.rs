//! Row stores made by a scan. A write-only chain can start in fresh
//! storage exactly when the writes cover the buffer before any observer.
//! Follow the paired turns and the peeled suffix made by `next::ahead`
//! without enumerating iterations or allocating anything per row.

use std::collections::{HashMap, HashSet};

use super::{Action, Step, Tensor};
use crate::flat::{constants, counted, induction};
use crate::program::{Binary, Body, Compare, Node, Op, Program, Value};

#[derive(Default)]
pub(super) struct Stacks {
    /// Stack results for the memory report.
    pub(super) results: HashMap<Value, Value>,
    /// Loop results that need no seed and the stores completing their coverage.
    pub(super) fresh: HashMap<Value, Value>,
}

/// Endpoints of a scalar affine in the turn number. Only exact arithmetic
/// within the scalar's range is propagated. A changing comparison is
/// unknown, including where only the interior can be equal.
#[derive(Clone, Copy)]
struct Line(i128, i128);

impl Line {
    fn low(self) -> i128 { self.0.min(self.1) }
    fn high(self) -> i128 { self.0.max(self.1) }
    fn fixed(self) -> Option<i128> { (self.0 == self.1).then_some(self.0) }

    fn compare(self, op: Compare, other: Self) -> Option<Self> {
        let lo = (self.0 - other.0).min(self.1 - other.1);
        let hi = (self.0 - other.0).max(self.1 - other.1);
        let same = match op {
            Compare::Eq | Compare::Ne if lo == 0 && hi == 0 => op == Compare::Eq,
            Compare::Eq | Compare::Ne if lo > 0 || hi < 0 => op == Compare::Ne,
            Compare::Lt | Compare::Ge if hi < 0 || lo >= 0 => (op == Compare::Lt) == (hi < 0),
            Compare::Gt | Compare::Le if lo > 0 || hi <= 0 => (op == Compare::Gt) == (lo > 0),
            _ => return None,
        };
        Some(Self(same.into(), same.into()))
    }
}

type Lines = HashMap<Value, Line>;

fn propagate(program: &Program, node: &Node, known: &Lines) -> Option<(Value, Line)> {
    let [out] = node.results[..] else { return None };
    let shape = &program.values[out];
    if !shape.dims.is_empty() { return None; }
    let get = |v: &Value| known.get(v).copied();
    let line = match (&node.op, node.operands.as_slice()) {
        (Op::Binary(op), [a, b]) => {
            let (a, b) = (get(a)?, get(b)?);
            match op {
                Binary::Add => Line(a.0 + b.0, a.1 + b.1),
                Binary::Subtract => Line(a.0 - b.0, a.1 - b.1),
                Binary::Multiply if a.fixed().is_some() || b.fixed().is_some() =>
                    Line(a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?),
                _ => return None,
            }
        }
        (Op::Compare(op), [a, b]) => return Some((out, get(a)?.compare(*op, get(b)?)?)),
        (Op::Select, [pred, yes, no]) => get(if get(pred)?.fixed()? != 0 { yes } else { no })?,
        (Op::Convert | Op::Reshape, [a]) => get(a)?,
        _ => return None,
    };
    (shape.element.represents(line.0) && shape.element.represents(line.1)).then_some((out, line))
}

/// A single update can extend a chain. Inside the loop, its last
/// result must only be returned in the original state position. A
/// second use, even another return, can expose unwritten rows.
enum Use<'a> {
    One(&'a Node),
    Returned(usize),
    Observed,
}

fn consumers(body: &Body) -> HashMap<Value, Use<'_>> {
    let mut uses = HashMap::new();
    let mut note = |v, how| {
        uses.entry(v).and_modify(|one| *one = Use::Observed).or_insert(how);
    };
    for node in &body.nodes {
        for &v in &node.operands { note(v, Use::One(node)); }
        for &v in &node.captures { note(v, Use::Observed); }
    }
    for (slot, &v) in body.results.iter().enumerate() { note(v, Use::Returned(slot)); }
    uses
}

/// Shared single-write check for direct `within` slice assembly of a `Kernel` output slot
/// (allows multi-launch kernels such as split-K/merge or attention/merge when exactly one launch
/// writes `out_pos` and no launch clears it).
pub(super) fn kernel_single_write_slot(kernel: &crate::kernel::Kernel, out_pos: usize) -> bool {
    let target = rime_xla::compile::LaunchSlot::Result(out_pos as u32);
    let out_writers = kernel
        .launches
        .iter()
        .filter(|launch| launch.results.contains(&target))
        .count();
    let out_readers = kernel
        .launches
        .iter()
        .any(|launch| launch.operands.contains(&target));
    out_writers == 1
        && !out_readers
        && !kernel
            .launches
            .iter()
            .any(|launch| launch.cleared_results().any(|cleared| cleared == out_pos))
}

/// If `next` is an `Op::Barrier` carrying `value` in a unique operand slot, returns its paired
/// fenced output value so DUS-chain analysis can step cleanly across scheduling fences.
fn barrier_forward(next: &Node, value: Value) -> Option<Value> {
    if !matches!(next.op, Op::Barrier) {
        return None;
    }
    let pos = next.operands.iter().position(|&v| v == value)?;
    if next.operands[pos + 1..].contains(&value) {
        return None;
    }
    next.results.get(pos).copied()
}

/// One contiguous interval of full rows at every turn. Other starts
/// clamp to zero since their slices span the entire dimension.
fn store(program: &Program, node: &Node, into: Value, known: &Lines) -> Option<(Line, i128, Value)> {
    let (Op::DynamicUpdateSlice, [old, data, start, ..], [result]) =
        (&node.op, node.operands.as_slice(), node.results.as_slice()) else { return None };
    let dims = &program.values[into].dims;
    let slice = &program.values[*data].dims;
    if *old != into || dims[1..] != slice[1..] || slice.contains(&0) { return None; }
    let index = *known.get(start)?;
    let rows = i128::from(slice[0]);
    let end = i128::from(dims[0]) - rows;
    let index = if let Some(i) = index.fixed() {
        Line(i.clamp(0, end), i.clamp(0, end))
    } else if index.low() >= 0 && index.high() <= end {
        index
    } else {
        return None;
    };
    Some((index, rows, *result))
}

fn interval(mut spans: Vec<(i128, i128)>) -> Option<(i128, i128)> {
    spans.sort_unstable();
    let &(first, mut end) = spans.first()?;
    for (lo, hi) in spans {
        if lo > end { return None; }
        end = end.max(hi);
    }
    Some((first, end))
}

pub(super) fn analyze(program: &Program) -> Stacks {
    let fixed = constants(program);
    let mut stacks = Stacks::default();
    for parent in &program.bodies {
        if !parent.nodes.iter().any(|node| matches!(node.op, Op::While { .. } | Op::DynamicUpdateSlice)) { continue; }
        let outside = consumers(parent);
        let mut known: Lines = fixed.iter().map(|(&v, &n)| (v, Line(n, n))).collect();
        let mut scans = Vec::new();
        for node in &parent.nodes {
            let Op::While { condition, body } = node.op else {
                if let Some((v, line)) = propagate(program, node, &known) { known.insert(v, line); }
                continue;
            };
            let Some(count) = counted(program, (condition, body), &node.operands, &fixed) else { continue };
            let turn = &program.bodies[body];
            let steps = i128::from(count.turns) - 1;
            if steps < 0 { continue; }
            // A fori_loop can carry an explicit index alongside the
            // scan counter. Check each progression through its last store.
            for (i, &arg) in turn.args.iter().enumerate() {
                let shape = &program.values[arg];
                if !shape.dims.is_empty() || !shape.element.is_integer() { continue; }
                let Some(first) = known.get(&node.operands[i]).and_then(|v| v.fixed()) else { continue };
                let Some(delta) = induction(turn, i, &fixed) else { continue };
                if shape.element.represents(first + (steps + 1) * delta) {
                    known.insert(arg, Line(first, first + steps * delta));
                }
            }
            for op in &turn.nodes {
                if let Some((v, line)) = propagate(program, op, &known) { known.insert(v, line); }
            }
            // A pipelined gather can carry the next row index alongside
            // its weights. If the initial index continues the affine
            // sequence of next indices, its values at entry to every
            // turn are known too. The suffix sees the final exit value.
            for (i, &result) in turn.results.iter().enumerate() {
                let Some(&Line(next, last)) = known.get(&result) else { continue };
                known.insert(node.results[i], Line(last, last));
                let Some(first) = known.get(&node.operands[i]).and_then(|v| v.fixed()) else { continue };
                let delta = next - first;
                if next + steps * delta == last {
                    known.insert(turn.args[i], Line(first, last - delta));
                }
            }
            scans.push((node, turn, steps));
        }
        for (node, turn, steps) in scans {
            let inside = consumers(turn);
            let made: HashMap<_, _> = turn.nodes.iter().flat_map(|op| op.results.iter().map(move |&v| (v, op))).collect();
            for (slot, &arg) in turn.args.iter().enumerate() {
                let mut current = arg;
                let mut last_store = None;
                let mut writes = Vec::new();
                while let Some(Use::One(next)) = inside.get(&current) {
                    if let Some(fenced) = barrier_forward(next, current) {
                        current = fenced;
                        continue;
                    }
                    let Some((at, rows, out)) = store(program, next, current, &known) else { break };
                    writes.push((at, rows));
                    last_store = Some(out);
                    current = out;
                }
                let Some(last_store) = last_store else { continue };
                if current != turn.results[slot] { continue; }
                let result = node.results[slot];
                // Name a stack by the saved activation, through the
                // broadcast or host placement used to store its row.
                let mut source = made[&last_store].operands[1];
                while let Some(op) = made.get(&source) {
                    if program.origins.get(&source).is_some_and(|o| !o.names.is_empty())
                        || !matches!(op.op, Op::Reshape | Op::Broadcast { .. } | Op::Place(_) | Op::Convert)
                    {
                        break;
                    }
                    source = op.operands[0];
                }
                let origin = [source, last_store, current, result].into_iter().find(|v| program.origins.contains_key(v));
                stacks.results.insert(result, origin.unwrap_or(result));
                if !matches!(inside.get(&current), Some(Use::Returned(i)) if *i == slot) {
                    continue;
                }
                // Each pair of turns covers one continuous interval. Its
                // translation by a turn must touch or overlap it. This
                // works in either direction and permits repeated stores.
                let first_store = writes[0].0;
                let shift = first_store.1 - first_store.0;
                if writes.iter().any(|(at, ..)| at.1 - at.0 != shift) { continue; }
                let first = writes.iter().map(|(at, rows)| (at.0, at.0 + rows)).collect();
                let Some((lo, hi)) = interval(first) else { continue };
                if shift.abs() > (hi - lo) * steps { continue; }
                let mut spans = vec![(lo + shift.min(0), hi + shift.max(0))];
                let mut tail = result;
                while let Some(Use::One(next)) = outside.get(&tail) {
                    if let Some(fenced) = barrier_forward(next, tail) {
                        tail = fenced;
                        continue;
                    }
                    let Some((at, rows, out)) = store(program, next, tail, &known) else { break };
                    let Some(start) = at.fixed() else { break };
                    spans.push((start, start + rows));
                    tail = out;
                }
                let rows = i128::from(program.values[arg].dims[0]);
                if interval(spans) == Some((0, rows)) {
                    stacks.fresh.insert(result, tail);
                }
            }
        }
        // Straight-line write-only `DynamicUpdateSlice` chains (including scans written out by
        // `apart::write_out`): key each full-coverage chain by its first DUS result so a shared
        // zero seed still allows every independent bank to elide its private fill.
        let mut chained = HashSet::new();
        for node in &parent.nodes {
            let Op::DynamicUpdateSlice = node.op else { continue };
            let [old, ..] = node.operands.as_slice() else { continue };
            let [first_out] = node.results.as_slice() else { continue };
            if chained.contains(old) { continue; }
            let Some((at, rows, _)) = store(program, node, *old, &known) else { continue };
            let Some(start) = at.fixed() else { continue };
            let mut spans = vec![(start, start + rows)];
            let mut tail = *first_out;
            chained.insert(tail);
            while let Some(Use::One(next)) = outside.get(&tail) {
                if let Some(fenced) = barrier_forward(next, tail) {
                    tail = fenced;
                    chained.insert(tail);
                    continue;
                }
                let Some((at, rows, out)) = store(program, next, tail, &known) else { break };
                let Some(start) = at.fixed() else { break };
                spans.push((start, start + rows));
                tail = out;
                chained.insert(tail);
            }
            let total_rows = i128::from(program.values[*old].dims[0]);
            if interval(spans) == Some((0, total_rows)) {
                stacks.fresh.insert(*first_out, tail);
            }
        }
    }
    stacks
}

/// Resolve the SSA coverage certificate after placement. One peeled
/// launch can combine several row stores. A copy to a different slot
/// breaks the chain and needs an initialized source.
#[derive(Default)]
pub(super) struct Assembly {
    pending: HashMap<Value, (usize, usize)>,
    complete: Vec<(usize, usize, usize)>,
    /// Straight-line full-coverage banks assembled via direct `within` slice writes (possibly
    /// mixed with retained in-place DUS launches): `(start_step, root_tensor, last_step, require_seed)`.
    direct: Vec<(usize, usize, usize, bool)>,
}

impl Assembly {
    pub(super) fn begin(
        &mut self, fresh: &HashMap<Value, Value>, writes: &[Value], tensors: &[usize], step: usize,
    ) {
        for (value, &tensor) in writes.iter().zip(tensors) {
            if let Some(&end) = fresh.get(value) {
                if end == *value {
                    self.complete.push((step, tensor, step));
                } else {
                    self.pending.insert(end, (step, tensor));
                }
            }
        }
    }

    pub(super) fn finish(&mut self, writes: &[Value], tensors: &[usize], step: usize) {
        if self.pending.is_empty() { return; }
        for (value, &tensor) in writes.iter().zip(tensors) {
            if let Some((start, slot)) = self.pending.remove(value) && tensor == slot {
                self.complete.push((start, tensor, step));
            }
        }
    }

    pub(super) fn register_direct(&mut self, start: usize, tensor: usize, last: usize, require_seed: bool) {
        self.direct.push((start, tensor, last, require_seed));
    }

    pub(super) fn elide(self, steps: &mut Vec<Step>, tensors: &[Tensor]) {
        if self.complete.is_empty() && self.direct.is_empty() { return; }
        let direct_roots: HashSet<usize> = self.direct.iter().map(|&(_, tensor, _, _)| tensor).collect();
        let mut wanted: HashSet<usize> = direct_roots.clone();
        wanted.extend(self.complete.iter().map(|&(_, tensor, _)| tensor));
        let mut root_steps: HashMap<usize, Vec<usize>> = HashMap::with_capacity(wanted.len());
        for (si, step) in steps.iter().enumerate() {
            for &id in step.reads.iter().chain(&step.writes) {
                let root = Tensor::root(tensors, id);
                if wanted.contains(&root) {
                    let list = root_steps.entry(root).or_default();
                    if list.last() != Some(&si) {
                        list.push(si);
                    }
                }
            }
        }
        let pure_zero_before = |steps: &[Step], touched: &[usize], before: usize, tensor: usize| {
            before.checked_sub(1).map(|k| touched[k]).filter(|&i| {
                matches!(steps[i].action, Action::Zero)
                    && steps[i].reads.is_empty()
                    && steps[i].writes == [tensor]
            })
        };
        let mut remove = HashSet::new();
        for (start, tensor, last) in self.complete {
            if direct_roots.contains(&tensor) { continue; }
            let touched = root_steps.get(&tensor).map(Vec::as_slice).unwrap_or(&[]);
            let before = touched.partition_point(|&i| i < start);
            // Only elide a pure `Action::Zero` fill (`reads.is_empty()`): deleting an `Action::Copy`
            // from an external/barriered seed would drop the barrier ordering edge on its source.
            let seed = pure_zero_before(steps, touched, before, tensor);
            match &steps[start].action {
                Action::Loop { .. } => {
                    let lo = touched.partition_point(|&i| i <= start);
                    let hi = touched[lo..].partition_point(|&i| i <= last) + lo;
                    let mut suffix = 0;
                    let in_place = touched[lo..hi].iter().all(|&si| {
                        let s = &steps[si];
                        if matches!(s.action, Action::Barrier) { return true; }
                        suffix += 1;
                        matches!(&s.action, Action::Launch(k) if k.launches.len() == 1)
                            && s.writes.contains(&tensor) && s.reads.contains(&tensor)
                    });
                    if !in_place { continue; }
                    let Step { action: Action::Loop { stacks, .. }, reads, .. } = &mut steps[start]
                    else { unreachable!() };
                    // A second scan may take its predecessor's memory without
                    // an intervening fill. It still begins an independent value.
                    let stack = stacks.iter_mut().find(|s| s.tensor == tensor).expect("a scan stack");
                    stack.complete = true;
                    let Some(seed) = seed else { continue };
                    stack.suffix = Some(suffix);
                    reads.retain(|&v| v != tensor);
                    remove.insert(seed);
                }
                Action::Launch(_) => {
                    let Some(seed) = seed else { continue };
                    let hi = touched[before..].partition_point(|&i| i <= last) + before;
                    let mut writes = 0usize;
                    let in_place = touched[before..hi].iter().all(|&si| {
                        is_assembly_write(&steps[si], tensor, tensors, false, &mut writes)
                    });
                    if !in_place || writes == 0 { continue; }
                    steps[start].assembling.push((tensor, writes - 1));
                    remove.insert(seed);
                }
                _ => {}
            }
        }
        for (start, tensor, last, require_seed) in self.direct {
            let touched = root_steps.get(&tensor).map(Vec::as_slice).unwrap_or(&[]);
            let before = touched.partition_point(|&i| i < start);
            let seed = if require_seed {
                let Some(seed) = pure_zero_before(steps, touched, before, tensor) else {
                    continue;
                };
                Some(seed)
            } else {
                if before > 0 {
                    continue;
                }
                None
            };
            let hi = touched[before..].partition_point(|&i| i <= last) + before;
            let mut writes = 0usize;
            let in_place = touched[before..hi].iter().all(|&si| {
                is_assembly_write(&steps[si], tensor, tensors, true, &mut writes)
            });
            if !in_place || writes == 0 { continue; }
            steps[start].assembling.push((tensor, writes - 1));
            if let Some(seed) = seed {
                remove.insert(seed);
            }
        }
        let mut index = 0;
        steps.retain(|_| {
            let keep = !remove.contains(&index);
            index += 1;
            keep
        });
    }
}

fn is_assembly_write(
    s: &Step,
    tensor: usize,
    tensors: &[Tensor],
    allow_views: bool,
    writes: &mut usize,
) -> bool {
    if matches!(s.action, Action::Barrier) { return true; }
    match &s.action {
        Action::Zero if allow_views => {
            if !s.reads.is_empty() || s.writes.len() != 1 { return false; }
            let w = s.writes[0];
            if Tensor::root(tensors, w) != tensor || w == tensor { return false; }
            *writes += 1;
            true
        }
        Action::Launch(k) => {
            let mut out_hits = s.writes.iter().enumerate().filter(|&(_, &w)| Tensor::root(tensors, w) == tensor);
            let Some((out_pos, &out_id)) = out_hits.next() else { return false };
            if out_hits.next().is_some() { return false; }
            let mut in_hits = s.reads.iter().enumerate().filter(|&(_, &r)| Tensor::root(tensors, r) == tensor);
            if allow_views && out_id != tensor {
                if !kernel_single_write_slot(k, out_pos) || in_hits.next().is_some() {
                    return false;
                }
                *writes += 1;
                true
            } else {
                if k.launches.len() != 1
                    || k.launches[0].cleared_results().any(|c| c == out_pos)
                    || out_id != tensor
                {
                    return false;
                }
                let Some((in_pos, &in_id)) = in_hits.next() else { return false };
                if in_id != tensor || in_hits.next().is_some() { return false; }
                if !k.updates.contains(&(out_pos, in_pos)) || !k.fill_inputs.contains(&in_pos) {
                    return false;
                }
                *writes += 1;
                true
            }
        }
        _ => false,
    }
}
