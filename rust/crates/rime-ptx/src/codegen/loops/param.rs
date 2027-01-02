//! Deduplicates structurally identical [`Loops`] and [`Phases`] that differ only in
//! scalar constants or affine index offsets by hoisting varying values into runtime scalar
//! parameters (`Node::Param` + bounded `Node::Start`).

use std::collections::HashMap;

use super::index::{Atom, common};
use super::write::VECTOR;
use super::{Buffer, Fold, Loops, Node, Part, Phases, Store, Ty, check, fits_parameter_abi};

/// Structural key matching two `Loops` whose only differences are `Node::Const` payloads
/// and top-level affine offsets (`Index::constant`) on loads, counts, and in-place stores.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LoopsSkeleton {
    inputs: Vec<Buffer>,
    outputs: Vec<Buffer>,
    in_place: Vec<(usize, usize)>,
    scalars: Vec<Ty>,
    parts: Vec<PartSkeleton>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PartSkeleton {
    dims: Vec<u64>,
    fold: Option<Fold>,
    nodes: Vec<Node>,
    stores: Vec<Store>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PhasesSkeleton {
    phases: Vec<LoopsSkeleton>,
    bound: Vec<Vec<Option<(usize, usize)>>>,
}

fn loops_skeleton(loops: &Loops) -> LoopsSkeleton {
    let parts = loops
        .parts
        .iter()
        .map(|part| {
            let nodes = part
                .nodes
                .iter()
                .map(|node| match node {
                    Node::Const(ty, _) => Node::Const(*ty, 0),
                    Node::Count(at) => Node::Count(at.without_constant()),
                    Node::Load { input, at } => Node::Load { input: *input, at: at.without_constant() },
                    other => other.clone(),
                })
                .collect();
            let stores = part
                .stores
                .iter()
                .map(|store| {
                    let in_place = loops.in_place.iter().any(|&(out, _)| out == store.output);
                    let at = if in_place { store.at.without_constant() } else { store.at.clone() };
                    Store { at, ..store.clone() }
                })
                .collect();
            PartSkeleton { dims: part.dims.clone(), fold: part.fold.clone(), nodes, stores }
        })
        .collect();
    LoopsSkeleton {
        inputs: loops.inputs.clone(),
        outputs: loops.outputs.clone(),
        in_place: loops.in_place.clone(),
        scalars: loops.scalars.clone(),
        parts,
    }
}

fn phases_skeleton(phases: &Phases) -> PhasesSkeleton {
    PhasesSkeleton {
        phases: phases.phases.iter().map(loops_skeleton).collect(),
        bound: phases.bound.clone(),
    }
}

enum IndexSite {
    Load(usize),
    Count(usize),
    Store(usize),
}

struct ScalarPool {
    base: usize,
    types: Vec<Ty>,
    /// Per-allocated parameter value vector across instances in the group.
    values: Vec<Vec<u64>>,
}

impl ScalarPool {
    fn new(base: usize) -> Self {
        Self { base, types: Vec::new(), values: Vec::new() }
    }

    fn alloc_const(&mut self, ty: Ty, vals: Vec<u64>) -> usize {
        if let Some(pos) = self.types.iter().zip(&self.values).position(|(&t, v)| t == ty && *v == vals) {
            return self.base + pos;
        }
        let idx = self.base + self.types.len();
        self.types.push(ty);
        self.values.push(vals);
        idx
    }

    /// Reuses an existing integer parameter whose values match `quotients` and whose bit width
    /// and signedness represent `[0, most]` without clamping or wrapping; otherwise allocates
    /// a `U32` or `U64` parameter.
    fn alloc_index(&mut self, quotients: Vec<u64>, most: u64) -> usize {
        let compatible = |ty: Ty| {
            if most <= i32::MAX as u64 {
                matches!(ty, Ty::U32 | Ty::S32)
            } else if most <= u32::MAX as u64 {
                ty == Ty::U32
            } else if most <= i64::MAX as u64 {
                matches!(ty, Ty::U64 | Ty::S64)
            } else {
                ty == Ty::U64
            }
        };
        if let Some(pos) = self
            .types
            .iter()
            .zip(&self.values)
            .position(|(&t, v)| compatible(t) && *v == quotients)
        {
            return self.base + pos;
        }
        let ty = if most <= u32::MAX as u64 { Ty::U32 } else { Ty::U64 };
        let idx = self.base + self.types.len();
        self.types.push(ty);
        self.values.push(quotients);
        idx
    }

    fn per_instance(&self, count: usize) -> Vec<Vec<u64>> {
        (0..count).map(|i| self.values.iter().map(|vals| vals[i]).collect()).collect()
    }
}

fn shift_node(node: &mut Node, delta: usize) {
    match node {
        Node::Const(..) | Node::Param(_) | Node::Held(_) | Node::Beside(_) => {}
        Node::Count(at) | Node::Load { at, .. } => at.shift_starts(delta),
        Node::Start { of: a, .. } | Node::Unary(_, a) | Node::Convert(_, a) | Node::Bitcast(_, a) => *a += delta,
        Node::Binary(_, a, b) | Node::Compare(_, a, b) => {
            *a += delta;
            *b += delta;
        }
        Node::Select(a, b, c) | Node::Fma(a, b, c) => {
            *a += delta;
            *b += delta;
            *c += delta;
        }
    }
}

fn shift_part(part: &mut Part, delta: usize) {
    if delta == 0 {
        return;
    }
    for node in &mut part.nodes {
        shift_node(node, delta);
    }
    if let Some(fold) = &mut part.fold {
        for idx in fold.inits.iter_mut().chain(&mut fold.next).chain(&mut fold.joined) {
            *idx += delta;
        }
    }
    for store in &mut part.stores {
        store.at.shift_starts(delta);
        store.of += delta;
        if let Some(when) = &mut store.when {
            *when += delta;
        }
    }
}

/// Builds a single parameterized `Loops` template and per-instance scalar argument vectors
/// for a group of structurally matching `Loops` instances, returning `None` if all instances
/// are already identical, if hoisting would break 16-byte vector alignment, or if hoisting
/// exceeds parameter limits or legality checks.
fn hoist_loops_group(instances: &[&Loops], extra_inputs: usize) -> Option<(Loops, Vec<Vec<u64>>)> {
    if instances.len() < 2 || instances.iter().all(|each| *each == instances[0]) {
        return None;
    }
    let mut template = instances[0].clone();
    let mut pool = ScalarPool::new(template.scalars.len());

    // Pass 1: hoist varying `Node::Const` payloads across all parts first so index offsets
    // with matching integer sequences reuse the same scalar parameter. Keep constants feeding
    // the right-hand side of division, remainder, power, or shift as immediates so ptxas can
    // still strength-reduce them.
    for (p_idx, part) in template.parts.iter_mut().enumerate() {
        let mut pinned_rhs = vec![false; part.nodes.len()];
        for node in &part.nodes {
            if let Node::Binary(
                super::Binary::Divide
                | super::Binary::Remainder
                | super::Binary::Power
                | super::Binary::ShiftLeft
                | super::Binary::ShiftRightArithmetic
                | super::Binary::ShiftRightLogical,
                _,
                rhs,
            ) = *node
                && let Some(slot) = pinned_rhs.get_mut(rhs)
            {
                *slot = true;
            }
        }
        for (n_idx, node) in part.nodes.iter_mut().enumerate() {
            let Node::Const(ty, first_bits) = *node else {
                continue;
            };
            let vals: Vec<u64> = instances
                .iter()
                .map(|inst| match inst.parts[p_idx].nodes[n_idx] {
                    Node::Const(_, bits) => bits,
                    _ => unreachable!("matching LoopsSkeleton"),
                })
                .collect();
            if vals.iter().all(|&v| v == first_bits) {
                continue;
            }
            if pinned_rhs[n_idx] {
                return None;
            }
            let param_id = pool.alloc_const(ty, vals);
            *node = Node::Param(param_id);
        }
    }

    // Pass 2: hoist varying top-level `Index::constant` offsets via bounded `Node::Start`.
    for p_idx in 0..template.parts.len() {
        let mut rewrites: Vec<(IndexSite, i64, usize, u64, i64)> = Vec::new();
        let mut prefix: Vec<Node> = Vec::new();
        let mut param_nodes: HashMap<usize, usize> = HashMap::new();
        let mut start_nodes: HashMap<(usize, u64), usize> = HashMap::new();

        let mut plan_offset = |site: IndexSite, cs: Vec<i64>, vec_lanes: Option<u64>| -> Option<()> {
            let first = cs[0];
            if cs.iter().all(|&c| c == first) {
                return Some(());
            }
            let min_c = *cs.iter().min()?;
            let stride = cs.iter().map(|&c| c.abs_diff(min_c)).fold(0u64, common);
            if stride == 0 {
                return Some(());
            }
            // Preserve 16-byte vectorization whenever any concrete instance was vector-aligned.
            if let Some(per) = vec_lanes.filter(|&per| per > 1) {
                let per_i = i64::try_from(per).ok()?;
                let any_aligned = cs.iter().any(|&c| c.rem_euclid(per_i) == 0);
                if any_aligned && !(min_c.rem_euclid(per_i) == 0 && stride.is_multiple_of(per)) {
                    return None;
                }
            }
            let stride_i = i64::try_from(stride).ok()?;
            let quotients: Vec<u64> = cs.iter().map(|&c| c.abs_diff(min_c) / stride).collect();
            let most = *quotients.iter().max()?;
            let param_id = pool.alloc_index(quotients, most);
            let start_node = *start_nodes.entry((param_id, most)).or_insert_with(|| {
                let param_node = *param_nodes.entry(param_id).or_insert_with(|| {
                    let idx = prefix.len();
                    prefix.push(Node::Param(param_id));
                    idx
                });
                let idx = prefix.len();
                prefix.push(Node::Start { of: param_node, most });
                idx
            });
            rewrites.push((site, min_c, start_node, most, stride_i));
            Some(())
        };

        let node_count = template.parts[p_idx].nodes.len();
        for n_idx in 0..node_count {
            match &template.parts[p_idx].nodes[n_idx] {
                Node::Load { input, .. } => {
                    let per = VECTOR / template.inputs[*input].ty.bytes();
                    let cs: Vec<i64> = instances
                        .iter()
                        .map(|inst| match &inst.parts[p_idx].nodes[n_idx] {
                            Node::Load { at, .. } => at.constant,
                            _ => unreachable!("matching LoopsSkeleton"),
                        })
                        .collect();
                    plan_offset(IndexSite::Load(n_idx), cs, Some(per))?;
                }
                Node::Count(_) => {
                    let cs: Vec<i64> = instances
                        .iter()
                        .map(|inst| match &inst.parts[p_idx].nodes[n_idx] {
                            Node::Count(at) => at.constant,
                            _ => unreachable!("matching LoopsSkeleton"),
                        })
                        .collect();
                    plan_offset(IndexSite::Count(n_idx), cs, None)?;
                }
                _ => {}
            }
        }
        let store_count = template.parts[p_idx].stores.len();
        for s_idx in 0..store_count {
            let output = template.parts[p_idx].stores[s_idx].output;
            if !template.in_place.iter().any(|&(out, _)| out == output) {
                continue;
            }
            let per = VECTOR / template.outputs[output].ty.bytes();
            let cs: Vec<i64> = instances.iter().map(|inst| inst.parts[p_idx].stores[s_idx].at.constant).collect();
            plan_offset(IndexSite::Store(s_idx), cs, Some(per))?;
        }

        if !prefix.is_empty() {
            let delta = prefix.len();
            let part = &mut template.parts[p_idx];
            shift_part(part, delta);
            let old_nodes = std::mem::replace(&mut part.nodes, prefix);
            part.nodes.extend(old_nodes);
            for (site, min_c, start_node, most, stride_i) in rewrites {
                let at = match site {
                    IndexSite::Load(n_idx) => match &mut part.nodes[n_idx + delta] {
                        Node::Load { at, .. } => at,
                        _ => unreachable!(),
                    },
                    IndexSite::Count(n_idx) => match &mut part.nodes[n_idx + delta] {
                        Node::Count(at) => at,
                        _ => unreachable!(),
                    },
                    IndexSite::Store(s_idx) => &mut part.stores[s_idx].at,
                };
                at.constant = min_c;
                at.add(&Atom::Start(start_node, most), stride_i);
            }
        }
    }

    if pool.types.is_empty() {
        return None;
    }
    template.scalars.extend(pool.types.iter().copied());
    if !fits_parameter_abi(template.inputs.len(), template.outputs.len(), template.scalars.iter().copied(), extra_inputs) {
        return None;
    }
    check(&template).ok()?;
    Some((template, pool.per_instance(instances.len())))
}

/// Finds groups of structurally identical `Loops` in `items` that differ only in scalar
/// constants or affine index offsets, reserving `extra_inputs` hidden input parameter slots
/// (e.g. `1` for dynamic-work header gating) against the kernel ABI budget.
pub fn parameterize_loops_with_extra_inputs(
    items: &[&Loops],
    extra_inputs: usize,
) -> Vec<Option<(Loops, Vec<u64>)>> {
    let mut out = vec![None; items.len()];
    let mut groups: HashMap<LoopsSkeleton, Vec<usize>> = HashMap::new();
    for (idx, loops) in items.iter().enumerate() {
        groups.entry(loops_skeleton(loops)).or_default().push(idx);
    }
    for indices in groups.into_values() {
        let group: Vec<&Loops> = indices.iter().map(|&idx| items[idx]).collect();
        let Some((template, scalars)) = hoist_loops_group(&group, extra_inputs) else {
            continue;
        };
        for (idx, vals) in indices.into_iter().zip(scalars) {
            out[idx] = Some((template.clone(), vals));
        }
    }
    out
}

/// Finds groups of structurally identical `Loops` in `items` that differ only in scalar
/// constants or affine index offsets, returning for each item either `Some((template, scalars))`
/// sharing one kernel across its group, or `None` when left unparameterized.
pub fn parameterize_loops(items: &[&Loops]) -> Vec<Option<(Loops, Vec<u64>)>> {
    parameterize_loops_with_extra_inputs(items, 0)
}

/// Finds groups of structurally identical `Phases` in `items` that differ only in per-phase
/// scalar constants or affine index offsets, returning for each item either
/// `Some((template, scalars))` sharing one kernel across its group, or `None`.
pub fn parameterize_phases(items: &[&Phases]) -> Vec<Option<(Phases, Vec<u64>)>> {
    let mut out = vec![None; items.len()];
    let mut groups: HashMap<PhasesSkeleton, Vec<usize>> = HashMap::new();
    for (idx, phases) in items.iter().enumerate() {
        groups.entry(phases_skeleton(phases)).or_default().push(idx);
    }
    for indices in groups.into_values() {
        if indices.len() < 2 || indices.iter().all(|&idx| items[idx] == items[indices[0]]) {
            continue;
        }
        let first = items[indices[0]];
        let mut new_phases: Vec<Loops> = Vec::with_capacity(first.phases.len());
        let mut call_scalars: Vec<Vec<u64>> = vec![Vec::new(); indices.len()];
        let mut ok = true;
        let mut any_hoisted = false;
        for (p, first_phase) in first.phases.iter().enumerate() {
            let group: Vec<&Loops> = indices.iter().map(|&idx| &items[idx].phases[p]).collect();
            if group.iter().all(|&each| each == first_phase) {
                new_phases.push(first_phase.clone());
            } else if let Some((tpl, per_call)) = hoist_loops_group(&group, 0) {
                any_hoisted = true;
                new_phases.push(tpl);
                for (dst, vals) in call_scalars.iter_mut().zip(per_call) {
                    dst.extend(vals);
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok || !any_hoisted {
            continue;
        }
        let template = Phases { phases: new_phases, bound: first.bound.clone() };
        let [inputs, outputs] = template.buffers();
        if !fits_parameter_abi(inputs.len(), outputs.len(), template.scalars(), 0) {
            continue;
        }
        for (idx, vals) in indices.into_iter().zip(call_scalars) {
            out[idx] = Some((template.clone(), vals));
        }
    }
    out
}
