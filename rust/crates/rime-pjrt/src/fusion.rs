//! What Rime's recognition (`rime_fusion`) finds of its kernels in a device's plain operations: each region it finds
//! that one of Rime's kernels takes, at its shapes on the device (`kernel::stored_by_rows` of the planner's plan),
//! becomes a composite of that kernel's, whose definition is the region itself. Recognition is Rime's own, shared with
//! XLA's pass; this only reads a program as its graph and writes the composites back.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

use rime_fusion::ir::{
    AttrVal, BinaryOp, CompareOp, DotDims, Dtype, Graph, GraphIndex, NodeId, Op as Fused,
    ReduceKind, Replacement, ScalarConst, Shape as Dims, SlotShape, UnaryOp, ValueId,
};
use rime_fusion::partition_milp::{
    FusedRegionCandidate, RegionKind, select_unified_fusion_regions_with_cuts,
};
use rime_fusion::{RewriteOptions, candidate_saved_seconds};
use rime_ptx::codegen::loops::Parallelism;
use rime_xla::fusion_wire::rewrite_graph_admitted_standalone_with;
use rime_xla::schema::{COMPOSITE_ROW_NORM_FWD, COMPOSITE_VERSION};
use rime_xla::wire::{DeviceTarget, RegionPlanResponse};

use crate::Error;
use crate::flat::value as fresh;
use crate::fuse::{ProposedTileLoop, propose_tile_loops};
use crate::kernel::{on_tensor_cores, stored_by_rows};
use crate::number::{Element, Number};
use crate::program::{Binary, Body, Compare, Composite, Function, Literal, Node, Op, Origin, Param, Program, Setting, Shape, Space, Unary, Value};

/// Tiny deterministic exact-tie preference for specialized Stage 4 templates over identical-node
/// Stage 6 tile-loops (strictly below any real eliminated DRAM byte or launch, and below `1e-12`).
const TEMPLATE_TIE_EPS: f64 = 1e-13;

/// Groups `replacements` into atomic connected components whenever one replacement erases a graph
/// value (produced inside its `replaced_nodes` and omitted from its surviving `results`) that
/// another replacement originally consumed (possibly through pure views), or when two replacements
/// share a `replaced_nodes` entry — keeping `rms_split_fusion` producer+consumer groups atomic
/// while leaving independent producer->consumer templates (such as plain `LayerNorm -> GEMM`)
/// decoupled so Stage 6 tile-loops can compete against either independently.
fn atomic_template_groups(graph: &Graph, index: &GraphIndex, replacements: &[Replacement]) -> Vec<Vec<usize>> {
    let n = replacements.len();
    if n == 0 {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    };
    let mut node_owner: HashMap<NodeId, usize> = HashMap::new();
    for (i, rep) in replacements.iter().enumerate() {
        for &nid in &rep.replaced_nodes {
            if let Some(&prev) = node_owner.get(&nid) {
                union(&mut parent, prev, i);
            } else {
                node_owner.insert(nid, i);
            }
        }
    }
    for (i, rep) in replacements.iter().enumerate() {
        let kept_results: HashSet<ValueId> = rep.results.iter().filter_map(|s| s.value).collect();
        let mut stack: Vec<ValueId> = Vec::new();
        let mut seen: HashSet<ValueId> = HashSet::new();
        for &nid in &rep.replaced_nodes {
            for &rv in &graph.node(nid).results {
                if !kept_results.contains(&rv) && seen.insert(rv) {
                    stack.push(rv);
                }
            }
        }
        while let Some(v) = stack.pop() {
            for &u_nid in &index.users[v.0 as usize] {
                if let Some(&other) = node_owner.get(&u_nid) {
                    if other != i {
                        union(&mut parent, i, other);
                    }
                    continue;
                }
                let u_node = graph.node(u_nid);
                if matches!(u_node.op, Fused::Reshape | Fused::Bitcast | Fused::Convert | Fused::Broadcast { .. }) {
                    for &ur in &u_node.results {
                        if seen.insert(ur) {
                            stack.push(ur);
                        }
                    }
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        groups.entry(find(&mut parent, i)).or_default().push(i);
    }
    groups.into_values().collect()
}

fn rep_dedup_key(rep: &Replacement) -> (String, Vec<u32>, Vec<(String, String)>) {
    let mut nodes: Vec<u32> = rep.replaced_nodes.iter().map(|n| n.0).collect();
    nodes.sort_unstable();
    let mut attrs: Vec<(String, String)> = rep.attrs.iter().map(|(k, v)| (k.clone(), format!("{v:?}"))).collect();
    attrs.sort();
    (rep.composite_name.clone(), nodes, attrs)
}

/// Test entry point exercising [`partition_unified`] with representative device parallelism.
#[cfg(test)]
pub(crate) fn recognize(program: &mut Program, device: &DeviceTarget, deterministic: bool) -> Result<(), Error> {
    let parallel = rime_xla::loops::LoopTarget::new(device, None)
        .map_err(|why| Error::unimplemented(why.to_string()))?
        .parallelism();
    partition_unified(program, device, parallel, &HashSet::new(), deterministic)
}

/// Runs unified Stage 6 template + tile-loop fusion partitioning over every device body of
/// `program`: BOTH Stage 4/5 hardware templates (`rime-fusion`) AND Stage 6 tile-loop clusters
/// (`fuse::propose_tile_loops`) submit priced regions on the shared CM02 `candidate_saved_seconds`
/// scale to `rime_fusion::partition_milp::select_unified_fusion_regions_with_cuts` BEFORE either
/// is committed, eliminating greedy template pre-commit.
pub(crate) fn partition_unified(
    program: &mut Program,
    device: &DeviceTarget,
    parallel: Parallelism,
    viewable: &HashSet<Value>,
    deterministic: bool,
) -> Result<(), Error> {
    let options = RewriteOptions { deterministic, ..RewriteOptions::default() };
    let hosted = crate::spaces::hosted(program)?;
    let bodies = running(program);
    let reads: Vec<Read> = bodies.iter().map(|&body| Read::of(program, body)).collect();
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(reads.len());
    let plans = {
        let program_ref: &Program = program;
        rime_xla::try_map_lpt(
            &reads,
            workers,
            |read| read.graph.nodes.len(),
            |read| {
                let admitted = |found: &Replacement, plan: &RegionPlanResponse| {
                    stored_by_rows(plan) && read.can_splice(program_ref, found)
                };
                rewrite_graph_admitted_standalone_with(&read.graph, *device, &options, admitted)
                    .map_err(|why| Error::internal(format!("Rime's recognition: {why}")))
            },
        )?
    };
    let facts = rime_xla::loops::facts(device).ok();
    for (read, plan) in reads.into_iter().zip(plans) {
        if plan.replacements.is_empty() {
            continue;
        }
        let winning_templates = match facts {
            Some(facts) => select_templates_vs_tile_loops(
                program,
                &read,
                plan.replacements,
                device,
                facts,
                parallel,
                viewable,
                &hosted,
                &options,
            )?,
            None => plan.replacements,
        };
        if winning_templates.is_empty() {
            continue;
        }
        let body = read.body;
        let mut spliced = Vec::with_capacity(winning_templates.len());
        for found in &winning_templates {
            spliced.push(read.splice(program, found)?);
        }
        let removed: HashSet<usize> = spliced.iter().flat_map(|splice| splice.removed.iter().copied()).collect();
        let mut at: HashMap<usize, Vec<Node>> = spliced.into_iter().map(|splice| (splice.at, splice.nodes)).collect();
        let old = std::mem::take(&mut program.bodies[body].nodes);
        let mut nodes = Vec::with_capacity(old.len());
        for (nth, node) in old.into_iter().enumerate() {
            if !removed.contains(&nth) {
                nodes.push(node);
            }
            nodes.extend(at.remove(&nth).into_iter().flatten());
        }
        // ContractedDag admitted the complete producer/consumer group.
        // Intermediate views (including named identity converts) are
        // absent from individual replacement lists. Remove them only
        // after every survivor has its new operands.
        let mut nodes = in_order(&program.bodies[body].args, nodes)?;
        let mut live: HashSet<_> = program.bodies[body].results.iter().copied().collect();
        nodes.reverse();
        nodes.retain(|node| {
            let keep = !node_alone(node) || node.results.iter().any(|v| live.contains(v));
            if keep { live.extend(node.operands.iter().chain(&node.captures).copied()); }
            keep
        });
        nodes.reverse();
        program.bodies[body].nodes = nodes;
    }
    Ok(())
}

/// Competes Stage 4/5 `Template` candidates (`full_reps` plus unhooked bare alternatives where
/// overlapped) against Stage 6 `TileLoop` candidates (`fuse::propose_tile_loops`) inside
/// `rime_fusion::partition_milp::select_unified_fusion_regions_with_cuts` on the shared CM02
/// `candidate_saved_seconds` scale, returning ONLY the winning template replacements to splice.
#[allow(clippy::too_many_arguments)]
fn select_templates_vs_tile_loops(
    program: &mut Program,
    read: &Read,
    full_reps: Vec<Replacement>,
    device: &DeviceTarget,
    facts: rime_ptx::codegen::legalize::NvidiaTargetFacts,
    parallel: Parallelism,
    viewable: &HashSet<Value>,
    hosted: &HashSet<Value>,
    options: &RewriteOptions,
) -> Result<Vec<Replacement>, Error> {
    let mut template_nodes: HashSet<NodeId> = HashSet::new();
    for rep in &full_reps {
        template_nodes.extend(rep.replaced_nodes.iter().copied());
    }
    let proposals = propose_tile_loops(program, read.body, parallel, viewable, hosted);
    if proposals.is_empty() {
        return Ok(full_reps);
    }

    let mut body_to_graph: HashMap<usize, NodeId> = HashMap::with_capacity(read.nodes.len());
    for (gid, body_nth) in read.nodes.iter().enumerate() {
        if let Some(nth) = body_nth {
            body_to_graph.insert(*nth, NodeId(gid as u32));
        }
    }
    let mut val_to_graph: HashMap<Value, ValueId> = HashMap::with_capacity(read.values.len());
    for (vid, &v) in read.values.iter().enumerate() {
        val_to_graph.insert(v, ValueId(vid as u32));
    }

    // Map Stage 6 tile-loop proposals onto `read.graph` and keep those overlapping any template.
    struct MappedTileLoop {
        nodes: Vec<NodeId>,
        operands: Vec<ValueId>,
        results: Vec<ValueId>,
    }
    let mut competing_loops: Vec<MappedTileLoop> = Vec::new();
    for ProposedTileLoop { nodes, reads, writes } in proposals {
        let Some(g_nodes) = nodes.iter().map(|n| body_to_graph.get(n).copied()).collect::<Option<Vec<_>>>() else {
            continue;
        };
        if !g_nodes.iter().any(|nid| template_nodes.contains(nid)) {
            continue;
        }
        let Some(g_ops) = reads.iter().map(|v| val_to_graph.get(v).copied()).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let Some(g_res) = writes.iter().map(|v| val_to_graph.get(v).copied()).collect::<Option<Vec<_>>>() else {
            continue;
        };
        competing_loops.push(MappedTileLoop { nodes: g_nodes, operands: g_ops, results: g_res });
    }
    if competing_loops.is_empty() {
        return Ok(full_reps);
    }

    let index = GraphIndex::build(&read.graph);
    let mut candidates: Vec<FusedRegionCandidate> = Vec::new();
    let mut payload_reps: Vec<Option<Replacement>> = Vec::new();
    let mut seen_template_keys = HashSet::new();
    let mut next_group_id: u32 = 1;

    let mut push_template_plan = |reps: Vec<Replacement>| {
        let groups = atomic_template_groups(&read.graph, &index, &reps);
        let mut owned: Vec<Option<Replacement>> = reps.into_iter().map(Some).collect();
        for grp in groups {
            let group_key: Vec<_> = grp.iter().filter_map(|&i| owned[i].as_ref().map(rep_dedup_key)).collect();
            if !seen_template_keys.insert(group_key) {
                continue;
            }
            let member_refs: Vec<&Replacement> = grp.iter().filter_map(|&i| owned[i].as_ref()).collect();
            let raw = candidate_saved_seconds(&read.graph, &index, facts, &member_refs, &[]);
            let total_saved = if raw.is_finite() && raw > 0.0 {
                raw + TEMPLATE_TIE_EPS
            } else {
                1e-12
            };
            let share = total_saved / (member_refs.len() as f64);
            let atomic_group = if grp.len() > 1 {
                let g = next_group_id;
                next_group_id += 1;
                Some(g)
            } else {
                None
            };
            for i in grp {
                let Some(rep) = owned[i].take() else {
                    continue;
                };
                let id = candidates.len();
                candidates.push(FusedRegionCandidate {
                    id,
                    kind: RegionKind::Template { composite_name: rep.composite_name.clone() },
                    nodes: rep.replaced_nodes.clone(),
                    dead_views: Vec::new(),
                    saved_seconds: share,
                    atomic_group,
                    external_operands: Some(rep.operands.iter().filter_map(|s| s.value).collect()),
                    replacement: None,
                });
                payload_reps.push(Some(rep));
            }
        }
    };

    // If any competing TileLoop overlaps a hooked multi-node template, also propose bare
    // unhooked templates so `bare Template + TileLoop` can compete against `hooked Template`.
    let loop_node_set: HashSet<NodeId> = competing_loops.iter().flat_map(|l| l.nodes.iter().copied()).collect();
    let overlaps_hooked = full_reps.iter().any(|rep| {
        rep.replaced_nodes.len() > 1
            && rep.replaced_nodes.iter().any(|n| loop_node_set.contains(n))
            && rep.attrs.iter().any(|(k, _)| {
                matches!(k.as_str(), "hook" | "prologue_a" | "prologue_b" | "streams_prologue" | "epilogue")
            })
    });
    push_template_plan(full_reps);
    if overlaps_hooked {
        let bare_opts = RewriteOptions {
            fuse_products: false,
            fuse_row_hooks: false,
            ..options.clone()
        };
        let admitted = |found: &Replacement, plan: &RegionPlanResponse| {
            stored_by_rows(plan) && read.can_splice(program, found)
        };
        let bare_plan = rewrite_graph_admitted_standalone_with(&read.graph, *device, &bare_opts, admitted)
            .map_err(|why| Error::internal(format!("Rime's bare recognition: {why}")))?;
        if !bare_plan.replacements.is_empty() {
            push_template_plan(bare_plan.replacements);
        }
    }

    // Submit Stage 6 TileLoop candidates priced by the exact same `candidate_saved_seconds`.
    for tl in competing_loops {
        let operand_slots: Vec<SlotShape> = tl
            .operands
            .iter()
            .map(|&v| {
                let sh = read.graph.value_shape(v);
                SlotShape::bound(v, sh.dtype, sh.dims.clone())
            })
            .collect();
        let result_slots: Vec<SlotShape> = tl
            .results
            .iter()
            .map(|&v| {
                let sh = read.graph.value_shape(v);
                SlotShape::bound(v, sh.dtype, sh.dims.clone())
            })
            .collect();
        let tile_rep = Replacement::new(
            tl.nodes[0],
            tl.nodes.clone(),
            "loops".into(),
            Vec::new(),
            operand_slots,
            result_slots,
            0.0,
            0.0,
            0.0,
        );
        let saved = candidate_saved_seconds(&read.graph, &index, facts, &[&tile_rep], &[]);
        if !saved.is_finite() || saved <= 0.0 {
            continue;
        }
        let id = candidates.len();
        candidates.push(FusedRegionCandidate {
            id,
            kind: RegionKind::TileLoop,
            nodes: tl.nodes,
            dead_views: Vec::new(),
            saved_seconds: saved,
            atomic_group: None,
            external_operands: Some(tl.operands),
            replacement: None,
        });
        payload_reps.push(None);
    }

    let report = select_unified_fusion_regions_with_cuts(&read.graph, &candidates, &[], None, &[]);
    let mut selected_templates = Vec::new();
    for sel_idx in report.selected {
        if let Some(rep) = payload_reps[sel_idx].take() {
            selected_templates.push(rep);
        }
    }
    Ok(selected_templates)
}

/// The bodies a device runs as code, from the main one: those of loops, branches, calls and of what devices do by
/// themselves; not a composite's definition, nor the bodies an operation applies (a reduction's, a sort's).
fn running(program: &Program) -> Vec<usize> {
    let mut found = vec![program.main().body];
    let mut seen = HashSet::from([program.main().body]);
    let mut next = 0;
    while next < found.len() {
        for node in &program.bodies[found[next]].nodes {
            match &node.op {
                Op::While { condition, body } => {
                    for b in [*condition, *body] {
                        if seen.insert(b) {
                            found.push(b);
                        }
                    }
                }
                Op::Manual { body, .. } => {
                    if seen.insert(*body) {
                        found.push(*body);
                    }
                }
                Op::Case { bodies } => {
                    for &b in bodies {
                        if seen.insert(b) {
                            found.push(b);
                        }
                    }
                }
                Op::Call { function } => {
                    let b = program.functions[*function].body;
                    if seen.insert(b) {
                        found.push(b);
                    }
                }
                _ => {}
            }
        }
        next += 1;
    }
    found
}

/// A body as recognition reads it: its graph, and the value and node of the body each of the graph's is.
struct Read {
    body: usize,
    graph: Graph,
    values: Vec<Value>,
    /// The place in the body of each of the graph's nodes; none for one standing for a value from around it.
    nodes: Vec<Option<usize>>,
    /// Producers in portable definitions, including projected composite results.
    made: HashMap<Value, (usize, usize)>,
    expanded: HashMap<usize, Vec<Node>>,
}

/// A replacement as the body takes it: the nodes it removes, and those that come in place of the last of them.
struct Splice {
    at: usize,
    removed: Vec<usize>,
    nodes: Vec<Node>,
}

impl Read {
    fn of(program: &mut Program, body: usize) -> Self {
        let node_count = program.bodies[body].nodes.len();
        let mut read = Self {
            body,
            graph: Graph::default(),
            values: Vec::with_capacity(node_count + program.bodies[body].args.len()),
            nodes: Vec::with_capacity(node_count + program.bodies[body].args.len()),
            made: HashMap::with_capacity(node_count),
            expanded: HashMap::new(),
        };
        let mut ids: HashMap<Value, ValueId> = HashMap::with_capacity(node_count + program.bodies[body].args.len());
        let mut constants: HashMap<Value, ScalarConst> = HashMap::new();
        for &value in &program.bodies[body].args {
            read.parameter(program, &mut ids, value);
        }
        for nth in 0..node_count {
            let (no_fusion, row_norm) = {
                let node = &program.bodies[body].nodes[nth];
                for &value in node.operands.iter().chain(&node.captures) {
                    read.parameter(program, &mut ids, value);
                }
                let no_fusion = program.is_no_fusion(node);
                let row_norm = match &node.op {
                    Op::Composite(c) if !no_fusion && c.name == COMPOSITE_ROW_NORM_FWD => {
                        Some((c.function, node.operands.clone(), node.results.clone()))
                    }
                    _ => {
                        read.made.extend(node.results.iter().map(|&v| (v, (nth, 0))));
                        None
                    }
                };
                (no_fusion, row_norm)
            };
            // A split producer no longer takes the affine weight, and
            // its consumer binds the saved statistic instead of y. Slice
            // the actual portable function at those new boundaries, minting
            // fresh internal Value IDs so unrolled calls sharing one fallback
            // function never collide in `read.made` or `splice`.
            if let Some((function, node_operands, node_results)) = row_norm {
                let (def_args, def_results, mut definition) = {
                    let def = program.body_of(function);
                    (def.args.clone(), def.results.clone(), def.nodes.clone())
                };
                let mut names: HashMap<_, _> = def_args.into_iter().zip(node_operands).collect();
                let mut aliases = Vec::new();
                for (inside, outside) in def_results.into_iter().zip(node_results) {
                    if let Some(&prior) = names.get(&inside) {
                        aliases.push(Node { op: Op::Reshape, operands: vec![prior], results: vec![outside], ..Node::default() });
                    } else {
                        names.insert(inside, outside);
                    }
                }
                for op in &mut definition {
                    for id in op.operands.iter_mut().chain(&mut op.captures) {
                        if let Some(&v) = names.get(id) { *id = v; }
                    }
                    for id in &mut op.results {
                        if let Some(&v) = names.get(id) {
                            *id = v;
                        } else {
                            let old = *id;
                            let shape = program.values[old].clone();
                            let renamed = fresh(program, shape);
                            if let Some(origin) = program.origins.get(&old).cloned() {
                                program.origins.insert(renamed, origin);
                            }
                            names.insert(old, renamed);
                            *id = renamed;
                        }
                    }
                }
                definition.extend(aliases);
                for (inner, op) in definition.iter().enumerate() {
                    read.made.extend(op.results.iter().map(|&v| (v, (nth, inner))));
                }
                read.expanded.insert(nth, definition);
            }
            let node = &program.bodies[body].nodes[nth];
            let op = if no_fusion {
                Fused::Opaque { opcode: "no_fusion".to_owned() }
            } else {
                fused(program, node, &constants)
            };
            if let (Fused::Constant(scalar), [value]) = (&op, &node.results[..]) {
                constants.insert(*value, *scalar);
            }
            // A reduction is of its one operand, its start the sum's (or bound's) own; anything else's every value counts.
            let operands: Vec<Value> = match op {
                Fused::Reduce { .. } => node.operands[..1].to_vec(),
                Fused::Opaque { .. } => node.operands.iter().chain(&node.captures).copied().collect(),
                _ => node.operands.clone(),
            };
            let operands = operands.iter().map(|value| ids[value]).collect();
            let shapes = node.results.iter().map(|value| dims(&program.values[*value])).collect();
            let (_, found) = read.graph.push_node(op, operands, shapes);
            for (value, id) in node.results.iter().zip(found) {
                ids.insert(*value, id);
                read.values.push(*value);
            }
            read.nodes.push(Some(nth));
        }
        // A result may be a value from around the body that nothing in it reads, as a branch that returns its input is.
        for &value in &program.bodies[body].results {
            read.parameter(program, &mut ids, value);
        }
        read.graph.outputs = program.bodies[body].results.iter().map(|value| ids[value]).collect();
        read
    }

    /// Has `value` stand for itself in the graph where it is not there yet: an argument, or a value from around the body.
    fn parameter(&mut self, program: &Program, ids: &mut HashMap<Value, ValueId>, value: Value) {
        if ids.contains_key(&value) {
            return;
        }
        let nth = u32::try_from(ids.len()).expect("fewer values than a u32 counts");
        let (_, found) = self.graph.push_node(Fused::Parameter(nth), Vec::new(), vec![dims(&program.values[value])]);
        ids.insert(value, found[0]);
        self.values.push(value);
        self.nodes.push(None);
    }

    /// Local admission checks only the binding and the definition.
    /// ContractedDag owns escape checks against the complete replacement
    /// set, including old consumers whose inputs are themselves changing.
    fn can_splice(&self, program: &Program, found: &Replacement) -> bool {
        let typed = found.operands.iter().chain(&found.results).all(|slot| {
            let Some(ty) = element(slot.dtype) else { return false };
            slot.value.is_none_or(|id| program.values[self.values[id.0 as usize]].element == ty)
        });
        typed && self.definition_nodes(program, found).is_some()
    }

    /// The original expressions needed for the requested outputs, cut
    /// at the new operands. E.g. msq needs no affine weight and a GEMM
    /// prologue normalizes from the bound stream, msq and weight.
    fn definition_nodes<'a>(&'a self, program: &'a Program, found: &Replacement) -> Option<Vec<&'a Node>> {
        let removed = found.replaced_nodes.iter().map(|node| self.nodes[node.0 as usize]).collect::<Option<HashSet<_>>>()?;
        let mut bound = HashSet::new();
        for slot in &found.operands { bound.insert(self.values[slot.value?.0 as usize]); }
        let mut left = Vec::new();
        for value in found.results.iter().filter_map(|s| s.value) {
            let v = self.values[value.0 as usize];
            if !removed.contains(&self.made.get(&v)?.0) { return None; }
            left.push(v);
        }
        let mut kept = std::collections::BTreeMap::new();
        while let Some(value) = left.pop() {
            if bound.contains(&value) { continue; }
            let &(outer, inner) = self.made.get(&value)?;
            let place = (outer, inner);
            if kept.contains_key(&place) { continue; }
            let node = if let Some(nodes) = self.expanded.get(&outer) {
                let node = &nodes[inner];
                if !(node_alone(node) || matches!(node.op, Op::Reduce { .. }) && node.captures.is_empty()) {
                    return None;
                }
                node
            } else {
                let node = &program.bodies[self.body].nodes[outer];
                if !removed.contains(&outer) && !node_alone(node) { return None; }
                node
            };
            kept.insert(place, node);
            left.extend(node.operands.iter().chain(&node.captures).copied());
        }
        Some(kept.into_values().collect())
    }

    /// `found` as the body takes it: its composite in place of the nodes it removes, its operands and results reshaped
    /// where the composite has them otherwise, and its definition those nodes, each result it has of no value zeros.
    fn splice(&self, program: &mut Program, found: &Replacement) -> Result<Splice, Error> {
        let broken = |why: &str| Error::internal(format!("Rime's recognition of {}: {why}", found.composite_name));
        let removed: Option<Vec<usize>> = found.replaced_nodes.iter().map(|node| self.nodes[node.0 as usize]).collect();
        let mut removed = removed.ok_or_else(|| broken("it replaces a value from around the body"))?;
        removed.sort_unstable();
        let at = *removed.last().ok_or_else(|| broken("it replaces nothing"))?;
        let mut inside: Vec<_> = self.definition_nodes(program, found)
            .ok_or_else(|| broken("the admitted definition changed"))?.into_iter().cloned().collect();
        // What the composite makes anew was made where the region's own was, or else where the
        // region's root was. When a replacement covers one or more FLOP-bearing work ops (`Dot`,
        // `Grouped`, or Stage 4 GEMM/attention/recurrence composites), resolve provenance across
        // ALL replaced work ops so fused casts/epilogues never drop or overwrite remat provenance
        // and mixed/missing multi-product regions (e.g. recognized attention QK + PV) omit
        // `model_flops` while preserving every output's `checkpoint_name` labels.
        let body_nodes = &program.bodies[self.body].nodes;
        let root = body_nodes[at].results.iter().find_map(|value| program.origins.get(value)).cloned();
        let surviving_values: HashSet<Value> = found
            .results
            .iter()
            .filter_map(|slot| slot.value.map(|v| self.values[v.0 as usize]))
            .collect();
        let def_in_removed: HashMap<Value, usize> = removed
            .iter()
            .copied()
            .flat_map(|idx| body_nodes[idx].results.iter().copied().map(move |v| (v, idx)))
            .collect();
        let mut work_origins: Vec<Option<Origin>> = Vec::new();
        for &idx in &removed {
            if !crate::kernel::is_work_op(&body_nodes[idx].op) {
                continue;
            }
            let mut node_origin: Option<Origin> = None;
            for &v in &body_nodes[idx].results {
                if let Some(o) = program.origins.get(&v) {
                    let entry = node_origin.get_or_insert_with(Origin::default);
                    if entry.name.is_none() {
                        entry.name.clone_from(&o.name);
                    }
                    if entry.source.is_none() {
                        entry.source.clone_from(&o.source);
                    }
                }
            }
            work_origins.push(node_origin);
        }
        // Collect checkpoint labels eliminated along each surviving result's own lineage inside
        // `removed` (stopping at replaced work ops) so labels transfer only to the slot that
        // replaced them and never leak onto sibling outputs (e.g. `O`'s label onto `lse`/`max`).
        let mut slot_lineage_labels: HashMap<Value, Vec<String>> = HashMap::new();
        for &slot_val in &surviving_values {
            let Some(&start_idx) = def_in_removed.get(&slot_val) else { continue };
            if crate::kernel::is_work_op(&body_nodes[start_idx].op) {
                continue;
            }
            let mut labels = Vec::new();
            let mut seen = HashSet::from([slot_val]);
            let mut stack: Vec<Value> = body_nodes[start_idx].operands.clone();
            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }
                let Some(&idx) = def_in_removed.get(&v) else { continue };
                if !surviving_values.contains(&v)
                    && let Some(o) = program.origins.get(&v)
                {
                    for label in &o.names {
                        if !labels.contains(label) {
                            labels.push(label.clone());
                        }
                    }
                }
                if !crate::kernel::is_work_op(&body_nodes[idx].op) {
                    stack.extend(&body_nodes[idx].operands);
                }
            }
            if !labels.is_empty() {
                slot_lineage_labels.insert(slot_val, labels);
            }
        }
        let mut before = Vec::new();
        let mut operands = Vec::with_capacity(found.operands.len());
        for slot in &found.operands {
            let value = self.values[slot.value.ok_or_else(|| broken("an operand of no value"))?.0 as usize];
            let shape = program.values[value].clone();
            if element(slot.dtype) != Some(shape.element) {
                return Err(broken("an operand of another type than its value's"));
            }
            if shape.dims == slot.composite_dims {
                operands.push(value);
            } else {
                let reshaped = fresh(program, Shape { element: shape.element, dims: slot.composite_dims.clone() });
                before.push(node(Op::Reshape, vec![value], vec![reshaped]));
                operands.push(reshaped);
            }
        }
        // Each operand read as its argument, reshaped back where the composite has it otherwise.
        let mut own: HashMap<Value, Value> = HashMap::new();
        let mut prelude = Vec::new();
        let mut args = Vec::with_capacity(operands.len());
        for (slot, operand) in found.operands.iter().zip(&operands) {
            let shape = program.values[*operand].clone();
            let arg = fresh(program, shape);
            args.push(arg);
            let value = self.values[slot.value.ok_or_else(|| broken("an operand of no value"))?.0 as usize];
            if own.contains_key(&value) {
                continue;
            }
            if value == *operand {
                own.insert(value, arg);
            } else {
                let shape = program.values[value].clone();
                let back = fresh(program, shape);
                prelude.push(node(Op::Reshape, vec![arg], vec![back]));
                own.insert(value, back);
            }
        }
        for value in inside.iter_mut().flat_map(|node| node.results.iter_mut()) {
            let shape = program.values[*value].clone();
            let renamed = fresh(program, shape);
            let old = std::mem::replace(value, renamed);
            if let Some(origin) = program.origins.get(&old).cloned() {
                program.origins.insert(renamed, origin);
            }
            own.insert(old, renamed);
        }
        for value in inside.iter_mut().flat_map(|node| node.operands.iter_mut().chain(node.captures.iter_mut())) {
            *value = own.get(value).copied().unwrap_or(*value);
        }
        prelude.append(&mut inside);
        let mut inside = prelude;
        let mine = |value: Value| own.get(&value).copied().ok_or_else(|| broken("a result it does not make"));
        let (mut results, mut after, mut defined) = (Vec::new(), Vec::new(), Vec::new());
        for slot in &found.results {
            let element = element(slot.dtype).ok_or_else(|| broken("a result of a type no program has"))?;
            let shape = Shape { element, dims: slot.composite_dims.clone() };
            match slot.value.map(|value| self.values[value.0 as usize]) {
                Some(value) if program.values[value].dims == slot.composite_dims => {
                    if !work_origins.is_empty() {
                        let extra = slot_lineage_labels.get(&value).cloned().unwrap_or_default();
                        match Origin::resolve_products(
                            work_origins.iter().cloned(),
                            program.origins.get(&value).cloned(),
                            extra,
                        ) {
                            Some(merged) => {
                                program.origins.insert(value, merged);
                            }
                            None => {
                                program.origins.remove(&value);
                            }
                        }
                    }
                    results.push(value);
                    defined.push(mine(value)?);
                }
                Some(value) => {
                    let (made, reshaped) = (fresh(program, shape.clone()), fresh(program, shape));
                    let origin = if !work_origins.is_empty() {
                        let extra = slot_lineage_labels.get(&value).cloned().unwrap_or_default();
                        Origin::resolve_products(
                            work_origins.iter().cloned(),
                            program.origins.get(&value).cloned(),
                            extra,
                        )
                    } else {
                        program.origins.get(&value).or(root.as_ref()).cloned()
                    };
                    if let Some(origin) = origin {
                        program.origins.insert(made, origin);
                    }
                    after.push(node(Op::Reshape, vec![made], vec![value]));
                    inside.push(node(Op::Reshape, vec![mine(value)?], vec![reshaped]));
                    results.push(made);
                    defined.push(reshaped);
                }
                // A result nothing reads, which the kernel writes and its definition has as zeros.
                None => {
                    let made = fresh(program, shape.clone());
                    let origin = if !work_origins.is_empty() {
                        Origin::resolve_products(work_origins.iter().cloned(), None, [])
                    } else {
                        root.clone()
                    };
                    if let Some(origin) = origin {
                        program.origins.insert(made, origin);
                    }
                    let zero = fresh(program, Shape { element, dims: Vec::new() });
                    let zeros = fresh(program, shape);
                    let literal = Literal { bytes: vec![0; element.bytes()], splat: true };
                    inside.push(node(Op::Constant(literal), Vec::new(), vec![zero]));
                    inside.push(node(Op::Broadcast { dims: Vec::new() }, vec![zero], vec![zeros]));
                    results.push(made);
                    defined.push(zeros);
                }
            }
        }
        program.bodies.push(Body { args, nodes: inside, results: defined });
        let (params, sharded) = (vec![Param::default(); found.operands.len()], vec![None; found.results.len()]);
        let name = found.composite_name.clone();
        let (body, spaces) = (program.bodies.len() - 1, vec![Space::Device; sharded.len()]);
        program.functions.push(Function { name: name.clone(), body, params, results: sharded, spaces });
        let attrs = found.attrs.iter().map(|(name, value)| (name.clone(), setting(value))).collect();
        let composite = Composite { name, version: COMPOSITE_VERSION, attrs, function: program.functions.len() - 1 };
        let mut nodes = before;
        nodes.push(node(Op::Composite(composite), operands, results));
        nodes.append(&mut after);
        Ok(Splice { at, removed, nodes })
    }
}

fn node(op: Op, operands: Vec<Value>, results: Vec<Value>) -> Node {
    Node { op, operands, results, captures: Vec::new() }
}

/// `nodes` in an order in which each comes after what it reads, as near the one they had as that lets them be.
fn in_order(args: &[Value], nodes: Vec<Node>) -> Result<Vec<Node>, Error> {
    let arg_set: HashSet<Value> = args.iter().copied().collect();
    let mut maker: HashMap<Value, usize> = HashMap::with_capacity(nodes.len());
    for (nth, node) in nodes.iter().enumerate() {
        maker.extend(node.results.iter().map(|value| (*value, nth)));
    }
    // What each waits for of the others, and who waits for each.
    let mut waits = vec![0usize; nodes.len()];
    let mut waiting: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (nth, node) in nodes.iter().enumerate() {
        let mut makers: Vec<usize> = node.operands.iter().chain(&node.captures)
            .filter(|value| !arg_set.contains(value)).filter_map(|value| maker.get(value).copied()).collect();
        makers.sort_unstable();
        makers.dedup();
        waits[nth] = makers.len();
        makers.into_iter().for_each(|by| waiting[by].push(nth));
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..nodes.len()).filter(|nth| waits[*nth] == 0).map(Reverse).collect();
    let mut order = Vec::with_capacity(nodes.len());
    while let Some(Reverse(nth)) = ready.pop() {
        order.push(nth);
        for next in std::mem::take(&mut waiting[nth]) {
            waits[next] -= 1;
            if waits[next] == 0 {
                ready.push(Reverse(next));
            }
        }
    }
    if order.len() < nodes.len() {
        return Err(Error::internal("Rime's recognition left a body whose nodes wait for each other"));
    }
    let mut nodes: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
    Ok(order.into_iter().filter_map(|nth| nodes[nth].take()).collect())
}

/// Whether `node` computes from its operands alone, so a definition may make its result again: no body, nothing
/// shared between devices, nothing it does but compute.
fn node_alone(node: &Node) -> bool {
    node.captures.is_empty()
        && matches!(
            node.op,
            Op::Constant(_) | Op::Iota { .. } | Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Clamp
                | Op::Convert | Op::Bitcast | Op::Broadcast { .. } | Op::Reshape | Op::Transpose { .. } | Op::Slice { .. }
                | Op::Concatenate { .. }
        )
}

/// `shape` as recognition reads it; one of a type it has none of is a byte array, which only opaque nodes read.
fn dims(shape: &Shape) -> Dims {
    Dims::new(dtype(shape.element).unwrap_or(Dtype::U8), shape.dims.clone())
}

const fn dtype(element: Element) -> Option<Dtype> {
    Some(match element {
        Element::Bf16 => Dtype::Bf16,
        Element::F16 => Dtype::F16,
        Element::F32 => Dtype::F32,
        Element::F64 => Dtype::F64,
        Element::F8E4M3FN => Dtype::F8E4M3Fn,
        Element::F8E5M2 => Dtype::F8E5M2,
        Element::F8E8M0FNU => Dtype::F8E8M0Fnu,
        Element::S8 => Dtype::S8,
        Element::S32 => Dtype::S32,
        Element::U32 => Dtype::U32,
        Element::S64 => Dtype::S64,
        Element::U64 => Dtype::U64,
        Element::Pred => Dtype::Pred,
        Element::U8 => Dtype::U8,
        _ => return None,
    })
}

const fn element(dtype: Dtype) -> Option<Element> {
    Some(match dtype {
        Dtype::Bf16 => Element::Bf16,
        Dtype::F16 => Element::F16,
        Dtype::F32 => Element::F32,
        Dtype::F64 => Element::F64,
        Dtype::F8E4M3Fn => Element::F8E4M3FN,
        Dtype::F8E5M2 => Element::F8E5M2,
        Dtype::F8E8M0Fnu => Element::F8E8M0FNU,
        Dtype::S8 => Element::S8,
        Dtype::S32 => Element::S32,
        Dtype::U32 => Element::U32,
        Dtype::S64 => Element::S64,
        Dtype::U64 => Element::U64,
        Dtype::Pred => Element::Pred,
        Dtype::U8 => Element::U8,
    })
}

fn setting(value: &AttrVal) -> Setting {
    match value {
        AttrVal::Bool(value) => Setting::Bool(*value),
        AttrVal::I64(value) => Setting::Integer(*value),
        AttrVal::F64(value) => Setting::Float(*value),
        AttrVal::Str(value) => Setting::Text(value.clone()),
        AttrVal::I64List(value) => Setting::Integers(value.clone()),
    }
}

fn attr(setting: &Setting) -> AttrVal {
    match setting {
        Setting::Bool(value) => AttrVal::Bool(*value),
        Setting::Integer(value) => AttrVal::I64(*value),
        Setting::Float(value) => AttrVal::F64(*value),
        Setting::Text(value) => AttrVal::Str(value.clone()),
        Setting::Integers(value) => AttrVal::I64List(value.clone()),
    }
}

/// The one number of a splat literal of `element`.
fn scalar(element: Element, literal: &Literal) -> Option<ScalarConst> {
    if !literal.splat {
        return None;
    }
    let number = Number::read(element, &literal.bytes);
    Some(match element {
        Element::F32 => ScalarConst::F32((number.float() as f32).to_bits()),
        Element::F64 => ScalarConst::F64(number.float().to_bits()),
        Element::Bf16 | Element::F16 => ScalarConst::from_f32(number.float() as f32),
        Element::Pred => ScalarConst::Bool(number.integer(element) != 0),
        _ if element.is_integer() => ScalarConst::I64(i64::try_from(number.integer(element)).ok()?),
        _ => return None,
    })
}

/// What recognition reads `node` as: its operation where recognition has it and its types are ones it reads, else an
/// opaque one, which nothing is fused across.
fn fused(program: &Program, node: &Node, constants: &HashMap<Value, ScalarConst>) -> Fused {
    let shape = |value: &Value| &program.values[*value];
    let typed = node.operands.iter().chain(&node.results).all(|value| dtype(shape(value).element).is_some());
    let opaque = |name: &str| Fused::Opaque { opcode: name.to_owned() };
    if !typed {
        return opaque("untyped");
    }
    let found = match &node.op {
        Op::Constant(literal) => scalar(shape(&node.results[0]).element, literal).map(Fused::Constant),
        Op::Iota { dim } => Some(Fused::Iota { dim: *dim }),
        Op::Unary(unary) => unary_op(*unary).map(Fused::Unary),
        Op::Binary(binary) => binary_op(*binary).map(Fused::Binary),
        Op::Compare(compare) => Some(Fused::Compare(compare_op(*compare))),
        Op::Select => Some(Fused::Select),
        Op::Clamp => Some(Fused::Clamp),
        Op::Convert => Some(Fused::Convert),
        Op::Bitcast => Some(Fused::Bitcast),
        Op::Reshape => Some(Fused::Reshape),
        Op::Broadcast { dims } => Some(Fused::Broadcast { dims: dims.clone() }),
        Op::Transpose { dims } => Some(Fused::Transpose { perm: dims.clone() }),
        Op::Concatenate { dim } => Some(Fused::Concatenate { dim: *dim }),
        Op::Slice { start, stride } => {
            let to = &shape(&node.results[0]).dims;
            let limits = start
                .iter()
                .zip(stride)
                .zip(to)
                .map(|((start, stride), size)| if *size == 0 { *start } else { start + (size - 1) * stride + 1 });
            Some(Fused::Slice { starts: start.clone(), limits: limits.collect(), strides: stride.clone() })
        }
        // A product recognition fuses is one Rime's kernels compute as this one asks (`on_tensor_cores`).
        Op::Dot(dot) => match (&node.operands[..], &node.results[..]) {
            ([a, b], [to]) if on_tensor_cores(dot, shape(a), shape(b), shape(to)) => {
                let (lhs_batch, rhs_batch) = dot.batch.iter().copied().unzip();
                let (lhs_contract, rhs_contract) = dot.contract.iter().copied().unzip();
                Some(Fused::Dot(DotDims { lhs_batch, rhs_batch, lhs_contract, rhs_contract }))
            }
            _ => None,
        },
        Op::Reduce { dims, body } => match (&node.operands[..], &node.results[..]) {
            ([_, start], [_]) => reduction(&program.bodies[*body], constants.get(start)).map(|kind| Fused::Reduce { dims: dims.clone(), kind }),
            _ => None,
        },
        Op::Grouped(kind) if node.captures.is_empty() => {
            let (name, layout) = kind.composite();
            let attrs = layout.map(|l| ("b_layout".to_owned(), AttrVal::Str(l.to_owned()))).into_iter().collect();
            Some(Fused::Composite { name: name.to_owned(), version: COMPOSITE_VERSION, attrs })
        }
        Op::Composite(Composite { name, version, attrs, .. }) if node.captures.is_empty() => {
            Some(Fused::Composite { name: name.clone(), version: *version, attrs: attrs.iter().map(|(name, value)| (name.clone(), attr(value))).collect() })
        }
        Op::DynamicUpdateSlice => Some(opaque("dynamic-update-slice")),
        Op::DynamicSlice => Some(opaque("dynamic-slice")),
        Op::Pad { .. } => Some(opaque("pad")),
        Op::Gather(_) => Some(opaque("gather")),
        Op::Reverse { .. } => Some(opaque("reverse")),
        _ => None,
    };
    found.unwrap_or_else(|| opaque("opaque"))
}

/// What a reduction of `body` from `start` is, where it is a sum, product or bound from that one's identity.
fn reduction(body: &Body, start: Option<&ScalarConst>) -> Option<ReduceKind> {
    let ([node], [a, b], [result]) = (&body.nodes[..], &body.args[..], &body.results[..]) else {
        return None;
    };
    let reads_both = node.operands.len() == 2 && node.operands.contains(a) && node.operands.contains(b);
    if !reads_both || node.results[..] != [*result] {
        return None;
    }
    let start = start?.as_f64()?;
    match node.op {
        Op::Binary(Binary::Add) if start == 0.0 => Some(ReduceKind::Sum),
        Op::Binary(Binary::Multiply) if start == 1.0 => Some(ReduceKind::Prod),
        Op::Binary(Binary::Maximum) if start == f64::NEG_INFINITY => Some(ReduceKind::Max),
        Op::Binary(Binary::Minimum) if start == f64::INFINITY => Some(ReduceKind::Min),
        _ => None,
    }
}

const fn unary_op(unary: Unary) -> Option<UnaryOp> {
    Some(match unary {
        Unary::Abs => UnaryOp::Abs,
        Unary::Ceil => UnaryOp::Ceil,
        Unary::Exp => UnaryOp::Exp,
        Unary::Exp2 => UnaryOp::Exp2,
        Unary::Floor => UnaryOp::Floor,
        Unary::Log => UnaryOp::Log,
        Unary::Log2 => UnaryOp::Log2,
        Unary::Logistic => UnaryOp::Sigmoid,
        Unary::Negate => UnaryOp::Neg,
        Unary::Not => UnaryOp::Not,
        Unary::RoundEven => UnaryOp::RoundEven,
        Unary::Rsqrt => UnaryOp::Rsqrt,
        Unary::Sqrt => UnaryOp::Sqrt,
        Unary::Tanh => UnaryOp::Tanh,
        _ => return None,
    })
}

const fn binary_op(binary: Binary) -> Option<BinaryOp> {
    Some(match binary {
        Binary::Add => BinaryOp::Add,
        Binary::And => BinaryOp::And,
        Binary::Divide => BinaryOp::Div,
        Binary::Maximum => BinaryOp::Max,
        Binary::Minimum => BinaryOp::Min,
        Binary::Multiply => BinaryOp::Mul,
        Binary::Or => BinaryOp::Or,
        Binary::ShiftLeft => BinaryOp::Shl,
        Binary::ShiftRightLogical => BinaryOp::Shr,
        Binary::Subtract => BinaryOp::Sub,
        Binary::Xor => BinaryOp::Xor,
        _ => return None,
    })
}

const fn compare_op(compare: Compare) -> CompareOp {
    match compare {
        Compare::Eq => CompareOp::Eq,
        Compare::Ne => CompareOp::Ne,
        Compare::Ge => CompareOp::Ge,
        Compare::Gt => CompareOp::Gt,
        Compare::Le => CompareOp::Le,
        Compare::Lt => CompareOp::Lt,
    }
}

#[cfg(test)]
mod tests {
    use crate::compile::{Target, compile};
    use crate::fuse::tests::{B200, run};
    use crate::options::Options;
    use crate::program::Program;

    #[test]
    fn parallel_multi_body_recognize_and_lpt_prewarm_compile_deterministically_with_parity() {
        let dot_arm = |bias: &str| {
            format!(
                r#"{{
                  %d = "stablehlo.dot_general"(%x, %w) <{{
                    dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
                    precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
                  }}> : (tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<64x64xf32>
                  %b = "stablehlo.constant"() <{{value = dense<{bias}> : tensor<64x64xf32>}}> : () -> tensor<64x64xf32>
                  %s = "stablehlo.add"(%d, %b) : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
                  %y = "stablehlo.convert"(%s) : (tensor<64x64xf32>) -> tensor<64x64xbf16>
                  "stablehlo.return"(%y) : (tensor<64x64xbf16>) -> ()
                }}"#
            )
        };
        let mlir = format!(
            r#""builtin.module"() ({{
              "func.func"() <{{sym_name = "main", function_type = (tensor<i32>, tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<64x64xbf16>}}> ({{
              ^bb0(%idx: tensor<i32>, %x: tensor<64x64xbf16>, %w: tensor<64x64xbf16>):
                %out = "stablehlo.case"(%idx) ({}, {}, {}, {}) : (tensor<i32>) -> tensor<64x64xbf16>
                "func.return"(%out) : (tensor<64x64xbf16>) -> ()
              }}) : () -> ()
            }}) : () -> ()"#,
            dot_arm("1.0"),
            dot_arm("2.0"),
            dot_arm("3.0"),
            dot_arm("4.0"),
        );
        let prog = Program::read(mlir.as_bytes()).expect("read multi-body case");
        let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let opts = Options { deterministic: true, ..Options::default() };
        let c1 = compile(prog.clone(), &opts, &target).expect("compile 1");
        let c2 = compile(prog.clone(), &opts, &target).expect("compile 2");
        let defined = compile(prog, &opts, &Target::default()).expect("compile defined");
        let b1 = crate::serial::write(&c1, (mlir.as_bytes(), &[]), &[0], Some(&B200)).expect("ser 1");
        let b2 = crate::serial::write(&c2, (mlir.as_bytes(), &[]), &[0], Some(&B200)).expect("ser 2");
        assert_eq!(b1, b2, "parallel multi-body recognize + LPT prewarm must serialize deterministically");
        // Exact dyadic BF16 inputs (`0.5` -> 0x3f00, `0.25` -> 0x3e80) verify bit-exact parity on all 4 arms.
        let x_bytes: Vec<u8> = (0..64 * 64).flat_map(|_| 0x3f00u16.to_le_bytes()).collect();
        let w_bytes: Vec<u8> = (0..64 * 64).flat_map(|_| 0x3e80u16.to_le_bytes()).collect();
        for arm in 0..4i32 {
            let inputs = vec![vec![arm.to_le_bytes().to_vec(), x_bytes.clone(), w_bytes.clone()]];
            assert_eq!(run(&c1, &inputs), run(&defined, &inputs), "arm {arm} mismatch");
        }
    }

    #[test]
    fn empty_slice_keeps_zero_width_limits_in_fusion_graph() {
        let mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<1x128xbf16>) -> (tensor<0x128xbf16>, tensor<0x128xbf16>)}> ({
          ^bb0(%x: tensor<1x128xbf16>):
            %s0 = "stablehlo.slice"(%x) <{
              start_indices = array<i64: 0, 0>,
              limit_indices = array<i64: 0, 128>,
              strides = array<i64: 1, 1>
            }> : (tensor<1x128xbf16>) -> tensor<0x128xbf16>
            %s1 = "stablehlo.slice"(%x) <{
              start_indices = array<i64: 1, 0>,
              limit_indices = array<i64: 1, 128>,
              strides = array<i64: 1, 1>
            }> : (tensor<1x128xbf16>) -> tensor<0x128xbf16>
            "func.return"(%s0, %s1) : (tensor<0x128xbf16>, tensor<0x128xbf16>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let mut prog = Program::read(mlir.as_bytes()).expect("read empty slices");
        let body = prog.main().body;
        let read = super::Read::of(&mut prog, body);
        let slices: Vec<_> = read
            .graph
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                super::Fused::Slice { starts, limits, strides } => {
                    Some((starts.clone(), limits.clone(), strides.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            slices,
            vec![
                (vec![0, 0], vec![0, 128], vec![1, 1]),
                (vec![1, 0], vec![1, 128], vec![1, 1]),
            ]
        );
        let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let compiled = compile(prog, &Options::default(), &target).expect("compile empty slices");
        assert_eq!(compiled.tensors[compiled.outputs[0]].shape.dims, vec![0, 128]);
        assert_eq!(compiled.tensors[compiled.outputs[1]].shape.dims, vec![0, 128]);
    }
}
