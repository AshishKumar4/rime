//! What Rime's recognition (`rime_fusion`) finds of its kernels in a device's plain operations: each region it finds
//! that one of Rime's kernels takes, at its shapes on the device (`kernel::stored_by_rows` of the planner's plan),
//! becomes a composite of that kernel's, whose definition is the region itself. Recognition is Rime's own, shared with
//! XLA's pass; this only reads a program as its graph and writes the composites back.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use rime_fusion::ir::{
    AttrVal, BinaryOp, CompareOp, DotDims, Dtype, GatherDims, Graph, GraphIndex, NodeId,
    Op as Fused, ReduceKind, Replacement, ScalarConst, Shape as Dims, UnaryOp, ValueId,
};
use rime_fusion::partition_milp::{FusedRegionCandidate, RegionKind};
use rime_fusion::{RewriteOptions, candidate_saved_seconds, tile_loop_replacement};
use rime_ptx::codegen::loops::Parallelism;
use rime_xla::fusion_wire::{default_milp_oracle, replacement_request, rewrite_graph_unified};
use rime_xla::schema::{COMPOSITE_ROW_NORM_FWD, COMPOSITE_VERSION};
use rime_xla::wire::DeviceTarget;

use crate::Error;
use crate::flat::value as fresh;
use crate::fuse::{ProposedTileLoop, loop_aliases_of, propose_tile_loops};
use crate::kernel::{Kernels, on_tensor_cores};
use crate::number::{Element, Number};
use crate::program::{Binary, Body, Compare, Composite, Function, Literal, Node, Op, Origin, Param, Program, Setting, Shape, Space, Unary, Value};

/// Test entry point exercising [`partition_unified`] with representative device parallelism.
#[cfg(test)]
pub(crate) fn recognize(program: &mut Program, device: &DeviceTarget, deterministic: bool) -> Result<(), Error> {
    recognize_with_options(program, device, RewriteOptions { deterministic, ..RewriteOptions::default() })
}

#[cfg(test)]
fn recognize_with_options(
    program: &mut Program,
    device: &DeviceTarget,
    options: RewriteOptions,
) -> Result<(), Error> {
    let parallel = rime_xla::loops::LoopTarget::new(device, None)
        .map_err(|why| Error::unimplemented(why.to_string()))?
        .parallelism();
    let kernels = Kernels::default();
    let _ = partition_unified_with_options(
        program,
        device,
        &kernels,
        parallel,
        &HashSet::new(),
        &[],
        &HashMap::new(),
        options,
    )?;
    Ok(())
}

/// Converts Stage 6 [`ProposedTileLoop`] clusters into priced [`FusedRegionCandidate`]s (`RegionKind::TileLoop`)
/// on the exact same `rime_fusion::candidate_saved_seconds` CM02 scale as hardware templates (no
/// objective perturbation, strictly positive savings only).
fn build_tile_loop_candidates(
    read: &Read,
    facts: rime_ptx::codegen::legalize::NvidiaTargetFacts,
    proposals: &[ProposedTileLoop],
) -> (Vec<FusedRegionCandidate>, Vec<Vec<usize>>) {
    if proposals.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut body_to_graph: HashMap<usize, NodeId> = HashMap::with_capacity(read.nodes.len());
    for (gid, body_nth) in read.nodes.iter().enumerate() {
        if let Some(nth) = body_nth {
            body_to_graph.insert(*nth, NodeId(gid as u32));
        }
    }
    let index = GraphIndex::build(&read.graph);
    let mut cands = Vec::with_capacity(proposals.len());
    let mut body_nodes = Vec::with_capacity(proposals.len());
    for ProposedTileLoop { nodes } in proposals {
        let Some(g_nodes) = nodes.iter().map(|n| body_to_graph.get(n).copied()).collect::<Option<Vec<_>>>() else {
            continue;
        };
        // Derive canonical slots directly from `read.graph` via `rime_fusion::tile_loop_replacement`
        // so pricing (`candidate_saved_seconds`) and MILP/contracted-DAG commitment share one exact
        // operand/result view (even where `Read::of` drops `Fused::Reduce` start operands).
        let Some(tile_rep) = tile_loop_replacement(&read.graph, &index, &g_nodes, 0.0) else {
            continue;
        };
        let saved = candidate_saved_seconds(&read.graph, &index, facts, &[&tile_rep], &[]);
        if !saved.is_finite() || saved <= 0.0 {
            continue;
        }
        let id = cands.len();
        cands.push(FusedRegionCandidate {
            id,
            kind: RegionKind::TileLoop,
            nodes: g_nodes,
            dead_views: Vec::new(),
            saved_seconds: saved,
            atomic_group: None,
            external_operands: None,
            replacement: None,
        });
        body_nodes.push(nodes.clone());
    }
    (cands, body_nodes)
}

/// Returns whether `body` contains any operation that can seed a `rime-fusion` hardware template
/// (products, existing composites, reductions/rsqrt for norms/attention, or logistic/exp for SwiGLU).
fn body_has_template_seed(body: &Body) -> bool {
    body.nodes.iter().any(|node| {
        matches!(
            node.op,
            Op::Dot(_)
                | Op::Grouped(_)
                | Op::Composite(_)
                | Op::Reduce { .. }
                | Op::Unary(Unary::Logistic | Unary::Exp | Unary::Rsqrt)
        )
    })
}

/// Runs unified Stage 6 template + tile-loop fusion partitioning over every device body of
/// `program`: BOTH Stage 4/5 hardware templates (`rime-fusion`, including `AttentionAndNorms`) AND
/// Stage 6 tile-loop clusters (`fuse::propose_tile_loops`) submit priced regions on the shared CM02
/// `candidate_saved_seconds` scale into ONE `rime_fusion::rewrite_graph_with_tile_loops` MILP +
/// `ContractedDag::try_commit_batch` solve BEFORE either is committed. Returns a `value -> group_id`
/// map for every winning `TileLoop` cluster so downstream `for_kernels`, `simplify_preserving`, and
/// `Fuser` preserve each selected partition intact without foreign stealing or splitting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn partition_unified(
    program: &mut Program,
    device: &DeviceTarget,
    kernels: &Kernels,
    parallel: Parallelism,
    viewable: &HashSet<Value>,
    main_aliases: &[(Value, Value)],
    fresh_stacks: &HashMap<Value, Value>,
    deterministic: bool,
) -> Result<HashMap<Value, usize>, Error> {
    partition_unified_with_options(
        program,
        device,
        kernels,
        parallel,
        viewable,
        main_aliases,
        fresh_stacks,
        RewriteOptions { deterministic, ..RewriteOptions::default() },
    )
}

#[allow(clippy::too_many_arguments)]
fn partition_unified_with_options(
    program: &mut Program,
    device: &DeviceTarget,
    kernels: &Kernels,
    parallel: Parallelism,
    viewable: &HashSet<Value>,
    main_aliases: &[(Value, Value)],
    fresh_stacks: &HashMap<Value, Value>,
    options: RewriteOptions,
) -> Result<HashMap<Value, usize>, Error> {
    let hosted = crate::spaces::hosted(program)?;
    let facts = rime_xla::loops::facts(device).ok();
    let main_body = program.main().body;
    let (all_bodies, while_bodies) = running(program);
    let bodies: Vec<usize> = all_bodies
        .into_iter()
        .filter(|&b| body_has_template_seed(&program.bodies[b]))
        .collect();
    if bodies.is_empty() {
        return Ok(HashMap::new());
    }
    let reads: Vec<Read> = bodies.iter().map(|&body| Read::of(program, body)).collect();

    // Propose Stage 6 TileLoop clusters on each template-seeded body BEFORE any template commits,
    // sharing exact `main_aliases` and `Op::While` `loop_aliases_of` with `Fuser::frame_in`.
    // Pricing (`build_tile_loop_candidates`) runs in parallel inside `try_map_lpt`.
    let raw_proposals: Vec<Vec<ProposedTileLoop>> = reads
        .iter()
        .map(|read| {
            if facts.is_none() {
                return Vec::new();
            }
            let owned_aliases;
            let body_aliases: &[(Value, Value)] = if read.body == main_body {
                main_aliases
            } else if while_bodies.contains(&read.body) {
                let b = &program.bodies[read.body];
                owned_aliases = loop_aliases_of(program, &b.args, &b.results);
                &owned_aliases
            } else {
                &[]
            };
            propose_tile_loops(
                program,
                read.body,
                parallel,
                viewable,
                &hosted,
                body_aliases,
                fresh_stacks,
            )
        })
        .collect();

    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(reads.len());
    let work_items: Vec<(&Read, Vec<ProposedTileLoop>)> =
        reads.iter().zip(raw_proposals).collect();
    let unified_plans: Vec<(rime_fusion::UnifiedRewritePlan, Vec<Vec<usize>>)> = {
        let program_ref: &Program = program;
        rime_xla::try_map_lpt(
            &work_items,
            workers,
            |(read, _)| read.graph.nodes.len(),
            |(read, proposals)| {
                let (extra_cands, body_nodes) = match facts {
                    Some(f) => build_tile_loop_candidates(read, f, proposals),
                    None => (Vec::new(), Vec::new()),
                };
                let unified = rewrite_graph_unified(
                    &read.graph,
                    *device,
                    &options,
                    default_milp_oracle(),
                    &extra_cands,
                    |found| read.can_splice(program_ref, found),
                    |found| match replacement_request(*device, found) {
                        Some(req) => kernels.admit_standalone(&req),
                        None => Ok(rime_fusion::AdmitOutcome::Reject),
                    },
                    |why| Error::internal(format!("Rime's recognition: {why}")),
                )?;
                let winners: Vec<Vec<usize>> = unified
                    .selected_tile_loops
                    .iter()
                    .filter_map(|&sel_id| body_nodes.get(sel_id).cloned())
                    .collect();
                Ok::<_, Error>((unified, winners))
            },
        )?
    };
    let mut winning_tile_groups: HashMap<Value, usize> = HashMap::new();
    let mut next_group_id = 0usize;
    for (read, (unified, winner_node_sets)) in reads.into_iter().zip(unified_plans) {
        let body = read.body;
        for body_nodes in winner_node_sets {
            let gid = next_group_id;
            next_group_id += 1;
            for nth in body_nodes {
                if let Some(node) = program.bodies[body].nodes.get(nth) {
                    for &res in &node.results {
                        winning_tile_groups.insert(res, gid);
                    }
                }
            }
        }
        if unified.plan.replacements.is_empty() {
            continue;
        }
        let mut spliced = Vec::with_capacity(unified.plan.replacements.len());
        for found in &unified.plan.replacements {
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
    Ok(winning_tile_groups)
}

/// The bodies a device runs as code, from the main one: those of loops, branches, calls and of what devices do by
/// themselves; not a composite's definition, nor the bodies an operation applies (a reduction's, a sort's).
/// Also returns the set of `Op::While` loop bodies so unified proposal shares `loop_aliases_of` with `Fuser::frame_in`.
fn running(program: &Program) -> (Vec<usize>, HashSet<usize>) {
    let mut found = vec![program.main().body];
    let mut seen = HashSet::from([program.main().body]);
    let mut while_bodies = HashSet::new();
    let mut next = 0;
    while next < found.len() {
        for node in &program.bodies[found[next]].nodes {
            match &node.op {
                Op::While { condition, body } => {
                    while_bodies.insert(*body);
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
    (found, while_bodies)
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
        Op::Gather(gather) => {
            // Keep batched gathers (where an operand dim shares a result axis with `starts`) and
            // non-monotonic/implicit-rank `starts` opaque so `GatherDims` stays exact for unbatched
            // StableHLO/HLO gathers.
            let starts_rank = shape(&node.operands[1]).dims.len();
            let is_batched = gather
                .from
                .iter()
                .any(|a| a.at.is_some_and(|d| gather.starts.contains(&Some(d))));
            let mapped: Vec<usize> = gather.starts.iter().flatten().copied().collect();
            if is_batched
                || gather.starts.len() != starts_rank
                || mapped.windows(2).any(|w| w[0] >= w[1])
            {
                return opaque("gather");
            }
            let mut offset_dims: Vec<usize> = gather.from.iter().filter_map(|a| a.at).collect();
            offset_dims.sort_unstable();
            let collapsed_slice_dims: Vec<usize> = gather
                .from
                .iter()
                .enumerate()
                .filter_map(|(d, a)| a.at.is_none().then_some(d))
                .collect();
            let mut starts_pairs: Vec<(usize, usize)> = gather
                .from
                .iter()
                .enumerate()
                .filter_map(|(d, a)| a.start.map(|k| (k, d)))
                .collect();
            starts_pairs.sort_unstable_by_key(|&(k, _)| k);
            let start_index_map: Vec<usize> = starts_pairs.into_iter().map(|(_, d)| d).collect();
            let index_vector_dim = gather
                .starts
                .iter()
                .position(|s| s.is_none())
                .unwrap_or(gather.starts.len());
            let slice_sizes: Vec<u64> = gather.from.iter().map(|a| a.size).collect();
            Some(Fused::Gather(GatherDims {
                offset_dims,
                collapsed_slice_dims,
                start_index_map,
                index_vector_dim,
                slice_sizes,
            }))
        }
        Op::Sort { .. } => Some(opaque("sort")),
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

    /// Stage 6 recognizes explicit two-sided bounds-guarded weighted `stablehlo.gather` +
    /// `stablehlo.reduce(add)` directly into `rime.gather_row`, compiles it on B200, and matches
    /// raw reference evaluation across negative, in-bounds, sentinel, and out-of-bounds indices.
    #[test]
    fn stage6_recognizes_and_runs_gather_row_with_exact_parity() {
        let reduce_tail = |src_var: &str, extra_ret: Option<(&str, &str)>| {
            let ret = match extra_ret {
                Some((v, ty)) => format!(r#""func.return"(%out, {v}) : (tensor<4x64xbf16>, {ty}) -> ()"#),
                None => r#""func.return"(%out) : (tensor<4x64xbf16>) -> ()"#.to_owned(),
            };
            format!(
                r#"%init = "stablehlo.constant"() <{{value = dense<0.0> : tensor<f32>}}> : () -> tensor<f32>
            %sum = "stablehlo.reduce"({src_var}, %init) <{{dimensions = array<i64: 1>}}> ({{
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
              "stablehlo.return"(%s) : (tensor<f32>) -> ()
            }}) : (tensor<4x8x64xf32>, tensor<f32>) -> tensor<4x64xf32>
            %out = "stablehlo.convert"(%sum) : (tensor<4x64xf32>) -> tensor<4x64xbf16>
            {ret}
          }}) : () -> ()
        }}) : () -> ()"#
            )
        };
        let mlir = format!(
            r#""builtin.module"() ({{
          "func.func"() <{{sym_name = "main", function_type = (tensor<16x64xbf16>, tensor<4x8xi32>, tensor<4x8xf32>) -> tensor<4x64xbf16>}}> ({{
          ^bb0(%rows: tensor<16x64xbf16>, %idx: tensor<4x8xi32>, %w: tensor<4x8xf32>):
            %z_i = "stablehlo.constant"() <{{value = dense<0> : tensor<4x8xi32>}}> : () -> tensor<4x8xi32>
            %n_i = "stablehlo.constant"() <{{value = dense<16> : tensor<4x8xi32>}}> : () -> tensor<4x8xi32>
            %ge0 = "stablehlo.compare"(%idx, %z_i) <{{comparison_direction = #stablehlo<comparison_direction GE>, compare_type = #stablehlo<comparison_type SIGNED>}}> : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi1>
            %lt16 = "stablehlo.compare"(%idx, %n_i) <{{comparison_direction = #stablehlo<comparison_direction LT>, compare_type = #stablehlo<comparison_type SIGNED>}}> : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi1>
            %ok = "stablehlo.and"(%ge0, %lt16) : (tensor<4x8xi1>, tensor<4x8xi1>) -> tensor<4x8xi1>
            %ok_b = "stablehlo.broadcast_in_dim"(%ok) <{{broadcast_dimensions = array<i64: 0, 1>}}> : (tensor<4x8xi1>) -> tensor<4x8x64xi1>
            %g = "stablehlo.gather"(%rows, %idx) <{{
              dimension_numbers = #stablehlo.gather<
                offset_dims = [2],
                collapsed_slice_dims = [0],
                start_index_map = [0],
                index_vector_dim = 2
              >,
              slice_sizes = array<i64: 1, 64>
            }}> : (tensor<16x64xbf16>, tensor<4x8xi32>) -> tensor<4x8x64xbf16>
            %gf = "stablehlo.convert"(%g) : (tensor<4x8x64xbf16>) -> tensor<4x8x64xf32>
            %wb = "stablehlo.broadcast_in_dim"(%w) <{{broadcast_dimensions = array<i64: 0, 1>}}> : (tensor<4x8xf32>) -> tensor<4x8x64xf32>
            %prod = "stablehlo.multiply"(%gf, %wb) : (tensor<4x8x64xf32>, tensor<4x8x64xf32>) -> tensor<4x8x64xf32>
            %z_f = "stablehlo.constant"() <{{value = dense<0.0> : tensor<4x8x64xf32>}}> : () -> tensor<4x8x64xf32>
            %masked = "stablehlo.select"(%ok_b, %prod, %z_f) : (tensor<4x8x64xi1>, tensor<4x8x64xf32>, tensor<4x8x64xf32>) -> tensor<4x8x64xf32>
            {}"#,
            reduce_tail("%masked", None)
        );
        let mut prog = Program::read(mlir.as_bytes()).expect("read gather_row mlir");
        super::recognize(&mut prog, &B200, false).expect("stage6 recognize gather_row");
        let main = prog.main().body;
        assert!(
            prog.bodies[main].nodes.iter().any(|n| matches!(
                &n.op,
                super::Op::Composite(c) if c.name == "rime.gather_row"
            )),
            "Stage 6 must recognize bounds-guarded weighted gather into rime.gather_row: {:?}",
            prog.bodies[main].nodes
        );
        let orig = Program::read(mlir.as_bytes()).expect("reread gather_row mlir");
        let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let compiled = compile(orig.clone(), &Options::default(), &target).expect("compile gather_row");
        let defined = compile(orig, &Options::default(), &Target::default()).expect("compile reference");

        // Dyadic BF16 rows & weights so FMA and mul+add agree bit-for-bit, with negative, sentinel,
        // OOB indices AND both NaN and +/-Inf weights on invalid routes (outer Select keeps output finite).
        let rows_bytes: Vec<u8> = (0..16 * 64usize)
            .flat_map(|i| {
                let f = (((i % 7) as i32) - 3) as f32 * 0.25;
                ((f.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let mut idx = [16i32; 4 * 8];
        idx[0] = 3;
        idx[1] = -2;
        idx[8 + 4] = 15;
        idx[16 + 2] = 0;
        idx[24 + 7] = 99;
        let idx_bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_bytes: Vec<u8> = (0..32)
            .flat_map(|i| {
                let w = if idx[i] < 0 {
                    f32::INFINITY
                } else if idx[i] >= 16 {
                    if i % 2 == 0 { f32::NAN } else { f32::NEG_INFINITY }
                } else {
                    [0.25f32, 0.5, -0.5, 1.0][i % 4]
                };
                w.to_le_bytes()
            })
            .collect();
        let inputs = vec![vec![rows_bytes.clone(), idx_bytes.clone(), w_bytes.clone()]];
        assert_eq!(run(&compiled, &inputs), run(&defined, &inputs));

        // Numerical negative control: unconstrained `w` multiplied OUTSIDE `Select(ok, gather, 0)`
        // MUST NOT fuse into `rime.gather_row`, preserving exact IEEE `0.0 * NaN/Inf -> NaN` parity.
        let inner_sel_mlir = mlir
            .replace(
                "%wb = \"stablehlo.broadcast_in_dim\"(%w) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<4x8xf32>) -> tensor<4x8x64xf32>\n            %prod = \"stablehlo.multiply\"(%gf, %wb) : (tensor<4x8x64xf32>, tensor<4x8x64xf32>) -> tensor<4x8x64xf32>\n            %z_f = \"stablehlo.constant\"() <{value = dense<0.0> : tensor<4x8x64xf32>}> : () -> tensor<4x8x64xf32>\n            %masked = \"stablehlo.select\"(%ok_b, %prod, %z_f) : (tensor<4x8x64xi1>, tensor<4x8x64xf32>, tensor<4x8x64xf32>) -> tensor<4x8x64xf32>",
                "%z_f = \"stablehlo.constant\"() <{value = dense<0.0> : tensor<4x8x64xf32>}> : () -> tensor<4x8x64xf32>\n            %sel = \"stablehlo.select\"(%ok_b, %gf, %z_f) : (tensor<4x8x64xi1>, tensor<4x8x64xf32>, tensor<4x8x64xf32>) -> tensor<4x8x64xf32>\n            %wb = \"stablehlo.broadcast_in_dim\"(%w) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<4x8xf32>) -> tensor<4x8x64xf32>\n            %masked = \"stablehlo.multiply\"(%sel, %wb) : (tensor<4x8x64xf32>, tensor<4x8x64xf32>) -> tensor<4x8x64xf32>",
            );
        assert_ne!(inner_sel_mlir, mlir);
        let mut inner_prog = Program::read(inner_sel_mlir.as_bytes()).expect("read inner-select mlir");
        super::recognize(&mut inner_prog, &B200, false).expect("recognize inner-select");
        assert!(
            !inner_prog.bodies[inner_prog.main().body].nodes.iter().any(|n| matches!(
                &n.op,
                super::Op::Composite(c) if c.name == "rime.gather_row"
            )),
            "unconstrained weight multiplied outside Select must not fuse into rime.gather_row"
        );
        let inner_orig = Program::read(inner_sel_mlir.as_bytes()).expect("reread inner-select mlir");
        let inner_c = compile(inner_orig.clone(), &Options::default(), &target).expect("compile inner-select");
        let inner_ref = compile(inner_orig, &Options::default(), &Target::default()).expect("compile inner ref");
        let got_inner = run(&inner_c, &inputs);
        let want_inner = run(&inner_ref, &inputs);
        // Every output row has an invalid route with NaN/Inf weight -> every BF16 output must be NaN.
        let all_nan = |bytes: &[u8]| {
            bytes.as_chunks::<2>().0.iter().all(|c| {
                let b = u16::from_le_bytes(*c);
                (b & 0x7f80) == 0x7f80 && (b & 0x007f) != 0
            })
        };
        assert!(all_nan(&want_inner[0][0]) && all_nan(&got_inner[0][0]));

        // Composed Stage 6 pipeline (`simplify -> partition_unified`): Form B MoE pattern
        // `Concat([rows, 0])[table_flat] -> Reshape[4, 8, 64] * Reshape(Concat([w, 0])[table_flat])`
        // where `simplify` first rewrites both `Gather(Concat([_, 0]))` into `[32, 64]`/`[32]`
        // `Select(table < 16, Gather, 0)` before `recognize` runs — `recognize` must look through
        // the row-preserving `[32, 64] -> [4, 8, 64]` `Reshape` around `Select` and still emit
        // `rime.gather_row` with exact bit-for-bit parity.
        let form_b_mlir = format!(
            r#""builtin.module"() ({{
          "func.func"() <{{sym_name = "main", function_type = (tensor<16x64xbf16>, tensor<32xi32>, tensor<16xf32>) -> (tensor<4x64xbf16>, tensor<4x8xf32>)}}> ({{
          ^bb0(%rows: tensor<16x64xbf16>, %raw_idx: tensor<32xi32>, %w_src: tensor<16xf32>):
            %c0 = "stablehlo.constant"() <{{value = dense<0> : tensor<32xi32>}}> : () -> tensor<32xi32>
            %c16 = "stablehlo.constant"() <{{value = dense<16> : tensor<32xi32>}}> : () -> tensor<32xi32>
            %table = "stablehlo.clamp"(%c0, %raw_idx, %c16) : (tensor<32xi32>, tensor<32xi32>, tensor<32xi32>) -> tensor<32xi32>
            %z_row = "stablehlo.constant"() <{{value = dense<0.0> : tensor<1x64xbf16>}}> : () -> tensor<1x64xbf16>
            %rows_pad = "stablehlo.concatenate"(%rows, %z_row) <{{dimension = 0 : i64}}> : (tensor<16x64xbf16>, tensor<1x64xbf16>) -> tensor<17x64xbf16>
            %g_flat = "stablehlo.gather"(%rows_pad, %table) <{{
              dimension_numbers = #stablehlo.gather<
                offset_dims = [1],
                collapsed_slice_dims = [0],
                start_index_map = [0],
                index_vector_dim = 1
              >,
              slice_sizes = array<i64: 1, 64>
            }}> : (tensor<17x64xbf16>, tensor<32xi32>) -> tensor<32x64xbf16>
            %g_3d = "stablehlo.reshape"(%g_flat) : (tensor<32x64xbf16>) -> tensor<4x8x64xbf16>
            %gf = "stablehlo.convert"(%g_3d) : (tensor<4x8x64xbf16>) -> tensor<4x8x64xf32>
            %z_w = "stablehlo.constant"() <{{value = dense<0.0> : tensor<1xf32>}}> : () -> tensor<1xf32>
            %w_pad = "stablehlo.concatenate"(%w_src, %z_w) <{{dimension = 0 : i64}}> : (tensor<16xf32>, tensor<1xf32>) -> tensor<17xf32>
            %w_flat = "stablehlo.gather"(%w_pad, %table) <{{
              dimension_numbers = #stablehlo.gather<
                offset_dims = [],
                collapsed_slice_dims = [0],
                start_index_map = [0],
                index_vector_dim = 1
              >,
              slice_sizes = array<i64: 1>
            }}> : (tensor<17xf32>, tensor<32xi32>) -> tensor<32xf32>
            %w_2d = "stablehlo.reshape"(%w_flat) : (tensor<32xf32>) -> tensor<4x8xf32>
            %wb = "stablehlo.broadcast_in_dim"(%w_2d) <{{broadcast_dimensions = array<i64: 0, 1>}}> : (tensor<4x8xf32>) -> tensor<4x8x64xf32>
            %prod = "stablehlo.multiply"(%gf, %wb) : (tensor<4x8x64xf32>, tensor<4x8x64xf32>) -> tensor<4x8x64xf32>
            {}"#,
            reduce_tail("%prod", Some(("%w_2d", "tensor<4x8xf32>")))
        );
        let mut fb_prog = Program::read(form_b_mlir.as_bytes()).expect("read form B mlir");
        crate::simplify::simplify(&mut fb_prog).expect("simplify form B before recognize");
        assert!(
            !fb_prog.bodies[fb_prog.main().body]
                .nodes
                .iter()
                .any(|n| matches!(n.op, super::Op::Concatenate { .. })),
            "simplify must rewrite padded Form B gathers to Select before recognition"
        );
        super::recognize(&mut fb_prog, &B200, false).expect("recognize post-simplify form B");
        assert!(
            fb_prog.bodies[fb_prog.main().body].nodes.iter().any(|n| matches!(
                &n.op,
                super::Op::Composite(c) if c.name == "rime.gather_row"
            )),
            "post-simplify Form B [T*K,D] Select->Reshape[T,K,D] must still recognize rime.gather_row: {:?}",
            fb_prog.bodies[fb_prog.main().body].nodes
        );
        let fb_orig = Program::read(form_b_mlir.as_bytes()).expect("reread form B mlir");
        let fb_c = compile(fb_orig.clone(), &Options::default(), &target).expect("compile form B");
        let fb_ref = compile(fb_orig, &Options::default(), &Target::default()).expect("compile form B ref");
        let w_src_bytes: Vec<u8> = (0..16)
            .flat_map(|i| [0.25f32, 0.5, -0.5, 1.0][i % 4].to_le_bytes())
            .collect();
        let fb_inputs = vec![vec![rows_bytes, idx_bytes, w_src_bytes]];
        assert_eq!(run(&fb_c, &fb_inputs), run(&fb_ref, &fb_inputs));
    }

    /// Stage 6 end-to-end cross-template fusion (`rime.tiled_fused`): plain StableHLO
    /// `Dot(A, W1) -> Convert(bf16) -> Dot(H, W2)` fuses into one `rime.tiled_fused` composite
    /// on Blackwell (`B200`), compiles cleanly, reports exact combined FLOPs, and matches
    /// reference execution bit-for-bit on exact dyadic inputs.
    #[test]
    fn stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity() {
        let mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<128x64xbf16>, tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>}> ({
          ^bb0(%a: tensor<128x64xbf16>, %w1: tensor<64x64xbf16>, %w2: tensor<64x64xbf16>):
            %h_f32 = "stablehlo.dot_general"(%a, %w1) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
            }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
            %h_bf16 = "stablehlo.convert"(%h_f32) : (tensor<128x64xf32>) -> tensor<128x64xbf16>
            %y = "stablehlo.dot_general"(%h_bf16, %w2) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
            }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
            "func.return"(%y) : (tensor<128x64xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let mut prog = Program::read(mlir.as_bytes()).expect("read gemm chain mlir");
        super::recognize(&mut prog, &B200, false).expect("stage6 recognize tiled_fused");
        let main = prog.main().body;
        assert!(
            prog.bodies[main].nodes.iter().any(|n| matches!(
                &n.op,
                super::Op::Composite(c) if c.name == rime_xla::schema::COMPOSITE_TILED_FUSED
            )),
            "Stage 6 must recognize Gemm->Convert->Gemm into rime.tiled_fused: {:?}",
            prog.bodies[main].nodes
        );
        let orig = Program::read(mlir.as_bytes()).expect("reread gemm chain mlir");
        let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let compiled = compile(orig.clone(), &Options::default(), &target).expect("compile tiled_fused");
        let defined = compile(orig, &Options::default(), &Target::default()).expect("compile reference");
        let a_bytes: Vec<u8> = (0..128 * 64).flat_map(|_| 0x3f00u16.to_le_bytes()).collect();
        let w1_bytes: Vec<u8> = (0..64 * 64).flat_map(|_| 0x3e80u16.to_le_bytes()).collect();
        let w2_bytes: Vec<u8> = (0..64 * 64).flat_map(|_| 0x3e00u16.to_le_bytes()).collect();
        let inputs = vec![vec![a_bytes, w1_bytes, w2_bytes]];
        assert_eq!(run(&compiled, &inputs), run(&defined, &inputs));

        // 2. Production Stage 6 BHSD multi-head GQA causal + sliding_window + softcap
        //    `rime.attention -> transpose([0, 2, 1, 3]) -> reshape -> dot_general(W_o)`.
        let att_mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2x4x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<256x64xbf16>) -> tensor<128x64xf32>}> ({
          ^bb0(%q: tensor<2x4x64x64xbf16>, %k: tensor<2x2x64x64xbf16>, %v: tensor<2x2x64x64xbf16>, %wo: tensor<256x64xbf16>):
            %o:2 = "stablehlo.composite"(%q, %k, %v) <{
              composite_attributes = {direction = "forward", layout = "bhsd", mask = "sliding_window", window_size = 32 : i64, scale = 0.125 : f64, softcap = true, softcap_val = 30.0 : f64},
              decomposition = @att_fallback, name = "rime.attention", version = 1 : i32
            }> : (tensor<2x4x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<2x2x64x64xbf16>) -> (tensor<2x4x64x64xbf16>, tensor<2x4x64xf32>)
            %ot = "stablehlo.transpose"(%o#0) <{permutation = array<i64: 0, 2, 1, 3>}> : (tensor<2x4x64x64xbf16>) -> tensor<2x64x4x64xbf16>
            %o2 = "stablehlo.reshape"(%ot) : (tensor<2x64x4x64xbf16>) -> tensor<128x256xbf16>
            %y = "stablehlo.dot_general"(%o2, %wo) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
            }> : (tensor<128x256xbf16>, tensor<256x64xbf16>) -> tensor<128x64xf32>
            "func.return"(%y) : (tensor<128x64xf32>) -> ()
          }) : () -> ()
          "func.func"() <{sym_name = "att_fallback", function_type = (tensor<2x4x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<2x2x64x64xbf16>) -> (tensor<2x4x64x64xbf16>, tensor<2x4x64xf32>), sym_visibility = "private"}> ({
          ^bb0(%q: tensor<2x4x64x64xbf16>, %k: tensor<2x2x64x64xbf16>, %v: tensor<2x2x64x64xbf16>):
            %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<2x4x64xf32>}> : () -> tensor<2x4x64xf32>
            "func.return"(%q, %z) : (tensor<2x4x64x64xbf16>, tensor<2x4x64xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let opt_in = rime_fusion::RewriteOptions { use_cost_gate: false, ..Default::default() };
        let mut att_prog = Program::read(att_mlir.as_bytes()).expect("read production attention+gemm mlir");
        super::recognize_with_options(&mut att_prog, &B200, opt_in.clone())
            .expect("stage6 recognize attention+gemm");
        assert!(
            att_prog.bodies[att_prog.main().body].nodes.iter().any(|n| matches!(
                &n.op,
                super::Op::Composite(c) if c.name == rime_xla::schema::COMPOSITE_TILED_FUSED
            )),
            "Stage 6 must recognize production rime.attention->Gemm into rime.tiled_fused"
        );
        let att_compiled = compile(att_prog, &Options::default(), &target)
            .expect("compile stage6 production attention+gemm");
        let att_launch = att_compiled.steps.iter().find_map(|s| match &s.action {
            crate::compile::Action::Launch(k) if k.name == rime_xla::schema::COMPOSITE_TILED_FUSED => Some(&k.launches[0]),
            _ => None,
        }).expect("compiled attention+gemm must emit rime.tiled_fused launch");
        assert_eq!(att_launch.code.abi.zeroed_ret_indices, vec![0], "multi-head Attention+Gemm must zero Y");

        // 3. Production Stage 6 `schema.rs` `rime.recurrence_chunk_o` (`[q, k, v_new, h_chunks, decay] -> [out, scores, qg]`)
        //    GQA `Hk=2, Hv=4` -> `reshape -> dot_general(W_o)` exporting `(Y, scores, qg)`.
        let rec_mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<1x128x2x64xbf16>, tensor<1x128x2x64xbf16>, tensor<1x128x4x64xbf16>, tensor<1x4x2x64x64xf32>, tensor<1x128x4xf32>, tensor<256x64xbf16>) -> (tensor<128x64xf32>, tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>)}> ({
          ^bb0(%q: tensor<1x128x2x64xbf16>, %k: tensor<1x128x2x64xbf16>, %v: tensor<1x128x4x64xbf16>, %h: tensor<1x4x2x64x64xf32>, %g: tensor<1x128x4xf32>, %wo: tensor<256x64xbf16>):
            %r:3 = "stablehlo.composite"(%q, %k, %v, %h, %g) <{
              composite_attributes = {decay = "per_head", delta_rule = true, score_tape = true, query_tape = true},
              decomposition = @rec_fallback, name = "rime.recurrence_chunk_o", version = 1 : i32
            }> : (tensor<1x128x2x64xbf16>, tensor<1x128x2x64xbf16>, tensor<1x128x4x64xbf16>, tensor<1x4x2x64x64xf32>, tensor<1x128x4xf32>) -> (tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>)
            %o2 = "stablehlo.reshape"(%r#0) : (tensor<1x128x4x64xbf16>) -> tensor<128x256xbf16>
            %y = "stablehlo.dot_general"(%o2, %wo) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
            }> : (tensor<128x256xbf16>, tensor<256x64xbf16>) -> tensor<128x64xf32>
            "func.return"(%y, %r#1, %r#2) : (tensor<128x64xf32>, tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>) -> ()
          }) : () -> ()
          "func.func"() <{sym_name = "rec_fallback", function_type = (tensor<1x128x2x64xbf16>, tensor<1x128x2x64xbf16>, tensor<1x128x4x64xbf16>, tensor<1x4x2x64x64xf32>, tensor<1x128x4xf32>) -> (tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>), sym_visibility = "private"}> ({
          ^bb0(%q: tensor<1x128x2x64xbf16>, %k: tensor<1x128x2x64xbf16>, %v: tensor<1x128x4x64xbf16>, %h: tensor<1x4x2x64x64xf32>, %g: tensor<1x128x4xf32>):
            "func.return"(%v, %v, %v) : (tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>, tensor<1x128x4x64xbf16>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let mut rec_prog = Program::read(rec_mlir.as_bytes()).expect("read production chunk_o+gemm mlir");
        super::recognize_with_options(&mut rec_prog, &B200, opt_in.clone())
            .expect("stage6 recognize chunk_o+gemm");
        assert!(
            rec_prog.bodies[rec_prog.main().body].nodes.iter().any(|n| matches!(
                &n.op,
                super::Op::Composite(c) if c.name == rime_xla::schema::COMPOSITE_TILED_FUSED
            )),
            "Stage 6 must recognize production rime.recurrence_chunk_o->Gemm into rime.tiled_fused"
        );
        let rec_compiled = compile(rec_prog, &Options::default(), &target)
            .expect("compile stage6 production chunk_o+gemm");
        let rec_launch = rec_compiled.steps.iter().find_map(|s| match &s.action {
            crate::compile::Action::Launch(k) if k.name == rime_xla::schema::COMPOSITE_TILED_FUSED => Some(&k.launches[0]),
            _ => None,
        }).expect("compiled chunk_o+gemm must emit rime.tiled_fused launch");
        assert_eq!(rec_launch.code.abi.zeroed_ret_indices, vec![0], "multi-head ChunkO+Gemm must zero Y");

        // 4. Numerical rounding witness: `F16 Dot [(1, 1)] · [(1, 1/512)] -> F32 -> BF16 -> Convert(F16) -> F16 identity GEMM`
        //    fuses into ONE `rime.tiled_fused` launch with an explicit `round bf16` Elementwise stage
        //    and produces exact `1.0f32` (NOT unrounded `1.001953125f32`, which is exact in F16!).
        let round_mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<128x64xf16>, tensor<64x64xf16>, tensor<64x64xf16>) -> tensor<128x64xf32>}> ({
          ^bb0(%a: tensor<128x64xf16>, %w1: tensor<64x64xf16>, %w2: tensor<64x64xf16>):
            %h_f32 = "stablehlo.dot_general"(%a, %w1) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
            }> : (tensor<128x64xf16>, tensor<64x64xf16>) -> tensor<128x64xf32>
            %h_bf16 = "stablehlo.convert"(%h_f32) : (tensor<128x64xf32>) -> tensor<128x64xbf16>
            %h_f16 = "stablehlo.convert"(%h_bf16) : (tensor<128x64xbf16>) -> tensor<128x64xf16>
            %y = "stablehlo.dot_general"(%h_f16, %w2) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
            }> : (tensor<128x64xf16>, tensor<64x64xf16>) -> tensor<128x64xf32>
            "func.return"(%y) : (tensor<128x64xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let round_orig = Program::read(round_mlir.as_bytes()).expect("read round witness mlir");
        let mut round_opt = round_orig.clone();
        let round_read = super::Read::of(&mut round_opt, round_orig.main().body);
        let b200_facts = rime_xla::loops::facts(&B200).expect("B200 facts");
        let round_reps = rime_fusion::tiled_fused::fuse_tiled_regions(
            &round_read.graph,
            &rime_fusion::ir::GraphIndex::build(&round_read.graph),
            b200_facts,
            &opt_in,
            &|_| true,
            &std::collections::HashSet::new(),
        );
        assert_eq!(round_reps.len(), 1, "tiled_fused must recognize F16->BF16->F16 chain: {round_reps:?}");
        let splice = round_read.splice(&mut round_opt, &round_reps[0]).expect("splice tiled_fused round");
        round_opt.bodies[round_read.body].nodes = splice.nodes;
        let round_compiled = compile(round_opt, &Options::default(), &target).expect("compile round witness");
        assert!(
            round_compiled.steps.iter().any(|s| matches!(
                &s.action,
                crate::compile::Action::Launch(k) if k.name == rime_xla::schema::COMPOSITE_TILED_FUSED
            )),
            "F16->BF16->Convert(F16)->F16 chain must compile into rime.tiled_fused with explicit round bf16 hook"
        );
        let round_default = compile(round_orig.clone(), &Options::default(), &target).expect("compile default round");
        let round_ref = compile(round_orig, &Options::default(), &Target::default()).expect("compile round ref");
        let mut a_r = vec![0u16; 128 * 64];
        let mut w1_r = vec![0u16; 64 * 64];
        let mut w2_r = vec![0u16; 64 * 64];
        for row in 0..128 {
            a_r[row * 64] = 0x3c00;     // 1.0 f16
            a_r[row * 64 + 1] = 0x3c00; // 1.0 f16
        }
        for col in 0..64 {
            w1_r[col] = 0x3c00;         // 1.0 f16
            w1_r[64 + col] = 0x1800;    // 1/512 = 2^-9 f16 (exp=15-9=6 -> 6<<10 = 0x1800)
            w2_r[col * 64 + col] = 0x3c00; // identity f16
        }
        let r_in = vec![vec![
            a_r.iter().flat_map(|v| v.to_le_bytes()).collect(),
            w1_r.iter().flat_map(|v| v.to_le_bytes()).collect(),
            w2_r.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ]];
        let got_r = run(&round_compiled, &r_in);
        let got_def = run(&round_default, &r_in);
        let want_r = run(&round_ref, &r_in);
        assert_eq!(got_r, want_r, "fused F16->BF16->F16 Convert chain must preserve exact BF16 rounding (1.0, not 1.001953125)");
        assert_eq!(got_def, want_r, "default Stage 6 path must also preserve exact BF16 rounding");
        let first_f32 = f32::from_le_bytes(got_r[0][0][0..4].try_into().unwrap());
        assert_eq!(first_f32, 1.0f32);

        // 5. Real standalone-vs-fused numerical witness for `Recurrence(ChunkO) -> Gemm`:
        //    `T = 128, NC = 2` (`C = 64`), `V = 0, H[0] = 0, H[1] = I, Q = I, W_o = I`:
        //    tokens `0..64` must read `H[0] = 0` (`Y = 0`) and tokens `64..128` must read
        //    `H[1] = I` (`Y = 1`), matching standalone `rime.recurrence_chunk_o + Gemm` bit-for-bit.
        let co_mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x1x2x64x64xf32>, tensor<64x64xbf16>) -> tensor<128x64xf32>}> ({
          ^bb0(%q: tensor<1x128x1x64xbf16>, %k: tensor<1x128x1x64xbf16>, %v: tensor<1x128x1x64xbf16>, %h: tensor<1x1x2x64x64xf32>, %wo: tensor<64x64xbf16>):
            %o = "stablehlo.composite"(%q, %k, %v, %h) <{
              composite_attributes = {decay = "none", delta_rule = false},
              decomposition = @rec_fb, name = "rime.recurrence_chunk_o", version = 1 : i32
            }> : (tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x1x2x64x64xf32>) -> tensor<1x128x1x64xbf16>
            %o2 = "stablehlo.reshape"(%o) : (tensor<1x128x1x64xbf16>) -> tensor<128x64xbf16>
            %y = "stablehlo.dot_general"(%o2, %wo) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
            }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
            "func.return"(%y) : (tensor<128x64xf32>) -> ()
          }) : () -> ()
          "func.func"() <{sym_name = "rec_fb", function_type = (tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x1x2x64x64xf32>) -> tensor<1x128x1x64xbf16>, sym_visibility = "private"}> ({
          ^bb0(%q: tensor<1x128x1x64xbf16>, %k: tensor<1x128x1x64xbf16>, %v: tensor<1x128x1x64xbf16>, %h: tensor<1x1x2x64x64xf32>):
            "func.return"(%v) : (tensor<1x128x1x64xbf16>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let mut co_opt_prog = Program::read(co_mlir.as_bytes()).unwrap();
        super::recognize_with_options(&mut co_opt_prog, &B200, opt_in)
            .expect("recognize opt-in ChunkO+Gemm");
        let co_fused = compile(co_opt_prog, &Options::default(), &target)
            .expect("compile fused ChunkO+Gemm");
        assert!(co_fused.steps.iter().any(|s| matches!(
            &s.action,
            crate::compile::Action::Launch(k) if k.name == rime_xla::schema::COMPOSITE_TILED_FUSED
        )));
        // Standalone reference: protect the `dot_general` with `rime_no_fusion` so
        // `rime.recurrence_chunk_o` and `rime.gemm` compile as separate launches, and compare
        // both explicit opt-in fused and default `Options::default()` against standalone bit-for-bit.
        let mut co_standalone_prog = Program::read(co_mlir.as_bytes()).unwrap();
        let co_main = co_standalone_prog.main().body;
        for n in &co_standalone_prog.bodies[co_main].nodes {
            if matches!(n.op, super::Op::Dot(_)) {
                co_standalone_prog.no_fusion.insert(n.results[0]);
            }
        }
        let co_standalone = compile(co_standalone_prog, &Options::default(), &target)
            .expect("compile standalone ChunkO + Gemm");
        assert!(!co_standalone.steps.iter().any(|s| matches!(
            &s.action,
            crate::compile::Action::Launch(k) if k.name == rime_xla::schema::COMPOSITE_TILED_FUSED
        )));
        let co_default = compile(Program::read(co_mlir.as_bytes()).unwrap(), &Options::default(), &target)
            .expect("compile default ChunkO + Gemm");
        let q_bytes: Vec<u8> = (0..128 * 64).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
        let z_bf16 = vec![0u8; 128 * 64 * 2];
        let mut h_vals = vec![0.0f32; 2 * 64 * 64];
        for i in 0..64 {
            h_vals[64 * 64 + i * 64 + i] = 1.0; // H[0] = 0, H[1] = I
        }
        let h_bytes: Vec<u8> = h_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut wo_vals = vec![0u16; 64 * 64];
        for i in 0..64 {
            wo_vals[i * 64 + i] = 0x3f80; // W_o = I
        }
        let wo_bytes: Vec<u8> = wo_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let co_in = vec![vec![q_bytes, z_bf16.clone(), z_bf16, h_bytes, wo_bytes]];
        let co_got = run(&co_fused, &co_in);
        let co_def = run(&co_default, &co_in);
        let co_want = run(&co_standalone, &co_in);
        assert_eq!(co_got, co_want, "fused ChunkO->Gemm must match standalone ChunkO + Gemm bit-for-bit");
        assert_eq!(co_def, co_want, "default ChunkO->Gemm must match standalone ChunkO + Gemm bit-for-bit");
        let y_f32: Vec<f32> = co_got[0][0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert!(y_f32[..64 * 64].iter().all(|&v| v == 0.0), "chunk 0 (tokens 0..64) must read H[0]=0");
        assert!(y_f32[64 * 64..].iter().all(|&v| v == 1.0), "chunk 1 (tokens 64..128) must read H[1]=I");
    }
}
