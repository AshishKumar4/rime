//! Whole-DAG SSA liveness extraction, ONE shared canonical backward-input materialization order,
//! compact dense-slot rematerialization-problem lowering, and `O(V log V)` sweep-line concrete
//! schedule replay (`rime_algebra::remat::liveness`).

use std::collections::{BTreeMap, BTreeSet};

use super::live::{Interval, live_profile};
use super::{LiveSpan, RematError, RematProblem, RematUnit, evaluate_peak, validate_problem};

/// One topological op in a forward-backward DAG for exact tensor liveness extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DagOp {
    pub inputs: Vec<u32>,
    pub outputs: Vec<u32>,
    pub is_backward: bool,
}

/// Exact live interval derived for one tensor in a [`DagOp`] schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorLifetime {
    pub tensor: u32,
    pub bytes: u64,
    pub start: u32,
    pub end: u32,
    /// Exclusive end of forward uses (`start < forward_end <= end`).
    pub forward_end: u32,
    /// Exact raw step of the earliest backward op reading this tensor (`None` if never read by
    /// backward). Never clamped to `end` on non-residual tensors.
    pub first_backward_use: Option<u32>,
    pub is_entry_input: bool,
    pub is_residual: bool,
    pub is_pinned_output: bool,
}

/// Whole-DAG tensor liveness summary and exact peak live bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DagLiveness {
    pub lifetimes: Vec<TensorLifetime>,
    pub peak_bytes: u64,
    pub peak_step: u32,
}

pub(crate) struct AnalyzedDag {
    pub(crate) liveness: DagLiveness,
    pub(crate) def_op: Vec<Option<usize>>,
    pub(crate) next_read: Vec<Option<usize>>,
}

pub(crate) fn analyze_dag(
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
) -> Result<AnalyzedDag, RematError> {
    let num_tensors = tensor_bytes.len();
    let num_ops = ops.len();
    let mut def_step: Vec<Option<usize>> = vec![None; num_tensors];
    let mut def_is_backward: Vec<bool> = vec![false; num_tensors];
    let mut last_use: Vec<Option<usize>> = vec![None; num_tensors];
    let mut last_fwd_use: Vec<Option<usize>> = vec![None; num_tensors];
    let mut first_bwd_use: Vec<Option<usize>> = vec![None; num_tensors];

    for (step, op) in ops.iter().enumerate() {
        for &inp in &op.inputs {
            let tid = inp as usize;
            if tid >= num_tensors {
                return Err(RematError::InvalidInput(format!(
                    "op {step} reads tensor {inp} outside 0..{num_tensors}"
                )));
            }
            last_use[tid] = Some(last_use[tid].map_or(step, |prev| prev.max(step)));
            if op.is_backward {
                first_bwd_use[tid] = Some(first_bwd_use[tid].map_or(step, |prev| prev.min(step)));
            } else {
                last_fwd_use[tid] = Some(last_fwd_use[tid].map_or(step, |prev| prev.max(step)));
            }
        }
        for &out in &op.outputs {
            let tid = out as usize;
            if tid >= num_tensors {
                return Err(RematError::InvalidInput(format!(
                    "op {step} defines tensor {out} outside 0..{num_tensors}"
                )));
            }
            if def_step[tid].is_some() {
                return Err(RematError::InvalidInput(format!(
                    "tensor {out} defined multiple times (SSA violation at op {step})"
                )));
            }
            if last_use[tid].is_some() {
                return Err(RematError::InvalidInput(format!(
                    "tensor {out} used before definition at op {step}"
                )));
            }
            def_step[tid] = Some(step);
            def_is_backward[tid] = op.is_backward;
        }
    }

    let mut pinned = vec![false; num_tensors];
    for &p in pinned_outputs {
        let tid = p as usize;
        if tid >= num_tensors {
            return Err(RematError::InvalidInput(format!(
                "pinned output tensor {p} outside 0..{num_tensors}"
            )));
        }
        pinned[tid] = true;
    }

    let mut lifetimes = Vec::new();
    let mut spans = Vec::new();
    let schedule_end = num_ops.max(1) as u32;

    for tid in 0..num_tensors {
        let is_entry = def_step[tid].is_none();
        if is_entry && last_use[tid].is_none() && !pinned[tid] {
            continue;
        }
        let start = def_step[tid].unwrap_or(0) as u32;
        let end = if pinned[tid] {
            schedule_end
        } else {
            let last_active = last_use[tid].map_or(start as usize, |u| u.max(start as usize));
            (last_active + 1) as u32
        };
        let is_residual = !is_entry
            && !def_is_backward[tid]
            && !pinned[tid]
            && first_bwd_use[tid].is_some();
        let forward_end = if is_residual {
            (last_fwd_use[tid].unwrap_or(start as usize) + 1) as u32
        } else {
            end
        };
        let first_backward_use = first_bwd_use[tid].map(|u| u as u32);
        lifetimes.push(TensorLifetime {
            tensor: tid as u32,
            bytes: tensor_bytes[tid],
            start,
            end,
            forward_end,
            first_backward_use,
            is_entry_input: is_entry,
            is_residual,
            is_pinned_output: pinned[tid],
        });
        spans.push(LiveSpan {
            storage_group: tid as u32,
            start,
            end,
            bytes: tensor_bytes[tid],
            remat_unit: None,
            forward_end: end,
            recompute_start: end,
            stack_group: None,
            is_stack_fill: false,
        });
    }

    let profile = RematProblem {
        spans,
        units: Vec::new(),
        dependencies: Vec::new(),
        memory_budget_bytes: u64::MAX,
    };
    let eval = evaluate_peak(&profile, &[])?;
    let mut next_read = vec![None; num_tensors];
    for (step, op) in ops.iter().enumerate().rev() {
        if op.is_backward {
            for &input in &op.inputs {
                let tid = input as usize;
                if last_fwd_use[tid].is_none_or(|last| last < step) {
                    next_read[tid] = Some(step);
                }
            }
        }
    }
    Ok(AnalyzedDag {
        liveness: DagLiveness {
            lifetimes,
            peak_bytes: eval.peak_bytes,
            peak_step: eval.peak_time,
        },
        def_op: def_step,
        next_read,
    })
}

/// Computes exact tensor lifetimes, forward-to-backward residuals (with both `forward_end` and
/// raw `first_backward_use`), and schedule peak memory for an ordered topological sequence of SSA
/// [`DagOp`]s.
pub fn compute_dag_liveness(
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
) -> Result<DagLiveness, RematError> {
    Ok(analyze_dag(ops, tensor_bytes, pinned_outputs)?.liveness)
}

/// ONE canonical post-order DFS collecting producer ops to materialize before a backward op, in
/// `ops[b].inputs` order — shared identically by BOTH `build_dag_remat_problem_analyzed` AND
/// `replay_dag_remat_peak_analyzed`.
///
/// Only outputs belonging to `missing` are marked materialized (kept siblings outside `missing`
/// keep their existing forward storage intact).
fn collect_canonical_remat_ops(
    tid: u32,
    ops: &[DagOp],
    def_op: &[Option<usize>],
    missing: &BTreeSet<u32>,
    materialized: &mut BTreeSet<u32>,
    out_prod_ops: &mut Vec<ReplayOccurrence>,
) -> Result<(), RematError> {
    if !missing.contains(&tid) || materialized.contains(&tid) {
        return Ok(());
    }
    let Some(op_idx) = def_op[tid as usize] else {
        return Err(RematError::InvalidInput(format!(
            "cannot rematerialize entry tensor {tid} without producer op"
        )));
    };
    for &inp in &ops[op_idx].inputs {
        collect_canonical_remat_ops(inp, ops, def_op, missing, materialized, out_prod_ops)?;
    }
    if materialized.contains(&tid) {
        return Ok(());
    }
    let outputs = ops[op_idx].outputs.iter().map(|&out| {
        let restored = missing.contains(&out) && materialized.insert(out);
        (out, restored)
    }).collect();
    out_prod_ops.push(ReplayOccurrence { producer: op_idx, outputs });
    Ok(())
}

/// One execution, including dead sibling outputs. A later execution
/// of the same op can restore a different subset of its results.
#[derive(Clone)]
struct ReplayOccurrence {
    producer: usize,
    outputs: Vec<(u32, bool)>,
}

#[derive(Default, Clone)]
struct ReplayStep {
    producers: Vec<ReplayOccurrence>,
    release: Vec<u32>,
}

/// Releases happen after the last forward read, including when backward reads
/// are interleaved. A producer regenerates exactly its currently absent outputs.
fn replay_steps(
    analyzed: &AnalyzedDag,
    ops: &[DagOp],
    dropped: &BTreeSet<u32>,
) -> Result<Vec<ReplayStep>, RematError> {
    let mut events = vec![ReplayStep::default(); ops.len()];
    for lt in &analyzed.liveness.lifetimes {
        if dropped.contains(&lt.tensor) {
            events[lt.forward_end as usize - 1].release.push(lt.tensor);
        }
    }
    let mut missing = BTreeSet::new();
    for (op, event) in ops.iter().zip(&mut events) {
        if op.is_backward && !missing.is_empty() {
            let mut restored = BTreeSet::new();
            for &inp in &op.inputs {
                collect_canonical_remat_ops(
                    inp, ops, &analyzed.def_op, &missing, &mut restored, &mut event.producers,
                )?;
            }
            for out in restored {
                missing.remove(&out);
            }
        }
        missing.extend(event.release.iter().copied());
    }
    Ok(events)
}

pub(crate) fn build_dag_remat_problem_analyzed(
    analyzed: &AnalyzedDag,
    ops: &[DagOp],
    remat_tensor_costs: &[(u32, f64, Option<u64>)],
    memory_budget_bytes: u64,
) -> Result<(RematProblem, Vec<u32>), RematError> {
    let liveness = &analyzed.liveness;
    let lifetime_by_tensor: BTreeMap<u32, &TensorLifetime> =
        liveness.lifetimes.iter().map(|lt| (lt.tensor, lt)).collect();
    let droppable_set: BTreeSet<u32> = remat_tensor_costs.iter().map(|&(tid, _, _)| tid).collect();

    // Validate all remat tensor targets before building canonical slots.
    for &(tid, _, _) in remat_tensor_costs {
        let Some(&lt) = lifetime_by_tensor.get(&tid) else {
            return Err(RematError::InvalidInput(format!(
                "remat tensor {tid} not present in DAG liveness"
            )));
        };
        if !lt.is_residual {
            return Err(RematError::InvalidInput(format!(
                "tensor {tid} is not a rematerializable forward residual (pinned or non-forward)"
            )));
        }
    }

    // Output releases are unique, producer executions are not.
    // The same occurrence supplies all siblings it actually restores.
    let mut restored_at = vec![None; analyzed.def_op.len()];
    let mut op_slot = Vec::with_capacity(ops.len());
    let mut next_slot = 0u32;
    let advance = |slot: u32| slot.checked_add(1).ok_or_else(|| {
        RematError::InvalidInput("dense DAG event timeline exceeds u32::MAX".into())
    });
    for event in replay_steps(analyzed, ops, &droppable_set)? {
        for occurrence in event.producers {
            for (output, restored) in occurrence.outputs {
                if restored { restored_at[output as usize] = Some(next_slot); }
            }
            next_slot = advance(next_slot)?;
        }
        op_slot.push(next_slot);
        next_slot = advance(next_slot)?;
    }
    let sched_end_slot = next_slot.max(1);

    let slot_start = |lt: &TensorLifetime| -> u32 {
        if lt.is_entry_input {
            0
        } else {
            op_slot[lt.start as usize]
        }
    };
    let slot_end = |lt: &TensorLifetime| -> u32 {
        if lt.is_pinned_output {
            sched_end_slot
        } else {
            op_slot[(lt.end as usize).saturating_sub(1)] + 1
        }
    };
    let slot_fwd_end = |lt: &TensorLifetime| -> u32 {
        if lt.is_residual {
            (op_slot[(lt.forward_end as usize).saturating_sub(1)] + 1)
                .max(slot_start(lt) + 1)
                .min(slot_end(lt))
        } else {
            slot_end(lt)
        }
    };
    let slot_rec_start = |tid: u32, lt: &TensorLifetime| {
        restored_at[tid as usize].map_or(slot_end(lt), |slot| slot.min(slot_end(lt)))
    };

    let mut tensor_to_unit: BTreeMap<u32, u32> = BTreeMap::new();
    let mut units: Vec<RematUnit> = Vec::new();
    let mut unit_tensors: Vec<u32> = Vec::new();
    // The live regenerated result of an earlier replay can overlap
    // its ephemeral duplicate from a later one. Alias only identical
    // (execution, output) pairs. None denotes the execution's scratch.
    let mut allocations = BTreeMap::new();
    let mut remat_sg_of = |slot: u32, output: Option<u32>| -> Result<u32, RematError> {
        let id = analyzed.def_op.len() + allocations.len();
        let ordinal = *allocations.entry((slot, output)).or_insert(id);
        u32::try_from(ordinal).map_err(|_| RematError::InvalidInput("DAG replay storage id exceeds u32::MAX".into()))
    };
    let scratch_by_output: BTreeMap<_, _> = remat_tensor_costs.iter()
        .filter_map(|&(tid, _, scratch)| scratch.map(|bytes| (tid, bytes))).collect();
    let is_multi_output_producer = |tid: u32| -> bool {
        analyzed.def_op[tid as usize].is_some_and(|op_idx| ops[op_idx].outputs.len() > 1)
    };

    for &(tid, cost, scratch_opt) in remat_tensor_costs {
        let lt = lifetime_by_tensor[&tid];
        let rec_start = slot_rec_start(tid, lt);
        let s_end = slot_end(lt);
        let rec_phase_end = rec_start.saturating_add(1).min(s_end);
        let mut required_when_dropped = Vec::new();
        let mut recompute_scratch = None;
        if rec_start < s_end && let Some(op_idx) = analyzed.def_op[tid as usize] {
            if is_multi_output_producer(tid) {
                let mut scratch = 0u64;
                for &output in &ops[op_idx].outputs {
                    let bytes = lifetime_by_tensor[&output].bytes;
                    let stop = if output == tid { s_end } else { rec_phase_end };
                    if bytes > 0 {
                        required_when_dropped.push((remat_sg_of(rec_start, Some(output))?, rec_start, stop, bytes));
                    }
                    if let Some(&extra) = scratch_by_output.get(&output) {
                        scratch = scratch.checked_add(extra).ok_or_else(|| {
                            RematError::InvalidInput("DAG replay scratch exceeds u64::MAX".into())
                        })?;
                    }
                }
                if scratch != 0 {
                    required_when_dropped.push((remat_sg_of(rec_start, None)?, rec_start, rec_phase_end, scratch));
                }
            } else if let Some(bytes) = scratch_opt.filter(|&b| b > 0) {
                recompute_scratch = Some((rec_start, rec_phase_end, bytes));
            }
        }

        let mut visited_ancestors: BTreeSet<u32> = BTreeSet::new();
        let mut stack: Vec<u32> = Vec::new();
        if rec_start < s_end && let Some(op_idx) = analyzed.def_op[tid as usize] {
            for &inp in &ops[op_idx].inputs {
                stack.push(inp);
            }
        }
        while let Some(anc) = stack.pop() {
            if !visited_ancestors.insert(anc) {
                continue;
            }
            let Some(&anc_lt) = lifetime_by_tensor.get(&anc) else {
                continue;
            };
            let anc_end = slot_end(anc_lt);
            if let Some(anc_rec_start) = restored_at[anc as usize]
                && anc_rec_start <= rec_start
            {
                let keep_until = anc_end.max(rec_phase_end);
                if anc_rec_start < keep_until && anc_lt.bytes > 0 {
                    let anc_sg = if is_multi_output_producer(anc) {
                        remat_sg_of(anc_rec_start, Some(anc))?
                    } else {
                        anc
                    };
                    required_when_dropped.push((anc_sg, anc_rec_start, keep_until, anc_lt.bytes));
                }
                if let Some(op_idx) = analyzed.def_op[anc as usize] {
                    for &inp in &ops[op_idx].inputs {
                        stack.push(inp);
                    }
                }
            } else if anc_end < rec_phase_end && anc_lt.bytes > 0 {
                required_when_dropped.push((anc, anc_end, rec_phase_end, anc_lt.bytes));
            }
        }

        let u = units.len() as u32;
        if tensor_to_unit.insert(tid, u).is_some() {
            return Err(RematError::InvalidInput(format!(
                "duplicate remat cost entry for tensor {tid}"
            )));
        }
        units.push(RematUnit {
            recompute_cost: cost,
            recompute_scratch,
            required_when_dropped,
        });
        unit_tensors.push(tid);
    }

    let mut spans = Vec::with_capacity(liveness.lifetimes.len());
    for lt in &liveness.lifetimes {
        let remat_unit = tensor_to_unit.get(&lt.tensor).copied();
        let s_start = slot_start(lt);
        let s_end = slot_end(lt);
        let s_fwd_end = slot_fwd_end(lt);
        // For multi-output producers, the regenerated output lives in its distinct replay allocation via
        // `required_when_dropped`, so the forward storage group `sg = tid` ends at `s_fwd_end`
        // when dropped (`recompute_start = s_end`).
        let s_rec_start = if remat_unit.is_some() && !is_multi_output_producer(lt.tensor) {
            slot_rec_start(lt.tensor, lt)
        } else {
            s_end
        };
        spans.push(LiveSpan {
            storage_group: lt.tensor,
            start: s_start,
            end: s_end,
            bytes: lt.bytes,
            remat_unit,
            forward_end: s_fwd_end,
            recompute_start: s_rec_start,
            stack_group: None,
            is_stack_fill: false,
        });
    }

    let problem = RematProblem {
        spans,
        units,
        dependencies: Vec::new(),
        memory_budget_bytes,
    };
    validate_problem(&problem)?;
    Ok((problem, unit_tensors))
}

/// Internal lowering of an SSA [`DagOp`] schedule and per-tensor rematerialization cost table
/// into a compact dense-slot [`RematProblem`] (exact for separable DAGs; coupled/non-separable
/// DAGs are solved directly with assignment-aware replay inside [`super::plan_dag_remat`]).
#[cfg(test)]
pub(crate) fn build_dag_remat_problem(
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
    remat_tensor_costs: &[(u32, f64, Option<u64>)],
    memory_budget_bytes: u64,
) -> Result<(RematProblem, Vec<u32>), RematError> {
    let analyzed = analyze_dag(ops, tensor_bytes, pinned_outputs)?;
    build_dag_remat_problem_analyzed(&analyzed, ops, remat_tensor_costs, memory_budget_bytes)
}

pub(crate) fn dag_is_non_separable(
    ops: &[DagOp],
    def_op: &[Option<usize>],
    droppable: &BTreeSet<u32>,
) -> bool {
    let mut prod_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &tid in droppable {
        let Some(op_idx) = def_op[tid as usize] else {
            continue;
        };
        *prod_counts.entry(op_idx).or_insert(0) += 1;
        if prod_counts[&op_idx] > 1 {
            return true;
        }
        if ops[op_idx].inputs.iter().any(|inp| droppable.contains(inp)) {
            return true;
        }
    }
    false
}

/// Exact `O(V log V)` sweep-line concrete expanded-schedule replay returning
/// `(peak_bytes, peak_orig_step)`.
///
/// Uses [`collect_canonical_remat_ops`] for producer execution order and preserves every KEPT
/// sibling's forward storage (`cur_val[out]` is populated on remat ONLY when `out` was actually
/// freed/dropped; kept siblings emit an ephemeral 1-step dead output while keeping their original
/// forward value live through backward uses).
pub(crate) fn replay_dag_remat_peak_analyzed(
    analyzed: &AnalyzedDag,
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
    dropped_tensors: &BTreeSet<u32>,
    scratch_bytes: &BTreeMap<u32, u64>,
) -> Result<(u64, u32), RematError> {
    let by_tid: BTreeMap<u32, &TensorLifetime> = analyzed
        .liveness
        .lifetimes
        .iter()
        .map(|lt| (lt.tensor, lt))
        .collect();
    for &tid in dropped_tensors {
        let Some(&lt) = by_tid.get(&tid) else {
            return Err(RematError::InvalidInput(format!(
                "dropped tensor {tid} not in DAG"
            )));
        };
        if !lt.is_residual {
            return Err(RematError::InvalidInput(format!(
                "cannot drop non-residual or pinned tensor {tid}"
            )));
        }
    }

    struct ExpandedOp {
        orig_step: u32,
        inputs: Vec<usize>,
        outputs: Vec<usize>,
        scratch: u64,
    }
    let mut val_bytes: Vec<u64> = Vec::new();
    let mut val_pinned: Vec<bool> = Vec::new();
    let pinned_set: BTreeSet<u32> = pinned_outputs.iter().copied().collect();

    let mut cur_val: Vec<Option<usize>> = vec![None; tensor_bytes.len()];
    let mut val_def_step: Vec<usize> = Vec::new();
    let mut expanded: Vec<ExpandedOp> = Vec::with_capacity(ops.len() + dropped_tensors.len());

    for lt in &analyzed.liveness.lifetimes {
        if lt.is_entry_input {
            let vid = val_bytes.len();
            val_bytes.push(lt.bytes);
            val_pinned.push(pinned_set.contains(&lt.tensor));
            val_def_step.push(0);
            cur_val[lt.tensor as usize] = Some(vid);
        }
    }

    let events = replay_steps(analyzed, ops, dropped_tensors)?;
    for (orig_step, (op, event)) in ops.iter().zip(events).enumerate() {
        let orig_u32 = orig_step as u32;
        for ReplayOccurrence { producer: prod_idx, outputs } in event.producers {
            let prod = &ops[prod_idx];
            let step_idx = expanded.len();
            let mut inp_vids = Vec::with_capacity(prod.inputs.len());
            for &inp in &prod.inputs {
                let vid = cur_val[inp as usize].ok_or_else(|| {
                    RematError::InvalidInput(format!(
                        "tensor {inp} unavailable during rematerialization of op {prod_idx}"
                    ))
                })?;
                inp_vids.push(vid);
            }
            let mut out_vids = Vec::with_capacity(prod.outputs.len());
            let mut op_scratch: u64 = 0;
            for (out, restored) in outputs {
                let vid = val_bytes.len();
                val_bytes.push(tensor_bytes[out as usize]);
                val_pinned.push(false);
                val_def_step.push(step_idx);
                // Only bind recomputed outputs for tensors that were actually dropped/freed;
                // kept siblings retain their original forward storage intact.
                if restored {
                    cur_val[out as usize] = Some(vid);
                }
                out_vids.push(vid);
                if let Some(&sb) = scratch_bytes.get(&out) {
                    op_scratch = op_scratch.checked_add(sb)
                        .ok_or_else(|| RematError::InvalidInput("DAG replay scratch exceeds u64::MAX".into()))?;
                }
            }
            expanded.push(ExpandedOp {
                orig_step: orig_u32,
                inputs: inp_vids,
                outputs: out_vids,
                scratch: op_scratch,
            });
        }

        let step_idx = expanded.len();
        let mut inp_vids = Vec::with_capacity(op.inputs.len());
        for &inp in &op.inputs {
            let vid = cur_val[inp as usize].ok_or_else(|| {
                RematError::InvalidInput(format!(
                    "tensor {inp} unavailable at original op {orig_step}"
                ))
            })?;
            inp_vids.push(vid);
        }
        let mut out_vids = Vec::with_capacity(op.outputs.len());
        for &out in &op.outputs {
            let vid = val_bytes.len();
            val_bytes.push(tensor_bytes[out as usize]);
            val_pinned.push(pinned_set.contains(&out));
            val_def_step.push(step_idx);
            cur_val[out as usize] = Some(vid);
            out_vids.push(vid);
        }
        expanded.push(ExpandedOp {
            orig_step: orig_u32,
            inputs: inp_vids,
            outputs: out_vids,
            scratch: 0,
        });

        for dt in event.release {
            cur_val[dt as usize] = None;
        }
    }

    let n_steps = expanded.len().max(1);
    let mut val_last_use = val_def_step.clone();
    for (step, op) in expanded.iter().enumerate() {
        for &v in &op.inputs {
            val_last_use[v] = val_last_use[v].max(step);
        }
        for &v in &op.outputs {
            val_last_use[v] = val_last_use[v].max(step);
        }
    }

    // Each value and each op's scratch in memory of its own.
    let mut slots: Vec<Vec<Interval>> = Vec::with_capacity(val_bytes.len());
    let mut hold = |start: usize, end: usize, bytes: u64| {
        if bytes > 0 {
            slots.push(vec![Interval {
                start: start as u64,
                end: end as u64,
                bytes,
            }]);
        }
    };
    for (v, &bytes) in val_bytes.iter().enumerate() {
        let end = if val_pinned[v] {
            n_steps
        } else {
            val_last_use[v] + 1
        };
        hold(val_def_step[v], end, bytes);
    }
    for (step, op) in expanded.iter().enumerate() {
        hold(step, step + 1, op.scratch);
    }
    let profile = live_profile(&slots, None);
    let peak_bytes = u64::try_from(profile.peak_bytes).map_err(|_| {
        RematError::InvalidInput("rematerialized schedule holds more than u64::MAX bytes".into())
    })?;
    let peak_orig_step = expanded
        .get(profile.peak_time as usize)
        .map_or(0, |op| op.orig_step);
    Ok((peak_bytes, peak_orig_step))
}

/// Independently materializes the concrete rematerialized op schedule and computes its exact peak
/// live bytes in `O(V log V)` time.
pub fn replay_dag_remat_peak(
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
    dropped_tensors: &BTreeSet<u32>,
    scratch_bytes: &BTreeMap<u32, u64>,
) -> Result<u64, RematError> {
    let analyzed = analyze_dag(ops, tensor_bytes, pinned_outputs)?;
    Ok(replay_dag_remat_peak_analyzed(
        &analyzed,
        ops,
        tensor_bytes,
        pinned_outputs,
        dropped_tensors,
        scratch_bytes,
    )?
    .0)
}
