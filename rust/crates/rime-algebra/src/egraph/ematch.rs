//! Semi-naive differential e-matching and Search/Apply saturation engine (`egraph/ematch.rs`).
//!
//! Enforces strict Search/Apply separation:
//! - Search is 100% read-only over `&NativeEGraph`; any newly constructed intermediate vector
//!   produced by a premise `vec-remove` or `vec-of` is held in `MatchBuffer` via `TEMP_VEC_TAG`
//!   and interned only when the Apply phase commits the match.
//! - Multi-atom joins execute exact once-per-match differential sub-plans (`OldOnly` < `delta` <
//!   `All`) using `O(log n + |delta|)` `epoch_log` delta scans and compiled `PrefixIndex` probes.
//! - Apply records concrete-term proof edges (`UnionReason::Rule`) and fact provenance
//!   (`FactWitness::RuleDerived`) before running congruence closure `rebuild()`.

use crate::egraph::compile::{
    BuildExpr, CompiledAction, CompiledRule, CompiledRuleset, ConstLit, EpochFilter, PlanStep,
    PrimStep, Slot, TableRef,
};
use crate::egraph::{
    FACT_WITNESS_TAG, FactWitness, MAX_ARITY, NativeEGraph, TableRow, TupleKey, UnionReason, Val,
};
use crate::schema::{PrimId, Sort};

/// High-bit tag identifying a temporary un-interned vector stored in `MatchBuffer` during Search.
const TEMP_VEC_TAG: u64 = 1u64 << 63;

/// One buffered rule match collected during the read-only Search phase (Search/Apply barrier).
#[derive(Debug, Clone)]
pub struct PendingMatch {
    pub rule_idx: usize,
    pub env_start: usize,
    pub env_len: u16,
    /// Concrete `ENodeId` (for Ctor atoms) or `FactWitnessId` (for Func/Rel atoms), indexed by `witness_slot`.
    pub witness_start: usize,
    pub witness_len: u16,
}

/// Reusable scratch buffer across Search/Apply iterations.
#[derive(Debug, Default)]
pub struct MatchBuffer {
    pub matches: Vec<PendingMatch>,
    pub env_pool: Vec<Val>,
    pub witness_pool: Vec<u32>,
    /// Temporary `I64Vec` values created during read-only Search (`TEMP_VEC_TAG | idx`).
    pub temp_i64_vecs: Vec<Vec<i64>>,
    /// Temporary `TermVec` values created during read-only Search (`TEMP_VEC_TAG | idx`).
    pub temp_term_vecs: Vec<Vec<u32>>,
    /// Reusable per-rule search scratch avoiding per-rule heap allocations.
    scratch_env: Vec<Val>,
    scratch_witnesses: Vec<u32>,
}

impl MatchBuffer {
    pub fn clear(&mut self) {
        self.matches.clear();
        self.env_pool.clear();
        self.witness_pool.clear();
        self.temp_i64_vecs.clear();
        self.temp_term_vecs.clear();
    }
}

/// Saturation outcome matching limit and fixpoint reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RulesetRunResult {
    pub iterations: usize,
    pub rules_fired: usize,
    pub hit_limit: bool,
    pub changed: bool,
}

/// Runs one compiled ruleset until fixpoint, `max_iters`, or `row_limit` (`total_rows() > row_limit`),
/// maintaining this ruleset's independent `cursor_epoch`.
pub fn saturate_ruleset(
    egraph: &mut NativeEGraph,
    ruleset: &CompiledRuleset,
    cursor_epoch: &mut u32,
    max_iters: usize,
    row_limit: usize,
    buf: &mut MatchBuffer,
) -> RulesetRunResult {
    for &(table, mask) in &ruleset.required_indices {
        egraph.ensure_table_prefix_index(table, mask);
    }

    let mut total_iters = 0usize;
    let mut total_fired = 0usize;
    let mut ever_changed = false;

    while total_iters < max_iters {
        if egraph.total_rows() > row_limit {
            return RulesetRunResult {
                iterations: total_iters,
                rules_fired: total_fired,
                hit_limit: true,
                changed: ever_changed,
            };
        }

        let search_epoch = egraph.epoch;
        let cur = *cursor_epoch;
        buf.clear();

        // 1. Read-only Search phase.
        for (rule_idx, rule) in ruleset.rules.iter().enumerate() {
            if rule.unsatisfiable {
                continue;
            }
            search_rule(egraph, rule_idx, rule, cur, buf);
        }
        *cursor_epoch = search_epoch;

        if buf.matches.is_empty() {
            break;
        }

        total_iters += 1;
        total_fired += buf.matches.len();

        // 2. Apply phase at next epoch.
        egraph.epoch += 1;
        let mut iter_changed = false;
        let mut resolved_env: Vec<Val> = Vec::new();
        for m in &buf.matches {
            let rule = &ruleset.rules[m.rule_idx];
            let raw_env = &buf.env_pool[m.env_start..m.env_start + m.env_len as usize];
            let witnesses =
                &buf.witness_pool[m.witness_start..m.witness_start + m.witness_len as usize];
            resolved_env.clear();
            resolved_env.reserve(raw_env.len());
            for (vi, &v) in raw_env.iter().enumerate() {
                if rule.var_sorts[vi].is_vec_sort() && (v & TEMP_VEC_TAG) != 0 {
                    let tidx = (v & !TEMP_VEC_TAG) as usize;
                    let interned = match rule.var_sorts[vi] {
                        Sort::I64Vec => {
                            egraph.intern_i64_vec(buf.temp_i64_vecs[tidx].clone()) as Val
                        }
                        Sort::TermVec => {
                            let classes = buf.temp_term_vecs[tidx].clone();
                            let origs: Vec<u32> = classes
                                .iter()
                                .map(|&c| egraph.rep_enode(Sort::Term, c))
                                .collect();
                            egraph.intern_term_vec(classes, origs) as Val
                        }
                        _ => v,
                    };
                    resolved_env.push(interned);
                } else {
                    resolved_env.push(v);
                }
            }
            if apply_rule_actions(egraph, rule, &resolved_env, witnesses) {
                iter_changed = true;
            }
        }
        if egraph.rebuild() {
            iter_changed = true;
        }

        if !iter_changed {
            egraph.epoch -= 1;
            break;
        }
        ever_changed = true;

        if egraph.total_rows() > row_limit {
            return RulesetRunResult {
                iterations: total_iters,
                rules_fired: total_fired,
                hit_limit: true,
                changed: ever_changed,
            };
        }
    }

    RulesetRunResult {
        iterations: total_iters,
        rules_fired: total_fired,
        hit_limit: false,
        changed: ever_changed,
    }
}

fn search_rule(
    egraph: &NativeEGraph,
    rule_idx: usize,
    rule: &CompiledRule,
    cursor_epoch: u32,
    buf: &mut MatchBuffer,
) {
    let mut env = std::mem::take(&mut buf.scratch_env);
    let mut witnesses = std::mem::take(&mut buf.scratch_witnesses);
    env.clear();
    env.resize(rule.var_sorts.len(), 0u64);
    witnesses.clear();
    witnesses.resize(rule.atom_count as usize, 0u32);

    if rule.subplans.is_empty() {
        if cursor_epoch == 0 {
            exec_plan_steps(
                egraph,
                rule_idx,
                &rule.zero_atom_steps,
                0,
                cursor_epoch,
                true,
                &mut env,
                &mut witnesses,
                buf,
            );
        }
        buf.scratch_env = env;
        buf.scratch_witnesses = witnesses;
        return;
    }

    let initial_full = cursor_epoch == 0;
    let plan_count = if initial_full { 1 } else { rule.subplans.len() };
    for steps in &rule.subplans[..plan_count] {
        exec_plan_steps(
            egraph,
            rule_idx,
            steps,
            0,
            cursor_epoch,
            initial_full,
            &mut env,
            &mut witnesses,
            buf,
        );
    }
    buf.scratch_env = env;
    buf.scratch_witnesses = witnesses;
}

#[inline]
fn push_match(buf: &mut MatchBuffer, rule_idx: usize, env: &[Val], witnesses: &[u32]) {
    let env_start = buf.env_pool.len();
    buf.env_pool.extend_from_slice(env);
    let witness_start = buf.witness_pool.len();
    buf.witness_pool.extend_from_slice(witnesses);
    buf.matches.push(PendingMatch {
        rule_idx,
        env_start,
        env_len: env.len() as u16,
        witness_start,
        witness_len: witnesses.len() as u16,
    });
}

#[inline]
fn tagged_witness(table: TableRef, witness_id: u32) -> u32 {
    match table {
        TableRef::Ctor(_) => witness_id,
        TableRef::Func(_) | TableRef::Rel(_) => FACT_WITNESS_TAG | witness_id,
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_plan_steps(
    egraph: &NativeEGraph,
    rule_idx: usize,
    steps: &[PlanStep],
    step_idx: usize,
    cursor_epoch: u32,
    initial_full: bool,
    env: &mut [Val],
    witnesses: &mut [u32],
    buf: &mut MatchBuffer,
) {
    if step_idx == steps.len() {
        push_match(buf, rule_idx, env, witnesses);
        return;
    }
    match &steps[step_idx] {
        PlanStep::ScanDelta {
            table,
            const_checks,
            self_eqs,
            binds,
            witness_slot,
            ..
        } => {
            let tbl = egraph.table_ref(*table);
            let arity = table.arity();
            if initial_full {
                for row in &tbl.rows {
                    if !row.alive {
                        continue;
                    }
                    if match_and_bind_row(egraph, row, arity, const_checks, self_eqs, binds, env) {
                        witnesses[*witness_slot as usize] = tagged_witness(*table, row.witness_id);
                        exec_plan_steps(
                            egraph,
                            rule_idx,
                            steps,
                            step_idx + 1,
                            cursor_epoch,
                            initial_full,
                            env,
                            witnesses,
                            buf,
                        );
                    }
                }
            } else {
                for &(entry_ep, row_idx) in tbl.delta_entries(cursor_epoch) {
                    let row = &tbl.rows[row_idx];
                    if !row.alive || row.epoch != entry_ep {
                        continue;
                    }
                    if match_and_bind_row(egraph, row, arity, const_checks, self_eqs, binds, env) {
                        witnesses[*witness_slot as usize] = tagged_witness(*table, row.witness_id);
                        exec_plan_steps(
                            egraph,
                            rule_idx,
                            steps,
                            step_idx + 1,
                            cursor_epoch,
                            initial_full,
                            env,
                            witnesses,
                            buf,
                        );
                    }
                }
            }
        }
        PlanStep::ProbeAtom {
            table,
            epoch_filter,
            prefix_mask,
            prefix_vec_mask,
            prefix_slots,
            self_eqs,
            binds,
            witness_slot,
            ..
        } => {
            let tbl = egraph.table_ref(*table);
            let arity = table.arity();
            let full_key_mask: u16 = if arity == 0 { 0 } else { (1u16 << arity) - 1 };
            let full_with_out_mask: u16 = if table.has_out() {
                full_key_mask | (1u16 << arity)
            } else {
                full_key_mask
            };

            let mut key_vals = [0u64; MAX_ARITY];
            for (i, slot) in prefix_slots.iter().enumerate() {
                let Some(v) = eval_slot_readonly(egraph, slot, env) else {
                    return;
                };
                if (*prefix_vec_mask & (1u16 << i)) != 0 && (v & TEMP_VEC_TAG) != 0 {
                    // An un-interned temporary vector cannot exist in any committed table row.
                    // Guard strictly on vector columns so negative `i64`/`f64` scalars match.
                    return;
                }
                key_vals[i] = v;
            }
            let key = TupleKey {
                len: prefix_slots.len() as u8,
                vals: key_vals,
            };

            let check_epoch = |row_ep: u32| -> bool {
                if initial_full {
                    return true;
                }
                match epoch_filter {
                    EpochFilter::All => true,
                    EpochFilter::OldOnly => row_ep <= cursor_epoch,
                    EpochFilter::NewOnly => row_ep > cursor_epoch,
                }
            };

            if *prefix_mask == full_key_mask && (arity > 0 || !table.has_out()) {
                if let Some(&row_idx) = tbl.key_to_row.get(&key) {
                    let row = &tbl.rows[row_idx];
                    if row.alive
                        && check_epoch(row.epoch)
                        && match_and_bind_row(egraph, row, arity, &[], self_eqs, binds, env)
                    {
                        witnesses[*witness_slot as usize] = tagged_witness(*table, row.witness_id);
                        exec_plan_steps(
                            egraph,
                            rule_idx,
                            steps,
                            step_idx + 1,
                            cursor_epoch,
                            initial_full,
                            env,
                            witnesses,
                            buf,
                        );
                    }
                }
            } else if table.has_out() && *prefix_mask == full_with_out_mask {
                let lookup_key = TupleKey::from_slice(&key_vals[..arity]);
                let expected_out = key_vals[arity];
                if let Some(&row_idx) = tbl.key_to_row.get(&lookup_key) {
                    let row = &tbl.rows[row_idx];
                    if row.alive
                        && row.out == expected_out
                        && check_epoch(row.epoch)
                        && match_and_bind_row(egraph, row, arity, &[], self_eqs, binds, env)
                    {
                        witnesses[*witness_slot as usize] = tagged_witness(*table, row.witness_id);
                        exec_plan_steps(
                            egraph,
                            rule_idx,
                            steps,
                            step_idx + 1,
                            cursor_epoch,
                            initial_full,
                            env,
                            witnesses,
                            buf,
                        );
                    }
                }
            } else if *prefix_mask == 0 {
                for row in &tbl.rows {
                    if !row.alive || !check_epoch(row.epoch) {
                        continue;
                    }
                    if match_and_bind_row(egraph, row, arity, &[], self_eqs, binds, env) {
                        witnesses[*witness_slot as usize] = tagged_witness(*table, row.witness_id);
                        exec_plan_steps(
                            egraph,
                            rule_idx,
                            steps,
                            step_idx + 1,
                            cursor_epoch,
                            initial_full,
                            env,
                            witnesses,
                            buf,
                        );
                    }
                }
            } else if let Some(bucket) = tbl.lookup_prefix(*prefix_mask, &key) {
                for &row_idx in bucket {
                    let row = &tbl.rows[row_idx];
                    if !row.alive || !check_epoch(row.epoch) {
                        continue;
                    }
                    if match_and_bind_row(egraph, row, arity, &[], self_eqs, binds, env) {
                        witnesses[*witness_slot as usize] = tagged_witness(*table, row.witness_id);
                        exec_plan_steps(
                            egraph,
                            rule_idx,
                            steps,
                            step_idx + 1,
                            cursor_epoch,
                            initial_full,
                            env,
                            witnesses,
                            buf,
                        );
                    }
                }
            }
        }
        PlanStep::EvalPrim {
            step,
            inverse_vec_of,
            out_already_bound,
            elem_already_bound,
        } => {
            let ok = if *inverse_vec_of {
                match step {
                    PrimStep::VecOf { sort, elems, out } => {
                        eval_vec_of_inverse(egraph, *sort, elems, out, env, elem_already_bound, buf)
                    }
                    _ => false,
                }
            } else {
                eval_prim_readonly(egraph, step, env, *out_already_bound, buf)
            };
            if ok {
                exec_plan_steps(
                    egraph,
                    rule_idx,
                    steps,
                    step_idx + 1,
                    cursor_epoch,
                    initial_full,
                    env,
                    witnesses,
                    buf,
                );
            }
        }
    }
}

#[inline]
fn row_col(row: &TableRow, arity: usize, col: u8) -> Val {
    let c = col as usize;
    if c == arity {
        row.out
    } else {
        row.cols.vals[c]
    }
}

#[inline]
fn eval_slot_readonly(egraph: &NativeEGraph, slot: &Slot, env: &[Val]) -> Option<Val> {
    match slot {
        Slot::Var(v) => Some(env[*v as usize]),
        Slot::Const(c) => egraph.try_lookup_const(c),
    }
}

#[inline]
fn match_and_bind_row(
    egraph: &NativeEGraph,
    row: &TableRow,
    arity: usize,
    const_checks: &[(u8, ConstLit)],
    self_eqs: &[(u8, u8)],
    binds: &[(u8, u16)],
    env: &mut [Val],
) -> bool {
    for (col, lit) in const_checks {
        let Some(expected) = egraph.try_lookup_const(lit) else {
            return false;
        };
        if row_col(row, arity, *col) != expected {
            return false;
        }
    }
    for &(c1, c2) in self_eqs {
        if row_col(row, arity, c1) != row_col(row, arity, c2) {
            return false;
        }
    }
    for &(col, var) in binds {
        env[var as usize] = row_col(row, arity, col);
    }
    true
}

#[inline]
fn i64_vec_slice<'a>(egraph: &'a NativeEGraph, buf: &'a MatchBuffer, val: Val) -> &'a [i64] {
    if (val & TEMP_VEC_TAG) != 0 {
        &buf.temp_i64_vecs[(val & !TEMP_VEC_TAG) as usize]
    } else {
        &egraph.i64_vecs[val as usize]
    }
}

#[inline]
fn term_vec_slice<'a>(egraph: &'a NativeEGraph, buf: &'a MatchBuffer, val: Val) -> &'a [u32] {
    if (val & TEMP_VEC_TAG) != 0 {
        &buf.temp_term_vecs[(val & !TEMP_VEC_TAG) as usize]
    } else {
        &egraph.term_vecs[val as usize].canon_classes
    }
}

fn bind_or_check_slot(
    egraph: &NativeEGraph,
    slot: &Slot,
    val: Val,
    env: &mut [Val],
    bound: bool,
) -> bool {
    match slot {
        Slot::Var(v) => {
            if bound {
                env[*v as usize] == val
            } else {
                env[*v as usize] = val;
                true
            }
        }
        Slot::Const(c) => egraph.try_lookup_const(c) == Some(val),
    }
}

fn bind_or_check_i64_vec(
    egraph: &NativeEGraph,
    slot: &Slot,
    vec_val: Vec<i64>,
    env: &mut [Val],
    bound: bool,
    buf: &mut MatchBuffer,
) -> bool {
    if let Some(&existing_id) = egraph.i64_vec_index.get(&vec_val) {
        return bind_or_check_slot(egraph, slot, existing_id as Val, env, bound);
    }
    match slot {
        Slot::Var(v) => {
            if bound {
                i64_vec_slice(egraph, buf, env[*v as usize]) == vec_val.as_slice()
            } else {
                let tidx = buf.temp_i64_vecs.len() as u64;
                buf.temp_i64_vecs.push(vec_val);
                env[*v as usize] = TEMP_VEC_TAG | tidx;
                true
            }
        }
        Slot::Const(c) => match c {
            ConstLit::EmptyVec(Sort::I64Vec) => vec_val.is_empty(),
            _ => false,
        },
    }
}

fn bind_or_check_term_vec(
    egraph: &NativeEGraph,
    slot: &Slot,
    vec_val: Vec<u32>,
    env: &mut [Val],
    bound: bool,
    buf: &mut MatchBuffer,
) -> bool {
    if let Some(&existing_id) = egraph.term_vec_index.get(&vec_val) {
        return bind_or_check_slot(egraph, slot, existing_id as Val, env, bound);
    }
    match slot {
        Slot::Var(v) => {
            if bound {
                term_vec_slice(egraph, buf, env[*v as usize]) == vec_val.as_slice()
            } else {
                let tidx = buf.temp_term_vecs.len() as u64;
                buf.temp_term_vecs.push(vec_val);
                env[*v as usize] = TEMP_VEC_TAG | tidx;
                true
            }
        }
        Slot::Const(c) => match c {
            ConstLit::EmptyVec(Sort::TermVec) => vec_val.is_empty(),
            _ => false,
        },
    }
}

/// Evaluates one pure partial `PrimStep` in forward read-only mode during Search.
#[inline]
pub fn eval_prim_readonly(
    egraph: &NativeEGraph,
    step: &PrimStep,
    env: &mut [Val],
    out_already_bound: bool,
    buf: &mut MatchBuffer,
) -> bool {
    match step {
        PrimStep::AddI64 { a, b, out } => {
            let (Some(av), Some(bv)) = (
                eval_slot_readonly(egraph, a, env),
                eval_slot_readonly(egraph, b, env),
            ) else {
                return false;
            };
            let Some(res) = (av as i64).checked_add(bv as i64) else {
                return false;
            };
            bind_or_check_slot(egraph, out, res as Val, env, out_already_bound)
        }
        PrimStep::SubI64 { a, b, out } => {
            let (Some(av), Some(bv)) = (
                eval_slot_readonly(egraph, a, env),
                eval_slot_readonly(egraph, b, env),
            ) else {
                return false;
            };
            let Some(res) = (av as i64).checked_sub(bv as i64) else {
                return false;
            };
            bind_or_check_slot(egraph, out, res as Val, env, out_already_bound)
        }
        PrimStep::MaxI64 { a, b, out } => {
            let (Some(av), Some(bv)) = (
                eval_slot_readonly(egraph, a, env),
                eval_slot_readonly(egraph, b, env),
            ) else {
                return false;
            };
            bind_or_check_slot(
                egraph,
                out,
                (av as i64).max(bv as i64) as Val,
                env,
                out_already_bound,
            )
        }
        PrimStep::LeI64 { a, b } => {
            let (Some(av), Some(bv)) = (
                eval_slot_readonly(egraph, a, env),
                eval_slot_readonly(egraph, b, env),
            ) else {
                return false;
            };
            (av as i64) <= (bv as i64)
        }
        PrimStep::VecLength { sort, vec, out } => {
            let Some(vid) = eval_slot_readonly(egraph, vec, env) else {
                return false;
            };
            let len = match sort {
                Sort::I64Vec => i64_vec_slice(egraph, buf, vid).len() as i64,
                Sort::TermVec => term_vec_slice(egraph, buf, vid).len() as i64,
                _ => return false,
            };
            bind_or_check_slot(egraph, out, len as Val, env, out_already_bound)
        }
        PrimStep::VecGet {
            sort,
            vec,
            idx,
            out,
        } => {
            let (Some(vid), Some(raw_idx)) = (
                eval_slot_readonly(egraph, vec, env),
                eval_slot_readonly(egraph, idx, env),
            ) else {
                return false;
            };
            let Ok(i) = usize::try_from(raw_idx as i64) else {
                return false;
            };
            let val = match sort {
                Sort::I64Vec => match i64_vec_slice(egraph, buf, vid).get(i) {
                    Some(&x) => x as Val,
                    None => return false,
                },
                Sort::TermVec => match term_vec_slice(egraph, buf, vid).get(i) {
                    Some(&cls) => cls as Val,
                    None => return false,
                },
                _ => return false,
            };
            bind_or_check_slot(egraph, out, val, env, out_already_bound)
        }
        PrimStep::VecRemove {
            sort,
            vec,
            idx,
            out,
        } => {
            let (Some(vid), Some(raw_idx)) = (
                eval_slot_readonly(egraph, vec, env),
                eval_slot_readonly(egraph, idx, env),
            ) else {
                return false;
            };
            let Ok(i) = usize::try_from(raw_idx as i64) else {
                return false;
            };
            match sort {
                Sort::I64Vec => {
                    let slice = i64_vec_slice(egraph, buf, vid);
                    if i >= slice.len() {
                        return false;
                    }
                    let mut next = slice.to_vec();
                    next.remove(i);
                    bind_or_check_i64_vec(egraph, out, next, env, out_already_bound, buf)
                }
                Sort::TermVec => {
                    let slice = term_vec_slice(egraph, buf, vid);
                    if i >= slice.len() {
                        return false;
                    }
                    let mut next = slice.to_vec();
                    next.remove(i);
                    bind_or_check_term_vec(egraph, out, next, env, out_already_bound, buf)
                }
                _ => false,
            }
        }
        PrimStep::VecOf { sort, elems, out } => match sort {
            Sort::I64Vec => {
                let mut key = Vec::with_capacity(elems.len());
                for e in elems {
                    let Some(v) = eval_slot_readonly(egraph, e, env) else {
                        return false;
                    };
                    key.push(v as i64);
                }
                bind_or_check_i64_vec(egraph, out, key, env, out_already_bound, buf)
            }
            Sort::TermVec => {
                let mut key = Vec::with_capacity(elems.len());
                for e in elems {
                    let Some(v) = eval_slot_readonly(egraph, e, env) else {
                        return false;
                    };
                    key.push(v as u32);
                }
                bind_or_check_term_vec(egraph, out, key, env, out_already_bound, buf)
            }
            _ => false,
        },
    }
}

/// Evaluates `PrimStep::VecOf` in inverse (destructuring) mode when `out` is bound.
#[inline]
pub fn eval_vec_of_inverse(
    egraph: &NativeEGraph,
    sort: Sort,
    elems: &[Slot],
    out: &Slot,
    env: &mut [Val],
    elem_already_bound: &[bool],
    buf: &MatchBuffer,
) -> bool {
    let Some(vid) = eval_slot_readonly(egraph, out, env) else {
        return false;
    };
    match sort {
        Sort::I64Vec => {
            let slice = i64_vec_slice(egraph, buf, vid);
            if slice.len() != elems.len() {
                return false;
            }
            for (i, slot) in elems.iter().enumerate() {
                let val = slice[i] as Val;
                let already_bound = elem_already_bound[i];
                if !bind_or_check_slot(egraph, slot, val, env, already_bound) {
                    return false;
                }
            }
            true
        }
        Sort::TermVec => {
            let slice = term_vec_slice(egraph, buf, vid);
            if slice.len() != elems.len() {
                return false;
            }
            for (i, slot) in elems.iter().enumerate() {
                let val = slice[i] as Val;
                let already_bound = elem_already_bound[i];
                if !bind_or_check_slot(egraph, slot, val, env, already_bound) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Evaluates a `BuildExpr` during Apply, returning `(canonical_val, concrete_orig_arg, added_any)`
/// and appending any `FuncLookup` `FACT_WITNESS_TAG | witness_id` to `extra_witnesses` in
/// deterministic evaluation order.
fn eval_build_expr(
    egraph: &mut NativeEGraph,
    expr: &BuildExpr,
    env: &[Val],
    extra_witnesses: &mut Vec<u32>,
) -> Option<(Val, Val, bool)> {
    match expr {
        BuildExpr::Var { var, sort } => {
            let raw = env[*var as usize];
            let canon = egraph.canonicalize_val(*sort, raw);
            let orig = if sort.is_eq_sort() {
                egraph.rep_enode(*sort, canon as u32) as Val
            } else {
                canon
            };
            Some((canon, orig, false))
        }
        BuildExpr::Const { lit, .. } => {
            let v = egraph.intern_const(lit);
            Some((v, v, false))
        }
        BuildExpr::Ctor { ctor, args } => {
            let mut canon_vals = [0u64; MAX_ARITY];
            let mut orig_vals = [0u64; MAX_ARITY];
            let mut changed = false;
            for (i, a) in args.iter().enumerate() {
                let (cv, ov, c) = eval_build_expr(egraph, a, env, extra_witnesses)?;
                canon_vals[i] = cv;
                orig_vals[i] = ov;
                changed |= c;
            }
            let (cls, enode, added) =
                egraph.add_ctor(*ctor, &canon_vals[..args.len()], &orig_vals[..args.len()]);
            Some((cls as Val, enode as Val, changed || added))
        }
        BuildExpr::FuncLookup { func, args } => {
            let mut arg_vals = [0u64; MAX_ARITY];
            let mut raw_vals = [0u64; MAX_ARITY];
            let mut changed = false;
            for (i, a) in args.iter().enumerate() {
                let (cv, _, c) = eval_build_expr(egraph, a, env, extra_witnesses)?;
                arg_vals[i] = cv;
                raw_vals[i] = match a {
                    BuildExpr::Var { var, .. } => env[*var as usize],
                    _ => cv,
                };
                changed |= c;
            }
            let (found, fw_id) = egraph.lookup_func_mid_apply(
                *func,
                &arg_vals[..args.len()],
                &raw_vals[..args.len()],
            )?;
            extra_witnesses.push(FACT_WITNESS_TAG | fw_id);
            let ret_sort = func.sig().ret;
            let orig = if ret_sort.is_eq_sort() {
                egraph.rep_enode(ret_sort, found as u32) as Val
            } else {
                found
            };
            Some((found, orig, changed))
        }
        BuildExpr::Prim { prim, sort, args } => {
            let mut vals = Vec::with_capacity(args.len());
            let mut origs = Vec::with_capacity(args.len());
            let mut changed = false;
            for a in args {
                let (cv, ov, c) = eval_build_expr(egraph, a, env, extra_witnesses)?;
                vals.push(cv);
                origs.push(ov);
                changed |= c;
            }
            match prim {
                PrimId::AddI64 => {
                    let res = (vals[0] as i64).checked_add(vals[1] as i64)? as Val;
                    Some((res, res, changed))
                }
                PrimId::SubI64 => {
                    let res = (vals[0] as i64).checked_sub(vals[1] as i64)? as Val;
                    Some((res, res, changed))
                }
                PrimId::MaxI64 => {
                    let res = (vals[0] as i64).max(vals[1] as i64) as Val;
                    Some((res, res, changed))
                }
                PrimId::LeI64 => None,
                PrimId::VecEmpty => Some((0, 0, changed)),
                PrimId::VecOf => match sort {
                    Sort::I64Vec => {
                        let elems: Vec<i64> = vals.iter().map(|&v| v as i64).collect();
                        let id = egraph.intern_i64_vec(elems) as Val;
                        Some((id, id, changed))
                    }
                    Sort::TermVec => {
                        let classes: Vec<u32> = vals.iter().map(|&v| v as u32).collect();
                        let enodes: Vec<u32> = origs.iter().map(|&v| v as u32).collect();
                        let id = egraph.intern_term_vec(classes, enodes) as Val;
                        Some((id, id, changed))
                    }
                    _ => None,
                },
                PrimId::VecLength => {
                    let vid = vals[0] as usize;
                    let len = match sort {
                        Sort::I64Vec => egraph.i64_vecs[vid].len() as i64,
                        Sort::TermVec => egraph.term_vecs[vid].canon_classes.len() as i64,
                        _ => return None,
                    } as Val;
                    Some((len, len, changed))
                }
                PrimId::VecGet => {
                    let vid = vals[0] as usize;
                    let i = usize::try_from(vals[1] as i64).ok()?;
                    match sort {
                        Sort::I64Vec => {
                            let v = *egraph.i64_vecs[vid].get(i)? as Val;
                            Some((v, v, changed))
                        }
                        Sort::TermVec => {
                            let cls = *egraph.term_vecs[vid].canon_classes.get(i)?;
                            let canon = egraph.uf[0].find(cls);
                            let orig = egraph.rep_enode(Sort::Term, canon) as Val;
                            Some((canon as Val, orig, changed))
                        }
                        _ => None,
                    }
                }
                PrimId::VecRemove => {
                    let vid = vals[0] as usize;
                    let i = usize::try_from(vals[1] as i64).ok()?;
                    match sort {
                        Sort::I64Vec => {
                            if i >= egraph.i64_vecs[vid].len() {
                                return None;
                            }
                            let mut next = egraph.i64_vecs[vid].clone();
                            next.remove(i);
                            let id = egraph.intern_i64_vec(next) as Val;
                            Some((id, id, changed))
                        }
                        Sort::TermVec => {
                            if i >= egraph.term_vecs[vid].canon_classes.len() {
                                return None;
                            }
                            let mut next_cls = egraph.term_vecs[vid].canon_classes.clone();
                            let mut next_orig = egraph.term_vecs[vid].orig_enodes.clone();
                            next_cls.remove(i);
                            next_orig.remove(i);
                            let id = egraph.intern_term_vec(next_cls, next_orig) as Val;
                            Some((id, id, changed))
                        }
                        _ => None,
                    }
                }
            }
        }
    }
}

/// Applies all compiled actions for one matched substitution during the Apply phase,
/// recording concrete proof edges and fact provenance witnesses (including apply-phase
/// `FuncLookup` fact witnesses).
fn apply_rule_actions(
    egraph: &mut NativeEGraph,
    rule: &CompiledRule,
    env: &[Val],
    witnesses: &[u32],
) -> bool {
    let mut changed = false;
    let mut subst_recorded: Option<(u32, u16)> = None;
    let mut base_premises_recorded: Option<(u32, u16)> = None;
    let mut record_pools = |eg: &mut NativeEGraph, extra: &[u32]| -> (u32, u16, u32, u16) {
        let (subst_start, subst_len) = match subst_recorded {
            Some(s) => s,
            None => {
                let start = eg.subst_pool.len() as u32;
                for (&sort, &val) in rule.var_sorts.iter().zip(env.iter()) {
                    let concrete = if sort.is_eq_sort() {
                        let canon = eg.canonicalize_val(sort, val) as u32;
                        eg.rep_enode(sort, canon) as Val
                    } else {
                        val
                    };
                    eg.subst_pool.push((sort, concrete));
                }
                let s = (start, env.len() as u16);
                subst_recorded = Some(s);
                s
            }
        };
        let (premise_start, premise_len) = if extra.is_empty() {
            match base_premises_recorded {
                Some(p) => p,
                None => {
                    let start = eg.premise_pool.len() as u32;
                    eg.premise_pool.extend_from_slice(witnesses);
                    let p = (start, witnesses.len() as u16);
                    base_premises_recorded = Some(p);
                    p
                }
            }
        } else {
            let start = eg.premise_pool.len() as u32;
            eg.premise_pool.extend_from_slice(witnesses);
            eg.premise_pool.extend_from_slice(extra);
            (start, (witnesses.len() + extra.len()) as u16)
        };
        (subst_start, subst_len, premise_start, premise_len)
    };

    let mut extra_witnesses: Vec<u32> = Vec::new();
    for (act_i, action) in rule.actions.iter().enumerate() {
        let action_idx = act_i as u16;
        extra_witnesses.clear();
        match action {
            CompiledAction::Union { sort, lhs, rhs } => {
                let Some((lv, le, lc)) = eval_build_expr(egraph, lhs, env, &mut extra_witnesses)
                else {
                    continue;
                };
                let Some((rv, re, rc)) = eval_build_expr(egraph, rhs, env, &mut extra_witnesses)
                else {
                    continue;
                };
                changed |= lc || rc;
                if let Some(si) = sort.eq_sort_index()
                    && egraph.uf[si].find(lv as u32) != egraph.uf[si].find(rv as u32)
                {
                    let (subst_start, subst_len, premise_start, premise_len) =
                        record_pools(egraph, &extra_witnesses);
                    let reason = UnionReason::Rule {
                        rule_id: rule.rule_id,
                        action_idx,
                        forward: rule.forward,
                        experimental: rule.experimental,
                        subst_start,
                        subst_len,
                        premise_start,
                        premise_len,
                    };
                    if egraph.union_classes_with_proof(
                        *sort,
                        lv as u32,
                        rv as u32,
                        le as u32,
                        re as u32,
                        reason,
                    ) {
                        changed = true;
                    }
                }
            }
            CompiledAction::Set { func, args, rhs } => {
                let mut arg_vals = [0u64; MAX_ARITY];
                let mut orig_vals = [0u64; MAX_ARITY];
                let mut ok = true;
                for (i, a) in args.iter().enumerate() {
                    match eval_build_expr(egraph, a, env, &mut extra_witnesses) {
                        Some((cv, oe, ac)) => {
                            arg_vals[i] = cv;
                            orig_vals[i] = oe;
                            changed |= ac;
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let Some((rv, roe, rc)) = eval_build_expr(egraph, rhs, env, &mut extra_witnesses)
                else {
                    continue;
                };
                changed |= rc;
                if egraph.has_func_key(*func, &arg_vals[..args.len()]) {
                    continue;
                }
                let (subst_start, subst_len, premise_start, premise_len) =
                    record_pools(egraph, &extra_witnesses);
                let witness = FactWitness::RuleDerived {
                    rule_id: rule.rule_id,
                    action_idx,
                    forward: rule.forward,
                    experimental: rule.experimental,
                    subst_start,
                    subst_len,
                    premise_start,
                    premise_len,
                };
                if egraph.set_func(
                    *func,
                    &arg_vals[..args.len()],
                    &orig_vals[..args.len()],
                    rv,
                    roe,
                    witness,
                ) {
                    changed = true;
                }
            }
            CompiledAction::InsertRel { rel, args } => {
                let mut arg_vals = [0u64; MAX_ARITY];
                let mut orig_vals = [0u64; MAX_ARITY];
                let mut ok = true;
                for (i, a) in args.iter().enumerate() {
                    match eval_build_expr(egraph, a, env, &mut extra_witnesses) {
                        Some((cv, oe, ac)) => {
                            arg_vals[i] = cv;
                            orig_vals[i] = oe;
                            changed |= ac;
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                if egraph.has_rel(*rel, &arg_vals[..args.len()]) {
                    continue;
                }
                let (subst_start, subst_len, premise_start, premise_len) =
                    record_pools(egraph, &extra_witnesses);
                let witness = FactWitness::RuleDerived {
                    rule_id: rule.rule_id,
                    action_idx,
                    forward: rule.forward,
                    experimental: rule.experimental,
                    subst_start,
                    subst_len,
                    premise_start,
                    premise_len,
                };
                if egraph.insert_rel(
                    *rel,
                    &arg_vals[..args.len()],
                    &orig_vals[..args.len()],
                    witness,
                ) {
                    changed = true;
                }
            }
            CompiledAction::BuildCtor { expr } => {
                if let Some((_, _, ec)) = eval_build_expr(egraph, expr, env, &mut extra_witnesses) {
                    changed |= ec;
                }
            }
        }
    }
    changed
}
