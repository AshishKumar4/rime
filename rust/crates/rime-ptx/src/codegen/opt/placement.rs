//! Register-pressure-aware instruction placement: UR-aware LICM, live-range sinking
//! (`sink_to_uses` & `add_beside_accesses`), latency-hiding load scheduling
//! (`loads_before_quotients`), and predicate rematerialization (`test_again_behind_loops`,
//! `test_again_between_loops`, `renew_tests`) (`#![forbid(unsafe_code)]`).
//!
//! Algorithms adapted from MIT-licensed `rysana-os/ftlc` (Copyright (c) 2026 Rysana, Inc.,
//! `src/cuda/ptx/branches/placement.cpp` and `src/cuda/ptx/addresses/spaces.cpp`), generalized
//! uniformly across ALL NVIDIA targets (`sm_80`..`sm_120a`) through [`OptTarget`].

use std::collections::{HashMap, HashSet};

use crate::codegen::inst::{Operand, PtxInst, ScalarOp, Space, SpecialReg};
use crate::codegen::ir::PtxType;
use crate::codegen::opt::analysis::{DefUse, Liveness, Uniformity};
use crate::codegen::opt::cfg::CfgInfo;
use crate::codegen::opt::ir::{
    BlockId, OptFunc, OptInst, RegId, defs_of, is_pure_inst, is_speculatable, is_sync_or_collective,
    may_write_memory, rewrite_uses, uses_of,
};

/// Runs UR-aware LICM, live-range sinking, load-before-SFU scheduling, and predicate rematerialization.
pub fn optimize_placement(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    changed |= hoist_loop_invariants(func, cfg);
    changed |= sink_to_uses(func, cfg);
    changed |= loads_before_quotients(func, cfg);
    changed |= rematerialize_predicates(func, cfg);
    changed
}

/// UR-aware Loop-Invariant Code Motion (adapted from `ftlc` `hoist_registers` + `LICM`):
/// - Always hoists uniform special-register reads (`%ntid.*`, `%nctaid.*`, `%ctaid.*`,
///   `%cluster_ctarank`), `.param` loads, and uniform loop-invariant ALU out of simple loops into
///   their preheaders (up to the target's `uniform_reg_budget`, zero VGPR cost!).
/// - Hoists expensive non-uniform loop-invariant ops (`div`/`sqrt`/`rsqrt`/`ex2`/`lg2`/`tanh`)
///   ONLY when they dominate every latch (guaranteed execution) and won't blow up VGPR pressure.
/// - Strictly respects `setmaxnreg` boundaries and pinned ring statements.
pub fn hoist_loop_invariants(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    if cfg.loops.is_empty() {
        return false;
    }
    let du = DefUse::compute(func);
    let uni = Uniformity::compute(func, cfg);
    let live = Liveness::compute(func, cfg);
    let mut changed = false;

    for lp in &cfg.loops {
        let Some(pre) = lp.preheader else { continue };
        if func.blocks[pre as usize].has_setmaxnreg() || func.blocks[pre as usize].has_nounroll() {
            continue;
        }
        let pre_live_vgprs = live.live_out[pre as usize]
            .iter_ones()
            .filter(|&r| !uni.is_uniform[r] && func.regs[r].ty != PtxType::Pred)
            .count();

        let mut hoisted_regs: HashSet<RegId> = HashSet::new();
        let mut hoisted_uniform = 0usize;
        let mut hoisted_vgpr = 0usize;
        const MAX_HOIST_UNIFORM: usize = 24;
        const MAX_HOIST_VGPR: usize = 6;
        const VGPR_PRESSURE_CAP: usize = 48;

        // Multiple passes over loop body in RPO order so invariant chains hoist together.
        for _iter in 0..3 {
            let mut iter_changed = false;
            for &bid in &lp.body {
                if !cfg.path_free_of_setmaxnreg(func, pre, bid) {
                    continue;
                }
                let dominates_all_latches = lp.latches.iter().all(|&l| cfg.dominates(bid, l));
                let mut kept = Vec::with_capacity(func.blocks[bid as usize].insts.len());
                let mut to_pre = Vec::new();
                let insts = std::mem::take(&mut func.blocks[bid as usize].insts);

                for (idx, s) in insts.into_iter().enumerate() {
                    let can_hoist = (|| {
                        if s.guard.is_some() || s.pinned_stmt {
                            return false;
                        }
                        let is_param_load = matches!(s.inst, PtxInst::Load { space: Space::Param, .. });
                        if !is_param_load && !is_speculatable(&s.inst) {
                            return false;
                        }
                        let defs = defs_of(&s.inst);
                        if defs.len() != 1 {
                            return false;
                        }
                        let dst = defs[0];
                        if du.single_def[dst as usize] != Some((bid, idx))
                            || func.regs[dst as usize].pinned
                            || func.regs[dst as usize].is_mma_acc
                        {
                            return false;
                        }
                        // All register uses must be defined strictly outside the loop (or already hoisted).
                        let uses = uses_of(&s);
                        if uses.iter().any(|&u| {
                            !hoisted_regs.contains(&u)
                                && !du.single_def[u as usize]
                                    .is_some_and(|(db, _)| !lp.contains(db) && cfg.dominates(db, pre))
                        }) {
                            return false;
                        }
                        let is_special_launch = matches!(
                            &s.inst,
                            PtxInst::Scalar { srcs, .. }
                                if srcs.iter().any(|o| matches!(
                                    o,
                                    Operand::Special(
                                        SpecialReg::Ntid(_)
                                            | SpecialReg::Nctaid(_)
                                            | SpecialReg::Ctaid(_)
                                            | SpecialReg::ClusterCtaRank
                                    )
                                ))
                        );
                        let is_uni = uni.is_uniform[dst as usize] || is_param_load || is_special_launch;
                        if is_uni {
                            if hoisted_uniform >= MAX_HOIST_UNIFORM {
                                return false;
                            }
                            return dominates_all_latches || is_param_load || is_special_launch;
                        }
                        // Non-uniform: hoist ONLY expensive ops dominating all latches under tight VGPR budget.
                        if !dominates_all_latches
                            || pre_live_vgprs + hoisted_vgpr >= VGPR_PRESSURE_CAP
                            || hoisted_vgpr >= MAX_HOIST_VGPR
                        {
                            return false;
                        }
                        matches!(
                            s.inst,
                            PtxInst::Scalar {
                                op: ScalarOp::DivF32
                                    | ScalarOp::DivF64
                                    | ScalarOp::DivFullF32
                                    | ScalarOp::DivApproxF32
                                    | ScalarOp::SqrtF32
                                    | ScalarOp::SqrtF64
                                    | ScalarOp::SqrtApproxF32
                                    | ScalarOp::RsqrtF32
                                    | ScalarOp::RsqrtFtzF32
                                    | ScalarOp::RcpF32
                                    | ScalarOp::RcpFtzF32
                                    | ScalarOp::Ex2F32
                                    | ScalarOp::Ex2FtzF32
                                    | ScalarOp::Lg2F32
                                    | ScalarOp::Lg2FtzF32
                                    | ScalarOp::TanhF32,
                                ..
                            }
                        )
                    })();

                    if can_hoist {
                        let dst = defs_of(&s.inst)[0];
                        if uni.is_uniform[dst as usize] {
                            hoisted_uniform += 1;
                        } else {
                            hoisted_vgpr += 1;
                        }
                        hoisted_regs.insert(dst);
                        to_pre.push(s);
                        iter_changed = true;
                        changed = true;
                    } else {
                        kept.push(s);
                    }
                }

                func.blocks[bid as usize].insts = kept;
                if !to_pre.is_empty() {
                    let pre_len = func.blocks[pre as usize].insts.len();
                    let at = if func.blocks[pre as usize].terminator().is_some() {
                        pre_len - 1
                    } else {
                        pre_len
                    };
                    func.blocks[pre as usize].insts.splice(at..at, to_pre);
                }
            }
            if !iter_changed {
                break;
            }
        }
    }

    changed
}

/// Harvested from `ftlc/branches/placement.cpp` (`Sinker` / `sink_to_uses` + `add_beside_accesses`):
/// 1. Cross-block sinking: sinks pure single-def unguarded instructions from a branching block `B`
///    into a dominated exclusive branch target `T` (same or shallower loop depth, same `setmaxnreg`
///    segment) so the untaken arm avoids dead work and live ranges shrink!
/// 2. Intra-block live-range sinking: sinks cheap pure single-use defs (adds/shifts/masks/converts)
///    closer to their consumer when separated by >= 8 unrelated instructions (cutting simultaneous
///    VGPR pressure without moving across sync/WGMMA hazards).
pub fn sink_to_uses(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    // 1. Cross-block sinking from branching blocks into dominated target blocks.
    for &bid in cfg.rpo.iter().rev() {
        if func.blocks[bid as usize].succs.len() < 2 || func.blocks[bid as usize].has_setmaxnreg() {
            continue;
        }
        let mut moved_to: Vec<(usize, BlockId)> = Vec::new();
        let len = func.blocks[bid as usize].insts.len();
        for idx in (0..len).rev() {
            let s = &func.blocks[bid as usize].insts[idx];
            if s.guard.is_some() || s.pinned_stmt || !is_pure_inst(&s.inst) {
                continue;
            }
            let defs = defs_of(&s.inst);
            if defs.len() != 1 {
                continue;
            }
            let dst = defs[0];
            if du.single_def[dst as usize] != Some((bid, idx))
                || func.regs[dst as usize].pinned
                || func.regs[dst as usize].is_mma_acc
            {
                continue;
            }
            let uses = &du.uses[dst as usize];
            if uses.is_empty() || uses.iter().any(|&(ub, _)| ub == bid) {
                continue;
            }
            // Compute nearest common dominator of all use blocks.
            let mut target = uses[0].0;
            for &(ub, _) in &uses[1..] {
                let Some(c) = cfg.nearest_common_dom(target, ub) else {
                    target = bid;
                    break;
                };
                target = c;
            }
            // Climb out of deeper loops so we NEVER sink into a loop!
            while target != bid && cfg.loop_depth[target as usize] > cfg.loop_depth[bid as usize] {
                target = cfg.idom[target as usize].unwrap_or(bid);
            }
            if target == bid
                || !cfg.dominates(bid, target)
                || !cfg.path_free_of_setmaxnreg(func, bid, target)
                || func.blocks[target as usize].has_setmaxnreg()
                || func.blocks[target as usize].has_nounroll()
            {
                continue;
            }
            // All operands must be single-def dominating `target` (never moving across redefs).
            let operands_ok = uses_of(s).iter().all(|&u| {
                du.single_def[u as usize].is_some_and(|(ub, _)| {
                    ub != bid && cfg.dominates(ub, target)
                })
            });
            if !operands_ok {
                continue;
            }
            moved_to.push((idx, target));
        }

        // Apply moves (sorted descending by `idx` so removals stay valid).
        for (idx, target) in moved_to {
            let inst = func.blocks[bid as usize].insts.remove(idx);
            func.blocks[target as usize].insts.insert(0, inst);
            changed = true;
        }
    }

    // 2. Intra-block sinking for cheap pure single-use ops separated by >= 8 instructions.
    let du2 = if changed { DefUse::compute(func) } else { du };
    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        if len < 12 {
            continue;
        }
        // Collect candidate `(def_idx, use_idx)` pairs to sink.
        let mut moves: Vec<(usize, usize)> = Vec::new();
        for idx in 0..len {
            let s = &func.blocks[bid as usize].insts[idx];
            if s.guard.is_some() || s.pinned_stmt || !is_cheap_sinkable(&s.inst) {
                continue;
            }
            let defs = defs_of(&s.inst);
            if defs.len() != 1 {
                continue;
            }
            let dst = defs[0];
            if du2.single_def[dst as usize] != Some((bid, idx))
                || du2.use_count(dst) != 1
                || func.regs[dst as usize].pinned
                || func.regs[dst as usize].is_mma_acc
            {
                continue;
            }
            let (ub, ui) = du2.uses[dst as usize][0];
            if ub != bid || ui <= idx + 8 {
                continue;
            }
            // Verify no operand is redefined and no sync/setmaxnreg/wgmma hazard lies in `(idx..ui)`.
            let src_regs = uses_of(s);
            let safe = (idx + 1..ui).all(|k| {
                let mid = &func.blocks[bid as usize].insts[k];
                if matches!(
                    mid.inst,
                    PtxInst::SetMaxNReg { .. } | PtxInst::NoUnroll | PtxInst::WgmmaMma { .. } | PtxInst::WgmmaWait { .. }
                ) {
                    return false;
                }
                defs_of(&mid.inst).iter().all(|d| !src_regs.contains(d))
            });
            if safe {
                moves.push((idx, ui));
            }
        }
        // Apply non-overlapping moves from back to front.
        let mut moved_any = false;
        let mut moved_set = HashSet::new();
        for (def_idx, use_idx) in moves.into_iter().rev() {
            if moved_set.contains(&def_idx) || moved_set.contains(&use_idx) {
                continue;
            }
            moved_set.insert(def_idx);
            let inst = func.blocks[bid as usize].insts.remove(def_idx);
            func.blocks[bid as usize].insts.insert(use_idx - 1, inst);
            moved_any = true;
        }
        changed |= moved_any;
    }

    changed
}

fn is_cheap_sinkable(inst: &PtxInst<RegId>) -> bool {
    matches!(
        inst,
        PtxInst::Scalar {
            op: ScalarOp::AddU32
                | ScalarOp::SubU32
                | ScalarOp::AddU64
                | ScalarOp::SubU64
                | ScalarOp::ShlB32
                | ScalarOp::ShrU32
                | ScalarOp::AndB32
                | ScalarOp::OrB32
                | ScalarOp::XorB32
                | ScalarOp::CvtU64U32
                | ScalarOp::CvtS64S32
                | ScalarOp::CvtU32U64
                | ScalarOp::MovU32
                | ScalarOp::MovU64
                | ScalarOp::MovB32
                | ScalarOp::MovB64,
            ..
        }
    )
}

/// Harvested from `ftlc/branches/placement.cpp` (`LoadsBeforeQuotients`):
/// Inside a basic block, hoists independent `Load` instructions (and their pure address ops)
/// directly ahead of a slow SFU/division op (`div.*`, `sqrt.*`, `rsqrt.*`, `ex2.*`, `lg2.*`,
/// `tanh.*`) when no memory write or barrier sits in between, overlapping memory and SFU latency!
pub fn loads_before_quotients(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    const MAX_HOIST_WORDS: usize = 8;
    let mut changed = false;

    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        let Some(q_idx) = (0..len).find(|&i| {
            let s = &func.blocks[bid as usize].insts[i];
            !s.pinned_stmt && s.guard.is_none() && is_slow_sfu(&s.inst)
        }) else {
            continue;
        };

        // Track registers depending on the slow SFU op (cannot be hoisted before it).
        let mut dep_on_q: HashSet<RegId> = defs_of(&func.blocks[bid as usize].insts[q_idx].inst)
            .into_iter()
            .collect();
        let mut defined_after_q: HashMap<RegId, usize> = HashMap::new();
        let mut hoist_loads: Vec<usize> = Vec::new();
        let mut words = 0usize;

        for idx in (q_idx + 1)..len {
            let s = &func.blocks[bid as usize].insts[idx];
            if s.pinned_stmt || may_write_memory(&s.inst) || is_sync_or_collective(&s.inst)
                || matches!(s.inst, PtxInst::Bra { .. } | PtxInst::Ret)
            {
                break;
            }
            let u = uses_of(s);
            let depends = u.iter().any(|r| dep_on_q.contains(r));
            let d = defs_of(&s.inst);
            if depends {
                dep_on_q.extend(d);
                continue;
            }
            // Do not hoist across a register redefinition (WAR/WAW hazard with intervening ops).
            if let PtxInst::Load { space: Space::Global | Space::Shared, ty, dst, .. } = &s.inst
                && s.guard.is_none()
            {
                let load_words = (ty.bytes() as usize * dst.len()).div_ceil(4);
                if words + load_words <= MAX_HOIST_WORDS {
                    hoist_loads.push(idx);
                    words += load_words;
                }
            }
            for r in d {
                defined_after_q.insert(r, idx);
            }
        }
        if hoist_loads.is_empty() {
            continue;
        }

        // Compute backward slice of `hoist_loads` inside `(q_idx + 1)..len`.
        let mut move_set: HashSet<usize> = hoist_loads.into_iter().collect();
        let mut safe = true;
        for idx in ((q_idx + 1)..len).rev() {
            if !move_set.contains(&idx) {
                continue;
            }
            let s = &func.blocks[bid as usize].insts[idx];
            if s.guard.is_some()
                || (!is_pure_inst(&s.inst) && !matches!(s.inst, PtxInst::Load { .. }))
            {
                safe = false;
                break;
            }
            for r in uses_of(s) {
                if dep_on_q.contains(&r) {
                    safe = false;
                    break;
                }
                if let Some(&def_i) = defined_after_q.get(&r)
                    && def_i < idx
                {
                    move_set.insert(def_i);
                }
            }
            if !safe {
                break;
            }
        }
        if !safe || move_set.is_empty() {
            continue;
        }

        // Verify no WAW/WAR conflict between `move_set` and skipped instructions in `[q_idx..max_move]`.
        let max_move = *move_set.iter().max().unwrap();
        let mut move_defs: HashSet<RegId> = HashSet::new();
        let mut move_uses: HashSet<RegId> = HashSet::new();
        for &m in &move_set {
            move_defs.extend(defs_of(&func.blocks[bid as usize].insts[m].inst));
            move_uses.extend(uses_of(&func.blocks[bid as usize].insts[m]));
        }
        let mut conflict = false;
        for i in q_idx..max_move {
            if move_set.contains(&i) {
                continue;
            }
            let s = &func.blocks[bid as usize].insts[i];
            let sd = defs_of(&s.inst);
            let su = uses_of(s);
            if sd.iter().any(|r| move_defs.contains(r) || move_uses.contains(r))
                || su.iter().any(|r| move_defs.contains(r))
            {
                conflict = true;
                break;
            }
        }
        if conflict {
            continue;
        }

        let mut moved_indices: Vec<usize> = move_set.into_iter().collect();
        moved_indices.sort_unstable();
        let mut hoisted = Vec::with_capacity(moved_indices.len());
        for &m in moved_indices.iter().rev() {
            hoisted.push(func.blocks[bid as usize].insts.remove(m));
        }
        hoisted.reverse();
        func.blocks[bid as usize].insts.splice(q_idx..q_idx, hoisted);
        changed = true;
    }

    changed
}

fn is_slow_sfu(inst: &PtxInst<RegId>) -> bool {
    matches!(
        inst,
        PtxInst::Scalar {
            op: ScalarOp::DivF32
                | ScalarOp::DivF64
                | ScalarOp::DivFullF32
                | ScalarOp::DivApproxF32
                | ScalarOp::DivU32
                | ScalarOp::DivS32
                | ScalarOp::DivU64
                | ScalarOp::DivS64
                | ScalarOp::SqrtF32
                | ScalarOp::SqrtF64
                | ScalarOp::SqrtApproxF32
                | ScalarOp::RsqrtF32
                | ScalarOp::RsqrtFtzF32
                | ScalarOp::Ex2F32
                | ScalarOp::Ex2FtzF32
                | ScalarOp::Lg2F32
                | ScalarOp::Lg2FtzF32
                | ScalarOp::TanhF32,
            ..
        }
    )
}

/// Harvested from `ftlc/branches/placement.cpp` (`TestsBehindLoops`, `TestsBetweenLoops`, `TestRenewer`):
/// NVIDIA hardware provides `target.pred_reg_budget = 7` predicate registers (`P0..P6`).
/// When `> 5` `.pred` virtual registers are simultaneously live into a block (especially across a
/// loop), `ptxas` spills predicates via expensive `P2R`/`R2P` instructions.
/// Rematerializes cheap dominating integer comparisons (`setp.* p, x, imm_or_uniform`) right before
/// their use in the high-pressure block whenever `x` is already live there (zero extra GPR cost!).
pub fn rematerialize_predicates(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let live = Liveness::compute(func, cfg);
    let pred_limit = func.target.pred_reg_budget.saturating_sub(2); // 5 live preds -> trigger at >= 6.

    // Find all blocks where live-in `.pred` count exceeds `pred_limit`.
    let mut high_pressure_blocks: Vec<BlockId> = Vec::new();
    for &bid in &cfg.rpo {
        let live_preds = live.live_in[bid as usize]
            .iter_ones()
            .filter(|&r| func.regs[r].ty == PtxType::Pred)
            .count();
        if live_preds > pred_limit {
            high_pressure_blocks.push(bid);
        }
    }
    if high_pressure_blocks.is_empty() {
        return false;
    }

    // Collect single-def cheap integer `setp` comparisons eligible for rematerialization.
    let mut cheap_preds: HashMap<RegId, (BlockId, ScalarOp, Vec<Operand<RegId>>)> = HashMap::new();
    for &bid in &cfg.rpo {
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            if let PtxInst::Scalar { op, dst, srcs } = &s.inst
                && op.typing().int_order().is_some()
                && du.single_def[*dst as usize] == Some((bid, idx))
                && !func.regs[*dst as usize].pinned
                && srcs.iter().all(|o| match o {
                    Operand::Imm(_) => true,
                    Operand::Reg(r) => du.is_single_def(*r),
                    _ => false,
                })
            {
                cheap_preds.insert(*dst, (bid, *op, srcs.clone()));
            }
        }
    }
    if cheap_preds.is_empty() {
        return false;
    }

    let mut changed = false;
    for &bid in &high_pressure_blocks {
        if func.blocks[bid as usize].has_setmaxnreg() {
            continue;
        }
        // Rematerialize any cheap predicate used in `bid` whose defining block != `bid` and whose
        // operand register(s) are ALREADY live-in at `bid` (zero added GPR pressure!).
        let mut preds_used_here: Vec<(RegId, usize)> = Vec::new();
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.pinned_stmt {
                continue;
            }
            for r in uses_of(s) {
                if func.regs[r as usize].ty == PtxType::Pred
                    && let Some(&(def_b, _, ref srcs)) = cheap_preds.get(&r)
                    && def_b != bid
                    && cfg.dominates(def_b, bid)
                    && cfg.path_free_of_setmaxnreg(func, def_b, bid)
                    && !preds_used_here.iter().any(|&(pr, _)| pr == r)
                {
                    let all_already_live = srcs.iter().all(|o| match o {
                        Operand::Reg(x) => live.live_in[bid as usize].get(*x as usize),
                        Operand::Imm(_) => true,
                        _ => false,
                    });
                    if all_already_live {
                        preds_used_here.push((r, idx));
                    }
                }
            }
        }

        // Insert rematerialized `setp` right before the first use in `bid`, in descending index order.
        preds_used_here.sort_by(|a, b| b.1.cmp(&a.1));
        for (old_p, first_use_idx) in preds_used_here {
            let (_, op, srcs) = cheap_preds[&old_p].clone();
            let local_p = func.alloc_reg(PtxType::Pred);
            // Rewrite uses of `old_p` inside `bid` from `first_use_idx` onward.
            for s in &mut func.blocks[bid as usize].insts[first_use_idx..] {
                if !s.pinned_stmt {
                    rewrite_uses(s, &mut |r| if r == old_p { local_p } else { r });
                }
            }
            func.blocks[bid as usize].insts.insert(
                first_use_idx,
                OptInst::unguarded(PtxInst::Scalar { op, dst: local_p, srcs }),
            );
            changed = true;
        }
    }

    changed
}
