//! Memory load reuse, store-to-load forwarding, branch-hoisted loads, redundant store pruning,
//! and provably idle `bar.sync 0` barrier elimination (`#![forbid(unsafe_code)]`).
//!
//! Algorithms adapted from MIT-licensed `rysana-os/ftlc` (Copyright (c) 2026 Rysana, Inc.,
//! `src/cuda/ptx/memory/load_reuse.cpp` and `src/cuda/ptx/convergence/idle_barriers.cpp`),
//! generalized uniformly across all NVIDIA targets (`sm_80`..`sm_120a`).

use std::collections::HashSet;

use crate::codegen::inst::{Addr, Operand, PtxInst, Space};
use crate::codegen::ir::PtxType;
use crate::codegen::opt::analysis::DefUse;
use crate::codegen::opt::cfg::CfgInfo;
use crate::codegen::opt::ir::{
    BlockId, OptFunc, OptInst, RegId, defs_of, is_pure_inst, is_sync_or_collective,
    may_write_memory, mov_op_for,
};

/// Runs all memory reuse, branch-load hoisting, and provably-idle barrier pruning passes.
pub fn optimize_memory_and_barriers(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    changed |= reuse_loads_and_forward_stores(func, cfg);
    changed |= load_before_branches(func, cfg);
    changed |= drop_idle_barriers(func, cfg);
    changed
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MemEntry {
    space: Space,
    ty: PtxType,
    lanes: usize,
    base: Operand<RegId>,
    offset: i64,
    bytes: i64,
    vals: Vec<Operand<RegId>>,
}

impl MemEntry {
    fn same_loc(&self, space: Space, ty: PtxType, lanes: usize, addr: &Addr<RegId>) -> bool {
        self.space == space
            && self.ty == ty
            && self.lanes == lanes
            && self.base == addr.base
            && self.offset == addr.offset
    }

    fn references_reg(&self, r: RegId) -> bool {
        self.base == Operand::Reg(r) || self.vals.iter().any(|v| *v == Operand::Reg(r))
    }

    /// True when this entry is provably disjoint from a store at `(space, addr, store_bytes)`.
    fn provably_disjoint(&self, space: Space, addr: &Addr<RegId>, store_bytes: i64) -> bool {
        if self.space == Space::Param {
            return true;
        }
        // Distinct address spaces (`Global` vs `Shared`/`SharedCluster`) never alias in PTX.
        let self_shared = matches!(self.space, Space::Shared | Space::SharedCluster);
        let store_shared = matches!(space, Space::Shared | Space::SharedCluster);
        if self_shared != store_shared {
            return true;
        }
        // Same base register/symbol with non-overlapping constant byte intervals.
        if self.base == addr.base {
            return self.offset + self.bytes <= addr.offset || addr.offset + store_bytes <= self.offset;
        }
        false
    }
}

/// Intra-block redundant load elimination, store-to-load forwarding, and unchanged-store pruning
/// (adapted from `ftlc/memory/load_reuse.cpp` `MemberValues`).
pub fn reuse_loads_and_forward_stores(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    // Count total global stores so we never drop the sole global store (required by `audit_kernel_ir`).
    let mut global_store_count = 0usize;
    for b in &func.blocks {
        for s in &b.insts {
            if matches!(
                s.inst,
                PtxInst::Store { space: Space::Global, .. }
                    | PtxInst::TmaStore { .. }
                    | PtxInst::RedGlobal { .. }
                    | PtxInst::AtomGlobalCas { .. }
                    | PtxInst::AtomGlobalAddU32 { .. }
                    | PtxInst::StoreReleaseU32 { .. }
                    | PtxInst::TmaReduceAdd { .. }
            ) {
                global_store_count += 1;
            }
        }
    }

    const MAX_KNOWN: usize = 256;
    let mut changed = false;

    for &bid in &cfg.rpo {
        let mut known: Vec<MemEntry> = Vec::new();
        let mut idx = 0usize;

        while idx < func.blocks[bid as usize].insts.len() {
            let s = &func.blocks[bid as usize].insts[idx];
            if s.pinned_stmt {
                if may_write_memory(&s.inst) || is_sync_or_collective(&s.inst) {
                    known.retain(|e| e.space == Space::Param);
                }
                let defs = defs_of(&s.inst);
                if !defs.is_empty() {
                    known.retain(|e| !defs.iter().any(|&d| e.references_reg(d)));
                }
                idx += 1;
                continue;
            }

            let guarded = s.guard.is_some();
            let inst_copy = s.inst.clone();

            match &inst_copy {
                PtxInst::Load { space, ty, dst, addr } if !guarded => {
                    let lanes = dst.len();
                    let hit = known
                        .iter()
                        .rev()
                        .find(|e| e.same_loc(*space, *ty, lanes, addr))
                        .cloned();
                    if let Some(entry) = hit {
                        // Verify every destination register type matches the cached operand and has a valid `mov`.
                        let can_replace = dst.iter().zip(&entry.vals).all(|(&d, v)| {
                            let dty = func.regs[d as usize].ty;
                            mov_op_for(dty).is_some()
                                && match v {
                                    Operand::Reg(sr) => func.regs[*sr as usize].ty == dty,
                                    Operand::Imm(_) => dty != PtxType::Pred,
                                    _ => false,
                                }
                        });
                        if can_replace {
                            let movs: Vec<OptInst> = dst
                                .iter()
                                .zip(&entry.vals)
                                .map(|(&d, v)| {
                                    OptInst::unguarded(PtxInst::Scalar {
                                        op: mov_op_for(func.regs[d as usize].ty).unwrap(),
                                        dst: d,
                                        srcs: vec![v.clone()],
                                    })
                                })
                                .collect();
                            let count = movs.len();
                            func.blocks[bid as usize].insts.splice(idx..=idx, movs);
                            // Invalidate entries overwritten by `dst`.
                            known.retain(|e| !dst.iter().any(|&d| e.references_reg(d)));
                            changed = true;
                            idx += count;
                            continue;
                        }
                    }

                    // Invalidate entries referencing overwritten `dst` registers, then cache this load.
                    known.retain(|e| !dst.iter().any(|&d| e.references_reg(d)));
                    if known.len() >= MAX_KNOWN {
                        known.drain(..MAX_KNOWN / 2);
                    }
                    let bytes = i64::from(ty.bytes()) * (lanes as i64);
                    known.push(MemEntry {
                        space: *space,
                        ty: *ty,
                        lanes,
                        base: addr.base.clone(),
                        offset: addr.offset,
                        bytes,
                        vals: dst.iter().map(|&r| Operand::Reg(r)).collect(),
                    });
                }
                PtxInst::Store { space, ty, addr, src } if !guarded => {
                    let lanes = src.len();
                    let bytes = i64::from(ty.bytes()) * (lanes as i64);
                    // `drop_unchanged_stores`: if the exact value was just loaded/stored here with
                    // no intervening write/sync, drop the redundant store (keep >= 1 global store).
                    let unchanged = known
                        .iter()
                        .rev()
                        .find(|e| e.same_loc(*space, *ty, lanes, addr))
                        .is_some_and(|e| e.vals == *src);
                    if unchanged && (*space != Space::Global || global_store_count > 1) {
                        func.blocks[bid as usize].insts.remove(idx);
                        if *space == Space::Global {
                            global_store_count -= 1;
                        }
                        changed = true;
                        continue;
                    }
                    // Invalidate any potentially aliasing entries in `known`.
                    known.retain(|e| e.provably_disjoint(*space, addr, bytes));
                    if known.len() >= MAX_KNOWN {
                        known.drain(..MAX_KNOWN / 2);
                    }
                    known.push(MemEntry {
                        space: *space,
                        ty: *ty,
                        lanes,
                        base: addr.base.clone(),
                        offset: addr.offset,
                        bytes,
                        vals: src.clone(),
                    });
                }
                _ => {
                    if may_write_memory(&inst_copy) || is_sync_or_collective(&inst_copy) {
                        known.retain(|e| e.space == Space::Param);
                    }
                    let defs = defs_of(&inst_copy);
                    if !defs.is_empty() {
                        known.retain(|e| !defs.iter().any(|&d| e.references_reg(d)));
                    }
                }
            }
            idx += 1;
        }
    }

    changed
}

/// Harvested from `ftlc/memory/load_reuse.cpp` (`LoadsOfAllWays` / `load_before_branches`):
/// If a block `B` branches into two exclusive arms `S0, S1` (each with `preds == [B]`, same
/// `setmaxnreg` segment) and BOTH arms execute an identical unguarded `Load` before any memory
/// write, barrier, or address redef, hoists one shared `Load` into `B` before the branch!
pub fn load_before_branches(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    for &bid in &cfg.rpo {
        if func.blocks[bid as usize].succs.len() != 2
            || func.blocks[bid as usize].has_setmaxnreg()
            || func.blocks[bid as usize].has_nounroll()
        {
            continue;
        }
        let s0 = func.blocks[bid as usize].succs[0];
        let s1 = func.blocks[bid as usize].succs[1];
        if s0 == s1 || s0 == bid || s1 == bid {
            continue;
        }
        if func.blocks[s0 as usize].preds.as_slice() != [bid]
            || func.blocks[s1 as usize].preds.as_slice() != [bid]
            || !cfg.same_budget_segment(bid, s0)
            || !cfg.same_budget_segment(bid, s1)
            || func.blocks[s0 as usize].has_setmaxnreg()
            || func.blocks[s1 as usize].has_setmaxnreg()
        {
            continue;
        }

        // Collect clean leading loads in each arm (stopping at first write/sync/redef).
        let find_leading_loads = |arm: BlockId| -> Vec<(usize, Space, PtxType, Vec<RegId>, Addr<RegId>)> {
            let mut out = Vec::new();
            let mut arm_defs: HashSet<RegId> = HashSet::new();
            for (i, s) in func.blocks[arm as usize].insts.iter().enumerate() {
                if s.pinned_stmt || may_write_memory(&s.inst) || is_sync_or_collective(&s.inst) {
                    break;
                }
                if s.guard.is_none()
                    && let PtxInst::Load { space, ty, dst, addr } = &s.inst
                    && dst.len() == 1
                {
                    let base_ready = match &addr.base {
                        Operand::Symbol(_) => true,
                        Operand::Reg(r) => {
                            !arm_defs.contains(r)
                                && du.single_def[*r as usize]
                                    .is_some_and(|(db, _)| cfg.dominates(db, bid))
                        }
                        _ => false,
                    };
                    if base_ready {
                        out.push((i, *space, *ty, dst.clone(), addr.clone()));
                    }
                }
                for d in defs_of(&s.inst) {
                    arm_defs.insert(d);
                }
            }
            out
        };

        let l0 = find_leading_loads(s0);
        let l1 = find_leading_loads(s1);
        if l0.is_empty() || l1.is_empty() {
            continue;
        }

        let mut hoisted_count = 0usize;
        const MAX_HOIST_PER_BRANCH: usize = 4;
        for (i0, sp0, ty0, dst0, addr0) in &l0 {
            if hoisted_count >= MAX_HOIST_PER_BRANCH {
                break;
            }
            let Some((i1, _, _, dst1, _)) = l1.iter().find(|(_, sp1, ty1, dst1, addr1)| {
                sp1 == sp0
                    && ty1 == ty0
                    && dst1.len() == dst0.len()
                    && addr1 == addr0
                    && func.regs[dst0[0] as usize].ty == func.regs[dst1[0] as usize].ty
            }) else {
                continue;
            };
            let dty = func.regs[dst0[0] as usize].ty;
            let Some(mov_op) = mov_op_for(dty) else { continue };
            let hoisted_reg = func.alloc_reg(dty);
            let b_len = func.blocks[bid as usize].insts.len();
            let insert_at = if func.blocks[bid as usize].terminator().is_some() {
                b_len - 1
            } else {
                b_len
            };
            func.blocks[bid as usize].insts.insert(
                insert_at,
                OptInst::unguarded(PtxInst::Load {
                    space: *sp0,
                    ty: *ty0,
                    dst: vec![hoisted_reg],
                    addr: addr0.clone(),
                }),
            );
            func.blocks[s0 as usize].insts[*i0].inst = PtxInst::Scalar {
                op: mov_op,
                dst: dst0[0],
                srcs: vec![Operand::Reg(hoisted_reg)],
            };
            func.blocks[s1 as usize].insts[*i1].inst = PtxInst::Scalar {
                op: mov_op,
                dst: dst1[0],
                srcs: vec![Operand::Reg(hoisted_reg)],
            };
            hoisted_count += 1;
            changed = true;
        }
    }

    changed
}

/// Harvested from `ftlc/convergence/idle_barriers.cpp` (`IdleBarriers`):
/// Eliminates provably redundant unguarded `bar.sync 0;` barriers outside loops when EVERY
/// path on one side (either from kernel entry / prior `bar.sync 0`, OR to kernel exit / next
/// `bar.sync 0`) executes ZERO memory accesses (other than read-only `.param`), zero atomics,
/// zero collectives, zero fences, and zero async/tensor-core operations.
///
/// Strictly leaves named `barrier.sync`, `bar.sync id != 0`, `mbarrier.*`, cluster barriers,
/// `tcgen05`, `wgmma`, `cp.async`, `TMA`, and `sync_check` ring kernels completely intact!
/// Formally proven sound in `rust/lean/Rime/Ptx/Opt.lean` (`idle_barrier_elim_sound`).
pub fn drop_idle_barriers(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    if func.has_rings || cfg.has_setmaxnreg {
        return false;
    }

    // 1. Collect all plain CTA `bar.sync 0;` barriers; bail if any non-`bar.sync 0` barrier,
    //    mbarrier, cluster barrier, or async/TMA/WGMMA/tcgen05 op exists in the kernel.
    let mut barriers: Vec<(BlockId, usize)> = Vec::new();
    for &bid in &cfg.rpo {
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            match &s.inst {
                PtxInst::BarSync { id: 0, threads: None, aligned: true }
                    if s.guard.is_none() && !s.pinned_stmt =>
                {
                    barriers.push((bid, idx));
                }
                PtxInst::BarSync { .. }
                | PtxInst::MbarInit { .. }
                | PtxInst::MbarArrive { .. }
                | PtxInst::MbarTryWait { .. }
                | PtxInst::ClusterArrive
                | PtxInst::ClusterWait
                | PtxInst::TmaLoad { .. }
                | PtxInst::TmaStore { .. }
                | PtxInst::TmaReduceAdd { .. }
                | PtxInst::BulkLoad { .. }
                | PtxInst::BulkCommit
                | PtxInst::BulkWait { .. }
                | PtxInst::CpAsync { .. }
                | PtxInst::CpAsyncCommit
                | PtxInst::CpAsyncWait { .. }
                | PtxInst::CpAsyncMbarArrive { .. }
                | PtxInst::WgmmaFence
                | PtxInst::WgmmaMma { .. }
                | PtxInst::WgmmaCommit
                | PtxInst::WgmmaWait { .. }
                | PtxInst::Tcgen05Alloc { .. }
                | PtxInst::Tcgen05Relinquish { .. }
                | PtxInst::Tcgen05Dealloc { .. }
                | PtxInst::Tcgen05Fence { .. }
                | PtxInst::Tcgen05Mma { .. }
                | PtxInst::Tcgen05Commit { .. }
                | PtxInst::Tcgen05Cp { .. }
                | PtxInst::Tcgen05Ld { .. }
                | PtxInst::Tcgen05St { .. }
                | PtxInst::Tcgen05Wait { .. }
                | PtxInst::ClcTryCancel { .. } => return false,
                _ => {}
            }
        }
    }
    if barriers.is_empty() {
        return false;
    }

    // 2. Require all `bar.sync 0` blocks to be totally ordered by dominance (no divergent sibling barriers).
    for &(a, _) in &barriers {
        for &(b, _) in &barriers {
            if !cfg.dominates(a, b) && !cfg.dominates(b, a) {
                return false;
            }
        }
    }

    // 3. Sequentially delete ONE idle non-loop `bar.sync 0` at a time against the live mutated CFG
    //    so two consecutive barriers separating communicating regions (`st.shared -> bar -> arith ->
    //    bar -> ld.shared`) can NEVER both be removed; at least one synchronization cut ALWAYS survives!
    let mut changed = false;
    loop {
        let mut removed_one = false;
        'scan: for &bid in &cfg.rpo {
            if cfg.loop_depth[bid as usize] > 0 {
                continue;
            }
            let len = func.blocks[bid as usize].insts.len();
            for idx in 0..len {
                let s = &func.blocks[bid as usize].insts[idx];
                if !s.pinned_stmt
                    && is_plain_bar_sync_0(s)
                    && (side_is_quiet(func, bid, idx, true) || side_is_quiet(func, bid, idx, false))
                {
                    func.blocks[bid as usize].insts.remove(idx);
                    removed_one = true;
                    changed = true;
                    break 'scan;
                }
            }
        }
        if !removed_one {
            break;
        }
    }
    changed
}

fn is_plain_bar_sync_0(s: &OptInst) -> bool {
    s.guard.is_none() && matches!(s.inst, PtxInst::BarSync { id: 0, threads: None, aligned: true })
}

/// True iff `s` has zero inter-thread observable memory or synchronization effects.
fn is_quiet_for_barrier(s: &OptInst) -> bool {
    is_pure_inst(&s.inst)
        || matches!(
            s.inst,
            PtxInst::Load { space: Space::Param, .. }
                | PtxInst::Bra { .. }
                | PtxInst::Ret
                | PtxInst::NoUnroll
        )
}

fn side_is_quiet(func: &OptFunc, start_b: BlockId, start_i: usize, forward: bool) -> bool {
    let mut seen = vec![false; func.blocks.len()];
    let mut work: Vec<BlockId> = Vec::new();

    let scan_block = |b: BlockId, from: usize, work: &mut Vec<BlockId>, seen: &mut [bool]| -> bool {
        let insts = &func.blocks[b as usize].insts;
        if forward {
            for s in &insts[from..] {
                if is_plain_bar_sync_0(s) {
                    return true;
                }
                if !is_quiet_for_barrier(s) {
                    return false;
                }
            }
            for &succ in &func.blocks[b as usize].succs {
                if !seen[succ as usize] {
                    seen[succ as usize] = true;
                    work.push(succ);
                }
            }
        } else {
            for s in insts[..from].iter().rev() {
                if is_plain_bar_sync_0(s) {
                    return true;
                }
                if !is_quiet_for_barrier(s) {
                    return false;
                }
            }
            for &pred in &func.blocks[b as usize].preds {
                if !seen[pred as usize] {
                    seen[pred as usize] = true;
                    work.push(pred);
                }
            }
        }
        true
    };

    let init_pos = if forward { start_i + 1 } else { start_i };
    if !scan_block(start_b, init_pos, &mut work, &mut seen) {
        return false;
    }
    while let Some(b) = work.pop() {
        let pos = if forward { 0 } else { func.blocks[b as usize].insts.len() };
        if !scan_block(b, pos, &mut work, &mut seen) {
            return false;
        }
    }
    true
}
