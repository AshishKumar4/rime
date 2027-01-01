//! Register coalescing, loop-register sharing, unified MMA accumulator hoisting (`set_sums_early`),
//! synthetic temporary compaction, and 16-bit half-register narrowing (`HalfRegisters`)
//! (`#![forbid(unsafe_code)]`).
//!
//! Algorithms adapted from MIT-licensed `rysana-os/ftlc` (Copyright (c) 2026 Rysana, Inc.,
//! `src/cuda/ptx/emit/{coalesce,emit_registers,half_registers}.cpp`), generalized across ALL
//! NVIDIA targets (`sm_80`..`sm_120a`) on typed `PtxInst` IR:
//! - `set_sums_early` covers `mma.sync` (Ampere/Ada/`sm_120a`), `wgmma.mma_async` (Hopper), AND
//!   `tcgen05.mma` (Blackwell) uniformly via [`RegInfo::is_mma_acc`]!
//! - `coalesce_registers` performs exact bitvector liveness + interference-graph coalescing
//!   respecting `PtxType`, `setmaxnreg` segments, WGMMA/TMA/ring pins, and SMEM descriptor hygiene!
//! - `narrow_half_registers` narrows eligible 32-bit half-value webs cleanly to `.u16` (`mov.u16`,
//!   `selp.u16`, `cvt.u16.u32`).

use std::collections::{HashMap, HashSet};

use crate::codegen::inst::{Imm, Operand, PtxInst, ScalarOp, Space};
use crate::codegen::ir::PtxType;
use crate::codegen::opt::analysis::{BitSet, Liveness};
use crate::codegen::opt::cfg::CfgInfo;
use crate::codegen::opt::ir::{
    BlockId, OptFunc, OptInst, RegBudgetSeg, RegId, as_same_type_copy, defs_of, is_mov_op,
    rewrite_all_regs, uses_of, visit_defs, visit_uses,
};

/// Runs unified MMA accumulator hoisting, loop-register sharing, 16-bit half-register narrowing,
/// interference-graph copy coalescing, and synthetic temporary compaction.
pub fn optimize_registers(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    changed |= set_sums_early(func, cfg);
    changed |= share_loop_registers(func, cfg);
    changed |= narrow_half_registers(func, cfg);
    changed |= coalesce_registers(func, cfg);
    changed |= compact_synthetic_temps(func, cfg);
    changed
}

/// Harvested from `ftlc/emit/coalesce.cpp:23-55` (`set_sums_early`), generalized uniformly across
/// ALL MMA families (`mma.sync`, `wgmma.mma_async`, `tcgen05.mma`):
/// Hoists identical constant initializations (`mov.{f32,u32,b32,u64} acc, imm`) of MMA
/// accumulator/descriptor registers out of exclusive diamond arms (`preds == [B]`) into the
/// dominating predecessor `B` before the branch so `ptxas` keeps MMA register groups contiguous!
pub fn set_sums_early(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let has_mma = func.regs.iter().any(|r| r.is_mma_acc);
    if !has_mma {
        return false;
    }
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

        let first_inits = |arm: BlockId| -> HashMap<RegId, (usize, ScalarOp, Imm)> {
            let mut inits = HashMap::new();
            let mut touched: HashSet<RegId> = HashSet::new();
            for (idx, s) in func.blocks[arm as usize].insts.iter().enumerate() {
                if s.guard.is_none()
                    && !s.pinned_stmt
                    && let PtxInst::Scalar { op, dst, srcs } = &s.inst
                    && is_mov_op(*op)
                    && let [Operand::Imm(imm)] = srcs.as_slice()
                    && func.regs[*dst as usize].is_mma_acc
                    && !touched.contains(dst)
                {
                    inits.insert(*dst, (idx, *op, *imm));
                }
                for r in defs_of(&s.inst).into_iter().chain(uses_of(s)) {
                    touched.insert(r);
                }
            }
            inits
        };

        let m0 = first_inits(s0);
        let m1 = first_inits(s1);
        if m0.is_empty() || m1.is_empty() {
            continue;
        }

        let mut pairs: Vec<(RegId, usize, usize, ScalarOp, Imm)> = Vec::new();
        for (&acc, &(i0, op0, imm0)) in &m0 {
            if let Some(&(i1, op1, imm1)) = m1.get(&acc)
                && op0 == op1
                && imm0 == imm1
            {
                pairs.push((acc, i0, i1, op0, imm0));
            }
        }
        if pairs.is_empty() {
            continue;
        }
        // Sort deterministically by `(i0)` so hoisted order matches arm 0.
        pairs.sort_by_key(|p| p.1);

        // Verify none of the hoisted `acc` regs are read by `B`'s terminator (branch predicate!).
        let term_uses: Vec<RegId> = func.blocks[bid as usize]
            .terminator()
            .map(uses_of)
            .unwrap_or_default();
        pairs.retain(|(acc, _, _, _, _)| !term_uses.contains(acc));
        if pairs.is_empty() {
            continue;
        }

        let mut drop0: Vec<usize> = pairs.iter().map(|p| p.1).collect();
        let mut drop1: Vec<usize> = pairs.iter().map(|p| p.2).collect();
        drop0.sort_unstable();
        drop1.sort_unstable();
        for i in drop0.into_iter().rev() {
            func.blocks[s0 as usize].insts.remove(i);
        }
        for i in drop1.into_iter().rev() {
            func.blocks[s1 as usize].insts.remove(i);
        }

        let hoisted: Vec<OptInst> = pairs
            .into_iter()
            .map(|(acc, _, _, op, imm)| {
                OptInst::unguarded(PtxInst::Scalar { op, dst: acc, srcs: vec![Operand::Imm(imm)] })
            })
            .collect();
        let b_len = func.blocks[bid as usize].insts.len();
        let insert_at = if func.blocks[bid as usize].terminator().is_some() { b_len - 1 } else { b_len };
        func.blocks[bid as usize].insts.splice(insert_at..insert_at, hoisted);
        changed = true;
    }

    changed
}

/// Harvested from `ftlc/emit/emit_registers.cpp` (`share_loop_registers`):
/// In a simple loop latch, when `next = op(...)` is immediately copied back into the loop-carried
/// register via `mov phi_r, next` (with no intervening read/write of `phi_r` and `next` dead
/// afterwards), writes `phi_r` directly at `op(...)` and deletes the latch `mov`!
pub fn share_loop_registers(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    if cfg.loops.is_empty() {
        return false;
    }
    let live = Liveness::compute(func, cfg);
    let mut changed = false;

    for lp in &cfg.loops {
        if lp.latches.len() != 1 {
            continue;
        }
        let latch = lp.latches[0];
        if func.blocks[latch as usize].has_setmaxnreg() {
            continue;
        }

        let mut idx = func.blocks[latch as usize].insts.len();
        while idx > 0 {
            idx -= 1;
            let s = &func.blocks[latch as usize].insts[idx];
            if s.pinned_stmt {
                continue;
            }
            let Some((phi_r, next_r)) = as_same_type_copy(s, &func.regs) else {
                continue;
            };
            if phi_r == next_r
                || func.regs[phi_r as usize].pinned
                || func.regs[next_r as usize].pinned
                || func.regs[phi_r as usize].is_smem_desc != func.regs[next_r as usize].is_smem_desc
            {
                continue;
            }
            // Ensure `next_r` is NOT live after `idx` (neither later in `latch` nor in `live_out[latch]`).
            if live.live_out[latch as usize].get(next_r as usize) {
                continue;
            }
            let next_used_after = func.blocks[latch as usize].insts[(idx + 1)..]
                .iter()
                .any(|after| uses_of(after).contains(&next_r));
            if next_used_after {
                continue;
            }

            // Walk backward in `latch` to find the single unguarded definition of `next_r`,
            // verifying `phi_r` is NEVER read or written in `(def_idx + 1)..idx` and `next_r` is
            // never read/written outside `def_idx` and `idx`.
            let mut def_idx = None;
            let mut blocked = false;
            for k in (0..idx).rev() {
                let st = &func.blocks[latch as usize].insts[k];
                let d = defs_of(&st.inst);
                let u = uses_of(st);
                if d.contains(&next_r) {
                    if st.guard.is_none() && !st.pinned_stmt && d.len() == 1 && !matches!(st.inst, PtxInst::WgmmaMma { .. }) {
                        def_idx = Some(k);
                    } else {
                        blocked = true;
                    }
                    break;
                }
                if d.contains(&phi_r) || u.contains(&phi_r) || u.contains(&next_r) {
                    blocked = true;
                    break;
                }
            }
            let Some(di) = def_idx else { continue };
            if blocked {
                continue;
            }
            // Rewrite `def` of `next_r` at `di` to define `phi_r` directly and remove the latch `mov`.
            let def_s = &mut func.blocks[latch as usize].insts[di];
            def_s.inst = def_s.inst.map_regs(&mut |access, &r| {
                if matches!(access, crate::codegen::inst::Access::Def) && r == next_r {
                    phi_r
                } else {
                    r
                }
            });
            func.blocks[latch as usize].insts.remove(idx);
            changed = true;
        }
    }

    changed
}

struct CopyEdge {
    block: BlockId,
    inst: usize,
    dst: RegId,
    src: RegId,
    depth: u32,
}

/// Harvested from `ftlc/emit/coalesce.cpp` (`Coalescer`):
/// Full liveness + bitvector interference-graph register coalescing over all same-type copies,
/// prioritized by descending loop depth. Strictly respects `PtxType`, `setmaxnreg` segments,
/// pinned registers (WGMMA tuples, TMA maps, `sync_check` rings), and SMEM descriptor hygiene.
pub fn coalesce_registers(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    const MAX_COALESCE_REGS: usize = 4096;

    let mut copies: Vec<CopyEdge> = Vec::new();
    let mut dense = vec![-1i32; func.regs.len()];
    let mut names: Vec<RegId> = Vec::new();

    for &bid in &cfg.rpo {
        let depth = cfg.loop_depth[bid as usize];
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.pinned_stmt {
                continue;
            }
            let Some((dst, src)) = as_same_type_copy(s, &func.regs) else {
                continue;
            };
            if dst == src {
                continue;
            }
            let di = &func.regs[dst as usize];
            let si = &func.regs[src as usize];
            if di.pinned || si.pinned || di.is_smem_desc != si.is_smem_desc {
                continue;
            }
            for r in [dst, src] {
                if dense[r as usize] < 0 {
                    if names.len() >= MAX_COALESCE_REGS {
                        break;
                    }
                    dense[r as usize] = names.len() as i32;
                    names.push(r);
                }
            }
            if dense[dst as usize] >= 0 && dense[src as usize] >= 0 {
                copies.push(CopyEdge { block: bid, inst: idx, dst, src, depth });
            }
        }
    }
    if copies.is_empty() {
        return false;
    }

    let n = names.len();
    let (adj, segs) = build_interference_for_subset(func, cfg, &dense, n, Some(&copies));

    // Sort copies by descending loop depth so hot-loop copies coalesce first.
    copies.sort_by(|a, b| b.depth.cmp(&a.depth).then(a.block.cmp(&b.block)).then(a.inst.cmp(&b.inst)));

    let mut uf = CoalesceUf::new(n, adj, segs);
    let mut any_merged = false;

    for c in &copies {
        let da = dense[c.dst as usize] as usize;
        let db = dense[c.src as usize] as usize;
        let ra = uf.find(da);
        let rb = uf.find(db);
        if ra == rb {
            any_merged = true;
            continue;
        }
        let reg_a = names[ra];
        let reg_b = names[rb];
        if func.regs[reg_a as usize].ty != func.regs[reg_b as usize].ty {
            continue;
        }
        if !segments_compatible(uf.seg[ra], uf.seg[rb], cfg.has_setmaxnreg) {
            continue;
        }
        if uf.interferes(ra, rb) {
            continue;
        }
        // Prefer keeping non-synthetic original register names as canonical leader!
        let (keep, drop) = pick_canonical_leader(ra, rb, &names, &func.regs);
        uf.merge(keep, drop);
        any_merged = true;
    }

    if !any_merged {
        return false;
    }

    // Build replacement map and rewrite all instructions, removing coalesced self-copies.
    let mut map: Vec<RegId> = (0..func.regs.len() as RegId).collect();
    for (d_idx, &orig_r) in names.iter().enumerate() {
        let leader = uf.find(d_idx);
        map[orig_r as usize] = names[leader];
    }

    let mut changed = false;
    for b in &mut func.blocks {
        let mut keep = vec![true; b.insts.len()];
        for (i, s) in b.insts.iter_mut().enumerate() {
            if !s.pinned_stmt {
                changed |= rewrite_all_regs(s, &mut |r| map[r as usize]);
                if let Some((d, sr)) = as_same_type_copy(s, &func.regs)
                    && d == sr
                {
                    keep[i] = false;
                    changed = true;
                }
            }
        }
        if keep.iter().any(|&k| !k) {
            let mut idx = 0;
            b.insts.retain(|_| {
                let k = keep[idx];
                idx += 1;
                k
            });
        }
    }
    changed
}

/// Compacts non-interfering synthetic `%opt_*` registers of identical `(PtxType, RegBudgetSeg)`
/// into minimal slots using greedy interference-graph merging so web splitting and rematerialization
/// never bloat virtual register counts for `ptxas`.
pub fn compact_synthetic_temps(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    const MAX_SYNTH: usize = 2048;
    let mut dense = vec![-1i32; func.regs.len()];
    let mut names: Vec<RegId> = Vec::new();
    let mut used = vec![false; func.regs.len()];
    for b in &func.blocks {
        for s in &b.insts {
            visit_uses(s, &mut |r| used[r as usize] = true);
            visit_defs(&s.inst, &mut |r, _| used[r as usize] = true);
        }
    }
    for (r_idx, info) in func.regs.iter().enumerate() {
        if used[r_idx] && info.is_synthetic() && !info.pinned && !info.is_smem_desc && !info.is_mma_acc {
            if names.len() >= MAX_SYNTH {
                break;
            }
            dense[r_idx] = names.len() as i32;
            names.push(r_idx as RegId);
        }
    }
    if names.len() < 2 {
        return false;
    }

    let n = names.len();
    let (adj, segs) = build_interference_for_subset(func, cfg, &dense, n, None);

    // Group synthetic regs by `(PtxType, RegBudgetSeg)` and greedily color each group.
    let mut by_class: HashMap<(PtxType, u8), Vec<usize>> = HashMap::new();
    for i in 0..n {
        let ty = func.regs[names[i] as usize].ty;
        by_class.entry((ty, segs[i])).or_default().push(i);
    }

    let mut map: Vec<RegId> = (0..func.regs.len() as RegId).collect();
    let mut any_compacted = false;

    for (_, group) in by_class {
        if group.len() < 2 {
            continue;
        }
        // Each color slot tracks `(canonical_reg, interference_union_of_members)`.
        let mut slots: Vec<(RegId, BitSet)> = Vec::new();
        for &d_idx in &group {
            let r = names[d_idx];
            if let Some((canon, slot_adj)) = slots.iter_mut().find(|(_, sa)| !sa.get(d_idx)) {
                slot_adj.union_with(&adj[d_idx]);
                slot_adj.set(d_idx);
                if *canon != r {
                    map[r as usize] = *canon;
                    any_compacted = true;
                }
            } else {
                let mut sa = adj[d_idx].clone();
                sa.set(d_idx);
                slots.push((r, sa));
            }
        }
    }

    if !any_compacted {
        return false;
    }

    for b in &mut func.blocks {
        for s in &mut b.insts {
            if !s.pinned_stmt {
                rewrite_all_regs(s, &mut |r| map[r as usize]);
            }
        }
    }
    true
}

/// Builds exact bitvector interference matrix and `setmaxnreg` segment bitmasks for a subset of
/// registers indexed by `dense` (`dense[reg] >= 0`).
fn build_interference_for_subset(
    func: &OptFunc,
    cfg: &CfgInfo,
    dense: &[i32],
    n: usize,
    copies: Option<&[CopyEdge]>,
) -> (Vec<BitSet>, Vec<u8>) {
    let nb = func.blocks.len();
    let mut gen = vec![BitSet::new(n); nb];
    let mut kill = vec![BitSet::new(n); nb];
    let mut seg_mask = vec![0u8; n];

    let seg_bit = |seg: RegBudgetSeg| -> u8 {
        match (seg.after_dec, seg.after_inc) {
            (false, false) => 1,
            (true, false) => 2,
            (false, true) => 4,
            (true, true) => 6,
        }
    };

    for b in &func.blocks {
        if !cfg.is_reachable(b.id) {
            continue;
        }
        let bi = b.id as usize;
        let sb = seg_bit(cfg.segments[bi]);
        let (g, k) = (&mut gen[bi], &mut kill[bi]);
        for s in &b.insts {
            visit_uses(s, &mut |r| {
                let d = dense[r as usize];
                if d >= 0 {
                    seg_mask[d as usize] |= sb;
                    if !k.get(d as usize) {
                        g.set(d as usize);
                    }
                }
            });
            let guarded = s.guard.is_some();
            visit_defs(&s.inst, &mut |r, is_upd| {
                let d = dense[r as usize];
                if d >= 0 {
                    seg_mask[d as usize] |= sb;
                    if guarded || is_upd {
                        if !k.get(d as usize) {
                            g.set(d as usize);
                        }
                    } else {
                        k.set(d as usize);
                    }
                }
            });
        }
    }

    let mut live_in = gen;
    let mut live_out = vec![BitSet::new(n); nb];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            let bi = b as usize;
            for &s in &func.blocks[bi].succs {
                let s_in = live_in[s as usize].clone();
                live_out[bi].union_with(&s_in);
            }
            let out_clone = live_out[bi].clone();
            if live_in[bi].union_diff(&out_clone, &kill[bi]) {
                changed = true;
            }
        }
    }

    // Build symmetric interference graph walking each block backwards.
    let mut adj = vec![BitSet::new(n); n];
    let mut live_now = BitSet::new(n);

    // Build fast lookup for copy instructions when provided so `mov dst, src` does not add a
    // spurious edge `(dst, src)`.
    let copy_lookup: HashMap<(BlockId, usize), usize> = copies
        .map(|cs| {
            cs.iter()
                .map(|c| ((c.block, c.inst), dense[c.src as usize] as usize))
                .collect()
        })
        .unwrap_or_default();

    for &b in cfg.rpo.iter().rev() {
        let bi = b as usize;
        live_now.clear_all();
        live_now.union_with(&live_out[bi]);

        for idx in (0..func.blocks[bi].insts.len()).rev() {
            let s = &func.blocks[bi].insts[idx];
            let copy_src = copy_lookup.get(&(b, idx)).copied();
            let mut stmt_defs: Vec<usize> = Vec::new();
            visit_defs(&s.inst, &mut |r, _| {
                let d = dense[r as usize];
                if d >= 0 && !stmt_defs.contains(&(d as usize)) {
                    stmt_defs.push(d as usize);
                }
            });
            for &d in &stmt_defs {
                // Every currently live variable interferes with `d` (except `copy_src` on `mov d, src`).
                for lv in live_now.iter_ones() {
                    if lv != d && Some(lv) != copy_src {
                        adj[d].set(lv);
                        adj[lv].set(d);
                    }
                }
                for &other_d in &stmt_defs {
                    if other_d != d {
                        adj[d].set(other_d);
                        adj[other_d].set(d);
                    }
                }
            }
            if s.guard.is_none() {
                visit_defs(&s.inst, &mut |r, is_upd| {
                    if !is_upd {
                        let d = dense[r as usize];
                        if d >= 0 {
                            live_now.clear(d as usize);
                        }
                    }
                });
            }
            visit_uses(s, &mut |r| {
                let d = dense[r as usize];
                if d >= 0 {
                    live_now.set(d as usize);
                }
            });
            if s.guard.is_some() {
                for &d in &stmt_defs {
                    live_now.set(d);
                }
            }
        }
    }

    (adj, seg_mask)
}

struct CoalesceUf {
    parent: Vec<usize>,
    members: Vec<Vec<usize>>,
    adj: Vec<BitSet>,
    seg: Vec<u8>,
}

impl CoalesceUf {
    fn new(n: usize, adj: Vec<BitSet>, seg: Vec<u8>) -> Self {
        Self {
            parent: (0..n).collect(),
            members: (0..n).map(|i| vec![i]).collect(),
            adj,
            seg,
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = self.parent[x];
        }
        x
    }

    fn interferes(&self, a: usize, b: usize) -> bool {
        self.members[b].iter().any(|&m| self.adj[a].get(m))
            || self.members[a].iter().any(|&m| self.adj[b].get(m))
    }

    fn merge(&mut self, keep: usize, drop: usize) {
        let drop_adj = self.adj[drop].clone();
        self.adj[keep].union_with(&drop_adj);
        let mut drop_members = std::mem::take(&mut self.members[drop]);
        self.members[keep].append(&mut drop_members);
        self.seg[keep] |= self.seg[drop];
        self.parent[drop] = keep;
    }
}

fn segments_compatible(sa: u8, sb: u8, has_setmaxnreg: bool) -> bool {
    if !has_setmaxnreg {
        return true;
    }
    // Never merge a register used after `setmaxnreg.dec` (bit 2) with one used after `setmaxnreg.inc` (bit 4).
    let combined = sa | sb;
    (combined & 2) == 0 || (combined & 4) == 0
}

fn pick_canonical_leader(
    a: usize,
    b: usize,
    names: &[RegId],
    regs: &[crate::codegen::opt::ir::RegInfo],
) -> (usize, usize) {
    let ra = names[a];
    let rb = names[b];
    let sa = regs[ra as usize].is_synthetic();
    let sb = regs[rb as usize].is_synthetic();
    match (sa, sb) {
        (false, true) => (a, b),
        (true, false) => (b, a),
        _ => {
            if ra <= rb { (a, b) } else { (b, a) }
        }
    }
}

/// Harvested from `ftlc/emit/half_registers.cpp` (`HalfRegisters`):
/// Identifies `.u32`/`.b32` register webs that ONLY ever hold 16-bit half values (created via
/// `cvt.u32.u16`, `and.b32 ..., 0xFFFF`, `ld.*.u16`, `mov` small imm, `selp.{b32,u32}` and
/// consumed only by `cvt.u16.u32`, `st.*.u16`, `mov`, `selp`) and narrows them directly to `.u16`
/// (`mov.u16`, `selp.u16`, `cvt.u16.u32`), cutting 32-bit register pressure and eliminating
/// redundant 16↔32-bit conversions!
pub fn narrow_half_registers(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let nr = func.regs.len();
    let mut parent: Vec<usize> = (0..nr).collect();
    let mut bad = vec![false; nr];
    let mut wanted = vec![false; nr];

    for (r, info) in func.regs.iter().enumerate() {
        if !matches!(info.ty, PtxType::U32 | PtxType::B32)
            || info.pinned
            || info.is_mma_acc
            || info.is_smem_desc
            || info.is_tma_map
        {
            bad[r] = true;
        }
    }

    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            let p = parent[x];
            parent[x] = parent[p];
            x = parent[x];
        }
        x
    };
    let unite = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    };

    for &bid in &cfg.rpo {
        for s in &func.blocks[bid as usize].insts {
            if s.pinned_stmt {
                for r in defs_of(&s.inst).into_iter().chain(uses_of(s)) {
                    bad[r as usize] = true;
                }
                continue;
            }
            match &s.inst {
                PtxInst::Scalar { op: ScalarOp::CvtU32U16, dst, srcs } => {
                    if let [Operand::Reg(src)] = srcs.as_slice()
                        && func.regs[*src as usize].ty == PtxType::U16
                    {
                        wanted[*dst as usize] = true;
                    } else {
                        bad[*dst as usize] = true;
                    }
                }
                PtxInst::Scalar { op: ScalarOp::CvtU16U32, dst, srcs } => {
                    if func.regs[*dst as usize].ty == PtxType::U16
                        && let [Operand::Reg(src)] = srcs.as_slice()
                    {
                        wanted[*src as usize] = true;
                    } else if let [Operand::Reg(src)] = srcs.as_slice() {
                        bad[*src as usize] = true;
                    }
                }
                PtxInst::Scalar { op: ScalarOp::AndB32, dst, srcs }
                    if matches!(srcs.as_slice(), [Operand::Reg(_), Operand::Imm(m)] if (m.bits() as u32) == 0xFFFF) =>
                {
                    wanted[*dst as usize] = true;
                    if let Operand::Reg(src) = srcs[0] {
                        bad[src as usize] = true;
                    }
                }
                PtxInst::Scalar { op: ScalarOp::MovB32 | ScalarOp::MovU32, dst, srcs } => {
                    match srcs.as_slice() {
                        [Operand::Reg(src)] => unite(&mut parent, *dst as usize, *src as usize),
                        [Operand::Imm(im)] if im.bits() <= 0xFFFF => {}
                        _ => {
                            bad[*dst as usize] = true;
                            for r in uses_of(s) {
                                bad[r as usize] = true;
                            }
                        }
                    }
                }
                PtxInst::Scalar { op: ScalarOp::SelpB32 | ScalarOp::SelpU32, dst, srcs } => {
                    for o in &srcs[..2] {
                        match o {
                            Operand::Reg(r) => unite(&mut parent, *dst as usize, *r as usize),
                            Operand::Imm(im) if im.bits() <= 0xFFFF => {}
                            _ => bad[*dst as usize] = true,
                        }
                    }
                }
                PtxInst::Load { space: Space::Global | Space::Shared, ty: PtxType::U16 | PtxType::B16, dst, addr }
                    if dst.len() == 1 =>
                {
                    wanted[dst[0] as usize] = true;
                    if let Operand::Reg(b) = addr.base {
                        bad[b as usize] = true;
                    }
                }
                PtxInst::Store { space: Space::Global | Space::Shared, ty: PtxType::U16 | PtxType::B16, addr, src }
                    if src.len() == 1 =>
                {
                    if let Operand::Reg(v) = src[0] {
                        wanted[v as usize] = true;
                    }
                    if let Operand::Reg(b) = addr.base {
                        bad[b as usize] = true;
                    }
                }
                _ => {
                    for r in defs_of(&s.inst).into_iter().chain(uses_of(s)) {
                        bad[r as usize] = true;
                    }
                }
            }
        }
    }

    for r in 0..nr {
        let root = find(&mut parent, r);
        bad[root] |= bad[r];
        wanted[root] |= wanted[r];
    }

    let mut narrowed: HashMap<RegId, RegId> = HashMap::new();
    for r in 0..nr {
        let root = find(&mut parent, r);
        if !bad[root] && wanted[root] {
            let h = func.alloc_reg(PtxType::U16);
            narrowed.insert(r as RegId, h);
        }
    }
    if narrowed.is_empty() {
        return false;
    }

    let map_op = |o: &Operand<RegId>, narrowed: &HashMap<RegId, RegId>| -> Operand<RegId> {
        match o {
            Operand::Reg(r) => Operand::Reg(narrowed.get(r).copied().unwrap_or(*r)),
            Operand::Imm(im) => Operand::Imm(Imm::Dec(im.bits() & 0xFFFF)),
            other => other.clone(),
        }
    };

    for &bid in &cfg.rpo {
        for s in &mut func.blocks[bid as usize].insts {
            if s.pinned_stmt {
                continue;
            }
            let inst_copy = s.inst.clone();
            match inst_copy {
                PtxInst::Scalar { op: ScalarOp::CvtU32U16, dst, srcs }
                    if narrowed.contains_key(&dst) =>
                {
                    s.inst = PtxInst::Scalar {
                        op: ScalarOp::MovU16,
                        dst: narrowed[&dst],
                        srcs,
                    };
                }
                PtxInst::Scalar { op: ScalarOp::CvtU16U32, dst, srcs }
                    if matches!(srcs.as_slice(), [Operand::Reg(sr)] if narrowed.contains_key(sr)) =>
                {
                    let Operand::Reg(sr) = srcs[0] else { unreachable!() };
                    s.inst = PtxInst::Scalar {
                        op: ScalarOp::MovU16,
                        dst,
                        srcs: vec![Operand::Reg(narrowed[&sr])],
                    };
                }
                PtxInst::Scalar { op: ScalarOp::AndB32, dst, srcs }
                    if narrowed.contains_key(&dst) =>
                {
                    s.inst = PtxInst::Scalar {
                        op: ScalarOp::CvtU16U32,
                        dst: narrowed[&dst],
                        srcs: vec![srcs[0].clone()],
                    };
                }
                PtxInst::Scalar { op: ScalarOp::MovB32 | ScalarOp::MovU32, dst, srcs }
                    if narrowed.contains_key(&dst) =>
                {
                    s.inst = PtxInst::Scalar {
                        op: ScalarOp::MovU16,
                        dst: narrowed[&dst],
                        srcs: vec![map_op(&srcs[0], &narrowed)],
                    };
                }
                PtxInst::Scalar { op: ScalarOp::SelpB32 | ScalarOp::SelpU32, dst, srcs }
                    if narrowed.contains_key(&dst) =>
                {
                    s.inst = PtxInst::Scalar {
                        op: ScalarOp::SelpU16,
                        dst: narrowed[&dst],
                        srcs: vec![
                            map_op(&srcs[0], &narrowed),
                            map_op(&srcs[1], &narrowed),
                            srcs[2].clone(),
                        ],
                    };
                }
                PtxInst::Load { space, ty: _, mut dst, addr } if dst.len() == 1 && narrowed.contains_key(&dst[0]) => {
                    dst[0] = narrowed[&dst[0]];
                    s.inst = PtxInst::Load { space, ty: PtxType::U16, dst, addr };
                }
                PtxInst::Store { space, ty: _, addr, mut src }
                    if src.len() == 1 && matches!(src[0], Operand::Reg(v) if narrowed.contains_key(&v)) =>
                {
                    let Operand::Reg(v) = src[0] else { unreachable!() };
                    src[0] = Operand::Reg(narrowed[&v]);
                    s.inst = PtxInst::Store { space, ty: PtxType::U16, addr, src };
                }
                _ => {}
            }
        }
    }

    true
}
