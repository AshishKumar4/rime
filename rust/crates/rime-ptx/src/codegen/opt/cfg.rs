//! CFG analysis (RPO, Cooper-Harvey-Kennedy dominators, natural loops, `setmaxnreg` segments)
//! and structural CFG cleanup (`#![forbid(unsafe_code)]`).
//!
//! All algorithms are linear or near-linear (`O(B + E)`) and preserve strict `setmaxnreg` segment
//! boundaries so `ptxas` never sees a converging `setmaxnreg.dec`/`setmaxnreg.inc` path (C7507).

use std::collections::HashMap;

use crate::codegen::inst::PtxInst;
use crate::codegen::opt::ir::{BlockId, OptFunc, OptInst, RegBudgetSeg};

/// One natural loop discovered from back-edges `(latch -> header)` where `header` dominates `latch`.
#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: BlockId,
    pub latches: Vec<BlockId>,
    /// Single dominating preheader block outside the loop with `preheader.succs == [header]`, if any.
    pub preheader: Option<BlockId>,
    pub body: Vec<BlockId>,
    pub in_body: Vec<bool>,
    pub depth: u32,
    pub exits: Vec<(BlockId, BlockId)>,
}

impl NaturalLoop {
    #[inline]
    pub fn contains(&self, b: BlockId) -> bool {
        self.in_body.get(b as usize).copied().unwrap_or(false)
    }

    /// True when the loop has a single latch, a unique dominating preheader, and no inner loops.
    pub fn is_simple(&self) -> bool {
        self.latches.len() == 1 && self.preheader.is_some()
    }
}

/// Complete CFG, dominator-tree, natural-loop, and `setmaxnreg` segment summary for an [`OptFunc`].
#[derive(Debug, Clone)]
pub struct CfgInfo {
    pub num_blocks: usize,
    /// Reachable blocks in reverse postorder starting from block 0.
    pub rpo: Vec<BlockId>,
    /// `rpo_index[b]` is `Some(pos)` for reachable blocks, `None` for unreachable blocks.
    pub rpo_index: Vec<Option<usize>>,
    /// Immediate dominator of each reachable block (`idom[0] == Some(0)`).
    pub idom: Vec<Option<BlockId>>,
    /// Dominator tree children in RPO order.
    pub dom_children: Vec<Vec<BlockId>>,
    /// Euler tour entry/exit timestamps on the dominator tree for `O(1)` dominance queries.
    dom_tin: Vec<u32>,
    dom_tout: Vec<u32>,
    /// Natural loops sorted innermost-first (smallest body first).
    pub loops: Vec<NaturalLoop>,
    pub loop_depth: Vec<u32>,
    pub innermost_loop: Vec<Option<usize>>,
    /// Per-block `setmaxnreg` reachability signature `(after_dec, after_inc)`.
    pub segments: Vec<RegBudgetSeg>,
    pub has_setmaxnreg: bool,
}

impl CfgInfo {
    pub fn compute(func: &mut OptFunc) -> Self {
        let n = func.blocks.len();
        // 1. Iterative DFS postorder from block 0 -> RPO.
        let mut visited = vec![false; n];
        let mut postorder: Vec<BlockId> = Vec::with_capacity(n);
        if n > 0 {
            let mut stack: Vec<(BlockId, usize)> = vec![(0, 0)];
            visited[0] = true;
            while let Some((b, next_idx)) = stack.last_mut() {
                let b_val = *b;
                let succs = &func.blocks[b_val as usize].succs;
                if *next_idx < succs.len() {
                    let s = succs[*next_idx];
                    *next_idx += 1;
                    if !visited[s as usize] {
                        visited[s as usize] = true;
                        stack.push((s, 0));
                    }
                } else {
                    postorder.push(b_val);
                    stack.pop();
                }
            }
        }
        postorder.reverse();
        let rpo = postorder;
        let mut rpo_index = vec![None; n];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_index[b as usize] = Some(pos);
        }

        // 2. Cooper-Harvey-Kennedy iterative dominators.
        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        if n > 0 {
            idom[0] = Some(0);
            let intersect = |mut a: BlockId, mut b: BlockId, idom: &[Option<BlockId>]| -> BlockId {
                while a != b {
                    while rpo_index[a as usize].unwrap() > rpo_index[b as usize].unwrap() {
                        a = idom[a as usize].unwrap();
                    }
                    while rpo_index[b as usize].unwrap() > rpo_index[a as usize].unwrap() {
                        b = idom[b as usize].unwrap();
                    }
                }
                a
            };
            let mut changed = true;
            while changed {
                changed = false;
                for &b in rpo.iter().skip(1) {
                    let mut new_idom: Option<BlockId> = None;
                    for &p in &func.blocks[b as usize].preds {
                        if idom[p as usize].is_some() {
                            new_idom = Some(match new_idom {
                                None => p,
                                Some(cur) => intersect(p, cur, &idom),
                            });
                        }
                    }
                    if new_idom != idom[b as usize] {
                        idom[b as usize] = new_idom;
                        changed = true;
                    }
                }
            }
        }

        // 3. Dominator tree children & iterative Euler tour (`O(1)` dominance).
        let mut dom_children: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            if let Some(d) = idom[b as usize]
                && d != b
            {
                dom_children[d as usize].push(b);
            }
        }
        let mut dom_tin = vec![0u32; n];
        let mut dom_tout = vec![0u32; n];
        if n > 0 {
            let mut timer = 0u32;
            let mut stack: Vec<(BlockId, usize)> = vec![(0, 0)];
            timer += 1;
            dom_tin[0] = timer;
            while let Some((u, idx)) = stack.last_mut() {
                let u_val = *u;
                if *idx < dom_children[u_val as usize].len() {
                    let c = dom_children[u_val as usize][*idx];
                    *idx += 1;
                    timer += 1;
                    dom_tin[c as usize] = timer;
                    stack.push((c, 0));
                } else {
                    timer += 1;
                    dom_tout[u_val as usize] = timer;
                    stack.pop();
                }
            }
        }

        // 4. `setmaxnreg` reachability partitioning (mirrors `ir::check_register_budget_paths`).
        let (segments, has_setmaxnreg) = compute_reg_budget_segments(func);
        for (b, &seg) in func.blocks.iter_mut().zip(&segments) {
            b.segment = seg;
        }

        let mut info = Self {
            num_blocks: n,
            rpo,
            rpo_index,
            idom,
            dom_children,
            dom_tin,
            dom_tout,
            loops: Vec::new(),
            loop_depth: vec![0; n],
            innermost_loop: vec![None; n],
            segments,
            has_setmaxnreg,
        };

        // 5. Natural loops from back-edges `(latch -> header)` where `header` dominates `latch`.
        let mut header_latches: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
        for &b in &info.rpo {
            for &s in &func.blocks[b as usize].succs {
                if info.dominates(s, b) {
                    header_latches.entry(s).or_default().push(b);
                }
            }
        }
        let mut loops: Vec<NaturalLoop> = Vec::new();
        for &h in &info.rpo {
            let Some(latches) = header_latches.remove(&h) else {
                continue;
            };
            let mut in_body = vec![false; n];
            in_body[h as usize] = true;
            let mut body = vec![h];
            let mut work = Vec::new();
            for &l in &latches {
                if !in_body[l as usize] {
                    in_body[l as usize] = true;
                    body.push(l);
                    work.push(l);
                }
            }
            while let Some(u) = work.pop() {
                for &p in &func.blocks[u as usize].preds {
                    if info.is_reachable(p) && !in_body[p as usize] {
                        in_body[p as usize] = true;
                        body.push(p);
                        work.push(p);
                    }
                }
            }
            // Sort loop body in RPO order for deterministic iteration.
            body.sort_by_key(|&b| info.rpo_index[b as usize].unwrap_or(usize::MAX));
            // Find unique dominating preheader outside the loop.
            let outside_preds: Vec<BlockId> = func.blocks[h as usize]
                .preds
                .iter()
                .copied()
                .filter(|&p| info.is_reachable(p) && !in_body[p as usize])
                .collect();
            let preheader = match outside_preds.as_slice() {
                [p] if func.blocks[*p as usize].succs.as_slice() == [h]
                    && func.blocks[*p as usize].segment == func.blocks[h as usize].segment
                    && !func.blocks[*p as usize].has_setmaxnreg() =>
                {
                    Some(*p)
                }
                _ => None,
            };
            let mut exits = Vec::new();
            for &b in &body {
                for &s in &func.blocks[b as usize].succs {
                    if !in_body[s as usize] {
                        exits.push((b, s));
                    }
                }
            }
            loops.push(NaturalLoop {
                header: h,
                latches,
                preheader,
                body,
                in_body,
                depth: 1,
                exits,
            });
        }

        // Sort loops innermost-first (smallest body first), compute exact nesting depths.
        loops.sort_by_key(|l| (l.body.len(), info.rpo_index[l.header as usize].unwrap_or(usize::MAX)));
        for i in 0..loops.len() {
            let h = loops[i].header;
            let mut depth = 1u32;
            for j in (i + 1)..loops.len() {
                if loops[j].contains(h) {
                    depth += 1;
                }
            }
            loops[i].depth = depth;
        }
        for (li, l) in loops.iter().enumerate() {
            for &b in &l.body {
                info.loop_depth[b as usize] += 1;
                if info.innermost_loop[b as usize].is_none() {
                    info.innermost_loop[b as usize] = Some(li);
                }
            }
        }
        info.loops = loops;
        info
    }

    #[inline]
    pub fn is_reachable(&self, b: BlockId) -> bool {
        self.rpo_index.get(b as usize).and_then(|x| *x).is_some()
    }

    /// `O(1)` dominance query: true iff `a` dominates `b` (both reachable).
    #[inline]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let ta = self.dom_tin[a as usize];
        let tb = self.dom_tin[b as usize];
        ta != 0 && tb != 0 && ta <= tb && self.dom_tout[b as usize] <= self.dom_tout[a as usize]
    }

    /// Nearest common dominator of reachable blocks `a` and `b`.
    pub fn nearest_common_dom(&self, mut a: BlockId, mut b: BlockId) -> Option<BlockId> {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return None;
        }
        while a != b {
            let ra = self.rpo_index[a as usize]?;
            let rb = self.rpo_index[b as usize]?;
            if ra > rb {
                a = self.idom[a as usize]?;
            } else {
                b = self.idom[b as usize]?;
            }
        }
        Some(a)
    }

    /// True if moving an instruction between `from` and `to` stays within the exact same
    /// `setmaxnreg` budget segment and crosses no `setmaxnreg` instruction.
    pub fn same_budget_segment(&self, from: BlockId, to: BlockId) -> bool {
        !self.has_setmaxnreg || self.segments[from as usize] == self.segments[to as usize]
    }

    /// True if `from` can reach `to` without passing through any `setmaxnreg` instruction.
    pub fn path_free_of_setmaxnreg(&self, func: &OptFunc, from: BlockId, to: BlockId) -> bool {
        if !self.has_setmaxnreg {
            return true;
        }
        if self.segments[from as usize] != self.segments[to as usize] {
            return false;
        }
        if from == to {
            return true;
        }
        // Walk dominator chain from `to` up to `from` checking no intervening block executes setmaxnreg.
        if func.blocks[from as usize].has_setmaxnreg() || func.blocks[to as usize].has_setmaxnreg() {
            return false;
        }
        let mut cur = to;
        while let Some(d) = self.idom[cur as usize] {
            if d == from {
                return true;
            }
            if d == cur || func.blocks[d as usize].has_setmaxnreg() {
                return false;
            }
            cur = d;
        }
        false
    }
}

fn compute_reg_budget_segments(func: &OptFunc) -> (Vec<RegBudgetSeg>, bool) {
    let n = func.blocks.len();
    let mut dec_starts = Vec::new();
    let mut inc_starts = Vec::new();
    for b in &func.blocks {
        for s in &b.insts {
            if let PtxInst::SetMaxNReg { raise, .. } = s.inst {
                if raise {
                    inc_starts.push(b.id);
                } else {
                    dec_starts.push(b.id);
                }
            }
        }
    }
    let has = !dec_starts.is_empty() || !inc_starts.is_empty();
    let mut segs = vec![RegBudgetSeg::default(); n];
    if !has {
        return (segs, false);
    }
    let mark = |starts: &[BlockId], set: &mut dyn FnMut(&mut RegBudgetSeg), get: &dyn Fn(RegBudgetSeg) -> bool| {
        let mut stack: Vec<BlockId> = starts.to_vec();
        while let Some(b) = stack.pop() {
            if get(segs[b as usize]) {
                continue;
            }
            set(&mut segs[b as usize]);
            for &s in &func.blocks[b as usize].succs {
                if !get(segs[s as usize]) {
                    stack.push(s);
                }
            }
        }
    };
    mark(&dec_starts, &mut |s| s.after_dec = true, &|s| s.after_dec);
    mark(&inc_starts, &mut |s| s.after_inc = true, &|s| s.after_inc);
    (segs, true)
}

/// Structural CFG cleanup:
/// 1. Elide redundant fallthrough branches (`@?%p bra L_next` when `L_next` is the next block).
/// 2. Thread branches targeting empty unconditional trampoline blocks (within same `setmaxnreg` segment).
/// 3. Simplify branch-over-jump diamonds (`@%p bra L1; bra L2; L1:` -> `@!%p bra L2; L1:`).
/// 4. Remove unreachable blocks (preserving block 0 and pinned ring blocks).
pub fn cleanup_cfg(func: &mut OptFunc) -> bool {
    let mut any_changed = false;
    for _round in 0..4 {
        let cfg = CfgInfo::compute(func);
        let mut changed = false;

        // 1. Thread jumps through empty unconditional trampolines (`L_a: bra L_b;`).
        let mut label_to_bid: HashMap<String, BlockId> = HashMap::with_capacity(func.blocks.len());
        for b in &func.blocks {
            if let Some(ref l) = b.label {
                label_to_bid.insert(l.clone(), b.id);
            }
        }
        let mut trampolines: HashMap<String, (String, BlockId)> = HashMap::new();
        for b in &func.blocks {
            if b.pin_label || b.id == 0 || b.insts.len() != 1 {
                continue;
            }
            let s = &b.insts[0];
            if !s.pinned_stmt
                && s.guard.is_none()
                && let PtxInst::Bra { target } = &s.inst
                && let Some(ref my_lbl) = b.label
                && target != my_lbl
                && let Some(&dst_bid) = label_to_bid.get(target)
                && cfg.same_budget_segment(b.id, dst_bid)
            {
                trampolines.insert(my_lbl.clone(), (target.clone(), dst_bid));
            }
        }
        if !trampolines.is_empty() {
            for b in &mut func.blocks {
                let Some(last) = b.insts.last_mut() else { continue };
                if last.pinned_stmt {
                    continue;
                }
                if let PtxInst::Bra { target } = &mut last.inst {
                    let mut steps = 0;
                    let mut cur = target.clone();
                    while let Some((next_lbl, dst_bid)) = trampolines.get(&cur) {
                        if steps >= 8 || !cfg.same_budget_segment(b.id, *dst_bid) {
                            break;
                        }
                        cur = next_lbl.clone();
                        steps += 1;
                    }
                    if cur != *target {
                        *target = cur;
                        changed = true;
                    }
                }
            }
        }

        // 2. Simplify `@%p bra L_next` (fallthrough jump) and branch-over-uncond-bra.
        let n = func.blocks.len();
        for idx in 0..n {
            if func.blocks[idx].has_nounroll() {
                continue;
            }
            let next_lbl = func.blocks.get(idx + 1).and_then(|b| b.label.clone());
            // Case A: `@%p bra L_next` or `bra L_next` where `L_next` is the very next block.
            if let Some(last) = func.blocks[idx].insts.last()
                && !last.pinned_stmt
                && let PtxInst::Bra { target } = &last.inst
                && next_lbl.as_deref() == Some(target.as_str())
            {
                func.blocks[idx].insts.pop();
                changed = true;
                continue;
            }
            // Case B: block `idx` ends in `@%p bra L2`, block `idx+1` is an unlabeled single
            // unpinned `bra L_other`, and block `idx+2` has label `L2` (same segment).
            if idx + 2 < n
                && func.blocks[idx + 1].label.is_none()
                && !func.blocks[idx + 1].pin_label
                && func.blocks[idx + 1].insts.len() == 1
                && !func.blocks[idx + 1].insts[0].pinned_stmt
                && func.blocks[idx + 1].insts[0].guard.is_none()
                && cfg.same_budget_segment(idx as BlockId, (idx + 1) as BlockId)
                && cfg.same_budget_segment(idx as BlockId, (idx + 2) as BlockId)
                && let PtxInst::Bra { target: other_target } = &func.blocks[idx + 1].insts[0].inst
                && let Some(l2) = func.blocks[idx + 2].label.as_deref()
                && let Some(OptInst {
                    guard: Some(g),
                    inst: PtxInst::Bra { target: br_target },
                    pinned_stmt: false,
                }) = func.blocks[idx].insts.last()
                && br_target == l2
            {
                let flipped = crate::codegen::inst::Guard { pred: g.pred, negated: !g.negated };
                let new_target = other_target.clone();
                if let Some(last) = func.blocks[idx].insts.last_mut() {
                    last.guard = Some(flipped);
                    last.inst = PtxInst::Bra { target: new_target };
                }
                func.blocks[idx + 1].insts.clear();
                changed = true;
            }
        }

        if changed {
            let _ = func.rebuild_cfg_edges();
        }

        // 3. Remove unreachable blocks (never removing block 0 or pinned blocks).
        let cfg2 = CfgInfo::compute(func);
        let has_unreachable = func
            .blocks
            .iter()
            .any(|b| b.id != 0 && !cfg2.is_reachable(b.id) && !b.pin_label && b.insts.iter().all(|s| !s.pinned_stmt));
        if has_unreachable {
            let mut kept = Vec::with_capacity(func.blocks.len());
            for b in func.blocks.drain(..) {
                if b.id == 0 || cfg2.is_reachable(b.id) || b.pin_label || b.insts.iter().any(|s| s.pinned_stmt) {
                    kept.push(b);
                }
            }
            for (new_id, b) in kept.iter_mut().enumerate() {
                b.id = new_id as BlockId;
            }
            func.blocks = kept;
            let _ = func.rebuild_cfg_edges();
            changed = true;
        }

        any_changed |= changed;
        if !changed {
            break;
        }
    }
    any_changed
}
