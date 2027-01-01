//! Dataflow & abstract interpretation foundation for PTX optimization (`#![forbid(unsafe_code)]`).
//!
//! Provides:
//! - [`BitSet`]: compact dense `Vec<u64>` bitset shared across liveness, interference, and loops.
//! - [`DefUse`]: exact def/update/use chains, global single-def classification, and safe live-def checks.
//! - [`Liveness`]: exact backward bitvector liveness (accounting for guarded defs and WGMMA updates).
//! - [`split_local_webs`]: alpha-renames closed block-local scratch webs into single-def SSA regs.
//! - [`Uniformity`]: warp/CTA uniformity & thread-divergence analysis (adapted from MIT-licensed
//!   `rysana-os/ftlc`, Copyright (c) 2026 Rysana, Inc., `src/cuda/ptx/convergence/convergence.cpp`).
//! - [`KnownBits`]: iterative known-0 / known-1 bit lattice (adapted from `ftlc` `known_bits.cpp`),
//!   parameterized by [`OptTarget`], `.reqntid`/`.maxntid`, and [`rime_cute::Swizzle`].
//! - [`ValueRanges`]: non-negativity, non-zero, and upper-bound facts (adapted from `ftlc` `ranges.cpp`).

use std::collections::HashMap;

use rime_cute::Swizzle;

use crate::codegen::inst::{Access, Operand, PtxInst, ScalarOp, Space, SpecialReg};
use crate::codegen::ir::PtxType;
use crate::codegen::opt::cfg::CfgInfo;
use crate::codegen::opt::ir::{
    BlockId, OptFunc, OptInst, RegId, defs_of, special_reg_bounds, uses_of, visit_defs, visit_uses,
};
use crate::codegen::semantics::Comparison;

/// Compact dense bitset backed by `Vec<u64>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    pub fn new(bits: usize) -> Self {
        Self { words: vec![0; bits.div_ceil(64)] }
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        (self.words[idx / 64] >> (idx % 64)) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize) -> bool {
        let w = &mut self.words[idx / 64];
        let mask = 1u64 << (idx % 64);
        let prev = (*w & mask) != 0;
        *w |= mask;
        !prev
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        self.words[idx / 64] &= !(1u64 << (idx % 64));
    }

    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    pub fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            let next = *a | b;
            changed |= next != *a;
            *a = next;
        }
        changed
    }

    /// `self |= other & !kill`, returning true if any bit changed.
    pub fn union_diff(&mut self, other: &Self, kill: &Self) -> bool {
        let mut changed = false;
        for ((a, &b), &k) in self.words.iter_mut().zip(&other.words).zip(&kill.words) {
            let next = *a | (b & !k);
            changed |= next != *a;
            *a = next;
        }
        changed
    }

    pub fn intersects(&self, other: &Self) -> bool {
        self.words.iter().zip(&other.words).any(|(&a, &b)| (a & b) != 0)
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &word)| {
            let mut rem = word;
            let base = wi * 64;
            std::iter::from_fn(move || {
                if rem == 0 {
                    return None;
                }
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                Some(base + tz)
            })
        })
    }
}

/// One definition site of a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefSite {
    pub block: BlockId,
    pub inst: usize,
    pub guarded: bool,
    pub is_update: bool,
}

/// Global def/use chains and single-def SSA lookup across an [`OptFunc`].
#[derive(Debug, Clone)]
pub struct DefUse {
    pub defs: Vec<Vec<DefSite>>,
    pub uses: Vec<Vec<(BlockId, usize)>>,
    /// `Some((b, i))` iff register `r` has EXACTLY ONE unguarded non-update definition in `func`.
    pub single_def: Vec<Option<(BlockId, usize)>>,
}

impl DefUse {
    pub fn compute(func: &OptFunc) -> Self {
        let n = func.regs.len();
        let mut defs = vec![Vec::new(); n];
        let mut uses = vec![Vec::new(); n];
        for b in &func.blocks {
            for (idx, s) in b.insts.iter().enumerate() {
                visit_uses(s, &mut |r| uses[r as usize].push((b.id, idx)));
                let guarded = s.guard.is_some();
                visit_defs(&s.inst, &mut |r, is_update| {
                    defs[r as usize].push(DefSite { block: b.id, inst: idx, guarded, is_update });
                });
            }
        }
        let single_def = defs
            .iter()
            .map(|ds| match ds.as_slice() {
                [d] if !d.guarded && !d.is_update => Some((d.block, d.inst)),
                _ => None,
            })
            .collect();
        Self { defs, uses, single_def }
    }

    #[inline]
    pub fn use_count(&self, r: RegId) -> usize {
        self.uses[r as usize].len()
    }

    #[inline]
    pub fn is_single_def(&self, r: RegId) -> bool {
        self.single_def[r as usize].is_some()
    }

    /// True if register `r` still holds at `(use_b, use_i)` the exact value it held when read (or
    /// defined) at `(at_b, at_i)`.
    pub fn value_reaches(
        &self,
        func: &OptFunc,
        cfg: &CfgInfo,
        r: RegId,
        at_b: BlockId,
        at_i: usize,
        use_b: BlockId,
        use_i: usize,
    ) -> bool {
        if let Some((sb, si)) = self.single_def[r as usize] {
            // Single-def register is never overwritten anywhere; verify its sole def strictly
            // precedes `(use_b, use_i)`.
            return (sb == use_b && si < use_i) || (sb != use_b && cfg.dominates(sb, use_b));
        }
        if at_b != use_b || at_i >= use_i {
            return false;
        }
        // Multi-def register in the same block: verify no instruction in `at_i..use_i` (including
        // `at_i` itself if `at_i` read `r` and also overwrote `r`, except when `at_i` defines `r`
        // as the sole value being checked — conservative `at_i..use_i` is always sound for
        // operands of `at_i`, and callers checking `r` defined at `at_i` pass `at_i + 1` or only
        // hold single-def registers).
        let start = if defs_of(&func.blocks[at_b as usize].insts[at_i].inst).contains(&r) {
            // If `at_i` both reads and writes `r`, `r` changed at `at_i`; if `at_i` only writes `r`
            // (a fresh def), the value begins right after `at_i`.
            if uses_of(&func.blocks[at_b as usize].insts[at_i]).contains(&r) {
                return false;
            }
            at_i + 1
        } else {
            at_i
        };
        for s in &func.blocks[at_b as usize].insts[start..use_i] {
            let mut clobbered = false;
            visit_defs(&s.inst, &mut |d, _| {
                if d == r {
                    clobbered = true;
                }
            });
            if clobbered {
                return false;
            }
        }
        true
    }
}

/// Backward bitvector liveness across all basic blocks.
#[derive(Debug, Clone)]
pub struct Liveness {
    pub live_in: Vec<BitSet>,
    pub live_out: Vec<BitSet>,
}

impl Liveness {
    pub fn compute(func: &OptFunc, cfg: &CfgInfo) -> Self {
        let nb = func.blocks.len();
        let nr = func.regs.len();
        let mut gen = vec![BitSet::new(nr); nb];
        let mut kill = vec![BitSet::new(nr); nb];

        for b in &func.blocks {
            let bi = b.id as usize;
            let (g, k) = (&mut gen[bi], &mut kill[bi]);
            for s in &b.insts {
                visit_uses(s, &mut |r| {
                    if !k.get(r as usize) {
                        g.set(r as usize);
                    }
                });
                // Guarded defs do NOT kill the prior value (when the guard is false, the old value survives).
                if s.guard.is_some() {
                    visit_defs(&s.inst, &mut |r, _| {
                        if !k.get(r as usize) {
                            g.set(r as usize);
                        }
                    });
                } else {
                    visit_defs(&s.inst, &mut |r, is_update| {
                        if is_update {
                            if !k.get(r as usize) {
                                g.set(r as usize);
                            }
                        } else {
                            k.set(r as usize);
                        }
                    });
                }
            }
        }

        let mut live_in = gen;
        let mut live_out = vec![BitSet::new(nr); nb];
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
        Self { live_in, live_out }
    }
}

/// Splits closed block-local live webs of non-pinned multi-def registers (such as reused
/// `%r_tmp`, `%rd_tmp`, `%f_tmp`, `%p_tmp` scratch temps) into fresh single-def synthetic
/// registers so Uniformity, KnownBits, GVN, UR-reassociation, and address passes see pure SSA webs.
/// Later, `coalesce::coalesce_registers` compacts non-interfering synthetic registers back down.
pub fn split_local_webs(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let live = Liveness::compute(func, cfg);

    // Only consider multi-def non-pinned registers.
    let multi_def: Vec<bool> = (0..func.regs.len())
        .map(|r| {
            let info = &func.regs[r];
            !info.pinned
                && !info.is_mma_acc
                && !info.is_smem_desc
                && !info.is_tma_map
                && du.defs[r].len() > 1
        })
        .collect();

    let mut any_split = false;
    let mut reg_splits = 0usize;
    const MAX_SPLITS: usize = 2048;

    for bi in 0..func.blocks.len() {
        if reg_splits >= MAX_SPLITS {
            break;
        }
        let len = func.blocks[bi].insts.len();
        if len < 2 {
            continue;
        }
        // Scan block backwards to find closed block-local webs `[def_idx ..= last_use_idx]`.
        let mut next_def: HashMap<RegId, (usize, bool)> = HashMap::new(); // reg -> (idx, is_unguarded_pure_def)
        let mut webs: Vec<(RegId, usize, usize)> = Vec::new();

        for i in (0..len).rev() {
            let s = &func.blocks[bi].insts[i];
            if s.pinned_stmt {
                // Any register touched by a pinned statement cannot be split across it.
                for r in defs_of(&s.inst).into_iter().chain(uses_of(s)) {
                    next_def.insert(r, (i, false));
                }
                continue;
            }
            let defs = defs_of(&s.inst);
            if s.guard.is_none() && defs.len() == 1 {
                let r = defs[0];
                let mut is_update = false;
                visit_defs(&s.inst, &mut |d, upd| {
                    if d == r {
                        is_update |= upd;
                    }
                });
                let self_used = uses_of(s).contains(&r);
                if !is_update && (r as usize) < multi_def.len() && multi_def[r as usize] {
                    // Check if web from `i` ends cleanly inside this block:
                    // either killed by an unguarded def at `end_idx`, or not live-out at block end.
                    let (end_bound, closed) = match next_def.get(&r) {
                        Some(&(end_idx, true)) => (end_idx, true),
                        Some(&(_, false)) => (len, false),
                        None => (len, !live.live_out[bi].get(r as usize)),
                    };
                    if closed && (!self_used || i < end_bound) {
                        // Ensure there is at least one use inside `(i..=end_bound)` and no pinned use.
                        let mut has_use = false;
                        let mut blocked = false;
                        for j in (i + 1)..end_bound {
                            let st = &func.blocks[bi].insts[j];
                            if uses_of(st).contains(&r) {
                                if st.pinned_stmt {
                                    blocked = true;
                                    break;
                                }
                                has_use = true;
                            }
                        }
                        if !blocked && end_bound < len {
                            let st = &func.blocks[bi].insts[end_bound];
                            if uses_of(st).contains(&r) {
                                if st.pinned_stmt {
                                    blocked = true;
                                } else {
                                    has_use = true;
                                }
                            }
                        }
                        if has_use && !blocked {
                            webs.push((r, i, end_bound));
                        }
                    }
                }
                if !is_update {
                    next_def.insert(r, (i, true));
                    continue;
                }
            }
            for r in defs {
                next_def.insert(r, (i, false));
            }
        }

        // Apply splits (newest-first won't overlap because each web is bounded by the next def of `r`).
        for (old_r, def_idx, end_bound) in webs {
            if reg_splits >= MAX_SPLITS {
                break;
            }
            let ty = func.regs[old_r as usize].ty;
            let fresh = func.alloc_reg(ty);
            // Rename def at `def_idx` (leaving uses of `old_r` at `def_idx` untouched!).
            let def_inst = &mut func.blocks[bi].insts[def_idx];
            def_inst.inst = def_inst.inst.map_regs(&mut |access, &r| {
                if matches!(access, Access::Def) && r == old_r { fresh } else { r }
            });
            // Rename all uses in `(def_idx + 1)..end_bound`, plus uses (not defs) at `end_bound` if
            // `end_bound < len` is an unguarded redef `old_r = op(..., old_r)`.
            for j in (def_idx + 1)..end_bound {
                let st = &mut func.blocks[bi].insts[j];
                crate::codegen::opt::ir::rewrite_uses(st, &mut |r| if r == old_r { fresh } else { r });
            }
            if end_bound < len {
                let killer = &mut func.blocks[bi].insts[end_bound];
                crate::codegen::opt::ir::rewrite_uses(killer, &mut |r| if r == old_r { fresh } else { r });
            }
            reg_splits += 1;
            any_split = true;
        }
    }
    any_split
}

/// Warp/CTA uniformity analysis across all virtual registers and basic blocks.
///
/// A register is `uniform` iff every active thread in the CTA holds the exact same value at every
/// point where the register is read. Adapted from MIT-licensed `rysana-os/ftlc`
/// (`src/cuda/ptx/convergence/convergence.cpp`, `DifferingValues`).
#[derive(Debug, Clone)]
pub struct Uniformity {
    pub is_uniform: Vec<bool>,
    pub divergent_branch: Vec<bool>,
}

impl Uniformity {
    pub fn compute(func: &OptFunc, cfg: &CfgInfo) -> Self {
        let nr = func.regs.len();
        let nb = func.blocks.len();
        // Start optimistic: all registers uniform; taint thread-varying sources to fixed point.
        let mut varying = vec![false; nr];
        let mut div_branch = vec![false; nb];
        let mut div_region = vec![false; nb];

        // Compute post-dominators (reverse CFG) or immediate reconvergence via simple reachability
        // from divergent branch arms: mark any block strictly dominated by one successor of a
        // divergent branch (and any block reachable from one arm without dominating both).
        let mark_divergent_from = |b: BlockId, div_region: &mut [bool]| {
            // Conservatively mark every block dominated by `b` that `b` branches to until a block
            // that post-dominates `b` (or conservatively all strict successors not post-dominating `b`).
            // Since `b` has 2 successors `[s0, s1]`, mark all blocks reachable from `s0` or `s1`
            // within `b`'s dominance subtree that are NOT reached identically from both arms.
            let succs = &func.blocks[b as usize].succs;
            if succs.len() < 2 {
                return;
            }
            let reach = |start: BlockId| -> Vec<bool> {
                let mut seen = vec![false; nb];
                let mut stack = vec![start];
                while let Some(u) = stack.pop() {
                    if !cfg.dominates(b, u) || u == b || seen[u as usize] {
                        continue;
                    }
                    seen[u as usize] = true;
                    for &s in &func.blocks[u as usize].succs {
                        if !seen[s as usize] {
                            stack.push(s);
                        }
                    }
                }
                seen
            };
            let r0 = reach(succs[0]);
            let r1 = reach(succs[1]);
            for u in 0..nb {
                // Any block reachable from only one arm (an exclusive arm), OR a merge block that
                // joins two divergent arms (where a register defined in an arm could differ) is marked.
                if r0[u] || r1[u] {
                    div_region[u] = true;
                }
            }
        };

        let operand_varies = |op: &Operand<RegId>, varying: &[bool]| -> bool {
            match op {
                Operand::Reg(r) => varying[*r as usize],
                Operand::Special(SpecialReg::Tid(_) | SpecialReg::LaneId) => true,
                Operand::Special(
                    SpecialReg::Ntid(_)
                    | SpecialReg::Ctaid(_)
                    | SpecialReg::Nctaid(_)
                    | SpecialReg::ClusterCtaRank,
                )
                | Operand::Imm(_)
                | Operand::Symbol(_) => false,
            }
        };

        let inst_result_varies = |s: &OptInst, varying: &[bool], in_div: bool| -> bool {
            if in_div {
                return true;
            }
            if let Some(ref g) = s.guard
                && varying[g.pred as usize]
            {
                return true;
            }
            match &s.inst {
                PtxInst::Scalar { srcs, .. } => srcs.iter().any(|o| operand_varies(o, varying)),
                PtxInst::Pack { srcs, .. } => srcs.iter().any(|&r| varying[r as usize]),
                PtxInst::Unpack { src, .. } => varying[*src as usize],
                PtxInst::Load { space: Space::Param, .. } => false,
                PtxInst::Load { addr, .. } | PtxInst::LoadAcquireU32 { addr, .. } => {
                    operand_varies(&addr.base, varying)
                }
                PtxInst::MapaCluster { addr, cta, .. } => {
                    operand_varies(addr, varying) || operand_varies(cta, varying)
                }
                PtxInst::MbarTryWait { addr, parity, .. } => {
                    operand_varies(&addr.base, varying) || operand_varies(parity, varying)
                }
                PtxInst::ClcIsCanceled { query, .. } | PtxInst::ClcFirstCtaid { query, .. } => {
                    varying[*query as usize]
                }
                // Thread-specific hardware results (lane-indexed MMA/shfl/atomics/elect).
                _ => true,
            }
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &bid in &cfg.rpo {
                let b = &func.blocks[bid as usize];
                let in_div = div_region[bid as usize];
                for s in &b.insts {
                    if let PtxInst::Bra { .. } = s.inst
                        && let Some(ref g) = s.guard
                        && varying[g.pred as usize]
                        && !div_branch[bid as usize]
                    {
                        div_branch[bid as usize] = true;
                        mark_divergent_from(bid, &mut div_region);
                        changed = true;
                    }
                    if inst_result_varies(s, &varying, in_div) {
                        visit_defs(&s.inst, &mut |r, _| {
                            if !varying[r as usize] {
                                varying[r as usize] = true;
                                changed = true;
                            }
                        });
                    }
                }
            }
        }

        let is_uniform = varying.into_iter().map(|v| !v).collect();
        Self { is_uniform, divergent_branch: div_branch }
    }

    #[inline]
    pub fn is_operand_uniform(&self, op: &Operand<RegId>) -> bool {
        match op {
            Operand::Reg(r) => self.is_uniform[*r as usize],
            Operand::Special(SpecialReg::Tid(_) | SpecialReg::LaneId) => false,
            Operand::Special(_) | Operand::Imm(_) | Operand::Symbol(_) => true,
        }
    }
}

/// Known-zero and known-one bit masks for a 32-bit or 64-bit value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bits {
    pub zero: u64,
    pub one: u64,
}

impl Bits {
    pub const fn constant(v: u64, width: u32) -> Self {
        let all = width_mask(width);
        Self { zero: (!v) & all, one: v & all }
    }

    pub const fn at_most(max_val: u64, width: u32) -> Self {
        let all = width_mask(width);
        let possible = if max_val == 0 {
            0
        } else {
            let lz = max_val.leading_zeros();
            if lz == 0 { u64::MAX } else { u64::MAX >> lz }
        };
        Self { zero: (!possible) & all, one: 0 }
    }

    #[inline]
    pub const fn known(self) -> u64 {
        self.zero | self.one
    }

    #[inline]
    pub const fn min_unsigned(self) -> u64 {
        self.one
    }

    #[inline]
    pub const fn max_unsigned(self, width: u32) -> u64 {
        (!self.zero) & width_mask(width)
    }

    #[inline]
    pub const fn is_const(self, width: u32) -> Option<u64> {
        let all = width_mask(width);
        if (self.known() & all) == all { Some(self.one & all) } else { None }
    }

    #[inline]
    pub const fn is_nonneg_i32(self) -> bool {
        (self.zero >> 31) & 1 != 0
    }

    #[inline]
    pub const fn is_nonneg_i64(self) -> bool {
        (self.zero >> 63) & 1 != 0
    }

    #[inline]
    pub const fn trailing_zeros(self) -> u32 {
        self.zero.trailing_ones()
    }

    pub fn meet(self, other: Self) -> Self {
        Self { zero: self.zero & other.zero, one: self.one & other.one }
    }
}

#[inline]
pub const fn width_mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else if bits == 0 { 0 } else { (1u64 << bits) - 1 }
}

pub const fn ptx_type_bits(ty: PtxType) -> u32 {
    match ty {
        PtxType::Pred => 1,
        PtxType::B8 | PtxType::U8 => 8,
        PtxType::B16 | PtxType::U16 | PtxType::F16 | PtxType::Bf16 => 16,
        PtxType::B32 | PtxType::U32 | PtxType::S32 | PtxType::F32 => 32,
        PtxType::B64 | PtxType::U64 | PtxType::S64 | PtxType::F64 => 64,
        PtxType::B128 => 64,
    }
}

/// Known-bits abstract interpreter over single-def PTX virtual registers (adapted from MIT-licensed
/// `rysana-os/ftlc` `src/cuda/ptx/analysis/known_bits.cpp`, extended with `rime_cute::Swizzle`).
#[derive(Debug, Clone)]
pub struct KnownBits {
    bits: Vec<Bits>,
    valid: Vec<bool>,
    widths: Vec<u32>,
}

impl KnownBits {
    pub fn compute(func: &OptFunc, cfg: &CfgInfo, du: &DefUse) -> Self {
        let nr = func.regs.len();
        let widths: Vec<u32> = func.regs.iter().map(|r| ptx_type_bits(r.ty)).collect();
        let mut kb = Self { bits: vec![Bits::default(); nr], valid: vec![false; nr], widths };

        const MAX_ROUNDS: usize = 8;
        for _round in 0..MAX_ROUNDS {
            let mut changed = false;
            for &bid in &cfg.rpo {
                for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
                    if s.guard.is_some() {
                        continue;
                    }
                    let defs = defs_of(&s.inst);
                    if defs.len() != 1 {
                        continue;
                    }
                    let dst = defs[0];
                    if du.single_def[dst as usize] != Some((bid, idx)) {
                        continue;
                    }
                    let w = kb.widths[dst as usize];
                    let new_bits = kb.transfer(func, &s.inst, w);
                    // Ensure invariant `zero & one == 0` and masked to `w`.
                    let all = width_mask(w);
                    let clean = Bits {
                        zero: new_bits.zero & !new_bits.one & all,
                        one: new_bits.one & !new_bits.zero & all,
                    };
                    if !kb.valid[dst as usize] || kb.bits[dst as usize] != clean {
                        kb.bits[dst as usize] = clean;
                        kb.valid[dst as usize] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        kb
    }

    pub fn of_reg(&self, r: RegId) -> Bits {
        if self.valid[r as usize] { self.bits[r as usize] } else { Bits::default() }
    }

    pub fn of_operand(&self, func: &OptFunc, op: &Operand<RegId>, width: u32) -> Bits {
        match op {
            Operand::Imm(imm) => Bits::constant(imm.bits(), width),
            Operand::Reg(r) => self.of_reg(*r),
            Operand::Special(sreg) => {
                let (lo, hi) = special_reg_bounds(*sreg, &func.directives, func.target);
                if lo == hi {
                    Bits::constant(lo, width)
                } else {
                    Bits::at_most(hi, width)
                }
            }
            Operand::Symbol(_) => Bits::default(),
        }
    }

    /// Decides an integer comparison statically from known bits (`Some(true/false)` or `None`).
    pub fn decide_compare(&self, func: &OptFunc, op: ScalarOp, srcs: &[Operand<RegId>]) -> Option<bool> {
        let (cmp, ty) = op.typing().int_order()?;
        if srcs.len() != 2 {
            return None;
        }
        let w = ty.bits;
        let all = width_mask(w);
        let a = self.of_operand(func, &srcs[0], w);
        let b = self.of_operand(func, &srcs[1], w);
        if a.known() == 0 && b.known() == 0 {
            return None;
        }
        if matches!(cmp, Comparison::Eq | Comparison::Ne) {
            if ((a.one & b.zero) | (a.zero & b.one)) & all != 0 {
                return Some(matches!(cmp, Comparison::Ne));
            }
            if let (Some(va), Some(vb)) = (a.is_const(w), b.is_const(w)) {
                return Some(if matches!(cmp, Comparison::Eq) { va == vb } else { va != vb });
            }
            return None;
        }
        let sign = 1u64 << (w - 1);
        let (mut a_lo, mut a_hi) = (a.min_unsigned(), a.max_unsigned(w));
        let (mut b_lo, mut b_hi) = (b.min_unsigned(), b.max_unsigned(w));
        if matches!(ty.basic, crate::codegen::typing::Basic::Signed) {
            if (a.known() & sign) == 0 || (b.known() & sign) == 0 {
                return None;
            }
            a_lo ^= sign;
            a_hi ^= sign;
            b_lo ^= sign;
            b_hi ^= sign;
        }
        match cmp {
            Comparison::Lt => {
                if a_hi < b_lo { Some(true) } else if a_lo >= b_hi { Some(false) } else { None }
            }
            Comparison::Le => {
                if a_hi <= b_lo { Some(true) } else if a_lo > b_hi { Some(false) } else { None }
            }
            Comparison::Gt => {
                if a_lo > b_hi { Some(true) } else if a_hi <= b_lo { Some(false) } else { None }
            }
            Comparison::Ge => {
                if a_lo >= b_hi { Some(true) } else if a_hi < b_lo { Some(false) } else { None }
            }
            Comparison::Eq | Comparison::Ne => unreachable!(),
        }
    }

    fn transfer(&self, func: &OptFunc, inst: &PtxInst<RegId>, width: u32) -> Bits {
        let all = width_mask(width);
        match inst {
            PtxInst::Load { ty, .. } => match ty {
                PtxType::U8 | PtxType::B8 if width > 8 => Bits { zero: all & !0xFF, one: 0 },
                PtxType::U16 | PtxType::B16 if width > 16 => Bits { zero: all & !0xFFFF, one: 0 },
                _ => Bits::default(),
            },
            PtxInst::Scalar { op, srcs, .. } => {
                use ScalarOp as S;
                let g = |i: usize, w: u32| self.of_operand(func, &srcs[i], w);
                match *op {
                    S::MovPred | S::MovB16 | S::MovU16 | S::MovB32 | S::MovU32 | S::MovS32
                    | S::MovB64 | S::MovU64 => {
                        let a = g(0, width);
                        Bits { zero: a.zero & all, one: a.one & all }
                    }
                    S::AndB32 | S::AndB64 | S::AndPred => {
                        let (a, b) = (g(0, width), g(1, width));
                        Bits { zero: (a.zero | b.zero) & all, one: (a.one & b.one) & all }
                    }
                    S::OrB32 | S::OrB64 | S::OrPred => {
                        let (a, b) = (g(0, width), g(1, width));
                        Bits { zero: (a.zero & b.zero) & all, one: (a.one | b.one) & all }
                    }
                    S::XorB32 | S::XorB64 | S::XorPred => {
                        let (a, b) = (g(0, width), g(1, width));
                        let k = a.known() & b.known() & all;
                        let ones = (a.one ^ b.one) & k;
                        Bits { zero: k & !ones, one: ones }
                    }
                    S::NotB32 | S::NotB64 | S::NotPred => {
                        let a = g(0, width);
                        Bits { zero: a.one & all, one: a.zero & all }
                    }
                    S::AddU32 | S::AddU64 => bits_add(g(0, width), g(1, width), false, all),
                    S::SubU32 | S::SubU64 => {
                        let (a, b) = (g(0, width), g(1, width));
                        bits_add(a, Bits { zero: b.one, one: b.zero }, true, all)
                    }
                    S::MulLoU32 | S::MulLoU64 => bits_mul(g(0, width), g(1, width), all),
                    S::MulWideU32 => bits_mul(
                        Bits { zero: g(0, 32).zero | !0xFFFF_FFFF, one: g(0, 32).one },
                        Bits { zero: g(1, 32).zero | !0xFFFF_FFFF, one: g(1, 32).one },
                        u64::MAX,
                    ),
                    S::MadLoU32 | S::MadLoU64 => {
                        let p = bits_mul(g(0, width), g(1, width), all);
                        bits_add(p, g(2, width), false, all)
                    }
                    S::ShlB32 | S::ShlB64 => {
                        if let Operand::Imm(imm) = srcs[1] {
                            let s = imm.bits() as u32;
                            if s >= width {
                                return Bits::constant(0, width);
                            }
                            let a = g(0, width);
                            let low = width_mask(s);
                            Bits { zero: ((a.zero << s) | low) & all, one: (a.one << s) & all }
                        } else {
                            Bits::default()
                        }
                    }
                    S::ShrU32 | S::ShrU64 => {
                        let a = g(0, width);
                        if let Operand::Imm(imm) = srcs[1] {
                            let s = (imm.bits() as u32).min(width);
                            let top = if s >= width { all } else { all & !(all >> s) };
                            let shifted_z = if s >= 64 { 0 } else { a.zero >> s };
                            let shifted_o = if s >= 64 { 0 } else { a.one >> s };
                            Bits { zero: (shifted_z | top) & all, one: shifted_o & all }
                        } else {
                            Bits::at_most(a.max_unsigned(width), width)
                        }
                    }
                    S::ShrS32 | S::ShrS64 => {
                        if let Operand::Imm(imm) = srcs[1] {
                            let s = (imm.bits() as u32).min(width);
                            let a = g(0, width);
                            let sign = 1u64 << (width - 1);
                            let top = if s >= width { all } else { all & !(all >> s) };
                            let z = if s >= 64 { 0 } else { a.zero >> s }
                                | if (a.zero & sign) != 0 { top } else { 0 };
                            let o = if s >= 64 { 0 } else { a.one >> s }
                                | if (a.one & sign) != 0 { top } else { 0 };
                            Bits { zero: z & all, one: o & all }
                        } else {
                            Bits::default()
                        }
                    }
                    S::CvtU64U32 | S::CvtU32U16 | S::CvtU16U32 | S::CvtU32U64 | S::CvtS32U32
                    | S::CvtU32S32 => {
                        let src_w = op.typing().inputs[0].bits;
                        let a = g(0, src_w);
                        let src_mask = width_mask(src_w);
                        Bits { zero: (a.zero | !src_mask) & all, one: a.one & src_mask & all }
                    }
                    S::CvtS64S32 => {
                        let a = g(0, 32);
                        let top = !0xFFFF_FFFFu64;
                        let sign = 1u64 << 31;
                        Bits {
                            zero: a.zero | if (a.zero & sign) != 0 { top } else { 0 },
                            one: a.one | if (a.one & sign) != 0 { top } else { 0 },
                        }
                    }
                    S::SelpU16 | S::SelpB32 | S::SelpU32 | S::SelpB64 => {
                        let (a, b) = (g(0, width), g(1, width));
                        a.meet(b)
                    }
                    S::RemU32 | S::RemU64 => {
                        let (a, b) = (g(0, width), g(1, width));
                        let div_max = b.max_unsigned(width);
                        let rem_max = a.max_unsigned(width).min(div_max.saturating_sub(1));
                        Bits::at_most(rem_max, width)
                    }
                    S::DivU32 | S::DivU64 => {
                        let (a, b) = (g(0, width), g(1, width));
                        let d_min = b.min_unsigned().max(1);
                        Bits::at_most(a.max_unsigned(width) / d_min, width)
                    }
                    S::MinU32 | S::MinU64 => {
                        let (a, b) = (g(0, width), g(1, width));
                        Bits::at_most(a.max_unsigned(width).min(b.max_unsigned(width)), width)
                    }
                    S::PopcB32 | S::PopcB64 | S::ClzB32 | S::ClzB64 => Bits::at_most(64, width),
                    other if other.typing().compare.is_some() => Bits { zero: all & !1, one: 0 },
                    _ => Bits::default(),
                }
            }
            _ => Bits::default(),
        }
    }
}

fn bits_add(a: Bits, b: Bits, carry: bool, all: u64) -> Bits {
    let c = u64::from(carry);
    let low = a.one.wrapping_add(b.one).wrapping_add(c);
    let a_max = !a.zero & all;
    let b_max = !b.zero & all;
    let high = a_max.wrapping_add(b_max).wrapping_add(c);
    let low_carry = low ^ a.one ^ b.one;
    let high_carry = high ^ a_max ^ b_max;
    let sure = a.known() & b.known() & !(low_carry ^ high_carry) & all;
    Bits { zero: !low & sure, one: low & sure }
}

fn bits_mul(a: Bits, b: Bits, all: u64) -> Bits {
    let low_known = a.known().trailing_ones().min(b.known().trailing_ones());
    let zeros = a.zero.trailing_ones().saturating_add(b.zero.trailing_ones());
    let low_mask = width_mask(low_known) & all;
    let one = a.one.wrapping_mul(b.one) & low_mask;
    let mut zero = (!one & low_mask) | (width_mask(zeros) & all & !one);
    let x = !a.zero & all;
    let y = !b.zero & all;
    if let Some(prod) = x.checked_mul(y)
        && prod <= all
    {
        zero |= Bits::at_most(prod, 64).zero & all;
    }
    Bits { zero: zero & all, one: one & all }
}

/// Recognizes a PTX bit-swizzle sequence matching [`rime_cute::Swizzle`]:
/// `dst = xor(x, shl(and(shr(x, base + shift), (1 << bits) - 1), base))`
/// or the fused byte-shifted form `dst = xor(x, and(shr(x, shift), mask_shifted))`.
pub fn match_cute_swizzle(
    func: &OptFunc,
    du: &DefUse,
    dst_inst: &PtxInst<RegId>,
) -> Option<(RegId, Swizzle)> {
    let PtxInst::Scalar { op: ScalarOp::XorB32, srcs, .. } = dst_inst else {
        return None;
    };
    let (Operand::Reg(lhs), Operand::Reg(rhs)) = (&srcs[0], &srcs[1]) else {
        return None;
    };
    for (x, shifted) in [(*lhs, *rhs), (*rhs, *lhs)] {
        let Some((sb, si)) = du.single_def[shifted as usize] else { continue };
        match &func.blocks[sb as usize].insts[si].inst {
            // Form 1: `and.b32 shifted, (shr.u32 x, shift), mask` where `mask == ((1<<B)-1) << M`.
            PtxInst::Scalar { op: ScalarOp::AndB32, srcs: a_srcs, .. } => {
                let (Operand::Reg(shr_r), Operand::Imm(mask_imm)) = (&a_srcs[0], &a_srcs[1]) else {
                    continue;
                };
                let mask = mask_imm.bits() as u32;
                if mask == 0 {
                    continue;
                }
                let base = mask.trailing_zeros();
                let shifted_mask = mask >> base;
                if shifted_mask & (shifted_mask + 1) != 0 {
                    continue;
                }
                let bits = shifted_mask.count_ones();
                let Some((rb, ri)) = du.single_def[*shr_r as usize] else { continue };
                if let PtxInst::Scalar { op: ScalarOp::ShrU32, srcs: r_srcs, .. } =
                    &func.blocks[rb as usize].insts[ri].inst
                    && r_srcs[0] == Operand::Reg(x)
                    && let Operand::Imm(sh_imm) = r_srcs[1]
                {
                    let shift = sh_imm.bits() as u32;
                    if let Some(swz) = Swizzle::new(bits as u8, base as u8, shift as u8) {
                        return Some((x, swz));
                    }
                }
            }
            // Form 2: `shl.b32 shifted, (and.b32 (shr.u32 x, base + shift), (1<<B)-1), base`.
            PtxInst::Scalar { op: ScalarOp::ShlB32, srcs: l_srcs, .. } => {
                let (Operand::Reg(and_r), Operand::Imm(base_imm)) = (&l_srcs[0], &l_srcs[1]) else {
                    continue;
                };
                let base = base_imm.bits() as u32;
                let Some((ab, ai)) = du.single_def[*and_r as usize] else { continue };
                let PtxInst::Scalar { op: ScalarOp::AndB32, srcs: a_srcs, .. } =
                    &func.blocks[ab as usize].insts[ai].inst
                else {
                    continue;
                };
                let (Operand::Reg(shr_r), Operand::Imm(mask_imm)) = (&a_srcs[0], &a_srcs[1]) else {
                    continue;
                };
                let m = mask_imm.bits() as u32;
                if m == 0 || m & (m + 1) != 0 {
                    continue;
                }
                let bits = m.count_ones();
                let Some((rb, ri)) = du.single_def[*shr_r as usize] else { continue };
                if let PtxInst::Scalar { op: ScalarOp::ShrU32, srcs: r_srcs, .. } =
                    &func.blocks[rb as usize].insts[ri].inst
                    && r_srcs[0] == Operand::Reg(x)
                    && let Operand::Imm(sh_imm) = r_srcs[1]
                {
                    let total_shift = sh_imm.bits() as u32;
                    if total_shift >= base
                        && let Some(swz) = Swizzle::new(bits as u8, base as u8, (total_shift - base) as u8)
                    {
                        return Some((x, swz));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Non-negativity & non-zero facts combining [`KnownBits`] with dominating branch conditions
/// (adapted from MIT-licensed `rysana-os/ftlc` `src/cuda/ptx/analysis/ranges.cpp`).
pub struct ValueRanges<'a> {
    func: &'a OptFunc,
    cfg: &'a CfgInfo,
    du: &'a DefUse,
    kb: &'a KnownBits,
}

impl<'a> ValueRanges<'a> {
    pub fn new(func: &'a OptFunc, cfg: &'a CfgInfo, du: &'a DefUse, kb: &'a KnownBits) -> Self {
        Self { func, cfg, du, kb }
    }

    /// True if `op` is provably non-negative as a signed 32-bit integer at block `at`.
    pub fn is_nonneg_i32(&self, op: &Operand<RegId>, at: BlockId) -> bool {
        match op {
            Operand::Imm(imm) => (imm.bits() as u32 as i32) >= 0,
            Operand::Special(sreg) => {
                let (_, hi) = special_reg_bounds(*sreg, &self.func.directives, self.func.target);
                hi <= i32::MAX as u64
            }
            Operand::Reg(r) => {
                if self.kb.of_reg(*r).is_nonneg_i32() {
                    return true;
                }
                self.branch_proves_nonneg(*r, at)
            }
            Operand::Symbol(_) => false,
        }
    }

    /// True if `op` is provably non-zero at block `at`.
    pub fn is_nonzero(&self, op: &Operand<RegId>, at: BlockId, width: u32) -> bool {
        match op {
            Operand::Imm(imm) => (imm.bits() & width_mask(width)) != 0,
            Operand::Special(SpecialReg::Ntid(_) | SpecialReg::Nctaid(_)) => true,
            Operand::Reg(r) => {
                if (self.kb.of_reg(*r).one & width_mask(width)) != 0 {
                    return true;
                }
                self.branch_proves_nonzero(*r, at)
            }
            _ => false,
        }
    }

    fn walk_dom_guards(&self, at: BlockId, mut check: impl FnMut(ScalarOp, &[Operand<RegId>], bool) -> bool) -> bool {
        let mut cur = at;
        for _ in 0..12 {
            let Some(dom) = self.cfg.idom[cur as usize] else { break };
            if dom == cur {
                break;
            }
            if self.func.blocks[cur as usize].preds.as_slice() == [dom]
                && let Some(OptInst { guard: Some(g), inst: PtxInst::Bra { target }, .. }) =
                    self.func.blocks[dom as usize].insts.last()
            {
                let taken = self.func.blocks[cur as usize].label.as_deref() == Some(target.as_str());
                let pred_holds = taken != g.negated;
                if let Some((pb, pi)) = self.du.single_def[g.pred as usize]
                    && let PtxInst::Scalar { op, srcs, .. } = &self.func.blocks[pb as usize].insts[pi].inst
                    && check(*op, srcs, pred_holds)
                {
                    return true;
                }
            }
            cur = dom;
        }
        false
    }

    fn branch_proves_nonneg(&self, r: RegId, at: BlockId) -> bool {
        self.walk_dom_guards(at, |op, srcs, holds| {
            let Some((mut cmp, ty)) = op.typing().int_order() else { return false };
            if ty.bits != 32 || !matches!(ty.basic, crate::codegen::typing::Basic::Signed) {
                return false;
            }
            if !holds {
                cmp = cmp.negate();
            }
            let (x, y) = (&srcs[0], &srcs[1]);
            let (cmp, rhs) = if *x == Operand::Reg(r) {
                (cmp, y)
            } else if *y == Operand::Reg(r) {
                (cmp.flip(), x)
            } else {
                return false;
            };
            let Operand::Imm(imm) = rhs else { return false };
            let k = imm.bits() as u32 as i32;
            matches!(
                (cmp, k),
                (Comparison::Ge, 0..=i32::MAX)
                    | (Comparison::Gt, -1..=i32::MAX)
                    | (Comparison::Eq, 0..=i32::MAX)
            )
        })
    }

    fn branch_proves_nonzero(&self, r: RegId, at: BlockId) -> bool {
        self.walk_dom_guards(at, |op, srcs, holds| {
            let Some((mut cmp, ty)) = op.typing().int_order() else { return false };
            if !holds {
                cmp = cmp.negate();
            }
            let (x, y) = (&srcs[0], &srcs[1]);
            let (cmp, rhs) = if *x == Operand::Reg(r) {
                (cmp, y)
            } else if *y == Operand::Reg(r) {
                (cmp.flip(), x)
            } else {
                return false;
            };
            let Operand::Imm(imm) = rhs else { return false };
            let k = imm.bits() & width_mask(ty.bits);
            match cmp {
                Comparison::Ne => k == 0,
                Comparison::Eq => k != 0,
                Comparison::Gt => matches!(ty.basic, crate::codegen::typing::Basic::Unsigned) || (k as i64) >= 0,
                Comparison::Ge => k != 0 && (matches!(ty.basic, crate::codegen::typing::Basic::Unsigned) || (k as i64) > 0),
                _ => false,
            }
        })
    }
}
