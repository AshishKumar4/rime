//! Uniform-register (`UR`) hoisting, address/offset folding, linear sum sharing, stride strength
//! reduction, and SMEM matrix descriptor optimization (`#![forbid(unsafe_code)]`).
//!
//! Target-parameterized uniformly across ALL NVIDIA architectures (`sm_80`..`sm_120a`) through
//! [`OptTarget`] and composed with [`rime_cute::decode_smem_matrix_desc`].
//!
//! Algorithms adapted from MIT-licensed `rysana-os/ftlc` (Copyright (c) 2026 Rysana, Inc.,
//! `src/cuda/ptx/addresses/{offsets,spaces,strides,sum_reuse}.cpp`).

use std::collections::{HashMap, HashSet};

use rime_cute::decode_smem_matrix_desc;

use crate::codegen::inst::{Addr, Imm, Operand, PtxInst, ScalarOp, Space, Tcgen05A, WgmmaA};
use crate::codegen::ir::PtxType;
use crate::codegen::opt::analysis::{DefUse, Uniformity};
use crate::codegen::opt::cfg::CfgInfo;
use crate::codegen::opt::ir::{
    BlockId, OptFunc, OptInst, RegId, mov_op_for, visit_defs,
};

/// Runs all UR-hoisting, address-offset folding, sum-sharing, stride-reduction, and descriptor
/// passes uniformly across all targets.
pub fn optimize_addresses(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    changed |= one_shared_base(func, cfg);
    changed |= thread_part_last(func, cfg);
    changed |= share_linear_sums(func, cfg);
    changed |= split_loop_invariant_sums(func, cfg);
    changed |= reduce_loop_strides(func, cfg);
    changed |= optimize_smem_descriptors(func, cfg);
    changed |= many_descriptors_beside_uses(func, cfg);
    changed |= fold_addr_immediates(func, cfg);
    changed
}

/// Unifies multiple `mov.{u64,u32} dst, <extern_shared_sym>` reads of the dynamic shared memory
/// base into one dominating uniform base outside loops (adapted from `ftlc` `one_shared_base`).
pub fn one_shared_base(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let Some(ref smem_sym) = func.extern_shared_sym.clone() else {
        return false;
    };
    // Group all unguarded unpinned `mov.{u32,u64} dst, smem_sym` by `(PtxType, RegBudgetSeg)`.
    let mut by_key: HashMap<(PtxType, crate::codegen::opt::ir::RegBudgetSeg), Vec<(BlockId, usize, RegId)>> =
        HashMap::new();
    for &bid in &cfg.rpo {
        let seg = cfg.segments[bid as usize];
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            if let PtxInst::Scalar {
                op: ScalarOp::MovU32 | ScalarOp::MovB32 | ScalarOp::MovU64 | ScalarOp::MovB64,
                dst,
                srcs,
            } = &s.inst
                && srcs.as_slice() == [Operand::Symbol(smem_sym.clone())]
                && !func.regs[*dst as usize].pinned
            {
                let dty = func.regs[*dst as usize].ty;
                by_key.entry((dty, seg)).or_default().push((bid, idx, *dst));
            }
        }
    }

    let mut changed = false;
    for ((ty, seg), sites) in by_key {
        let has_in_loop = sites.iter().any(|&(b, _, _)| cfg.loop_depth[b as usize] > 0);
        if sites.len() < 2 && !has_in_loop {
            continue;
        }
        let Some(mov_op) = mov_op_for(ty) else { continue };
        // Compute nearest common dominator of all sites, climbing out of loops within `seg`.
        let mut dom = sites[0].0;
        for &(b, _, _) in &sites[1..] {
            let Some(c) = cfg.nearest_common_dom(dom, b) else {
                dom = u32::MAX;
                break;
            };
            dom = c;
        }
        if dom == u32::MAX {
            continue;
        }
        while cfg.loop_depth[dom as usize] > 0 {
            let Some(parent) = cfg.idom[dom as usize] else { break };
            if parent == dom || cfg.segments[parent as usize] != seg || func.blocks[parent as usize].has_setmaxnreg() {
                break;
            }
            dom = parent;
        }
        if cfg.segments[dom as usize] != seg || func.blocks[dom as usize].has_setmaxnreg() {
            continue;
        }
        // Only hoist if every site is reachable without crossing `setmaxnreg`.
        if !sites.iter().all(|&(b, _, _)| cfg.path_free_of_setmaxnreg(func, dom, b)) {
            continue;
        }
        // If `sites` has only 1 element and `dom == sites[0].0`, nothing improved.
        if sites.len() == 1 && dom == sites[0].0 {
            continue;
        }
        let shared_base = func.alloc_reg(ty);
        // Insert base materialization at the start of `dom` (or before terminator if `dom` has other ops).
        let insert_at = if dom == sites[0].0 {
            sites.iter().filter(|&&(b, _, _)| b == dom).map(|&(_, i, _)| i).min().unwrap_or(0)
        } else {
            let len = func.blocks[dom as usize].insts.len();
            if func.blocks[dom as usize].terminator().is_some() { len - 1 } else { len }
        };
        func.blocks[dom as usize].insts.insert(
            insert_at,
            OptInst::unguarded(PtxInst::Scalar {
                op: mov_op,
                dst: shared_base,
                srcs: vec![Operand::Symbol(smem_sym.clone())],
            }),
        );
        for (b, i, dst) in sites {
            let adj_i = if b == dom && i >= insert_at { i + 1 } else { i };
            func.blocks[b as usize].insts[adj_i].inst = PtxInst::Scalar {
                op: mov_op,
                dst,
                srcs: vec![Operand::Reg(shared_base)],
            };
        }
        changed = true;
    }

    changed
}

/// Harvested from `ftlc/addresses/spaces.cpp` (`ThreadParts` / `thread_part_last`):
/// Reassociates modular integer address sums inside loops from `((base + thread_part) + uniform_off)`
/// to `((base + uniform_off) + thread_part)` so `ptxas` allocates the uniform tile/loop base into
/// Uniform Registers (`UR`) across ALL `sm_80`..`sm_120a` targets!
///
/// Formally proven sound in `rust/lean/Rime/Ptx/Opt.lean` (`thread_part_last_sound`): unsigned
/// modular addition mod `2^w` is strictly associative and commutative with zero overflow UB.
pub fn thread_part_last(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let uni = Uniformity::compute(func, cfg);
    let mut changed = false;

    for &bid in &cfg.rpo {
        if cfg.loop_depth[bid as usize] == 0 {
            continue;
        }
        let mut idx = 0;
        while idx < func.blocks[bid as usize].insts.len() {
            let s = &func.blocks[bid as usize].insts[idx];
            if s.guard.is_some() || s.pinned_stmt {
                idx += 1;
                continue;
            }
            let PtxInst::Scalar { op: op @ (ScalarOp::AddU64 | ScalarOp::AddU32), dst, srcs } = &s.inst
            else {
                idx += 1;
                continue;
            };
            if func.regs[*dst as usize].is_smem_desc {
                idx += 1;
                continue;
            }
            // Look for `dst = inner + uniform_rhs` (or `uniform_rhs + inner`) where `inner` is
            // single-def `inner = uniform_lhs + thread_part` (or `thread_part + uniform_lhs`).
            let add_op = *op;
            let dst_reg = *dst;
            let mut matched = None;
            for side in 0..2 {
                let Operand::Reg(inner_r) = srcs[side] else { continue };
                let outer_u = &srcs[1 - side];
                if !uni.is_operand_uniform(outer_u) || uni.is_uniform[inner_r as usize] {
                    continue;
                }
                let Some((ib, ii)) = du.single_def[inner_r as usize] else { continue };
                if !cfg.same_budget_segment(ib, bid) {
                    continue;
                }
                let inner_s = &func.blocks[ib as usize].insts[ii];
                if inner_s.guard.is_some() || inner_s.pinned_stmt {
                    continue;
                }
                let PtxInst::Scalar { op: iop, srcs: isrcs, .. } = &inner_s.inst else { continue };
                if *iop != add_op {
                    continue;
                }
                let u0 = uni.is_operand_uniform(&isrcs[0]);
                let u1 = uni.is_operand_uniform(&isrcs[1]);
                if u0 == u1 {
                    continue;
                }
                let (inner_u, thread_part) = if u0 {
                    (isrcs[0].clone(), isrcs[1].clone())
                } else {
                    (isrcs[1].clone(), isrcs[0].clone())
                };
                // Verify both operands still reach `(bid, idx)`!
                let reaches = |o: &Operand<RegId>| match o {
                    Operand::Reg(r) => du.value_reaches(func, cfg, *r, ib, ii, bid, idx),
                    _ => true,
                };
                if reaches(&inner_u) && reaches(&thread_part) {
                    // Only reassociate if moving `inner_u + outer_u` together makes a genuine
                    // uniform sum (skip if `outer_u` is an immediate and `inner_u` is a reg, unless
                    // `ib` is outside the loop so `(inner_u + outer_u)` can hoist/share in URs!).
                    let profitable = !matches!(outer_u, Operand::Imm(_))
                        || cfg.loop_depth[ib as usize] < cfg.loop_depth[bid as usize];
                    if profitable {
                        matched = Some((inner_u, outer_u.clone(), thread_part));
                        break;
                    }
                }
            }

            if let Some((inner_u, outer_u, thread_part)) = matched {
                let dty = func.regs[dst_reg as usize].ty;
                let uni_sum = func.alloc_reg(dty);
                func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                    op: add_op,
                    dst: dst_reg,
                    srcs: vec![Operand::Reg(uni_sum), thread_part],
                };
                func.blocks[bid as usize].insts.insert(
                    idx,
                    OptInst::unguarded(PtxInst::Scalar {
                        op: add_op,
                        dst: uni_sum,
                        srcs: vec![inner_u, outer_u],
                    }),
                );
                changed = true;
                idx += 2;
                continue;
            }
            idx += 1;
        }
    }

    changed
}

/// Flattened affine linear sum modulo `2^w`: `sum_i (coeff_i * reg_i) + constant`.
/// Composes cleanly with linear mode-stride address algebra (`rime-cute`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct LinearSum {
    terms: Vec<(RegId, i64)>,
    constant: i64,
}

impl LinearSum {
    const MAX_TERMS: usize = 6;

    fn constant(c: i64) -> Self {
        Self { terms: Vec::new(), constant: c }
    }

    fn single(r: RegId) -> Self {
        Self { terms: vec![(r, 1)], constant: 0 }
    }

    fn add_term(&mut self, r: RegId, coeff: i64, bits64: bool) -> bool {
        if coeff == 0 {
            return true;
        }
        match self.terms.binary_search_by_key(&r, |&(reg, _)| reg) {
            Ok(pos) => {
                let next = wrap_signed(self.terms[pos].1.wrapping_add(coeff), bits64);
                if next == 0 {
                    self.terms.remove(pos);
                } else {
                    self.terms[pos].1 = next;
                }
                true
            }
            Err(pos) => {
                if self.terms.len() >= Self::MAX_TERMS {
                    return false;
                }
                self.terms.insert(pos, (r, wrap_signed(coeff, bits64)));
                true
            }
        }
    }

    fn add_sum(&mut self, other: &Self, sign: i64, bits64: bool) -> bool {
        for &(r, k) in &other.terms {
            if !self.add_term(r, wrap_signed(k.wrapping_mul(sign), bits64), bits64) {
                return false;
            }
        }
        self.constant = wrap_signed(
            self.constant.wrapping_add(other.constant.wrapping_mul(sign)),
            bits64,
        );
        true
    }
}

#[inline]
const fn wrap_signed(v: i64, bits64: bool) -> i64 {
    if bits64 { v } else { (v as i32) as i64 }
}

fn compute_linear_sum(
    func: &OptFunc,
    du: &DefUse,
    op: &Operand<RegId>,
    bits64: bool,
    memo: &mut HashMap<(RegId, bool), LinearSum>,
    depth: usize,
) -> LinearSum {
    match op {
        Operand::Imm(imm) => LinearSum::constant(wrap_signed(imm.bits() as i64, bits64)),
        Operand::Reg(r) => {
            if let Some(cached) = memo.get(&(*r, bits64)) {
                return cached.clone();
            }
            let mut result = LinearSum::single(*r);
            if depth < 12
                && let Some((db, di)) = du.single_def[*r as usize]
                && let PtxInst::Scalar { op: sop, srcs, .. } = &func.blocks[db as usize].insts[di].inst
                && matches!(
                    (*sop, bits64),
                    (ScalarOp::AddU32 | ScalarOp::SubU32, false)
                        | (ScalarOp::AddU64 | ScalarOp::SubU64, true)
                )
            {
                let mut lhs = compute_linear_sum(func, du, &srcs[0], bits64, memo, depth + 1);
                let rhs = compute_linear_sum(func, du, &srcs[1], bits64, memo, depth + 1);
                let sign = if matches!(sop, ScalarOp::AddU32 | ScalarOp::AddU64) { 1 } else { -1 };
                if lhs.add_sum(&rhs, sign, bits64) {
                    result = lhs;
                }
            }
            memo.insert((*r, bits64), result.clone());
            result
        }
        _ => LinearSum::constant(0),
    }
}

/// Harvested from `ftlc/addresses/sum_reuse.cpp` (`SumSharer::run`):
/// Recognizes multi-term linear sums with identical variable terms differing only by a constant
/// offset (`sum2 = sum1 + (c2 - c1)`), rewriting `sum2` into a single `add` from the dominating
/// `sum1` (so the constant delta folds straight into `[sum1 + delta]`)!
pub fn share_linear_sums(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut memo: HashMap<(RegId, bool), LinearSum> = HashMap::new();
    // Map `(terms, ty, segment)` -> list of `(reg, constant, def_block)`.
    let mut seen: HashMap<(Vec<(RegId, i64)>, PtxType, crate::codegen::opt::ir::RegBudgetSeg), Vec<(RegId, i64, BlockId)>> =
        HashMap::new();
    let mut changed = false;

    for &bid in &cfg.rpo {
        let seg = cfg.segments[bid as usize];
        let len = func.blocks[bid as usize].insts.len();
        for idx in 0..len {
            let s = &func.blocks[bid as usize].insts[idx];
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            let PtxInst::Scalar {
                op: op @ (ScalarOp::AddU32 | ScalarOp::SubU32 | ScalarOp::AddU64 | ScalarOp::SubU64),
                dst,
                srcs,
            } = &s.inst
            else {
                continue;
            };
            let dst_reg = *dst;
            if du.single_def[dst_reg as usize] != Some((bid, idx))
                || func.regs[dst_reg as usize].pinned
                || func.regs[dst_reg as usize].is_smem_desc
            {
                continue;
            }
            // Skip if already `add reg, imm` (already canonicalized).
            let already_shifted = matches!(op, ScalarOp::AddU32 | ScalarOp::AddU64)
                && matches!(srcs[1], Operand::Imm(_));
            let bits64 = matches!(op, ScalarOp::AddU64 | ScalarOp::SubU64);
            let sum = compute_linear_sum(func, &du, &Operand::Reg(dst_reg), bits64, &mut memo, 0);
            if sum.terms.len() < 2 {
                continue;
            }
            let dty = func.regs[dst_reg as usize].ty;
            let key = (sum.terms.clone(), dty, seg);
            let entries = seen.entry(key).or_default();
            let earlier = entries.iter().rev().take(12).find(|&&(er, _, eb)| {
                er != dst_reg
                    && (eb == bid || cfg.dominates(eb, bid))
                    && cfg.path_free_of_setmaxnreg(func, eb, bid)
            });
            if let Some(&(er, ec, _)) = earlier
                && !already_shifted
            {
                let delta = wrap_signed(sum.constant.wrapping_sub(ec), bits64);
                let new_inst = if delta == 0 {
                    mov_op_for(dty).map(|m| PtxInst::Scalar {
                        op: m,
                        dst: dst_reg,
                        srcs: vec![Operand::Reg(er)],
                    })
                } else {
                    let delta_u = if bits64 { delta as u64 } else { u64::from(delta as u32) };
                    Some(PtxInst::Scalar {
                        op: if bits64 { ScalarOp::AddU64 } else { ScalarOp::AddU32 },
                        dst: dst_reg,
                        srcs: vec![Operand::Reg(er), Operand::Imm(Imm::Dec(delta_u))],
                    })
                };
                if let Some(ni) = new_inst {
                    func.blocks[bid as usize].insts[idx].inst = ni;
                    changed = true;
                }
            }
            entries.push((dst_reg, sum.constant, bid));
        }
    }

    changed
}

/// Harvested from `ftlc/addresses/sum_reuse.cpp` (`SumSharer::split_invariants`):
/// Inside a simple loop, if a linear sum combines `>= 2` loop-invariant registers and `1`
/// loop-varying register, factors the loop-invariant sum into the loop preheader!
pub fn split_loop_invariant_sums(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    if cfg.loops.is_empty() {
        return false;
    }
    let du = DefUse::compute(func);
    let mut memo: HashMap<(RegId, bool), LinearSum> = HashMap::new();
    let mut changed = false;

    for lp in &cfg.loops {
        let Some(pre) = lp.preheader else { continue };
        if func.blocks[pre as usize].has_setmaxnreg() || func.blocks[pre as usize].has_nounroll() {
            continue;
        }
        let is_outside = |r: RegId| -> bool {
            du.single_def[r as usize]
                .is_some_and(|(db, _)| !lp.contains(db) && cfg.dominates(db, pre))
        };

        let mut rewrites: Vec<(BlockId, usize, RegId, bool, Vec<(RegId, i64)>, RegId, i64)> = Vec::new();
        for &bid in &lp.body {
            if cfg.loop_depth[bid as usize] != lp.depth || func.blocks[bid as usize].has_setmaxnreg() {
                continue;
            }
            for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
                if s.guard.is_some() || s.pinned_stmt {
                    continue;
                }
                let PtxInst::Scalar {
                    op: op @ (ScalarOp::AddU32 | ScalarOp::SubU32 | ScalarOp::AddU64 | ScalarOp::SubU64),
                    dst,
                    ..
                } = &s.inst
                else {
                    continue;
                };
                if du.single_def[*dst as usize] != Some((bid, idx))
                    || func.regs[*dst as usize].pinned
                    || func.regs[*dst as usize].is_smem_desc
                {
                    continue;
                }
                // Only factor outermost sums (not inner single-use sums feeding another sum in the loop).
                if du.use_count(*dst) == 1 {
                    let (ub, ui) = du.uses[*dst as usize][0];
                    if lp.contains(ub)
                        && matches!(
                            func.blocks[ub as usize].insts[ui].inst,
                            PtxInst::Scalar {
                                op: ScalarOp::AddU32 | ScalarOp::SubU32 | ScalarOp::AddU64 | ScalarOp::SubU64,
                                ..
                            }
                        )
                    {
                        continue;
                    }
                }
                let bits64 = matches!(op, ScalarOp::AddU64 | ScalarOp::SubU64);
                let sum = compute_linear_sum(func, &du, &Operand::Reg(*dst), bits64, &mut memo, 0);
                if sum.terms.len() < 3 {
                    continue;
                }
                let mut inv_terms = Vec::new();
                let mut moving: Option<RegId> = None;
                let mut ok = true;
                for &(r, k) in &sum.terms {
                    if k != 1 && k != -1 {
                        ok = false;
                        break;
                    }
                    if is_outside(r) {
                        inv_terms.push((r, k));
                    } else if moving.is_none() && k == 1 && du.is_single_def(r) {
                        moving = Some(r);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok
                    && inv_terms.len() >= 2
                    && inv_terms.iter().any(|&(_, k)| k == 1)
                    && let Some(mov_r) = moving
                {
                    rewrites.push((bid, idx, *dst, bits64, inv_terms, mov_r, sum.constant));
                    if rewrites.len() >= 8 {
                        break;
                    }
                }
            }
        }

        for (bid, idx, dst, bits64, inv_terms, mov_r, constant) in rewrites {
            let dty = func.regs[dst as usize].ty;
            let add_op = if bits64 { ScalarOp::AddU64 } else { ScalarOp::AddU32 };
            let sub_op = if bits64 { ScalarOp::SubU64 } else { ScalarOp::SubU32 };
            // Materialize `fixed = inv_terms` in `pre` before its terminator.
            let mut pre_insts = Vec::new();
            let mut fixed: Option<RegId> = None;
            for sign in [1i64, -1i64] {
                for &(r, k) in &inv_terms {
                    if k != sign {
                        continue;
                    }
                    fixed = Some(match fixed {
                        None => r,
                        Some(acc) => {
                            let tmp = func.alloc_reg(dty);
                            pre_insts.push(OptInst::unguarded(PtxInst::Scalar {
                                op: if sign > 0 { add_op } else { sub_op },
                                dst: tmp,
                                srcs: vec![Operand::Reg(acc), Operand::Reg(r)],
                            }));
                            tmp
                        }
                    });
                }
            }
            let Some(mut fixed_r) = fixed else { continue };
            if constant != 0 {
                let tmp = func.alloc_reg(dty);
                let cu = if bits64 { constant as u64 } else { u64::from(constant as u32) };
                pre_insts.push(OptInst::unguarded(PtxInst::Scalar {
                    op: add_op,
                    dst: tmp,
                    srcs: vec![Operand::Reg(fixed_r), Operand::Imm(Imm::Dec(cu))],
                }));
                fixed_r = tmp;
            }
            let pre_len = func.blocks[pre as usize].insts.len();
            let pre_at = if func.blocks[pre as usize].terminator().is_some() { pre_len - 1 } else { pre_len };
            func.blocks[pre as usize].insts.splice(pre_at..pre_at, pre_insts);
            func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                op: add_op,
                dst,
                srcs: vec![Operand::Reg(mov_r), Operand::Reg(fixed_r)],
            };
            changed = true;
        }
    }

    changed
}

/// Harvested from `ftlc/addresses/strides.cpp` (`StrideReducer`):
/// Strength-reduces loop-carried `mul.lo.{u32,u64} dst, iv, stride` (for non-power-of-2
/// loop-invariant `stride` and canonical induction variable `iv += step`) into a loop-carried
/// additive pointer/offset updated by `stride * step` at the latch!
pub fn reduce_loop_strides(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    if cfg.loops.is_empty() {
        return false;
    }
    let du = DefUse::compute(func);
    let mut changed = false;

    for lp in &cfg.loops {
        if !lp.is_simple() {
            continue;
        }
        let pre = lp.preheader.expect("simple loop has preheader");
        let latch = lp.latches[0];
        if func.blocks[pre as usize].has_setmaxnreg()
            || lp.body.iter().any(|&b| {
                func.blocks[b as usize].has_setmaxnreg()
                    || func.blocks[b as usize].insts.iter().any(|s| s.pinned_stmt)
            })
        {
            continue;
        }

        // 1. Identify canonical induction variables: exactly 1 unguarded def in `lp.body`
        //    of form `iv = add.{u32,u64} iv, step_imm` at `latch` (dominating back-edge, step > 0),
        //    and all other defs strictly outside `lp` dominating `pre`.
        let mut ivs: HashMap<RegId, (bool, u64, usize)> = HashMap::new(); // iv -> (bits64, step, latch_idx)
        for (l_idx, s) in func.blocks[latch as usize].insts.iter().enumerate() {
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            let PtxInst::Scalar { op: op @ (ScalarOp::AddU32 | ScalarOp::AddU64), dst, srcs } = &s.inst
            else {
                continue;
            };
            let iv = *dst;
            let [Operand::Reg(src_r), Operand::Imm(step_imm)] = srcs.as_slice() else { continue };
            if *src_r != iv || step_imm.bits() == 0 || func.regs[iv as usize].pinned {
                continue;
            }
            let bits64 = *op == ScalarOp::AddU64;
            let in_defs: Vec<_> = du.defs[iv as usize].iter().filter(|d| lp.contains(d.block)).collect();
            let out_defs: Vec<_> = du.defs[iv as usize].iter().filter(|d| !lp.contains(d.block)).collect();
            if in_defs.len() == 1
                && !out_defs.is_empty()
                && out_defs.iter().all(|d| cfg.dominates(d.block, pre))
            {
                ivs.insert(iv, (bits64, step_imm.bits(), l_idx));
            }
        }
        if ivs.is_empty() {
            continue;
        }

        // 2. Find non-power-of-2 `mul.lo.{u32,u64} dst, iv, stride` inside `lp.body` before `latch_idx`
        //    (when `bid == latch`) where `stride` is loop-invariant.
        let mut reduced_count = 0usize;
        const MAX_STRIDES_PER_LOOP: usize = 3;
        let mut candidates: Vec<(BlockId, usize, RegId, RegId, Operand<RegId>, bool, u64, usize)> = Vec::new();
        for &bid in &lp.body {
            if !cfg.dominates(bid, latch) {
                continue;
            }
            for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
                if s.guard.is_some() || s.pinned_stmt {
                    continue;
                }
                let PtxInst::Scalar { op: op @ (ScalarOp::MulLoU32 | ScalarOp::MulLoU64), dst, srcs } = &s.inst
                else {
                    continue;
                };
                if func.regs[*dst as usize].pinned || func.regs[*dst as usize].is_smem_desc {
                    continue;
                }
                let bits64 = *op == ScalarOp::MulLoU64;
                for side in 0..2 {
                    let Operand::Reg(iv) = srcs[side] else { continue };
                    let Some(&(iv_64, step, l_idx)) = ivs.get(&iv) else { continue };
                    if iv_64 != bits64 || (bid == latch && idx >= l_idx) {
                        continue;
                    }
                    let stride = &srcs[1 - side];
                    let stride_inv = match stride {
                        Operand::Imm(im) => im.bits() > 1 && !im.bits().is_power_of_two(),
                        Operand::Reg(sr) => {
                            du.single_def[*sr as usize]
                                .is_some_and(|(sb, _)| !lp.contains(sb) && cfg.dominates(sb, pre))
                        }
                        _ => false,
                    };
                    if stride_inv {
                        candidates.push((bid, idx, *dst, iv, stride.clone(), bits64, step, l_idx));
                        break;
                    }
                }
            }
        }

        // Deduplicate by `(iv, stride)` so multiple uses share one reduced accumulator.
        let mut seen_pair: HashMap<(RegId, bool, u64, Option<RegId>), RegId> = HashMap::new();
        let mut latch_adds: Vec<OptInst> = Vec::new();
        for (bid, idx, dst, iv, stride, bits64, step, _l_idx) in candidates {
            let stride_key = match &stride {
                Operand::Imm(im) => (iv, bits64, im.bits(), None),
                Operand::Reg(r) => (iv, bits64, 0, Some(*r)),
                _ => continue,
            };
            let acc_reg = if let Some(&existing) = seen_pair.get(&stride_key) {
                existing
            } else {
                if reduced_count >= MAX_STRIDES_PER_LOOP {
                    continue;
                }
                reduced_count += 1;
                let ty = func.regs[dst as usize].ty;
                let acc = func.alloc_reg(ty);
                let step_reg = func.alloc_reg(ty);
                let mul_op = if bits64 { ScalarOp::MulLoU64 } else { ScalarOp::MulLoU32 };
                let add_op = if bits64 { ScalarOp::AddU64 } else { ScalarOp::AddU32 };
                let pre_len = func.blocks[pre as usize].insts.len();
                let pre_at = if func.blocks[pre as usize].terminator().is_some() { pre_len - 1 } else { pre_len };
                let init_insts = [
                    OptInst::unguarded(PtxInst::Scalar {
                        op: mul_op,
                        dst: acc,
                        srcs: vec![Operand::Reg(iv), stride.clone()],
                    }),
                    OptInst::unguarded(PtxInst::Scalar {
                        op: mul_op,
                        dst: step_reg,
                        srcs: vec![stride.clone(), Operand::Imm(Imm::Dec(step))],
                    }),
                ];
                func.blocks[pre as usize].insts.splice(pre_at..pre_at, init_insts);
                latch_adds.push(OptInst::unguarded(PtxInst::Scalar {
                    op: add_op,
                    dst: acc,
                    srcs: vec![Operand::Reg(acc), Operand::Reg(step_reg)],
                }));
                seen_pair.insert(stride_key, acc);
                acc
            };
            if let Some(m) = mov_op_for(func.regs[dst as usize].ty) {
                func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                    op: m,
                    dst,
                    srcs: vec![Operand::Reg(acc_reg)],
                };
                changed = true;
            }
        }
        if !latch_adds.is_empty() {
            let l_len = func.blocks[latch as usize].insts.len();
            let l_at = if func.blocks[latch as usize].terminator().is_some() { l_len - 1 } else { l_len };
            func.blocks[latch as usize].insts.splice(l_at..l_at, latch_adds);
        }
    }

    changed
}

/// Optimizes 64-bit SMEM matrix descriptors (uniformly covering Hopper `wgmma.mma_async` and
/// Blackwell `tcgen05.mma`) using [`rime_cute::decode_smem_matrix_desc`] and `OptTarget`:
/// - Breaks serialized `add.u64 d1, d0, k1; add.u64 d2, d1, k2` descriptor chains into independent
///   offsets from `d0` whenever `decode_smem_matrix_desc` + `target.smem_fits_desc_start()` prove
///   no carry out of bits `[13:0]`.
/// - Strictly preserves `check_smem_desc_hygiene` (never unpacks or tuple-packs any descriptor!).
pub fn optimize_smem_descriptors(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    if !func.target.smem_fits_desc_start() {
        return false;
    }
    let has_desc = func.regs.iter().any(|r| r.is_smem_desc);
    if !has_desc {
        return false;
    }
    let du = DefUse::compute(func);
    let mut changed = false;

    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        // Track `(base_desc_reg, accumulated_delta_units)` within this block for descriptor chains.
        let mut chain: HashMap<RegId, (RegId, u64)> = HashMap::new();
        // Track known valid base descriptors built via `or.b64 desc, cvt, template_imm` where
        // `decode_smem_matrix_desc(template_imm).start_addr == 0`.
        let mut clean_templates: HashSet<RegId> = HashSet::new();

        for idx in 0..len {
            let s = &func.blocks[bid as usize].insts[idx];
            if s.guard.is_some() || s.pinned_stmt {
                let defs = crate::codegen::opt::ir::defs_of(&s.inst);
                for d in defs {
                    chain.remove(&d);
                    clean_templates.remove(&d);
                    chain.retain(|_, (base, _)| *base != d);
                }
                continue;
            }
            let inst_copy = s.inst.clone();
            match inst_copy {
                PtxInst::Scalar { op: ScalarOp::OrB64, dst, srcs }
                    if func.regs[dst as usize].is_smem_desc =>
                {
                    if let [Operand::Reg(_), Operand::Imm(tmpl)] = srcs.as_slice() {
                        let decoded = decode_smem_matrix_desc(tmpl.bits());
                        if decoded.start_addr == 0 {
                            clean_templates.insert(dst);
                            chain.insert(dst, (dst, 0));
                        }
                    }
                }
                PtxInst::Scalar { op: ScalarOp::AddU64, dst, srcs }
                    if func.regs[dst as usize].is_smem_desc =>
                {
                    if let [Operand::Reg(src), Operand::Imm(delta_imm)] = srcs.as_slice() {
                        let delta = delta_imm.bits();
                        if let Some(&(base, prev_delta)) = chain.get(src)
                            && clean_templates.contains(&base)
                        {
                            let new_delta = prev_delta.saturating_add(delta);
                            // Keep strictly inside the 14-bit start field (`< 0x4000`, i.e., `< 256 KiB`).
                            if base != src && new_delta < 0x4000 && (base != dst || du.is_single_def(base)) {
                                // Only rewrite if `base` has not been overwritten since `chain` recorded it.
                                func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                                    op: ScalarOp::AddU64,
                                    dst,
                                    srcs: vec![Operand::Reg(base), Operand::Imm(Imm::Dec(new_delta))],
                                };
                                changed = true;
                            }
                            if dst != base {
                                chain.insert(dst, (base, new_delta));
                            } else {
                                chain.remove(&dst);
                                chain.retain(|_, (b, _)| *b != dst);
                            }
                        } else {
                            chain.remove(&dst);
                            chain.retain(|_, (b, _)| *b != dst);
                        }
                    } else {
                        chain.remove(&dst);
                        chain.retain(|_, (b, _)| *b != dst);
                    }
                }
                _ => {
                    visit_defs(&inst_copy, &mut |d, _| {
                        chain.remove(&d);
                        clean_templates.remove(&d);
                        chain.retain(|_, (b, _)| *b != d);
                    });
                }
            }
        }
    }

    changed
}

/// Harvested from `ftlc/addresses/spaces.cpp` (`many_descriptors_beside_uses`):
/// When more than `uniform_reg_budget / 2` distinct 64-bit `or.b64 (cvt.u64.u32 addr), template`
/// descriptors are live across basic blocks (exceeding hardware Uniform Registers and risking UR
/// spills), rematerializes them right before their `wgmma`/`tcgen05` consumer.
pub fn many_descriptors_beside_uses(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    // Find cross-block uses of `d = or.b64 (cvt.u64.u32 addr), template_imm`.
    let mut uses_to_remat: Vec<(BlockId, usize, RegId, RegId, Imm)> = Vec::new();
    let mut distinct_descs: HashSet<RegId> = HashSet::new();

    for &bid in &cfg.rpo {
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.pinned_stmt {
                continue;
            }
            let desc_regs: Vec<RegId> = match &s.inst {
                PtxInst::WgmmaMma { a, b, .. } => {
                    let mut v = vec![*b];
                    if let WgmmaA::Desc(r) = a {
                        v.push(*r);
                    }
                    v
                }
                PtxInst::Tcgen05Mma { a, b, .. } => {
                    let mut v = vec![*b];
                    if let Tcgen05A::Desc(r) = a {
                        v.push(*r);
                    }
                    v
                }
                _ => continue,
            };
            for d in desc_regs {
                let Some((db, di)) = du.single_def[d as usize] else { continue };
                if db == bid || !cfg.same_budget_segment(db, bid) {
                    continue;
                }
                let PtxInst::Scalar { op: ScalarOp::OrB64, srcs, .. } =
                    &func.blocks[db as usize].insts[di].inst
                else {
                    continue;
                };
                let [Operand::Reg(cvt_r), Operand::Imm(tmpl)] = srcs.as_slice() else { continue };
                let Some((cb, ci)) = du.single_def[*cvt_r as usize] else { continue };
                let PtxInst::Scalar { op: ScalarOp::CvtU64U32, srcs: csrcs, .. } =
                    &func.blocks[cb as usize].insts[ci].inst
                else {
                    continue;
                };
                let [Operand::Reg(addr32)] = csrcs.as_slice() else { continue };
                if du.is_single_def(*addr32) {
                    distinct_descs.insert(d);
                    uses_to_remat.push((bid, idx, d, *addr32, *tmpl));
                }
            }
        }
    }

    // Trigger only when live 64-bit descriptors (`2 UR` each) exceed the target's UR file budget.
    if 2 * distinct_descs.len() <= func.target.uniform_reg_budget {
        return false;
    }

    // Insert rematerialized descriptors in reverse order per block so indices remain exact.
    uses_to_remat.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut changed = false;
    for (bid, idx, old_d, addr32, tmpl) in uses_to_remat {
        let wide = func.alloc_reg(PtxType::U64);
        let new_d = func.alloc_reg(PtxType::U64);
        func.regs[new_d as usize].is_smem_desc = true;
        let rep = crate::codegen::opt::ir::rewrite_uses(
            &mut func.blocks[bid as usize].insts[idx],
            &mut |r| if r == old_d { new_d } else { r },
        );
        if rep {
            func.blocks[bid as usize].insts.splice(
                idx..idx,
                [
                    OptInst::unguarded(PtxInst::Scalar {
                        op: ScalarOp::CvtU64U32,
                        dst: wide,
                        srcs: vec![Operand::Reg(addr32)],
                    }),
                    OptInst::unguarded(PtxInst::Scalar {
                        op: ScalarOp::OrB64,
                        dst: new_d,
                        srcs: vec![Operand::Reg(wide), Operand::Imm(tmpl)],
                    }),
                ],
            );
            changed = true;
        }
    }
    changed
}

/// Folds constant `add.{u64,u32} ptr, base, imm` offsets directly into PTX memory addressing
/// `[base + (offset + imm)]` for every PTX instruction that supports immediate address offsets
/// (`Load`, `Store`, `LdMatrix`, `StMatrix`, `Atom*`, `RedGlobal`, `LoadAcquireU32`,
/// `StoreReleaseU32`, `CpAsync`), eliminating explicit address-add ALU instructions!
pub fn fold_addr_immediates(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        for idx in 0..len {
            if func.blocks[bid as usize].insts[idx].pinned_stmt {
                continue;
            }
            // Collect eligible addresses (explicitly excluding `Param`, `Tcgen05*`, `Tma*`, `Mbar*`
            // where `ptxas` forbids `[base + imm]` non-zero offsets).
            let mut addrs_updated = false;
            let mut try_fold = |addr: &mut Addr<RegId>, space_is_64: bool| {
                let Operand::Reg(ptr) = addr.base else { return };
                let Some((db, di)) = du.single_def[ptr as usize] else { return };
                if !cfg.same_budget_segment(db, bid) {
                    return;
                }
                let def_s = &func.blocks[db as usize].insts[di];
                if def_s.guard.is_some() || def_s.pinned_stmt {
                    return;
                }
                let PtxInst::Scalar { op, srcs, .. } = &def_s.inst else { return };
                let valid_op = if space_is_64 {
                    matches!(op, ScalarOp::AddU64)
                } else {
                    matches!(op, ScalarOp::AddU32)
                };
                if !valid_op {
                    return;
                }
                let [Operand::Reg(base_r), Operand::Imm(off_imm)] = srcs.as_slice() else { return };
                let base = *base_r;
                if func.regs[base as usize].ty != func.regs[ptr as usize].ty {
                    return;
                }
                if !du.value_reaches(func, cfg, base, db, di, bid, idx) {
                    return;
                }
                let delta = if space_is_64 {
                    off_imm.bits() as i64
                } else {
                    i64::from(off_imm.bits() as u32 as i32)
                };
                let Some(new_off) = addr.offset.checked_add(delta) else { return };
                // Keep strictly non-negative `i32` (`[base + off]`) universally accepted by `ptxas`.
                if (0..=i64::from(i32::MAX)).contains(&new_off) {
                    addr.base = Operand::Reg(base);
                    addr.offset = new_off;
                    addrs_updated = true;
                }
            };

            let inst_clone = func.blocks[bid as usize].insts[idx].inst.clone();
            let mut inst_mut = inst_clone;
            match &mut inst_mut {
                PtxInst::Load { space, addr, .. } | PtxInst::Store { space, addr, .. }
                    if !matches!(space, Space::Param) =>
                {
                    let is_64 = matches!(space, Space::Global)
                        || matches!(&addr.base, Operand::Reg(r) if matches!(func.regs[*r as usize].ty, PtxType::U64 | PtxType::B64 | PtxType::S64));
                    try_fold(addr, is_64);
                }
                PtxInst::LdMatrix { addr, .. }
                | PtxInst::StMatrix { addr, .. }
                | PtxInst::AtomSharedAddU32 { addr, .. } => {
                    let is_64 = matches!(&addr.base, Operand::Reg(r) if matches!(func.regs[*r as usize].ty, PtxType::U64 | PtxType::B64 | PtxType::S64));
                    try_fold(addr, is_64);
                }
                PtxInst::AtomGlobalCas { addr, .. }
                | PtxInst::RedGlobal { addr, .. }
                | PtxInst::AtomGlobalAddU32 { addr, .. }
                | PtxInst::LoadAcquireU32 { addr, .. }
                | PtxInst::StoreReleaseU32 { addr, .. } => {
                    try_fold(addr, true);
                }
                PtxInst::CpAsync { dst, src, .. } => {
                    let dst_64 = matches!(&dst.base, Operand::Reg(r) if matches!(func.regs[*r as usize].ty, PtxType::U64 | PtxType::B64 | PtxType::S64));
                    try_fold(dst, dst_64);
                    try_fold(src, true);
                }
                _ => {}
            }
            if addrs_updated {
                func.blocks[bid as usize].insts[idx].inst = inst_mut;
                changed = true;
            }
        }
    }

    changed
}
