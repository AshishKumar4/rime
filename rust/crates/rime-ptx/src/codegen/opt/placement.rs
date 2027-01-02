//! Schedule pure definitions within their execution and register-budget
//! domains. The order of all memory and protocol instructions is invariant.

use std::collections::{HashMap, HashSet};

use super::cfg::{self, Function};
use super::ir::{Arg, Id, Inst, Op, mov};
use crate::codegen::inst::{Imm, ScalarOp as S};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::semantics::{low, mul_lo};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Stride {
    Literal(u64),
    Invariant(Id),
}

/// Hoist header-invariant values. Maintain products of a basic induction
/// variable by an invariant using the same modular step on every back edge.
pub(super) fn loops(code: &mut Function, facts: NvidiaTargetFacts) {
    let out = super::analysis::live_out(&code.blocks);
    let blocks = &mut code.blocks;
    let regs = &mut code.regs;
    for lp in cfg::loops(blocks) {
        let mut writes = HashMap::<Id, usize>::new();
        let mut users = HashMap::<Id, usize>::new();
        for &b in &lp.body {
            for &r in blocks[b].ops.iter().flat_map(|s| &s.writes) {
                *writes.entry(r).or_default() += 1;
            }
            for &r in blocks[b].ops.iter().flat_map(|s| &s.reads) {
                *users.entry(r).or_default() += 1;
            }
        }
        let mut steps = HashMap::new();
        for (i, op) in blocks[lp.latch].ops.iter().enumerate() {
            if op.guard.is_none() && let Inst::Scalar { op, dst, srcs } = &op.inst
                && matches!(op, S::AddU32 | S::AddU64)
                && let [Arg::Reg(r), Arg::Imm(step)] = srcs.as_slice()
                && dst == r && writes[r] == 1 && !regs.fixed.contains(r)
            {
                steps.insert(*r, (*op, step.bits(), i));
            }
        }
        let mut pre = Vec::new();
        let mut latch = Vec::new();
        let mut products = HashMap::new();
        let mut observed = HashSet::<Id>::new();
        let mut cost = out[lp.latch].iter().map(|&r| regs.ty[r].bytes().div_ceil(4)).sum::<u32>();
        let header = &mut blocks[lp.header].ops;
        let mut keep = Vec::with_capacity(header.len());
        for (i, s) in header.drain(..).enumerate() {
            let Inst::Scalar { op, dst, srcs } = &s.inst else {
                observed.extend(s.reads.iter().copied());
                keep.push(s);
                continue;
            };
            let allowed = s.guard.is_none() && !regs.fixed.contains(dst)
                && s.reads.iter().all(|r| !regs.fixed.contains(r));
            let words = regs.ty[*dst].bytes().div_ceil(4);
            // A cheap derived address belongs in the preheader only if
            // carrying it replaces at least as many live operand words.
            let released: u32 = s.reads.iter()
                .filter(|&&r| users.get(&r) == Some(&1) && out[lp.latch].contains(&r))
                .map(|&r| regs.ty[r].bytes().div_ceil(4)).sum();
            if allowed && !observed.contains(dst) && writes.get(dst) == Some(&1)
                && s.reads.iter().all(|r| !writes.contains_key(r))
                && (released >= words || matches!(op, S::MulLoU64 | S::MulWideU32))
                && matches!(op, S::AddU32 | S::AddU64 | S::SubU32 | S::SubU64 | S::MulLoU32 | S::MulLoU64
                    | S::MulWideU32 | S::ShlB32 | S::ShlB64 | S::ShrU32 | S::ShrU64 | S::AndB32 | S::OrB64
                    | S::CvtU64U32 | S::MovU32 | S::MovU64)
                && cost + words <= facts.thread_registers
            {
                cost += words;
                writes.remove(dst);
                pre.push(s);
                continue;
            }
            observed.extend(s.reads.iter().copied());
            let width = op.typing().result.bits;
            let product = |iv: &Arg, by: &Arg| {
                let Arg::Reg(iv) = iv else { return None };
                let &(add, step, at) = steps.get(iv)?;
                if (*op == S::MulLoU32) != (add == S::AddU32) || (lp.header == lp.latch && i >= at) {
                    return None;
                }
                let factor = match by {
                    Arg::Imm(n) if !n.bits().is_power_of_two() => Stride::Literal(low(width, n.bits())),
                    Arg::Reg(r) if !writes.contains_key(r) => Stride::Invariant(*r),
                    _ => return None,
                };
                Some((*iv, factor, add, low(width, step)))
            };
            let Some((iv, by, add, step)) = (match srcs.as_slice() {
                [x, y] if allowed && matches!(op, S::MulLoU32 | S::MulLoU64) => product(x, y).or_else(|| product(y, x)),
                _ => None,
            }) else {
                keep.push(s);
                continue;
            };
            let ty = regs.ty[*dst];
            let price = if matches!(by, Stride::Invariant(_)) && step != 1 { 2 * words } else { words };
            let key = (iv, by, ty);
            let Some(copy) = mov(ty).filter(|_| products.contains_key(&key) || cost + price <= facts.thread_registers) else {
                keep.push(s);
                continue;
            };
            let acc = *products.entry(key).or_insert_with(|| {
                cost += price;
                let acc = regs.fresh(ty);
                pre.push(Op::scalar(*op, acc, srcs.clone()));
                let delta = match by {
                    Stride::Literal(n) => Arg::Imm(Imm::Dec(mul_lo(width, step, n))),
                    Stride::Invariant(r) if step == 1 => Arg::Reg(r),
                    Stride::Invariant(r) => {
                        let delta = regs.fresh(ty);
                        pre.push(Op::scalar(*op, delta, vec![Arg::Reg(r), Arg::Imm(Imm::Dec(step))]));
                        Arg::Reg(delta)
                    }
                };
                latch.push(Op::scalar(add, acc, vec![Arg::Reg(acc), delta]));
                acc
            });
            keep.push(Op::scalar(copy, *dst, vec![Arg::Reg(acc)]));
        }
        *header = keep;
        for (b, insert) in [(lp.entry, pre), (lp.latch, latch)] {
            let at = blocks[b].before_branch();
            blocks[b].ops.splice(at..at, insert);
        }
    }
}

/// Sink a pointer to its memory operation only if none of the operands
/// would have to stay live longer. Emit in original order within a slot.
pub(super) fn sink(code: &mut Function) {
    let out = super::analysis::live_out(&code.blocks);
    for (block, live) in code.blocks.iter_mut().zip(out) {
        if block.locked {
            continue;
        }
        let mut destination = HashMap::<Id, usize>::new();
        let mut last_read = HashMap::<Id, usize>::new();
        let mut next_write = HashMap::<Id, usize>::new();
        let mut stop = block.ops.len();
        let mut slots = Vec::with_capacity(block.ops.len());
        let mut changed = false;
        for (i, s) in block.ops.iter().enumerate().rev() {
            let mut slot = i;
            if let Inst::Scalar { dst, op, .. } = &s.inst
                && s.guard.is_none() && !live.contains(dst)
                && (!code.regs.fixed.contains(dst) || code.regs.descriptors.contains(dst))
                && matches!(op, S::AddU32 | S::AddU64 | S::OrB64 | S::CvtU64U32)
                && let Some(&consumer) = destination.get(dst)
                && consumer <= stop && consumer > i + 1
                && (code.regs.descriptors.contains(dst) ||
                    matches!(&block.ops[consumer].inst, Inst::Load { addr, .. } | Inst::Store { addr, .. }
                        if addr.base == Arg::Reg(*dst)))
                && s.reads.iter().all(|r| {
                    !code.regs.fixed.contains(r) && next_write.get(r).is_none_or(|&n| n >= consumer)
                        && (last_read.get(r).is_some_and(|&last| last >= consumer)
                            || (!next_write.contains_key(r) && live.contains(r)))
                })
            {
                slot = consumer;
                changed = true;
            }
            slots.push(slot);
            for &r in &s.writes {
                next_write.insert(r, i);
                destination.remove(&r);
                last_read.remove(&r);
            }
            for &r in &s.reads {
                destination.insert(r, i);
                last_read.entry(r).or_insert(i);
            }
            if !(s.pure() || matches!(s.inst, Inst::Load { .. } | Inst::Store { .. })) {
                stop = i;
            }
        }
        if changed {
            let mut reordered: Vec<_> = slots.into_iter().rev().zip(block.ops.drain(..)).collect();
            reordered.sort_by_key(|(slot, _)| *slot);
            block.ops.extend(reordered.into_iter().map(|(_, op)| op));
        }
    }
}
