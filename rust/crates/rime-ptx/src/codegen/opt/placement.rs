//! Schedule pure definitions within their execution and register-budget
//! domains. The order of all memory and protocol instructions is invariant.

use std::collections::{HashMap, HashSet};

use super::cfg::{self, Function};
use super::ir::{Arg, Id, Inst, Op, mov};
use crate::codegen::inst::{Imm, ScalarOp as S};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::semantics::{low, mul_lo};

/// Hoist header-invariant values. Maintain products of a basic induction
/// variable by a constant using the same modular step on every back edge.
pub(super) fn loops(code: &mut Function, facts: NvidiaTargetFacts) {
    let blocks = &mut code.blocks;
    let regs = &mut code.regs;
    for lp in cfg::loops(blocks) {
        let mut writes = HashMap::<Id, usize>::new();
        for &b in &lp.body {
            for &r in blocks[b].ops.iter().flat_map(|s| &s.writes) {
                *writes.entry(r).or_default() += 1;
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
        let mut cost = 0;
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
            if allowed && !observed.contains(dst) && writes.get(dst) == Some(&1)
                && s.reads.iter().all(|r| !writes.contains_key(r))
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
            if allowed && matches!(op, S::MulLoU32 | S::MulLoU64)
                && let [Arg::Reg(iv), Arg::Imm(stride)] = srcs.as_slice()
                && let Some(&(add, step, at)) = steps.get(iv)
                && (*op == S::MulLoU32) == (add == S::AddU32)
                && (lp.header != lp.latch || i < at)
                && !stride.bits().is_power_of_two() && cost + words <= facts.thread_registers
                && let Some(copy) = mov(regs.ty[*dst])
            {
                let width = if *op == S::MulLoU32 { 32 } else { 64 };
                let key = (*iv, low(width, stride.bits()), regs.ty[*dst]);
                let acc = *products.entry(key).or_insert_with(|| {
                    cost += words;
                    let acc = regs.fresh(regs.ty[*dst]);
                    pre.push(Op::scalar(*op, acc, srcs.clone()));
                    let delta = mul_lo(width, step, stride.bits());
                    latch.push(Op::scalar(add, acc, vec![Arg::Reg(acc), Arg::Imm(Imm::Dec(delta))]));
                    acc
                });
                keep.push(Op::scalar(copy, *dst, vec![Arg::Reg(acc)]));
            } else {
                keep.push(s);
            }
        }
        *header = keep;
        for (b, insert) in [(lp.entry, pre), (lp.latch, latch)] {
            let at = blocks[b].before_branch();
            blocks[b].ops.splice(at..at, insert);
        }
    }
}

/// Give each eligible definition its latest legal slot. Emit in original
/// order within a slot, so sinking one definition cannot invalidate another
/// one's position or move it past its consumer. Include tuple producers.
pub(super) fn sink(code: &mut Function) {
    let out = super::analysis::live_out(&code.blocks);
    for (block, live) in code.blocks.iter_mut().zip(out) {
        if block.locked {
            continue;
        }
        let mut destination = HashMap::<Id, usize>::new();
        let mut next_write = HashMap::<Id, usize>::new();
        let mut stop = block.ops.len();
        let mut slots = Vec::with_capacity(block.ops.len());
        let mut changed = false;
        for (i, s) in block.ops.iter().enumerate().rev() {
            let mut slot = i;
            if let Inst::Scalar { dst, op, .. } = &s.inst
                && s.guard.is_none() && !live.contains(dst)
                && (!code.regs.fixed.contains(dst) || code.regs.descriptors.contains(dst))
                && matches!(op, S::AddU32 | S::AddU64 | S::AndB32 | S::OrB64 | S::ShlB32 | S::ShrU32
                    | S::CvtU64U32 | S::CvtU32U64 | S::CvtU16U32 | S::CvtBf16F32 | S::CvtF16F32)
                && let Some(&consumer) = destination.get(dst)
                && consumer <= stop && consumer > i + 1
                && s.reads.iter().all(|r| !code.regs.fixed.contains(r) && next_write.get(r).is_none_or(|&n| n >= consumer))
            {
                slot = consumer;
                changed = true;
            }
            slots.push(slot);
            for &r in &s.writes {
                next_write.insert(r, i);
                destination.remove(&r);
            }
            for &r in &s.reads {
                destination.insert(r, i);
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
