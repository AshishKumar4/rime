//! Value numbering for PTX with mutable registers. Keys include the reaching
//! version of every input. The representative's own version must still be
//! current at a hit. A guarded write kills an expression even if its guard
//! has the opposite sense from the next instruction's guard.

use std::collections::HashMap;

use super::addresses::Sums;
use super::analysis::{Value, Values};
use super::cfg::Function;
use super::ir::{Arg, Id, Inst, Op, Registers, is_move, mov};
use super::memory::Loads;
use crate::codegen::inst::{Access, Imm, ScalarOp as S, SpecialReg};
use crate::codegen::ir::PtxType;

#[derive(Clone, Hash, PartialEq, Eq)]
enum Input {
    Register(Value),
    Constant(Imm),
    Special(SpecialReg),
    Symbol(String),
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct Key(S, PtxType, Vec<Input>);

impl Values {
    fn key(&self, op: S, ty: PtxType, srcs: &[Arg], regs: &Registers) -> Key {
        let args = srcs.iter().map(|a| match a {
            Arg::Imm(x) => Input::Constant(*x),
            Arg::Special(x) => Input::Special(*x),
            Arg::Symbol(name) => Input::Symbol(name.clone()),
            Arg::Reg(r) => {
                // A protocol operand must keep its physical name, but an
                // unguarded, still-current copy denotes the same value.
                let mut id = *r;
                while let Some((_, src)) = self.source(id).and_then(|definition| definition.copy(regs)) {
                    id = src;
                }
                Input::Register(self.get(id))
            }
        }).collect();
        Key(op, ty, args)
    }

    fn propagate(&self, s: &mut Op, regs: &Registers) {
        let copy = |r| {
            let (_, src) = self.source(r)?.copy(regs)?;
            (!regs.fixed.contains(&r) && !regs.fixed.contains(&src)
                && !regs.reused.contains(&r) && regs.ty[r] != PtxType::F32).then_some(src)
        };
        if s.reads.iter().any(|&r| copy(r).is_some()) {
            *s = Op::map(s.guard.as_ref(), &s.inst, |access, &r| {
                if access == Access::Use { copy(r).unwrap_or(r) } else { r }
            });
        }
    }
}

#[derive(Default)]
struct Region {
    values: Values,
    known: HashMap<Key, Value>,
    sums: Sums,
    loads: Loads,
}

#[derive(Default)]
pub(super) struct Uses {
    pub total: usize,
    remaining: usize,
}

impl Region {
    fn number(&mut self, s: &Op, regs: &mut Registers, uses: &HashMap<Id, Uses>) -> Option<Op> {
        let Inst::Scalar { op, dst, srcs } = &s.inst else { return None };
        let ty = regs.ty[*dst];
        // A literal move needs no live source. Sharing one turns independent
        // initializers into a register broadcast across their consumers.
        if regs.fixed.contains(dst) || is_move(*op)
            || matches!(op, S::MulLoU32 | S::MulLoU64) && matches!(srcs.last(), Some(Arg::Imm(_)))
        {
            return None;
        }
        let v = &mut self.values;
        // Expose high and low bits together when the remainder occurs
        // first. For a quotient-first pair, PTXAS can already reuse the
        // quotient for the subsequent remainder.
        if matches!(op, S::DivU32 | S::DivU64)
            && let [x, Arg::Imm(d)] = srcs.as_slice()
            && d.bits().is_power_of_two() && d.bits().trailing_zeros() < op.typing().result.bits
        {
            let (rem, mask, shift) = if *op == S::DivU32 {
                (S::RemU32, S::AndB32, S::ShrU32)
            } else {
                (S::RemU64, S::AndB64, S::ShrU64)
            };
            if let Some(&r) = self.known.get(&v.key(rem, ty, srcs, regs)) && v.current(r) {
                // Equality of reaching values does not imply availability
                // of a later copy at the original remainder's definition.
                let earlier = &mut v.ops[r.1 - 1];
                let Inst::Scalar { srcs, .. } = &earlier.inst else { return None };
                *earlier = Op::scalar(mask, r.0, vec![srcs[0].clone(), Arg::Imm(Imm::Hex(d.bits() - 1))]);
                let amount = u64::from(d.bits().trailing_zeros());
                return Some(Op::scalar(shift, *dst, vec![x.clone(), Arg::Imm(Imm::Dec(amount))]));
            }
        }
        let div = match op {
            S::RemU32 => Some((S::DivU32, S::MulLoU32, S::SubU32)),
            S::RemU64 => Some((S::DivU64, S::MulLoU64, S::SubU64)),
            _ => None,
        };
        // PTXAS lowers constant division and remainder as a pair. Preserve
        // that choice, especially for 64-bit divisors where an explicit
        // product would require another register pair.
        if let Some((divide, mul, sub)) = div && matches!(srcs.last(), Some(Arg::Reg(_)))
            && let Some(&q) = self.known.get(&v.key(divide, ty, srcs, regs)) && v.current(q)
        {
            let product = regs.fresh(ty);
            v.push(Op::scalar(mul, product, vec![Arg::Reg(q.0), srcs[1].clone()]));
            return Some(Op::scalar(sub, *dst, vec![srcs[0].clone(), Arg::Reg(product)]));
        }
        if regs.reused.contains(dst) && !matches!(op, S::DivU32 | S::DivU64 | S::RcpF32 | S::RcpFtzF32) {
            return None;
        }
        let key = v.key(*op, ty, srcs, regs);
        // Do not resurrect a dead predicate or a rematerializable base
        // plus offset. The latter can denote different logical stages
        // sharing one physical address.
        if let Some(&previous) = self.known.get(&key) && v.current(previous)
            && (uses.get(&previous.0).is_some_and(|u| u.remaining > 0)
                || (ty != PtxType::Pred && !matches!(op, S::AddU32 | S::AddU64)))
        {
            return Some(Op::scalar(mov(ty)?, *dst, vec![Arg::Reg(previous.0)]));
        }
        self.known.insert(key, Value(*dst, v.ops.len() + 1));
        None
    }

    fn visit(&mut self, mut s: Op, regs: &mut Registers, uses: &HashMap<Id, Uses>, max_threads_per_block: u32) {
        let v = &mut self.values;
        v.propagate(&mut s, regs);
        v.fold_offset(&mut s, regs);
        if let Some(replacement) = self.loads.transfer(&s, v, regs) {
            s = replacement;
        } else if s.guard.is_none() && s.pure() {
            if s.writes.iter().all(|r| !regs.fixed.contains(r) || regs.descriptors.contains(r)) {
                if let Some(replacement) = v.arithmetic(&s, regs, max_threads_per_block) {
                    s = replacement;
                }
                if s.writes.iter().all(|r| !regs.reused.contains(r) || regs.descriptors.contains(r))
                    && let Some(replacement) = self.sums.rewrite(&s, v, regs, uses)
                {
                    s = replacement;
                }
            }
            if let Some(replacement) = self.number(&s, regs, uses) {
                s = replacement;
            }
        }
        self.sums.record(&self.values, &s);
        self.values.push(s);
    }
}

pub(super) fn simplify(code: &mut Function, max_threads_per_block: u32) {
    for block in &mut code.blocks {
        if block.locked {
            continue;
        }
        let mut uses = HashMap::<Id, Uses>::new();
        for &r in block.ops.iter().flat_map(|s| &s.reads) {
            let u = uses.entry(r).or_default();
            u.total += 1;
            u.remaining += 1;
        }
        let mut state = Region::default();
        let mut out = Vec::with_capacity(block.ops.len());
        for op in block.ops.drain(..) {
            for r in &op.reads {
                uses.get_mut(r).unwrap().remaining -= 1;
            }
            if op.pure() || matches!(op.inst, Inst::Load { .. } | Inst::Store { .. }) {
                state.visit(op, &mut code.regs, &uses, max_threads_per_block);
            } else {
                out.append(&mut state.values.ops);
                state = Region::default();
                out.push(op);
            }
        }
        out.append(&mut state.values.ops);
        block.ops = out;
    }
}

/// A block's sole predecessor dominates it. Follow the resulting forest up
/// to each join, leaving loop headers and register-budget changes as roots.
/// Reuse immutable scalar definitions through these branches. Popping the
/// scope on exit prevents borrowing a value from a sibling arm.
pub(super) fn dominated(code: &mut Function) {
    let mut written = vec![0usize; code.regs.ty.len()];
    let mut roots = Vec::new();
    for (i, b) in code.blocks.iter().enumerate() {
        for &r in b.ops.iter().flat_map(|s| &s.writes) {
            written[r] += 1;
        }
        if i == 0 || b.pred.len() != 1 || code.blocks[b.pred[0]].locked {
            roots.push(i);
        }
    }
    code.regs.reused.extend(written.iter().enumerate().filter_map(|(r, &n)| (n > 1).then_some(r)));
    let regs = &code.regs;
    let stable = |r: Id| written[r] == 1 && !regs.fixed.contains(&r);
    let mut seen = HashMap::<Key, Id>::new();
    let mut available = vec![false; written.len()];
    let mut undo: Vec<(Id, Option<Key>)> = Vec::new();
    let mut walk: Vec<(usize, Option<usize>)> = roots.into_iter().map(|b| (b, None)).collect();
    let entry = Values::default();
    while let Some((b, mark)) = walk.pop() {
        if let Some(mark) = mark {
            for (dst, key) in undo.drain(mark..) {
                available[dst] = false;
                if let Some(key) = key {
                    seen.remove(&key);
                }
            }
            continue;
        }
        if code.blocks[b].locked {
            continue;
        }
        walk.push((b, Some(undo.len())));
        for s in &mut code.blocks[b].ops {
            let [dst] = s.writes[..] else { continue };
            if !stable(dst) || s.guard.is_some() {
                continue;
            }
            let mut inserted = None;
            if s.reads.iter().all(|&r| available[r])
                && let Inst::Scalar { op, srcs, .. } = &s.inst
                && (matches!(op, S::RcpF32 | S::RcpFtzF32 | S::MulWideU32 | S::CvtU64U32)
                    || is_move(*op) && matches!(srcs.first(), Some(Arg::Symbol(_) | Arg::Special(_))))
                && let Some(copy) = mov(regs.ty[dst])
            {
                let key = entry.key(*op, regs.ty[dst], srcs, regs);
                if let Some(&source) = seen.get(&key) {
                    *s = Op::scalar(copy, dst, vec![Arg::Reg(source)]);
                } else {
                    seen.insert(key.clone(), dst);
                    inserted = Some(key);
                }
            }
            available[dst] = true;
            undo.push((dst, inserted));
        }
        for &child in &code.blocks[b].succ {
            if child != 0 && code.blocks[child].pred.len() == 1 {
                walk.push((child, None));
            }
        }
    }
}
