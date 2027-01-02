//! PTX address expressions use modular arithmetic. Track symbolic terms by
//! value version, so a subsequent write to a base cannot change a known sum.

use std::collections::{HashMap, HashSet};

use super::analysis::{Value, Values};
use super::ir::{Arg, Id, Inst, Op, Registers, mov};
use crate::codegen::inst::{Imm, ScalarOp as S, Space, SpecialReg};
use crate::codegen::ir::PtxType;
use crate::codegen::semantics::{int_add, int_sub, low};
use rime_cute::Swizzle;

impl Values {
    pub fn expression(&self, a: &Arg) -> Option<(S, &[Arg])> {
        let Arg::Reg(r) = a else { return None };
        let Inst::Scalar { op, srcs, .. } = &self.source(*r)?.inst else { return None };
        Some((*op, srcs))
    }

    /// `x ^ ((x >> shift) & mask)` where CuTe's two bit fields are
    /// disjoint. Each link must still refer to its original inputs.
    pub fn swizzle<'a>(&'a self, x: &'a Arg, masked: &Arg) -> Option<(&'a Arg, Swizzle)> {
        let (S::AndB32, [shifted, Arg::Imm(mask)]) = self.expression(masked)? else { return None };
        let (S::ShrU32, [base, Arg::Imm(shift)]) = self.expression(shifted)? else { return None };
        let mask = mask.bits() as u32;
        let start = mask.trailing_zeros();
        if x != base || mask == 0 || !(mask >> start).wrapping_add(1).is_power_of_two() {
            return None;
        }
        let swz = Swizzle::new(mask.count_ones() as u8, start as u8, shift.bits().try_into().ok()?)?;
        Some((x, swz))
    }

    fn term(&self, op: S, r: Id) -> (Value, u64) {
        if let Some((inner, [Arg::Reg(base), Arg::Imm(offset)])) = self.expression(&Arg::Reg(r))
            && inner == op
        {
            return (self.get(*base), offset.bits());
        }
        (self.get(r), 0)
    }

    /// Global addresses are 64 bit. For shared memory, use the actual
    /// pointer width. PTX permits a signed 32-bit byte displacement.
    pub fn fold_offset(&self, op: &mut Op, regs: &Registers) {
        let (Inst::Load { space, addr, .. } | Inst::Store { space, addr, .. }) = &mut op.inst else { return };
        let Arg::Reg(ptr) = addr.base else { return };
        let wide = regs.ty[ptr].bytes() == 8;
        if regs.fixed.contains(&ptr) || *space == Space::Param || (*space == Space::Global && !wide) {
            return;
        }
        let (base, amount) = self.term(if wide { S::AddU64 } else { S::AddU32 }, ptr);
        let delta = if wide { amount as i64 } else { i64::from(amount as i32) };
        if base.0 != ptr && regs.ty[base.0] == regs.ty[ptr]
            && let Some(offset) = addr.offset.checked_add(delta)
            && (0..=i64::from(i32::MAX)).contains(&offset)
        {
            addr.base = Arg::Reg(base.0);
            addr.offset = offset;
            *op = Op::map(op.guard.as_ref(), &op.inst, |_, &r| r);
        }
    }
}

#[derive(Default)]
pub(super) struct Sums {
    uniform: HashSet<Value>,
    pairs: HashMap<(S, Value, Value, PtxType), (Value, u64)>,
}

impl Sums {
    fn uniform(&self, v: &Values, x: &Arg) -> bool {
        match x {
            Arg::Reg(r) => self.uniform.contains(&v.get(*r)),
            Arg::Special(SpecialReg::Tid(_) | SpecialReg::LaneId) => false,
            _ => true,
        }
    }

    pub fn record(&mut self, v: &Values, op: &Op) {
        if op.guard.is_some() {
            return;
        }
        let uniform = match &op.inst {
            Inst::Load { space: Space::Param, addr, .. } => self.uniform(v, &addr.base),
            Inst::Scalar { srcs, .. } => srcs.iter().all(|x| self.uniform(v, x)),
            _ => false,
        };
        if uniform {
            self.uniform.extend(op.writes.iter().map(|&r| Value(r, v.ops.len() + 1)));
        }
    }

    pub fn rewrite(&mut self, s: &Op, v: &mut Values, regs: &mut Registers, uses: &HashMap<Id, super::gvn::Uses>) -> Option<Op> {
        let Inst::Scalar { op: op @ (S::AddU32 | S::AddU64), dst, srcs } = &s.inst else { return None };
        let width = op.typing().result.bits;
        let ty = regs.ty[*dst];
        let [Arg::Reg(a), rhs] = srcs.as_slice() else { return None };
        let (x, dx) = v.term(*op, *a);
        if let Arg::Imm(dy) = rhs && x.0 != *a {
            // Flatten descriptor steps in their original 64-bit domain.
            let delta = int_add(width, dx, dy.bits());
            return Some(Op::scalar(*op, *dst, vec![Arg::Reg(x.0), Arg::Imm(Imm::Dec(delta))]));
        }
        let Arg::Reg(b) = rhs else { return None };
        let (y, dy) = v.term(*op, *b);
        let key = (*op, x.min(y), x.max(y), ty);
        let delta = int_add(width, dx, dy);
        if let Some(&(prior, offset)) = self.pairs.get(&key) && v.current(prior) {
            let diff = int_sub(width, delta, offset);
            let base = Arg::Reg(prior.0);
            return Some(if diff == 0 {
                Op::scalar(mov(ty)?, *dst, vec![base])
            } else {
                Op::scalar(*op, *dst, vec![base, Arg::Imm(Imm::Dec(low(width, diff)))])
            });
        }
        // Keep the lane-dependent term last. Reassociate only a single-use
        // inner sum, so this does not introduce an extra dynamic add.
        for (first, second) in [(0, 1), (1, 0)] {
            let Arg::Reg(inner) = srcs[first] else { continue };
            if uses.get(&inner).is_none_or(|u| u.total != 1) || !self.uniform(v, &srcs[second]) {
                continue;
            }
            if let Some((kind, [left, right])) = v.expression(&srcs[first])
                && kind == *op && self.uniform(v, left) != self.uniform(v, right)
            {
                let (base, lane) = if self.uniform(v, left) { (left, right) } else { (right, left) };
                let tmp = regs.fresh(ty);
                let top = Op::scalar(*op, tmp, vec![base.clone(), srcs[second].clone()]);
                let end = Op::scalar(*op, *dst, vec![Arg::Reg(tmp), lane.clone()]);
                self.record(v, &top);
                v.push(top);
                return Some(end);
            }
        }
        self.pairs.insert(key, (Value(*dst, v.ops.len() + 1), delta));
        None
    }
}
