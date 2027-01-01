//! Exact scalar rewrites. The only replacement for a floating divide is
//! multiplication by an exactly representable reciprocal with explicit RN.

use super::analysis::Values;
use super::ir::{Arg, Id, Inst, Op, Registers, mov};
use crate::codegen::inst::{Imm, ScalarOp as S, SpecialReg};
use crate::codegen::ir::PtxType;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::semantics::{int_add, int_sub, low, mul_lo, prmt, shl, shr};

fn integer(op: S, a: u64, b: u64) -> Option<u64> {
    let width = op.typing().result.bits;
    Some(match op {
        S::AddU32 | S::AddU64 => int_add(width, a, b),
        S::SubU32 | S::SubU64 => int_sub(width, a, b),
        S::MulLoU32 | S::MulLoU64 => mul_lo(width, a, b),
        S::AndB32 | S::AndB64 => low(width, a & b),
        S::OrB32 | S::OrB64 => low(width, a | b),
        S::XorB32 | S::XorB64 => low(width, a ^ b),
        S::ShlB32 | S::ShlB64 => shl(width, a, b),
        S::ShrU32 | S::ShrU64 => shr(false, width, a, b),
        _ => return None,
    })
}

impl Values {
    fn narrow(&self, a: &Arg, regs: &Registers) -> Option<Arg> {
        match a {
            Arg::Imm(i) => Some(Arg::Imm(Imm::Dec(low(16, i.bits())))),
            _ => {
                let (S::CvtU32U16, [Arg::Reg(r)]) = self.expression(a)? else { return None };
                matches!(regs.ty[*r], PtxType::U16 | PtxType::B16).then_some(Arg::Reg(*r))
            }
        }
    }

    /// Pull truncation through selects. The wide expression may have other
    /// users, so retain its definition until liveness proves it dead.
    fn half(&self, dst: Id, a: &Arg, regs: &Registers) -> Option<Op> {
        if let Some((S::SelpU32 | S::SelpB32, [left, right, pred])) = self.expression(a) {
            let srcs = vec![self.narrow(left, regs)?, self.narrow(right, regs)?, pred.clone()];
            return Some(Op::scalar(S::SelpU16, dst, srcs));
        }
        Some(Op::scalar(S::MovB16, dst, vec![self.narrow(a, regs)?]))
    }

    fn cancel_swizzle(&self, a: &Arg, b: &Arg) -> Option<Arg> {
        let (_, outer) = self.swizzle(a, b)?;
        let (S::XorB32, [x, y]) = self.expression(a)? else { return None };
        let (_, inner) = self.swizzle(x, y)?;
        (inner == outer).then(|| x.clone())
    }

    fn mask(&self, arg: &Arg, facts: NvidiaTargetFacts) -> u64 {
        match self.expression(arg) {
            Some((S::AndB32 | S::AndB64, [_, Arg::Imm(mask)])) => mask.bits(),
            Some((S::CvtU32U16, _)) => u64::from(u16::MAX),
            Some((S::CvtU64U32, _)) => u64::from(u32::MAX),
            Some((S::ShrU32, [_, Arg::Imm(n)])) => shr(false, 32, u64::MAX, n.bits()),
            Some((S::MovU32 | S::MovB32, [Arg::Special(SpecialReg::Tid(_))])) => {
                u64::from(facts.max_threads_per_block).next_power_of_two() - 1
            }
            _ => u64::MAX,
        }
    }

    pub fn arithmetic(&self, s: &Op, regs: &Registers, facts: NvidiaTargetFacts) -> Option<Op> {
        if let Inst::Pack { wide, dst, srcs } = &s.inst
            && let Some(Inst::Unpack { wide: from, dst: fields, src }) = srcs.first().and_then(|&r| self.source(r)).map(|s| &s.inst)
            && wide == from && srcs == fields && regs.ty[*src] == regs.ty[*dst]
            && srcs.iter().all(|&r| self.get(r).1 == self.get(srcs[0]).1)
        {
            return Some(Op::scalar(mov(regs.ty[*dst])?, *dst, vec![Arg::Reg(*src)]));
        }
        let Inst::Scalar { op, dst, srcs } = &s.inst else { return None };
        let ty = regs.ty[*dst];
        let copy = |a: &Arg| Some(Op::scalar(mov(ty)?, *dst, vec![a.clone()]));
        let replace = |op, srcs| Some(Op::scalar(op, *dst, srcs));
        let width = op.typing().result.bits;
        match (*op, srcs.as_slice()) {
            (S::CvtU16U32, [a]) => self.half(*dst, a, regs),
            (S::XorB32, [a, b]) if matches!(b, Arg::Reg(_)) => copy(&self.cancel_swizzle(a, b)?),
            (S::SetpEqU32 | S::SetpNeU32, [a, Arg::Imm(z)]) if z.bits() == 0 => {
                let (S::SelpU32 | S::SelpB32, [Arg::Imm(t), Arg::Imm(f), p]) = self.expression(a)? else { return None };
                let (t, f) = (t.bits() as u32 != 0, f.bits() as u32 != 0);
                if t == f { return None; }
                let same = t == (*op == S::SetpNeU32);
                replace(if same { S::MovPred } else { S::NotPred }, vec![p.clone()])
            }
            (S::NotPred, [p]) => {
                let (S::NotPred, [q]) = self.expression(p)? else { return None };
                copy(q)
            }
            (S::AndPred | S::OrPred, [a, b]) if a == b => copy(a),
            (S::AndPred, [a, b]) => {
                for (lo, hi) in [(a, b), (b, a)] {
                    if let Some((S::SetpGeS32, [x, Arg::Imm(z)])) = self.expression(lo)
                        && let Some((S::SetpLtS32, [y, Arg::Imm(n)])) = self.expression(hi)
                        && x == y && z.bits() == 0 && n.bits() <= i32::MAX as u64
                    {
                        return replace(S::SetpLtU32, vec![x.clone(), Arg::Imm(*n)]);
                    }
                }
                None
            }
            (S::SelpU32 | S::SelpB32 | S::SelpU16 | S::SelpB64, [a, b, _]) if a == b => copy(a),
            (S::PrmtB32, [a, b, Arg::Imm(mode)]) => {
                // Distinct selector bytes expose identity on either word.
                let selector = mode.bits() as u16;
                if selector == 0x3210 { return copy(a); }
                if selector == 0x7654 { return copy(b); }
                let (Arg::Imm(a), Arg::Imm(b)) = (a, b) else { return None };
                copy(&Arg::Imm(Imm::Hex(prmt(a.bits(), b.bits(), mode.bits()))))
            }
            (S::DivF32, [a, Arg::Imm(Imm::F32(bits))]) => {
                let e = (bits >> 23) & 255;
                if bits & 0x7f_ffff != 0 || !(1..254).contains(&e) { return None; }
                let reciprocal = (bits & (1 << 31)) | ((254 - e) << 23);
                replace(S::MulRnF32, vec![a.clone(), Arg::Imm(Imm::F32(reciprocal))])
            }
            (_, [Arg::Imm(a), Arg::Imm(b)]) => copy(&Arg::Imm(Imm::Dec(integer(*op, a.bits(), b.bits())?))),
            (_, [a, Arg::Imm(i)]) => {
                let n = low(width, i.bits());
                let wide = width == 64;
                let shift = || vec![a.clone(), Arg::Imm(Imm::Dec(u64::from(n.trailing_zeros())))];
                match op {
                    S::AddU32 | S::AddU64 | S::SubU32 | S::SubU64 | S::OrB32 | S::OrB64 | S::XorB32 | S::XorB64 if n == 0 => copy(a),
                    S::AndB32 | S::AndB64 if low(width, self.mask(a, facts)) & !n == 0 => copy(a),
                    S::MulLoU32 | S::MulLoU64 | S::DivU32 | S::DivU64 if n == 1 => copy(a),
                    // Keep the stride on products. PTXAS can select either a
                    // shift or an integer multiply-add at their consumers.
                    S::DivU32 | S::DivU64 if n.is_power_of_two() => replace(if wide { S::ShrU64 } else { S::ShrU32 }, shift()),
                    S::RemU32 | S::RemU64 if n.is_power_of_two() => replace(if wide { S::AndB64 } else { S::AndB32 }, vec![a.clone(), Arg::Imm(Imm::Hex(n - 1))]),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}
