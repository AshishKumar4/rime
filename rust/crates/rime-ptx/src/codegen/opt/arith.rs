//! Arithmetic, bit-level, quotient, comparison, safe float, and packed half/byte optimizations
//! (`#![forbid(unsafe_code)]`).
//!
//! Algorithms adapted cleanly from MIT-licensed `rysana-os/ftlc` (Copyright (c) 2026 Rysana, Inc.,
//! `src/cuda/ptx/arithmetic/{bits,compares,floats,halves_and_bytes,integers,quotients,sums}.cpp`),
//! generalized across all NVIDIA targets (`sm_80`..`sm_120a`) on typed `PtxInst`/`ScalarOp` IR
//! and composed with [`rime_cute::Swizzle`].
//!
//! Strict accuracy invariant (Row 15029): NEVER contracts `.rn` float `mul`/`add`/`sub` into FMA
//! and NEVER approximates `.rn` float divisions or square roots.

use std::collections::HashMap;

use crate::codegen::inst::{Imm, Operand, PtxInst, ScalarOp};
use crate::codegen::ir::PtxType;
use crate::codegen::opt::analysis::{
    DefUse, KnownBits, ValueRanges, match_cute_swizzle, ptx_type_bits, width_mask,
};
use crate::codegen::opt::cfg::CfgInfo;
use crate::codegen::opt::ir::{
    BlockId, OptFunc, OptInst, RegId, imm_for_type, int_setp_op, mov_op_for,
};
use crate::codegen::semantics::Comparison;
use crate::codegen::typing::Basic;

/// Runs all arithmetic, bit-level, quotient, comparison, safe reciprocal-sharing, and packed
/// half/byte optimizations over `func`.
pub fn optimize_arithmetic(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    changed |= simplify_known_bits_and_swizzles(func, cfg);
    changed |= fuse_int_mad_and_chains(func, cfg);
    changed |= simplify_divisions_and_quotients(func, cfg);
    changed |= simplify_compares_and_extremes(func, cfg);
    changed |= simplify_approx_reciprocals(func, cfg);
    changed |= simplify_packed_halves(func, cfg);
    changed
}

/// KnownBits-driven simplifications, `rime_cute::Swizzle` involution cancellation, redundant
/// mask/extension elimination, `shift_once`, `test_for_zero`, `test_one_bit`, and `widened_sum`.
fn simplify_known_bits_and_swizzles(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let kb = KnownBits::compute(func, cfg, &du);
    let mut changed = false;

    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        for idx in 0..len {
            if func.blocks[bid as usize].insts[idx].pinned_stmt
                || func.blocks[bid as usize].insts[idx].guard.is_some()
            {
                continue;
            }
            let inst_copy = func.blocks[bid as usize].insts[idx].inst.clone();
            let PtxInst::Scalar { op, dst, srcs } = inst_copy else {
                continue;
            };
            let dty = func.regs[dst as usize].ty;
            let dw = ptx_type_bits(dty);

            // 1. Fold any non-predicate single-def integer/bit op whose KnownBits are 100% determined.
            if dty != PtxType::Pred
                && !matches!(dty, PtxType::F32 | PtxType::F64)
                && !crate::codegen::opt::ir::is_mov_op(op)
                && du.single_def[dst as usize] == Some((bid, idx))
                && let Some(val) = kb.of_reg(dst).is_const(dw)
                && let Some(mov_op) = mov_op_for(dty)
            {
                func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                    op: mov_op,
                    dst,
                    srcs: vec![Operand::Imm(imm_for_type(dty, val))],
                };
                changed = true;
                continue;
            }

            // 2. Fold statically decided integer comparisons using KnownBits.
            if let Some(res) = kb.decide_compare(func, op, &srcs) {
                // Keep a valid zero-cost comparison `setp.{eq,ne}.u32 dst, r, r` (propagate_and_fold
                // then removes all uses and DCE drops the setp).
                if let Some(any_reg) = srcs.iter().find_map(|o| match o {
                    Operand::Reg(r) if matches!(func.regs[*r as usize].ty, PtxType::U32 | PtxType::B32 | PtxType::S32) => Some(*r),
                    _ => None,
                }) {
                    let cmp_op = if res { ScalarOp::SetpEqU32 } else { ScalarOp::SetpNeU32 };
                    if op != cmp_op || srcs[0] != Operand::Reg(any_reg) || srcs[1] != Operand::Reg(any_reg) {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: cmp_op,
                            dst,
                            srcs: vec![Operand::Reg(any_reg), Operand::Reg(any_reg)],
                        };
                        changed = true;
                        continue;
                    }
                }
            }

            // 3. `rime_cute::Swizzle` involution cancellation (`swz(swz(x)) == x`) & constant eval.
            if op == ScalarOp::XorB32
                && let Some((src_x, swz)) = match_cute_swizzle(func, &du, &func.blocks[bid as usize].insts[idx].inst)
            {
                if let Some(c) = kb.of_reg(src_x).is_const(32)
                    && let Some(mov_op) = mov_op_for(dty)
                {
                    let res = swz.apply(c as u32);
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: mov_op,
                        dst,
                        srcs: vec![Operand::Imm(Imm::Dec(u64::from(res)))],
                    };
                    changed = true;
                    continue;
                }
                if let Some((xb, xi)) = du.single_def[src_x as usize]
                    && let Some((orig_x, inner_swz)) =
                        match_cute_swizzle(func, &du, &func.blocks[xb as usize].insts[xi].inst)
                    && inner_swz == swz
                    && du.value_reaches(func, cfg, orig_x, xb, xi, bid, idx)
                    && cfg.same_budget_segment(xb, bid)
                    && func.regs[orig_x as usize].ty == dty
                    && let Some(mov_op) = mov_op_for(dty)
                {
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: mov_op,
                        dst,
                        srcs: vec![Operand::Reg(orig_x)],
                    };
                    changed = true;
                    continue;
                }
            }

            // 4. Idle mask removal (`and x, mask == x` / `or x, mask == x`).
            if matches!(op, ScalarOp::AndB32 | ScalarOp::AndB64 | ScalarOp::OrB32 | ScalarOp::OrB64)
                && let [Operand::Reg(x), Operand::Imm(mask_imm)] = srcs.as_slice()
                && func.regs[*x as usize].ty == dty
            {
                let all = width_mask(dw);
                let mask = mask_imm.bits() & all;
                let xb = kb.of_reg(*x);
                let idle = match op {
                    ScalarOp::AndB32 | ScalarOp::AndB64 => ((!mask) & all & !xb.zero) == 0,
                    ScalarOp::OrB32 | ScalarOp::OrB64 => (mask & !xb.one) == 0,
                    _ => false,
                };
                if idle && let Some(mov_op) = mov_op_for(dty) {
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: mov_op,
                        dst,
                        srcs: vec![Operand::Reg(*x)],
                    };
                    changed = true;
                    continue;
                }
            }

            // 5. `test_for_zero`: `setp.gt.u{32,64} x, 0 -> setp.ne`; `setp.le.u x, 0 -> setp.eq`;
            //    `setp.ge.u x, 1 -> setp.ne x, 0`; `setp.lt.u x, 1 -> setp.eq x, 0`.
            if let Some((cmp, ty)) = op.typing().int_order()
                && matches!(ty.basic, Basic::Unsigned)
                && let [Operand::Reg(x), Operand::Imm(c_imm)] = srcs.as_slice()
            {
                let c = c_imm.bits() & width_mask(ty.bits);
                let bits64 = ty.bits == 64;
                let simp = match (cmp, c) {
                    (Comparison::Gt, 0) | (Comparison::Ge, 1) => int_setp_op(Comparison::Ne, false, bits64),
                    (Comparison::Le, 0) | (Comparison::Lt, 1) => int_setp_op(Comparison::Eq, false, bits64),
                    _ => None,
                };
                if let Some(new_op) = simp {
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: new_op,
                        dst,
                        srcs: vec![Operand::Reg(*x), Operand::Imm(Imm::Dec(0))],
                    };
                    changed = true;
                    continue;
                }
            }

            // 6. `test_one_bit`: `setp.{eq,ne} (and x, 2^k), 2^k -> setp.{ne,eq} (and x, 2^k), 0`.
            if matches!(op, ScalarOp::SetpEqU32 | ScalarOp::SetpNeU32 | ScalarOp::SetpEqU64 | ScalarOp::SetpNeU64)
                && let [Operand::Reg(m), Operand::Imm(c_imm)] = srcs.as_slice()
            {
                let bits64 = matches!(op, ScalarOp::SetpEqU64 | ScalarOp::SetpNeU64);
                let w = if bits64 { 64 } else { 32 };
                let bit = c_imm.bits() & width_mask(w);
                if bit.is_power_of_two()
                    && kb.of_reg(*m).max_unsigned(w) == bit
                {
                    let flipped = match op {
                        ScalarOp::SetpEqU32 => ScalarOp::SetpNeU32,
                        ScalarOp::SetpNeU32 => ScalarOp::SetpEqU32,
                        ScalarOp::SetpEqU64 => ScalarOp::SetpNeU64,
                        ScalarOp::SetpNeU64 => ScalarOp::SetpEqU64,
                        _ => unreachable!(),
                    };
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: flipped,
                        dst,
                        srcs: vec![Operand::Reg(*m), Operand::Imm(Imm::Dec(0))],
                    };
                    changed = true;
                    continue;
                }
            }

            // 7. `turn_bits`: `sub.u32 (2^k - 1), x -> xor.b32 x, (2^k - 1)` when `max(x) <= 2^k - 1`.
            if op == ScalarOp::SubU32
                && let [Operand::Imm(c_imm), Operand::Reg(x)] = srcs.as_slice()
            {
                let c = c_imm.bits() as u32;
                if c > 0 && (c & (c.wrapping_add(1))) == 0 && kb.of_reg(*x).max_unsigned(32) <= u64::from(c) {
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: ScalarOp::XorB32,
                        dst,
                        srcs: vec![Operand::Reg(*x), Operand::Imm(Imm::Dec(u64::from(c)))],
                    };
                    changed = true;
                    continue;
                }
            }

            // 8. `shift_once`: `shl.b32 (and.b32 (shr.u32 x, d), mask), u` -> single shift + mask.
            if op == ScalarOp::ShlB32
                && let [Operand::Reg(a_reg), Operand::Imm(up_imm)] = srcs.as_slice()
                && (1..32).contains(&(up_imm.bits() as u32))
                && let Some((ab, ai)) = du.single_def[*a_reg as usize]
                && ab == bid
                && du.use_count(*a_reg) == 1
                && let PtxInst::Scalar { op: ScalarOp::AndB32, srcs: a_srcs, .. } =
                    &func.blocks[ab as usize].insts[ai].inst
                && let [Operand::Reg(sh_reg), Operand::Imm(mask_imm)] = a_srcs.as_slice()
                && let Some((sb, si)) = du.single_def[*sh_reg as usize]
                && sb == bid
                && du.use_count(*sh_reg) == 1
                && let PtxInst::Scalar { op: ScalarOp::ShrU32, srcs: s_srcs, .. } =
                    &func.blocks[sb as usize].insts[si].inst
                && let [Operand::Reg(x_reg), Operand::Imm(dn_imm)] = s_srcs.as_slice()
                && (1..32).contains(&(dn_imm.bits() as u32))
                && du.value_reaches(func, cfg, *x_reg, sb, si, bid, idx)
            {
                let up = up_imm.bits() as u32;
                let down = dn_imm.bits() as u32;
                let mask = (mask_imm.bits() as u32).wrapping_shl(up);
                let x = *x_reg;
                if up == down {
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: ScalarOp::AndB32,
                        dst,
                        srcs: vec![Operand::Reg(x), Operand::Imm(Imm::Hex(u64::from(mask)))],
                    };
                    changed = true;
                    continue;
                } else {
                    let sh_op = if up > down { ScalarOp::ShlB32 } else { ScalarOp::ShrU32 };
                    let delta = up.abs_diff(down);
                    let tmp = func.alloc_reg(func.regs[x as usize].ty);
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: ScalarOp::AndB32,
                        dst,
                        srcs: vec![Operand::Reg(tmp), Operand::Imm(Imm::Hex(u64::from(mask)))],
                    };
                    func.blocks[bid as usize].insts.insert(
                        idx,
                        OptInst::unguarded(PtxInst::Scalar {
                            op: sh_op,
                            dst: tmp,
                            srcs: vec![Operand::Reg(x), Operand::Imm(Imm::Dec(u64::from(delta)))],
                        }),
                    );
                    changed = true;
                    break; // Re-analyze block on next pass after insertion.
                }
            }

            // 9. `widened_sum`: `cvt.u64.u32 (add.u32 x, c)` -> `add.u64 (cvt.u64.u32 x), c` when no carry.
            //    Never modify SMEM descriptors (`is_smem_desc`).
            if op == ScalarOp::CvtU64U32
                && !func.regs[dst as usize].is_smem_desc
                && let [Operand::Reg(sum_r)] = srcs.as_slice()
                && let Some((sb, si)) = du.single_def[*sum_r as usize]
                && sb == bid
                && du.use_count(*sum_r) == 1
                && let PtxInst::Scalar { op: ScalarOp::AddU32, srcs: sum_srcs, .. } =
                    &func.blocks[sb as usize].insts[si].inst
                && let [Operand::Reg(x_reg), Operand::Imm(c_imm)] = sum_srcs.as_slice()
            {
                let c = c_imm.bits() as u32;
                let x = *x_reg;
                if c > 0
                    && (u64::from(c) & !kb.of_reg(x).zero) == 0
                    && du.value_reaches(func, cfg, x, sb, si, bid, idx)
                {
                    let wide_x = func.alloc_reg(PtxType::U64);
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: ScalarOp::AddU64,
                        dst,
                        srcs: vec![Operand::Reg(wide_x), Operand::Imm(Imm::Dec(u64::from(c)))],
                    };
                    func.blocks[bid as usize].insts.insert(
                        idx,
                        OptInst::unguarded(PtxInst::Scalar {
                            op: ScalarOp::CvtU64U32,
                            dst: wide_x,
                            srcs: vec![Operand::Reg(x)],
                        }),
                    );
                    changed = true;
                    break;
                }
            }
        }
    }

    changed
}

/// Fuses `mul.lo + add -> mad.lo`, `mul.wide + add -> mad.wide`, collapses constant chains
/// `(x + c1) + c2 -> x + (c1 + c2)`, `(x * c1) * c2 -> x * (c1 * c2)`, `(x << s1) << s2 -> x << (s1 + s2)`.
fn fuse_int_mad_and_chains(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        for idx in 0..len {
            if func.blocks[bid as usize].insts[idx].pinned_stmt
                || func.blocks[bid as usize].insts[idx].guard.is_some()
            {
                continue;
            }
            let inst_copy = func.blocks[bid as usize].insts[idx].inst.clone();
            let PtxInst::Scalar { op, dst, srcs } = inst_copy else {
                continue;
            };

            match (op, srcs.as_slice()) {
                // Constant add/sub chain folding: `(x + c1) + c2 -> x + (c1 + c2)`.
                (ScalarOp::AddU32 | ScalarOp::SubU32 | ScalarOp::AddU64 | ScalarOp::SubU64, [Operand::Reg(lhs), Operand::Imm(c2)]) => {
                    let bits64 = matches!(op, ScalarOp::AddU64 | ScalarOp::SubU64);
                    let add_op = if bits64 { ScalarOp::AddU64 } else { ScalarOp::AddU32 };
                    let sign2 = if matches!(op, ScalarOp::AddU32 | ScalarOp::AddU64) { 1i128 } else { -1i128 };
                    if let Some((lb, li)) = du.single_def[*lhs as usize]
                        && let PtxInst::Scalar { op: lop, srcs: lsrcs, .. } = &func.blocks[lb as usize].insts[li].inst
                        && matches!((*lop, bits64), (ScalarOp::AddU32 | ScalarOp::SubU32, false) | (ScalarOp::AddU64 | ScalarOp::SubU64, true))
                        && let [Operand::Reg(x), Operand::Imm(c1)] = lsrcs.as_slice()
                        && du.value_reaches(func, cfg, *x, lb, li, bid, idx)
                        && cfg.same_budget_segment(lb, bid)
                    {
                        let sign1 = if matches!(lop, ScalarOp::AddU32 | ScalarOp::AddU64) { 1i128 } else { -1i128 };
                        let total = sign1 * (c1.bits() as i128) + sign2 * (c2.bits() as i128);
                        let masked = if bits64 {
                            (total as i64) as u64
                        } else {
                            u64::from((total as i32) as u32)
                        };
                        let x_reg = *x;
                        let new_inst = if masked == 0 {
                            mov_op_for(func.regs[dst as usize].ty).map(|m| PtxInst::Scalar {
                                op: m,
                                dst,
                                srcs: vec![Operand::Reg(x_reg)],
                            })
                        } else {
                            Some(PtxInst::Scalar {
                                op: add_op,
                                dst,
                                srcs: vec![Operand::Reg(x_reg), Operand::Imm(Imm::Dec(masked))],
                            })
                        };
                        if let Some(ni) = new_inst {
                            func.blocks[bid as usize].insts[idx].inst = ni;
                            changed = true;
                            continue;
                        }
                    }
                }
                // Shift chain folding: `(x << s1) << s2 -> x << (s1 + s2)` and `(x >> s1) >> s2 -> x >> (s1 + s2)`.
                (
                    ScalarOp::ShlB32 | ScalarOp::ShlB64 | ScalarOp::ShrU32 | ScalarOp::ShrU64,
                    [Operand::Reg(lhs), Operand::Imm(s2)],
                ) => {
                    let w = if matches!(op, ScalarOp::ShlB64 | ScalarOp::ShrU64) { 64u32 } else { 32u32 };
                    if let Some((lb, li)) = du.single_def[*lhs as usize]
                        && let PtxInst::Scalar { op: lop, srcs: lsrcs, .. } = &func.blocks[lb as usize].insts[li].inst
                        && *lop == op
                        && let [Operand::Reg(x), Operand::Imm(s1)] = lsrcs.as_slice()
                        && du.value_reaches(func, cfg, *x, lb, li, bid, idx)
                        && cfg.same_budget_segment(lb, bid)
                    {
                        let sum_s = (s1.bits() as u32).saturating_add(s2.bits() as u32);
                        let x_reg = *x;
                        if sum_s >= w {
                            if let Some(m) = mov_op_for(func.regs[dst as usize].ty) {
                                func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                                    op: m,
                                    dst,
                                    srcs: vec![Operand::Imm(Imm::Dec(0))],
                                };
                                changed = true;
                                continue;
                            }
                        } else {
                            func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                                op,
                                dst,
                                srcs: vec![Operand::Reg(x_reg), Operand::Imm(Imm::Dec(u64::from(sum_s)))],
                            };
                            changed = true;
                            continue;
                        }
                    }
                }
                // `join_constant_factors`: `(x * c1) * c2 -> x * (c1 * c2)`.
                (ScalarOp::MulLoU32 | ScalarOp::MulLoU64, [Operand::Reg(lhs), Operand::Imm(c2)]) => {
                    let bits64 = op == ScalarOp::MulLoU64;
                    if let Some((lb, li)) = du.single_def[*lhs as usize]
                        && let PtxInst::Scalar { op: lop, srcs: lsrcs, .. } = &func.blocks[lb as usize].insts[li].inst
                        && *lop == op
                        && let [Operand::Reg(x), Operand::Imm(c1)] = lsrcs.as_slice()
                        && du.value_reaches(func, cfg, *x, lb, li, bid, idx)
                        && cfg.same_budget_segment(lb, bid)
                    {
                        let prod = if bits64 {
                            c1.bits().wrapping_mul(c2.bits())
                        } else {
                            u64::from((c1.bits() as u32).wrapping_mul(c2.bits() as u32))
                        };
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op,
                            dst,
                            srcs: vec![Operand::Reg(*x), Operand::Imm(Imm::Dec(prod))],
                        };
                        changed = true;
                        continue;
                    }
                }
                _ => {}
            }

            // Fuse `mul.lo + add -> mad.lo` and `mul.wide + add.u64 -> mad.wide` when the product
            // is single-use and defined in the same basic block.
            if matches!(op, ScalarOp::AddU32 | ScalarOp::AddU64) && srcs.len() == 2 {
                let bits64 = op == ScalarOp::AddU64;
                for side in 0..2 {
                    let Operand::Reg(prod_r) = srcs[side] else { continue };
                    let other = srcs[1 - side].clone();
                    if du.use_count(prod_r) != 1 {
                        continue;
                    }
                    let Some((pb, pi)) = du.single_def[prod_r as usize] else { continue };
                    if pb != bid || func.blocks[pb as usize].insts[pi].pinned_stmt {
                        continue;
                    }
                    let prod_inst = func.blocks[pb as usize].insts[pi].inst.clone();
                    let mad_op = match (&prod_inst, bits64) {
                        (PtxInst::Scalar { op: ScalarOp::MulLoU32, .. }, false) => Some(ScalarOp::MadLoU32),
                        (PtxInst::Scalar { op: ScalarOp::MulLoU64, .. }, true) => Some(ScalarOp::MadLoU64),
                        (PtxInst::Scalar { op: ScalarOp::MulWideU32, .. }, true) => Some(ScalarOp::MadWideU32),
                        _ => None,
                    };
                    if let Some(mad) = mad_op
                        && let PtxInst::Scalar { srcs: psrcs, .. } = prod_inst
                        && psrcs.len() == 2
                        && psrcs.iter().all(|o| match o {
                            Operand::Reg(r) => du.value_reaches(func, cfg, *r, pb, pi, bid, idx),
                            Operand::Imm(_) => true,
                            _ => false,
                        })
                    {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: mad,
                            dst,
                            srcs: vec![psrcs[0].clone(), psrcs[1].clone(), other],
                        };
                        changed = true;
                        break;
                    }
                }
            }
        }
    }

    changed
}

/// Division & quotient optimizations (adapted from `ftlc/arithmetic/quotients.cpp`):
/// - `unsigned_divisions`: `div.s32`/`rem.s32`/`shr.s32` -> unsigned when operands are proven non-negative.
/// - `short_divisions`: `div.u64`/`rem.u64` -> 32-bit when upper 32 bits of both operands are known 0.
/// - `remainders_of_quotients`: `rem x, y` dominated by `q = div x, y` -> `x - q * y`.
/// - `rejoined`: `(x / y) * y + (x % y) -> x`.
fn simplify_divisions_and_quotients(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let kb = KnownBits::compute(func, cfg, &du);
    let vr = ValueRanges::new(func, cfg, &du, &kb);
    let mut changed = false;

    // Collect single-def quotients `q = div x, y` for `remainders_of_quotients`.
    let mut quotients: Vec<(ScalarOp, Operand<RegId>, Operand<RegId>, RegId, BlockId, usize)> = Vec::new();
    for &bid in &cfg.rpo {
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            if let PtxInst::Scalar {
                op: op @ (ScalarOp::DivU32 | ScalarOp::DivS32 | ScalarOp::DivU64 | ScalarOp::DivS64),
                dst,
                srcs,
            } = &s.inst
                && du.single_def[*dst as usize] == Some((bid, idx))
            {
                quotients.push((*op, srcs[0].clone(), srcs[1].clone(), *dst, bid, idx));
            }
        }
    }

    for &bid in &cfg.rpo {
        let mut idx = 0;
        while idx < func.blocks[bid as usize].insts.len() {
            if func.blocks[bid as usize].insts[idx].pinned_stmt
                || func.blocks[bid as usize].insts[idx].guard.is_some()
            {
                idx += 1;
                continue;
            }
            let inst_copy = func.blocks[bid as usize].insts[idx].inst.clone();
            let PtxInst::Scalar { op, dst, srcs } = inst_copy else {
                idx += 1;
                continue;
            };

            // 1. `unsigned_divisions`: signed div/rem/shr with non-negative 32-bit operands -> unsigned.
            match op {
                ScalarOp::DivS32 if vr.is_nonneg_i32(&srcs[0], bid) && vr.is_nonneg_i32(&srcs[1], bid) => {
                    func.blocks[bid as usize].insts[idx].inst =
                        PtxInst::Scalar { op: ScalarOp::DivU32, dst, srcs };
                    changed = true;
                    idx += 1;
                    continue;
                }
                ScalarOp::RemS32 if vr.is_nonneg_i32(&srcs[0], bid) && vr.is_nonneg_i32(&srcs[1], bid) => {
                    func.blocks[bid as usize].insts[idx].inst =
                        PtxInst::Scalar { op: ScalarOp::RemU32, dst, srcs };
                    changed = true;
                    idx += 1;
                    continue;
                }
                ScalarOp::ShrS32 if vr.is_nonneg_i32(&srcs[0], bid) => {
                    func.blocks[bid as usize].insts[idx].inst =
                        PtxInst::Scalar { op: ScalarOp::ShrU32, dst, srcs };
                    changed = true;
                    idx += 1;
                    continue;
                }
                _ => {}
            }

            // 2. `short_divisions`: 64-bit unsigned div/rem whose operands both fit in `u32`.
            if matches!(op, ScalarOp::DivU64 | ScalarOp::RemU64)
                && !matches!(srcs[1], Operand::Imm(_))
                && kb.of_operand(func, &srcs[0], 64).max_unsigned(64) <= u64::from(u32::MAX)
                && kb.of_operand(func, &srcs[1], 64).max_unsigned(64) <= u64::from(u32::MAX)
            {
                let x32 = func.alloc_reg(PtxType::U32);
                let y32 = func.alloc_reg(PtxType::U32);
                let q32 = func.alloc_reg(PtxType::U32);
                let op32 = if op == ScalarOp::DivU64 { ScalarOp::DivU32 } else { ScalarOp::RemU32 };
                let seq = [
                    OptInst::unguarded(PtxInst::Scalar {
                        op: ScalarOp::CvtU32U64,
                        dst: x32,
                        srcs: vec![srcs[0].clone()],
                    }),
                    OptInst::unguarded(PtxInst::Scalar {
                        op: ScalarOp::CvtU32U64,
                        dst: y32,
                        srcs: vec![srcs[1].clone()],
                    }),
                    OptInst::unguarded(PtxInst::Scalar {
                        op: op32,
                        dst: q32,
                        srcs: vec![Operand::Reg(x32), Operand::Reg(y32)],
                    }),
                ];
                func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                    op: ScalarOp::CvtU64U32,
                    dst,
                    srcs: vec![Operand::Reg(q32)],
                };
                for (off, ins) in seq.into_iter().enumerate() {
                    func.blocks[bid as usize].insts.insert(idx + off, ins);
                }
                changed = true;
                idx += 4;
                continue;
            }

            // 3. `remainders_of_quotients`: replace `rem x, y` with `x - q * y` when `q = div x, y` dominates.
            if matches!(op, ScalarOp::RemU32 | ScalarOp::RemS32 | ScalarOp::RemU64 | ScalarOp::RemS64)
                && !matches!(srcs[1], Operand::Imm(_))
            {
                let want_div = match op {
                    ScalarOp::RemU32 => ScalarOp::DivU32,
                    ScalarOp::RemS32 => ScalarOp::DivS32,
                    ScalarOp::RemU64 => ScalarOp::DivU64,
                    ScalarOp::RemS64 => ScalarOp::DivS64,
                    _ => unreachable!(),
                };
                let found_q = quotients.iter().find(|(qop, qx, qy, qr, qb, qi)| {
                    *qop == want_div
                        && *qx == srcs[0]
                        && *qy == srcs[1]
                        && du.value_reaches(func, cfg, *qr, *qb, *qi, bid, idx)
                        && cfg.same_budget_segment(*qb, bid)
                        && match &srcs[0] {
                            Operand::Reg(r) => du.is_single_def(*r) || *qb == bid,
                            _ => true,
                        }
                        && match &srcs[1] {
                            Operand::Reg(r) => du.is_single_def(*r) || *qb == bid,
                            _ => true,
                        }
                });
                if let Some(&(_, _, _, qr, _, _)) = found_q {
                    let bits64 = matches!(op, ScalarOp::RemU64 | ScalarOp::RemS64);
                    let prod_ty = if bits64 { PtxType::U64 } else { PtxType::U32 };
                    let prod_r = func.alloc_reg(prod_ty);
                    let mul_op = if bits64 { ScalarOp::MulLoU64 } else { ScalarOp::MulLoU32 };
                    let sub_op = if bits64 { ScalarOp::SubU64 } else { ScalarOp::SubU32 };
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: sub_op,
                        dst,
                        srcs: vec![srcs[0].clone(), Operand::Reg(prod_r)],
                    };
                    func.blocks[bid as usize].insts.insert(
                        idx,
                        OptInst::unguarded(PtxInst::Scalar {
                            op: mul_op,
                            dst: prod_r,
                            srcs: vec![Operand::Reg(qr), srcs[1].clone()],
                        }),
                    );
                    changed = true;
                    idx += 2;
                    continue;
                }
            }

            // 4. `rejoined`: `(x / y) * y + (x % y) -> x`.
            if matches!(op, ScalarOp::AddU32 | ScalarOp::AddU64) && srcs.len() == 2 {
                let mut found_x = None;
                for side in 0..2 {
                    let (Operand::Reg(p_reg), Operand::Reg(r_reg)) = (&srcs[side], &srcs[1 - side]) else {
                        continue;
                    };
                    let (Some((pb, pi)), Some((rb, ri))) =
                        (du.single_def[*p_reg as usize], du.single_def[*r_reg as usize])
                    else {
                        continue;
                    };
                    let PtxInst::Scalar { op: pop, srcs: psrcs, .. } = &func.blocks[pb as usize].insts[pi].inst else {
                        continue;
                    };
                    let PtxInst::Scalar { op: rop, srcs: rsrcs, .. } = &func.blocks[rb as usize].insts[ri].inst else {
                        continue;
                    };
                    let want_div = match (*pop, *rop) {
                        (ScalarOp::MulLoU32, ScalarOp::RemU32) => ScalarOp::DivU32,
                        (ScalarOp::MulLoU32, ScalarOp::RemS32) => ScalarOp::DivS32,
                        (ScalarOp::MulLoU64, ScalarOp::RemU64) => ScalarOp::DivU64,
                        (ScalarOp::MulLoU64, ScalarOp::RemS64) => ScalarOp::DivS64,
                        _ => continue,
                    };
                    for ps in 0..2 {
                        let Operand::Reg(q_reg) = psrcs[ps] else { continue };
                        let y_mul = &psrcs[1 - ps];
                        let Some((qb, qi)) = du.single_def[q_reg as usize] else { continue };
                        let PtxInst::Scalar { op: qop, srcs: qsrcs, .. } =
                            &func.blocks[qb as usize].insts[qi].inst
                        else {
                            continue;
                        };
                        if *qop == want_div
                            && qsrcs[0] == rsrcs[0]
                            && qsrcs[1] == *y_mul
                            && rsrcs[1] == *y_mul
                            && let Operand::Reg(x_reg) = qsrcs[0]
                            && du.value_reaches(func, cfg, x_reg, qb, qi, bid, idx)
                            && cfg.same_budget_segment(qb, bid)
                        {
                            found_x = Some(x_reg);
                            break;
                        }
                    }
                    if found_x.is_some() {
                        break;
                    }
                }
                if let Some(x_reg) = found_x
                    && func.regs[x_reg as usize].ty == func.regs[dst as usize].ty
                    && let Some(m) = mov_op_for(func.regs[dst as usize].ty)
                {
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: m,
                        dst,
                        srcs: vec![Operand::Reg(x_reg)],
                    };
                    changed = true;
                }
            }
            idx += 1;
        }
    }

    changed
}

/// Comparison & extreme-value recognition (adapted from `ftlc/arithmetic/{compares,integers,sums}.cpp`):
/// - `merge_ranges`: `(x >= 0) && (x < N)` -> `x <u N`; `(x < 0) || (x >= N)` -> `x >=u N`.
/// - `integer_extremes`: `setp + selp -> min / max`.
/// - `absolute_values`: `setp.lt.s32 x, 0 + neg + selp -> abs.s32`, `and.b32 f, 0x7fffffff -> abs.f32`.
/// - `select_numbers`: `cvt.rn.f32.{u32,s32} (selp 1, 0, p) -> selp.f32 1.0, 0.0, p`.
fn simplify_compares_and_extremes(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let kb = KnownBits::compute(func, cfg, &du);
    let vr = ValueRanges::new(func, cfg, &du, &kb);
    let mut changed = false;

    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        for idx in 0..len {
            if func.blocks[bid as usize].insts[idx].pinned_stmt
                || func.blocks[bid as usize].insts[idx].guard.is_some()
            {
                continue;
            }
            let inst_copy = func.blocks[bid as usize].insts[idx].inst.clone();
            let PtxInst::Scalar { op, dst, srcs } = inst_copy else {
                continue;
            };

            // 1. `merge_ranges`: `(x >= 0) && (x < N) -> x <u N` (and OR dual).
            if matches!(op, ScalarOp::AndPred | ScalarOp::OrPred)
                && let [Operand::Reg(p0), Operand::Reg(p1)] = srcs.as_slice()
                && let (Some((b0, i0)), Some((b1, i1))) =
                    (du.single_def[*p0 as usize], du.single_def[*p1 as usize])
                && cfg.same_budget_segment(b0, bid)
                && cfg.same_budget_segment(b1, bid)
            {
                let all_and = op == ScalarOp::AndPred;
                let s0 = &func.blocks[b0 as usize].insts[i0].inst;
                let s1 = &func.blocks[b1 as usize].insts[i1].inst;
                if let Some((merged_op, x_op, bound_op)) =
                    try_merge_range_pair(s0, s1, all_and, &vr, bid)
                        .or_else(|| try_merge_range_pair(s1, s0, all_and, &vr, bid))
                {
                    let x_ok = match &x_op {
                        Operand::Reg(r) => du.is_single_def(*r),
                        _ => false,
                    };
                    let b_ok = match &bound_op {
                        Operand::Reg(r) => du.is_single_def(*r),
                        Operand::Imm(_) => true,
                        _ => false,
                    };
                    if x_ok && b_ok {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: merged_op,
                            dst,
                            srcs: vec![x_op, bound_op],
                        };
                        changed = true;
                        continue;
                    }
                }
            }

            // 2. `integer_extremes` & `absolute_values` on `selp`.
            if matches!(op, ScalarOp::SelpU32 | ScalarOp::SelpB32 | ScalarOp::SelpB64)
                && let [a, b, Operand::Reg(pr)] = srcs.as_slice()
                && let Some((pb, pi)) = du.single_def[*pr as usize]
                && cfg.same_budget_segment(pb, bid)
                && let PtxInst::Scalar { op: cmp_op, srcs: csrcs, .. } =
                    &func.blocks[pb as usize].insts[pi].inst
                && let Some((cmp, ty)) = cmp_op.typing().int_order()
                && !matches!(cmp, Comparison::Eq | Comparison::Ne)
            {
                let bits64 = op == ScalarOp::SelpB64;
                if (bits64 && ty.bits == 64) || (!bits64 && ty.bits == 32) {
                    let signed = matches!(ty.basic, Basic::Signed);
                    let straight = csrcs[0] == *a && csrcs[1] == *b;
                    let crossed = csrcs[0] == *b && csrcs[1] == *a;
                    if straight != crossed {
                        let is_less = matches!(cmp, Comparison::Lt | Comparison::Le);
                        let want_min = is_less == straight;
                        let ext_op = match (bits64, signed, want_min) {
                            (false, false, true) => ScalarOp::MinU32,
                            (false, false, false) => ScalarOp::MaxU32,
                            (false, true, true) => ScalarOp::MinS32,
                            (false, true, false) => ScalarOp::MaxS32,
                            (true, false, true) => ScalarOp::MinU64,
                            (true, false, false) => ScalarOp::MaxU64,
                            (true, true, true) => ScalarOp::MinS64,
                            (true, true, false) => ScalarOp::MaxS64,
                        };
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: ext_op,
                            dst,
                            srcs: vec![a.clone(), b.clone()],
                        };
                        changed = true;
                        continue;
                    }
                    // `abs.s{32,64}`: `p = x < 0; nx = neg x; selp nx, x, p -> abs x`.
                    if signed
                        && matches!(cmp, Comparison::Lt)
                        && let [Operand::Reg(x), Operand::Imm(z)] = csrcs.as_slice()
                        && z.bits() == 0
                        && *b == Operand::Reg(*x)
                        && let Operand::Reg(nx) = a
                        && let Some((nb, ni)) = du.single_def[*nx as usize]
                        && let PtxInst::Scalar { op: nop, srcs: nsrcs, .. } =
                            &func.blocks[nb as usize].insts[ni].inst
                        && *nop == (if bits64 { ScalarOp::NegS64 } else { ScalarOp::NegS32 })
                        && nsrcs.as_slice() == [Operand::Reg(*x)]
                    {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: if bits64 { ScalarOp::AbsS64 } else { ScalarOp::AbsS32 },
                            dst,
                            srcs: vec![Operand::Reg(*x)],
                        };
                        changed = true;
                        continue;
                    }
                }
            }

            // 3. `select_numbers`: `cvt.rn.f32.{u32,s32} dst, (selp 1, 0, p) -> selp.f32 dst, 1.0, 0.0, p`.
            if matches!(op, ScalarOp::CvtF32U32 | ScalarOp::CvtF32S32)
                && let [Operand::Reg(r)] = srcs.as_slice()
                && let Some((sb, si)) = du.single_def[*r as usize]
                && cfg.same_budget_segment(sb, bid)
                && let PtxInst::Scalar {
                    op: ScalarOp::SelpU32 | ScalarOp::SelpB32,
                    srcs: s_srcs,
                    ..
                } = &func.blocks[sb as usize].insts[si].inst
                && let [Operand::Imm(ia), Operand::Imm(ib), Operand::Reg(p)] = s_srcs.as_slice()
                && du.value_reaches(func, cfg, *p, sb, si, bid, idx)
            {
                let (va, vb) = (ia.bits() as u32, ib.bits() as u32);
                if (va == 0 || va == 1) && (vb == 0 || vb == 1) {
                    let fa = if va == 1 { 0x3F80_0000 } else { 0 };
                    let fb = if vb == 1 { 0x3F80_0000 } else { 0 };
                    func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                        op: ScalarOp::SelpF32,
                        dst,
                        srcs: vec![
                            Operand::Imm(Imm::F32(fa)),
                            Operand::Imm(Imm::F32(fb)),
                            Operand::Reg(*p),
                        ],
                    };
                    changed = true;
                }
            }
        }
    }

    changed
}

fn try_merge_range_pair(
    low_inst: &PtxInst<RegId>,
    high_inst: &PtxInst<RegId>,
    all_and: bool,
    vr: &ValueRanges<'_>,
    at: BlockId,
) -> Option<(ScalarOp, Operand<RegId>, Operand<RegId>)> {
    let PtxInst::Scalar { op: lop, srcs: lsrcs, .. } = low_inst else { return None };
    let PtxInst::Scalar { op: hop, srcs: hsrcs, .. } = high_inst else { return None };
    let (lcmp, lty) = lop.typing().int_order()?;
    let (hcmp, hty) = hop.typing().int_order()?;
    if lty.bits != hty.bits || !matches!(lty.basic, Basic::Signed) || !matches!(hty.basic, Basic::Signed) {
        return None;
    }
    let bits64 = lty.bits == 64;
    // Check low test is `x >= 0` (for AND) or `x < 0` (for OR).
    let x = match (lcmp, lsrcs.as_slice()) {
        (c, [x, Operand::Imm(k)]) if k.bits() == 0 && c == (if all_and { Comparison::Ge } else { Comparison::Lt }) => x,
        (c, [x, Operand::Imm(k)])
            if (k.bits() as i64) == -1 && c == (if all_and { Comparison::Gt } else { Comparison::Le }) =>
        {
            x
        }
        _ => return None,
    };
    // Check high test is `x < N` (for AND) or `x >= N` (for OR) with `N >= 0`.
    let (want_lt, want_le) = if all_and { (Comparison::Lt, Comparison::Le) } else { (Comparison::Ge, Comparison::Gt) };
    let (cmp_out, bound) = match (hcmp, hsrcs.as_slice()) {
        (c, [hx, n]) if hx == x && c == want_lt => {
            let nonneg = match n {
                Operand::Imm(k) => (!bits64 && (k.bits() as u32 as i32) >= 0) || (bits64 && (k.bits() as i64) >= 0),
                Operand::Reg(_) if !bits64 => vr.is_nonneg_i32(n, at),
                _ => false,
            };
            if !nonneg {
                return None;
            }
            (if all_and { Comparison::Lt } else { Comparison::Ge }, n.clone())
        }
        (c, [hx, Operand::Imm(k)]) if hx == x && c == want_le => {
            let kv = if bits64 { k.bits() as i64 } else { i64::from(k.bits() as u32 as i32) };
            if kv < 0 || (!bits64 && kv >= i64::from(i32::MAX)) || (bits64 && kv == i64::MAX) {
                return None;
            }
            (if all_and { Comparison::Lt } else { Comparison::Ge }, Operand::Imm(Imm::Dec((kv + 1) as u64)))
        }
        _ => return None,
    };
    Some((int_setp_op(cmp_out, false, bits64)?, x.clone(), bound))
}

/// Safe `ReciprocalSharer` (adapted from `ftlc/arithmetic/floats.cpp`):
/// When an approximate `div.approx.f32 x_i, d` shares the same divisor `d` at least twice in a
/// basic block (and `d` is never redefined between them), emit one `rcp.approx.f32 inv_d, d` and
/// rewrite the divisions into `mul.f32 x_i, inv_d`. Strictly leaves `div.rn.f32`/`div.rn.f64`
/// (Row 15029 `accurate=True`) untouched!
fn simplify_approx_reciprocals(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    for &bid in &cfg.rpo {
        // Count `div.approx.f32` per single-def divisor register inside this block.
        let mut div_sites: HashMap<RegId, Vec<usize>> = HashMap::new();
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            if let PtxInst::Scalar { op: ScalarOp::DivApproxF32, srcs, .. } = &s.inst
                && let Operand::Reg(d) = srcs[1]
                && du.is_single_def(d)
            {
                div_sites.entry(d).or_default().push(idx);
            }
        }
        let mut inserts: Vec<(usize, RegId, RegId)> = Vec::new();
        for (d, sites) in div_sites {
            if sites.len() < 2 {
                continue;
            }
            let first_idx = sites[0];
            let inv_d = func.alloc_reg(PtxType::F32);
            for &s_idx in &sites {
                if let PtxInst::Scalar { op, srcs, .. } = &mut func.blocks[bid as usize].insts[s_idx].inst {
                    *op = ScalarOp::MulF32;
                    srcs[1] = Operand::Reg(inv_d);
                }
            }
            inserts.push((first_idx, inv_d, d));
            changed = true;
        }
        // Insert `rcp.approx.f32` in descending index order so indices stay valid.
        inserts.sort_by(|a, b| b.0.cmp(&a.0));
        for (at, inv_d, d) in inserts {
            func.blocks[bid as usize].insts.insert(
                at,
                OptInst::unguarded(PtxInst::Scalar {
                    op: ScalarOp::RcpF32,
                    dst: inv_d,
                    srcs: vec![Operand::Reg(d)],
                }),
            );
        }
    }

    changed
}

/// Packed half / word simplifications (adapted from `ftlc/arithmetic/halves_and_bytes.cpp`):
/// - `Pack` -> `Unpack` cancellation (`mov.b32 w, {h0, h1}; mov.b32 {a, b}, w` -> `mov.b16 a, h0; mov.b16 b, h1`)
/// - `Unpack` -> `Pack` identity (`mov.b32 {h0, h1}, w; mov.b32 w2, {h0, h1}` -> `mov.b32 w2, w`)
/// - `cvt.u16.u32 (cvt.u32.u16 h)` -> `mov.u16 dst, h`
/// - `or.b32 (and.b32 x, 0xFFFF0000), (and.b32 x, 0x0000FFFF)` -> `mov.b32 dst, x`
fn simplify_packed_halves(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    for &bid in &cfg.rpo {
        let mut idx = 0;
        while idx < func.blocks[bid as usize].insts.len() {
            if func.blocks[bid as usize].insts[idx].pinned_stmt
                || func.blocks[bid as usize].insts[idx].guard.is_some()
            {
                idx += 1;
                continue;
            }
            let inst_copy = func.blocks[bid as usize].insts[idx].inst.clone();
            match inst_copy {
                // `cvt.u16.u32 (cvt.u32.u16 h) -> mov.u16 dst, h`
                PtxInst::Scalar { op: ScalarOp::CvtU16U32, dst, srcs } => {
                    if let [Operand::Reg(r)] = srcs.as_slice()
                        && let Some((rb, ri)) = du.single_def[*r as usize]
                        && let PtxInst::Scalar { op: ScalarOp::CvtU32U16, srcs: rsrcs, .. } =
                            &func.blocks[rb as usize].insts[ri].inst
                        && let [Operand::Reg(h)] = rsrcs.as_slice()
                        && du.value_reaches(func, cfg, *h, rb, ri, bid, idx)
                        && cfg.same_budget_segment(rb, bid)
                        && let Some(m) = mov_op_for(func.regs[dst as usize].ty)
                        && func.regs[*h as usize].ty == func.regs[dst as usize].ty
                    {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: m,
                            dst,
                            srcs: vec![Operand::Reg(*h)],
                        };
                        changed = true;
                    }
                }
                // `Unpack(Pack(srcs)) -> direct movs`
                PtxInst::Unpack { wide, dst, src } => {
                    if let Some((pb, pi)) = du.single_def[src as usize]
                        && let PtxInst::Pack { wide: pwide, srcs: psrcs, .. } =
                            &func.blocks[pb as usize].insts[pi].inst
                        && *pwide == wide
                        && psrcs.len() == dst.len()
                        && psrcs.iter().all(|&r| du.value_reaches(func, cfg, r, pb, pi, bid, idx))
                        && cfg.same_budget_segment(pb, bid)
                        && dst.iter().zip(psrcs).all(|(&d, &s)| {
                            func.regs[d as usize].ty == func.regs[s as usize].ty
                                && mov_op_for(func.regs[d as usize].ty).is_some()
                        })
                    {
                        let psrcs_clone = psrcs.clone();
                        let movs: Vec<OptInst> = dst
                            .iter()
                            .zip(&psrcs_clone)
                            .map(|(&d, &s)| {
                                OptInst::unguarded(PtxInst::Scalar {
                                    op: mov_op_for(func.regs[d as usize].ty).unwrap(),
                                    dst: d,
                                    srcs: vec![Operand::Reg(s)],
                                })
                            })
                            .collect();
                        let count = movs.len();
                        func.blocks[bid as usize].insts.splice(idx..=idx, movs);
                        changed = true;
                        idx += count;
                        continue;
                    }
                }
                // `Pack(Unpack(w)) -> mov w`
                PtxInst::Pack { wide, dst, srcs } => {
                    if !srcs.is_empty()
                        && let Some((ub, ui)) = du.single_def[srcs[0] as usize]
                        && let PtxInst::Unpack { wide: uwide, dst: udst, src: w } =
                            &func.blocks[ub as usize].insts[ui].inst
                        && *uwide == wide
                        && *udst == srcs
                        && du.value_reaches(func, cfg, *w, ub, ui, bid, idx)
                        && cfg.same_budget_segment(ub, bid)
                        && func.regs[*w as usize].ty == func.regs[dst as usize].ty
                        && let Some(m) = mov_op_for(func.regs[dst as usize].ty)
                    {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: m,
                            dst,
                            srcs: vec![Operand::Reg(*w)],
                        };
                        changed = true;
                    }
                }
                // `or.b32 (and.b32 x, m1), (and.b32 x, m2)` -> `and.b32 x, (m1 | m2)` (or `mov x` if `~0`).
                PtxInst::Scalar { op: ScalarOp::OrB32, dst, srcs } => {
                    if let [Operand::Reg(a), Operand::Reg(b)] = srcs.as_slice()
                        && let (Some((ab, ai)), Some((bb, bi))) =
                            (du.single_def[*a as usize], du.single_def[*b as usize])
                        && cfg.same_budget_segment(ab, bid)
                        && cfg.same_budget_segment(bb, bid)
                        && let PtxInst::Scalar { op: ScalarOp::AndB32, srcs: asrcs, .. } =
                            &func.blocks[ab as usize].insts[ai].inst
                        && let PtxInst::Scalar { op: ScalarOp::AndB32, srcs: bsrcs, .. } =
                            &func.blocks[bb as usize].insts[bi].inst
                        && let ([Operand::Reg(xa), Operand::Imm(ma)], [Operand::Reg(xb), Operand::Imm(mb)]) =
                            (asrcs.as_slice(), bsrcs.as_slice())
                        && xa == xb
                        && du.value_reaches(func, cfg, *xa, ab, ai, bid, idx)
                    {
                        let comb = (ma.bits() as u32) | (mb.bits() as u32);
                        let x = *xa;
                        if comb == u32::MAX
                            && func.regs[x as usize].ty == func.regs[dst as usize].ty
                            && let Some(m) = mov_op_for(func.regs[dst as usize].ty)
                        {
                            func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                                op: m,
                                dst,
                                srcs: vec![Operand::Reg(x)],
                            };
                            changed = true;
                        } else {
                            func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                                op: ScalarOp::AndB32,
                                dst,
                                srcs: vec![Operand::Reg(x), Operand::Imm(Imm::Hex(u64::from(comb)))],
                            };
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
            idx += 1;
        }
    }

    changed
}
