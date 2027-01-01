//! Constant folding, copy propagation, dominator-tree GVN/LVN, boolean planning (`plan_booleans`
//! & `flip_twins`), and exact liveness-based DCE (`#![forbid(unsafe_code)]`).
//!
//! `plan_booleans` and `flip_twins` are adapted from MIT-licensed `rysana-os/ftlc`
//! (Copyright (c) 2026 Rysana, Inc., `src/cuda/ptx/emit/emit_plans.cpp`).
//!
//! Strict accuracy invariant (Row 15029): NEVER contracts `.rn` `mul`/`add`/`sub` into FMA and
//! NEVER replaces exact `.rn` float divisions/roots with approximations.

use std::collections::HashMap;

use crate::codegen::inst::{Guard, Imm, Operand, PtxInst, ScalarOp, Space};
use crate::codegen::ir::PtxType;
use crate::codegen::opt::analysis::{DefUse, KnownBits, Liveness, ValueRanges, ptx_type_bits};
use crate::codegen::opt::cfg::CfgInfo;
use crate::codegen::opt::ir::{
    BlockId, OptFunc, OptInst, RegBudgetSeg, RegId, as_same_type_copy, defs_of, eval_const_scalar,
    imm_for_type, int_setp_op, is_commutative_binary, is_mov_op, is_pure_inst, mov_op_for,
    rewrite_uses, visit_defs, visit_uses,
};
use crate::codegen::semantics::Comparison;
use crate::codegen::typing::Basic;

/// Checks whether a float bit pattern is an exact signed power of 2 in the normal range where
/// `x / c` is bit-identical to `x * (1 / c)` for every IEEE-754 value (including subnormals, ±0,
/// ±Inf, and NaN). Returns the exact reciprocal bit pattern.
pub fn exact_pow2_reciprocal_f32(bits: u32) -> Option<u32> {
    let frac = bits & 0x007F_FFFF;
    if frac != 0 {
        return None;
    }
    let exp = (bits >> 23) & 0xFF;
    // Normal exponents 1..=253 have reciprocal exponent `254 - exp` in 1..=253 (also normal!).
    if !(1..=253).contains(&exp) {
        return None;
    }
    let sign = bits & 0x8000_0000;
    let inv_exp = 254 - exp;
    Some(sign | (inv_exp << 23))
}

pub fn exact_pow2_reciprocal_f64(bits: u64) -> Option<u64> {
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if frac != 0 {
        return None;
    }
    let exp = (bits >> 52) & 0x7FF;
    if !(1..=2045).contains(&exp) {
        return None;
    }
    let sign = bits & (1u64 << 63);
    let inv_exp = 2046 - exp;
    Some(sign | (inv_exp << 52))
}

/// Propagates single-def and local constants & same-type copies, folds constant scalar ops and
/// algebraic identities, and eliminates constant-guarded instructions/branches.
pub fn propagate_and_fold(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    // 1. Collect global single-def constants, constant predicates, and same-type register copies.
    let mut global_const: HashMap<RegId, (PtxType, Imm)> = HashMap::new();
    let mut global_pred: HashMap<RegId, bool> = HashMap::new();
    let mut global_copy: HashMap<RegId, (RegId, BlockId, usize)> = HashMap::new();

    for &bid in &cfg.rpo {
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            let PtxInst::Scalar { op, dst, srcs } = &s.inst else { continue };
            if du.single_def[*dst as usize] != Some((bid, idx)) {
                continue;
            }
            let dty = func.regs[*dst as usize].ty;
            if is_mov_op(*op) {
                match srcs.as_slice() {
                    [Operand::Imm(imm)] if dty != PtxType::Pred => {
                        global_const.insert(*dst, (dty, *imm));
                    }
                    [Operand::Reg(src)]
                        if func.regs[*src as usize].ty == dty
                            && !func.regs[*dst as usize].pinned
                            && *src != *dst =>
                    {
                        if let Some(&(sb, si)) = du.single_def[*src as usize].as_ref()
                            && ((sb == bid && si < idx) || (sb != bid && cfg.dominates(sb, bid)))
                            && cfg.same_budget_segment(sb, bid)
                        {
                            global_copy.insert(*dst, (*src, sb, si));
                        }
                    }
                    _ => {}
                }
            } else if matches!(op, ScalarOp::SetpEqU32 | ScalarOp::SetpEqS32 | ScalarOp::SetpEqU64)
                && srcs.len() == 2
                && srcs[0] == srcs[1]
            {
                global_pred.insert(*dst, true);
            } else if matches!(op, ScalarOp::SetpNeU32 | ScalarOp::SetpNeU64)
                && srcs.len() == 2
                && srcs[0] == srcs[1]
            {
                global_pred.insert(*dst, false);
            }
        }
    }

    // Resolve copy chains (acyclic because every edge goes to a strictly dominating def).
    let copy_keys: Vec<RegId> = global_copy.keys().copied().collect();
    for k in copy_keys {
        let mut cur = k;
        let mut info = global_copy[&k];
        for _ in 0..16 {
            if let Some(&next) = global_copy.get(&info.0) {
                info = next;
                cur = info.0;
            } else {
                break;
            }
        }
        if cur != k {
            global_copy.insert(k, info);
        }
    }

    // 2. Walk every reachable block: propagate constants/copies, fold algebra, fold predicates.
    for &bid in &cfg.rpo {
        let mut local_const: HashMap<RegId, (PtxType, Imm)> = HashMap::new();
        let mut local_pred: HashMap<RegId, bool> = HashMap::new();
        let mut local_copy: HashMap<RegId, RegId> = HashMap::new();
        let mut drop_indices: Vec<usize> = Vec::new();
        let len = func.blocks[bid as usize].insts.len();

        for idx in 0..len {
            if func.blocks[bid as usize].insts[idx].pinned_stmt {
                // Invalidate local maps for any register defined by a pinned statement.
                let defs = defs_of(&func.blocks[bid as usize].insts[idx].inst);
                invalidate_local(&defs, &mut local_const, &mut local_pred, &mut local_copy);
                continue;
            }

            // A. Evaluate guard if its predicate is statically known.
            if let Some(g) = func.blocks[bid as usize].insts[idx].guard.clone() {
                let known = local_pred.get(&g.pred).or_else(|| global_pred.get(&g.pred)).copied();
                if let Some(val) = known {
                    let fires = if g.negated { !val } else { val };
                    if fires {
                        func.blocks[bid as usize].insts[idx].guard = None;
                        changed = true;
                    } else {
                        drop_indices.push(idx);
                        changed = true;
                        continue;
                    }
                }
            }

            // B. Copy propagation on uses (local + dominating single-def copies).
            {
                let regs_ref = &func.regs;
                let s = &mut func.blocks[bid as usize].insts[idx];
                let rep = rewrite_uses(s, &mut |r| {
                    if let Some(&src) = local_copy.get(&r)
                        && regs_ref[src as usize].ty == regs_ref[r as usize].ty
                    {
                        return src;
                    }
                    if let Some(&(src, sb, si)) = global_copy.get(&r)
                        && regs_ref[src as usize].ty == regs_ref[r as usize].ty
                        && ((sb == bid && si < idx) || (sb != bid && cfg.dominates(sb, bid)))
                        && cfg.same_budget_segment(sb, bid)
                    {
                        return src;
                    }
                    r
                });
                changed |= rep;
            }

            // C. Constant propagation into scalar operands (respecting PTX immediate legality).
            let mut folded_pred: Option<(RegId, bool)> = None;
            if let PtxInst::Scalar { op, dst, srcs } = &mut func.blocks[bid as usize].insts[idx].inst {
                let is_cmp = op.typing().compare.is_some();
                let is_pred_op = matches!(
                    op,
                    ScalarOp::MovPred
                        | ScalarOp::AndPred
                        | ScalarOp::OrPred
                        | ScalarOp::XorPred
                        | ScalarOp::NotPred
                );
                if !is_pred_op {
                    // For `setp`, never turn BOTH operands into immediates (would fail `audit_kernel_ir`)
                    // unless we immediately fold the comparison below.
                    let can_imm_slot = |slot: usize, op: ScalarOp| -> bool {
                        match op {
                            ScalarOp::SelpB32
                            | ScalarOp::SelpB64
                            | ScalarOp::SelpF32
                            | ScalarOp::SelpU16
                            | ScalarOp::SelpU32 => slot < 2,
                            ScalarOp::CvtaParamU64 | ScalarOp::CvtaGlobalU64 => false,
                            _ => true,
                        }
                    };
                    let mut imm_count = srcs.iter().filter(|o| matches!(o, Operand::Imm(_))).count();
                    let all_const_vals: Option<Vec<u64>> = srcs
                        .iter()
                        .enumerate()
                        .map(|(slot, o)| match o {
                            Operand::Imm(imm) => Some(imm.bits()),
                            Operand::Reg(r) => {
                                if is_selp_pred_slot(*op, slot) {
                                    local_pred
                                        .get(r)
                                        .or_else(|| global_pred.get(r))
                                        .map(|&b| u64::from(b))
                                } else {
                                    local_const
                                        .get(r)
                                        .or_else(|| global_const.get(r))
                                        .map(|(_, im)| im.bits())
                                }
                            }
                            _ => None,
                        })
                        .collect();

                    if let Some(vals) = all_const_vals
                        && let Some(folded) = eval_const_scalar(*op, &vals)
                    {
                        let dty = func.regs[*dst as usize].ty;
                        if dty == PtxType::Pred {
                            if func.blocks[bid as usize].insts[idx].guard.is_none() {
                                folded_pred = Some((*dst, (folded & 1) != 0));
                            }
                        } else if let Some(mov_op) = mov_op_for(dty) {
                            let imm = imm_for_type(dty, folded);
                            let was_already_const_mov =
                                *op == mov_op && srcs.as_slice() == [Operand::Imm(imm)];
                            if !was_already_const_mov {
                                *op = mov_op;
                                *srcs = vec![Operand::Imm(imm)];
                                changed = true;
                            }
                        }
                    } else {
                        for (slot, src) in srcs.iter_mut().enumerate() {
                            if !can_imm_slot(slot, *op) {
                                continue;
                            }
                            if is_cmp && imm_count >= 1 {
                                break;
                            }
                            if let Operand::Reg(r) = *src
                                && let Some(&(cty, imm)) =
                                    local_const.get(&r).or_else(|| global_const.get(&r))
                                && is_imm_compatible_with_input(*op, slot, cty)
                            {
                                *src = Operand::Imm(imm);
                                imm_count += 1;
                                changed = true;
                            }
                        }
                    }
                } else {
                    // Fold predicate ALU with known constant predicates.
                    let pred_of = |o: &Operand<RegId>| -> Option<bool> {
                        let Operand::Reg(r) = o else { return None };
                        local_pred.get(r).or_else(|| global_pred.get(r)).copied()
                    };
                    match (*op, srcs.as_slice()) {
                        (ScalarOp::NotPred, [a]) => {
                            if let Some(v) = pred_of(a)
                                && func.blocks[bid as usize].insts[idx].guard.is_none()
                            {
                                folded_pred = Some((*dst, !v));
                            }
                        }
                        (ScalarOp::AndPred, [a, b]) => {
                            if pred_of(a) == Some(false) || pred_of(b) == Some(false) {
                                if func.blocks[bid as usize].insts[idx].guard.is_none() {
                                    folded_pred = Some((*dst, false));
                                }
                            } else if pred_of(a) == Some(true) {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![b.clone()];
                                changed = true;
                            } else if pred_of(b) == Some(true) {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![a.clone()];
                                changed = true;
                            } else if a == b {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![a.clone()];
                                changed = true;
                            }
                        }
                        (ScalarOp::OrPred, [a, b]) => {
                            if pred_of(a) == Some(true) || pred_of(b) == Some(true) {
                                if func.blocks[bid as usize].insts[idx].guard.is_none() {
                                    folded_pred = Some((*dst, true));
                                }
                            } else if pred_of(a) == Some(false) {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![b.clone()];
                                changed = true;
                            } else if pred_of(b) == Some(false) {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![a.clone()];
                                changed = true;
                            } else if a == b {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![a.clone()];
                                changed = true;
                            }
                        }
                        (ScalarOp::XorPred, [a, b]) => {
                            if let (Some(va), Some(vb)) = (pred_of(a), pred_of(b)) {
                                if func.blocks[bid as usize].insts[idx].guard.is_none() {
                                    folded_pred = Some((*dst, va ^ vb));
                                }
                            } else if pred_of(a) == Some(false) {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![b.clone()];
                                changed = true;
                            } else if pred_of(b) == Some(false) {
                                *op = ScalarOp::MovPred;
                                *srcs = vec![a.clone()];
                                changed = true;
                            } else if pred_of(a) == Some(true) {
                                *op = ScalarOp::NotPred;
                                *srcs = vec![b.clone()];
                                changed = true;
                            } else if pred_of(b) == Some(true) {
                                *op = ScalarOp::NotPred;
                                *srcs = vec![a.clone()];
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }

            // D. Simplify algebraic identities on the current instruction.
            {
                let regs_ref = &func.regs;
                let s = &mut func.blocks[bid as usize].insts[idx];
                if simplify_algebraic_inst(s, regs_ref, &local_pred, &global_pred) {
                    changed = true;
                }
            }

            // E. Drop trivial self-copy `mov r, r`.
            if let Some((dst, src)) = as_same_type_copy(&func.blocks[bid as usize].insts[idx], &func.regs)
                && dst == src
            {
                drop_indices.push(idx);
                changed = true;
                continue;
            }

            // F. Update local tracking after this instruction.
            let defs = defs_of(&func.blocks[bid as usize].insts[idx].inst);
            invalidate_local(&defs, &mut local_const, &mut local_pred, &mut local_copy);
            if let Some((pr, val)) = folded_pred {
                local_pred.insert(pr, val);
                if du.single_def[pr as usize] == Some((bid, idx)) {
                    global_pred.insert(pr, val);
                }
            }

            let s = &func.blocks[bid as usize].insts[idx];
            if s.guard.is_none()
                && let PtxInst::Scalar { op, dst, srcs } = &s.inst
            {
                let dty = func.regs[*dst as usize].ty;
                if is_mov_op(*op) {
                    match srcs.as_slice() {
                        [Operand::Imm(imm)] if dty != PtxType::Pred => {
                            local_const.insert(*dst, (dty, *imm));
                        }
                        [Operand::Reg(src)]
                            if func.regs[*src as usize].ty == dty
                                && !func.regs[*dst as usize].pinned
                                && *src != *dst =>
                        {
                            local_copy.insert(*dst, *src);
                        }
                        _ => {}
                    }
                } else if matches!(op, ScalarOp::SetpEqU32 | ScalarOp::SetpEqS32 | ScalarOp::SetpEqU64)
                    && srcs.len() == 2
                    && srcs[0] == srcs[1]
                {
                    local_pred.insert(*dst, true);
                } else if matches!(op, ScalarOp::SetpNeU32 | ScalarOp::SetpNeU64)
                    && srcs.len() == 2
                    && srcs[0] == srcs[1]
                {
                    local_pred.insert(*dst, false);
                }
            }
        }

        if !drop_indices.is_empty() {
            for i in drop_indices.into_iter().rev() {
                func.blocks[bid as usize].insts.remove(i);
            }
        }
    }

    changed
}

fn is_selp_pred_slot(op: ScalarOp, slot: usize) -> bool {
    slot == 2
        && matches!(
            op,
            ScalarOp::SelpB32 | ScalarOp::SelpB64 | ScalarOp::SelpF32 | ScalarOp::SelpU16 | ScalarOp::SelpU32
        )
}

fn is_imm_compatible_with_input(op: ScalarOp, slot: usize, cty: PtxType) -> bool {
    let Some(inp) = op.typing().inputs.get(slot) else { return false };
    match inp.basic {
        Basic::Float => matches!(cty, PtxType::F32 | PtxType::F64) && ptx_type_bits(cty) == inp.bits,
        Basic::Pred => false,
        Basic::Format => false,
        Basic::Bits | Basic::Unsigned | Basic::Signed => {
            !matches!(cty, PtxType::F32 | PtxType::F64 | PtxType::Pred)
                && ptx_type_bits(cty) == inp.bits
        }
    }
}

fn invalidate_local(
    defs: &[RegId],
    local_const: &mut HashMap<RegId, (PtxType, Imm)>,
    local_pred: &mut HashMap<RegId, bool>,
    local_copy: &mut HashMap<RegId, RegId>,
) {
    if defs.is_empty() {
        return;
    }
    for &d in defs {
        local_const.remove(&d);
        local_pred.remove(&d);
        local_copy.remove(&d);
    }
    local_copy.retain(|_, src| !defs.contains(src));
}

/// Simplifies single-instruction exact algebraic identities (integers, bitops, predicates,
/// and bit-exact IEEE-754 power-of-2 float divisions).
fn simplify_algebraic_inst(
    stmt: &mut OptInst,
    regs: &[crate::codegen::opt::ir::RegInfo],
    local_pred: &HashMap<RegId, bool>,
    global_pred: &HashMap<RegId, bool>,
) -> bool {
    use ScalarOp as S;
    let PtxInst::Scalar { op, dst, srcs } = &mut stmt.inst else {
        return false;
    };
    let dty = regs[*dst as usize].ty;
    let mov = mov_op_for(dty);

    // Canonicalize commutative binary ops so constant immediate is always on the RHS (`srcs[1]`).
    if is_commutative_binary(*op)
        && srcs.len() == 2
        && matches!(srcs[0], Operand::Imm(_))
        && !matches!(srcs[1], Operand::Imm(_))
    {
        srcs.swap(0, 1);
    }

    let imm_u64 = |o: &Operand<RegId>| match o {
        Operand::Imm(im) => Some(im.bits()),
        _ => None,
    };

    match (*op, srcs.as_slice()) {
        // Selp with known predicate or identical arms.
        (S::SelpB32 | S::SelpB64 | S::SelpF32 | S::SelpU16 | S::SelpU32, [a, b, p]) => {
            if a == b
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![a.clone()];
                return true;
            }
            if let Operand::Reg(pr) = p
                && let Some(&val) = local_pred.get(pr).or_else(|| global_pred.get(pr))
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![if val { a.clone() } else { b.clone() }];
                return true;
            }
            false
        }
        // Add 0 -> mov.
        (S::AddU32 | S::AddU64, [x, y]) if imm_u64(y) == Some(0) => {
            if let Some(m) = mov {
                *op = m;
                *srcs = vec![x.clone()];
                return true;
            }
            false
        }
        // Sub 0 -> mov; Sub x, x -> 0.
        (S::SubU32 | S::SubU64, [x, y]) => {
            if imm_u64(y) == Some(0)
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![x.clone()];
                return true;
            }
            if x == y
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![Operand::Imm(Imm::Dec(0))];
                return true;
            }
            false
        }
        // Mul by 0 / 1 / power-of-2.
        (S::MulLoU32, [x, y]) => {
            if let Some(k) = imm_u64(y).map(|v| v as u32) {
                if k == 0
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![Operand::Imm(Imm::Dec(0))];
                    return true;
                }
                if k == 1
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
                if k.is_power_of_two() {
                    *op = S::ShlB32;
                    *srcs = vec![x.clone(), Operand::Imm(Imm::Dec(u64::from(k.trailing_zeros())))];
                    return true;
                }
            }
            false
        }
        (S::MulLoU64, [x, y]) => {
            if let Some(k) = imm_u64(y) {
                if k == 0
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![Operand::Imm(Imm::Dec(0))];
                    return true;
                }
                if k == 1
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
                if k.is_power_of_two() {
                    *op = S::ShlB64;
                    *srcs = vec![x.clone(), Operand::Imm(Imm::Dec(u64::from(k.trailing_zeros())))];
                    return true;
                }
            }
            false
        }
        // Mad simplifications (`mad.lo x, 0, c -> c`, `mad.lo x, 1, c -> add x, c`, `mad.lo a, b, 0 -> mul.lo a, b`).
        (S::MadLoU32 | S::MadLoU64, [a, b, c]) => {
            let bits64 = *op == S::MadLoU64;
            let ka = imm_u64(a).map(|v| if bits64 { v } else { v & 0xFFFF_FFFF });
            let kb = imm_u64(b).map(|v| if bits64 { v } else { v & 0xFFFF_FFFF });
            let kc = imm_u64(c).map(|v| if bits64 { v } else { v & 0xFFFF_FFFF });
            if ka == Some(0) || kb == Some(0) {
                if let Some(m) = mov {
                    *op = m;
                    *srcs = vec![c.clone()];
                    return true;
                }
            } else if ka == Some(1) {
                *op = if bits64 { S::AddU64 } else { S::AddU32 };
                *srcs = vec![b.clone(), c.clone()];
                return true;
            } else if kb == Some(1) {
                *op = if bits64 { S::AddU64 } else { S::AddU32 };
                *srcs = vec![a.clone(), c.clone()];
                return true;
            } else if kc == Some(0) {
                *op = if bits64 { S::MulLoU64 } else { S::MulLoU32 };
                *srcs = vec![a.clone(), b.clone()];
                return true;
            }
            false
        }
        (S::MulWideU32, [a, b]) => {
            let ka = imm_u64(a).map(|v| v as u32);
            let kb = imm_u64(b).map(|v| v as u32);
            if ka == Some(0) || kb == Some(0) {
                if let Some(m) = mov {
                    *op = m;
                    *srcs = vec![Operand::Imm(Imm::Dec(0))];
                    return true;
                }
            } else if kb == Some(1) && !matches!(a, Operand::Imm(_)) {
                *op = S::CvtU64U32;
                *srcs = vec![a.clone()];
                return true;
            }
            false
        }
        (S::MadWideU32, [a, b, c]) => {
            let ka = imm_u64(a).map(|v| v as u32);
            let kb = imm_u64(b).map(|v| v as u32);
            if (ka == Some(0) || kb == Some(0))
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![c.clone()];
                return true;
            }
            false
        }
        // Unsigned div/rem by 1 or power of 2.
        (S::DivU32, [x, y]) => {
            if let Some(k) = imm_u64(y).map(|v| v as u32) {
                if k == 1
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
                if k.is_power_of_two() {
                    *op = S::ShrU32;
                    *srcs = vec![x.clone(), Operand::Imm(Imm::Dec(u64::from(k.trailing_zeros())))];
                    return true;
                }
            }
            false
        }
        (S::DivU64, [x, y]) => {
            if let Some(k) = imm_u64(y) {
                if k == 1
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
                if k.is_power_of_two() {
                    *op = S::ShrU64;
                    *srcs = vec![x.clone(), Operand::Imm(Imm::Dec(u64::from(k.trailing_zeros())))];
                    return true;
                }
            }
            false
        }
        (S::RemU32, [x, y]) => {
            if let Some(k) = imm_u64(y).map(|v| v as u32) {
                if k == 1
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![Operand::Imm(Imm::Dec(0))];
                    return true;
                }
                if k.is_power_of_two() {
                    *op = S::AndB32;
                    *srcs = vec![x.clone(), Operand::Imm(Imm::Dec(u64::from(k - 1)))];
                    return true;
                }
            }
            false
        }
        (S::RemU64, [x, y]) => {
            if let Some(k) = imm_u64(y) {
                if k == 1
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![Operand::Imm(Imm::Dec(0))];
                    return true;
                }
                if k.is_power_of_two() {
                    *op = S::AndB64;
                    *srcs = vec![x.clone(), Operand::Imm(Imm::Dec(k - 1))];
                    return true;
                }
            }
            false
        }
        (S::DivS32 | S::DivS64, [x, y]) if imm_u64(y) == Some(1) => {
            if let Some(m) = mov {
                *op = m;
                *srcs = vec![x.clone()];
                return true;
            }
            false
        }
        (S::RemS32 | S::RemS64, [_, y]) if imm_u64(y) == Some(1) => {
            if let Some(m) = mov {
                *op = m;
                *srcs = vec![Operand::Imm(Imm::Dec(0))];
                return true;
            }
            false
        }
        // Bitwise identities.
        (S::AndB32 | S::AndB64, [x, y]) => {
            let all = if *op == S::AndB64 { u64::MAX } else { 0xFFFF_FFFF };
            if let Some(k) = imm_u64(y).map(|v| v & all) {
                if k == 0
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![Operand::Imm(Imm::Dec(0))];
                    return true;
                }
                if k == all
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
            }
            if x == y
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![x.clone()];
                return true;
            }
            false
        }
        (S::OrB32 | S::OrB64, [x, y]) => {
            let all = if *op == S::OrB64 { u64::MAX } else { 0xFFFF_FFFF };
            if let Some(k) = imm_u64(y).map(|v| v & all) {
                if k == 0
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
                if k == all
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![Operand::Imm(imm_for_type(dty, all))];
                    return true;
                }
            }
            if x == y
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![x.clone()];
                return true;
            }
            false
        }
        (S::XorB32 | S::XorB64, [x, y]) => {
            let all = if *op == S::XorB64 { u64::MAX } else { 0xFFFF_FFFF };
            if let Some(k) = imm_u64(y).map(|v| v & all) {
                if k == 0
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
                if k == all {
                    *op = if *op == S::XorB64 { S::NotB64 } else { S::NotB32 };
                    *srcs = vec![x.clone()];
                    return true;
                }
            }
            if x == y
                && let Some(m) = mov
            {
                *op = m;
                *srcs = vec![Operand::Imm(Imm::Dec(0))];
                return true;
            }
            false
        }
        // Shift by 0 -> mov; shift by >= width (logical) -> 0.
        (S::ShlB32 | S::ShrU32 | S::ShrS32 | S::ShlB64 | S::ShrU64 | S::ShrS64, [x, y]) => {
            let w = if matches!(op, S::ShlB64 | S::ShrU64 | S::ShrS64) { 64 } else { 32 };
            if let Some(s) = imm_u64(y).map(|v| v as u32) {
                if s == 0
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![x.clone()];
                    return true;
                }
                if s >= w
                    && !matches!(op, S::ShrS32 | S::ShrS64)
                    && let Some(m) = mov
                {
                    *op = m;
                    *srcs = vec![Operand::Imm(Imm::Dec(0))];
                    return true;
                }
            }
            false
        }
        // Integer min/max of identical operands -> mov.
        (
            S::MinU32 | S::MaxU32 | S::MinS32 | S::MaxS32 | S::MinU64 | S::MaxU64 | S::MinS64
            | S::MaxS64,
            [x, y],
        ) if x == y => {
            if let Some(m) = mov {
                *op = m;
                *srcs = vec![x.clone()];
                return true;
            }
            false
        }
        // Bit-exact IEEE-754 float division by normal power of 2 -> multiply by exact reciprocal.
        (S::DivF32 | S::DivFullF32 | S::DivApproxF32, [x, y]) => {
            if let Some(bits) = imm_u64(y).map(|v| v as u32)
                && let Some(inv_bits) = exact_pow2_reciprocal_f32(bits)
            {
                *op = if *op == S::DivF32 { S::MulRnF32 } else { S::MulF32 };
                *srcs = vec![x.clone(), Operand::Imm(Imm::F32(inv_bits))];
                return true;
            }
            false
        }
        (S::DivF64, [x, y]) => {
            if let Some(bits) = imm_u64(y)
                && let Some(inv_bits) = exact_pow2_reciprocal_f64(bits)
            {
                *op = S::MulF64;
                *srcs = vec![x.clone(), Operand::Imm(Imm::F64(inv_bits))];
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Canonical GVN expression key for pure scalar instructions and read-only `.param` loads.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum GvnKey {
    Scalar {
        op: ScalarOp,
        ty: PtxType,
        srcs: Vec<GvnOp>,
    },
    ParamLoad {
        ty: PtxType,
        lanes: usize,
        sym: String,
        offset: i64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum GvnOp {
    Reg(RegId),
    Special(crate::codegen::inst::SpecialReg),
    Imm(u64),
    Symbol(String),
}

impl GvnOp {
    fn from_operand(o: &Operand<RegId>) -> Self {
        match o {
            Operand::Reg(r) => Self::Reg(*r),
            Operand::Special(s) => Self::Special(*s),
            Operand::Imm(i) => Self::Imm(i.bits()),
            Operand::Symbol(s) => Self::Symbol(s.clone()),
        }
    }
}

/// Dominator-tree GVN (scoped across dominated blocks in the same `setmaxnreg` segment) plus
/// intra-block LVN for multi-def expressions.
pub fn dominator_gvn(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;
    let mut global_table: HashMap<GvnKey, (RegId, RegBudgetSeg, BlockId)> = HashMap::new();
    let mut undo_stack: Vec<Vec<(GvnKey, Option<(RegId, RegBudgetSeg, BlockId)>)>> = Vec::new();

    enum Frame {
        Enter(BlockId),
        Exit,
    }

    if func.blocks.is_empty() {
        return false;
    }
    let mut stack = vec![Frame::Enter(0)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Exit => {
                if let Some(undo) = undo_stack.pop() {
                    for (k, prev) in undo.into_iter().rev() {
                        match prev {
                            Some(v) => {
                                global_table.insert(k, v);
                            }
                            None => {
                                global_table.remove(&k);
                            }
                        }
                    }
                }
            }
            Frame::Enter(bid) => {
                let seg = cfg.segments[bid as usize];
                let mut undo = Vec::new();
                let mut local_table: HashMap<GvnKey, RegId> = HashMap::new();
                let mut local_deps: HashMap<RegId, Vec<GvnKey>> = HashMap::new();
                let mut seen_setmaxnreg = false;
                let len = func.blocks[bid as usize].insts.len();

                for idx in 0..len {
                    if matches!(func.blocks[bid as usize].insts[idx].inst, PtxInst::SetMaxNReg { .. }) {
                        seen_setmaxnreg = true;
                        local_table.clear();
                        local_deps.clear();
                        continue;
                    }
                    let pinned = func.blocks[bid as usize].insts[idx].pinned_stmt;
                    let guarded = func.blocks[bid as usize].insts[idx].guard.is_some();

                    let key_info = if !pinned && !guarded {
                        gvn_key_of(&func.blocks[bid as usize].insts[idx].inst, &func.regs).map(|(k, dst)| {
                            let all_sd = all_key_regs_single_def(&k, &du, bid, idx, cfg);
                            (k, dst, all_sd)
                        })
                    } else {
                        None
                    };

                    let mut replaced = false;
                    if let Some((ref key, dst, all_sd)) = key_info {
                        let dty = func.regs[dst as usize].ty;
                        let mut hit = None;
                        if all_sd
                            && !seen_setmaxnreg
                            && let Some(&(prev_r, prev_seg, prev_b)) = global_table.get(key)
                            && prev_seg == seg
                            && cfg.path_free_of_setmaxnreg(func, prev_b, bid)
                            && func.regs[prev_r as usize].ty == dty
                            && prev_r != dst
                        {
                            hit = Some(prev_r);
                        }
                        if hit.is_none()
                            && let Some(&prev_r) = local_table.get(key)
                            && func.regs[prev_r as usize].ty == dty
                            && prev_r != dst
                        {
                            hit = Some(prev_r);
                        }
                        if let Some(prev_r) = hit
                            && !func.regs[dst as usize].pinned
                            && let Some(mov_op) = mov_op_for(dty)
                        {
                            func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                                op: mov_op,
                                dst,
                                srcs: vec![Operand::Reg(prev_r)],
                            };
                            changed = true;
                            replaced = true;
                        }
                    }

                    // Invalidate stale local entries for modified registers BEFORE inserting the new entry.
                    let defs = defs_of(&func.blocks[bid as usize].insts[idx].inst);
                    for &d in &defs {
                        if let Some(keys) = local_deps.remove(&d) {
                            for k in keys {
                                local_table.remove(&k);
                            }
                        }
                    }

                    if !replaced
                        && let Some((key, dst, all_sd)) = key_info
                    {
                        if all_sd
                            && !seen_setmaxnreg
                            && du.single_def[dst as usize] == Some((bid, idx))
                            && !func.regs[dst as usize].is_mma_acc
                            && !func.regs[dst as usize].is_tma_map
                        {
                            let prev = global_table.insert(key.clone(), (dst, seg, bid));
                            undo.push((key.clone(), prev));
                        }
                        let uses = crate::codegen::opt::ir::uses_of(&func.blocks[bid as usize].insts[idx]);
                        if !uses.contains(&dst) {
                            for &u in &uses {
                                local_deps.entry(u).or_default().push(key.clone());
                            }
                            local_deps.entry(dst).or_default().push(key.clone());
                            local_table.insert(key, dst);
                        }
                    }
                }

                undo_stack.push(undo);
                stack.push(Frame::Exit);
                for &child in cfg.dom_children[bid as usize].iter().rev() {
                    stack.push(Frame::Enter(child));
                }
            }
        }
    }
    changed
}

fn gvn_key_of(
    inst: &PtxInst<RegId>,
    regs: &[crate::codegen::opt::ir::RegInfo],
) -> Option<(GvnKey, RegId)> {
    match inst {
        PtxInst::Scalar { op, dst, srcs } => {
            if is_mov_op(*op) && srcs.len() == 1 && matches!(srcs[0], Operand::Reg(_) | Operand::Imm(_)) {
                return None;
            }
            if matches!(op, ScalarOp::CvtaParamU64) && regs[*dst as usize].is_tma_map {
                return None;
            }
            let mut g_srcs: Vec<GvnOp> = srcs.iter().map(GvnOp::from_operand).collect();
            if is_commutative_binary(*op) && g_srcs.len() == 2 && op_ord(&g_srcs[1]) < op_ord(&g_srcs[0]) {
                g_srcs.swap(0, 1);
            }
            let dty = regs[*dst as usize].ty;
            Some((GvnKey::Scalar { op: *op, ty: dty, srcs: g_srcs }, *dst))
        }
        PtxInst::Load { space: Space::Param, ty, dst, addr } if dst.len() == 1 => {
            if let Operand::Symbol(sym) = &addr.base {
                Some((
                    GvnKey::ParamLoad { ty: *ty, lanes: 1, sym: sym.clone(), offset: addr.offset },
                    dst[0],
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn op_ord(o: &GvnOp) -> (u8, u64) {
    match o {
        GvnOp::Reg(r) => (0, u64::from(*r)),
        GvnOp::Special(s) => (1, *s as u64),
        GvnOp::Symbol(_) => (2, 0),
        GvnOp::Imm(v) => (3, *v),
    }
}

fn all_key_regs_single_def(
    key: &GvnKey,
    du: &DefUse,
    bid: BlockId,
    idx: usize,
    cfg: &CfgInfo,
) -> bool {
    let GvnKey::Scalar { srcs, .. } = key else { return true };
    srcs.iter().all(|o| match o {
        GvnOp::Reg(r) => du.single_def[*r as usize].is_some_and(|(db, di)| {
            (db == bid && di < idx) || (db != bid && cfg.dominates(db, bid))
        }),
        _ => true,
    })
}

/// Harvested from `ftlc/emit/emit_plans.cpp` (`plan_booleans` + `flip_twins`):
/// 1. Eliminates `.pred -> .u32/.b32 -> .pred` `selp`/`setp` round trips.
/// 2. Folds `not.pred` into guard polarity (`@q -> @!p`) and `selp` operand swaps (`selp a, b, q -> selp b, a, p`).
/// 3. Unifies duplicate signed/unsigned comparisons (`flip_twins`) when operands are known non-negative
///    so GVN collapses twin comparisons into one predicate.
pub fn plan_booleans_and_flip_twins(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let kb = KnownBits::compute(func, cfg, &du);
    let vr = ValueRanges::new(func, cfg, &du, &kb);
    let mut changed = false;

    // 1. Collect single-def boolean materializations: `r = selp.{u32,b32} (1, 0, p)` or `(0, 1, p)`
    //    and single-def predicate inversions: `q = not.pred p`.
    let mut bool_of_reg: HashMap<RegId, (RegId, bool, BlockId, usize)> = HashMap::new(); // r -> (p, inverted, def_b, def_i)
    let mut not_of_pred: HashMap<RegId, (RegId, BlockId, usize)> = HashMap::new(); // q -> (p, def_b, def_i)

    for &bid in &cfg.rpo {
        for (idx, s) in func.blocks[bid as usize].insts.iter().enumerate() {
            if s.guard.is_some() || s.pinned_stmt {
                continue;
            }
            let PtxInst::Scalar { op, dst, srcs } = &s.inst else { continue };
            if du.single_def[*dst as usize] != Some((bid, idx)) {
                continue;
            }
            match (*op, srcs.as_slice()) {
                (
                    ScalarOp::SelpU32 | ScalarOp::SelpB32,
                    [Operand::Imm(a), Operand::Imm(b), Operand::Reg(p)],
                ) => {
                    let (va, vb) = (a.bits() as u32, b.bits() as u32);
                    if va == 1 && vb == 0 {
                        bool_of_reg.insert(*dst, (*p, false, bid, idx));
                    } else if va == 0 && vb == 1 {
                        bool_of_reg.insert(*dst, (*p, true, bid, idx));
                    }
                }
                (ScalarOp::NotPred, [Operand::Reg(p)]) => {
                    not_of_pred.insert(*dst, (*p, bid, idx));
                }
                _ => {}
            }
        }
    }

    // 2. Rewrite `setp.{eq,ne}.{u32,s32}` testing a materialized boolean back directly to `mov.pred` / `not.pred`,
    //    fold `not.pred` into guards / `selp`, and unify signed/unsigned twin compares (`flip_twins`).
    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        for idx in 0..len {
            if func.blocks[bid as usize].insts[idx].pinned_stmt {
                continue;
            }

            // A. Fold `not.pred` into instruction guard polarity.
            if let Some(g) = func.blocks[bid as usize].insts[idx].guard.clone()
                && let Some(&(orig_p, pb, pi)) = not_of_pred.get(&g.pred)
                && du.value_reaches(func, cfg, orig_p, pb, pi, bid, idx)
                && cfg.same_budget_segment(pb, bid)
            {
                func.blocks[bid as usize].insts[idx].guard =
                    Some(Guard { pred: orig_p, negated: !g.negated });
                changed = true;
            }

            // B. Fold `not.pred` inside `selp` (swap arms) and double `not.pred` (`not(not(p)) -> mov p`).
            let inst_clone = func.blocks[bid as usize].insts[idx].inst.clone();
            match inst_clone {
                PtxInst::Scalar {
                    op:
                        op @ (ScalarOp::SelpB32
                        | ScalarOp::SelpB64
                        | ScalarOp::SelpF32
                        | ScalarOp::SelpU16
                        | ScalarOp::SelpU32),
                    dst,
                    srcs,
                } => {
                    if let Operand::Reg(pr) = srcs[2]
                        && let Some(&(orig_p, pb, pi)) = not_of_pred.get(&pr)
                        && du.value_reaches(func, cfg, orig_p, pb, pi, bid, idx)
                        && cfg.same_budget_segment(pb, bid)
                    {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op,
                            dst,
                            srcs: vec![srcs[1].clone(), srcs[0].clone(), Operand::Reg(orig_p)],
                        };
                        changed = true;
                        continue;
                    }
                }
                PtxInst::Scalar { op: ScalarOp::NotPred, dst, srcs } => {
                    if let [Operand::Reg(pr)] = srcs.as_slice()
                        && let Some(&(orig_p, pb, pi)) = not_of_pred.get(pr)
                        && du.value_reaches(func, cfg, orig_p, pb, pi, bid, idx)
                        && cfg.same_budget_segment(pb, bid)
                    {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: ScalarOp::MovPred,
                            dst,
                            srcs: vec![Operand::Reg(orig_p)],
                        };
                        changed = true;
                        continue;
                    }
                }
                PtxInst::Scalar {
                    op: op @ (ScalarOp::SetpEqU32 | ScalarOp::SetpEqS32 | ScalarOp::SetpNeU32),
                    dst,
                    srcs,
                } => {
                    // Check `setp.{eq,ne} dst, r, {0, 1}` where `r = selp (1, 0, p)` or `(0, 1, p)`.
                    let pair = match srcs.as_slice() {
                        [Operand::Reg(r), Operand::Imm(k)] | [Operand::Imm(k), Operand::Reg(r)] => {
                            Some((*r, k.bits() as u32))
                        }
                        _ => None,
                    };
                    if let Some((r, k)) = pair
                        && (k == 0 || k == 1)
                        && let Some(&(orig_p, inv, pb, pi)) = bool_of_reg.get(&r)
                        && du.value_reaches(func, cfg, orig_p, pb, pi, bid, idx)
                        && cfg.same_budget_segment(pb, bid)
                    {
                        let want_true = (op == ScalarOp::SetpNeU32) == (k == 0);
                        let final_inv = inv ^ !want_true;
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar {
                            op: if final_inv { ScalarOp::NotPred } else { ScalarOp::MovPred },
                            dst,
                            srcs: vec![Operand::Reg(orig_p)],
                        };
                        changed = true;
                        continue;
                    }
                }
                PtxInst::Scalar { op, dst, srcs } => {
                    // `flip_twins`: canonicalize signed comparisons of provably non-negative 32-bit
                    // values to unsigned so duplicate signed/unsigned tests share one `setp` via GVN!
                    if let Some((cmp, ty)) = op.typing().int_order()
                        && ty.bits == 32
                        && matches!(ty.basic, Basic::Signed)
                        && !matches!(cmp, Comparison::Eq | Comparison::Ne)
                        && vr.is_nonneg_i32(&srcs[0], bid)
                        && vr.is_nonneg_i32(&srcs[1], bid)
                        && let Some(u_op) = int_setp_op(cmp, false, false)
                    {
                        func.blocks[bid as usize].insts[idx].inst = PtxInst::Scalar { op: u_op, dst, srcs };
                        changed = true;
                        continue;
                    }
                }
                _ => {}
            }
        }
    }

    changed
}

/// Exact backward liveness-based dead code elimination (runs to fixed point across the CFG).
pub fn eliminate_dead_code(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let mut any_changed = false;
    for _round in 0..8 {
        let live = Liveness::compute(func, cfg);
        let mut changed = false;

        for b in &mut func.blocks {
            if !cfg.is_reachable(b.id) {
                continue;
            }
            let mut cur_live = live.live_out[b.id as usize].clone();
            let mut keep = vec![true; b.insts.len()];

            for i in (0..b.insts.len()).rev() {
                let s = &b.insts[i];
                let pure_removable = !s.pinned_stmt
                    && (is_pure_inst(&s.inst)
                        || matches!(
                            s.inst,
                            PtxInst::Load { space: Space::Param, .. }
                                | PtxInst::MapaCluster { .. }
                        ));

                let mut any_live_def = false;
                let mut has_update = false;
                visit_defs(&s.inst, &mut |r, is_upd| {
                    has_update |= is_upd;
                    if cur_live.get(r as usize) {
                        any_live_def = true;
                    }
                });

                if pure_removable && !has_update && !any_live_def {
                    keep[i] = false;
                    changed = true;
                    continue;
                }

                // Update `cur_live` backwards across surviving instruction.
                if s.guard.is_none() {
                    visit_defs(&s.inst, &mut |r, is_upd| {
                        if !is_upd {
                            cur_live.clear(r as usize);
                        }
                    });
                }
                visit_uses(s, &mut |r| {
                    cur_live.set(r as usize);
                });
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

        any_changed |= changed;
        if !changed {
            break;
        }
    }
    any_changed
}
