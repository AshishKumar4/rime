//! Reconvergence, branch-chain scheduling (`test_ahead`), and operand-group hygiene
//! (`#![forbid(unsafe_code)]`).
//!
//! Adapted from MIT-licensed `rysana-os/ftlc` (Copyright (c) 2026 Rysana, Inc.,
//! `src/cuda/ptx/convergence/{convergence,operand_groups}.cpp` and
//! `src/cuda/ptx/branches/selects.cpp`), operating strictly on typed `PtxInst` IR across all
//! NVIDIA architectures (`sm_80`..`sm_120a`) while preserving `setmaxnreg` segments and `NoUnroll`.

use crate::codegen::inst::{Operand, PtxInst, ScalarOp};
use crate::codegen::opt::analysis::DefUse;
use crate::codegen::opt::cfg::{CfgInfo, cleanup_cfg};
use crate::codegen::opt::ir::{BlockId, OptFunc, OptInst, RegId, defs_of, is_pure_inst, uses_of};

/// Runs convergence-friendly branch scheduling (`test_ahead`), operand-group adjacency hygiene,
/// and structural meeting cleanup (`cleanup_cfg`).
pub fn optimize_convergence(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    changed |= test_ahead(func, cfg);
    changed |= group_vector_producers(func, cfg);
    if cleanup_cfg(func) {
        changed = true;
    }
    changed
}

/// Harvested from `ftlc/branches/selects.cpp` (`test_ahead`):
/// When a single-predecessor block `B` contains ONLY `setp.{eq,ne} p2, x, imm2` followed by
/// `@?p2 bra L2`, and its predecessor `P` tests the SAME register `x` with `setp.{eq,ne}` right
/// before branching, hoists `B`'s `setp` ahead of `P`'s branch so `ptxas` schedules switch-chain
/// equality checks back-to-back without branch-latency stalls!
pub fn test_ahead(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    for bid in 0..func.blocks.len() {
        let b = &func.blocks[bid];
        if b.preds.len() != 1
            || b.insts.len() != 2
            || b.has_setmaxnreg()
            || b.has_nounroll()
            || b.insts[0].pinned_stmt
            || b.insts[1].pinned_stmt
        {
            continue;
        }
        let pred_id = b.preds[0];
        if pred_id == bid as BlockId
            || !cfg.same_budget_segment(pred_id, bid as BlockId)
            || func.blocks[pred_id as usize].has_setmaxnreg()
            || func.blocks[pred_id as usize].has_nounroll()
        {
            continue;
        }

        // Check `B`'s 2 instructions: pure equality `setp` + guarded `bra`.
        let (b_cmp_reg, b_pred) = match (&b.insts[0], &b.insts[1]) {
            (
                OptInst {
                    guard: None,
                    inst:
                        PtxInst::Scalar {
                            op:
                                ScalarOp::SetpEqU32
                                | ScalarOp::SetpEqS32
                                | ScalarOp::SetpNeU32
                                | ScalarOp::SetpEqU64
                                | ScalarOp::SetpNeU64,
                            dst,
                            srcs,
                        },
                    ..
                },
                OptInst { guard: Some(g), inst: PtxInst::Bra { .. }, .. },
            ) if g.pred == *dst && du.single_def[*dst as usize] == Some((bid as BlockId, 0)) => {
                match srcs.as_slice() {
                    [Operand::Reg(x), Operand::Imm(_)] => (*x, *dst),
                    _ => continue,
                }
            }
            _ => continue,
        };

        // Check `P` ends with a guarded branch whose predicate compares the SAME `b_cmp_reg`.
        let p_block = &func.blocks[pred_id as usize];
        let Some(OptInst { guard: Some(pg), inst: PtxInst::Bra { .. }, pinned_stmt: false }) =
            p_block.insts.last()
        else {
            continue;
        };
        if pg.pred == b_pred {
            continue;
        }
        let Some((pb, pi)) = du.single_def[pg.pred as usize] else { continue };
        if pb != pred_id {
            continue;
        }
        let same_tested_var = matches!(
            &p_block.insts[pi].inst,
            PtxInst::Scalar {
                op: ScalarOp::SetpEqU32
                    | ScalarOp::SetpEqS32
                    | ScalarOp::SetpNeU32
                    | ScalarOp::SetpEqU64
                    | ScalarOp::SetpNeU64,
                srcs,
                ..
            } if matches!(srcs.as_slice(), [Operand::Reg(px), Operand::Imm(_)] if *px == b_cmp_reg)
        );
        if !same_tested_var {
            continue;
        }
        // Only hoist if `b_pred` is NOT used anywhere outside `B` (so hoisting cannot clobber another path).
        if !du.uses[b_pred as usize].iter().all(|&(ub, _)| ub == bid as BlockId) {
            continue;
        }
        // Verify `b_cmp_reg` is not overwritten between `pi` and end of `P`.
        let redef_in_p = p_block.insts[(pi + 1)..]
            .iter()
            .any(|s| defs_of(&s.inst).contains(&b_cmp_reg));
        if redef_in_p {
            continue;
        }

        let hoisted = func.blocks[bid].insts.remove(0);
        let p_len = func.blocks[pred_id as usize].insts.len();
        func.blocks[pred_id as usize].insts.insert(p_len - 1, hoisted);
        changed = true;
    }

    changed
}

/// Keeps operand-group producers adjacent to tuple consumers (`Store` v2/v4, `Pack`, `StMatrix`,
/// `Tcgen05St`) when pure single-use lane computations are scattered inside the same basic block,
/// helping `ptxas` allocate contiguous aligned vector register groups without extra `MOV` shuffles!
fn group_vector_producers(func: &mut OptFunc, cfg: &CfgInfo) -> bool {
    let du = DefUse::compute(func);
    let mut changed = false;

    for &bid in &cfg.rpo {
        let len = func.blocks[bid as usize].insts.len();
        if len < 6 {
            continue;
        }
        // Scan for multi-lane consumers (`Store` v2/v4, `Pack`, `StMatrix`) whose single-use pure
        // lane definitions live in the same block with an intervening pure instruction we can safely
        // move past (only when all operands of the moved producer are untouched between def and use).
        let mut idx = 0usize;
        while idx < func.blocks[bid as usize].insts.len() {
            let group_regs: Vec<RegId> = match &func.blocks[bid as usize].insts[idx].inst {
                PtxInst::Store { src, .. } if src.len() >= 2 => src
                    .iter()
                    .filter_map(|o| match o {
                        Operand::Reg(r) => Some(*r),
                        _ => None,
                    })
                    .collect(),
                PtxInst::Pack { srcs, .. } if srcs.len() >= 2 => srcs.clone(),
                PtxInst::StMatrix { src, .. } if src.len() >= 2 => src.clone(),
                _ => {
                    idx += 1;
                    continue;
                }
            };
            if group_regs.len() < 2 {
                idx += 1;
                continue;
            }

            // Look for any lane def in `[idx.saturating_sub(12) .. idx)` that is single-use,
            // pure constant/move (`mov` of imm), and separated from `idx` by >= 2 other instructions
            // (so moving it right before the tuple consumer shrinks its live range and groups lanes).
            let mut moved = false;
            for &r in &group_regs {
                let Some((db, di)) = du.single_def[r as usize] else { continue };
                if db != bid || di + 3 > idx || di + 16 < idx || du.use_count(r) != 1 {
                    continue;
                }
                let def_s = &func.blocks[bid as usize].insts[di];
                if def_s.guard.is_some()
                    || def_s.pinned_stmt
                    || !is_pure_inst(&def_s.inst)
                    || !uses_of(def_s).is_empty()
                {
                    continue;
                }
                // Zero-use pure instruction (e.g., `mov.f32 r, 0f00000000` / `mov.u32 r, imm`):
                // safe to sink directly before `idx` if no `SetMaxNReg`/`NoUnroll` sits in between.
                let safe = (di + 1..idx).all(|k| {
                    !matches!(
                        func.blocks[bid as usize].insts[k].inst,
                        PtxInst::SetMaxNReg { .. } | PtxInst::NoUnroll
                    )
                });
                if safe {
                    let inst = func.blocks[bid as usize].insts.remove(di);
                    func.blocks[bid as usize].insts.insert(idx - 1, inst);
                    changed = true;
                    moved = true;
                    break;
                }
            }
            if !moved {
                idx += 1;
            }
        }
    }

    changed
}
