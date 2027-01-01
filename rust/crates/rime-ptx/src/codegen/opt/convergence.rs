//! Hoist the common prefix of two exclusive successors. This includes
//! identical constant initializers of MMA tuples, WGMMA accumulators and
//! tensor-memory addresses, as well as loads executed on both paths.

use super::cfg::Function;
use super::ir::{Arg, Inst, is_move};

pub(super) fn common_prefixes(code: &mut Function) {
    let blocks = &mut code.blocks;
    for b in 0..blocks.len() {
        let [a, c] = blocks[b].succ[..] else { continue };
        if blocks[b].locked || [a, c].iter().any(|&j| {
            j == b || j == 0 || blocks[j].locked || blocks[j].pred != [b]
        }) {
            continue;
        }
        let Some(g) = blocks[b].ops.last().and_then(|s| s.guard.as_ref()) else { continue };
        // Keep arithmetic in its original scheduling region. Pulling a
        // chain with live intermediate results through the branch makes
        // those intermediates live on both outgoing edges.
        let count = blocks[a].ops.iter().zip(&blocks[c].ops).take_while(|(x, y)| {
            x == y && x.guard.is_none() && !x.writes.contains(&g.pred)
                && match &x.inst {
                    Inst::Load { .. } => true,
                    Inst::Scalar { op, srcs, .. } => is_move(*op) && matches!(srcs.as_slice(), [Arg::Imm(_)]),
                    _ => false,
                }
        }).count();
        if count > 0 {
            let prefix: Vec<_> = blocks[a].ops.drain(..count).collect();
            blocks[c].ops.drain(..count);
            let at = blocks[b].before_branch();
            blocks[b].ops.splice(at..at, prefix);
        }
    }
}

/// Issue the next comparison of a switch in its predecessor. A private,
/// single-use predicate cannot clobber the value on the other branch.
pub(super) fn test_ahead(code: &mut Function) {
    let mut uses = vec![0usize; code.regs.ty.len()];
    let mut defs = vec![0usize; uses.len()];
    let blocks = &mut code.blocks;
    for op in blocks.iter().flat_map(|b| &b.ops) {
        for &r in &op.reads { uses[r] += 1; }
        for &r in &op.writes { defs[r] += 1; }
    }
    for i in 1..blocks.len() {
        let [parent] = blocks[i].pred[..] else { continue };
        if parent == i || blocks[parent].locked || blocks[i].locked || blocks[parent].succ.len() != 2 {
            continue;
        }
        let [test, branch] = blocks[i].ops.as_slice() else { continue };
        let Inst::Scalar { op, dst, .. } = &test.inst else { continue };
        if test.guard.is_some() || op.typing().int_order().is_none()
            || defs[*dst] != 1 || uses[*dst] != 1 || code.regs.fixed.contains(dst)
            || !matches!(branch.inst, Inst::Bra { .. }) || branch.guard.as_ref().is_none_or(|g| g.pred != *dst)
        {
            continue;
        }
        let pos = blocks[parent].before_branch();
        if pos > 0 && let Inst::Scalar { op: prev, .. } = blocks[parent].ops[pos - 1].inst
            && prev.typing().int_order().is_some() && blocks[parent].ops[pos - 1].reads == test.reads
        {
            let comparison = blocks[i].ops.remove(0);
            blocks[parent].ops.insert(pos, comparison);
        }
    }
}
