//! Share virtual registers by linear scan. Non-overlapping local lifetimes
//! can use the same name even when there is no explicit copy between them.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use super::analysis::live_out;
use super::cfg::Function;
use super::ir::{Arg, Id, Inst, Op, Registers};
use crate::codegen::inst::{Access, ScalarOp};
use crate::codegen::ir::PtxType;

/// Includes loop carried values: a final copy out of a dying temporary can
/// write the loop register directly, even if it is read by the computation.
fn share_outputs(ops: &mut Vec<Op>, regs: &Registers, last: &HashMap<Id, usize>) {
    let mut out: Vec<Op> = Vec::with_capacity(ops.len());
    for (i, s) in ops.drain(..).enumerate() {
        // ld.u16 may write a widened register. If all that survives
        // is its low half, let the load define the half-register directly.
        let transfer = match &s.inst {
            Inst::Scalar { op: ScalarOp::CvtU16U32, dst, srcs }
                if s.guard.is_none() && matches!(regs.ty[*dst], PtxType::B16 | PtxType::U16) =>
            {
                match srcs.as_slice() {
                    [Arg::Reg(src)] => Some((*dst, *src, true)),
                    _ => None,
                }
            }
            _ => s.copy(regs).map(|(dst, src)| (dst, src, false)),
        };
        if let Some((dst, src, half)) = transfer
            && (half || !regs.fixed.contains(&dst))
            && last.get(&src) == Some(&i)
            && let Some(prev) = out.last_mut()
            && prev.guard.is_none() && prev.writes == [src]
            && match prev.inst {
                Inst::Scalar { .. } => !half,
                Inst::Load { ty, .. } => if half { ty == PtxType::U16 } else { regs.ty[dst] == ty },
                _ => false,
            }
        {
            *prev = Op::map(None, &prev.inst, |access, &r| if access == Access::Def { dst } else { r });
            continue;
        }
        out.push(s);
    }
    *ops = out;
}

#[derive(Default)]
struct Pool {
    active: BinaryHeap<Reverse<(usize, Id)>>,
    available: BinaryHeap<Reverse<Id>>,
}

pub(super) fn allocate(code: &mut Function) {
    let regs = &code.regs;
    let mut home = vec![None; regs.ty.len()];
    for (b, block) in code.blocks.iter().enumerate() {
        for s in &block.ops {
            for &r in s.reads.iter().chain(&s.writes) {
                let owner = home[r].get_or_insert(b);
                if *owner != b {
                    *owner = code.blocks.len();
                }
            }
        }
    }
    let out = live_out(&code.blocks);
    for (b, (block, live)) in code.blocks.iter_mut().zip(out).enumerate() {
        if block.locked {
            continue;
        }
        let local = |r: Id| home[r] == Some(b) && !live.contains(&r) && !regs.fixed.contains(&r);
        let mut last = HashMap::new();
        for (i, s) in block.ops.iter().enumerate() {
            for &r in s.reads.iter().chain(&s.writes) {
                if local(r) {
                    last.insert(r, i);
                }
            }
        }
        share_outputs(&mut block.ops, regs, &last);
        let mut ranges = HashMap::new();
        let mut order = Vec::new();
        for (i, s) in block.ops.iter().enumerate() {
            for &r in s.reads.iter().chain(&s.writes) {
                if local(r) && !regs.named.contains(&r) && ranges.insert(r, i).is_none() {
                    order.push((i, r));
                }
            }
        }
        let mut pools = HashMap::<PtxType, Pool>::new();
        let mut rename = HashMap::new();
        for (first, r) in order {
            let pool = pools.entry(regs.ty[r]).or_default();
            while let Some(&Reverse((end, name))) = pool.active.peek() && end < first {
                pool.active.pop();
                pool.available.push(Reverse(name));
            }
            let name = pool.available.pop().map_or(r, |Reverse(id)| id);
            if name != r {
                rename.insert(r, name);
            }
            pool.active.push(Reverse((ranges[&r], name)));
        }
        for s in &mut block.ops {
            if s.reads.iter().chain(&s.writes).any(|r| rename.contains_key(r)) {
                *s = Op::map(s.guard.as_ref(), &s.inst, |_, r| *rename.get(r).unwrap_or(r));
            }
        }
    }
}
