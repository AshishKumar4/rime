//! Liveness follows uses backwards until a definite write. Each (block,
//! register) pair enters the worklist once, including around back edges.

use std::collections::{HashMap, HashSet};

use super::cfg::{Block, Function};
use super::ir::{Arg, Id, Inst, Op};
use crate::codegen::inst::Space;

/// Address bounds depend on identities beyond the last machine use. In
/// particular, AbsState::invalidate detaches an index from a predicate if
/// its name is reused between the comparison and a guarded reduction.
/// Keep the backward slice of addresses and their controlling predicates,
/// including through joins, in the vocabulary of the affine verifier.
pub(super) fn retain_bounds(code: &mut Function) {
    let mut inputs = vec![Vec::new(); code.regs.ty.len()];
    let mut pending = Vec::new();
    for s in code.blocks.iter().flat_map(|block| &block.ops) {
        if s.pure() {
            for &dst in &s.writes {
                inputs[dst].extend(s.reads.iter().copied());
            }
        }
        let addr = match &s.inst {
            Inst::CpAsync { src: addr, .. } | Inst::BulkLoad { src: addr, .. }
            | Inst::Load { space: Space::Global | Space::Cached(_), addr, .. }
            | Inst::Store { space: Space::Global | Space::Cached(_), addr, .. }
            | Inst::RedGlobal { addr, .. }
            | Inst::AtomGlobalCas { addr, .. }
            | Inst::AtomGlobalAddU32 { addr, .. }
            | Inst::LoadAcquireU32 { addr, .. }
            | Inst::StoreReleaseU32 { addr, .. } => Some(addr),
            Inst::Bra { .. } | Inst::Ret => None,
            _ => continue,
        };
        if let Some(Arg::Reg(base)) = addr.map(|a| &a.base) {
            pending.push(*base);
        }
        if let Some(g) = &s.guard {
            pending.push(g.pred);
        }
    }
    while let Some(r) = pending.pop() {
        code.regs.fixed.insert(r);
        pending.append(&mut inputs[r]);
    }
}

pub(super) fn live_out(blocks: &[Block]) -> Vec<HashSet<Id>> {
    let mut kill = vec![HashSet::<Id>::new(); blocks.len()];
    let mut pending = Vec::new();
    for (b, block) in blocks.iter().enumerate() {
        let mut exposed = HashSet::new();
        for op in &block.ops {
            for &r in &op.reads {
                if !kill[b].contains(&r) && exposed.insert(r) {
                    pending.push((b, r));
                }
            }
            if op.guard.is_none() {
                kill[b].extend(op.writes.iter().copied());
            }
        }
        // A generated live-in has already been enqueued, even if live-out
        // eventually grows to include that same register.
        kill[b].extend(exposed);
    }
    let mut out = vec![HashSet::new(); blocks.len()];
    while let Some((b, r)) = pending.pop() {
        for &p in &blocks[b].pred {
            if out[p].insert(r) && !kill[p].contains(&r) {
                pending.push((p, r));
            }
        }
    }
    out
}

pub(super) fn remove_dead(code: &mut Function) {
    let out = live_out(&code.blocks);
    for (block, mut live) in code.blocks.iter_mut().zip(out) {
        if block.locked {
            continue;
        }
        block.ops.reverse();
        block.ops.retain(|s| {
            if s.copy(&code.regs).is_some_and(|(dst, src)| dst == src)
                || (s.pure() && s.writes.iter().all(|r| !live.contains(r)))
            {
                return false;
            }
            if s.guard.is_none() {
                for r in &s.writes {
                    live.remove(r);
                }
            }
            live.extend(&s.reads);
            true
        });
        block.ops.reverse();
    }
}

/// A register at one definition, including the implicit block argument at 0.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Value(pub Id, pub usize);

#[derive(Default)]
pub(super) struct Values {
    last: HashMap<Id, usize>,
    pub ops: Vec<Op>,
}

impl Values {
    pub fn get(&self, r: Id) -> Value {
        Value(r, self.last.get(&r).copied().unwrap_or(0))
    }

    pub fn current(&self, v: Value) -> bool {
        self.get(v.0) == v
    }

    /// Every write, including a predicated write or update, starts a new
    /// version. Only an unconditional definition justifies substitution.
    pub fn push(&mut self, op: Op) {
        for &r in &op.writes {
            self.last.insert(r, self.ops.len() + 1);
        }
        self.ops.push(op);
    }

    /// An expression is available for *re-evaluation* only while all of
    /// its original inputs are still in their registers. In particular
    /// `x = x + 1` never establishes that x now means `x + 1`.
    pub fn source(&self, r: Id) -> Option<&Op> {
        let &at = self.last.get(&r)?;
        let s = &self.ops[at - 1];
        (s.guard.is_none() && s.reads.iter().all(|&src| self.get(src).1 < at)).then_some(s)
    }
}
