//! Liveness follows uses backwards until a definite write. Each (block,
//! register) pair enters the worklist once, including around back edges.

use std::collections::{HashMap, HashSet};

use super::cfg::{Block, Function};
use super::ir::{Id, Op};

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
            if s.pure() && s.writes.iter().all(|r| !live.contains(r)) {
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
