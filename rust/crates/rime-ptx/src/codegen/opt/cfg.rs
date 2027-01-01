//! The CFG is immutable after lifting. Even a conditional return has a
//! fallthrough edge. Register-budget changes occupy their own opaque block.

use std::collections::{HashMap, HashSet};

use super::ir::{Id, Inst, Op, Registers};
use crate::codegen::inst::{Guard, PtxBody, PtxStmt, Tcgen05A, WgmmaA};
use crate::codegen::ir::PtxKernel;
use crate::codegen::sync_check::{OwnedArrival, Ring, WsRole};

#[derive(Default)]
pub(super) struct Block {
    pub label: Option<String>,
    pub ops: Vec<Op>,
    pub pred: Vec<usize>,
    pub succ: Vec<usize>,
    pub locked: bool,
}

impl Block {
    pub fn before_branch(&self) -> usize {
        self.ops.len() - usize::from(self.ops.last().is_some_and(Op::control))
    }
}

pub(super) struct Function {
    pub blocks: Vec<Block>,
    pub regs: Registers,
    pub has_rings: bool,
}

impl Function {
    pub fn lift(kernel: &PtxKernel) -> Result<Self, String> {
        let mut regs = Registers::new(&kernel.reg_decls);
        let mut blocks = vec![Block::default()];
        let mut labels = HashMap::new();
        for stmt in kernel.body.stmts()? {
            let last = blocks.last_mut().unwrap();
            match stmt {
                PtxStmt::Label(name) => {
                    if last.label.is_some() || !last.ops.is_empty() {
                        blocks.push(Block::default());
                    }
                    labels.insert(name.as_str(), blocks.len() - 1);
                    blocks.last_mut().unwrap().label = Some(name.clone());
                }
                PtxStmt::Op { guard, inst } => {
                    let op = Op::map(guard.as_ref(), inst, |_, r| regs.index[r.as_str()]);
                    let boundary = matches!(op.inst, Inst::SetMaxNReg { .. } | Inst::NoUnroll);
                    if boundary && !last.ops.is_empty() {
                        blocks.push(Block::default());
                    }
                    let block = blocks.last_mut().unwrap();
                    block.locked = boundary;
                    let end = boundary || op.control();
                    block.ops.push(op);
                    if end {
                        blocks.push(Block::default());
                    }
                }
            }
        }
        let mut back = HashMap::new();
        for i in 0..blocks.len() {
            let last = blocks[i].ops.last();
            let branch = last.and_then(|op| match &op.inst {
                Inst::Bra { target } => Some(labels[target.as_str()]),
                _ => None,
            });
            let falls = !last.is_some_and(|s| s.control() && s.guard.is_none());
            if let Some(j) = branch {
                blocks[i].succ.push(j);
                blocks[j].pred.push(i);
                if j <= i {
                    back.insert(j, i);
                }
            }
            if falls && i + 1 < blocks.len() && branch != Some(i + 1) {
                blocks[i].succ.push(i + 1);
                blocks[i + 1].pred.push(i);
            }
        }
        // check_transactions matches the entry initialization immediately
        // before this loop label and the complete producer through its latch.
        for ring in kernel.body.rings() {
            let Ring::WarpSpecialized(side) = ring else { continue };
            let header = match &side.role {
                WsRole::Producer { k_loop, arrival: OwnedArrival::Transactions(_), .. }
                | WsRole::Fetch { k_loop, beside: Some(_), .. } => labels[k_loop.as_str()],
                _ => continue,
            };
            for block in &mut blocks[header.saturating_sub(1)..=back[&header]] {
                block.locked = true;
            }
        }
        for b in &blocks {
            for s in &b.ops {
                if b.locked || s.inst.is_collective() || s.inst.is_protocol() {
                    regs.fixed.extend(s.reads.iter().chain(&s.writes).copied());
                }
                // Keep vector groups distinct, including repeated constants.
                if s.writes.len() > 1 {
                    regs.fixed.extend(&s.writes);
                }
                match &s.inst {
                    Inst::WgmmaMma { a, b, .. } => {
                        regs.descriptors.insert(*b);
                        if let WgmmaA::Desc(r) = a {
                            regs.descriptors.insert(*r);
                        }
                    }
                    Inst::Tcgen05Mma { a, b, .. } => {
                        regs.descriptors.insert(*b);
                        if let Tcgen05A::Desc(r) = a {
                            regs.descriptors.insert(*r);
                        }
                    }
                    Inst::Store { src, .. } if src.len() > 1 => regs.fixed.extend(&s.reads),
                    Inst::AtomGlobalCas { .. } | Inst::RedGlobal { .. } => regs.fixed.extend(&s.reads),
                    Inst::Pack { srcs, .. } => regs.fixed.extend(srcs),
                    _ => {}
                }
            }
        }
        Ok(Self { blocks, regs, has_rings: !kernel.body.rings().is_empty() })
    }

    pub fn lower(self, kernel: &mut PtxKernel) {
        let mut used = vec![false; self.regs.ty.len()];
        let mut statements = Vec::new();
        for block in self.blocks {
            if let Some(name) = block.label {
                statements.push(PtxStmt::Label(name));
            }
            for op in block.ops {
                let mut name = |r: Id| {
                    used[r] = true;
                    self.regs.names[r].clone()
                };
                let guard = op.guard.map(|g| Guard { pred: name(g.pred), negated: g.negated });
                let inst = op.inst.map_regs(&mut |_, &r| name(r));
                statements.push(PtxStmt::Op { guard, inst });
            }
        }
        self.regs.compact(&mut kernel.reg_decls, &used);
        let mut body = PtxBody::from(statements).with_rings(kernel.body.rings());
        body.samples = std::mem::take(&mut kernel.body.samples);
        kernel.body = body;
    }
}

/// Maximal single-entry cyclic components. A loop with secondary entries or
/// multiple latches has no unique place to maintain an induction variable.
pub(super) struct Loop {
    pub entry: usize,
    pub header: usize,
    pub latch: usize,
    pub body: Vec<usize>,
}

pub(super) fn loops(blocks: &[Block]) -> Vec<Loop> {
    let mut seen = HashSet::new();
    let mut post = Vec::new();
    let mut stack = vec![(0, false)];
    while let Some((b, exit)) = stack.pop() {
        if exit {
            post.push(b);
        } else if seen.insert(b) {
            stack.push((b, true));
            stack.extend(blocks[b].succ.iter().map(|&s| (s, false)));
        }
    }
    let mut result = Vec::new();
    for header in post.into_iter().rev() {
        if !seen.remove(&header) {
            continue;
        }
        let mut body = Vec::new();
        let mut pending = vec![header];
        while let Some(b) = pending.pop() {
            body.push(b);
            pending.extend(blocks[b].pred.iter().copied().filter(|p| seen.remove(p)));
        }
        if header == 0 || (body.len() == 1 && !blocks[header].succ.contains(&header)) {
            continue;
        }
        let members: HashSet<_> = body.iter().copied().collect();
        if body.iter().any(|&b| blocks[b].locked || (b != header && blocks[b].pred.iter().any(|p| !members.contains(p)))) {
            continue;
        }
        let (inside, outside): (Vec<_>, Vec<_>) = blocks[header].pred.iter().copied().partition(|b| members.contains(b));
        if let ([entry], [latch]) = (outside.as_slice(), inside.as_slice())
            && !blocks[*entry].locked && blocks[*entry].succ == [header]
        {
            result.push(Loop { entry: *entry, header, latch: *latch, body });
        }
    }
    result
}
