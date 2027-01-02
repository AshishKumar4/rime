//! Dense register names. Index uses and writes once, including both sides of
//! in-place updates. An instruction is immutable while any index refers to it.

use std::collections::{HashMap, HashSet};

use crate::codegen::inst::{Access, Guard, Operand, PtxInst, Reg, ScalarOp};
use crate::codegen::ir::{PtxRegDecl, PtxType};

pub(super) type Id = usize;
pub(super) type Inst = PtxInst<Id>;
pub(super) type Arg = Operand<Id>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Op {
    pub guard: Option<Guard<Id>>,
    pub inst: Inst,
    pub reads: Vec<Id>,
    pub writes: Vec<Id>,
}

impl Op {
    pub fn map<R>(guard: Option<&Guard<R>>, inst: &PtxInst<R>, mut reg: impl FnMut(Access, &R) -> Id) -> Self {
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        let mut record = |access, r: &R| {
            let id = reg(access, r);
            if access != Access::Def {
                reads.push(id);
            }
            if access != Access::Use {
                writes.push(id);
            }
            id
        };
        let guard = guard.map(|g| Guard { pred: record(Access::Use, &g.pred), negated: g.negated });
        let inst = inst.map_regs(&mut record);
        Self { guard, inst, reads, writes }
    }

    pub fn scalar(op: ScalarOp, dst: Id, srcs: Vec<Arg>) -> Self {
        let reads = srcs.iter().filter_map(|x| if let Arg::Reg(r) = x { Some(*r) } else { None }).collect();
        Self { guard: None, inst: Inst::Scalar { op, dst, srcs }, reads, writes: vec![dst] }
    }

    pub fn pure(&self) -> bool {
        matches!(self.inst, Inst::Scalar { .. } | Inst::Pack { .. } | Inst::Unpack { .. })
    }

    pub fn control(&self) -> bool {
        matches!(self.inst, Inst::Bra { .. } | Inst::Ret)
    }

    pub fn copy(&self, regs: &Registers) -> Option<(Id, Id)> {
        if self.guard.is_none()
            && let Inst::Scalar { op, dst, srcs } = &self.inst
            && is_move(*op)
            && let [Arg::Reg(src)] = srcs.as_slice()
            && regs.ty[*dst] == regs.ty[*src]
            && (regs.ty[*dst] == PtxType::Pred || regs.ty[*dst].bytes() * 8 == op.typing().result.bits)
        {
            return Some((*dst, *src));
        }
        None
    }
}

pub(super) fn is_move(op: ScalarOp) -> bool {
    use ScalarOp::*;
    matches!(op, MovB16 | MovB32 | MovB64 | MovF32 | MovPred | MovS32 | MovU16 | MovU32 | MovU64)
}

/// A bit identity can cross the integer/float class boundary. A typed
/// move such as mov.f32 cannot. All register-to-register rewrites use
/// the common bit class, and predicate moves remain predicate moves.
pub(super) fn mov(ty: PtxType) -> Option<ScalarOp> {
    match ty.bytes() {
        0 if ty == PtxType::Pred => Some(ScalarOp::MovPred),
        2 => Some(ScalarOp::MovB16),
        4 => Some(ScalarOp::MovB32),
        8 => Some(ScalarOp::MovB64),
        _ => None,
    }
}

pub(super) struct Registers {
    pub names: Vec<Reg>,
    pub ty: Vec<PtxType>,
    /// Simultaneous operands, async lifetimes and template operands cannot
    /// participate in ordinary scalar copy propagation or coloring.
    pub fixed: HashSet<Id>,
    /// Explicit names carry the emitter's externally inspected values.
    /// Only banks and fresh temporaries supply anonymous colors.
    pub named: HashSet<Id>,
    /// Explicit rematerializations and in-place updates. A later copy or
    /// common expression must not splice together their distinct ranges.
    pub reused: HashSet<Id>,
    pub descriptors: HashSet<Id>,
    pub index: HashMap<String, Id>,
    original: usize,
    next: usize,
}

impl Registers {
    pub fn identity(&self, dst: Id, src: &Arg) -> Option<Op> {
        let ty = self.ty[dst];
        if let Arg::Reg(r) = src && self.ty[*r].bytes() != ty.bytes() {
            return None;
        }
        Some(Op::scalar(mov(ty)?, dst, vec![src.clone()]))
    }

    pub fn new(decls: &[PtxRegDecl]) -> Self {
        let mut names = Vec::new();
        let mut ty = Vec::new();
        let mut index = HashMap::new();
        let mut named = HashSet::new();
        let mut declare = |name: String, t| {
            names.push(Reg::from(name.as_str()));
            index.insert(name, ty.len());
            ty.push(t);
            ty.len() - 1
        };
        for decl in decls {
            match decl {
                PtxRegDecl::Bank { ty, prefix, count } => {
                    for i in 0..*count {
                        declare(format!("{prefix}{i}"), *ty);
                    }
                }
                PtxRegDecl::Named { ty, names } => {
                    for name in names {
                        named.insert(declare(name.clone(), *ty));
                    }
                }
            }
        }
        Self {
            original: ty.len(), names, ty, index, next: 0,
            fixed: HashSet::new(), descriptors: HashSet::new(), named, reused: HashSet::new(),
        }
    }

    pub fn fresh(&mut self, ty: PtxType) -> Id {
        loop {
            let name = format!("%opt{}", self.next);
            self.next += 1;
            if !self.index.contains_key(&name) {
                let id = self.ty.len();
                self.names.push(Reg::from(name.as_str()));
                self.ty.push(ty);
                return id;
            }
        }
    }

    pub fn compact(&self, decls: &mut Vec<PtxRegDecl>, used: &[bool]) {
        let mut start = 0;
        decls.retain_mut(|decl| match decl {
            PtxRegDecl::Bank { count, .. } => {
                let end = start + *count as usize;
                *count = used[start..end].iter().rposition(|&v| v).map_or(0, |i| i as u32 + 1);
                start = end;
                *count != 0
            }
            PtxRegDecl::Named { names, .. } => {
                names.retain(|_| {
                    start += 1;
                    used[start - 1]
                });
                !names.is_empty()
            }
        });
        let mut group = HashMap::new();
        for (r, &keep) in used.iter().enumerate().skip(self.original) {
            if keep {
                let ty = self.ty[r];
                let slot = group.entry(ty).or_insert_with(|| {
                    decls.push(PtxRegDecl::Named { ty, names: Vec::new() });
                    decls.len() - 1
                });
                if let PtxRegDecl::Named { names, .. } = &mut decls[*slot] {
                    names.push(self.names[r].to_string());
                }
            }
        }
    }
}
