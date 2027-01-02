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

/// Preserve the operand type of a same-class copy. Replacing every
/// such copy with a bit move can change instruction scheduling.
pub(super) fn mov(ty: PtxType) -> Option<ScalarOp> {
    use PtxType::*;
    Some(match ty {
        Pred => ScalarOp::MovPred,
        U16 => ScalarOp::MovU16,
        B16 => ScalarOp::MovB16,
        U32 => ScalarOp::MovU32,
        S32 => ScalarOp::MovS32,
        B32 => ScalarOp::MovB32,
        F32 => ScalarOp::MovF32,
        U64 => ScalarOp::MovU64,
        B64 => ScalarOp::MovB64,
        _ => return None,
    })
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
        // A bit identity may cross the integer/float class boundary.
        // Its source can also be an integer literal in a floating register.
        let same = match src {
            Arg::Reg(r) if self.ty[*r].bytes() != ty.bytes() => return None,
            Arg::Reg(r) => self.ty[*r] == ty,
            _ => !matches!(ty, PtxType::F16 | PtxType::Bf16 | PtxType::F32 | PtxType::F64),
        };
        let class = if same { ty } else {
            match ty.bytes() {
                2 => PtxType::B16,
                4 => PtxType::B32,
                8 => PtxType::B64,
                _ => return None,
            }
        };
        Some(Op::scalar(mov(class)?, dst, vec![src.clone()]))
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
