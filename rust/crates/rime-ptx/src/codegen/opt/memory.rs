//! Memory values are valid between effects in a straight-line region only.
//! Neither distinct pointer registers nor global buffer parameter names
//! constitute evidence of disjointness.

use std::collections::HashMap;

use super::analysis::{Value, Values};
use super::cfg::Function;
use super::ir::{Arg, Inst, Op, Registers, mov};
use crate::codegen::inst::{Addr, Space};
use crate::codegen::ir::PtxType;

#[derive(Hash, PartialEq, Eq)]
enum Base {
    Address(Value),
    Symbol(String),
}

#[derive(Hash, PartialEq, Eq)]
struct Location(Space, PtxType, Base, i64);

#[derive(Default)]
pub(super) struct Loads(HashMap<Location, Value>);

impl Loads {
    /// A scalar cache entry records *both* versions. Reading a pointer into
    /// itself must not establish a fact about its new address. A narrow
    /// store truncates a wide source, so forwarding requires equal widths.
    pub fn transfer(&mut self, s: &Op, values: &Values, regs: &Registers) -> Option<Op> {
        let location = |space, ty, a: &Addr<usize>| {
            let base = match &a.base {
                Arg::Reg(r) => Base::Address(values.get(*r)),
                Arg::Symbol(sym) => Base::Symbol(sym.clone()),
                _ => return None,
            };
            Some(Location(space, ty, base, a.offset))
        };
        match &s.inst {
            Inst::Load { space, ty, dst, addr } => {
                let Some(coherent) = space.forwarding_space() else {
                    self.0.clear();
                    return None;
                };
                if s.guard.is_none() && let [r] = dst.as_slice() && !regs.fixed.contains(r) {
                    let loc = location(coherent, *ty, addr)?;
                    let written = Value(*r, values.ops.len() + 1);
                    if let Some(old) = self.0.insert(loc, written)
                        && values.current(old) && regs.ty[old.0] == regs.ty[*r]
                        && let Some(op) = mov(regs.ty[*r])
                    {
                        return Some(Op::scalar(op, *r, vec![Arg::Reg(old.0)]));
                    }
                }
            }
            Inst::Store { space, ty, addr, src } => {
                self.0.clear();
                if s.guard.is_none() && let [Arg::Reg(r)] = src.as_slice()
                    && ty.bytes() == regs.ty[*r].bytes() && !regs.fixed.contains(r)
                {
                    self.0.insert(location(space.forwarding_space()?, *ty, addr)?, values.get(*r));
                }
            }
            _ if !s.pure() => self.0.clear(),
            _ => {}
        }
        None
    }
}

fn full_barrier(s: &Op) -> bool {
    s.guard.is_none() && matches!(s.inst, Inst::BarSync { id: 0, threads: None, aligned: true })
}

/// Exactly the decision proved against the cut trace in Rime.Ptx.Opt.
pub(crate) const fn retain_cut(busy: bool, last: bool, enters_loop: bool) -> bool {
    busy || (last && enters_loop)
}

/// Retain the first cut following each communicating region. At an interior
/// block boundary the incoming and outgoing regions are both treated as
/// communicating. This also covers divergent exits and loop-carried edges.
pub(super) fn idle_barriers(code: &mut Function) {
    if code.blocks.iter().flat_map(|b| &b.ops).any(|s| {
        matches!(s.inst, Inst::BarSync { id: 0, .. }) && !full_barrier(s)
    }) {
        return;
    }
    // The last cut before a loop can separate register initialization
    // from that loop's first asynchronous issue. Keep its placement even
    // when an earlier synchronization also covers the incoming edges.
    let headers: Vec<_> = code.blocks.iter().enumerate()
        .map(|(i, b)| b.pred.iter().any(|&p| p >= i)).collect();
    for (i, block) in code.blocks.iter_mut().enumerate() {
        if block.locked { continue; }
        let mut cuts = block.ops.iter().filter(|s| full_barrier(s)).count();
        let enters_loop = block.succ.iter().any(|&next| next > i && headers[next]);
        let mut busy = i != 0 || !block.pred.is_empty();
        block.ops.retain(|s| {
            if full_barrier(s) {
                cuts -= 1;
                retain_cut(std::mem::take(&mut busy), cuts == 0, enters_loop)
            } else {
                busy |= !s.pure() && !matches!(s.inst, Inst::Load { space: Space::Param, .. });
                true
            }
        });
    }
}
