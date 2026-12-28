//! What tensor data cannot change of the shared address it picks: its low bits that are 0 wherever it falls
//! (`#![forbid(unsafe_code)]`).
//!
//! A range says how far such an address reaches and not which of its bytes it names: `min.u32 %r, %r, 4` and
//! `and.b32 %r, %r, 4` both lie in 0 to 4. How an address is computed says the rest, whatever it is computed of.

use super::{Constant, Op, reg_of};
use crate::codegen::inst::{PtxInst, ScalarOp, Space};

/// The low bits counted, all that an address in shared memory has.
const ALL: u32 = 32;
/// Those of the address of a symbol: shared memory and what lies in it begins at a multiple of 128 bytes.
const OF_SYMBOLS: u32 = 7;

/// Of each statement that addresses shared memory, how many low bits of its base register are 0 there, whatever it holds.
pub(super) fn low_zeros(ops: &[Op], constants: &[(u32, Constant)], n_regs: usize) -> Vec<u32> {
    let mut entered = vec![false; ops.len()];
    for op in ops {
        if matches!(op.inst, PtxInst::Bra { .. }) && op.target < ops.len() {
            entered[op.target] = true;
        }
    }
    // What the value each statement makes has, and any of those a register is given. Both only fall from here.
    let (mut made, mut any) = (vec![ALL; ops.len()], vec![ALL; n_regs]);
    let mut numbers = vec![None; n_regs];
    for (reg, constant) in constants {
        any[*reg as usize] = match constant {
            Constant::Bits(bits) => {
                numbers[*reg as usize] = Some(*bits);
                bits.trailing_zeros().min(ALL)
            }
            Constant::Special(_) => 0,
            Constant::Symbol(_) => OF_SYMBOLS,
        };
    }
    loop {
        let (mut fell, mut block) = (false, 0);
        let mut based = vec![0; ops.len()];
        // The statement that wrote each register last, and the block it did in: another way leads to the next block.
        let mut last = vec![None; n_regs];
        for (pc, op) in ops.iter().enumerate() {
            block += usize::from(entered[pc]);
            let held = |reg: u32| match last[reg as usize] {
                Some((of, by)) if of == block => made[by],
                _ => any[reg as usize],
            };
            match &op.inst {
                PtxInst::Load { space: Space::Shared, addr, .. }
                | PtxInst::Store { space: Space::Shared, addr, .. }
                | PtxInst::AtomSharedAddU32 { addr, .. } => based[pc] = held(reg_of(&addr.base)),
                _ => {}
            }
            let zeros = match op.inst {
                PtxInst::Scalar { op: scalar, .. } => of_result(scalar, &op.srcs, held, |reg| numbers[reg as usize]),
                _ => 0,
            };
            fell |= !op.defs.is_empty() && zeros < made[pc];
            made[pc] = zeros;
            for &dst in &op.defs {
                any[dst as usize] = any[dst as usize].min(zeros);
                last[dst as usize] = op.guard.is_none().then_some((block, pc));
            }
        }
        if !fell {
            return based;
        }
    }
}

/// The low zeros of what `op` makes of `srcs`, of which `held` says what each has and `number` which are constants.
fn of_result(op: ScalarOp, srcs: &[u32], held: impl Fn(u32) -> u32, number: impl Fn(u32) -> Option<u64>) -> u32 {
    use ScalarOp::*;
    let of = |nth: usize| held(srcs[nth]);
    let shift = || number(srcs[1]).map(|by| by.min(ALL.into()) as u32);
    match op {
        MovB16 | MovU16 | MovB32 | MovS32 | MovU32 | MovB64 | MovU64 | CvtS32U32 | CvtU32S32 | CvtU16U32 | CvtU32U16
        | CvtU32U64 | CvtU64U32 => of(0),
        AddU32 | AddU64 | SubU32 | SubU64 | OrB32 | OrB64 | XorB32 | XorB64 | MinU32 | MinS32 | MinU64 | MinS64 | MaxU32
        | MaxS32 | MaxU64 | MaxS64 | RemU32 | RemU64 | SelpU16 | SelpU32 | SelpB32 | SelpB64 => of(0).min(of(1)),
        AndB32 | AndB64 => of(0).max(of(1)),
        MulLoU32 | MulLoU64 | MulWideU32 => (of(0) + of(1)).min(ALL),
        MadLoU32 | MadLoU64 => (of(0) + of(1)).min(of(2)),
        ShlB32 | ShlB64 => (of(0) + shift().unwrap_or(0)).min(ALL),
        ShrU32 | ShrU64 => shift().map_or(0, |by| of(0).saturating_sub(by)),
        _ => 0,
    }
}
