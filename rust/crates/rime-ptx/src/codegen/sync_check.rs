//! Checks each ring a kernel prints against what its engine knows of it ([`Ring`]: a pipelined ring's
//! [`RingSkeleton`], or a side of a warp-specialized one, [`WsSide`]), over the typed statements the printer prints, in
//! one pass each: translation validation, which fails closed (`#![forbid(unsafe_code)]`).
//!
//! The emitter states a ring's depth and how its stages arrive; the check refuses the kernel unless every
//! synchronizing statement inside the ring is one that ring's protocol has, at the slot and parity its counters
//! name:
//! - **Counters.** A ring's slot counters (`%r_stage` the consumer's, `%r_pstage` the producer's) and its phase
//!   bit (`%r_par`) are written by nothing but their initialization to zero and the ring's step: `add 1`, then
//!   `setp.eq` against the depth and, under that predicate, back to zero and the phase bit flipped (the consumer's
//!   step alone flips it). An mbarrier ring's counters start before every loop around it, so its phases never
//!   restart while its barriers keep counting (`emit_pipelined_mma_sync_k_loop`'s precondition); a `cp.async`
//!   ring's groups are the thread's own, so its counters may restart a tile.
//! - **Barriers.** Every mbarrier a ring waits on is `bars + 8 * %r_stage`, at parity `%r_par`; every one it arrives
//!   on or loads into is `bars + 8 *` one of its slot counters. The registers holding them are written by that
//!   form alone.
//! - **Waits.** A `cp.async` ring waits for all but its prefetch depth of groups (or for all, on the step whose
//!   prefetch went past the last), a TMA ring spins on `try_wait` until its slot's phase completes, and a slot is
//!   released by `bar.sync 0`, after `fence.proxy.async` where TMA writes it.
//! - **Sides.** A warp-specialized ring's consumers wait on a slot's full barrier at their phase and free it, after
//!   their named barrier (and a proxy fence where TMA writes the slot), by thread 0's arrival on its empty barrier; its
//!   producers wait on the empty barrier at the phase before (`%r_epar`, their phase flipped just before), and
//!   complete the full one by the TMA transactions they expect or by their copies' and their own arrivals.
//! - **Nothing else.** Any other synchronizing statement inside the ring is refused.
//!
//! What this establishes is the correspondence of the printed protocol to the skeleton's; that the skeleton's
//! protocol is deadlock- and race-free is `Rime/Schedule/Protocol.lean`'s ring, refined to `NV.PTX`. The trust
//! base is the printer's spelling of these statements and their semantics as `nvgpu-lean` states them.

use crate::codegen::gemm::ring::{CONSUMERS, Ring, RingSkeleton, WsRole, WsSide};
use crate::codegen::inst::{Access, Imm, Operand, PtxBody, PtxInst, PtxStmt, Reg, ScalarOp};

/// The consumer's slot counter.
const STAGE: &str = "%r_stage";
/// The producer's slot counter.
const PSTAGE: &str = "%r_pstage";
/// The consumer's phase bit.
const PARITY: &str = "%r_par";
/// The register a slot's byte offset among the ring's barriers is computed into.
const OFFSET: &str = "%r_boff";
/// The register holding the barrier a consumer waits on.
const FULL: &str = "%r_fbar";
/// The register holding the barrier a producer arrives on or loads into.
const ISSUED: &str = "%r_pbar";
/// A warp-specialized producer's phase: the consumers' flipped.
const EMPTIED: &str = "%r_epar";

/// `text` as a kernel body whose every ring in `rings` is checked: the body, or its first refusal as the body's
/// defect, which `certify_kernel` reports as the codegen defect it is.
pub(crate) fn checked(text: Vec<String>, rings: &[Ring]) -> PtxBody {
    let body = PtxBody::from(text);
    let refused = match body.stmts() {
        Ok(stmts) => check_rings(stmts, rings).err(),
        Err(_) => None,
    };
    refused.map_or(body, PtxBody::refused)
}

/// A ring's statements in `stmts`: from its loop's first label to its end, and the skeleton its counters step by.
struct Region {
    span: (usize, usize),
    counted: RingSkeleton,
}

impl Region {
    fn holds(&self, at: usize) -> bool {
        (self.span.0..=self.span.1).contains(&at)
    }
}

fn region_of(stmts: &[PtxStmt], ring: &Ring) -> Result<Region, String> {
    let label = |name: &str| stmts.iter().position(|stmt| matches!(stmt, PtxStmt::Label(l) if l == name));
    match ring {
        Ring::Pipelined(ring) => {
            let tag = &ring.tag;
            let start = label(&format!("L_PRE_{tag}"))
                .or_else(|| label(&format!("L_K_LOOP_{tag}")))
                .ok_or_else(|| format!("ring {tag}: its loop is not printed"))?;
            let end = label(&format!("L_K_DONE_{tag}")).ok_or_else(|| format!("ring {tag}: its loop has no end"))?;
            Ok(Region { span: (start, end), counted: ring.clone() })
        }
        Ring::WarpSpecialized(side) => {
            let name = &side.k_loop;
            let start = label(name).ok_or_else(|| format!("ring side {name}: its loop is not printed"))?;
            let end = (start..stmts.len())
                .find(|&at| matches!(&stmts[at], PtxStmt::Op { inst: PtxInst::Bra { target }, .. } if target == name))
                .ok_or_else(|| format!("ring side {name}: its loop never closes"))?;
            let counted =
                RingSkeleton { tag: name.clone(), stages: side.stages, cp_async: false, tma: true, bars: side.full.clone() };
            Ok(Region { span: (start, end), counted })
        }
    }
}

/// Whether every ring of `rings` in `stmts` is as its engine printed it, or the first statement that is not: first
/// the counters, which the rings of a kernel's roles share by name (a write inside a ring is that ring's step, any
/// other starts a ring at zero, never on a loop through an mbarrier ring), then each ring's sync ops.
pub(crate) fn check_rings(stmts: &[PtxStmt], rings: &[Ring]) -> Result<(), String> {
    let regions = rings.iter().map(|ring| region_of(stmts, ring)).collect::<Result<Vec<_>, _>>()?;
    let mbarrier_spans: Vec<(usize, usize)> = regions.iter().filter(|r| r.counted.tma).map(|r| r.span).collect();
    for (at, stmt) in stmts.iter().enumerate() {
        let PtxStmt::Op { inst, .. } = stmt else { continue };
        for counter in [STAGE, PSTAGE, PARITY] {
            if !defines(inst, counter) {
                continue;
            }
            let fits = match regions.iter().find(|region| region.holds(at)) {
                Some(region) => is_step_write(stmts, at, counter, &region.counted),
                None => starts_once(stmts, at, counter, &mbarrier_spans),
            };
            if !fits {
                return Err(format!("`{stmt}` writes a ring counter outside its step"));
            }
        }
    }
    for (ring, region) in rings.iter().zip(&regions) {
        match ring {
            Ring::Pipelined(ring) => check_ring(stmts, ring, region.span)?,
            Ring::WarpSpecialized(side) => check_side(stmts, side, region.span)?,
        }
    }
    Ok(())
}

/// Whether a write of `counter` at `at`, outside every ring, starts a ring (an unguarded `mov 0`) on no loop that also
/// passes through an mbarrier ring (`mbarrier_spans`), so that no ring's phases restart while its barriers keep counting.
fn starts_once(stmts: &[PtxStmt], at: usize, counter: &str, mbarrier_spans: &[(usize, usize)]) -> bool {
    let PtxStmt::Op { guard, inst } = &stmts[at] else { return false };
    guard.is_none()
        && is_mov_zero(inst, counter)
        && !back_edges(stmts).iter().any(|&(head, edge)| {
            head <= at && at <= edge && mbarrier_spans.iter().any(|&(start, end)| head <= end && start <= edge)
        })
}

/// The nearest statement before `at`, back to `from`, that writes `register`: the value it holds at `at` where the
/// region runs straight to it.
fn last_write(stmts: &[PtxStmt], from: usize, at: usize, register: &str) -> Option<usize> {
    (from..at).rev().find(|&i| matches!(&stmts[i], PtxStmt::Op { inst, .. } if defines(inst, register)))
}

/// Whether `register` at `at` holds the barrier `bars + 8 * %r_stage`: its last write in the side's loop is
/// `add.u32 r, bars, %r_boff`, and `%r_boff`'s is `shl.b32 %r_boff, %r_stage, 3`.
fn holds_slot_barrier(stmts: &[PtxStmt], from: usize, at: usize, register: &str, bars: &str) -> bool {
    last_write(stmts, from, at, register).is_some_and(|write| {
        op_at(stmts, write).is_some_and(|(guard, inst)| {
            guard.is_none() && is_scalar(inst, ScalarOp::AddU32, register, &[&|o| is_reg(o, bars), &|o| is_reg(o, OFFSET)])
        }) && last_write(stmts, from, write, OFFSET).is_some_and(|shift| {
            op_at(stmts, shift).is_some_and(|(guard, inst)| {
                guard.is_none() && is_scalar(inst, ScalarOp::ShlB32, OFFSET, &[&|o| is_reg(o, STAGE), &|o| is_imm(o, 3)])
            })
        })
    })
}

/// Whether the sync ops of one side of a warp-specialized ring, its K loop from the loop's label to the branch back to
/// it (`start`, `end`), are `side`'s, or the first that is not.
fn check_side(stmts: &[PtxStmt], side: &WsSide, (start, end): (usize, usize)) -> Result<(), String> {
    let name = &side.k_loop;
    let refuse = |at: usize, why: &str| format!("ring side {name}: `{}` {why}", stmts[at]);
    let mut released = false;
    for (at, stmt) in stmts.iter().enumerate().take(end + 1).skip(start) {
        let PtxStmt::Op { guard, inst } = stmt else { continue };
        if defines(inst, OFFSET)
            && !(guard.is_none() && is_scalar(inst, ScalarOp::ShlB32, OFFSET, &[&|o| is_reg(o, STAGE), &|o| is_imm(o, 3)]))
        {
            return Err(refuse(at, "is no slot offset of the ring"));
        }
        for register in [FULL, ISSUED] {
            if defines(inst, register)
                && !(guard.is_none()
                    && [side.full.as_str(), side.empty.as_str()].iter().any(|bars| {
                        is_scalar(inst, ScalarOp::AddU32, register, &[&|o| is_reg(o, bars), &|o| is_reg(o, OFFSET)])
                    }))
            {
                return Err(refuse(at, "is no slot barrier of the ring"));
            }
        }
        if defines(inst, EMPTIED)
            && !(guard.is_none() && is_scalar(inst, ScalarOp::XorB32, EMPTIED, &[&|o| is_reg(o, PARITY), &|o| is_imm(o, 1)]))
        {
            return Err(refuse(at, "is no producer phase of the ring"));
        }
        if !inst.is_protocol() {
            continue;
        }
        let holds = |register: &str, bars: &str| holds_slot_barrier(stmts, start, at, register, bars);
        let (full, empty) = (side.full.as_str(), side.empty.as_str());
        let fits = match (side.role, inst) {
            (WsRole::Consumer { .. }, PtxInst::MbarTryWait { addr, parity, pred, .. }) => {
                addr.offset == 0 && is_reg(&addr.base, FULL) && holds(FULL, full) && is_reg(parity, PARITY) && spins(stmts, at, pred)
            }
            (WsRole::Consumer { async_writes }, PtxInst::ProxyFence) => {
                async_writes
                    && matches!(op_at(stmts, at + 1), Some((None, PtxInst::BarSync { id, threads })) if (*id, *threads) == (CONSUMERS.0, Some(CONSUMERS.1)))
            }
            (WsRole::Consumer { async_writes }, PtxInst::BarSync { id, threads }) => {
                (*id, *threads) == (CONSUMERS.0, Some(CONSUMERS.1))
                    && (!async_writes || matches!(op_at(stmts, at.wrapping_sub(1)), Some((None, PtxInst::ProxyFence))))
                    && {
                        released = true;
                        true
                    }
            }
            (WsRole::Consumer { .. }, PtxInst::MbarArrive { addr, expect_tx: None, .. }) => {
                released && addr.offset == 0 && is_reg(&addr.base, FULL) && holds(FULL, empty)
            }
            (WsRole::Producer { .. }, PtxInst::MbarTryWait { addr, parity, pred, .. }) => {
                addr.offset == 0
                    && is_reg(&addr.base, ISSUED)
                    && holds(ISSUED, empty)
                    && is_reg(parity, EMPTIED)
                    && last_write(stmts, start, at, EMPTIED).is_some()
                    && spins(stmts, at, pred)
            }
            (WsRole::Producer { transactions: true }, PtxInst::MbarArrive { addr, expect_tx: Some(_), .. })
            | (WsRole::Producer { transactions: true }, PtxInst::TmaLoad { bar: addr, .. }) => {
                addr.offset == 0 && is_reg(&addr.base, ISSUED) && holds(ISSUED, full)
            }
            (WsRole::Producer { transactions: false }, PtxInst::CpAsync { .. }) => true,
            (WsRole::Producer { transactions: false }, PtxInst::CpAsyncMbarArrive { addr, noinc: true })
            | (WsRole::Producer { transactions: false }, PtxInst::MbarArrive { addr, expect_tx: None, .. }) => {
                addr.offset == 0 && is_reg(&addr.base, ISSUED) && holds(ISSUED, full)
            }
            _ => false,
        };
        if !fits {
            return Err(refuse(at, "is no sync op of the ring's side"));
        }
    }
    Ok(())
}

/// Whether the sync ops of a pipelined ring, from its loop's first label to its end (`start`, `end`), are `ring`'s
/// skeleton's, or the first that is not.
fn check_ring(stmts: &[PtxStmt], ring: &RingSkeleton, (start, end): (usize, usize)) -> Result<(), String> {
    let tag = &ring.tag;
    let refuse = |at: usize, why: &str| format!("ring {tag}: `{}` {why}", stmts[at]);
    for (at, stmt) in stmts.iter().enumerate().take(end + 1).skip(start) {
        let PtxStmt::Op { inst, .. } = stmt else { continue };
        for (register, counters) in [(FULL, &[STAGE][..]), (ISSUED, &[PSTAGE, STAGE][..])] {
            if defines(inst, register) && !is_slot_barrier(stmts, at, register, &ring.bars, counters) {
                return Err(refuse(at, "is no slot barrier of the ring"));
            }
        }
        if !inst.is_protocol() {
            continue;
        }
        let pure_cp_async = ring.cp_async && !ring.tma && ring.stages > 1;
        let fits = match inst {
            // A TMA ring's slot is released after the proxy fence that orders its generic reads before the async
            // proxy's next write; its other `bar.sync 0` ends a `cp.async` wait (the hybrid ring's).
            PtxInst::BarSync { id: 0, threads: None } => {
                !ring.tma
                    || matches!(op_at(stmts, at.wrapping_sub(1)), Some((None, PtxInst::ProxyFence | PtxInst::CpAsyncWait { .. })))
                    || matches!(stmts.get(at.wrapping_sub(1)), Some(PtxStmt::Label(l)) if *l == format!("L_WAIT_DONE_{tag}"))
            }
            PtxInst::CpAsync { .. } | PtxInst::CpAsyncCommit => ring.cp_async,
            PtxInst::CpAsyncWait { pending } => {
                ring.cp_async && (*pending == ring.stages - 1 || (*pending == 0 && !pure_cp_async))
            }
            PtxInst::ProxyFence => {
                ring.tma && matches!(stmts.get(at + 1), Some(PtxStmt::Op { guard: None, inst: PtxInst::BarSync { id: 0, threads: None } }))
            }
            PtxInst::MbarTryWait { addr, parity, pred, .. } => {
                ring.tma
                    && addr.offset == 0
                    && is_reg(&addr.base, FULL)
                    && is_reg(parity, PARITY)
                    && spins(stmts, at, pred)
            }
            PtxInst::MbarArrive { addr, expect_tx: Some(_), .. } => ring.tma && addr.offset == 0 && is_reg(&addr.base, ISSUED),
            PtxInst::TmaLoad { bar, .. } => ring.tma && bar.offset == 0 && is_reg(&bar.base, ISSUED),
            _ => false,
        };
        if !fits {
            return Err(refuse(at, "is no sync op of the ring's skeleton"));
        }
    }
    Ok(())
}

/// Each backward branch as (its target's position, its own).
fn back_edges(stmts: &[PtxStmt]) -> Vec<(usize, usize)> {
    stmts
        .iter()
        .enumerate()
        .filter_map(|(at, stmt)| match stmt {
            PtxStmt::Op { inst: PtxInst::Bra { target }, .. } => stmts[..at]
                .iter()
                .position(|s| matches!(s, PtxStmt::Label(l) if l == target))
                .map(|head| (head, at)),
            _ => None,
        })
        .collect()
}

/// Whether `inst` writes `register`.
fn defines(inst: &PtxInst, register: &str) -> bool {
    let mut found = false;
    inst.map_regs(&mut |access, reg: &Reg| {
        found |= access != Access::Use && reg.as_str() == register;
    });
    found
}

fn is_reg(operand: &Operand, register: &str) -> bool {
    matches!(operand, Operand::Reg(reg) if reg.as_str() == register)
}

fn is_imm(operand: &Operand, value: u64) -> bool {
    matches!(operand, Operand::Imm(Imm::Dec(v) | Imm::Hex(v)) if *v == value)
}

/// `inst` is `op dst, srcs...` over exactly these operands.
fn is_scalar(inst: &PtxInst, op: ScalarOp, dst: &str, srcs: &[&dyn Fn(&Operand) -> bool]) -> bool {
    matches!(inst, PtxInst::Scalar { op: o, dst: d, srcs: s }
        if *o == op && d.as_str() == dst && s.len() == srcs.len() && s.iter().zip(srcs).all(|(s, f)| f(s)))
}

fn is_mov_zero(inst: &PtxInst, register: &str) -> bool {
    is_scalar(inst, ScalarOp::MovU32, register, &[&|o| is_imm(o, 0)])
}

fn op_at(stmts: &[PtxStmt], at: usize) -> Option<(&Option<crate::codegen::inst::Guard>, &PtxInst)> {
    match stmts.get(at) {
        Some(PtxStmt::Op { guard, inst }) => Some((guard, inst)),
        _ => None,
    }
}

/// Whether the write of `counter` at `at` is one of its ring's step: `add.u32 c, c, 1; setp.eq.u32 p, c, S;
/// @p mov.u32 c, 0;` and, for the consumer's slot, `@p xor.b32 %r_par, %r_par, 1;` after it (which an mbarrier ring's
/// consumer step must have). A `cp.async` ring's prologue counts its producer's slots up to its depth without
/// wrapping.
fn is_step_write(stmts: &[PtxStmt], at: usize, counter: &str, ring: &RingSkeleton) -> bool {
    let depth = u64::from(ring.stages);
    let add = |at: usize, c: &str| {
        op_at(stmts, at).is_some_and(|(guard, inst)| {
            guard.is_none() && is_scalar(inst, ScalarOp::AddU32, c, &[&|o| is_reg(o, c), &|o| is_imm(o, 1)])
        })
    };
    let wrap_pred = |at: usize, c: &str| match op_at(stmts, at) {
        Some((None, PtxInst::Scalar { op: ScalarOp::SetpEqU32, dst, srcs }))
            if srcs.len() == 2 && is_reg(&srcs[0], c) && is_imm(&srcs[1], depth) =>
        {
            Some(dst.as_str().to_owned())
        }
        _ => None,
    };
    let under = |at: usize, pred: &str, f: &dyn Fn(&PtxInst) -> bool| {
        op_at(stmts, at).is_some_and(|(guard, inst)| {
            guard.as_ref().is_some_and(|g| !g.negated && g.pred.as_str() == pred) && f(inst)
        })
    };
    let flips = |inst: &PtxInst| {
        is_scalar(inst, ScalarOp::XorB32, PARITY, &[&|o| is_reg(o, PARITY), &|o| is_imm(o, 1)])
    };
    // The step whose `add` is at `head`: its predicate, if it wraps `c` at the depth.
    let step = |head: usize, c: &str| {
        (add(head, c))
            .then(|| wrap_pred(head + 1, c))
            .flatten()
            .filter(|pred| under(head + 2, pred, &|inst| is_mov_zero(inst, c)))
    };
    let pure_cp_async = ring.cp_async && !ring.tma && ring.stages > 1;
    match counter {
        PARITY => at >= 3 && step(at - 3, STAGE).is_some_and(|pred| under(at, &pred, &flips)),
        _ => {
            let wraps = step(at, counter).is_some() || (at >= 2 && step(at - 2, counter).is_some());
            let flipped = counter == STAGE && ring.tma;
            let parity_follows = |head: usize| {
                step(head, STAGE).is_some_and(|pred| under(head + 3, &pred, &flips))
            };
            let consumer_ok = !flipped
                || (step(at, STAGE).is_some() && parity_follows(at))
                || (at >= 2 && step(at - 2, STAGE).is_some() && parity_follows(at - 2));
            (wraps && consumer_ok) || (pure_cp_async && counter == PSTAGE && add(at, counter))
        }
    }
}

/// Whether the write of `register` at `at` is `add.u32 r, bars, %r_boff` right after `shl.b32 %r_boff, c, 3` for one
/// of the slot `counters`: a slot's mbarrier among the ring's 8-byte ones.
fn is_slot_barrier(stmts: &[PtxStmt], at: usize, register: &str, bars: &str, counters: &[&str]) -> bool {
    at >= 1
        && op_at(stmts, at).is_some_and(|(guard, inst)| {
            guard.is_none() && is_scalar(inst, ScalarOp::AddU32, register, &[&|o| is_reg(o, bars), &|o| is_reg(o, OFFSET)])
        })
        && op_at(stmts, at - 1).is_some_and(|(guard, inst)| {
            guard.is_none()
                && counters.iter().any(|c| is_scalar(inst, ScalarOp::ShlB32, OFFSET, &[&|o| is_reg(o, c), &|o| is_imm(o, 3)]))
        })
}

/// Whether the `try_wait` at `at`, its result in `pred`, is a spin: its own label just before it, and the branch back
/// to that label while `pred` is false just after it.
fn spins(stmts: &[PtxStmt], at: usize, pred: &Reg) -> bool {
    let Some(PtxStmt::Label(head)) = at.checked_sub(1).and_then(|before| stmts.get(before)) else { return false };
    matches!(stmts.get(at + 1), Some(PtxStmt::Op { guard: Some(g), inst: PtxInst::Bra { target } })
        if g.negated && g.pred == *pred && target == head)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::gemm::ring::{Arrival, WsRing, emit_pipelined_mma_sync_k_loop};
    use crate::codegen::inst::parse_ptx_body;

    fn check_ring(stmts: &[PtxStmt], ring: &RingSkeleton) -> Result<(), String> {
        check_rings(stmts, &[Ring::Pipelined(ring.clone())])
    }

    /// A ring as `emit_pipelined_mma_sync_k_loop` prints it, its counters started before its tile loop, its stages
    /// issued as `transport` copies them (a `cp.async` and its group's commit by the engine, or an expect-tx arrive and
    /// a TMA load on the issued slot's barrier).
    fn printed(stages: u32, cp_async: bool, tma: bool, steps: Option<u32>) -> (Vec<PtxStmt>, RingSkeleton) {
        let mut body = vec![
            "mov.u32 %r_stage, 0;".to_owned(),
            "mov.u32 %r_pstage, 0;".to_owned(),
            "mov.u32 %r_par, 0;".to_owned(),
            "L_TILE:".to_owned(),
        ];
        let ring = emit_pipelined_mma_sync_k_loop(
            &mut body,
            stages,
            cp_async,
            tma,
            "%r_bars",
            4096,
            ("%r_kt", steps),
            "T",
            |body, _pk, psbase, pbar, _itag| {
                if cp_async {
                    body.push(format!("cp.async.cg.shared.global [{psbase}], [%rd_a], 16;"));
                }
                if tma {
                    body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [{pbar}], 4096;"));
                    body.push(format!(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [{psbase}], [%rd_map, {{%r_x, %r_y}}], [{pbar}];"
                    ));
                }
            },
            |body, _kidx, _sbase| body.push("add.u32 %r_acc, %r_acc, 1;".to_owned()),
        );
        body.push("setp.lt.u32 %p_tile, %r_acc, %r_tiles;".to_owned());
        body.push("@%p_tile bra L_TILE;".to_owned());
        (parse_ptx_body(&body).expect("the ring parses"), ring)
    }

    const TRANSPORTS: [(bool, bool); 3] = [(true, false), (false, true), (true, true)];

    /// Every ring the engine prints, at every depth and with its steps known or not, is its skeleton's.
    #[test]
    fn every_printed_ring_is_its_skeletons() {
        for (cp_async, tma) in TRANSPORTS {
            for stages in 1..=6 {
                for steps in [None, Some(1), Some(stages), Some(stages + 3)] {
                    let (stmts, ring) = printed(stages, cp_async, tma, steps);
                    check_ring(&stmts, &ring).unwrap_or_else(|why| panic!("{cp_async} {tma} {stages} {steps:?}: {why}"));
                }
            }
        }
    }

    /// The statement at the first position `found` names, replaced by `with`'s.
    fn mutated(stmts: &[PtxStmt], found: impl Fn(&PtxStmt) -> bool, with: &str) -> Vec<PtxStmt> {
        let at = stmts.iter().position(found).expect("a statement to mutate");
        let mut out = stmts.to_vec();
        out[at] = parse_ptx_body(&[with]).expect("the mutation parses").remove(0);
        out
    }

    fn text_is(text: &'static str) -> impl Fn(&PtxStmt) -> bool {
        let wanted = parse_ptx_body(&[text]).expect("the statement parses").remove(0);
        move |stmt| *stmt == wanted
    }

    /// `stmts` with `with`'s statement inserted after the first that `found` names.
    fn inserted(stmts: &[PtxStmt], found: impl Fn(&PtxStmt) -> bool, with: &str) -> Vec<PtxStmt> {
        let at = stmts.iter().position(found).expect("a statement to insert after");
        let mut out = stmts.to_vec();
        out.insert(at + 1, parse_ptx_body(&[with]).expect("the insertion parses").remove(0));
        out
    }

    /// A ring whose printed protocol leaves its skeleton's is refused: a wait at another parity or another barrier, a
    /// counter that never wraps or wraps at another depth, a phase that flips off the step, a wait for fewer groups,
    /// a counter restarted inside the loop around an mbarrier ring, a release without its proxy fence, a foreign
    /// barrier.
    #[test]
    fn a_ring_off_its_skeleton_is_refused() {
        let (tma, ring) = printed(4, false, true, None);
        let (cp, cp_ring) = printed(4, true, false, None);
        let wait = "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_par;";
        let refusals = [
            (&tma, &ring, mutated(&tma, text_is(wait), "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_epar;")),
            (&tma, &ring, mutated(&tma, text_is(wait), "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_pbar], %r_par;")),
            (&tma, &ring, mutated(&tma, text_is("shl.b32 %r_boff, %r_stage, 3;"), "shl.b32 %r_boff, %r_stage, 4;")),
            (&tma, &ring, mutated(&tma, text_is("setp.eq.u32 %p_wrap, %r_stage, 4;"), "setp.eq.u32 %p_wrap, %r_stage, 5;")),
            (&tma, &ring, mutated(&tma, text_is("@%p_wrap mov.u32 %r_stage, 0;"), "mov.u32 %r_stage, 0;")),
            (&tma, &ring, mutated(&tma, text_is("@%p_wrap xor.b32 %r_par, %r_par, 1;"), "xor.b32 %r_par, %r_par, 1;")),
            (&tma, &ring, mutated(&tma, text_is("fence.proxy.async.shared::cta;"), "add.u32 %r_acc, %r_acc, 0;")),
            (&tma, &ring, inserted(&tma, |stmt| matches!(stmt, PtxStmt::Label(l) if l == "L_TILE"), "mov.u32 %r_par, 0;")),
            (&tma, &ring, mutated(&tma, text_is("add.u32 %r_acc, %r_acc, 1;"), "bar.sync 1, 128;")),
            (&cp, &cp_ring, mutated(&cp, text_is("cp.async.wait_group 3;"), "cp.async.wait_group 2;")),
        ];
        for (at, (original, skeleton, broken)) in refusals.iter().enumerate() {
            check_ring(original, skeleton).expect("the printed ring");
            assert!(check_ring(broken, skeleton).is_err(), "mutation {at} was not refused");
        }
        // A start of the counters before every loop is no restart, and a `cp.async` ring's counters may restart a tile.
        let mut started = tma.clone();
        started.insert(0, parse_ptx_body(&["mov.u32 %r_par, 0;"]).unwrap().remove(0));
        check_ring(&started, &ring).expect("a second start before every loop");
        let restarted = inserted(&cp, |stmt| matches!(stmt, PtxStmt::Label(l) if l == "L_TILE"), "mov.u32 %r_stage, 0;");
        check_ring(&restarted, &cp_ring).expect("a cp.async ring restarted a tile");
    }

    /// A warp-specialized ring as the engine prints it: the consumers' walk and a producer's beside it (by TMA or by
    /// copies), each side's counters started before its tile loop, as a kernel's warp roles branch to them.
    fn warp_specialized(transactions: bool) -> (Vec<PtxStmt>, Vec<Ring>) {
        let ring = WsRing {
            stages: 4,
            stride: 4096,
            full: "%r_bars",
            empty: "%r_ebars",
            wait: "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64",
            arrive: "mbarrier.arrive.release.cta.shared::cta.b64 _,",
        };
        let mut body = vec!["@%p_prod bra L_PROD;".to_owned()];
        WsRing::start(&mut body);
        body.push("L_C_TILE:".to_owned());
        let consumer = ring.consume(&mut body, transactions, |body, _kidx, _sbase| {
            body.push("add.u32 %r_acc, %r_acc, 1;".to_owned());
        });
        body.extend(["@%p_tile bra L_C_TILE;".to_owned(), "bra L_EXIT;".to_owned(), "L_PROD:".to_owned()]);
        WsRing::start(&mut body);
        body.push("L_P_TILE:".to_owned());
        let arrival = if transactions { Arrival::Transactions(4096) } else { Arrival::Copies("cp.async.mbarrier.arrive.noinc.shared::cta.b64") };
        let producer = ring.produce(&mut body, ("P", "L_PK", "L_P_NEXT"), arrival, |body, _kidx, psbase, pbar| {
            if transactions {
                body.push(format!(
                    "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [{psbase}], [%rd_map, {{%r_x, %r_y}}], [{pbar}];"
                ));
            } else {
                body.push(format!("cp.async.cg.shared.global [{psbase}], [%rd_a], 16;"));
            }
        });
        body.extend(["L_P_NEXT:".to_owned(), "@%p_tile bra L_P_TILE;".to_owned(), "L_EXIT:".to_owned(), "ret;".to_owned()]);
        (parse_ptx_body(&body).expect("the ring parses"), vec![consumer, producer])
    }

    /// Both sides of a warp-specialized ring, by TMA and by copies, are their skeletons'; each mutation off them (a
    /// wait at the producer's phase or on the empty barrier, a free before the consumers meet, a TMA load on the empty
    /// barrier, a producer phase not the consumers' flipped, a restart inside a side's tile loop) is refused.
    #[test]
    fn a_warp_specialized_ring_is_its_sides() {
        for transactions in [true, false] {
            let (stmts, rings) = warp_specialized(transactions);
            check_rings(&stmts, &rings).unwrap_or_else(|why| panic!("{transactions}: {why}"));
        }
        let (stmts, rings) = warp_specialized(true);
        let consumer_wait = "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_par;";
        let label = |name: &'static str| move |stmt: &PtxStmt| matches!(stmt, PtxStmt::Label(l) if l == name);
        let broken = [
            mutated(&stmts, text_is(consumer_wait), "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_epar;"),
            mutated(&stmts, text_is("add.u32 %r_fbar, %r_bars, %r_boff;"), "add.u32 %r_fbar, %r_ebars, %r_boff;"),
            mutated(&stmts, text_is("bar.sync 1, 128;"), "add.u32 %r_acc, %r_acc, 0;"),
            mutated(&stmts, text_is("add.u32 %r_pbar, %r_bars, %r_boff;"), "add.u32 %r_pbar, %r_ebars, %r_boff;"),
            mutated(&stmts, text_is("xor.b32 %r_epar, %r_par, 1;"), "mov.u32 %r_epar, %r_par;"),
            inserted(&stmts, label("L_P_TILE"), "mov.u32 %r_stage, 0;"),
            inserted(&stmts, label("L_C_TILE"), "mov.u32 %r_par, 0;"),
        ];
        for (at, stmts) in broken.iter().enumerate() {
            assert!(check_rings(stmts, &rings).is_err(), "mutation {at} was not refused");
        }
    }
}
