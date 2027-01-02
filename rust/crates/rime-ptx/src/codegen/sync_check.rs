//! Checks each ring a kernel prints against what its engine knows of it ([`Ring`]: a pipelined ring's
//! [`RingSkeleton`], or a side of a warp-specialized one, [`WsSide`]), over the typed statements the printer prints:
//! translation validation, which fails closed (`#![forbid(unsafe_code)]`).
//!
//! From the skeleton alone the check states the ring's protocol as the exact statements it consists of, in order,
//! between the stages the engine's callers supply ([`Item`]: what a step issues, and what it computes), and requires
//! the kernel to print exactly them:
//! - **Every event, once, in order.** Each wait, commit, arrival, barrier, release and the ring's own counter step is
//!   one statement of the template with its operands and its guard, so a missing, extra, reordered, re-guarded or
//!   re-addressed one is refused. A ring's labels are its own: no other statement of the kernel may name one, nor
//!   branch to one, so no path enters the ring but through its template.
//! - **The callers' stages are opaque and inert.** What a step issues or computes writes none of the ring's
//!   registers, branches only within itself, and synchronizes not at all, but that an issued stage copies with
//!   `cp.async` or loads by TMA onto the slot's own barrier.
//! - **Counters start once.** A ring's counters and phase bits are written outside its template only by their start at
//!   zero, which no branch jumps over, never on a loop that passes through an mbarrier ring (its barriers keep counting
//!   phases across a kernel's tiles), and a ring whose template does not start them has a start before it.
//! - **Turns.** Where two consumer warpgroups take the tiles in turns, each side's template selects the turn's full
//!   barriers from its turn counter's parity, and a consumer's starts the turn at the slot of its first step and keeps
//!   each slot's phase apart (`%r_fpar_mask`, whose 32 bits bound its slots).
//!
//! That the template's protocol is deadlock- and race-free is `Rime/Schedule/Protocol.lean`'s ring, refined to
//! `NV.PTX`, and for turns `Rime/Sync/Turns.lean`; this check establishes that the printed kernel is that template.
//! Each side's walk of its tiles is the kernel's: the check takes every side to walk the same tiles in the same order,
//! a consumer taking turns the producer's tile `t` as its turn `t`. The trust base is the printer's spelling of these
//! statements and their semantics as `nvgpu-lean` states them.

use std::collections::{BTreeSet, HashMap, VecDeque};

use crate::codegen::abi::FormalKernelAbi;
use crate::codegen::inst::{Access, Operand, PtxBody, PtxInst, PtxStmt, Reg, ScalarOp, Space, SpecialReg, Imm, parse_ptx_body};
use crate::codegen::ir::PtxKernel;

/// What a Mode B ring printed, which its kernel's body checks its sync ops against (`sync_check`): the labels its
/// `tag` names, its depth (`stages`, once the launch's steps cap it), its slots' `stride`, the register holding the
/// launch's K steps (`kt`), and whether its loop refills slots past those its prologue filled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RingSkeleton {
    pub tag: String,
    pub stages: u32,
    pub stride: u32,
    pub kt: String,
    pub refills: bool,
    pub interleaved: bool,
}

/// The consumers of a warp-specialized ring: the multiplying warpgroup's 128 threads, which meet at named barrier 1
/// before thread 0 (`%p_t0`) frees the slot for them.
pub(crate) const CONSUMERS: (u32, u32) = (1, 128);

/// The two warps of a warp-specialized tcgen05 ring that copy what TMA does not load (`staging::SETTLE_THREADS`),
/// which meet at named barrier 2 around rewriting what they all read (a gathered A's rows, a tile's once).
pub(crate) const AUX_STAGERS: (u32, u32) = (2, 64);

/// One side of a warp-specialized ring as printed, which its kernel's body checks its sync ops against
/// (`sync_check`): its ring, and what the side does each step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WsSide {
    pub stages: u32,
    pub stride: u32,
    pub full: String,
    pub empty: String,
    pub wait: String,
    pub arrive: String,
    pub cluster_peer: Option<(String, bool)>,
    pub turns: Option<Box<OwnedTurns>>,
    pub role: WsRole,
}

/// [`Turns`](crate::codegen::gemm::ring::Turns), owned by the side it describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OwnedTurns {
    pub counter: String,
    pub splits: Option<(u32, u32)>,
    pub full: [String; 2],
}

/// What a side of a warp-specialized ring does each step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WsRole {
    /// Waits for its slot's full barrier, multiplies, and frees the slot as `Consumed` says, its loop `L_WS_CK`.
    Consumer(Consumed),
    /// Waits for its slot's empty barrier, writes its stage and completes the full one as `arrival` says (its owned
    /// spellings), its loop `k_loop` leaving to `done` and its spin `L_<role>_SPIN_E`.
    Producer { role: String, k_loop: String, done: String, arrival: OwnedArrival },
    /// A staged ring's fetching lanes: wait for their raw slot to be `free` (the barriers from that register: its rows
    /// moved on, or the stage read), where TMA loads `beside` them have thread 0 expect its bytes on the stage's full
    /// barrier and load the step there, copy the step's rows to the raw slot and arrive on its `rows` barrier.
    Fetch { role: String, k_loop: String, done: String, rows: String, free: String, beside: Option<u32> },
    /// A staged ring's settling threads: wait for their raw slot's `rows`, and where the fetching lanes wait for the
    /// rows to have `moved` on, for the stage to be read; move the rows to their place, give the raw slot back where it
    /// is waited for, and arrive on the stage's full barrier.
    Settle { role: String, k_loop: String, done: String, rows: String, moved: Option<String> },
}

/// How consumers multiply a slot and free it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Consumed {
    /// Synchronous products (`mma.sync`), then the consumers' named barrier and thread 0's arrival on the empty
    /// barrier, after a proxy fence where TMA writes the slot next (`async_writes`).
    Synchronously { async_writes: bool },
    /// Hopper's asynchronous products (`wgmma`) between `wgmma.fence` and their commit, after a proxy fence where
    /// `cp.async` wrote the slot (`copied`). Once they have read it, one thread per consumer warpgroup (`%p_rel`)
    /// arrives on the empty barrier, and a stage of the products' registers alone follows; or, the products left in
    /// flight (`in_flight`), once only the step's own are pending one thread per consumer warpgroup frees the slot of
    /// the step before (`%r_hoff`, kept as the step ends), and once all have landed past the walk's loop, its last.
    Wgmma { copied: bool, in_flight: bool },
}

/// [`Arrival`], owned by the side it describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OwnedArrival {
    Transactions(u32),
    Copies { arrive: String, proxied: bool },
}

/// Every ring a kernel prints, each as its engine knows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Ring {
    Pipelined(RingSkeleton),
    WarpSpecialized(Box<WsSide>),
    Scheduled(Transaction),
}

/// A scheduled barrier generation's byte promise or a transfer that
/// discharges it. A rolled atom has one instruction site and several
/// boxes. Peer-sliced producers supply complementary parts of a tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Transaction {
    pub ring: u32,
    pub slot: u32,
    pub stages: u32,
    pub paired: bool,
    pub effect: TransferEffect,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TransferEffect {
    Expect(u64),
    Load { parameter: String, sites: u32, boxes: u32, multicast: bool, byte_extent: u64 },
}

/// The registers a ring's template owns: its counters and phase bits, its step, its slots' bases and barriers, its
/// turn's owner, and the predicates of its branches. Nothing a caller's stage does may write one.
const RING_REGISTERS: [&str; 30] = [
    "%r_stage", "%r_pstage", "%r_par", "%r_epar", "%r_fpar_mask", "%r_bit", "%r_tkt", "%r_kidx", "%r_pk", "%r_boff",
    "%r_hoff", "%r_fbar", "%r_pbar", "%r_sbase", "%r_psbase", "%r_owner", "%r_twg", "%r_rank", "%r_peer",
    "%rd_pbar",
    "%p_kdone", "%p_kempty", "%p_wait", "%p_wrap", "%p_pref", "%p_owner", "%p_held", "%p_t0", "%p_rel",
    "%p_peer",
];

/// A ring's counters: the slot each side is at and its phase, or each slot's (a consumer taking turns).
const COUNTERS: [&str; 4] = ["%r_stage", "%r_pstage", "%r_par", "%r_fpar_mask"];

/// The slots whose phases a consumer taking turns keeps apart: one a bit of `%r_fpar_mask`.
const TURN_SLOTS: u32 = u32::BITS;

/// `text` as a kernel body whose every ring in `rings` is checked: the body, or its first refusal as the body's
/// defect, which `certify_kernel` reports as the codegen defect it is.
pub(crate) fn checked(text: Vec<String>, rings: &[Ring]) -> PtxBody {
    let body = PtxBody::from(text);
    let refused = match body.stmts() {
        Ok(stmts) => check_rings(stmts, rings).err(),
        Err(_) => None,
    };
    refused.map_or_else(|| body.with_rings(rings), PtxBody::refused)
}

/// Whether each transaction producer's expected bytes are the bytes its loads move, each the box its tensor map's
/// parameter has in the kernel's ABI after all element strides, or the first producer whose are not.
/// A load's map is the parameter it
/// was read from (`mov.u64 r, <param>; cvta.param.u64 r, r;`).
pub(crate) fn check_transactions(kernel: &PtxKernel, abi: &FormalKernelAbi) -> Result<(), String> {
    let stmts = kernel.body.stmts()?;
    if kernel.body.rings().is_empty() {
        return Ok(());
    }
    // The ABI's own rules first: one map a TMA parameter, each of rank 1 to 5 with no zero extent.
    abi.validate_self()?;
    let box_bytes = |param: &str, dims: usize| -> Result<u64, String> {
        let index = kernel.params.iter().position(|p| p.name == param).ok_or_else(|| format!("no parameter {param}"))?;
        let tma = abi
            .tma_expectations
            .iter()
            .find(|tma| usize::from(tma.param_index) == index)
            .ok_or_else(|| format!("parameter {param} has no tensor map in the ABI"))?;
        let rank = usize::from(tma.rank);
        if rank != dims {
            return Err(format!("{param}'s map has rank {rank}, its load {dims} coordinates"));
        }
        crate::codegen::tma::transfer(tma.data_type, tma.interleave, rank, tma.box_dim, tma.element_stride)
            .map(|t| u64::from(t.bytes))
            .map_err(|e| format!("{param}'s traversal: {e:?}"))
    };
    let rings = kernel.body.rings();
    if rings.iter().any(|r| matches!(r, Ring::Scheduled(_))) {
        check_scheduled(stmts, rings, &box_bytes)?;
    }
    expected_bytes(stmts, rings, &box_bytes)
}

/// Reconcile the final instruction stream with the schedule and the
/// actual bound descriptors. No label names or fixed PTX registers
/// participate in matching a scheduled transaction.
fn check_scheduled(
    stmts: &[PtxStmt], rings: &[Ring], box_bytes: &dyn Fn(&str, usize) -> Result<u64, String>,
) -> Result<(), String> {
    let mut events = rings.iter().filter_map(|r| match r {
        Ring::Scheduled(event) => Some(event), _ => None,
    });
    let mut maps = HashMap::<&str, &str>::new();
    let mut credits = HashMap::<(u32, u32), i128>::new();
    let mut site = 0;
    let mut event = events.next();
    for stmt in stmts {
        let PtxStmt::Op { inst, guard } = stmt else { continue };
        match inst {
            PtxInst::Scalar { op: ScalarOp::MovU64 | ScalarOp::CvtaParamU64, dst, srcs } => {
                let param = match srcs.as_slice() {
                    _ if guard.is_some() => None,
                    [Operand::Symbol(name)] => Some(name.as_str()),
                    [Operand::Reg(src)] => maps.get(src.as_str()).copied(),
                    _ => None,
                };
                if let Some(name) = param {
                    maps.insert(dst.as_str(), name);
                } else {
                    maps.remove(dst.as_str());
                }
                continue;
            }
            PtxInst::MbarArrive { expect_tx: Some(_), .. } | PtxInst::TmaLoad { .. } => {}
            _ => {
                inst.map_regs(&mut |access, reg| {
                    if access != Access::Use { maps.remove(reg.as_str()); }
                });
                continue;
            }
        }
        let tx = event.ok_or("transaction absent from the schedule")?;
        if tx.slot >= tx.stages {
            return Err(format!("ring {} has no slot {}", tx.ring, tx.slot));
        }
        let balance = credits.entry((tx.ring, tx.slot)).or_default();
        match (&tx.effect, inst) {
            (TransferEffect::Expect(bytes), PtxInst::MbarArrive {
                expect_tx: Some(Operand::Imm(observed)), ..
            }) if observed.bits() == *bytes * if tx.paired { 2 } else { 1 } => {
                *balance += i128::from(*bytes);
            }
            (TransferEffect::Load { parameter, sites, boxes, multicast, byte_extent },
                PtxInst::TmaLoad { map, coords, cta_group_2, peers, gather4: false, .. })
                if *sites > 0 && *boxes > 0 && *cta_group_2 == tx.paired && peers.is_some() == *multicast
                    && maps.get(map.as_str()).copied() == Some(parameter.as_str()) =>
            {
                let moved = box_bytes(parameter, coords.len())?.checked_mul(u64::from(*boxes));
                if moved != Some(*byte_extent) {
                    return Err(format!("ring {} needs {byte_extent} bytes from {parameter}, got {moved:?}", tx.ring));
                }
                site += 1;
                if site < *sites { continue; }
                *balance -= i128::from(*byte_extent);
                site = 0;
            }
            _ => return Err(format!("operation disagrees with scheduled transaction {tx:?}")),
        }
        event = events.next();
    }
    if event.is_some() || credits.values().any(|&bytes| bytes != 0) {
        return Err("scheduled tensor transfers do not retire their byte counts".into());
    }
    Ok(())
}

/// Whether each transaction producer among `rings` (a TMA producer's, or a staged ring's fetching lanes' where TMA loads
/// beside them) expects the bytes its loads move, each its map's box (`box_bytes` of the parameter it was read from).
fn expected_bytes(
    stmts: &[PtxStmt],
    rings: &[Ring],
    box_bytes: &dyn Fn(&str, usize) -> Result<u64, String>,
) -> Result<(), String> {
    for ring in rings {
        let Ring::WarpSpecialized(side) = ring else { continue };
        let expected = match &side.role {
            WsRole::Producer { arrival: OwnedArrival::Transactions(expected), .. } => expected,
            WsRole::Fetch { beside: Some(expected), .. } => expected,
            _ => continue,
        };
        let template = ws_side(side)?;
        let (loop_start, loop_end, issue_span) = matched_with_issue(stmts, &template, &mut RingEffects::default())?;
        let span = issue_span.unwrap_or((loop_start, loop_end));
        let (rank0, rank1) =
            transaction_bytes(stmts, loop_start, span, template.cluster_peer.is_some(), box_bytes)
                .map_err(|why| format!("{}: {why}", template.name))?;
        let want = u64::from(*expected);
        if rank0 != want || rank1 != want {
            return Err(format!(
                "{}: its loads move ({rank0}, {rank1}) bytes across cluster ranks, its producer expects {expected}",
                template.name,
            ));
        }
    }
    Ok(())
}

/// A cluster issue is a forward-only decision on the hardware CTA rank.
/// Resolve the predicate and mask by their dominating definitions. Both
/// ranks must agree on the recipients of every reachable multicast.
struct ClusterIssue<'a> {
    kernel: &'a [PtxStmt],
    entry: usize,
}

impl ClusterIssue<'_> {
    fn definition(&self, name: &Reg, before: usize, opcode: ScalarOp) -> Result<(usize, &[Operand]), String> {
        let mut writes = self.kernel.iter().enumerate().filter(|(_, stmt)| {
            matches!(stmt, PtxStmt::Op { inst, .. } if defines(inst, name.as_str()))
        });
        if let Some((at, PtxStmt::Op { guard: None, inst: PtxInst::Scalar { op, srcs, .. } })) = writes.next()
            && *op == opcode && at < before && writes.next().is_none()
            && !bypassed(self.kernel, at, self.entry)
        {
            return Ok((at, srcs));
        }
        Err(format!("cluster operand {name} needs a unique dominating {opcode:?}"))
    }

    fn rank_op(&self, dst: &Reg, opcode: ScalarOp, rhs: u64) -> Result<(), String> {
        let (at, operands) = self.definition(dst, self.entry, opcode)?;
        if let [Operand::Reg(rank), Operand::Imm(value)] = operands
            && value.bits() == rhs
            && matches!(self.definition(rank, at, ScalarOp::MovU32)?.1,
                [Operand::Special(SpecialReg::ClusterCtaRank)])
        {
            return Ok(());
        }
        Err(format!("{dst} is not derived from the CTA rank"))
    }

    fn loads(&self, span: &[PtxStmt], rank: usize) -> Result<Vec<(usize, bool)>, String> {
        let mut loads = Vec::new();
        let mut pc = 0;
        while let Some(stmt) = span.get(pc) {
            match stmt {
                PtxStmt::Label(_) => {}
                PtxStmt::Op { guard, inst: PtxInst::Bra { target } } => {
                    let dest = span.iter().position(|s| matches!(s, PtxStmt::Label(l) if l == target))
                        .filter(|&p| p > pc).ok_or("branch leaves or repeats a cluster issue")?;
                    let taken = if let Some(g) = guard {
                        self.rank_op(&g.pred, ScalarOp::SetpEqU32, 0)?;
                        (rank == 0) != g.negated
                    } else {
                        true
                    };
                    if taken { pc = dest; continue; }
                }
                PtxStmt::Op { guard: None, inst: PtxInst::TmaLoad { peers, .. } } => {
                    if let Some(mask) = peers {
                        let Operand::Reg(reg) = mask else { return Err("missing cluster mask register".into()) };
                        let (_, operands) = self.definition(reg, self.entry, ScalarOp::MovU16)?;
                        if !matches!(operands, [Operand::Imm(bits)] if bits.bits() == 0b11) {
                            return Err("multicast mask does not cover both ranks".into());
                        }
                    }
                    loads.push((pc, peers.is_some()));
                }
                PtxStmt::Op { guard: None, .. } => {}
                _ => return Err("conditional operation in a cluster issue".into()),
            }
            pc += 1;
        }
        Ok(loads)
    }
}

/// The bytes the TMA loads within `span` bring each rank's slot `(rank0, rank1)`, each its map's
/// box (`box_bytes` of the parameter it was read from, at the load's dimensionality). For a cluster
/// multicast producer, only executed loads contribute to the destination ranks.
fn transaction_bytes(
    stmts: &[PtxStmt],
    loop_start: usize,
    (start, end): (usize, usize),
    cluster_mcast: bool,
    box_bytes: &dyn Fn(&str, usize) -> Result<u64, String>,
) -> Result<(u64, u64), String> {
    let load_bytes = |stmt: &PtxStmt| -> Result<u64, String> {
        let PtxStmt::Op { inst: PtxInst::TmaLoad { map, coords, gather4, .. }, .. } = stmt else {
            return Ok(0);
        };
        let param = map_parameter(stmts, loop_start, map.as_str())?;
        let dim = if *gather4 { 2 } else { coords.len() };
        let mut bytes = box_bytes(&param, dim)?;
        if *gather4 {
            bytes = bytes.checked_mul(4).ok_or_else(|| "its loads' bytes overflow".to_owned())?;
        }
        Ok(bytes)
    };
    if !cluster_mcast {
        let moved = stmts[start..=end].iter().try_fold(0u64, |acc, stmt| {
            acc.checked_add(load_bytes(stmt)?).ok_or_else(|| "its loads' bytes overflow".to_owned())
        })?;
        return Ok((moved, moved));
    }
    let span = &stmts[start..=end];
    let issue = ClusterIssue { kernel: stmts, entry: loop_start };
    let mut moved = [0u64; 2];
    for rank in 0..2 {
        for (index, multicast) in issue.loads(span, rank)? {
            let bytes = load_bytes(&span[index])?;
            for (recipient, total) in moved.iter_mut().enumerate() {
                if recipient == rank || multicast {
                    *total = total.checked_add(bytes).ok_or("transaction byte count overflow")?;
                }
            }
        }
    }
    Ok((moved[0], moved[1]))
}

/// The parameter the tensor map in `register` was read from, for a producer whose loop starts at `start`: the
/// register's only writes in the kernel are `mov.u64 r, <param>` and `cvta.param.u64 r, r`, in that order, both before
/// the loop, and no branch passes them on the way to it.
fn map_parameter(stmts: &[PtxStmt], start: usize, register: &str) -> Result<String, String> {
    let writes: Vec<usize> =
        (0..stmts.len()).filter(|&i| matches!(&stmts[i], PtxStmt::Op { inst, .. } if defines(inst, register))).collect();
    let param = match writes[..] {
        [read, converted] if converted < start && !bypassed(stmts, read, start) && !bypassed(stmts, converted, start) => {
            let cvta = matches!(&stmts[converted], PtxStmt::Op { guard: None, inst: PtxInst::Scalar {
                op: ScalarOp::CvtaParamU64, srcs, ..
            } } if matches!(srcs.as_slice(), [Operand::Reg(src)] if src.as_str() == register));
            match &stmts[read] {
                PtxStmt::Op { guard: None, inst: PtxInst::Scalar { op: ScalarOp::MovU64, srcs, .. } } if cvta => {
                    match srcs.as_slice() {
                        [Operand::Symbol(param)] => Some(param.clone()),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        _ => None,
    };
    param.ok_or_else(|| format!("its tensor map {register} is not read from one parameter alone before its loop"))
}

/// One element of a ring's template.
enum Item {
    /// A statement the ring prints, exactly.
    Stmt(Box<PtxStmt>),
    /// A copy stage or a tensor transfer into the current barrier generation.
    Issue { loads: bool, cluster_mcast: bool },
    /// Steady-state preparation of an interleaved `cp.async` ring: runs after `wait_group` and `bar.sync 0`
    /// even while draining (`%p_pref == false`), so all `cp.async` and shared-memory writes must be unreachable
    /// when `%p_pref` is false.
    SteadyPrep,
    /// Steady-state compute of an interleaved `cp.async` ring: computes the ready slot while optionally issuing
    /// `cp.async` into the next refill slot, so every `cp.async` must be unreachable when `%p_pref` is false.
    SteadyCompute,
    /// What a step computes from its slot: no synchronization at all.
    Compute,
    /// The asynchronous products of a Hopper step (`wgmma`), between `wgmma.fence` and their commit: one at least,
    /// with the register arithmetic of their descriptors, unconditional and straight through.
    Multiply,
    /// What a Hopper step does once its slot is free: register arithmetic, loads from global memory (its scales) and
    /// branches of its own, never a product or an access to shared memory, where the freed slot lies.
    After,
}

/// A ring's protocol as its statements: the template, whether its barriers are mbarriers (whose phases never
/// restart), and the counters a start before it must have set.
struct Template {
    name: String,
    items: Vec<Item>,
    /// The registers its template reads that the kernel set before it (its steps' bound, the slots' base, its
    /// barriers): no stage may write them either.
    inputs: Vec<String>,
    mbarriers: bool,
    started_before: &'static [&'static str],
    /// Whether its template guards on `%p_t0`, which must say the thread is the block's first.
    elected: bool,
    /// Whether the template guards per-warpgroup empty-barrier releases on `%p_rel` (`%r_twg < 1`).
    rel_wg: bool,
    /// Cluster peer address and any rank-dependent release.
    cluster_peer: Option<(String, bool)>,
    /// Whether its template guards on `%r_tid` for inline warp-0 `elect.sync`, so `%r_tid` must read `%tid.x`.
    reads_tid: bool,
}

/// `lines` as template statements, with `Issue` and `Compute` where a line names them.
fn template(
    name: String,
    inputs: Vec<String>,
    mbarriers: bool,
    started_before: &'static [&'static str],
    rel_wg: bool,
    cluster_peer: Option<(String, bool)>,
    lines: &[String],
) -> Result<Template, String> {
    let cluster_mcast = cluster_peer.is_some();
    let items: Vec<Item> = lines
        .iter()
        .map(|line| Ok(match line.as_str() {
            "<issue>" => Item::Issue { loads: false, cluster_mcast: false },
            "<load>" => Item::Issue { loads: true, cluster_mcast },
            "<steady_prep>" => Item::SteadyPrep,
            "<steady_compute>" => Item::SteadyCompute,
            "<compute>" => Item::Compute,
            "<multiply>" => Item::Multiply,
            "<after>" => Item::After,
            text => Item::Stmt(Box::new(stmt_of(text)?)),
        }))
        .collect::<Result<_, String>>()?;
    let elected = items.iter().any(|item| {
        matches!(item, Item::Stmt(stmt) if matches!(&**stmt, PtxStmt::Op { guard: Some(g), .. } if g.pred.as_str() == "%p_t0"))
    });
    let reads_tid = items.iter().any(|item| {
        matches!(item, Item::Stmt(stmt) if matches!(&**stmt, PtxStmt::Op { inst: PtxInst::ElectSync { .. }, .. }))
    });
    Ok(Template { name, items, inputs, mbarriers, started_before, elected, rel_wg, cluster_peer, reads_tid })
}

/// A pipelined `cp.async` ring's template (`emit_pipelined_mma_sync_k_loop`).
fn pipelined(ring: &RingSkeleton) -> Result<Template, String> {
    let RingSkeleton { tag, stages, stride, kt, refills, interleaved } = ring;
    let lines: Vec<String> = if *stages >= 3 && *refills {
        let prefill = stages - 1;
        let warm_label = if *interleaved { format!("L_WARM_{tag}") } else { format!("L_ISSUE_{tag}") };
        let mut lines = vec![
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_pstage, 0;".into(),
            "mov.u32 %r_pk, 0;".into(),
            "mov.u32 %r_kidx, 0;".into(),
            format!("setp.eq.u32 %p_kdone, {kt}, 0;"),
            format!("@%p_kdone bra L_K_DONE_{tag};"),
            format!("L_K_LOOP_{tag}:"),
            format!("setp.lt.u32 %p_kdone, %r_pk, {prefill};"),
            format!("@%p_kdone bra {warm_label};"),
            format!("cp.async.wait_group {};", stages - 2),
            "bar.sync 0;".into(),
        ];
        let push_commit = |lines: &mut Vec<String>| {
            lines.extend([
                format!("L_REF_COM_{tag}:"),
                "cp.async.commit_group;".into(),
                "add.u32 %r_pstage, %r_pstage, 1;".into(),
                format!("setp.eq.u32 %p_wrap, %r_pstage, {stages};"),
                "@%p_wrap mov.u32 %r_pstage, 0;".into(),
                "add.u32 %r_pk, %r_pk, 1;".into(),
            ]);
        };
        let push_step_stage = |lines: &mut Vec<String>| {
            lines.extend([
                "add.u32 %r_stage, %r_stage, 1;".into(),
                format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"),
                "@%p_wrap mov.u32 %r_stage, 0;".into(),
                "add.u32 %r_kidx, %r_kidx, 1;".into(),
            ]);
        };
        if *interleaved {
            lines.extend([
                format!("setp.lt.u32 %p_pref, %r_pk, {kt};"),
                format!("mad.lo.u32 %r_psbase, %r_pstage, {stride}, %r_smem;"),
                "<steady_prep>".into(),
                format!("mad.lo.u32 %r_sbase, %r_stage, {stride}, %r_smem;"),
                "<steady_compute>".into(),
            ]);
            push_step_stage(&mut lines);
            lines.extend([
                format!("bra L_REF_COM_{tag};"),
                format!("L_WARM_{tag}:"),
                format!("setp.lt.u32 %p_pref, %r_pk, {kt};"),
                format!("@!%p_pref bra L_REF_COM_{tag};"),
                format!("mad.lo.u32 %r_psbase, %r_pstage, {stride}, %r_smem;"),
                "<issue>".into(),
            ]);
            push_commit(&mut lines);
        } else {
            lines.extend([
                format!("L_ISSUE_{tag}:"),
                format!("setp.lt.u32 %p_pref, %r_pk, {kt};"),
                format!("@!%p_pref bra L_REF_COM_{tag};"),
                format!("mad.lo.u32 %r_psbase, %r_pstage, {stride}, %r_smem;"),
                "<issue>".into(),
            ]);
            push_commit(&mut lines);
            lines.extend([
                format!("@%p_kdone bra L_K_NEXT_{tag};"),
                format!("mad.lo.u32 %r_sbase, %r_stage, {stride}, %r_smem;"),
                "<compute>".into(),
            ]);
            push_step_stage(&mut lines);
            lines.push(format!("L_K_NEXT_{tag}:"));
        }
        lines.extend([
            format!("setp.lt.u32 %p_kdone, %r_kidx, {kt};"),
            format!("@%p_kdone bra L_K_LOOP_{tag};"),
            format!("L_K_DONE_{tag}:"),
            "bar.sync 0;".into(),
        ]);
        lines
    } else if *stages > 1 {
        let mut lines = vec![
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_pstage, 0;".into(),
            "mov.u32 %r_pk, 0;".into(),
            format!("L_PRE_{tag}:"),
            format!("setp.ge.u32 %p_kdone, %r_pk, {stages};"),
            format!("@%p_kdone bra L_PRE_DONE_{tag};"),
            format!("setp.lt.u32 %p_pref, %r_pk, {kt};"),
            format!("@!%p_pref bra L_PRE_COM_{tag};"),
            format!("mad.lo.u32 %r_psbase, %r_pstage, {stride}, %r_smem;"),
            "<issue>".into(),
            format!("L_PRE_COM_{tag}:"),
            "cp.async.commit_group;".into(),
            "add.u32 %r_pstage, %r_pstage, 1;".into(),
            "add.u32 %r_pk, %r_pk, 1;".into(),
            format!("bra L_PRE_{tag};"),
            format!("L_PRE_DONE_{tag}:"),
            "mov.u32 %r_kidx, 0;".into(),
            format!("L_K_LOOP_{tag}:"),
            format!("setp.ge.u32 %p_kdone, %r_kidx, {kt};"),
            format!("@%p_kdone bra L_K_DONE_{tag};"),
            format!("mad.lo.u32 %r_sbase, %r_stage, {stride}, %r_smem;"),
            format!("cp.async.wait_group {};", stages - 1),
            "bar.sync 0;".into(),
            "<compute>".into(),
            "bar.sync 0;".into(),
        ];
        if *refills {
            lines.extend([
                format!("add.u32 %r_pk, %r_kidx, {stages};"),
                format!("setp.lt.u32 %p_pref, %r_pk, {kt};"),
                format!("@!%p_pref bra L_REF_COM_{tag};"),
                "<issue>".into(),
                format!("L_REF_COM_{tag}:"),
            ]);
        }
        lines.extend([
            "cp.async.commit_group;".into(),
            "add.u32 %r_stage, %r_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"),
            "@%p_wrap mov.u32 %r_stage, 0;".into(),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            format!("bra L_K_LOOP_{tag};"),
            format!("L_K_DONE_{tag}:"),
        ]);
        lines
    } else {
        vec![
            "mov.u32 %r_kidx, 0;".into(),
            format!("L_K_LOOP_{tag}:"),
            format!("setp.ge.u32 %p_kdone, %r_kidx, {kt};"),
            format!("@%p_kdone bra L_K_DONE_{tag};"),
            format!("mad.lo.u32 %r_psbase, %r_stage, {stride}, %r_smem;"),
            "<issue>".into(),
            "cp.async.commit_group;".into(),
            format!("mad.lo.u32 %r_sbase, %r_stage, {stride}, %r_smem;"),
            "cp.async.wait_group 0;".into(),
            "bar.sync 0;".into(),
            "<compute>".into(),
            "bar.sync 0;".into(),
            "add.u32 %r_stage, %r_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"),
            "@%p_wrap mov.u32 %r_stage, 0;".into(),
            "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            format!("bra L_K_LOOP_{tag};"),
            format!("L_K_DONE_{tag}:"),
        ]
    };
    let started: &'static [&'static str] = if *stages > 1 { &[] } else { &["%r_stage", "%r_par"] };
    template(format!("ring {tag}"), vec![kt.clone(), "%r_smem".into()], false, started, false, None, &lines)
}

/// The step of a warp-specialized side: the next slot, and the next phase where the slots wrap.
fn ws_step(stages: u32) -> [String; 4] {
    [
        "add.u32 %r_stage, %r_stage, 1;".into(),
        format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"),
        "@%p_wrap mov.u32 %r_stage, 0;".into(),
        "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
    ]
}

/// A turn's selection of its full barriers into `full`: its warpgroup's, `turns.full[counter % 2]`.
fn turn_select(turns: &OwnedTurns, full: &str) -> [String; 3] {
    let OwnedTurns { counter, full: [even, odd], .. } = turns;
    [
        format!("and.b32 %r_owner, {counter}, 1;"),
        "setp.eq.u32 %p_owner, %r_owner, 1;".into(),
        format!("selp.u32 {full}, {odd}, {even}, %p_owner;"),
    ]
}

/// A warp-specialized side's template (`WsRing::consume`, `WsRing::produce`).
fn ws_side(side: &WsSide) -> Result<Template, String> {
    let WsSide { stages, stride, full, empty, wait, arrive, cluster_peer, turns, role } = side;
    let mut lines: Vec<String> = Vec::new();
    // The arrival on its CTA's empty barrier that frees the slot whose barrier lies `at` past the empty ones, where
    // `guard` holds.
    let free = |at: &str, guard: &str| -> Vec<String> {
        vec![format!("{guard}add.u32 %r_fbar, {empty}, {at};"), format!("{guard}{arrive} [%r_fbar];")]
    };
    // Per-warpgroup arrival freeing a WGMMA slot at `at` under `pred` (and cluster peer's when in a 2-CTA cluster).
    let free_wgmma = |at: &str, pred: &str| -> Vec<String> {
        let mut out = vec![format!("@{pred} add.u32 %r_fbar, {empty}, {at};"), format!("@{pred} {arrive} [%r_fbar];")];
        if let Some((peer, leader_only)) = cluster_peer.as_ref() {
            let remote_pred = if *leader_only {
                out.push(format!("and.pred %p_wrap, {pred}, %p_peer;"));
                "%p_wrap"
            } else {
                pred
            };
            out.push(format!("@{remote_pred} cvt.u64.u32 %rd_pbar, %r_fbar;"));
            out.push(format!("@{remote_pred} mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, {peer};"));
            out.push(format!(
                "@{remote_pred} mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%rd_pbar];"
            ));
        }
        out
    };
    // Per-warpgroup arrival freeing the slot its walk holds (`%r_hoff`), where its `steps` are not 0.
    let free_held = |steps: &str| -> Vec<String> {
        let mut lines = vec![format!("setp.ne.u32 %p_held, {steps}, 0;"), "and.pred %p_held, %p_held, %p_rel;".into()];
        lines.extend(free_wgmma("%r_hoff", "%p_held"));
        lines
    };
    let name = match role {
        WsRole::Consumer(consumed) => {
            if let Some(turns) = turns {
                lines.extend(turn_select(turns, full));
                lines.push(format!("setp.ne.u32 %p_wrap, {}, 0;", turns.counter));
                let steps = if let Some((count, stride)) = turns.splits {
                    lines.extend([
                        format!("sub.u32 %r_tkt, %r_work_idx, {stride};"),
                        format!("rem.u32 %r_tkt, %r_tkt, {count};"),
                        "setp.lt.u32 %p_kempty, %r_tkt, %r_krem;".into(),
                        "selp.u32 %r_tkt, 1, 0, %p_kempty;".into(),
                        "add.u32 %r_tkt, %r_tkt, %r_kper;".into(),
                    ]);
                    "%r_tkt"
                } else {
                    "%r_kt"
                };
                lines.extend([
                    format!("rem.u32 %r_tkt, {steps}, {stages};"),
                    "@%p_wrap add.u32 %r_stage, %r_stage, %r_tkt;".into(),
                    format!("rem.u32 %r_stage, %r_stage, {stages};"),
                ]);
            }
            lines.extend([
                "mov.u32 %r_kidx, 0;".into(),
                "L_WS_CK:".into(),
                "setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into(),
                "@%p_kdone bra L_WS_CK_DONE;".into(),
                format!("mad.lo.u32 %r_sbase, %r_stage, {stride}, %r_smem;"),
                "shl.b32 %r_boff, %r_stage, 3;".into(),
                format!("add.u32 %r_fbar, {full}, %r_boff;"),
            ]);
            if turns.is_some() {
                lines.extend(["shr.u32 %r_par, %r_fpar_mask, %r_stage;".into(), "and.b32 %r_par, %r_par, 1;".into()]);
            }
            lines.extend([
                "L_WS_SPIN_F:".into(),
                format!("{wait} %p_wait, [%r_fbar], %r_par;"),
                "@!%p_wait bra L_WS_SPIN_F;".into(),
            ]);
            match *consumed {
                Consumed::Synchronously { async_writes } => {
                    let (id, threads) = CONSUMERS;
                    lines.push("<compute>".into());
                    if async_writes {
                        lines.push("fence.proxy.async.shared::cta;".into());
                    }
                    lines.extend([format!("barrier.sync {id}, {threads};"), "@!%p_t0 bra L_WS_SKIP_E;".into()]);
                    lines.extend(free("%r_boff", ""));
                    lines.push("L_WS_SKIP_E:".into());
                }
                Consumed::Wgmma { copied, in_flight } => {
                    if copied {
                        lines.push("fence.proxy.async.shared::cta;".into());
                    }
                    lines.extend([
                        "wgmma.fence.sync.aligned;".into(),
                        "<multiply>".into(),
                        "wgmma.commit_group.sync.aligned;".into(),
                    ]);
                    if in_flight {
                        lines.push("wgmma.wait_group.sync.aligned 1;".into());
                        lines.extend(free_held("%r_kidx"));
                        lines.push("mov.u32 %r_hoff, %r_boff;".into());
                    } else {
                        lines.push("wgmma.wait_group.sync.aligned 0;".into());
                        lines.extend(free_wgmma("%r_boff", "%p_rel"));
                        lines.push("<after>".into());
                    }
                }
            }
            if turns.is_some() {
                lines.extend([
                    "mov.u32 %r_bit, 1;".into(),
                    "shl.b32 %r_bit, %r_bit, %r_stage;".into(),
                    "xor.b32 %r_fpar_mask, %r_fpar_mask, %r_bit;".into(),
                    "add.u32 %r_stage, %r_stage, 1;".into(),
                    format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"),
                    "@%p_wrap mov.u32 %r_stage, 0;".into(),
                ]);
            } else {
                lines.extend(ws_step(*stages));
            }
            lines.extend(["add.u32 %r_kidx, %r_kidx, 1;".into(), "bra L_WS_CK;".into(), "L_WS_CK_DONE:".into()]);
            if let Consumed::Wgmma { in_flight: true, .. } = consumed {
                lines.push("wgmma.wait_group.sync.aligned 0;".into());
                lines.extend(free_held("%r_kt"));
            }
            "ring side L_WS_CK".to_owned()
        }
        WsRole::Producer { role, k_loop, done, arrival } => {
            if let Some(turns) = turns {
                lines.extend(turn_select(turns, full));
            }
            lines.extend([
                "mov.u32 %r_kidx, 0;".into(),
                format!("{k_loop}:"),
                "setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into(),
                format!("@%p_kdone bra {done};"),
                "shl.b32 %r_boff, %r_stage, 3;".into(),
                format!("add.u32 %r_pbar, {empty}, %r_boff;"),
                "xor.b32 %r_epar, %r_par, 1;".into(),
                format!("L_{role}_SPIN_E:"),
                format!("{wait} %p_wait, [%r_pbar], %r_epar;"),
                format!("@!%p_wait bra L_{role}_SPIN_E;"),
                format!("mad.lo.u32 %r_psbase, %r_stage, {stride}, %r_smem;"),
            ]);
            match arrival {
                OwnedArrival::Transactions(bytes) => lines.extend([
                    format!("add.u32 %r_pbar, {full}, %r_boff;"),
                    format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_pbar], {bytes};"),
                    "<load>".into(),
                ]),
                OwnedArrival::Copies { arrive: copies_arrive, proxied } => {
                    let fence = "fence.proxy.async.shared::cta;".to_owned();
                    lines.extend(proxied.then(|| fence.clone()));
                    lines.extend(["<issue>".into(), format!("add.u32 %r_pbar, {full}, %r_boff;"), format!("{copies_arrive} [%r_pbar];")]);
                    lines.extend(proxied.then_some(fence));
                    lines.push(format!("{arrive} [%r_pbar];"));
                }
            }
            lines.extend(ws_step(*stages));
            lines.extend(["add.u32 %r_kidx, %r_kidx, 1;".into(), format!("bra {k_loop};")]);
            format!("ring side {k_loop}")
        }
        WsRole::Fetch { role, k_loop, done, rows, free, beside } => {
            if let Some(turns) = turns {
                lines.extend(turn_select(turns, full));
            }
            lines.extend([
                "mov.u32 %r_kidx, 0;".into(),
                format!("{k_loop}:"),
                "setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into(),
                format!("@%p_kdone bra {done};"),
                "shl.b32 %r_boff, %r_stage, 3;".into(),
                format!("add.u32 %r_pbar, {free}, %r_boff;"),
                "xor.b32 %r_epar, %r_par, 1;".into(),
                format!("L_{role}_SPIN_E:"),
                format!("{wait} %p_wait, [%r_pbar], %r_epar;"),
                format!("@!%p_wait bra L_{role}_SPIN_E;"),
                format!("mad.lo.u32 %r_psbase, %r_stage, {stride}, %r_smem;"),
            ]);
            if let Some(bytes) = beside {
                lines.extend([
                    format!("add.u32 %r_pbar, {full}, %r_boff;"),
                    "setp.lt.u32 %p_wrap, %r_tid, 32;".into(),
                    format!("@!%p_wrap bra L_{role}_ISSUED;"),
                    "bar.warp.sync 0xffffffff;".into(),
                    "elect.sync _|%p_wrap, 0xffffffff;".into(),
                    format!("@!%p_wrap bra L_{role}_ISSUED;"),
                    format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_pbar], {bytes};"),
                    "<load>".into(),
                    format!("L_{role}_ISSUED:"),
                    "bar.warp.sync 0xffffffff;".into(),
                ]);
            }
            lines.extend([
                "<issue>".into(),
                format!("add.u32 %r_pbar, {rows}, %r_boff;"),
                "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_pbar];".into(),
                format!("{arrive} [%r_pbar];"),
            ]);
            lines.extend(ws_step(*stages));
            lines.extend(["add.u32 %r_kidx, %r_kidx, 1;".into(), format!("bra {k_loop};")]);
            format!("ring side {k_loop}")
        }
        WsRole::Settle { role, k_loop, done, rows, moved } => {
            if let Some(turns) = turns {
                lines.extend(turn_select(turns, full));
            }
            lines.extend([
                "mov.u32 %r_kidx, 0;".into(),
                format!("{k_loop}:"),
                "setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into(),
                format!("@%p_kdone bra {done};"),
                "shl.b32 %r_boff, %r_stage, 3;".into(),
                format!("add.u32 %r_fbar, {rows}, %r_boff;"),
                format!("L_{role}_SPIN_R:"),
                format!("{wait} %p_wait, [%r_fbar], %r_par;"),
                format!("@!%p_wait bra L_{role}_SPIN_R;"),
            ]);
            if moved.is_some() {
                lines.extend([
                    format!("add.u32 %r_pbar, {empty}, %r_boff;"),
                    "xor.b32 %r_epar, %r_par, 1;".into(),
                    format!("L_{role}_SPIN_E:"),
                    format!("{wait} %p_wait, [%r_pbar], %r_epar;"),
                    format!("@!%p_wait bra L_{role}_SPIN_E;"),
                ]);
            }
            let fence = "fence.proxy.async.shared::cta;".to_owned();
            lines.extend([fence.clone(), format!("mad.lo.u32 %r_sbase, %r_stage, {stride}, %r_smem;")]);
            lines.extend(["<compute>".into(), fence]);
            if let Some(moved) = moved {
                lines.extend([format!("add.u32 %r_pbar, {moved}, %r_boff;"), format!("{arrive} [%r_pbar];")]);
            }
            lines.extend([format!("add.u32 %r_fbar, {full}, %r_boff;"), format!("{arrive} [%r_fbar];")]);
            lines.extend(ws_step(*stages));
            lines.extend(["add.u32 %r_kidx, %r_kidx, 1;".into(), format!("bra {k_loop};")]);
            format!("ring side {k_loop}")
        }
    };
    let mut inputs = vec!["%r_kt".into(), "%r_smem".into(), full.clone(), empty.clone()];
    if let Some(turns) = turns {
        inputs.extend([turns.counter.clone(), turns.full[0].clone(), turns.full[1].clone()]);
        if turns.splits.is_some() {
            inputs.extend(["%r_work_idx".into(), "%r_kper".into(), "%r_krem".into()]);
        }
    }
    match role {
        WsRole::Fetch { rows, free, .. } => inputs.extend([rows.clone(), free.clone()]),
        WsRole::Settle { rows, moved, .. } => inputs.extend(std::iter::once(rows.clone()).chain(moved.clone())),
        WsRole::Consumer(_) | WsRole::Producer { .. } => {}
    }
    // A consumer taking turns carries both its next slot and its per-slot phases across tiles.
    let started: &'static [&'static str] = match (role, turns) {
        (WsRole::Consumer(_), Some(_)) => &["%r_stage", "%r_fpar_mask"],
        _ => &["%r_stage", "%r_par"],
    };
    let rel_wg = matches!(role, WsRole::Consumer(Consumed::Wgmma { .. }));
    template(name, inputs, true, started, rel_wg, cluster_peer.clone(), &lines)
}

/// Site identities in the verified input. Only the protocol's own
/// statements are cuts. An issue or compute region remains optimizable.
#[derive(Default)]
pub(crate) struct RingEffects {
    pub required: BTreeSet<usize>,
}

pub(crate) fn check_rings(stmts: &[PtxStmt], rings: &[Ring]) -> Result<RingEffects, String> {
    for ring in rings {
        if let Ring::WarpSpecialized(side) = ring
            && side.turns.is_some()
            && matches!(side.role, WsRole::Consumer(_))
            && side.stages > TURN_SLOTS
        {
            return Err(format!(
                "a consumer taking turns keeps {} slots' phases in a mask of {TURN_SLOTS} bits",
                side.stages
            ));
        }
    }
    let templates: Vec<Template> = rings
        .iter()
        .filter_map(|ring| match ring {
            Ring::Pipelined(ring) => Some(pipelined(ring)),
            Ring::WarpSpecialized(side) => Some(ws_side(side)),
            Ring::Scheduled(_) => None,
        })
        .collect::<Result<_, _>>()?;
    let mut effects = RingEffects::default();
    if templates.is_empty() { return Ok(effects); }
    let spans = templates.iter().map(|t| {
        let (start, end, _) = matched_with_issue(stmts, t, &mut effects)?;
        Ok::<_, String>((start, end))
    }).collect::<Result<Vec<_>, _>>()?;
    let mbarrier_spans: Vec<(usize, usize)> =
        templates.iter().zip(&spans).filter(|(t, _)| t.mbarriers).map(|(_, &span)| span).collect();
    let edges = back_edges(stmts);
    let inside = |at: usize| spans.iter().any(|&(start, end)| (start..=end).contains(&at));
    // Every label within a ring, its template's and its stages' own, is the kernel's only one of that name and no
    // branch from outside the ring reaches it, so no path enters a ring but at its start.
    for (template, &(start, end)) in templates.iter().zip(&spans) {
        for stmt in &stmts[start..=end] {
            let PtxStmt::Label(label) = stmt else { continue };
            let entered = stmts.iter().enumerate().any(|(at, s)| {
                matches!(s, PtxStmt::Op { inst: PtxInst::Bra { target }, .. } if target == label && !(start..=end).contains(&at))
            });
            let named = stmts.iter().filter(|s| matches!(s, PtxStmt::Label(l) if l == label)).count();
            if entered || named != 1 {
                return Err(format!("{}: its label {label} is entered from outside it", template.name));
            }
        }
    }
    // Outside every ring, a counter is written only by its start, which no loop through an mbarrier ring repeats.
    for (at, stmt) in stmts.iter().enumerate() {
        let PtxStmt::Op { guard, inst } = stmt else { continue };
        if inside(at) {
            continue;
        }
        for counter in COUNTERS {
            if defines(inst, counter) {
                let start = guard.is_none() && is_mov_zero(stmt, counter);
                let repeated = edges.iter().any(|&(head, edge)| {
                    head <= at && at <= edge && mbarrier_spans.iter().any(|&(start, end)| head <= end && start <= edge)
                });
                effects.required.insert(at);
                if !start || repeated {
                    return Err(format!("`{stmt}` writes a ring counter outside its ring"));
                }
            }
        }
    }
    // A side that elects thread 0 reads `%p_t0` as the kernel sets it, alone, from the thread's own index: `%r_tid`
    // read from `%tid.x` and compared with 0, unwritten between, and neither skipped by a branch to the side.
    let thread = stmt_of("mov.u32 %r_tid, %tid.x;")?;
    let first = stmt_of("setp.eq.u32 %p_t0, %r_tid, 0;")?;
    let writes = |register: &str| -> Vec<usize> {
        (0..stmts.len()).filter(|&at| matches!(&stmts[at], PtxStmt::Op { inst, .. } if defines(inst, register))).collect()
    };
    for (at, stmt) in stmts.iter().enumerate() {
        if let PtxStmt::Op { inst: PtxInst::Scalar { dst, .. }, .. } = stmt
            && matches!(dst.as_str(), "%r_tid" | "%p_t0" | "%r_twg" | "%p_rel")
        {
            effects.required.insert(at);
        }
    }
    let bypassed = |from: usize, to: usize| bypassed(stmts, from, to);
    for (template, &(start, end)) in templates.iter().zip(&spans) {
        if template.reads_tid {
            let tid_writes = writes("%r_tid");
            let valid_tid = tid_writes.iter().all(|&at| at >= end || stmts[at] == thread)
                && tid_writes.iter().rev().find(|&&at| at < start).is_some_and(|&read| !bypassed(read, start));
            if !valid_tid {
                return Err(format!("{}: %r_tid is not the thread's index", template.name));
            }
        }
        if !template.elected {
            continue;
        }
        let sets = writes("%p_t0");
        let elected = sets.iter().all(|&at| stmts[at] == first)
            && sets.iter().rev().find(|&&at| at < start).is_some_and(|&set| {
                let read = writes("%r_tid").into_iter().rfind(|&at| at < set);
                read.is_some_and(|read| stmts[read] == thread && !bypassed(read, start) && !bypassed(set, start))
            });
        if !elected {
            return Err(format!("{}: %p_t0 is not the block's first thread", template.name));
        }
    }
    // A WGMMA consumer releasing once per warpgroup reads `%r_twg = %r_tid & 127` and `%p_rel = (%r_twg < 1)`, set
    // once from `%r_tid` before the side and never bypassed or overwritten.
    let twg_def = stmt_of("and.b32 %r_twg, %r_tid, 127;")?;
    let rel_def = stmt_of("setp.lt.u32 %p_rel, %r_twg, 1;")?;
    for (template, &(start, _)) in templates.iter().zip(&spans) {
        if !template.rel_wg {
            continue;
        }
        let twg_writes = writes("%r_twg");
        let rel_writes = writes("%p_rel");
        let valid = twg_writes.len() == 1
            && rel_writes.len() == 1
            && stmts[twg_writes[0]] == twg_def
            && stmts[rel_writes[0]] == rel_def
            && twg_writes[0] < rel_writes[0]
            && rel_writes[0] < start
            && !bypassed(twg_writes[0], start)
            && !bypassed(rel_writes[0], start)
            && writes("%r_tid")
                .into_iter()
                .rfind(|&at| at < twg_writes[0])
                .is_some_and(|read| stmts[read] == thread && !bypassed(read, twg_writes[0]));
        if !valid {
            return Err(format!(
                "{}: %p_rel is not the warpgroup's first thread from %r_twg = %r_tid & 127",
                template.name
            ));
        }
    }
    for (template, &(entry, _)) in templates.iter().zip(&spans) {
        if let Some((peer, leader_only)) = &template.cluster_peer {
            let issue = ClusterIssue { kernel: stmts, entry };
            issue.rank_op(&Reg::from(peer.as_str()), ScalarOp::XorB32, 1)?;
            if *leader_only {
                issue.rank_op(&Reg::from("%p_peer"), ScalarOp::SetpNeU32, 0)?;
            }
        }
    }
    // A ring whose template does not start its counters has their start before it, which no branch jumps over.
    for (template, &(start, _)) in templates.iter().zip(&spans) {
        for &counter in template.started_before {
            let found = (0..start).rev().find(|&at| is_mov_zero(&stmts[at], counter));
            if found.is_none_or(|from| bypassed(from, start)) {
                return Err(format!("{}: {counter} has no start before it that every path passes", template.name));
            }
        }
    }
    Ok(effects)
}

type TemplateMatchSpan = (usize, usize, Option<(usize, usize)>);

/// Resolve local control edges bijectively. A branch to a block outside
/// the side still has to use the exit that the caller supplied.
struct LocalEdges<'a> {
    blocks: BTreeSet<&'a str>,
    targets: HashMap<&'a str, &'a str>,
}

impl<'a> LocalEdges<'a> {
    fn matches(&mut self, expected: &'a PtxStmt, actual: &'a PtxStmt) -> bool {
        let (block, target) = match (expected, actual) {
            (PtxStmt::Label(block), PtxStmt::Label(target)) => (block.as_str(), target.as_str()),
            (PtxStmt::Op { guard: a, inst: PtxInst::Bra { target: block } },
             PtxStmt::Op { guard: b, inst: PtxInst::Bra { target } })
                if a == b && self.blocks.contains(block.as_str()) => (block.as_str(), target.as_str()),
            _ => return expected == actual,
        };
        if let Some(&previous) = self.targets.get(block) {
            return previous == target;
        }
        if self.targets.values().any(|&previous| previous == target) {
            return false;
        }
        self.targets.insert(block, target);
        true
    }
}

fn matched_with_issue(
    stmts: &[PtxStmt],
    template: &Template,
    effects: &mut RingEffects,
) -> Result<TemplateMatchSpan, String> {
    // The first concrete operation precedes any open stage. Prefix
    // labels have no semantics independent of their incoming edges.
    let (offset, first) = template.items.iter().enumerate().find_map(|(index, item)| match item {
        Item::Stmt(stmt) if matches!(&**stmt, PtxStmt::Op { .. }) => Some((index, &**stmt)),
        _ => None,
    }).ok_or_else(|| format!("{}: no protocol operation", template.name))?;
    let mut failure = None;
    for (pc, op) in stmts.iter().enumerate() {
        if op != first || effects.required.contains(&pc) {
            continue;
        }
        let Some(start) = pc.checked_sub(offset) else { continue };
        let mut found = RingEffects::default();
        match match_side(stmts, template, start, &mut found) {
            Ok(span) if found.required.is_disjoint(&effects.required) => {
                effects.required.extend(found.required);
                return Ok(span);
            }
            Ok(_) => failure = Some(format!("{}: overlapping protocol events", template.name)),
            Err(why) => failure = Some(why),
        }
    }
    Err(failure.unwrap_or_else(|| format!("{}: missing protocol entry", template.name)))
}

fn match_side(
    stmts: &[PtxStmt],
    template: &Template,
    start: usize,
    effects: &mut RingEffects,
) -> Result<TemplateMatchSpan, String> {
    let name = &template.name;
    let blocks = template.items.iter().filter_map(|item| {
        if let Item::Stmt(stmt) = item && let PtxStmt::Label(block) = &**stmt {
            Some(block.as_str())
        } else {
            None
        }
    }).collect();
    let mut edges = LocalEdges { blocks, targets: HashMap::new() };
    let mut q = start;
    let mut issue_span = None;
    let mut steady_prep_span: Option<(usize, usize)> = None;
    for (i, item) in template.items.iter().enumerate() {
        match item {
            Item::Stmt(expected) => {
                if !stmts.get(q).is_some_and(|op| edges.matches(expected, op)) {
                    let found = stmts.get(q).map_or_else(|| "the kernel's end".to_owned(), |s| format!("`{s}`"));
                    return Err(format!("{name}: `{expected}` expected, {found} printed"));
                }
                effects.required.insert(q);
                q += 1;
            }
            Item::Issue { .. }
            | Item::SteadyPrep
            | Item::SteadyCompute
            | Item::Compute
            | Item::Multiply
            | Item::After => {
                let Some(Item::Stmt(next)) = template.items.get(i + 1) else {
                    return Err(format!("{name}: a stage ends its template"));
                };
                let until = (q..stmts.len()).find(|&j| edges.matches(next, &stmts[j]))
                    .ok_or_else(|| format!("{name}: missing event {next}"))?;
                inert(&stmts[q..until], item, &template.inputs, ClusterIssue { kernel: stmts, entry: start })
                    .map_err(|why| format!("{name}: {why}"))?;
                if matches!(item, Item::Issue { loads: true, .. }) && q < until {
                    issue_span = Some((q, until - 1));
                }
                if matches!(item, Item::SteadyPrep) {
                    steady_prep_span = Some((q, until));
                }
                if matches!(item, Item::SteadyCompute) {
                    let Some((prep_start, prep_end)) = steady_prep_span else {
                        return Err(format!("{name}: steady compute without preceding steady prep"));
                    };
                    check_steady_drain_no_copies(&stmts[prep_start..until], prep_end - prep_start)
                        .map_err(|why| format!("{name}: {why}"))?;
                }
                q = until;
            }
        }
    }
    Ok((start, q - 1, issue_span))
}

/// Proves via monotone CFG dataflow over the combined steady region (`prep`, `%r_sbase` setup,
/// `compute`) that when `%p_pref == false` (the final `stages - 1` drain iterations after `pk >= kt`),
/// no `cp.async` instruction anywhere in `steady` and no `st.shared` in `prep` (such as an unguarded
/// slow-path refill) is reachable. Tracks predicates provably false on every incoming path (starting
/// from `{%p_pref}`, propagated through unguarded `and.pred` and killed on any write).
fn check_steady_drain_no_copies(steady: &[PtxStmt], prep_len: usize) -> Result<(), String> {
    if steady.is_empty() {
        return Ok(());
    }
    let mut labels = HashMap::new();
    for (idx, stmt) in steady.iter().enumerate() {
        if let PtxStmt::Label(label) = stmt
            && labels.insert(label.as_str(), idx).is_some()
        {
            return Err(format!("duplicate label {label} in interleaved steady region"));
        }
    }
    let mut false_at: Vec<Option<BTreeSet<String>>> = vec![None; steady.len()];
    let mut queue = VecDeque::new();
    let push = |pc: usize,
                state: BTreeSet<String>,
                false_at: &mut [Option<BTreeSet<String>>],
                queue: &mut VecDeque<usize>| {
        if pc >= false_at.len() {
            return;
        }
        match &mut false_at[pc] {
            None => {
                false_at[pc] = Some(state);
                queue.push_back(pc);
            }
            Some(existing) => {
                let before = existing.len();
                existing.retain(|p| state.contains(p));
                if existing.len() < before {
                    queue.push_back(pc);
                }
            }
        }
    };
    let mut init = BTreeSet::new();
    init.insert("%p_pref".to_owned());
    push(0, init, &mut false_at, &mut queue);

    while let Some(pc) = queue.pop_front() {
        let cur_false = false_at[pc].clone().unwrap_or_default();
        match &steady[pc] {
            PtxStmt::Label(_) => push(pc + 1, cur_false, &mut false_at, &mut queue),
            PtxStmt::Op { guard, inst } => {
                if let Some(g) = guard
                    && !g.negated
                    && cur_false.contains(g.pred.as_str())
                {
                    push(pc + 1, cur_false, &mut false_at, &mut queue);
                    continue;
                }
                if let PtxInst::Bra { target } = inst {
                    let &dest = labels
                        .get(target.as_str())
                        .ok_or_else(|| format!("steady branch target {target} not in steady region"))?;
                    let always_taken = guard
                        .as_ref()
                        .is_none_or(|g| g.negated && cur_false.contains(g.pred.as_str()));
                    push(dest, cur_false.clone(), &mut false_at, &mut queue);
                    if !always_taken {
                        push(pc + 1, cur_false, &mut false_at, &mut queue);
                    }
                    continue;
                }
                if matches!(inst, PtxInst::CpAsync { .. }) {
                    return Err(format!(
                        "steady stage reaches `{}` when %p_pref is false",
                        steady[pc]
                    ));
                }
                if pc < prep_len && matches!(inst, PtxInst::Store { space: Space::Shared, .. }) {
                    return Err(format!(
                        "steady prep reaches shared store `{}` when %p_pref is false",
                        steady[pc]
                    ));
                }
                let derived_false = if guard.is_none()
                    && let PtxInst::Scalar { op: ScalarOp::AndPred, dst, srcs } = inst
                    && srcs
                        .iter()
                        .any(|op| matches!(op, Operand::Reg(r) if cur_false.contains(r.as_str())))
                {
                    Some(dst.as_str().to_owned())
                } else {
                    None
                };
                let mut next_false = cur_false;
                inst.map_regs(&mut |access, reg: &Reg| {
                    if access != Access::Use {
                        next_false.remove(reg.as_str());
                    }
                });
                if let Some(dst) = derived_false {
                    next_false.insert(dst);
                }
                push(pc + 1, next_false, &mut false_at, &mut queue);
            }
        }
    }
    Ok(())
}

/// Whether a caller's stage (`span`, an `Issue` or a `Compute`) is inert to its ring: it writes none of the ring's
/// registers nor the `inputs` its template reads, branches only to its own labels, and synchronizes not at all, but
/// that an issued stage copies with `cp.async`, or (`loads`) is the unconditional TMA loads, one at least, onto the
/// slot's barrier in `%r_pbar` that complete the transactions its producer expects, straight through.
fn inert(span: &[PtxStmt], stage: &Item, inputs: &[String], issue: ClusterIssue<'_>) -> Result<(), String> {
    let own = |target: &str| span.iter().any(|stmt| matches!(stmt, PtxStmt::Label(l) if l == target));
    let unconditional = || span.iter().all(|stmt| matches!(stmt, PtxStmt::Op { guard: None, inst } if !matches!(inst, PtxInst::Bra { .. })));
    if let Item::Issue { loads: true, cluster_mcast } = stage {
        if !cluster_mcast {
            let loaded = span.iter().any(|stmt| matches!(stmt, PtxStmt::Op { inst: PtxInst::TmaLoad { .. }, .. }));
            if !(unconditional() && loaded) {
                return Err("its producer's loads are not unconditional, straight through and at least one".into());
            }
        } else {
            // Walk the forward CFG independently for both cluster ranks so unreachable multicast
            // loads (e.g. skipped by an unconditional jump) never satisfy `inert`.
            let r0 = issue.loads(span, 0)?;
            let r1 = issue.loads(span, 1)?;
            let mcast_loads = r0.iter().chain(r1.iter()).filter(|&&(_, is_mcast)| is_mcast).count();
            if mcast_loads == 0 {
                return Err("cluster issue has no reachable multicast load".into());
            }
        }
    }
    if let Item::Multiply = stage {
        let multiplied = span.iter().any(|stmt| matches!(stmt, PtxStmt::Op { inst: PtxInst::WgmmaMma { .. }, .. }));
        if !(unconditional() && multiplied) {
            return Err("its products are not unconditional, straight through and at least one".into());
        }
    }
    for stmt in span {
        let PtxStmt::Op { inst, .. } = stmt else { continue };
        let written = RING_REGISTERS.iter().copied().chain(inputs.iter().map(String::as_str)).find(|r| defines(inst, r));
        if let Some(register) = written {
            return Err(format!("its stage's `{stmt}` writes the ring's {register}"));
        }
        let fits = match (stage, inst) {
            (Item::Multiply, inst) => {
                matches!(inst, PtxInst::Scalar { .. } | PtxInst::Pack { .. } | PtxInst::Unpack { .. } | PtxInst::WgmmaMma { .. })
            }
            (Item::After, PtxInst::Bra { target }) => own(target),
            (Item::After, inst) => matches!(
                inst,
                PtxInst::Scalar { .. }
                    | PtxInst::Pack { .. }
                    | PtxInst::Unpack { .. }
                    | PtxInst::Load { space: Space::Global | Space::Cached(_), .. }
            ),
            (_, PtxInst::Bra { target }) => own(target),
            (_, PtxInst::WgmmaMma { .. }) => false,
            (Item::Issue { loads: false, .. } | Item::SteadyPrep | Item::SteadyCompute, PtxInst::CpAsync { .. }) => true,
            (Item::Issue { loads: true, cluster_mcast }, PtxInst::TmaLoad { bar, peers, .. }) => {
                (peers.is_none() || *cluster_mcast)
                    && bar.offset == 0
                    && matches!(&bar.base, Operand::Reg(r) if r.as_str() == "%r_pbar")
            }
            (_, inst) => !synchronizes(inst),
        };
        if !fits {
            return Err(format!("its stage's `{stmt}` is no part of a stage"));
        }
    }
    Ok(())
}

/// Whether `inst` synchronizes threads, orders memory between them or proxies, or ends them: none of which a stage
/// between a ring's events may do.
fn synchronizes(inst: &PtxInst) -> bool {
    inst.is_protocol()
        || matches!(
            inst,
            PtxInst::BarWarpSync { .. }
                | PtxInst::ClusterArrive
                | PtxInst::ClusterWait
                | PtxInst::MapaCluster { .. }
                | PtxInst::WgmmaFence
                | PtxInst::WgmmaCommit
                | PtxInst::WgmmaWait { .. }
                | PtxInst::Tcgen05Alloc { .. }
                | PtxInst::Tcgen05Relinquish { .. }
                | PtxInst::Tcgen05Dealloc { .. }
                | PtxInst::Tcgen05Wait { .. }
                | PtxInst::DependencyWait
                | PtxInst::LaunchDependents
                | PtxInst::ClcIsCanceled { .. }
                | PtxInst::ClcFirstCtaid { .. }
                | PtxInst::AtomGlobalCas { .. }
                | PtxInst::AtomGlobalAddU32 { .. }
                | PtxInst::LoadAcquireU32 { .. }
                | PtxInst::StoreReleaseU32 { .. }
                | PtxInst::RedGlobal { .. }
                | PtxInst::SetMaxNReg { .. }
                | PtxInst::Ret
        )
}

/// Whether a branch before `from` reaches a label after it, up to `to`: a path past the statement at `from`.
fn bypassed(stmts: &[PtxStmt], from: usize, to: usize) -> bool {
    stmts[..from].iter().any(|stmt| {
        matches!(stmt, PtxStmt::Op { inst: PtxInst::Bra { target }, .. }
            if stmts[from + 1..=to].iter().any(|s| matches!(s, PtxStmt::Label(l) if l == target)))
    })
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

fn stmt_of(text: &str) -> Result<PtxStmt, String> {
    let mut stmts = parse_ptx_body(&[text])?;
    if stmts.len() != 1 { return Err("ring event must have exactly one statement".into()); }
    stmts.pop().ok_or_else(|| "empty ring event".into())
}

/// Whether `stmt` is the unguarded `mov.u32 register, 0`.
fn is_mov_zero(stmt: &PtxStmt, register: &str) -> bool {
    matches!(stmt, PtxStmt::Op { guard: None, inst: PtxInst::Scalar { op: ScalarOp::MovU32, dst, srcs } }
        if dst.as_str() == register && matches!(srcs.as_slice(), [Operand::Imm(Imm::Dec(0))]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::gemm::ring::{Arrival, Fetched, RawSlots, Turns, WsRing, emit_pipelined_mma_sync_k_loop};

    fn parsed(text: &[String]) -> Vec<PtxStmt> {
        parse_ptx_body(text).expect("the kernel parses")
    }

    /// A pipelined ring as the engine prints it inside a tile loop, its single-slot form's counters started before it,
    /// each step issuing a predicated pair of copies and computing one add.
    fn pipelined_kernel(stages: u32, steps: Option<u32>) -> (Vec<PtxStmt>, Vec<Ring>) {
        let mut body = vec!["mov.u32 %r_stage, 0;".to_owned(), "mov.u32 %r_par, 0;".to_owned(), "L_TILE:".to_owned()];
        let ring = emit_pipelined_mma_sync_k_loop(
            &mut body,
            stages,
            4096,
            ("%r_kt", steps),
            "T",
            |body, _pk, psbase, _pbar, itag| {
                body.push(format!("@%p_row bra L_COPY_{itag};"));
                body.push(format!("cp.async.cg.shared.global [{psbase}], [%rd_a], 16;"));
                body.push(format!("L_COPY_{itag}:"));
                body.push(format!("cp.async.cg.shared.global [{psbase}+16], [%rd_a+16], 16;"));
            },
            |body, _kidx, _sbase| body.push("add.u32 %r_acc, %r_acc, 1;".to_owned()),
        );
        body.extend(["setp.lt.u32 %p_tile, %r_acc, %r_tiles;".to_owned(), "@%p_tile bra L_TILE;".to_owned()]);
        (parsed(&body), vec![Ring::Pipelined(ring)])
    }

    const TMA_LOAD: &str = "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_psbase], [%rd_map, {%r_x, %r_y}], [%r_pbar];";

    /// A warp-specialized ring as the engine prints it: the consumers' walk and a producer's (by TMA or by copies) in
    /// their warp roles' branches, each side's counters started before its tile loop, the election from the thread's
    /// own index.
    fn warp_specialized(transactions: bool) -> (Vec<PtxStmt>, Vec<Ring>) {
        let ring = WsRing {
            stages: 4,
            stride: 4096,
            full: "%r_bars",
            empty: "%r_ebars",
            wait: "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64",
            arrive: "mbarrier.arrive.release.cta.shared::cta.b64 _,",
            cluster_peer: None,
            turns: None,
        };
        let mut body = vec![
            "mov.u32 %r_tid, %tid.x;".to_owned(),
            "and.b32 %r_twg, %r_tid, 127;".to_owned(),
            "setp.lt.u32 %p_rel, %r_twg, 1;".to_owned(),
            "setp.eq.u32 %p_t0, %r_tid, 0;".to_owned(),
            "@%p_prod bra L_PROD;".to_owned(),
        ];
        WsRing::start(&mut body);
        body.push("L_C_TILE:".to_owned());
        let consumer = ring.consume(&mut body, transactions, |body, _kidx, _sbase| {
            body.push("add.u32 %r_acc, %r_acc, 1;".to_owned());
        });
        body.extend(["@%p_tile bra L_C_TILE;".to_owned(), "bra L_EXIT;".to_owned(), "L_PROD:".to_owned()]);
        WsRing::start(&mut body);
        body.push("L_P_TILE:".to_owned());
        let arrival =
            if transactions { Arrival::Transactions(4096) } else { Arrival::Copies { arrive: "cp.async.mbarrier.arrive.noinc.shared::cta.b64", proxied: false } };
        let producer = ring.produce(&mut body, ("P", "L_PK", "L_P_NEXT"), arrival, |body, _kidx, psbase, pbar| {
            if transactions {
                assert_eq!((psbase, pbar), ("%r_psbase", "%r_pbar"));
                body.push(TMA_LOAD.to_owned());
            } else {
                body.push(format!("cp.async.cg.shared.global [{psbase}], [%rd_a], 16;"));
            }
        });
        body.extend(["L_P_NEXT:".to_owned(), "@%p_tile bra L_P_TILE;".to_owned(), "L_EXIT:".to_owned(), "ret;".to_owned()]);
        (parsed(&body), vec![consumer, producer])
    }

    /// The one product the Hopper test kernels issue.
    fn hopper_product() -> String {
        let mut out = Vec::with_capacity(1);
        crate::codegen::cute::emit_wgmma_atom(
            &mut out,
            crate::codegen::cute::MmaAtom::wgmma(crate::codegen::cute::MmaOperandType::Bf16, 8, 16),
            crate::codegen::ir::MmaDType::Bf16,
            crate::codegen::cute::WgmmaA::SmemDesc("%rd_da"),
            "%rd_db",
            "%f",
            0,
            true,
            false,
            false,
        );
        out.pop().unwrap()
    }

    /// A warp-specialized ring as Hopper's kernels print it: the consumers' `wgmma` walk, whose products' registers a
    /// stage after the slot's release scales, and a TMA producer's, beside a gathered-rows producer copying into the
    /// slots the tensor cores read (`copied`), each side's counters started before its tile loop.
    fn hopper(copied: bool) -> (Vec<PtxStmt>, Vec<Ring>) {
        let ring = WsRing {
            stages: 3,
            stride: 8192,
            full: "%r_bars",
            empty: "%r_ebars",
            wait: "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64",
            arrive: "mbarrier.arrive.release.cta.shared::cta.b64 _,",
            cluster_peer: None,
            turns: None,
        };
        let product = hopper_product();
        let mut body = vec![
            "mov.u32 %r_tid, %tid.x;".to_owned(),
            "and.b32 %r_twg, %r_tid, 127;".to_owned(),
            "setp.lt.u32 %p_rel, %r_twg, 1;".to_owned(),
            "@%p_prod bra L_PROD;".to_owned(),
        ];
        WsRing::start(&mut body);
        body.push("L_C_TILE:".to_owned());
        let consumer = ring.consume_wgmma_read(
            &mut body,
            copied,
            |body, _kidx, sbase| {
                body.push(format!("shr.u32 %r_da, {sbase}, 4;"));
                body.push("cvt.u64.u32 %rd_da, %r_da;".to_owned());
                body.push(product.clone());
            },
            |body, _kidx| body.push("add.f32 %f_s0, %f_s0, %f0;".to_owned()),
        );
        body.extend(["@%p_tile bra L_C_TILE;".to_owned(), "bra L_EXIT;".to_owned(), "L_PROD:".to_owned()]);
        body.push("@%p_aux bra L_AUX;".to_owned());
        WsRing::start(&mut body);
        body.push("L_P_TILE:".to_owned());
        let loads = ring.produce(&mut body, ("P", "L_PK", "L_P_NEXT"), Arrival::Transactions(4096), |body, _, _, _| {
            body.push(TMA_LOAD.to_owned());
        });
        body.extend(["L_P_NEXT:".to_owned(), "@%p_tile bra L_P_TILE;".to_owned(), "bra L_EXIT;".to_owned(), "L_AUX:".to_owned()]);
        let mut rings = vec![consumer, loads];
        if copied {
            WsRing::start(&mut body);
            body.push("L_A_TILE:".to_owned());
            let arrival = Arrival::Copies { arrive: "cp.async.mbarrier.arrive.noinc.shared::cta.b64", proxied: true };
            rings.push(ring.produce(&mut body, ("A", "L_AK", "L_A_NEXT"), arrival, |body, _, psbase, _| {
                body.push(format!("cp.async.cg.shared.global [{psbase}], [%rd_a], 16;"));
            }));
            body.extend(["L_A_NEXT:".to_owned(), "@%p_tile bra L_A_TILE;".to_owned()]);
        }
        body.extend(["L_EXIT:".to_owned(), "ret;".to_owned()]);
        (parsed(&body), rings)
    }

    /// A warp-specialized Hopper ring whose consumers' products only add to their accumulators, each step's left in
    /// flight while the next's issue (where `stages` spare one past those read and loaded), beside its TMA producer,
    /// alone or taking turns, each side's counters started before its tile loop.
    fn hopper_in_flight(stages: u32, turns: bool) -> (Vec<PtxStmt>, Vec<Ring>) {
        let ring = WsRing::acquiring(stages, 8192, if turns { "%r_fb_sel" } else { "%r_bars" }, "%r_ebars");
        let bars = ["%r_bars", "%r_bars1"];
        let product = hopper_product();
        let mut body = vec![
            "mov.u32 %r_tid, %tid.x;".to_owned(),
            "and.b32 %r_twg, %r_tid, 127;".to_owned(),
            "setp.lt.u32 %p_rel, %r_twg, 1;".to_owned(),
            "@%p_prod bra L_PROD;".to_owned(),
        ];
        if turns {
            Turns::start(&mut body);
        } else {
            WsRing::start(&mut body);
        }
        body.extend(["mov.u32 %r_citer, %r_cwg;".to_owned(), "L_C_TILE:".to_owned()]);
        let multiply = |body: &mut Vec<String>, _kidx: &str, sbase: &str| {
            body.push(format!("shr.u32 %r_da, {sbase}, 4;"));
            body.push("cvt.u64.u32 %rd_da, %r_da;".to_owned());
            body.push(product.clone());
        };
        let consumer = if turns {
            ring.taking_turns(Turns { counter: "%r_citer", splits: None, full: bars }).consume_wgmma(&mut body, false, None, multiply)
        } else {
            ring.consume_wgmma(&mut body, false, None, multiply)
        };
        body.extend([
            "add.u32 %r_citer, %r_citer, 2;".to_owned(),
            "@%p_tile bra L_C_TILE;".to_owned(),
            "bra L_EXIT;".to_owned(),
            "L_PROD:".to_owned(),
        ]);
        WsRing::start(&mut body);
        body.extend(["mov.u32 %r_piter, 0;".to_owned(), "L_P_TILE:".to_owned()]);
        let side = if turns { ring.taking_turns(Turns { counter: "%r_piter", splits: None, full: bars }) } else { ring };
        let producer = side.produce(&mut body, ("P", "L_PK", "L_P_NEXT"), Arrival::Transactions(4096), |body, _, _, _| {
            body.push(TMA_LOAD.to_owned());
        });
        body.extend([
            "L_P_NEXT:".to_owned(),
            "add.u32 %r_piter, %r_piter, 1;".to_owned(),
            "@%p_tile bra L_P_TILE;".to_owned(),
            "L_EXIT:".to_owned(),
            "ret;".to_owned(),
        ]);
        (parsed(&body), vec![consumer, producer])
    }

    /// Two consumer warpgroups taking a Hopper ring's tiles in turns beside its TMA producer, each turn's slots on its
    /// warpgroup's own full barriers: the consumers' phases started before their tiles, the producer's counters before
    /// its, each side's turn counted by its tile loop.
    fn turns(stages: u32, splits: Option<(u32, u32)>) -> (Vec<PtxStmt>, Vec<Ring>) {
        let ring = WsRing::acquiring(stages, 8192, "%r_fb_sel", "%r_ebars");
        let bars = ["%r_bars", "%r_bars1"];
        let product = hopper_product();
        let mut body = vec![
            "mov.u32 %r_tid, %tid.x;".to_owned(),
            "and.b32 %r_twg, %r_tid, 127;".to_owned(),
            "setp.lt.u32 %p_rel, %r_twg, 1;".to_owned(),
            "@%p_prod bra L_PROD;".to_owned(),
        ];
        Turns::start(&mut body);
        body.extend(["mov.u32 %r_citer, %r_cwg;".to_owned(), "L_C_TILE:".to_owned()]);
        let consumer = ring.taking_turns(Turns { counter: "%r_citer", splits, full: bars }).consume_wgmma_read(
            &mut body,
            false,
            |body, _kidx, sbase| {
                body.push(format!("shr.u32 %r_da, {sbase}, 4;"));
                body.push("cvt.u64.u32 %rd_da, %r_da;".to_owned());
                body.push(product.clone());
            },
            |body, _kidx| body.push("add.f32 %f_s0, %f_s0, %f0;".to_owned()),
        );
        body.extend([
            "add.u32 %r_citer, %r_citer, 2;".to_owned(),
            "@%p_tile bra L_C_TILE;".to_owned(),
            "bra L_EXIT;".to_owned(),
            "L_PROD:".to_owned(),
        ]);
        WsRing::start(&mut body);
        body.extend(["mov.u32 %r_piter, 0;".to_owned(), "L_P_TILE:".to_owned()]);
        let producer = ring.taking_turns(Turns { counter: "%r_piter", splits, full: bars }).produce(
            &mut body,
            ("P", "L_PK", "L_P_NEXT"),
            Arrival::Transactions(4096),
            |body, _, _, _| body.push(TMA_LOAD.to_owned()),
        );
        body.extend([
            "L_P_NEXT:".to_owned(),
            "add.u32 %r_piter, %r_piter, 1;".to_owned(),
            "@%p_tile bra L_P_TILE;".to_owned(),
            "L_EXIT:".to_owned(),
            "ret;".to_owned(),
        ]);
        (parsed(&body), vec![consumer, producer])
    }

    /// A stage of a step, given its index, its slot's base and (a load's) its barrier's register.
    type Load = fn(&mut Vec<String>, &str, &str, &str);

    fn tma_load(body: &mut Vec<String>, _kidx: &str, _sbase: &str, _bar: &str) {
        body.push(TMA_LOAD.to_owned());
    }

    /// A staged ring as the engine prints it: Hopper's consumers, the fetching lanes copying rows to the raw slots
    /// (TMA loading the stage's other operands beside them, or not), and the settling threads moving them into the
    /// stage, each side's counters started before its tile loop.
    fn staged(beside: bool) -> (Vec<PtxStmt>, Vec<Ring>) {
        let ring = WsRing::acquiring(3, 8192, "%r_bars", "%r_ebars");
        let raw = RawSlots { rows: "%r_raw_bars", moved: (!beside).then_some("%r_moved_bars") };
        let product = hopper_product();
        let mut body = vec![
            "mov.u32 %r_tid, %tid.x;".to_owned(),
            "and.b32 %r_twg, %r_tid, 127;".to_owned(),
            "setp.lt.u32 %p_rel, %r_twg, 1;".to_owned(),
            "setp.eq.u32 %p_t0, %r_tid, 0;".to_owned(),
            "@%p_prod bra L_PROD;".to_owned(),
        ];
        WsRing::start(&mut body);
        body.push("L_C_TILE:".to_owned());
        let consumer = ring.consume_wgmma_read(
            &mut body,
            false,
            |body, _kidx, sbase| {
                body.push(format!("shr.u32 %r_da, {sbase}, 4;"));
                body.push("cvt.u64.u32 %rd_da, %r_da;".to_owned());
                body.push(product.clone());
            },
            |body, _kidx| body.push("add.f32 %f_s0, %f_s0, %f0;".to_owned()),
        );
        body.extend(["@%p_tile bra L_C_TILE;", "bra L_EXIT;", "L_PROD:", "@%p_settle bra L_SETTLE;"].map(String::from));
        WsRing::start(&mut body);
        body.push("L_F_TILE:".to_owned());
        let fetched: Fetched<Load> = if beside { Fetched::BesideTma { bytes: 4096, load: tma_load } } else { Fetched::Alone };
        let fetch = ring.fetch_staged(&mut body, ("F", "L_FK", "L_F_NEXT"), raw, fetched, |body, _kidx, sbase| {
            body.push(format!("cp.async.cg.shared.global [{sbase}+64], [%rd_a], 16;"));
            body.push("st.shared.u32 [%r_sg_tmp], %r_sg_start;".to_owned());
        });
        body.extend(["L_F_NEXT:", "@%p_tile bra L_F_TILE;", "bra L_EXIT;", "L_SETTLE:"].map(String::from));
        WsRing::start(&mut body);
        body.push("L_S_TILE:".to_owned());
        let settle = ring.settle_staged(&mut body, ("S", "L_SK", "L_S_NEXT"), raw, |body, _kidx, _sbase| {
            body.push("ld.shared.b32 %r_sg_w0, [%r_sg_slot];".to_owned());
            body.push("st.shared.b32 [%r_sg_place], %r_sg_w0;".to_owned());
        });
        body.extend(["L_S_NEXT:", "@%p_tile bra L_S_TILE;", "L_EXIT:", "ret;"].map(String::from));
        (parsed(&body), vec![consumer, fetch, settle])
    }

    /// Every ring the engines print, at every depth with its steps known or not and on both transports, is its template.
    #[test]
    fn ring_obligations_follow_edges_through_local_label_renaming() {
        for stages in [1, 2, 4] {
            let (mut stmts, rings) = pipelined_kernel(stages, None);
            let before = check_rings(&stmts, &rings).unwrap();
            for stmt in &mut stmts {
                match stmt {
                    PtxStmt::Label(label) | PtxStmt::Op { inst: PtxInst::Bra { target: label }, .. } =>
                        *label = format!("renamed_{label}"),
                    _ => {}
                }
            }
            assert_eq!(before.required, check_rings(&stmts, &rings).unwrap().required);
            let (pc, _) = back_edges(&stmts).into_iter().find(|(head, tail)| {
                before.required.contains(head) && before.required.contains(tail)
            }).unwrap();
            let PtxStmt::Label(label) = &mut stmts[pc] else { unreachable!() };
            label.push_str("_unreachable");
            assert!(check_rings(&stmts, &rings).is_err());
        }
    }

    #[test]
    fn every_printed_ring_is_its_template() {
        for stages in 1..=6 {
            for steps in [None, Some(1), Some(stages), Some(stages + 3)] {
                let (stmts, rings) = pipelined_kernel(stages, steps);
                check_rings(&stmts, &rings).unwrap_or_else(|why| panic!("{stages} {steps:?}: {why}"));
            }
        }
        for transactions in [true, false] {
            let (stmts, rings) = warp_specialized(transactions);
            check_rings(&stmts, &rings).unwrap_or_else(|why| panic!("{transactions}: {why}"));
        }
        for copied in [false, true] {
            let (stmts, rings) = hopper(copied);
            check_rings(&stmts, &rings).unwrap_or_else(|why| panic!("Hopper, copied {copied}: {why}"));
        }
        for stages in [1, 2, 3, 7, TURN_SLOTS] {
            let (stmts, rings) = turns(stages, None);
            check_rings(&stmts, &rings).unwrap_or_else(|why| panic!("turns of {stages} slots: {why}"));
        }
        for beside in [false, true] {
            let (stmts, rings) = staged(beside);
            check_rings(&stmts, &rings).unwrap_or_else(|why| panic!("staged, beside {beside}: {why}"));
        }
        for (stages, turns) in [(2, false), (3, false), (6, false), (2, true), (3, true), (7, true)] {
            let (stmts, rings) = hopper_in_flight(stages, turns);
            check_rings(&stmts, &rings).unwrap_or_else(|why| panic!("in flight, {stages} slots, turns {turns}: {why}"));
        }
    }

    /// A staged ring's side off its template is refused: fetching lanes that copy before their raw slot is free, wait
    /// for it at the settling threads' phase, arrive without their copies' own arrival, or expect TMA's bytes on every
    /// lane; settling threads that move rows before they have come, write a stage before it is read, leave their moves
    /// unfenced from the tensor cores, never give the raw slot back, or synchronize within their moves.
    #[test]
    fn a_staged_side_off_its_template_is_refused() {
        let (alone, alone_rings) = staged(false);
        let (beside, beside_rings) = staged(true);
        let wait = "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64";
        let free_wait = format!("{wait} %p_wait, [%r_pbar], %r_epar;");
        let rows_wait = format!("{wait} %p_wait, [%r_fbar], %r_par;");
        let fence = "fence.proxy.async.shared::cta;";
        let arrive = "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_pbar];";
        let noinc_rows = "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_pbar];";
        let cases: [(&str, Vec<PtxStmt>, &[Ring]); 9] = [
            ("copies before the raw slot is free", without_nth(&alone, &free_wait, 0), &alone_rings),
            ("a free wait at the settling threads' phase", without_nth(&alone, "xor.b32 %r_epar, %r_par, 1;", 0), &alone_rings),
            ("rows arriving without the copies' own arrival", without_nth(&alone, noinc_rows, 0), &alone_rings),
            ("TMA's bytes expected by every lane", without_nth(&beside, "@!%p_wrap bra L_F_ISSUED;", 1), &beside_rings),
            ("moves before the rows have come", without_nth(&alone, &rows_wait, 1), &alone_rings),
            ("a stage written before it is read", without_nth(&alone, &free_wait, 1), &alone_rings),
            ("moves unfenced from the tensor cores", without_nth(&alone, fence, 1), &alone_rings),
            ("a raw slot never given back", without_nth(&alone, arrive, 1), &alone_rings),
            (
                "moves that synchronize",
                edited(&alone, "st.shared.b32 [%r_sg_place], %r_sg_w0;", &["bar.sync 0;"], true),
                &alone_rings,
            ),
        ];
        for (what, stmts, rings) in &cases {
            refused(stmts, rings, what);
        }
    }

    /// A side taking turns off its template is refused: a consumer whose phases restart each tile or never start, that
    /// waits at one phase for every slot, skips the wrong intervening turn, takes the other warpgroup's barriers or flips
    /// the phase of a slot it is not leaving, a stage that moves its turn, a producer filling one warpgroup's barriers
    /// for every turn, and a consumer of more slots than its mask has bits.
    #[test]
    fn a_side_taking_turns_off_its_template_is_refused() {
        let (plain, rings) = turns(3, None);
        let start = "mov.u32 %r_fpar_mask, 0;";
        let restarted = edited(&without_nth(&plain, start, 0), "L_C_TILE:", &[start], true);
        let cases: [(&str, Vec<PtxStmt>); 9] = [
            ("phases restarted each tile", restarted),
            ("phases never started", without_nth(&plain, start, 0)),
            ("one phase for every slot", without_nth(&plain, "shr.u32 %r_par, %r_fpar_mask, %r_stage;", 0)),
            ("never skipped a turn", without_nth(&plain, "@%p_wrap add.u32 %r_stage, %r_stage, %r_tkt;", 0)),
            (
                "skip includes the first turn",
                edited(&plain, "@%p_wrap add.u32 %r_stage, %r_stage, %r_tkt;", &["add.u32 %r_stage, %r_stage, %r_tkt;"], false),
            ),
            (
                "the other warpgroup's barriers",
                edited(&plain, "selp.u32 %r_fb_sel, %r_bars1, %r_bars, %p_owner;", &["selp.u32 %r_fb_sel, %r_bars, %r_bars1, %p_owner;"], false),
            ),
            ("a flip of a slot not left", edited(&plain, "shl.b32 %r_bit, %r_bit, %r_stage;", &["shl.b32 %r_bit, %r_bit, %r_kidx;"], false)),
            ("a stage that moves its turn", edited(&plain, "add.f32 %f_s0, %f_s0, %f0;", &["add.u32 %r_citer, %r_citer, 1;"], true)),
            ("a producer on one warpgroup's barriers", without_nth(&plain, "and.b32 %r_owner, %r_piter, 1;", 0)),
        ];
        for (what, stmts) in &cases {
            refused(stmts, &rings, what);
        }
        let (uneven, split_rings) = turns(3, Some((8, 132)));
        check_rings(&uneven, &split_rings).unwrap();
        let wrong = edited(&uneven, "rem.u32 %r_tkt, %r_tkt, 3;", &["rem.u32 %r_tkt, %r_kt, 3;"], false);
        refused(&wrong, &split_rings, "skip uses the current split length");
        let (wide, wide_rings) = turns(TURN_SLOTS + 1, None);
        refused(&wide, &wide_rings, "a consumer of more slots than its mask has bits");
    }

    /// A Hopper side off its template is refused: a free before the products have read the slot, products past their
    /// commit or before their fence, a free by one thread, no proxy fence before products read gathered rows, copies
    /// whose thread arrives before fencing its own writes or that write the slot before fencing the tensor cores'
    /// reads, a stage after the free that waits on the products, issues one or reads the freed slot, and a step with
    /// no product or a guarded one.
    #[test]
    fn a_hopper_side_off_its_template_is_refused() {
        let (plain, rings) = hopper(false);
        let (copied, copied_rings) = hopper(true);
        let release = "@%p_rel mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_fbar];";
        let fence = "fence.proxy.async.shared::cta;";
        let product = hopper_product();
        // A second product just after the slot's release, the first still between its fence and commit.
        let product_past_free = |stmts: &[PtxStmt]| edited(stmts, release, &[&product], true);
        let cases: [(&str, Vec<PtxStmt>, &[Ring]); 12] = [
            ("a free before the products read the slot", edited(&plain, "wgmma.wait_group.sync.aligned 0;", &[], false), &rings),
            ("products past their commit", edited(&plain, "wgmma.commit_group.sync.aligned;", &[], false), &rings),
            ("products before their fence", edited(&plain, "wgmma.fence.sync.aligned;", &[], false), &rings),
            ("a free by thread 0 alone", edited(&plain, release, &["@%p_t0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_fbar];"], false), &rings),
            ("products of gathered rows without a proxy fence", without_nth(&copied, fence, 0), &copied_rings),
            ("copies that write before fencing the tensor cores' reads", without_nth(&copied, fence, 1), &copied_rings),
            ("a copier arriving before fencing its own writes", without_nth(&copied, fence, 2), &copied_rings),
            ("a stage after the free that waits on products", edited(&plain, "add.f32 %f_s0, %f_s0, %f0;", &["wgmma.wait_group.sync.aligned 0;"], true), &rings),
            ("a product past the free", product_past_free(&plain), &rings),
            ("a read of the freed slot", edited(&plain, "add.f32 %f_s0, %f_s0, %f0;", &["ld.shared.u32 %r_da, [%r_sbase];"], true), &rings),
            ("no product", without_nth(&plain, &product, 0), &rings),
            ("a guarded product", edited(&plain, &product, &[&format!("@%p_row {product}")], false), &rings),
        ];
        for (what, stmts, rings) in &cases {
            refused(stmts, rings, what);
        }
    }

    /// A Hopper side leaving its products in flight off its template is refused: one that frees the slot of the step
    /// before while those products may still be pending, frees the step's own slot, frees one on its first step, never
    /// keeps the slot it holds, or frees the walk's last slot before all its products have landed, or never.
    #[test]
    fn a_hopper_side_in_flight_off_its_template_is_refused() {
        let (plain, rings) = hopper_in_flight(3, false);
        let held = "@%p_held add.u32 %r_fbar, %r_ebars, %r_hoff;";
        let release = "@%p_held mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_fbar];";
        let wait = |pending: u32| format!("wgmma.wait_group.sync.aligned {pending};");
        let drained = |stmts: &[PtxStmt], last: &str| {
            let at = stmts.iter().rposition(|s| *s == stmt(&wait(0))).expect("the drain");
            let mut out = stmts.to_vec();
            out[at] = stmt(last);
            out
        };
        let cases: [(&str, Vec<PtxStmt>); 7] = [
            ("a free with two product groups pending", edited(&plain, &wait(1), &[&wait(2)], false)),
            ("a free of the step's own slot", edited(&plain, held, &[&held.replace("%r_hoff", "%r_boff")], false)),
            (
                "a free on the first step",
                edited(&plain, "setp.ne.u32 %p_held, %r_kidx, 0;", &["setp.ne.u32 %p_held, %r_kidx, 1;"], false),
            ),
            ("a held slot never kept", edited(&plain, "mov.u32 %r_hoff, %r_boff;", &[], false)),
            ("a last free with products pending", drained(&plain, &wait(1))),
            ("no last free", without_nth(&plain, release, 1)),
            ("a free by thread 0 alone", edited(&plain, release, &[&release.replace("@%p_held", "@%p_t0")], false)),
        ];
        for (what, stmts) in &cases {
            refused(stmts, &rings, what);
        }
    }

    fn stmt(text: &str) -> PtxStmt {
        parsed(&[text.to_owned()]).remove(0)
    }

    /// `stmts` with the first statement equal to `old` replaced by `new` (removed where `new` is empty), or with `new`
    /// inserted after it (`after`).
    fn edited(stmts: &[PtxStmt], old: &str, new: &[&str], after: bool) -> Vec<PtxStmt> {
        let at = stmts.iter().position(|s| *s == stmt(old)).unwrap_or_else(|| panic!("{old} is printed"));
        let mut out = stmts.to_vec();
        let new: Vec<PtxStmt> = new.iter().map(|t| stmt(t)).collect();
        if after {
            out.splice(at + 1..at + 1, new);
        } else {
            out.splice(at..=at, new);
        }
        out
    }

    fn refused(stmts: &[PtxStmt], rings: &[Ring], what: &str) {
        assert!(check_rings(stmts, rings).is_err(), "{what} was not refused");
    }

    /// `stmts` without the `n`-th (from 0) statement equal to `text`.
    fn without_nth(stmts: &[PtxStmt], text: &str, n: usize) -> Vec<PtxStmt> {
        let at = stmts.iter().enumerate().filter(|(_, s)| **s == stmt(text)).nth(n).map(|(at, _)| at);
        let mut out = stmts.to_vec();
        out.remove(at.unwrap_or_else(|| panic!("{text} printed {} times", n + 1)));
        out
    }

    /// `stmts` with `text` first.
    fn prefixed(stmts: &[PtxStmt], text: &str) -> Vec<PtxStmt> {
        let mut out = vec![stmt(text)];
        out.extend_from_slice(stmts);
        out
    }

    /// A pipelined ring missing, doubling, guarding or moving a commit, a wait or a release, waiting for another count,
    /// restarting its single slot's counters in the tile loop or losing their start, or entered by a branch from
    /// outside or a stage that synchronizes or writes a counter, is refused.
    #[test]
    fn a_pipelined_ring_off_its_template_is_refused() {
        let (ring4, rings4) = pipelined_kernel(4, None);
        let (ring2, rings2) = pipelined_kernel(2, None);
        let (ring1, rings1) = pipelined_kernel(1, None);
        let cases: [(&str, Vec<PtxStmt>, &[Ring]); 19] = [
            ("a deleted commit", edited(&ring4, "cp.async.commit_group;", &[], false), &rings4),
            ("an extra commit", edited(&ring4, "cp.async.commit_group;", &["cp.async.commit_group;"], true), &rings4),
            ("a guarded commit", edited(&ring4, "cp.async.commit_group;", &["@%p_row cp.async.commit_group;"], false), &rings4),
            ("a shallower wait", edited(&ring4, "cp.async.wait_group 2;", &["cp.async.wait_group 1;"], false), &rings4),
            ("a deleted wait", edited(&ring4, "cp.async.wait_group 2;", &[], false), &rings4),
            ("a guarded wait", edited(&ring1, "cp.async.wait_group 0;", &["@%p_row cp.async.wait_group 0;"], false), &rings1),
            ("a deleted barrier after the wait", without_nth(&ring4, "bar.sync 0;", 0), &rings4),
            ("a deleted exit drain barrier", without_nth(&ring4, "bar.sync 0;", 1), &rings4),
            ("a deleted wrap", edited(&ring4, "@%p_wrap mov.u32 %r_stage, 0;", &[], false), &rings4),
            ("a deleted start", edited(&ring1, "mov.u32 %r_stage, 0;", &[], false), &rings1),
            ("a start skipped by a branch", prefixed(&ring1, "@%p_row bra L_TILE;"), &rings1),
            ("a branch into the ring", edited(&ring4, "L_TILE:", &["@%p_row bra L_K_LOOP_T;"], true), &rings4),
            ("a stage that synchronizes", edited(&ring4, "add.u32 %r_acc, %r_acc, 1;", &["bar.sync 1, 128;"], true), &rings4),
            ("a stage that writes a counter", edited(&ring4, "add.u32 %r_acc, %r_acc, 1;", &["mov.u32 %r_stage, 2;"], true), &rings4),
            ("a stage leaving the ring", edited(&ring4, "add.u32 %r_acc, %r_acc, 1;", &["@%p_row bra L_TILE;"], true), &rings4),
            ("a branch into a single-loop stage", edited(&ring4, "L_TILE:", &["@%p_row bra L_COPY_T_M;"], true), &rings4),
            ("a branch into a 2-stage prologue stage", edited(&ring2, "L_TILE:", &["@%p_row bra L_COPY_T_P;"], true), &rings2),
            ("a 2-stage deleted release barrier", without_nth(&ring2, "bar.sync 0;", 1), &rings2),
            ("a stage that ends the steps", edited(&ring4, "add.u32 %r_acc, %r_acc, 1;", &["mov.u32 %r_kt, 0;"], true), &rings4),
        ];
        for (what, stmts, rings) in &cases {
            refused(stmts, rings, what);
        }
    }

    /// A warp-specialized side missing, adding, re-guarding or re-addressing an event is refused: a wait at the
    /// producer's phase, on the empty barrier or guarded; a free before the consumers meet, by every thread but one, or
    /// none; a whole step deleted; a TMA load onto the empty barrier or another transaction count; a producer phase not
    /// the consumers' flipped; a restart inside a side's tile loop or a side without its start.
    #[test]
    fn a_warp_specialized_side_off_its_template_is_refused() {
        let (tma, rings) = warp_specialized(true);
        let (cp, cp_rings) = warp_specialized(false);
        let wait = "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_par;";
        let cases: [(&str, Vec<PtxStmt>, &[Ring]); 17] = [
            ("a wait at the producer's phase", edited(&tma, wait, &["mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_epar;"], false), &rings),
            ("a wait on the empty barrier", edited(&tma, "add.u32 %r_fbar, %r_bars, %r_boff;", &["add.u32 %r_fbar, %r_ebars, %r_boff;"], false), &rings),
            ("a guarded wait", edited(&tma, wait, &[&format!("@%p_row {wait}")], false), &rings),
            ("a free before the consumers meet", edited(&tma, "barrier.sync 1, 128;", &[], false), &rings),
            ("a free by 127 threads", edited(&tma, "@!%p_t0 bra L_WS_SKIP_E;", &["@%p_t0 bra L_WS_SKIP_E;"], false), &rings),
            ("no free", edited(&tma, "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_fbar];", &[], false), &rings),
            ("a deleted step", edited(&tma, "@%p_wrap xor.b32 %r_par, %r_par, 1;", &[], false), &rings),
            ("a load onto the empty barrier", edited(&tma, "add.u32 %r_pbar, %r_bars, %r_boff;", &["add.u32 %r_pbar, %r_ebars, %r_boff;"], false), &rings),
            ("another transaction count", edited(&tma, "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_pbar], 4096;", &["mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_pbar], 2048;"], false), &rings),
            ("a producer phase not flipped", edited(&tma, "xor.b32 %r_epar, %r_par, 1;", &["mov.u32 %r_epar, %r_par;"], false), &rings),
            ("a restart in the producer's tile loop", edited(&tma, "L_P_TILE:", &["mov.u32 %r_stage, 0;"], true), &rings),
            ("a producer without its start", without_nth(&tma, "mov.u32 %r_par, 0;", 1), &rings),
            ("copies that never arrive", edited(&cp, "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_pbar];", &[], false), &cp_rings),
            ("no load after the expected transactions", without_nth(&tma, TMA_LOAD, 0), &rings),
            ("a predicated load", edited(&tma, TMA_LOAD, &[&format!("@%p_row {TMA_LOAD}")], false), &rings),
            ("an overwritten thread index", edited(&tma, "setp.eq.u32 %p_t0, %r_tid, 0;", &["mov.u32 %r_tid, 0;", "setp.eq.u32 %p_t0, %r_tid, 0;"], false), &rings),
            ("a branch around the election", prefixed(&tma, "@%p_row bra L_ELECTED;").into_iter().flat_map(|s| {
                let elected = s == stmt("setp.eq.u32 %p_t0, %r_tid, 0;");
                let mut out = vec![s];
                if elected {
                    out.push(stmt("L_ELECTED:"));
                }
                out
            }).collect(), &rings),
        ];
        for (what, stmts, rings) in &cases {
            refused(stmts, rings, what);
        }
    }

    /// A transaction producer whose loads move the bytes it expects, its two maps' boxes, passes; one that deletes or
    /// doubles one of its loads, or loads through a map read from no parameter, is refused.
    #[test]
    fn a_producer_expects_the_bytes_its_loads_move() {
        let load = |map: &str| format!("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_psbase], [{map}, {{%r_x, %r_y}}], [%r_pbar];");
        let ring = WsRing {
            stages: 2,
            stride: 4096,
            full: "%r_bars",
            empty: "%r_ebars",
            wait: "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64",
            arrive: "mbarrier.arrive.release.cta.shared::cta.b64 _,",
            cluster_peer: None,
            turns: None,
        };
        let kernel = |loads: &[&str], extra: &[&str]| {
            let mut body: Vec<String> = [
                "mov.u64 %rd_tmap_a, tmap_a;",
                "cvta.param.u64 %rd_tmap_a, %rd_tmap_a;",
                "mov.u64 %rd_tmap_w, tmap_w;",
                "cvta.param.u64 %rd_tmap_w, %rd_tmap_w;",
            ]
            .map(str::to_owned)
            .to_vec();
            WsRing::start(&mut body);
            let side = ring.produce(&mut body, ("P", "L_PK", "L_P_NEXT"), Arrival::Transactions(12288), |body, _, _, _| {
                body.extend(loads.iter().map(|map| load(map)));
                body.extend(extra.iter().map(|line| (*line).to_owned()));
            });
            body.extend(["L_P_NEXT:".to_owned(), "ret;".to_owned()]);
            (parsed(&body), vec![side])
        };
        let boxes = |param: &str, dims: usize| match (param, dims) {
            ("tmap_a", 2) => Ok(8192u64),
            ("tmap_w", 2) => Ok(4096),
            (other, _) => Err(format!("no {dims}-dimensional box for {other}")),
        };
        let (moved, rings) = kernel(&["%rd_tmap_a", "%rd_tmap_w"], &[]);
        expected_bytes(&moved, &rings, &boxes).expect("the loads move the expected bytes");
        for (what, loads, extra) in [
            ("a deleted load", &["%rd_tmap_a"][..], &[][..]),
            ("a doubled load", &["%rd_tmap_a", "%rd_tmap_w", "%rd_tmap_w"][..], &[][..]),
            ("a map read from no parameter", &["%rd_tmap_a", "%rd_other"][..], &[][..]),
            ("a map rewritten in the loop", &["%rd_tmap_a", "%rd_tmap_w"][..], &["mov.u64 %rd_tmap_a, %rd_tmap_w;"][..]),
        ] {
            let (stmts, rings) = kernel(loads, extra);
            assert!(expected_bytes(&stmts, &rings, &boxes).is_err(), "{what} was not refused");
        }
        // A branch past a map's read, on the way to the loop.
        let mut skipped = moved.clone();
        skipped.insert(0, stmt("@%p_row bra L_READ;"));
        let at = skipped.iter().position(|s| *s == stmt("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;")).expect("the read");
        skipped.insert(at + 1, stmt("L_READ:"));
        assert!(expected_bytes(&skipped, &rings, &boxes).is_err(), "a branch past a map's read was not refused");
    }

    #[test]
    fn hopper_cluster_multicast_ring_accepts_valid_and_rejects_broken() {
        let product = hopper_product();
        let make = |emit_mcast: bool, bad_mask: bool, leader_only: bool| {
            let ring = WsRing::acquiring_cluster(3, 8192, "%r_bars", "%r_ebars", "%r_peer", leader_only);
            let mut body = vec![
                "mov.u32 %r_tid, %tid.x;".to_owned(),
                "and.b32 %r_twg, %r_tid, 127;".to_owned(),
                "setp.lt.u32 %p_rel, %r_twg, 1;".to_owned(),
                "mov.u32 %r_rank, %cluster_ctarank;".to_owned(),
                "setp.eq.u32 %p_leader, %r_rank, 0;".to_owned(),
                "setp.ne.u32 %p_peer, %r_rank, 0;".to_owned(),
                "xor.b32 %r_peer, %r_rank, 1;".to_owned(),
                "mov.u16 %rh_mcast, 3;".to_owned(),
                "@%p_prod bra L_PROD;".to_owned(),
            ];
            WsRing::start(&mut body);
            body.push("L_C_TILE:".to_owned());
            let consumer = ring.consume_wgmma(&mut body, false, None, |body, _kidx, sbase| {
                body.push(format!("shr.u32 %r_da, {sbase}, 4;"));
                body.push("cvt.u64.u32 %rd_da, %r_da;".to_owned());
                body.push(product.clone());
            });
            body.extend(["@%p_tile bra L_C_TILE;".to_owned(), "bra L_EXIT;".to_owned(), "L_PROD:".to_owned()]);
            WsRing::start(&mut body);
            body.push("L_P_TILE:".to_owned());
            let producer = ring.produce(&mut body, ("P", "L_PK", "L_P_NEXT"), Arrival::Transactions(8192), |body, _, _, _| {
                body.push(TMA_LOAD.to_owned());
                if emit_mcast {
                    body.push("@!%p_leader bra L_MCAST_B_DONE;".to_owned());
                    let mask = if bad_mask { "%rh_bad" } else { "%rh_mcast" };
                    body.push(format!(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%r_bbase], [%rd_tmap_b, {{%r_x, %r_y}}], [%r_pbar], {mask};"
                    ));
                    body.push("L_MCAST_B_DONE:".to_owned());
                }
            });
            body.extend(["L_P_NEXT:".to_owned(), "@%p_tile bra L_P_TILE;".to_owned(), "L_EXIT:".to_owned(), "ret;".to_owned()]);
            (parsed(&body), vec![consumer, producer])
        };
        let (good, rings) = make(true, false, false);
        check_rings(&good, &rings).expect("valid Hopper 2-CTA multicast ring passes");
        let (good_lo, rings_lo) = make(true, false, true);
        check_rings(&good_lo, &rings_lo).expect("valid leader-only Hopper 2-CTA multicast ring passes");
        let no_peer_pred = without_nth(&good_lo, "setp.ne.u32 %p_peer, %r_rank, 0;", 0);
        refused(&no_peer_pred, &rings_lo, "leader-only cluster ring missing %p_peer setup");
        let (no_mcast, r1) = make(false, false, false);
        refused(&no_mcast, &r1, "cluster ring without leader multicast B block");
        let (wrong_mask, r2) = make(true, true, false);
        refused(&wrong_mask, &r2, "cluster ring with wrong multicast mask register");
        let no_peer_arrive = without_nth(&good, "@%p_held mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_peer;", 0);
        refused(&no_peer_arrive, &rings, "cluster consumer missing peer mapa arrive");
        // Unreachable multicast B load skipped by an unconditional forward jump deadlocks both ranks
        // and must be rejected by both `check_rings` and `expected_bytes`.
        let mut dead_mcast = good.clone();
        let after_leader = dead_mcast
            .iter()
            .position(|s| *s == stmt("@!%p_leader bra L_MCAST_B_DONE;"))
            .expect("leader guard")
            + 1;
        dead_mcast.insert(after_leader, stmt("bra L_MCAST_B_DONE;"));
        refused(&dead_mcast, &rings, "deadlocking unreachable multicast B load");
        let map_setup = parsed(&[
            "mov.u64 %rd_map, tmap_a;".to_owned(),
            "cvta.param.u64 %rd_map, %rd_map;".to_owned(),
            "mov.u64 %rd_tmap_b, tmap_b;".to_owned(),
            "cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".to_owned(),
        ]);
        let mut with_maps = map_setup.clone();
        with_maps.extend(good.clone());
        let boxes = |_param: &str, _dim: usize| Ok(4096);
        expected_bytes(&with_maps, &rings, &boxes).expect("reachable unicast + multicast bytes match 8192");
        // Rename both resources while retaining all dataflow and CFG edges.
        let rename = |r: &Reg| match r.as_str() {
            "%p_leader" => Reg::from("%rank_zero"),
            "%rh_mcast" => Reg::from("%both"),
            _ => r.clone(),
        };
        let mut renamed: Vec<_> = with_maps.iter().map(|s| match s {
            PtxStmt::Label(_) => s.clone(),
            PtxStmt::Op { guard, inst } => PtxStmt::Op {
                guard: guard.as_ref().map(|g| crate::codegen::inst::Guard {
                    pred: rename(&g.pred), negated: g.negated,
                }),
                inst: inst.map_regs(&mut |_, r| rename(r)),
            },
        }).collect();
        check_rings(&renamed, &rings).unwrap();
        expected_bytes(&renamed, &rings, &boxes).unwrap();
        for s in &mut renamed {
            if let PtxStmt::Op { inst: PtxInst::Scalar { dst, srcs, .. }, .. } = s
                && *dst == Reg::from("%both")
            {
                srcs[0] = Operand::Imm(Imm::Dec(1));
            }
        }
        assert!(check_rings(&renamed, &rings).is_err());
        assert!(expected_bytes(&renamed, &rings, &boxes).is_err());
        let mut dead_with_maps = map_setup;
        dead_with_maps.extend(dead_mcast);
        assert!(
            expected_bytes(&dead_with_maps, &rings, &boxes).is_err(),
            "unreachable multicast B load must fail expected_bytes for both ranks"
        );
        // Independently verify `transaction_bytes` counts only the 4096 B unicast load on each rank
        // when the multicast B load is bypassed by `bra L_MCAST_B_DONE;`.
        let issue_start = dead_with_maps.iter().position(|s| *s == stmt(TMA_LOAD)).expect("unicast load");
        let issue_end = dead_with_maps
            .iter()
            .position(|s| *s == stmt("L_MCAST_B_DONE:"))
            .expect("mcast done label");
        let prod_start = dead_with_maps.iter().position(|s| *s == stmt("L_PK:")).expect("prod loop");
        assert_eq!(
            transaction_bytes(&dead_with_maps, prod_start, (issue_start, issue_end), true, &boxes).unwrap(),
            (4096, 4096),
            "unreachable multicast B load must not contribute bytes to either rank"
        );
    }

    #[test]
    fn interleaved_pipelined_ring_checks_and_rejects_protocol_breaches() {
        use crate::codegen::gemm::ring::emit_pipelined_mma_sync_k_loop_interleaved;

        #[derive(Clone, Copy)]
        enum Variant {
            Good,
            ExtraBar,
            UnguardedComputeCopy,
            UnguardedPrepCopy,
            UnguardedPrepSharedStore,
            ClobberedDerivedPred,
        }
        let make = |variant: Variant| {
            let mut body = vec!["L_TILE:".to_owned()];
            let ring = emit_pipelined_mma_sync_k_loop_interleaved(
                &mut body,
                3,
                4096,
                "%r_kt",
                "TI",
                |body, _pk, psbase, _itag| {
                    body.push(format!("cp.async.cg.shared.global [{psbase}], [%rd_a], 16;"));
                },
                |body, _pk, psbase, _itag| {
                    body.push("and.pred %p_cp_int, %p_pref, %p_cp_fast;".to_owned());
                    if !matches!(variant, Variant::UnguardedPrepCopy | Variant::UnguardedPrepSharedStore) {
                        body.push("@!%p_pref bra L_PREP_DONE;".to_owned());
                    }
                    body.push("@!%p_cp_fast bra L_PREP_SLOW;".to_owned());
                    body.push(format!("mov.u32 %r_cp_da, {psbase};"));
                    body.push("bra L_PREP_DONE;".to_owned());
                    body.push("L_PREP_SLOW:".to_owned());
                    if matches!(variant, Variant::UnguardedPrepSharedStore) {
                        body.push(format!("st.shared.u32 [{psbase}], %r_acc;"));
                    } else {
                        body.push(format!("cp.async.cg.shared.global [{psbase}], [%rd_a], 16;"));
                    }
                    body.push("L_PREP_DONE:".to_owned());
                },
                |body, _kidx, _sbase| {
                    body.push("add.u32 %r_acc, %r_acc, 1;".to_owned());
                    if matches!(variant, Variant::ClobberedDerivedPred) {
                        body.push("setp.eq.u32 %p_cp_int, %r_acc, 0;".to_owned());
                    }
                    if !matches!(variant, Variant::UnguardedComputeCopy) {
                        body.push("@!%p_cp_int bra L_SKIP_CP;".to_owned());
                    }
                    body.push("cp.async.cg.shared.global [%r_cp_da], [%rd_a], 16;".to_owned());
                    if !matches!(variant, Variant::UnguardedComputeCopy) {
                        body.push("L_SKIP_CP:".to_owned());
                    }
                    if matches!(variant, Variant::ExtraBar) {
                        body.push("bar.sync 0;".to_owned());
                    }
                    body.push("add.u32 %r_acc, %r_acc, 1;".to_owned());
                },
            );
            body.extend(["setp.lt.u32 %p_tile, %r_acc, %r_tiles;".to_owned(), "@%p_tile bra L_TILE;".to_owned()]);
            (parsed(&body), vec![Ring::Pipelined(ring)])
        };
        let (good, rings) = make(Variant::Good);
        check_rings(&good, &rings).expect("valid %p_pref-gated interleaved pipelined ring passes");
        for (variant, why) in [
            (Variant::ExtraBar, "interleaved compute must reject unauthorized bar.sync"),
            (Variant::UnguardedComputeCopy, "interleaved compute must reject cp.async reachable under %p_pref=false"),
            (Variant::UnguardedPrepCopy, "steady prep must reject n_minor cp.async reachable under %p_pref=false"),
            (Variant::UnguardedPrepSharedStore, "steady prep must reject st.shared reachable under %p_pref=false"),
            (Variant::ClobberedDerivedPred, "interleaved compute must reject clobbered %p_cp_int guard"),
        ] {
            let (bad, bad_rings) = make(variant);
            refused(&bad, &bad_rings, why);
        }
    }
}
