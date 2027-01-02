//! Unified PTX synchronization, mbarrier, proxy-fence, warp-election, ring-advance, and Blackwell
//! TMEM lifecycle lowering parameterized over `rime_schedule::ir::{MemorySpace, Scope}`.
//!
//! Single source of truth shared across `prefetch.rs`, `tma.rs`, `cute/schedule.rs`, and kernel
//! families so barrier scopes, cluster peer arrivals, proxy fences, and `tcgen05` TMEM barriers
//! are never formatted ad hoc in multiple modules.

pub use rime_schedule::ir::{MemorySpace, Scope};
use crate::codegen::inst::{
    Addr, EmitPtx, Imm, Operand, PtxInst as Inst, PtxStmt as Stmt, ScalarOp as S,
    Scope as BarrierScope, immediate as n, register as r,
};

/// Emits a CTA-wide named barrier `bar.sync {barrier_id};`.
#[inline]
pub fn emit_bar_sync(body: &mut impl EmitPtx, barrier_id: u32) {
    body.emit(Stmt::instruction(Inst::BarSync { id: barrier_id, threads: None, aligned: true }));
}

/// Order consumption before slot reuse, including the asynchronous
/// proxy when the next user crosses that boundary.
pub(crate) fn emit_slot_release(body: &mut impl EmitPtx, asynchronous: bool) {
    if asynchronous {
        body.emit(Stmt::instruction(Inst::ProxyFence { cluster: false }));
    }
    emit_bar_sync(body, 0);
}

/// Emits a warp convergence barrier `bar.warp.sync 0x{mask:08x};`.
#[inline]
pub fn emit_warp_sync(body: &mut impl EmitPtx, mask: u32) {
    body.emit(Stmt::instruction(Inst::BarWarpSync { mask: Operand::Imm(Imm::Hex(mask.into())) }));
}

/// Emits a full cluster-wide barrier (`barrier.cluster.arrive.release.aligned` + `wait.acquire`).
#[inline]
pub fn emit_cluster_barrier(body: &mut impl EmitPtx) {
    body.emit_all([Stmt::instruction(Inst::ClusterArrive), Stmt::instruction(Inst::ClusterWait)]);
}

/// Emits warp leader election `elect.sync _|{pred}, 0xffffffff;`.
#[inline]
pub fn emit_elect_sync(body: &mut impl EmitPtx, pred: &str) {
    body.emit(Stmt::instruction(Inst::ElectSync {
        dst: None, pred: pred.into(), mask: Operand::Imm(Imm::Hex(u32::MAX.into())),
    }));
}

/// Wraps a single-lane uniform issue block in one converged `elect.sync` region so `ptxas` never
/// if-converts uniform TMA/async instructions across divergent warp groups.
///
/// When `single_warp` is `false`, warps other than warp 0 skip via a uniform `{tid_reg} < 32`
/// branch before electing one lane of warp 0; when `true`, the caller already branched uniformly
/// to one warp whose 32 lanes arrive converged.
pub fn emit_elected_region<B: EmitPtx>(
    body: &mut B,
    pred: &str,
    done_label: &str,
    single_warp: bool,
    tid_reg: &str,
    issue: impl FnOnce(&mut B),
) {
    if !single_warp {
        body.emit(Stmt::scalar(S::SetpLtU32, pred, [r(tid_reg), n(32)]));
        body.emit(Stmt::guarded(pred, true, Inst::Bra { target: done_label.into() }));
    }
    // Independent thread scheduling must not let a lane enter the next election
    // while the previous leader is still issuing its transactions.
    emit_warp_sync(body, u32::MAX);
    emit_elect_sync(body, pred);
    body.emit(Stmt::guarded(pred, true, Inst::Bra { target: done_label.into() }));
    issue(body);
    body.emit(Stmt::Label(done_label.into()));
    emit_warp_sync(body, u32::MAX);
}

fn barrier_scope(scope: Scope) -> Result<BarrierScope, String> {
    match scope {
        Scope::Warp | Scope::Warpgroup | Scope::Cta => Ok(BarrierScope::Cta),
        Scope::Cluster => Ok(BarrierScope::Cluster),
        Scope::Device => Err("mbarrier does not support Scope::Device".into()),
    }
}

pub fn emit_mbar_init(
    body: &mut impl EmitPtx,
    bar_reg: &str,
    count: u32,
    pred: Option<(&str, bool)>,
) {
    body.emit(Stmt::Op {
        guard: pred.map(|(name, negated)| crate::codegen::inst::Guard { pred: name.into(), negated }),
        inst: Inst::MbarInit { addr: bar_reg.into(), arrivals: n(count.into()) },
    });
}

/// Emits `[@pred ]mbarrier.inval.shared::cta.b64 [{bar_reg}];`.
pub fn emit_mbar_inval(body: &mut impl EmitPtx, bar_reg: &str, pred: Option<&str>) {
    body.emit(Stmt::Op {
        guard: pred.map(|pred| crate::codegen::inst::Guard { pred: pred.into(), negated: false }),
        inst: Inst::MbarInval { addr: bar_reg.into() },
    });
}

/// Emits `fence.mbarrier_init.release.cluster;` publishing initialized cluster mbarriers.
#[inline]
pub fn emit_fence_mbarrier_init_cluster(body: &mut impl EmitPtx) {
    body.emit(Stmt::instruction(Inst::MbarInitFence));
}

/// Emits a scoped `mbarrier.arrive[.expect_tx].release.{cta,cluster}.shared::{cta,cluster}.b64`.
pub fn emit_mbar_arrive(
    body: &mut impl EmitPtx,
    bar_reg: &str,
    scope: Scope,
    tx_bytes: Option<Operand>,
    pred: Option<&str>,
) -> Result<(), String> {
    body.emit(Stmt::Op {
        guard: pred.map(|pred| crate::codegen::inst::Guard { pred: pred.into(), negated: false }),
        inst: Inst::MbarArrive {
            scope: barrier_scope(scope)?, relaxed: false, addr: bar_reg.into(), expect_tx: tx_bytes,
        },
    });
    Ok(())
}

fn emit_cluster_peer_mbar_arrive_raw(
    body: &mut impl EmitPtx,
    local_bar_u32: &str,
    peer: Operand,
    peer_u64_tmp: &str,
    relaxed: bool,
) {
    body.emit_all([
        Stmt::scalar(S::CvtU64U32, peer_u64_tmp, [r(local_bar_u32)]),
        Stmt::instruction(Inst::MapaCluster {
            dst: peer_u64_tmp.into(), addr: r(peer_u64_tmp), cta: peer, bits64: true,
        }),
        Stmt::instruction(Inst::MbarArrive {
            scope: BarrierScope::Cluster, relaxed, addr: Addr { base: r(peer_u64_tmp), offset: 0 }, expect_tx: None,
        }),
    ]);
}

/// Remaps CTA-local mbarrier address `local_bar_u32` onto cluster peer `peer_cta_rank` via
/// `mapa.shared::cluster.u64` and issues a cluster-scoped release arrival on the peer mbarrier.
pub fn emit_cluster_peer_mbar_arrive(
    body: &mut impl EmitPtx,
    local_bar_u32: &str,
    peer_cta_rank: u32,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, n(peer_cta_rank.into()), peer_u64_tmp, false);
}

/// Relaxed cluster peer mbarrier arrival for async-proxy-only readers (e.g. Hopper WGMMA
/// ordered by `wgmma.wait_group`): avoids `.release.cluster`'s `MEMBAR.ALL.GPU` drain of
/// in-flight producer TMA copies on every K-step.
pub fn emit_cluster_peer_mbar_arrive_relaxed(
    body: &mut impl EmitPtx,
    local_bar_u32: &str,
    peer_cta_rank: u32,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, n(peer_cta_rank.into()), peer_u64_tmp, true);
}

/// Maps `local_bar_u32` onto the dynamic cluster CTA rank in `peer_rank_u32` and executes
/// `mbarrier.arrive.release.cluster.shared::cluster.b64`.
pub fn emit_cluster_peer_mbar_arrive_reg(
    body: &mut impl EmitPtx,
    local_bar_u32: &str,
    peer_rank_u32: &str,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, r(peer_rank_u32), peer_u64_tmp, false);
}

/// Maps `local_bar_u32` onto the dynamic cluster CTA rank in `peer_rank_u32` and executes
/// `mbarrier.arrive.relaxed.cluster.shared::cluster.b64` (zero `MEMBAR.ALL.GPU`).
pub fn emit_cluster_peer_mbar_arrive_reg_relaxed(
    body: &mut impl EmitPtx,
    local_bar_u32: &str,
    peer_rank_u32: &str,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, r(peer_rank_u32), peer_u64_tmp, true);
}

/// PTX 8.6+ directional restricted cluster release + `.relaxed.cluster` arrival fanning out across
/// every CTA rank `0..cluster_ctas` (`local_bar_u32`), avoiding full `MEMBAR.ALL.GPU` flushes on
/// Blackwell clusters while crediting every waiting peer rank.
pub fn emit_mbar_arrive_cluster_restricted(
    body: &mut impl EmitPtx,
    local_bar_u32: &str,
    peer_u64_tmp: &str,
    cluster_ctas: u32,
) {
    body.emit(Stmt::instruction(Inst::AsyncGenericFence { acquire: false }));
    for dst_rank in 0..cluster_ctas {
        emit_cluster_peer_mbar_arrive_relaxed(body, local_bar_u32, dst_rank, peer_u64_tmp);
    }
}

/// Emits a parity spin-wait loop on a CTA-local mbarrier (`shared::cta`) with `cta` or `cluster`
/// acquire semantics.
pub fn emit_mbar_try_wait_spin(
    body: &mut impl EmitPtx,
    label: &str,
    wait_pred: &str,
    bar_reg: &str,
    parity_expr: &str,
    scope: Scope,
) -> Result<(), String> {
    super::schedule::builder::emit_mbar_wait(
        body, label, wait_pred, bar_reg, r(parity_expr), barrier_scope(scope)? == BarrierScope::Cluster,
    );
    Ok(())
}

/// Emits an async/tensor-memory proxy ordering fence lowered from `rime_schedule::ir::{MemorySpace, Scope}`.
pub fn emit_proxy_fence(
    body: &mut impl EmitPtx,
    space: MemorySpace,
    scope: Scope,
) -> Result<(), String> {
    match (space, scope) {
        (MemorySpace::Smem, Scope::Warp | Scope::Warpgroup | Scope::Cta) => {
            body.emit(Stmt::instruction(Inst::ProxyFence { cluster: false }));
            Ok(())
        }
        (MemorySpace::Smem, Scope::Cluster) => {
            body.emit(Stmt::instruction(Inst::ProxyFence { cluster: true }));
            Ok(())
        }
        (MemorySpace::Gmem, Scope::Cta | Scope::Cluster | Scope::Device) => {
            body.emit(Stmt::instruction(Inst::GlobalProxyFence));
            Ok(())
        }
        (MemorySpace::Tmem, _) => {
            body.emit(Stmt::instruction(Inst::Tcgen05Fence { after_sync: false }));
            Ok(())
        }
        other => Err(format!("unsupported PTX proxy fence for {other:?}")),
    }
}

/// Emits Blackwell `tcgen05.dealloc.cta_group::{1,2}.sync.aligned.b32`.
pub fn emit_tmem_dealloc(
    body: &mut impl EmitPtx,
    cta_group: u8,
    tmem_base_reg: &str,
    columns: u32,
    pred: Option<&str>,
) {
    debug_assert!(matches!(cta_group, 1 | 2));
    body.emit(Stmt::Op {
        guard: pred.map(|pred| crate::codegen::inst::Guard { pred: pred.into(), negated: false }),
        inst: Inst::Tcgen05Dealloc { group: cta_group.into(), base: r(tmem_base_reg), columns },
    });
}

/// Emits Blackwell `tcgen05.fence::before_thread_sync` + CTA/cluster sync +
/// `tcgen05.fence::after_thread_sync` (PTX ISA §9.7.18.6.4.4).
pub fn emit_tmem_sync_barrier(body: &mut impl EmitPtx, cta_group: u8) {
    debug_assert!(matches!(cta_group, 1 | 2));
    body.emit(Stmt::instruction(Inst::Tcgen05Fence { after_sync: false }));
    if cta_group == 2 {
        emit_cluster_barrier(body);
    } else {
        emit_bar_sync(body, 0);
    }
    body.emit(Stmt::instruction(Inst::Tcgen05Fence { after_sync: true }));
}

/// Advances a ring slot index `stage_reg` in `0..stages`, wrapping back to `0` and flipping phase
/// parity `parity_reg` via `wrap_pred` whenever a lap completes.
pub fn emit_ring_advance(
    body: &mut impl EmitPtx,
    stage_reg: &str,
    parity_reg: &str,
    wrap_pred: &str,
    stages: u32,
) {
    debug_assert!(stages >= 1);
    if stages == 1 {
        body.emit(Stmt::scalar(S::XorB32, parity_reg, [r(parity_reg), n(1)]));
        return;
    }
    body.emit_all([
        Stmt::scalar(S::AddU32, stage_reg, [r(stage_reg), n(1)]),
        Stmt::scalar(S::SetpEqU32, wrap_pred, [r(stage_reg), n(stages.into())]),
        Stmt::guarded(wrap_pred, false, Inst::Scalar { op: S::MovU32, dst: stage_reg.into(), srcs: vec![n(0)] }),
        Stmt::guarded(wrap_pred, false, Inst::Scalar { op: S::XorB32, dst: parity_reg.into(), srcs: vec![r(parity_reg), n(1)] }),
    ]);
}
