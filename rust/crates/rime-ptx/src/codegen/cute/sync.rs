//! Unified PTX synchronization, mbarrier, proxy-fence, warp-election, ring-advance, and Blackwell
//! TMEM lifecycle lowering parameterized over `rime_schedule::ir::{MemorySpace, Scope}`.
//!
//! Single source of truth shared across `prefetch.rs`, `tma.rs`, `cute/schedule.rs`, and kernel
//! families so barrier scopes, cluster peer arrivals, proxy fences, and `tcgen05` TMEM barriers
//! are never formatted ad hoc in multiple modules.

pub use rime_schedule::ir::{MemorySpace, Scope};

/// Emits a CTA-wide named barrier `bar.sync {barrier_id};`.
#[inline]
pub fn emit_bar_sync(body: &mut Vec<String>, barrier_id: u32) {
    body.push(format!("bar.sync {barrier_id};"));
}

/// Emits a warp convergence barrier `bar.warp.sync 0x{mask:08x};`.
#[inline]
pub fn emit_warp_sync(body: &mut Vec<String>, mask: u32) {
    body.push(format!("bar.warp.sync 0x{mask:08x};"));
}

/// Emits a full cluster-wide barrier (`barrier.cluster.arrive.release.aligned` + `wait.acquire`).
#[inline]
pub fn emit_cluster_barrier(body: &mut Vec<String>) {
    body.push("barrier.cluster.arrive.release.aligned;".into());
    body.push("barrier.cluster.wait.acquire.aligned;".into());
}

/// Emits warp leader election `elect.sync _|{pred}, 0xffffffff;`.
#[inline]
pub fn emit_elect_sync(body: &mut Vec<String>, pred: &str) {
    body.push(format!("elect.sync _|{pred}, 0xffffffff;"));
}

/// Wraps a single-lane uniform issue block in one converged `elect.sync` region so `ptxas` never
/// if-converts uniform TMA/async instructions across divergent warp groups.
///
/// When `single_warp` is `false`, warps other than warp 0 skip via a uniform `{tid_reg} < 32`
/// branch before electing one lane of warp 0; when `true`, the caller already branched uniformly
/// to one warp whose 32 lanes arrive converged.
pub fn emit_elected_region(
    body: &mut Vec<String>,
    pred: &str,
    done_label: &str,
    single_warp: bool,
    tid_reg: &str,
    issue: impl FnOnce(&mut Vec<String>),
) {
    if !single_warp {
        body.push(format!("setp.lt.u32 {pred}, {tid_reg}, 32;"));
        body.push(format!("@!{pred} bra {done_label};"));
    }
    // Independent thread scheduling must not let a lane enter the next election
    // while the previous leader is still issuing its transactions.
    emit_warp_sync(body, u32::MAX);
    emit_elect_sync(body, pred);
    body.push(format!("@!{pred} bra {done_label};"));
    issue(body);
    body.push(format!("{done_label}:"));
    emit_warp_sync(body, u32::MAX);
}

/// Maps `rime_schedule::ir::Scope` to PTX mbarrier `(scope_mod, space_mod)` qualifiers.
/// Rejects `Scope::Device`, which has no hardware mbarrier representation.
pub fn mbarrier_scope_qualifiers(scope: Scope) -> Result<(&'static str, &'static str), String> {
    match scope {
        Scope::Warp | Scope::Warpgroup | Scope::Cta => Ok(("cta", "shared::cta")),
        Scope::Cluster => Ok(("cluster", "shared::cluster")),
        Scope::Device => Err("mbarrier does not support Scope::Device".into()),
    }
}

/// Emits `[@pred ]mbarrier.init.shared::cta.b64 [{bar_reg}], {count_expr};`.
pub fn emit_mbar_init(
    body: &mut Vec<String>,
    bar_reg: &str,
    count_expr: &str,
    pred: Option<&str>,
) {
    let prefix = pred.map_or_else(String::new, |p| format!("@{p} "));
    body.push(format!("{prefix}mbarrier.init.shared::cta.b64 [{bar_reg}], {count_expr};"));
}

/// Emits `[@pred ]mbarrier.inval.shared::cta.b64 [{bar_reg}];`.
pub fn emit_mbar_inval(body: &mut Vec<String>, bar_reg: &str, pred: Option<&str>) {
    let prefix = pred.map_or_else(String::new, |p| format!("@{p} "));
    body.push(format!("{prefix}mbarrier.inval.shared::cta.b64 [{bar_reg}];"));
}

/// Emits `fence.mbarrier_init.release.cluster;` publishing initialized cluster mbarriers.
#[inline]
pub fn emit_fence_mbarrier_init_cluster(body: &mut Vec<String>) {
    body.push("fence.mbarrier_init.release.cluster;".into());
}

/// Emits a scoped `mbarrier.arrive[.expect_tx].release.{cta,cluster}.shared::{cta,cluster}.b64`.
pub fn emit_mbar_arrive(
    body: &mut Vec<String>,
    bar_reg: &str,
    scope: Scope,
    tx_bytes_expr: Option<&str>,
    pred: Option<&str>,
) -> Result<(), String> {
    let (scope_mod, space_mod) = mbarrier_scope_qualifiers(scope)?;
    let prefix = pred.map_or_else(String::new, |p| format!("@{p} "));
    match tx_bytes_expr {
        Some(tx) => body.push(format!(
            "{prefix}mbarrier.arrive.expect_tx.release.{scope_mod}.{space_mod}.b64 _, [{bar_reg}], {tx};"
        )),
        None => body.push(format!(
            "{prefix}mbarrier.arrive.release.{scope_mod}.{space_mod}.b64 _, [{bar_reg}];"
        )),
    }
    Ok(())
}

fn emit_cluster_peer_mbar_arrive_raw(
    body: &mut Vec<String>,
    local_bar_u32: &str,
    peer_expr: &str,
    peer_u64_tmp: &str,
    relaxed: bool,
) {
    let ord = if relaxed { "relaxed" } else { "release" };
    body.push(format!("cvt.u64.u32 {peer_u64_tmp}, {local_bar_u32};"));
    body.push(format!("mapa.shared::cluster.u64 {peer_u64_tmp}, {peer_u64_tmp}, {peer_expr};"));
    body.push(format!("mbarrier.arrive.{ord}.cluster.shared::cluster.b64 _, [{peer_u64_tmp}];"));
}

/// Remaps CTA-local mbarrier address `local_bar_u32` onto cluster peer `peer_cta_rank` via
/// `mapa.shared::cluster.u64` and issues a cluster-scoped release arrival on the peer mbarrier.
pub fn emit_cluster_peer_mbar_arrive(
    body: &mut Vec<String>,
    local_bar_u32: &str,
    peer_cta_rank: u32,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, &peer_cta_rank.to_string(), peer_u64_tmp, false);
}

/// Relaxed cluster peer mbarrier arrival for async-proxy-only readers (e.g. Hopper WGMMA
/// ordered by `wgmma.wait_group`): avoids `.release.cluster`'s `MEMBAR.ALL.GPU` drain of
/// in-flight producer TMA copies on every K-step.
pub fn emit_cluster_peer_mbar_arrive_relaxed(
    body: &mut Vec<String>,
    local_bar_u32: &str,
    peer_cta_rank: u32,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, &peer_cta_rank.to_string(), peer_u64_tmp, true);
}

/// Maps `local_bar_u32` onto the dynamic cluster CTA rank in `peer_rank_u32` and executes
/// `mbarrier.arrive.release.cluster.shared::cluster.b64`.
pub fn emit_cluster_peer_mbar_arrive_reg(
    body: &mut Vec<String>,
    local_bar_u32: &str,
    peer_rank_u32: &str,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, peer_rank_u32, peer_u64_tmp, false);
}

/// Maps `local_bar_u32` onto the dynamic cluster CTA rank in `peer_rank_u32` and executes
/// `mbarrier.arrive.relaxed.cluster.shared::cluster.b64` (zero `MEMBAR.ALL.GPU`).
pub fn emit_cluster_peer_mbar_arrive_reg_relaxed(
    body: &mut Vec<String>,
    local_bar_u32: &str,
    peer_rank_u32: &str,
    peer_u64_tmp: &str,
) {
    emit_cluster_peer_mbar_arrive_raw(body, local_bar_u32, peer_rank_u32, peer_u64_tmp, true);
}

/// PTX 8.6+ directional restricted cluster release + `.relaxed.cluster` arrival fanning out across
/// every CTA rank `0..cluster_ctas` (`local_bar_u32`), avoiding full `MEMBAR.ALL.GPU` flushes on
/// Blackwell clusters while crediting every waiting peer rank.
pub fn emit_mbar_arrive_cluster_restricted(
    body: &mut Vec<String>,
    local_bar_u32: &str,
    peer_u64_tmp: &str,
    cluster_ctas: u32,
) {
    body.push("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;".into());
    for dst_rank in 0..cluster_ctas.max(1) {
        body.extend([
            format!("cvt.u64.u32 {peer_u64_tmp}, {local_bar_u32};"),
            format!("mapa.shared::cluster.u64 {peer_u64_tmp}, {peer_u64_tmp}, {dst_rank};"),
            format!("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [{peer_u64_tmp}];"),
        ]);
    }
}

/// Emits a parity spin-wait loop on a CTA-local mbarrier (`shared::cta`) with `cta` or `cluster`
/// acquire semantics.
pub fn emit_mbar_try_wait_spin(
    body: &mut Vec<String>,
    label: &str,
    wait_pred: &str,
    bar_reg: &str,
    parity_expr: &str,
    scope: Scope,
) -> Result<(), String> {
    let (scope_mod, _) = mbarrier_scope_qualifiers(scope)?;
    body.push(format!("{label}:"));
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{scope_mod}.shared::cta.b64 {wait_pred}, [{bar_reg}], {parity_expr};"
    ));
    body.push(format!("@!{wait_pred} bra {label};"));
    Ok(())
}

/// Emits an async/tensor-memory proxy ordering fence lowered from `rime_schedule::ir::{MemorySpace, Scope}`.
pub fn emit_proxy_fence(
    body: &mut Vec<String>,
    space: MemorySpace,
    scope: Scope,
) -> Result<(), String> {
    match (space, scope) {
        (MemorySpace::Smem, Scope::Warp | Scope::Warpgroup | Scope::Cta) => {
            body.push("fence.proxy.async.shared::cta;".into());
            Ok(())
        }
        (MemorySpace::Smem, Scope::Cluster) => {
            body.push("fence.proxy.async.shared::cluster;".into());
            Ok(())
        }
        (MemorySpace::Gmem, Scope::Cta | Scope::Cluster | Scope::Device) => {
            body.push("fence.proxy.async.global;".into());
            Ok(())
        }
        (MemorySpace::Tmem, _) => {
            body.push("tcgen05.fence::before_thread_sync;".into());
            Ok(())
        }
        other => Err(format!("unsupported PTX proxy fence for {other:?}")),
    }
}

/// Emits Blackwell `tcgen05.dealloc.cta_group::{1,2}.sync.aligned.b32`.
pub fn emit_tmem_dealloc(
    body: &mut Vec<String>,
    cta_group: u8,
    tmem_base_reg: &str,
    columns: u32,
    pred: Option<&str>,
) {
    debug_assert!(matches!(cta_group, 1 | 2));
    let prefix = pred.map_or_else(String::new, |p| format!("@{p} "));
    body.push(format!(
        "{prefix}tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32 {tmem_base_reg}, {columns};"
    ));
}

/// Emits Blackwell `tcgen05.fence::before_thread_sync` + CTA/cluster sync +
/// `tcgen05.fence::after_thread_sync` (PTX ISA §9.7.18.6.4.4).
pub fn emit_tmem_sync_barrier(body: &mut Vec<String>, cta_group: u8) {
    debug_assert!(matches!(cta_group, 1 | 2));
    body.push("tcgen05.fence::before_thread_sync;".into());
    if cta_group == 2 {
        emit_cluster_barrier(body);
    } else {
        emit_bar_sync(body, 0);
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
}

/// Advances a ring slot index `stage_reg` in `0..stages`, wrapping back to `0` and flipping phase
/// parity `parity_reg` via `wrap_pred` whenever a lap completes.
pub fn emit_ring_advance(
    body: &mut Vec<String>,
    stage_reg: &str,
    parity_reg: &str,
    wrap_pred: &str,
    stages: u32,
) {
    debug_assert!(stages >= 1);
    if stages == 1 {
        body.push(format!("xor.b32 {parity_reg}, {parity_reg}, 1;"));
        return;
    }
    body.push(format!("add.u32 {stage_reg}, {stage_reg}, 1;"));
    body.push(format!("setp.eq.u32 {wrap_pred}, {stage_reg}, {stages};"));
    body.push(format!("@{wrap_pred} mov.u32 {stage_reg}, 0;"));
    body.push(format!("@{wrap_pred} xor.b32 {parity_reg}, {parity_reg}, 1;"));
}
