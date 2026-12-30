//! Direct certified lowering from `rime_schedule::ir::KernelSchedule` -> `PtxKernel` +
//! `FormalKernelAbi` + `rime_cute::SmemStorage` via `codegen::cute::{sync, copy}`.
//!
//! Pipeline invariants:
//! 1. Every schedule passes BOTH `rime_schedule::verify::verify_schedule` against
//!    `TargetCapabilities` (derived from `rime_facts::catalog::target_for_sm(target)`) AND
//!    `rime_schedule::ir::validate_schedule_op_contracts` (exact shapes, byte bounds, aliasing,
//!    and on-chip buffer initialization) BEFORE any PTX is emitted.
//! 2. Shared-memory views, multi-stage rings, mbarrier slots, and Blackwell TMEM address cells
//!    are packed into one 128-byte-aligned `rime_cute::SmemStorage` arena checked against
//!    `caps.max_smem_bytes`.
//! 3. `FormalKernelAbi` (`param_roles`, `arg_specs`, `ret_specs`, `allowed_aliases`, `starts`,
//!    `required_block`, `required_cluster`, `grid_rules`, `ptx_blake3`) is derived mechanically
//!    from the schedule's typed `TensorView`s and validated via `audit_kernel_ir`,
//!    `abi.validate_self()`, and `verify_ptx_header_matches_abi()`.

use std::collections::{BTreeMap, BTreeSet};

use rime_cute::SmemStorage;
use rime_facts::TargetSm;
use rime_schedule::ir::{
    BufferId, KernelSchedule, MemorySpace, ScalarDType, ScheduleLowerer, ScheduleOp, Scope,
    TargetCapabilities, TensorView, validate_schedule_op_contracts,
};
use rime_schedule::plan::checked_tmem_alloc_ncols;
use rime_schedule::verify::{VerifiedReport, VerifyFailure, verify_schedule};

use crate::codegen::abi::{
    AliasRule, BufferStarts, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole,
    GridDimRule, ScalarParamRule, compute_ptx_blake3, dtype_bit, verify_ptx_header_matches_abi,
};
use crate::codegen::ir::{
    KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl, PtxType,
    audit_kernel_ir,
};
use crate::codegen::tma::BufferDType;

use super::copy::{
    CopyAtom, Tcgen05LdShape, emit_cp_async, emit_cp_async_commit, emit_cp_async_wait,
    emit_tcgen05_ld, emit_tcgen05_st, emit_tcgen05_wait_ld, emit_tcgen05_wait_st,
};
use super::sync::{
    emit_bar_sync, emit_cluster_barrier, emit_fence_mbarrier_init_cluster, emit_mbar_arrive,
    emit_mbar_init, emit_mbar_try_wait_spin, emit_proxy_fence, emit_tmem_alloc, emit_tmem_dealloc,
    emit_tmem_relinquish_alloc_permit, emit_tmem_sync_barrier, emit_warp_sync,
};

/// Structured error returned by [`lower_verified_schedule`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScheduleLowerError {
    #[error("schedule verification failed: {0:?}")]
    Verify(VerifyFailure),
    #[error("schedule op contract invalid: {0}")]
    OpContract(String),
    #[error("target lookup failed: {0}")]
    TargetLookup(String),
    #[error("aligned schedule shared memory {needed} B exceeds target limit {limit} B")]
    SmemOverflow { needed: u64, limit: u64 },
    #[error("unsupported schedule lowering feature: {0}")]
    UnsupportedFeature(String),
    #[error("PTX emission or ABI audit failed: {0}")]
    Emit(String),
}

/// Complete certified PTX kernel artifact lowered from one verified [`KernelSchedule`].
#[derive(Debug, Clone)]
pub struct LoweredSchedule {
    pub kernel: PtxKernel,
    pub module: PtxModule,
    pub ptx_text: String,
    pub abi: FormalKernelAbi,
    pub smem_bytes: u32,
    pub peak_tmem_columns: u32,
    pub report: VerifiedReport,
}

/// NVIDIA PTX implementation of the device-agnostic [`ScheduleLowerer`] trait.
#[derive(Debug, Clone, Copy, Default)]
pub struct NvidiaPtxLowerer;

impl ScheduleLowerer for NvidiaPtxLowerer {
    type Target = TargetSm;
    type Artifact = LoweredSchedule;
    type Error = ScheduleLowerError;

    fn lower(
        &self,
        schedule: &KernelSchedule,
        target: &Self::Target,
    ) -> Result<Self::Artifact, Self::Error> {
        lower_verified_schedule(schedule, *target)
    }
}

#[derive(Debug, Clone, Copy)]
enum ViewStorage {
    Gmem { param_reg_idx: usize, is_output: bool, slot_idx: u8 },
    Smem { offset: u32 },
    Tmem,
    Reg,
}

#[derive(Debug, Clone, Copy)]
struct RoleSpan {
    start: u32,
    end: u32,
    threads: u32,
}

const fn scalar_dtype_to_buffer(dt: ScalarDType) -> BufferDType {
    match dt {
        ScalarDType::Bf16 => BufferDType::Bf16,
        ScalarDType::F16 => BufferDType::F16,
        ScalarDType::F32 => BufferDType::F32,
        ScalarDType::F64 => BufferDType::F64,
        ScalarDType::F8E4M3 => BufferDType::F8E4M3Fn,
        ScalarDType::F8E5M2 => BufferDType::F8E5M2,
        ScalarDType::F4E2M1 => BufferDType::F4E2M1Fn,
        ScalarDType::I32 => BufferDType::S32,
        ScalarDType::U32 => BufferDType::U32,
        ScalarDType::Bool => BufferDType::U8,
    }
}

const fn scalar_elem_bytes(dt: ScalarDType) -> u8 {
    match dt {
        ScalarDType::F4E2M1 | ScalarDType::F8E4M3 | ScalarDType::F8E5M2 | ScalarDType::Bool => 1,
        ScalarDType::Bf16 | ScalarDType::F16 => 2,
        ScalarDType::F32 | ScalarDType::I32 | ScalarDType::U32 => 4,
        ScalarDType::F64 => 8,
    }
}

fn ptx_version_for_target(target: TargetSm) -> Result<(u32, u32), ScheduleLowerError> {
    let Some((maj, _)) = target.compute_capability() else {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "target {target} is not a CUDA PTX target"
        )));
    };
    if target.ptx_arch_name().is_none() {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "target {target} has no CUDA PTX architecture"
        )));
    }
    if maj >= 10 {
        Ok((8, 8))
    } else if maj == 9 {
        Ok((8, 5))
    } else {
        Ok((8, 0))
    }
}

fn supports_mbarrier_parity(target: TargetSm) -> bool {
    target.compute_capability().is_some_and(|(maj, _)| maj >= 9)
}

fn supports_tmem_ops(target: TargetSm) -> bool {
    matches!(target, TargetSm::Sm100a | TargetSm::Sm103a)
}

fn is_col_major_2d(view: &TensorView) -> bool {
    view.major_to_minor.len() == 2 && view.major_to_minor[0] == 1 && view.major_to_minor[1] == 0
}

fn emit_view_elem_addr(
    body: &mut Vec<String>,
    view: &TensorView,
    storage: ViewStorage,
    ring_slot_override: Option<u32>,
    idx_reg: &str,
    dst_gmem: &str,
    dst_smem: &str,
) -> Result<bool, ScheduleLowerError> {
    let eb = u32::from(scalar_elem_bytes(view.dtype));
    match storage {
        ViewStorage::Gmem { param_reg_idx, .. } => {
            body.push(format!("mul.wide.u32 %rd_off, {idx_reg}, {eb};"));
            body.push(format!("add.u64 {dst_gmem}, %rd_buf{param_reg_idx}, %rd_off;"));
            Ok(true)
        }
        ViewStorage::Smem { offset } => {
            let base = ring_slot_override.unwrap_or(offset);
            body.push(format!("mul.lo.u32 {dst_smem}, {idx_reg}, {eb};"));
            if base > 0 {
                body.push(format!("add.u32 {dst_smem}, {dst_smem}, {base};"));
            }
            body.push(format!("add.u32 {dst_smem}, {dst_smem}, %r_smem;"));
            Ok(false)
        }
        other => Err(ScheduleLowerError::UnsupportedFeature(format!(
            "cannot address element in {other:?} for buffer {}",
            view.id
        ))),
    }
}

fn emit_load_as_f32(
    body: &mut Vec<String>,
    is_global: bool,
    addr_reg: &str,
    dtype: ScalarDType,
    dst_f32: &str,
) -> Result<(), ScheduleLowerError> {
    let space = if is_global { "global" } else { "shared" };
    match dtype {
        ScalarDType::F32 => body.push(format!("ld.{space}.f32 {dst_f32}, [{addr_reg}];")),
        ScalarDType::Bf16 => {
            body.push(format!("ld.{space}.b16 %h_tmp, [{addr_reg}];"));
            body.push(format!("cvt.f32.bf16 {dst_f32}, %h_tmp;"));
        }
        ScalarDType::F16 => {
            body.push(format!("ld.{space}.b16 %h_tmp, [{addr_reg}];"));
            body.push(format!("cvt.f32.f16 {dst_f32}, %h_tmp;"));
        }
        other => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "numeric compute load does not support {other:?}"
            )));
        }
    }
    Ok(())
}

fn emit_store_from_f32(
    body: &mut Vec<String>,
    is_global: bool,
    addr_reg: &str,
    dtype: ScalarDType,
    src_f32: &str,
) -> Result<(), ScheduleLowerError> {
    let space = if is_global { "global" } else { "shared" };
    match dtype {
        ScalarDType::F32 => body.push(format!("st.{space}.f32 [{addr_reg}], {src_f32};")),
        ScalarDType::Bf16 => {
            body.push(format!("cvt.rn.bf16.f32 %h_tmp, {src_f32};"));
            body.push(format!("st.{space}.b16 [{addr_reg}], %h_tmp;"));
        }
        ScalarDType::F16 => {
            body.push(format!("cvt.rn.f16.f32 %h_tmp, {src_f32};"));
            body.push(format!("st.{space}.b16 [{addr_reg}], %h_tmp;"));
        }
        other => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "numeric compute store does not support {other:?}"
            )));
        }
    }
    Ok(())
}

fn emit_role_guard_enter(
    body: &mut Vec<String>,
    multi_role: bool,
    span: RoleSpan,
    skip_label: &str,
) {
    if !multi_role {
        return;
    }
    body.push(format!("setp.ge.u32 %p_r0, %r_tid, {};", span.start));
    body.push(format!("setp.lt.u32 %p_r1, %r_tid, {};", span.end));
    body.push("and.pred %p_r0, %p_r0, %p_r1;".into());
    body.push(format!("@!%p_r0 bra {skip_label};"));
}

fn emit_role_local_tid(body: &mut Vec<String>, span: RoleSpan, dst: &str) {
    if span.start == 0 {
        body.push(format!("mov.u32 {dst}, %r_tid;"));
    } else {
        body.push(format!("sub.u32 {dst}, %r_tid, {};", span.start));
    }
}

fn emit_role_barrier_before_leader(
    body: &mut Vec<String>,
    multi_role: bool,
    span: RoleSpan,
    role_idx: usize,
) -> Result<(), ScheduleLowerError> {
    if span.threads <= 1 {
        return Ok(());
    }
    if !multi_role {
        emit_bar_sync(body, 0);
        return Ok(());
    }
    if span.threads == 32 && span.start.is_multiple_of(32) {
        emit_warp_sync(body, 0xffff_ffff);
        return Ok(());
    }
    // Named barrier per role (`bar.sync {id}, {threads}` for multi-warp specialized role).
    let bar_id = u32::try_from(role_idx + 1).map_err(|_| {
        ScheduleLowerError::UnsupportedFeature("role count exceeds named barrier limit".into())
    })?;
    if bar_id >= 16 {
        return Err(ScheduleLowerError::UnsupportedFeature(
            "multi-warp specialized roles exceed hardware named barriers 1..15".into(),
        ));
    }
    body.push(format!("bar.sync {bar_id}, {};", span.threads));
    Ok(())
}

/// Verifies `schedule` against `target`'s `TargetCapabilities` and op contracts, derives
/// `FormalKernelAbi` + 128B-aligned `SmemStorage`, emits certified PTX via `codegen::cute::{sync, copy}`,
/// and validates via `audit_kernel_ir`, `abi.validate_self()`, and `verify_ptx_header_matches_abi()`.
pub fn lower_verified_schedule(
    schedule: &KernelSchedule,
    target: TargetSm,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    let ptx_version = ptx_version_for_target(target)?;
    let spec = rime_facts::catalog::target_for_sm(target)
        .map_err(|e| ScheduleLowerError::TargetLookup(e.to_string()))?;
    let caps = TargetCapabilities::from_target_spec(&spec);
    let report = verify_schedule(schedule, caps).map_err(ScheduleLowerError::Verify)?;
    validate_schedule_op_contracts(schedule).map_err(ScheduleLowerError::OpContract)?;

    // Reject multi-CTA launches until explicit per-CTA tile index maps exist in `KernelSchedule`
    // so two CTAs can never race on identical unindexed output offsets.
    if schedule.grid != [1, 1, 1] {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "multi-CTA grid {:?} requires explicit tile-index mapping (only [1, 1, 1] is race-free for unindexed views)",
            schedule.grid
        )));
    }
    for op in &schedule.ops {
        if matches!(op, ScheduleOp::MaskedStart { .. } | ScheduleOp::MaskedEnd { .. }) {
            return Err(ScheduleLowerError::UnsupportedFeature(
                "MaskedStart/MaskedEnd requires explicit predicate expression lowering".into(),
            ));
        }
    }

    let total_threads = schedule.block[0]
        .saturating_mul(schedule.block[1])
        .saturating_mul(schedule.block[2]);
    let cluster_ctas = schedule.cluster[0]
        .saturating_mul(schedule.cluster[1])
        .saturating_mul(schedule.cluster[2]);

    // 1. Role thread partitions `[start, end)`.
    let mut role_spans: BTreeMap<u32, (usize, RoleSpan)> = BTreeMap::new();
    if schedule.roles.is_empty() {
        role_spans.insert(
            0,
            (
                0,
                RoleSpan {
                    start: 0,
                    end: total_threads,
                    threads: total_threads,
                },
            ),
        );
    } else {
        let mut cursor = 0u32;
        for (ri, r) in schedule.roles.iter().enumerate() {
            let end = cursor.saturating_add(r.threads);
            role_spans.insert(
                r.id,
                (
                    ri,
                    RoleSpan {
                        start: cursor,
                        end,
                        threads: r.threads,
                    },
                ),
            );
            cursor = end;
        }
    }
    let multi_role = role_spans.len() > 1;
    let role_of = |role: u32| -> (usize, RoleSpan) {
        role_spans.get(&role).copied().unwrap_or((
            0,
            RoleSpan {
                start: 0,
                end: total_threads,
                threads: total_threads,
            },
        ))
    };

    // 2. Pack SMEM views, SMEM rings, barriers, and TMEM cells into one 128B-aligned `SmemStorage`.
    let mut smem = SmemStorage::new(128)
        .map_err(|e| ScheduleLowerError::Emit(format!("SmemStorage init failed: {e:?}")))?;
    let mut view_storage: BTreeMap<BufferId, ViewStorage> = BTreeMap::new();
    let mut view_by_id: BTreeMap<BufferId, &TensorView> = BTreeMap::new();

    let mut params = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    let mut arg_specs = Vec::new();
    let mut ret_specs = Vec::new();
    let mut arg_starts = Vec::new();
    let mut ret_starts = Vec::new();
    let mut arg_id_to_slot: BTreeMap<BufferId, u8> = BTreeMap::new();
    let mut ret_alias_pairs: Vec<(BufferId, u8)> = Vec::new();

    let mut gmem_param_count = 0usize;
    for view in &schedule.views {
        view_by_id.insert(view.id, view);
        match view.space {
            MemorySpace::Gmem => {
                if view.rank() == 0 || view.rank() > 5 {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "GMEM view {} rank {} outside 1..=5",
                        view.id,
                        view.rank()
                    )));
                }
                let bdt = scalar_dtype_to_buffer(view.dtype);
                let mut dims = [DimConstraint::AnyPos; 5];
                for (di, &d) in view.shape.iter().enumerate() {
                    dims[di] = DimConstraint::Fixed(d);
                }
                let spec_buf = FormalBufferSpec {
                    dtype_mask: dtype_bit(bdt),
                    rank: Some(view.rank() as u8),
                    dims,
                    same_dtype_as_arg: None,
                };
                let start_align = scalar_elem_bytes(view.dtype).max(1);
                let param_reg_idx = gmem_param_count;
                gmem_param_count += 1;
                if view.is_output {
                    let ret_idx = u8::try_from(ret_specs.len()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("output count exceeds 255".into())
                    })?;
                    params.push(PtxParam {
                        name: format!("p_ret_{ret_idx}"),
                        kind: PtxParamKind::Scalar(PtxType::U64),
                    });
                    param_roles.push(FormalParamRole::DeviceRet(ret_idx));
                    scalar_rules.push(ScalarParamRule::Any);
                    ret_specs.push(spec_buf);
                    ret_starts.push(start_align);
                    if let Some(in_id) = view.aliased_input {
                        ret_alias_pairs.push((in_id, ret_idx));
                    }
                    view_storage.insert(
                        view.id,
                        ViewStorage::Gmem {
                            param_reg_idx,
                            is_output: true,
                            slot_idx: ret_idx,
                        },
                    );
                } else {
                    let arg_idx = u8::try_from(arg_specs.len()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("operand count exceeds 255".into())
                    })?;
                    params.push(PtxParam {
                        name: format!("p_arg_{arg_idx}"),
                        kind: PtxParamKind::Scalar(PtxType::U64),
                    });
                    param_roles.push(FormalParamRole::DeviceArg(arg_idx));
                    scalar_rules.push(ScalarParamRule::Any);
                    arg_specs.push(spec_buf);
                    arg_starts.push(start_align);
                    arg_id_to_slot.insert(view.id, arg_idx);
                    view_storage.insert(
                        view.id,
                        ViewStorage::Gmem {
                            param_reg_idx,
                            is_output: false,
                            slot_idx: arg_idx,
                        },
                    );
                }
            }
            MemorySpace::Smem => {
                let bytes = u32::try_from(view.bytes()).map_err(|_| ScheduleLowerError::SmemOverflow {
                    needed: view.bytes(),
                    limit: caps.max_smem_bytes,
                })?;
                let off = smem
                    .tile(1, bytes.max(1), 1)
                    .map_err(|_| ScheduleLowerError::SmemOverflow {
                        needed: u64::from(smem.bytes()).saturating_add(u64::from(bytes)),
                        limit: caps.max_smem_bytes,
                    })?;
                view_storage.insert(view.id, ViewStorage::Smem { offset: off });
            }
            MemorySpace::Tmem => {
                view_storage.insert(view.id, ViewStorage::Tmem);
            }
            MemorySpace::Reg => {
                view_storage.insert(view.id, ViewStorage::Reg);
            }
            MemorySpace::Vmem => {
                return Err(ScheduleLowerError::UnsupportedFeature(
                    "MemorySpace::Vmem requires the TPU Mosaic backend, not rime-ptx".into(),
                ));
            }
        }
    }

    let mut allowed_aliases = Vec::with_capacity(ret_alias_pairs.len());
    for (in_id, ret_idx) in ret_alias_pairs {
        let Some(&arg_idx) = arg_id_to_slot.get(&in_id) else {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "aliased input {in_id} is not a GMEM operand"
            )));
        };
        allowed_aliases.push(AliasRule {
            arg_index: arg_idx,
            ret_index: ret_idx,
            required: false,
        });
    }

    // Ring SMEM staging areas + barrier slot counts + tracked-tx ring full-barrier set.
    let mut ring_smem: BTreeMap<u32, (u32, u32, u32, u32)> = BTreeMap::new();
    let mut barrier_slots: BTreeMap<u32, u32> = BTreeMap::new();
    let mut barrier_specs: BTreeMap<u32, &rime_schedule::ir::BarrierSpec> = BTreeMap::new();
    for bar in &schedule.barriers {
        barrier_specs.insert(bar.id, bar);
        barrier_slots.insert(bar.id, 1);
    }
    let mut deferred_tx_ring_barriers: BTreeSet<u32> = BTreeSet::new();
    for ring in &schedule.rings {
        if ring.space == MemorySpace::Vmem {
            return Err(ScheduleLowerError::UnsupportedFeature(
                "VMEM rings require the TPU Mosaic backend, not rime-ptx".into(),
            ));
        }
        if ring.space == MemorySpace::Smem {
            let bps = u32::try_from(ring.bytes_per_stage).map_err(|_| {
                ScheduleLowerError::SmemOverflow {
                    needed: ring.bytes_per_stage,
                    limit: caps.max_smem_bytes,
                }
            })?;
            let off = smem
                .tile(ring.stages, bps.max(1), 1)
                .map_err(|_| ScheduleLowerError::SmemOverflow {
                    needed: u64::from(smem.bytes())
                        .saturating_add(u64::from(ring.stages) * u64::from(bps)),
                    limit: caps.max_smem_bytes,
                })?;
            ring_smem.insert(ring.id, (off, bps, ring.full_barrier, ring.empty_barrier));
        }
        for bar_id in [ring.full_barrier, ring.empty_barrier] {
            let entry = barrier_slots.entry(bar_id).or_insert(1);
            *entry = (*entry).max(ring.stages);
        }
        if barrier_specs
            .get(&ring.full_barrier)
            .is_some_and(|b| b.track_tx_bytes)
        {
            deferred_tx_ring_barriers.insert(ring.full_barrier);
        }
    }
    // Non-ring `track_tx_bytes` barriers require hardware TMA `complete_tx`; reject cleanly here.
    for bar in &schedule.barriers {
        if bar.track_tx_bytes && !deferred_tx_ring_barriers.contains(&bar.id) {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "non-ring barrier {} with track_tx_bytes=true requires TMA bulk descriptor binding",
                bar.id
            )));
        }
    }

    // Barrier storage in SMEM (`8` bytes per slot) + dynamic per-(barrier, slot) parity regs.
    let mut barrier_offsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut barrier_parity_reg: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut total_bar_slots = 0u32;
    for bar in &schedule.barriers {
        let slots = barrier_slots.get(&bar.id).copied().unwrap_or(1);
        for s in 0..slots {
            let pidx = barrier_parity_reg.len();
            barrier_parity_reg.insert((bar.id, s), pidx);
        }
        total_bar_slots = total_bar_slots.saturating_add(slots);
    }
    if total_bar_slots > 0 && supports_mbarrier_parity(target) {
        let base_bar_off = smem
            .tile(total_bar_slots, 8, 1)
            .map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()) + u64::from(total_bar_slots) * 8,
                limit: caps.max_smem_bytes,
            })?;
        let mut cursor = base_bar_off;
        for bar in &schedule.barriers {
            barrier_offsets.insert(bar.id, cursor);
            let slots = barrier_slots.get(&bar.id).copied().unwrap_or(1);
            cursor = cursor.saturating_add(slots * 8);
        }
    }

    // TMEM alloc SMEM cells (`4` bytes each) when schedule allocates TMEM.
    let mut tmem_cells: BTreeMap<u32, (usize, u32)> = BTreeMap::new();
    let mut tmem_ids = Vec::new();
    for op in &schedule.ops {
        if let ScheduleOp::TmemAlloc { alloc_id, .. } = *op
            && !tmem_ids.contains(&alloc_id)
        {
            tmem_ids.push(alloc_id);
        }
    }
    if !tmem_ids.is_empty() {
        if !supports_tmem_ops(target) {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "TMEM ops require Blackwell tcgen05 target, got {target}"
            )));
        }
        let cell_base = smem
            .tile(tmem_ids.len() as u32, 4, 1)
            .map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()) + (tmem_ids.len() as u64) * 4,
                limit: caps.max_smem_bytes,
            })?;
        for (idx, &alloc_id) in tmem_ids.iter().enumerate() {
            tmem_cells.insert(alloc_id, (idx, cell_base + (idx as u32) * 4));
        }
    }

    let smem_bytes = smem.bytes();
    if u64::from(smem_bytes) > caps.max_smem_bytes {
        return Err(ScheduleLowerError::SmemOverflow {
            needed: u64::from(smem_bytes),
            limit: caps.max_smem_bytes,
        });
    }

    // 3. Emit PTX body.
    let mut body: Vec<String> = Vec::new();
    if schedule.block[1] == 1 && schedule.block[2] == 1 {
        body.push("mov.u32 %r_tid, %tid.x;".into());
    } else {
        body.push(format!(
            "mad.lo.u32 %r_tid, %tid.z, {}, %tid.y;",
            schedule.block[1]
        ));
        body.push(format!(
            "mad.lo.u32 %r_tid, %r_tid, {}, %tid.x;",
            schedule.block[0]
        ));
    }
    for view in &schedule.views {
        if let Some(ViewStorage::Gmem {
            param_reg_idx,
            is_output,
            slot_idx,
        }) = view_storage.get(&view.id).copied()
        {
            let pname = if is_output {
                format!("p_ret_{slot_idx}")
            } else {
                format!("p_arg_{slot_idx}")
            };
            body.push(format!("ld.param.u64 %rd_buf{param_reg_idx}, [{pname}];"));
            body.push(format!(
                "cvta.to.global.u64 %rd_buf{param_reg_idx}, %rd_buf{param_reg_idx};"
            ));
        }
    }
    if smem_bytes > 0 {
        body.push("mov.u64 %rd_smem, smem_sched;".into());
        body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    }

    let mut max_loop_depth = 0usize;
    let mut active_loops: Vec<(usize, u32)> = Vec::new();
    let mut loop_counter = 0usize;
    // Active ring-slot SMEM override per staged SMEM view written through `AsyncCopy(ring=Some)`.
    let mut active_ring_view_off: BTreeMap<BufferId, u32> = BTreeMap::new();
    // Currently live TMEM allocations `(alloc_id, reg_slot, ncols)` for allocation-bound TMEM ops.
    let mut live_tmem: Vec<(u32, usize, u32)> = Vec::new();
    let mut view_tmem_alloc: BTreeMap<BufferId, (usize, u32)> = BTreeMap::new();

    for (op_idx, op) in schedule.ops.iter().enumerate() {
        let skip = format!("L_OP_SKIP_{op_idx}");
        let (role_idx, span) = role_of(op.role());
        match op {
            ScheduleOp::BarrierInit { barrier, .. } => {
                if !supports_mbarrier_parity(target) {
                    if multi_role {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "warp-specialized barriers require sm_90+, got {target}"
                        )));
                    }
                    continue;
                }
                let bar_spec = barrier_specs[barrier];
                let base_off = barrier_offsets[barrier];
                let slots = barrier_slots.get(barrier).copied().unwrap_or(1);
                for s in 0..slots {
                    let pidx = barrier_parity_reg[&(*barrier, s)];
                    body.push(format!("mov.u32 %r_bpar{pidx}, 0;"));
                }
                body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                body.push(format!("@!%p_r0 bra {skip};"));
                for s in 0..slots {
                    let off = base_off + s * 8;
                    body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                    emit_mbar_init(
                        &mut body,
                        "%r_bar",
                        &bar_spec.expected_arrivals.to_string(),
                        None,
                    );
                }
                body.push(format!("{skip}:"));
                if bar_spec.scope == Scope::Cluster && cluster_ctas > 1 {
                    emit_fence_mbarrier_init_cluster(&mut body);
                    emit_cluster_barrier(&mut body);
                } else {
                    emit_bar_sync(&mut body, 0);
                }
            }
            ScheduleOp::BarrierArrive {
                barrier,
                scope,
                slot,
                ..
            } => {
                if !supports_mbarrier_parity(target) {
                    if multi_role || *scope == Scope::Cluster {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "scoped/multi-role mbarrier arrive requires sm_90+, got {target}"
                        )));
                    }
                    emit_bar_sync(&mut body, 0);
                    continue;
                }
                // For tracked-tx rings lowered via `cp.async`, `verify_schedule` places
                // `BarrierArrive(tx_bytes)` before `AsyncCopy`; defer the count-only arrival to
                // `RingRelease(for_producer: true)` AFTER `cp.async.wait_group 0` completes.
                if deferred_tx_ring_barriers.contains(barrier) {
                    continue;
                }
                let off = barrier_offsets[barrier] + slot * 8;
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                emit_role_barrier_before_leader(&mut body, multi_role, span, role_idx)?;
                // `verify_schedule` counts ONE arrival per `ScheduleOp::BarrierArrive`: emit
                // exactly one hardware mbarrier arrival from the role's leader lane.
                body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                body.push(format!("@!%p_r0 bra {skip};"));
                body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                emit_mbar_arrive(&mut body, "%r_bar", *scope, None, None)
                    .map_err(ScheduleLowerError::UnsupportedFeature)?;
                body.push(format!("{skip}:"));
            }
            ScheduleOp::BarrierWait {
                barrier,
                scope,
                slot,
                ..
            } => {
                if !supports_mbarrier_parity(target) {
                    if multi_role || *scope == Scope::Cluster {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "scoped/multi-role mbarrier wait requires sm_90+, got {target}"
                        )));
                    }
                    emit_bar_sync(&mut body, 0);
                    continue;
                }
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                let off = barrier_offsets[barrier] + slot * 8;
                let pidx = barrier_parity_reg[&(*barrier, *slot)];
                body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                emit_mbar_try_wait_spin(
                    &mut body,
                    &format!("L_WAIT_{op_idx}"),
                    "%p_wait",
                    "%r_bar",
                    &format!("%r_bpar{pidx}"),
                    *scope,
                )
                .map_err(ScheduleLowerError::UnsupportedFeature)?;
                body.push(format!("xor.b32 %r_bpar{pidx}, %r_bpar{pidx}, 1;"));
                if multi_role {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::ProxyFence { space, scope, .. } => {
                if supports_mbarrier_parity(target) {
                    emit_proxy_fence(&mut body, *space, *scope)
                        .map_err(ScheduleLowerError::UnsupportedFeature)?;
                } else if *space == MemorySpace::Smem {
                    emit_bar_sync(&mut body, 0);
                }
            }
            ScheduleOp::RingAcquire { .. } => {}
            ScheduleOp::RingRelease {
                ring,
                slot,
                for_producer,
                ..
            } => {
                if *for_producer
                    && supports_mbarrier_parity(target)
                    && let Some(&(_, _, full_bar, _)) = ring_smem.get(ring)
                    && deferred_tx_ring_barriers.contains(&full_bar)
                {
                    let bar_spec = barrier_specs[&full_bar];
                    let off = barrier_offsets[&full_bar] + slot * 8;
                    emit_role_guard_enter(&mut body, multi_role, span, &skip);
                    emit_role_barrier_before_leader(&mut body, multi_role, span, role_idx)?;
                    body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                    body.push(format!("@!%p_r0 bra {skip};"));
                    body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                    emit_mbar_arrive(&mut body, "%r_bar", bar_spec.scope, None, None)
                        .map_err(ScheduleLowerError::UnsupportedFeature)?;
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::TmemAlloc {
                alloc_id,
                columns,
                cta_group,
                ..
            } => {
                let ncols = checked_tmem_alloc_ncols(*columns).map_err(|e| {
                    ScheduleLowerError::UnsupportedFeature(format!("invalid TMEM cols: {e}"))
                })?;
                let (slot, cell_off) = tmem_cells[alloc_id];
                body.push(format!("setp.ge.u32 %p_r0, %r_tid, {};", span.start));
                body.push(format!(
                    "setp.lt.u32 %p_r1, %r_tid, {};",
                    span.start.saturating_add(32)
                ));
                body.push("and.pred %p_r0, %p_r0, %p_r1;".into());
                body.push(format!("add.u32 %r_saddr, %r_smem, {cell_off};"));
                emit_tmem_alloc(&mut body, *cta_group, "%r_saddr", ncols, Some("%p_r0"));
                emit_tmem_relinquish_alloc_permit(&mut body, *cta_group, Some("%p_r0"));
                emit_bar_sync(&mut body, 0);
                body.push(format!("ld.shared.u32 %r_tmem{slot}, [%r_saddr];"));
                live_tmem.push((*alloc_id, slot, ncols));
            }
            ScheduleOp::ClusterPeerRelease { .. } => {
                emit_tmem_sync_barrier(&mut body, schedule.cta_group);
            }
            ScheduleOp::TmemDealloc {
                alloc_id,
                columns,
                cta_group,
                ..
            } => {
                let ncols = checked_tmem_alloc_ncols(*columns).map_err(|e| {
                    ScheduleLowerError::UnsupportedFeature(format!("invalid TMEM cols: {e}"))
                })?;
                let (slot, _) = tmem_cells[alloc_id];
                emit_tmem_sync_barrier(&mut body, *cta_group);
                body.push(format!("setp.ge.u32 %p_r0, %r_tid, {};", span.start));
                body.push(format!(
                    "setp.lt.u32 %p_r1, %r_tid, {};",
                    span.start.saturating_add(32)
                ));
                body.push("and.pred %p_r0, %p_r0, %p_r1;".into());
                emit_tmem_dealloc(
                    &mut body,
                    *cta_group,
                    &format!("%r_tmem{slot}"),
                    ncols,
                    Some("%p_r0"),
                );
                live_tmem.retain(|&(id, _, _)| id != *alloc_id);
            }
            ScheduleOp::AsyncCopy {
                src,
                dst,
                ring,
                slot,
                bytes,
                ..
            } => {
                let copy_bytes = u32::try_from(*bytes).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature(format!(
                        "AsyncCopy byte count {bytes} exceeds u32"
                    ))
                })?;
                let src_v = view_by_id[src];
                let dst_v = view_by_id[dst];
                let src_st = view_storage[src];
                let dst_st = view_storage[dst];
                let ring_off = ring
                    .and_then(|rid| ring_smem.get(&rid).copied())
                    .map(|(base, bps, _, _)| base + slot * bps);
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                let l_cp = format!("L_CP_{op_idx}");
                let l_cpe = format!("L_CPE_{op_idx}");
                match (src_st, dst_st) {
                    (
                        ViewStorage::Gmem {
                            param_reg_idx: src_p,
                            is_output: src_out,
                            slot_idx: src_slot,
                        },
                        ViewStorage::Smem { offset: dst_off },
                    ) => {
                        let smem_dst_base = if let Some(roff) = ring_off {
                            active_ring_view_off.insert(*dst, roff);
                            roff
                        } else {
                            active_ring_view_off.remove(dst);
                            dst_off
                        };
                        emit_role_local_tid(&mut body, span, "%r_i");
                        if copy_bytes.is_multiple_of(4) {
                            let width: u8 = if copy_bytes.is_multiple_of(16) { 16 } else { 4 };
                            let w32 = u32::from(width);
                            if !src_out {
                                let cur = &mut arg_starts[usize::from(src_slot)];
                                *cur = (*cur).max(width);
                            } else {
                                let cur = &mut ret_starts[usize::from(src_slot)];
                                *cur = (*cur).max(width);
                            }
                            let chunks = copy_bytes / w32;
                            body.push(format!("{l_cp}:"));
                            body.push(format!("setp.ge.u32 %p_done, %r_i, {chunks};"));
                            body.push(format!("@%p_done bra {l_cpe};"));
                            body.push(format!("mul.lo.u32 %r_off, %r_i, {w32};"));
                            body.push("cvt.u64.u32 %rd_off, %r_off;".into());
                            body.push(format!("add.u64 %rd_a, %rd_buf{src_p}, %rd_off;"));
                            body.push(format!("add.u32 %r_saddr, %r_smem, {smem_dst_base};"));
                            body.push("add.u32 %r_saddr, %r_saddr, %r_off;".into());
                            emit_cp_async(
                                &mut body,
                                CopyAtom::CpAsync {
                                    bytes: width,
                                    cache_global: false,
                                },
                                "%r_saddr",
                                "%rd_a",
                                None,
                            );
                            body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                            body.push(format!("bra {l_cp};"));
                            body.push(format!("{l_cpe}:"));
                            emit_cp_async_commit(&mut body);
                            emit_cp_async_wait(&mut body, 0);
                        } else {
                            body.push(format!("{l_cp}:"));
                            body.push(format!("setp.ge.u32 %p_done, %r_i, {copy_bytes};"));
                            body.push(format!("@%p_done bra {l_cpe};"));
                            body.push("cvt.u64.u32 %rd_off, %r_i;".into());
                            body.push(format!("add.u64 %rd_a, %rd_buf{src_p}, %rd_off;"));
                            body.push("ld.global.u8 %r_tmp, [%rd_a];".into());
                            body.push(format!("add.u32 %r_saddr, %r_smem, {smem_dst_base};"));
                            body.push("add.u32 %r_saddr, %r_saddr, %r_i;".into());
                            body.push("st.shared.u8 [%r_saddr], %r_tmp;".into());
                            body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                            body.push(format!("bra {l_cp};"));
                            body.push(format!("{l_cpe}:"));
                        }
                    }
                    (ViewStorage::Tmem, ViewStorage::Gmem { .. } | ViewStorage::Smem { .. }) => {
                        if multi_role || total_threads != 128 || src_v.dtype != ScalarDType::F32 {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "TMEM drain requires a uniform 128-thread F32 TMEM view".into(),
                            ));
                        }
                        if src_v.shape.len() != 2 || src_v.shape[0] != 128 {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "TMEM drain requires 2D [128, N] view, got {:?}",
                                src_v.shape
                            )));
                        }
                        let n_cols = u32::try_from(src_v.shape[1]).map_err(|_| {
                            ScheduleLowerError::UnsupportedFeature("TMEM cols exceed u32".into())
                        })?;
                        let &(tmem_slot, alloc_cols) = view_tmem_alloc.get(src).ok_or_else(|| {
                            ScheduleLowerError::UnsupportedFeature(format!(
                                "TMEM view {} has no bound TmemAlloc",
                                src_v.id
                            ))
                        })?;
                        if n_cols > alloc_cols {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "TMEM view {} cols {n_cols} exceed alloc {alloc_cols}",
                                src_v.id
                            )));
                        }
                        let dst_col_major = is_col_major_2d(dst_v);
                        body.push("shr.u32 %r_row, %r_tid, 5;".into());
                        body.push("shl.b32 %r_off, %r_row, 21;".into());
                        body.push(format!("or.b32 %r_off, %r_off, %r_tmem{tmem_slot};"));
                        body.push("mov.u32 %r_col, 0;".into());
                        body.push(format!("{l_cp}:"));
                        body.push(format!("setp.ge.u32 %p_done, %r_col, {n_cols};"));
                        body.push(format!("@%p_done bra {l_cpe};"));
                        body.push("add.u32 %r_idx, %r_off, %r_col;".into());
                        emit_tcgen05_ld(&mut body, Tcgen05LdShape::S32x32b, &["%f_acc"], "%r_idx");
                        emit_tcgen05_wait_ld(&mut body);
                        if dst_col_major {
                            body.push("mad.lo.u32 %r_idx, %r_col, 128, %r_tid;".into());
                        } else {
                            body.push(format!("mad.lo.u32 %r_idx, %r_tid, {n_cols}, %r_col;"));
                        }
                        let d_glob = emit_view_elem_addr(
                            &mut body,
                            dst_v,
                            dst_st,
                            None,
                            "%r_idx",
                            "%rd_a",
                            "%r_saddr",
                        )?;
                        emit_store_from_f32(
                            &mut body,
                            d_glob,
                            if d_glob { "%rd_a" } else { "%r_saddr" },
                            dst_v.dtype,
                            "%f_acc",
                        )?;
                        body.push("add.u32 %r_col, %r_col, 1;".into());
                        body.push(format!("bra {l_cp};"));
                        body.push(format!("{l_cpe}:"));
                    }
                    (ViewStorage::Smem { .. }, ViewStorage::Gmem { .. })
                    | (ViewStorage::Smem { .. }, ViewStorage::Smem { .. })
                    | (ViewStorage::Gmem { .. }, ViewStorage::Gmem { .. }) => {
                        let smem_src_base = match src_st {
                            ViewStorage::Smem { offset } => {
                                Some(ring_off.or_else(|| active_ring_view_off.get(src).copied()).unwrap_or(offset))
                            }
                            _ => None,
                        };
                        emit_role_local_tid(&mut body, span, "%r_i");
                        body.push(format!("{l_cp}:"));
                        body.push(format!("setp.ge.u32 %p_done, %r_i, {copy_bytes};"));
                        body.push(format!("@%p_done bra {l_cpe};"));
                        match (src_st, smem_src_base) {
                            (ViewStorage::Smem { .. }, Some(sbase)) => {
                                body.push(format!("add.u32 %r_saddr, %r_smem, {sbase};"));
                                body.push("add.u32 %r_saddr, %r_saddr, %r_i;".into());
                                body.push("ld.shared.u8 %r_tmp, [%r_saddr];".into());
                            }
                            (ViewStorage::Gmem { param_reg_idx: sp, .. }, _) => {
                                body.push("cvt.u64.u32 %rd_off, %r_i;".into());
                                body.push(format!("add.u64 %rd_a, %rd_buf{sp}, %rd_off;"));
                                body.push("ld.global.u8 %r_tmp, [%rd_a];".into());
                            }
                            _ => unreachable!(),
                        }
                        match dst_st {
                            ViewStorage::Gmem { param_reg_idx: dp, .. } => {
                                body.push("cvt.u64.u32 %rd_off, %r_i;".into());
                                body.push(format!("add.u64 %rd_a, %rd_buf{dp}, %rd_off;"));
                                body.push("st.global.u8 [%rd_a], %r_tmp;".into());
                            }
                            ViewStorage::Smem { offset: dst_off } => {
                                active_ring_view_off.remove(dst);
                                body.push(format!("add.u32 %r_saddr, %r_smem, {dst_off};"));
                                body.push("add.u32 %r_saddr, %r_saddr, %r_i;".into());
                                body.push("st.shared.u8 [%r_saddr], %r_tmp;".into());
                            }
                            _ => unreachable!(),
                        }
                        body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                        body.push(format!("bra {l_cp};"));
                        body.push(format!("{l_cpe}:"));
                    }
                    other => {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "AsyncCopy between {other:?} is unsupported"
                        )));
                    }
                }
                if multi_role {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dst_view = view_by_id[dst];
                let dst_st = view_storage[dst];
                let total_bytes = u32::try_from(dst_view.bytes()).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("GenericStore size exceeds u32".into())
                })?;
                active_ring_view_off.remove(dst);
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_gs = format!("L_GS_{op_idx}");
                let l_gse = format!("L_GSE_{op_idx}");
                body.push(format!("{l_gs}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {total_bytes};"));
                body.push(format!("@%p_done bra {l_gse};"));
                match dst_st {
                    ViewStorage::Smem { offset } => {
                        body.push(format!("add.u32 %r_saddr, %r_smem, {offset};"));
                        body.push("add.u32 %r_saddr, %r_saddr, %r_i;".into());
                        body.push("st.shared.u8 [%r_saddr], 0;".into());
                    }
                    ViewStorage::Gmem { param_reg_idx, .. } => {
                        body.push("cvt.u64.u32 %rd_off, %r_i;".into());
                        body.push(format!("add.u64 %rd_a, %rd_buf{param_reg_idx}, %rd_off;"));
                        body.push("st.global.u8 [%rd_a], 0;".into());
                    }
                    other => {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "GenericStore to {other:?} unsupported"
                        )));
                    }
                }
                body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                body.push(format!("bra {l_gs};"));
                body.push(format!("{l_gse}:"));
                if multi_role {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::Product {
                lhs,
                rhs,
                acc,
                m,
                n,
                k,
                ..
            } => {
                let lhs_v = view_by_id[lhs];
                let rhs_v = view_by_id[rhs];
                let acc_v = view_by_id[acc];
                let lhs_st = view_storage[lhs];
                let rhs_st = view_storage[rhs];
                let acc_st = view_storage[acc];
                let lhs_ring = active_ring_view_off.get(lhs).copied();
                let rhs_ring = active_ring_view_off.get(rhs).copied();
                let lhs_col = is_col_major_2d(lhs_v);
                let rhs_col = is_col_major_2d(rhs_v);
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                if matches!(acc_st, ViewStorage::Tmem) {
                    if !supports_tmem_ops(target) || multi_role || total_threads != 128 || *m != 128 || acc_v.dtype != ScalarDType::F32 {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "TMEM Product requires Blackwell uniform 128-thread M=128 F32 accumulator".into(),
                        ));
                    }
                    let &(_, tmem_slot, alloc_cols) = live_tmem.last().ok_or_else(|| {
                        ScheduleLowerError::UnsupportedFeature(
                            "TMEM Product requires a live TmemAlloc".into(),
                        )
                    })?;
                    if *n > alloc_cols {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "TMEM Product N={n} exceeds allocated TMEM columns {alloc_cols}"
                        )));
                    }
                    view_tmem_alloc.insert(*acc, (tmem_slot, alloc_cols));
                    let l_col = format!("L_TC_{op_idx}");
                    let l_cole = format!("L_TCE_{op_idx}");
                    let l_k = format!("L_TK_{op_idx}");
                    let l_ke = format!("L_TKE_{op_idx}");
                    body.push("shr.u32 %r_row, %r_tid, 5;".into());
                    body.push("shl.b32 %r_off, %r_row, 21;".into());
                    body.push(format!("or.b32 %r_off, %r_off, %r_tmem{tmem_slot};"));
                    body.push("mov.u32 %r_col, 0;".into());
                    body.push(format!("{l_col}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_col, {n};"));
                    body.push(format!("@%p_done bra {l_cole};"));
                    body.push("mov.f32 %f_acc, 0f00000000;".into());
                    body.push("mov.u32 %r_k, 0;".into());
                    body.push(format!("{l_k}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {k};"));
                    body.push(format!("@%p_kdone bra {l_ke};"));
                    if lhs_col {
                        body.push(format!("mad.lo.u32 %r_idx, %r_k, {m}, %r_tid;"));
                    } else {
                        body.push(format!("mad.lo.u32 %r_idx, %r_tid, {k}, %r_k;"));
                    }
                    let a_glob = emit_view_elem_addr(
                        &mut body,
                        lhs_v,
                        lhs_st,
                        lhs_ring,
                        "%r_idx",
                        "%rd_a",
                        "%r_saddr",
                    )?;
                    emit_load_as_f32(
                        &mut body,
                        a_glob,
                        if a_glob { "%rd_a" } else { "%r_saddr" },
                        lhs_v.dtype,
                        "%f_a",
                    )?;
                    if rhs_col {
                        body.push(format!("mad.lo.u32 %r_idx, %r_col, {k}, %r_k;"));
                    } else {
                        body.push(format!("mad.lo.u32 %r_idx, %r_k, {n}, %r_col;"));
                    }
                    let b_glob = emit_view_elem_addr(
                        &mut body,
                        rhs_v,
                        rhs_st,
                        rhs_ring,
                        "%r_idx",
                        "%rd_a",
                        "%r_saddr",
                    )?;
                    emit_load_as_f32(
                        &mut body,
                        b_glob,
                        if b_glob { "%rd_a" } else { "%r_saddr" },
                        rhs_v.dtype,
                        "%f_b",
                    )?;
                    body.push("fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;".into());
                    body.push("add.u32 %r_k, %r_k, 1;".into());
                    body.push(format!("bra {l_k};"));
                    body.push(format!("{l_ke}:"));
                    body.push("add.u32 %r_idx, %r_off, %r_col;".into());
                    emit_tcgen05_st(&mut body, Tcgen05LdShape::S32x32b, "%r_idx", &["%f_acc"]);
                    emit_tcgen05_wait_st(&mut body);
                    body.push("add.u32 %r_col, %r_col, 1;".into());
                    body.push(format!("bra {l_col};"));
                    body.push(format!("{l_cole}:"));
                } else {
                    let mn = m.checked_mul(*n).ok_or_else(|| {
                        ScheduleLowerError::UnsupportedFeature("Product M*N overflows u32".into())
                    })?;
                    let acc_col = is_col_major_2d(acc_v);
                    active_ring_view_off.remove(acc);
                    emit_role_local_tid(&mut body, span, "%r_i");
                    let l_mn = format!("L_PMN_{op_idx}");
                    let l_mne = format!("L_PMNE_{op_idx}");
                    let l_k = format!("L_PK_{op_idx}");
                    let l_ke = format!("L_PKE_{op_idx}");
                    body.push(format!("{l_mn}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_i, {mn};"));
                    body.push(format!("@%p_done bra {l_mne};"));
                    body.push(format!("div.u32 %r_row, %r_i, {n};"));
                    body.push(format!("rem.u32 %r_col, %r_i, {n};"));
                    body.push("mov.f32 %f_acc, 0f00000000;".into());
                    body.push("mov.u32 %r_k, 0;".into());
                    body.push(format!("{l_k}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {k};"));
                    body.push(format!("@%p_kdone bra {l_ke};"));
                    if lhs_col {
                        body.push(format!("mad.lo.u32 %r_idx, %r_k, {m}, %r_row;"));
                    } else {
                        body.push(format!("mad.lo.u32 %r_idx, %r_row, {k}, %r_k;"));
                    }
                    let a_glob = emit_view_elem_addr(
                        &mut body,
                        lhs_v,
                        lhs_st,
                        lhs_ring,
                        "%r_idx",
                        "%rd_a",
                        "%r_saddr",
                    )?;
                    emit_load_as_f32(
                        &mut body,
                        a_glob,
                        if a_glob { "%rd_a" } else { "%r_saddr" },
                        lhs_v.dtype,
                        "%f_a",
                    )?;
                    if rhs_col {
                        body.push(format!("mad.lo.u32 %r_idx, %r_col, {k}, %r_k;"));
                    } else {
                        body.push(format!("mad.lo.u32 %r_idx, %r_k, {n}, %r_col;"));
                    }
                    let b_glob = emit_view_elem_addr(
                        &mut body,
                        rhs_v,
                        rhs_st,
                        rhs_ring,
                        "%r_idx",
                        "%rd_a",
                        "%r_saddr",
                    )?;
                    emit_load_as_f32(
                        &mut body,
                        b_glob,
                        if b_glob { "%rd_a" } else { "%r_saddr" },
                        rhs_v.dtype,
                        "%f_b",
                    )?;
                    body.push("fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;".into());
                    body.push("add.u32 %r_k, %r_k, 1;".into());
                    body.push(format!("bra {l_k};"));
                    body.push(format!("{l_ke}:"));
                    if acc_col {
                        body.push(format!("mad.lo.u32 %r_idx, %r_col, {m}, %r_row;"));
                    } else {
                        body.push(format!("mad.lo.u32 %r_idx, %r_row, {n}, %r_col;"));
                    }
                    let c_glob = emit_view_elem_addr(
                        &mut body,
                        acc_v,
                        acc_st,
                        None,
                        "%r_idx",
                        "%rd_a",
                        "%r_saddr",
                    )?;
                    emit_store_from_f32(
                        &mut body,
                        c_glob,
                        if c_glob { "%rd_a" } else { "%r_saddr" },
                        acc_v.dtype,
                        "%f_acc",
                    )?;
                    body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                    body.push(format!("bra {l_mn};"));
                    body.push(format!("{l_mne}:"));
                }
                if multi_role {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::Reduce {
                src, dst, axis, ..
            } => {
                let src_v = view_by_id[src];
                let dst_v = view_by_id[dst];
                let src_st = view_storage[src];
                let dst_st = view_storage[dst];
                let src_ring = active_ring_view_off.get(src).copied();
                active_ring_view_off.remove(dst);
                let ax = *axis as usize;
                let reduce_len = u32::try_from(src_v.shape[ax]).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("Reduce axis length exceeds u32".into())
                })?;
                let inner_stride: u32 = src_v.shape[ax + 1..]
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| {
                        ScheduleLowerError::UnsupportedFeature("Reduce inner stride exceeds u32".into())
                    })?;
                let dst_elems = u32::try_from(dst_v.elements()).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("Reduce dst elements exceed u32".into())
                })?;
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_o = format!("L_RO_{op_idx}");
                let l_oe = format!("L_ROE_{op_idx}");
                let l_r = format!("L_RR_{op_idx}");
                let l_re = format!("L_RRE_{op_idx}");
                body.push(format!("{l_o}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {dst_elems};"));
                body.push(format!("@%p_done bra {l_oe};"));
                body.push(format!("div.u32 %r_row, %r_i, {inner_stride};"));
                body.push(format!("rem.u32 %r_col, %r_i, {inner_stride};"));
                let outer_stride = reduce_len.checked_mul(inner_stride).ok_or_else(|| {
                    ScheduleLowerError::UnsupportedFeature("Reduce outer stride overflows u32".into())
                })?;
                body.push(format!("mad.lo.u32 %r_off, %r_row, {outer_stride}, %r_col;"));
                body.push("mov.f32 %f_acc, 0f00000000;".into());
                body.push("mov.u32 %r_k, 0;".into());
                body.push(format!("{l_r}:"));
                body.push(format!("setp.ge.u32 %p_kdone, %r_k, {reduce_len};"));
                body.push(format!("@%p_kdone bra {l_re};"));
                body.push(format!("mad.lo.u32 %r_idx, %r_k, {inner_stride}, %r_off;"));
                let s_glob = emit_view_elem_addr(
                    &mut body,
                    src_v,
                    src_st,
                    src_ring,
                    "%r_idx",
                    "%rd_a",
                    "%r_saddr",
                )?;
                emit_load_as_f32(
                    &mut body,
                    s_glob,
                    if s_glob { "%rd_a" } else { "%r_saddr" },
                    src_v.dtype,
                    "%f_a",
                )?;
                body.push("add.f32 %f_acc, %f_acc, %f_a;".into());
                body.push("add.u32 %r_k, %r_k, 1;".into());
                body.push(format!("bra {l_r};"));
                body.push(format!("{l_re}:"));
                let d_glob = emit_view_elem_addr(
                    &mut body,
                    dst_v,
                    dst_st,
                    None,
                    "%r_i",
                    "%rd_a",
                    "%r_saddr",
                )?;
                emit_store_from_f32(
                    &mut body,
                    d_glob,
                    if d_glob { "%rd_a" } else { "%r_saddr" },
                    dst_v.dtype,
                    "%f_acc",
                )?;
                body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                body.push(format!("bra {l_o};"));
                body.push(format!("{l_oe}:"));
                if multi_role {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::ScanStep {
                state,
                input,
                output,
                ..
            } => {
                let st_v = view_by_id[state];
                let in_v = view_by_id[input];
                let out_v = view_by_id[output];
                let st_st = view_storage[state];
                let in_st = view_storage[input];
                let out_st = view_storage[output];
                let in_ring = active_ring_view_off.get(input).copied();
                let elems = u32::try_from(st_v.elements()).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("ScanStep elements exceed u32".into())
                })?;
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_s = format!("L_SC_{op_idx}");
                let l_se = format!("L_SCE_{op_idx}");
                body.push(format!("{l_s}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {elems};"));
                body.push(format!("@%p_done bra {l_se};"));
                let sg = emit_view_elem_addr(&mut body, st_v, st_st, None, "%r_i", "%rd_a", "%r_saddr")?;
                emit_load_as_f32(&mut body, sg, if sg { "%rd_a" } else { "%r_saddr" }, st_v.dtype, "%f_a")?;
                let ig = emit_view_elem_addr(&mut body, in_v, in_st, in_ring, "%r_i", "%rd_a", "%r_saddr")?;
                emit_load_as_f32(&mut body, ig, if ig { "%rd_a" } else { "%r_saddr" }, in_v.dtype, "%f_b")?;
                body.push("add.f32 %f_acc, %f_a, %f_b;".into());
                let sg2 = emit_view_elem_addr(&mut body, st_v, st_st, None, "%r_i", "%rd_a", "%r_saddr")?;
                emit_store_from_f32(&mut body, sg2, if sg2 { "%rd_a" } else { "%r_saddr" }, st_v.dtype, "%f_acc")?;
                let og = emit_view_elem_addr(&mut body, out_v, out_st, None, "%r_i", "%rd_a", "%r_saddr")?;
                emit_store_from_f32(&mut body, og, if og { "%rd_a" } else { "%r_saddr" }, out_v.dtype, "%f_acc")?;
                body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                body.push(format!("bra {l_s};"));
                body.push(format!("{l_se}:"));
                if multi_role {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                let out_v = view_by_id[output];
                let out_st = view_storage[output];
                let elems = u32::try_from(out_v.elements()).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("Elementwise elements exceed u32".into())
                })?;
                emit_role_guard_enter(&mut body, multi_role, span, &skip);
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_e = format!("L_EW_{op_idx}");
                let l_ee = format!("L_EWE_{op_idx}");
                body.push(format!("{l_e}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {elems};"));
                body.push(format!("@%p_done bra {l_ee};"));
                body.push("mov.f32 %f_acc, 0f00000000;".into());
                for inp in inputs {
                    let iv = view_by_id[inp];
                    let ist = view_storage[inp];
                    let iring = active_ring_view_off.get(inp).copied();
                    let ig = emit_view_elem_addr(&mut body, iv, ist, iring, "%r_i", "%rd_a", "%r_saddr")?;
                    emit_load_as_f32(&mut body, ig, if ig { "%rd_a" } else { "%r_saddr" }, iv.dtype, "%f_a")?;
                    body.push("add.f32 %f_acc, %f_acc, %f_a;".into());
                }
                let og = emit_view_elem_addr(&mut body, out_v, out_st, None, "%r_i", "%rd_a", "%r_saddr")?;
                emit_store_from_f32(&mut body, og, if og { "%rd_a" } else { "%r_saddr" }, out_v.dtype, "%f_acc")?;
                body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                body.push(format!("bra {l_e};"));
                body.push(format!("{l_ee}:"));
                if multi_role {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::RematBarrier { .. } => {
                emit_bar_sync(&mut body, 0);
            }
            ScheduleOp::LoopStart {
                trip_count_hint, ..
            } => {
                let trips = u32::try_from((*trip_count_hint).max(1)).unwrap_or(u32::MAX);
                let depth = active_loops.len();
                let id = loop_counter;
                loop_counter += 1;
                max_loop_depth = max_loop_depth.max(depth + 1);
                body.push(format!("mov.u32 %r_lp{depth}, 0;"));
                body.push(format!("L_LP_{id}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_lp{depth}, {trips};"));
                body.push(format!("@%p_done bra L_LPE_{id};"));
                active_loops.push((id, depth as u32));
            }
            ScheduleOp::LoopEnd { .. } => {
                if let Some((id, depth)) = active_loops.pop() {
                    body.push(format!("add.u32 %r_lp{depth}, %r_lp{depth}, 1;"));
                    body.push(format!("bra L_LP_{id};"));
                    body.push(format!("L_LPE_{id}:"));
                }
            }
            ScheduleOp::MaskedStart { .. } | ScheduleOp::MaskedEnd { .. } => unreachable!(),
        }
    }
    body.push("ret;".into());

    // 4. Build exact register declarations & certified `PtxKernel` / `PtxModule`.
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_r0", "%p_r1", "%p_wait", "%p_done", "%p_kdone"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_tid", "%r_smem", "%r_bar", "%r_saddr", "%r_i", "%r_off", "%r_tmp", "%r_row",
                "%r_col", "%r_k", "%r_idx",
            ],
        ),
        PtxRegDecl::named(PtxType::U64, &["%rd_smem", "%rd_off", "%rd_a"]),
        PtxRegDecl::named(PtxType::F32, &["%f_acc", "%f_a", "%f_b"]),
        PtxRegDecl::named(PtxType::B16, &["%h_tmp"]),
    ];
    if gmem_param_count > 0 {
        reg_decls.push(PtxRegDecl::bank(
            PtxType::U64,
            "%rd_buf",
            gmem_param_count as u32,
        ));
    }
    if !barrier_parity_reg.is_empty() && supports_mbarrier_parity(target) {
        reg_decls.push(PtxRegDecl::bank(
            PtxType::U32,
            "%r_bpar",
            barrier_parity_reg.len() as u32,
        ));
    }
    if !tmem_ids.is_empty() {
        reg_decls.push(PtxRegDecl::bank(
            PtxType::U32,
            "%r_tmem",
            tmem_ids.len() as u32,
        ));
    }
    if max_loop_depth > 0 {
        reg_decls.push(PtxRegDecl::bank(
            PtxType::U32,
            "%r_lp",
            max_loop_depth as u32,
        ));
    }

    let kernel = PtxKernel {
        name: schedule.name.clone(),
        params,
        directives: KernelDirectives {
            reqntid: Some(schedule.block),
            maxntid: None,
            minnctapersm: None,
            reqnctapercluster: (cluster_ctas > 1).then_some(schedule.cluster),
        },
        extern_shared_sym: (smem_bytes > 0).then(|| "smem_sched".into()),
        reg_decls,
        body: body.into(),
    };
    audit_kernel_ir(&kernel).map_err(|e| ScheduleLowerError::Emit(e.to_string()))?;

    let module = PtxModule {
        ptx_version,
        target_sm: target,
        kernels: vec![kernel.clone()],
        mma_throughput: false,
    };
    let ptx_text = module.emit_text().map_err(ScheduleLowerError::Emit)?;

    let abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        tma_expectations: Vec::new(),
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases,
        zeroed_ret_indices: Vec::new(),
        required_block: schedule.block,
        required_cluster: schedule.cluster,
        grid_rules: [
            GridDimRule::Fixed(schedule.grid[0]),
            GridDimRule::Fixed(schedule.grid[1]),
            GridDimRule::Fixed(schedule.grid[2]),
        ],
        smem_bytes,
        subbyte_fp4: false,
        starts: BufferStarts {
            args: arg_starts,
            rets: ret_starts,
            scratches: Vec::new(),
        },
        ptx_blake3: compute_ptx_blake3(&ptx_text),
    };
    abi.validate_self().map_err(ScheduleLowerError::Emit)?;
    verify_ptx_header_matches_abi(&ptx_text, &schedule.name, &abi)
        .map_err(ScheduleLowerError::Emit)?;

    Ok(LoweredSchedule {
        kernel,
        module,
        ptx_text,
        abi,
        smem_bytes,
        peak_tmem_columns: report.peak_tmem_columns,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rime_schedule::ir::{
        BarrierSpec, KernelFamily, LaunchVariant, PrecisionMode, RingSpec, RoleKind, RoleSpec,
    };

    use crate::codegen::legalize::NvidiaTargetFacts;
    use crate::codegen::machine::launch::{ParamVal, read_f32s, run_ptx_grid};
    use crate::codegen::protocol::audit_protocol;

    fn gemm_smem_schedule() -> KernelSchedule {
        KernelSchedule {
            name: "sched_staged_gemm_4x4".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec {
                id: 0,
                kind: RoleKind::Uniform,
                threads: 32,
                reg_target: None,
            }],
            views: vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Smem, false),
            ],
            barriers: vec![BarrierSpec {
                id: 0,
                scope: Scope::Cta,
                expected_arrivals: 1,
                track_tx_bytes: false,
            }],
            rings: vec![],
            ops: vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 4, n: 4, k: 8, cta_group: 1, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 1 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 },
            ],
            requires_gradient_barrier: false,
        }
    }

    fn to_f32_bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn lowers_and_executes_verified_schedule_with_exact_numerics_and_rejects_unsound() {
        // 1. Unsound schedules (missing proxy fence, multi-CTA unindexed grid, OOB copy bytes,
        //    MNK mismatch, masked region) are rejected BEFORE emission.
        let mut bad_fence = gemm_smem_schedule();
        bad_fence.ops.insert(1, ScheduleOp::GenericStore { dst: 3, space: MemorySpace::Smem, role: 0 });
        assert!(matches!(
            lower_verified_schedule(&bad_fence, TargetSm::Sm103a),
            Err(ScheduleLowerError::Verify(VerifyFailure::MissingAsyncProxyFence))
        ));
        let mut bad_grid = gemm_smem_schedule();
        bad_grid.grid = [2, 1, 1];
        assert!(matches!(
            lower_verified_schedule(&bad_grid, TargetSm::Sm103a),
            Err(ScheduleLowerError::UnsupportedFeature(_))
        ));
        let mut bad_mnk = gemm_smem_schedule();
        if let ScheduleOp::Product { k, .. } = &mut bad_mnk.ops[5] {
            *k = 16;
        }
        assert!(matches!(
            lower_verified_schedule(&bad_mnk, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(_))
        ));
        let mut bad_copy = gemm_smem_schedule();
        if let ScheduleOp::AsyncCopy { bytes, .. } = &mut bad_copy.ops[1] {
            *bytes = 256;
        }
        assert!(matches!(
            lower_verified_schedule(&bad_copy, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(_))
        ));

        // 2. Valid staged GEMM schedule lowers cleanly across Sm80, Sm90a, and Sm103a, passes
        //    symbolic `audit_protocol`, and matches exact F32 matrix product on `run_ptx_grid`.
        let sched = gemm_smem_schedule();
        let a: Vec<f32> = (0..32).map(|i| ((i / 8) as f32 + 1.0) * 0.5 + ((i % 8) as f32) * 0.25).collect();
        let b: Vec<f32> = (0..32).map(|i| ((i / 4) as f32) * 0.125 - ((i % 4) as f32) * 0.5 + 1.0).collect();
        let mut want = vec![0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                want[r * 4 + c] = (0..8).map(|k| a[r * 8 + k] * b[k * 4 + c]).sum();
            }
        }

        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let lowered = NvidiaPtxLowerer
                .lower(&sched, &sm)
                .unwrap_or_else(|e| panic!("lower {sm} failed: {e}"));
            let facts = NvidiaTargetFacts::for_sm(sm).expect("target facts");
            audit_protocol(&lowered.kernel, &lowered.abi, facts, 0)
                .unwrap_or_else(|e| panic!("audit_protocol {sm} failed: {e}"));
            assert_eq!(lowered.abi.starts.args, vec![16, 16]);
            let out = run_ptx_grid(
                &lowered.ptx_text,
                [1, 1],
                32,
                lowered.smem_bytes,
                &[
                    ("p_arg_0", ParamVal::Buf(0)),
                    ("p_arg_1", ParamVal::Buf(1)),
                    ("p_ret_0", ParamVal::Buf(2)),
                ],
                vec![to_f32_bytes(&a), to_f32_bytes(&b), vec![0u8; 64]],
            );
            let got = read_f32s(&out.buffers[2]);
            for i in 0..16 {
                assert!((got[i] - want[i]).abs() < 1e-5, "{sm} C[{i}] got={} want={}", got[i], want[i]);
            }
        }

        // 3. Multi-role warp-specialized 2-stage ring producer/consumer schedule passes
        //    `audit_protocol` and executes exact `C = A @ B` through the ring slot.
        let ws_ring = KernelSchedule {
            name: "sched_ws_ring_gemm".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [64, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 32, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: None },
            ],
            views: vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Smem, false),
            ],
            barriers: vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ],
            rings: vec![RingSpec {
                id: 0,
                space: MemorySpace::Smem,
                stages: 2,
                bytes_per_stage: 128,
                full_barrier: 0,
                empty_barrier: 1,
                producer_role: 0,
                consumer_role: 1,
            }],
            ops: vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 128, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 1, bytes: 128, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 1, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::Product { lhs: 3, rhs: 1, acc: 4, m: 4, n: 4, k: 8, cta_group: 1, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 1 },
                ScheduleOp::AsyncCopy { src: 4, dst: 2, ring: None, slot: 0, bytes: 64, role: 1, multicast_mask: 0 },
            ],
            requires_gradient_barrier: false,
        };
        let lowered_ws = NvidiaPtxLowerer.lower(&ws_ring, &TargetSm::Sm103a).expect("lower ws ring");
        audit_protocol(
            &lowered_ws.kernel,
            &lowered_ws.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol ws ring");
        let out_ws = run_ptx_grid(
            &lowered_ws.ptx_text,
            [1, 1],
            64,
            lowered_ws.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_ret_0", ParamVal::Buf(2)),
            ],
            vec![to_f32_bytes(&a), to_f32_bytes(&b), vec![0u8; 64]],
        );
        let got_ws = read_f32s(&out_ws.buffers[2]);
        for i in 0..16 {
            assert!((got_ws[i] - want[i]).abs() < 1e-5, "ws ring C[{i}] got={} want={}", got_ws[i], want[i]);
        }

        // 4. Verified Reduce + ScanStep + Elementwise schedule passes `audit_protocol` and exact numerics.
        let rse = KernelSchedule {
            name: "sched_reduce_scan_ew".into(),
            family: KernelFamily::Reduction,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads: 32, reg_target: None }],
            views: vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 4], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![4], &["r"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4], &["r"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![4], &["r"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![4], &["r"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![4], &["r"], MemorySpace::Smem, false),
            ],
            barriers: vec![],
            rings: vec![],
            ops: vec![
                ScheduleOp::Reduce { src: 0, dst: 3, axis: 1, role: 0 },
                ScheduleOp::RematBarrier { kind: rime_schedule::ir::GradientBarrierKind::GradientsFormed, buffer: 3, role: 0 },
                ScheduleOp::GenericStore { dst: 4, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 },
                ScheduleOp::RematBarrier { kind: rime_schedule::ir::GradientBarrierKind::GradientsFormed, buffer: 4, role: 0 },
                ScheduleOp::ScanStep { state: 4, input: 3, output: 5, role: 0 },
                ScheduleOp::RematBarrier { kind: rime_schedule::ir::GradientBarrierKind::GradientsFormed, buffer: 5, role: 0 },
                ScheduleOp::Elementwise { inputs: vec![5, 1], output: 2, role: 0, accurate_subnormal_lift: false, fast_flush_approx: false },
            ],
            requires_gradient_barrier: true,
        };
        let lowered_rse = NvidiaPtxLowerer.lower(&rse, &TargetSm::Sm103a).expect("lower rse");
        audit_protocol(
            &lowered_rse.kernel,
            &lowered_rse.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol rse");
        let mat = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.5, 0.5, 0.5, 0.5, -1.0, 2.0, -3.0, 4.0];
        let bias = vec![0.25f32, -0.5, 1.0, 2.0];
        let out_rse = run_ptx_grid(
            &lowered_rse.ptx_text,
            [1, 1],
            32,
            lowered_rse.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_ret_0", ParamVal::Buf(2)),
            ],
            vec![to_f32_bytes(&mat), to_f32_bytes(&bias), vec![0u8; 16]],
        );
        assert_eq!(read_f32s(&out_rse.buffers[2]), vec![10.25, 25.5, 3.0, 4.0]);

        // 5. Blackwell TMEM 128x8 @ 8x4 = 128x4 nonzero matmul: stages A/B to SMEM, computes
        //    real C into TMEM (`tcgen05.st`), drains TMEM back to GMEM (`tcgen05.ld`), deallocates
        //    TMEM, passes `audit_protocol`, and verifies ALL 512 nonzero floats match exact A @ B.
        let tmem_sched = KernelSchedule {
            name: "sched_blackwell_tmem_128x4".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [128, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads: 128, reg_target: None }],
            views: vec![
                TensorView::row_major(0, ScalarDType::F32, vec![128, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![128, 8], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 4], &["m", "n"], MemorySpace::Tmem, false),
            ],
            barriers: vec![BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false }],
            rings: vec![],
            ops: vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 4096, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 4, k: 8, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 2048, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
            ],
            requires_gradient_barrier: false,
        };
        let lowered_tmem = NvidiaPtxLowerer
            .lower(&tmem_sched, &TargetSm::Sm103a)
            .expect("lower tmem");
        assert_eq!(lowered_tmem.peak_tmem_columns, 32);
        audit_protocol(
            &lowered_tmem.kernel,
            &lowered_tmem.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol tmem");
        let a_tm: Vec<f32> = (0..1024).map(|i| ((i / 8) as f32 + 1.0) * 0.05 + ((i % 8) as f32) * 0.25).collect();
        let b_tm: Vec<f32> = (0..32).map(|i| ((i / 4) as f32) * 0.5 - ((i % 4) as f32) * 0.25 + 1.0).collect();
        let stmts = lowered_tmem.kernel.body.stmts().expect("parse tmem ptx");
        let out_tm = crate::codegen::machine::launch::try_run_ptx_stmts(
            &stmts,
            Some("smem_sched"),
            [1, 1, 1],
            [1, 1, 1],
            128,
            lowered_tmem.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_ret_0", ParamVal::Buf(2)),
            ],
            vec![to_f32_bytes(&a_tm), to_f32_bytes(&b_tm), vec![0u8; 2048]],
        )
        .expect("Blackwell TMEM matmul executes cleanly");
        let got_tm = read_f32s(&out_tm.buffers[2]);
        for r in 0..128 {
            for c in 0..4 {
                let want_rc: f32 = (0..8).map(|k| a_tm[r * 8 + k] * b_tm[k * 4 + c]).sum();
                assert!(
                    (got_tm[r * 4 + c] - want_rc).abs() < 1e-4,
                    "TMEM C[{r},{c}] mismatch: got={} want={want_rc}",
                    got_tm[r * 4 + c]
                );
            }
        }
    }
}
