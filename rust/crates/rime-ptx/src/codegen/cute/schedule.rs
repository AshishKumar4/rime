//! Direct certified lowering from `rime_schedule::ir::KernelSchedule` -> `PtxKernel` +
//! `FormalKernelAbi` + `rime_cute::SmemStorage` via `codegen::cute::{sync, copy}`.
//!
//! Pipeline invariants:
//! 1. Every schedule passes BOTH `rime_schedule::verify::verify_schedule` against
//!    `TargetCapabilities` (derived from `rime_facts::catalog::target_for_sm(target)`) AND
//!    `rime_schedule::ir::validate_schedule_op_contracts` (producing the single authoritative
//!    `ScheduleAccessPlan` for ring offsets, consumer bindings, inter-role ordering, output
//!    coverage, and per-allocation TMEM slices).
//! 2. Shared-memory views, multi-stage rings, mbarrier slots, and Blackwell TMEM address cells
//!    are packed into one 128-byte-aligned `rime_cute::SmemStorage` arena checked against
//!    `caps.max_smem_bytes`.
//! 3. `FormalKernelAbi` is derived mechanically from typed `TensorView`s and validated via
//!    `audit_kernel_ir`, `abi.validate_self()`, and `verify_ptx_header_matches_abi()`.

mod product;
pub(crate) mod rows;
mod tma_ring;

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rime_cute::SmemStorage;
use rime_facts::TargetSm;
use rime_schedule::dynamic_work::{DYNAMIC_WORK_HEADER_BYTES, DynamicWorkBinding};
use rime_schedule::ir::{
    BufferId, KernelSchedule, MemorySpace, PrecisionMode, ScalarDType, ScheduleContractError,
    ScheduleAccessPlan, ScheduleLowerer, ScheduleOp, Scope, TargetCapabilities, TensorView,
};
use rime_schedule::plan::checked_tmem_alloc_ncols;
use rime_schedule::tile_graph::{
    ChunkDecayMode, DrainMode, GridAxis, GridRemap, ReduceKind, TileIndexSource, TileOpAttachment,
    TiledProgram, TiledProgramError, TiledScheduleLowerer, ViewTileMap,
    validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::{VerifiedReport, VerifyFailure};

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
    emit_bar_sync, emit_cluster_barrier, emit_cluster_peer_mbar_arrive,
    emit_cluster_peer_mbar_arrive_reg, emit_cluster_peer_mbar_arrive_reg_relaxed,
    emit_cluster_peer_mbar_arrive_relaxed, emit_fence_mbarrier_init_cluster, emit_mbar_arrive,
    emit_mbar_arrive_cluster_restricted, emit_mbar_init, emit_mbar_try_wait_spin, emit_proxy_fence,
    emit_tmem_dealloc, emit_tmem_sync_barrier, emit_warp_sync,
};

/// Structured error returned by [`lower_verified_schedule`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScheduleLowerError {
    #[error("schedule verification failed: {0:?}")]
    Verify(VerifyFailure),
    #[error("schedule op contract invalid: {0}")]
    OpContract(ScheduleContractError),
    #[error("tiled program invalid: {0}")]
    Tiled(#[from] TiledProgramError),
    #[error("target lookup failed: {0}")]
    TargetLookup(String),
    #[error("aligned schedule shared memory {needed} B exceeds target limit {limit} B")]
    SmemOverflow { needed: u64, limit: u64 },
    #[error("unsupported schedule lowering feature: {0}")]
    UnsupportedFeature(String),
    #[error("PTX emission or ABI audit failed: {0}")]
    Emit(String),
}

/// Concrete hardware execution path emitted by [`lower_tiled_schedule`] for a [`ScheduleOp::Product`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProductExecKind {
    Tcgen05OrWgmma,
    MmaSync,
    ScalarFma,
}

/// Concrete hardware execution path emitted by [`lower_tiled_schedule`] for a [`ScheduleOp::AsyncCopy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyExecKind {
    /// Hardware asynchronous TMA (`cp.async.bulk.tensor` / `tma.store`) or `cp.async` copy.
    HardwareAsync,
    /// Vectorized Blackwell TMEM drain/stage (`tcgen05.ld` + `v4`/`f32` store, or `tcgen05.st`).
    VectorizedTmem,
    /// Element-wise F32 `DrainMode::ReduceAdd` (`red.global.add.f32`).
    ElementReduceAdd,
    /// Scalar byte-by-byte `ld.{global,shared}.u8` / `st.{global,shared}.u8` fallback loop.
    ByteLoop { with_div_rem: bool },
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
    /// Per-`ScheduleOp::Product` op index execution path (single source of truth for mixed
    /// tensor-core / `mma.sync` / scalar-FMA pricing).
    pub product_exec_kinds: BTreeMap<usize, ProductExecKind>,
    /// Per-`ScheduleOp::AsyncCopy` op index execution path (single source of truth for hardware
    /// async/TMEM vs scalar byte-loop copy pricing).
    pub copy_exec_kinds: BTreeMap<usize, CopyExecKind>,
}

impl LoweredSchedule {
    /// Wraps an already-generated single-kernel artifact (from `rows` or `loops`) into a
    /// [`LoweredSchedule`] without per-product schedule ops.
    pub(crate) fn from_generated(
        generated: crate::codegen::ir::GeneratedKernel,
        report: VerifiedReport,
    ) -> Self {
        let kernel = generated.module.kernels[0].clone();
        Self {
            kernel,
            module: generated.module,
            ptx_text: generated.ptx_text,
            abi: generated.formal_abi,
            smem_bytes: generated.smem_bytes,
            peak_tmem_columns: generated.tmem_columns,
            report,
            product_exec_kinds: BTreeMap::new(),
            copy_exec_kinds: BTreeMap::new(),
        }
    }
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

impl TiledScheduleLowerer for NvidiaPtxLowerer {
    type Target = TargetSm;
    type Artifact = LoweredSchedule;
    type Error = ScheduleLowerError;

    fn lower_tiled(
        &self,
        program: &TiledProgram,
        target: &Self::Target,
    ) -> Result<Self::Artifact, Self::Error> {
        lower_tiled_schedule(program, *target)
    }
}

#[derive(Debug, Clone, Copy)]
enum ViewStorage {
    Gmem { param_reg_idx: usize, is_output: bool, slot_idx: u8 },
    Tma { param_reg_idx: usize, is_output: bool, slot_idx: u8 },
    Smem { offset: u32, matrix: Option<product::Matrix> },
    Tmem,
    Reg,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RoleSpan {
    pub(super) start: u32,
    pub(super) end: u32,
    pub(super) threads: u32,
}

#[derive(Debug, Clone, Copy)]
struct RoleCtx {
    id: u32,
    idx: usize,
    span: RoleSpan,
    total_threads: u32,
}

impl RoleCtx {
    const fn is_partial(self) -> bool {
        self.span.start > 0 || self.span.end < self.total_threads
    }
}

/// Centralized same-role SMEM RAW / WAR / WAW hazard tracker across warps of a role.
/// Preserved across `mbarrier.try_wait` (which only orders against the arriving producer, never
/// between sibling warps of the waiting role) and cleared strictly on real role/CTA barriers.
#[derive(Default)]
struct RoleSmemHazards {
    reads: BTreeMap<u32, BTreeSet<BufferId>>,
    writes: BTreeMap<u32, BTreeSet<BufferId>>,
    slot_reads: BTreeSet<(u32, u32, u32)>,
    /// Physical SMEM byte intervals `[start, end)` per view, enabling alias-aware RAW/WAR/WAW
    /// synchronization and `cp.async` flush checks across overlapping SMEM overlay views.
    phys_ranges: BTreeMap<BufferId, (u32, u32)>,
    async_proxy: bool,
}

impl RoleSmemHazards {
    fn aliases(&self, a: BufferId, b: BufferId) -> bool {
        if a == b {
            return true;
        }
        if let (Some(&(a0, a1)), Some(&(b0, b1))) =
            (self.phys_ranges.get(&a), self.phys_ranges.get(&b))
        {
            return a0 < b1 && b0 < a1;
        }
        false
    }
    fn sync_if_needed(
        &mut self,
        body: &mut Vec<String>,
        ctx: RoleCtx,
        rings: &BTreeMap<BufferId, tma_ring::RingBinding>,
        reads: &[BufferId],
        writes: &[BufferId],
    ) -> Result<(), ScheduleLowerError> {
        let raw = self
            .writes
            .get(&ctx.id)
            .is_some_and(|w| reads.iter().any(|&b| w.iter().any(|&wb| self.aliases(wb, b))));
        let war = self
            .reads
            .get(&ctx.id)
            .is_some_and(|r| writes.iter().any(|&b| r.iter().any(|&rb| self.aliases(rb, b))));
        let waw = self
            .writes
            .get(&ctx.id)
            .is_some_and(|w| writes.iter().any(|&b| w.iter().any(|&wb| self.aliases(wb, b))));
        if raw || war || waw {
            emit_role_sync(body, ctx)?;
            self.clear_role(ctx.id);
        }
        // Snapshot before any destination replaces the input's ring binding.
        // A later generation can overwrite the same bytes under another ID.
        self.slot_reads.extend(reads.iter().filter_map(|id| {
            rings.get(id).map(|b| (ctx.id, b.ring, b.slot))
        }));
        Ok(())
    }

    fn record(
        &mut self, body: &mut Vec<String>, storage: &BTreeMap<BufferId, ViewStorage>,
        role: u32, reads: &[BufferId], writes: &[BufferId],
    ) {
        // A consumer may be in a different role. Publish the writing threads'
        // generic accesses to the async proxy before their barrier arrival.
        if self.async_proxy && writes.iter().any(|id| storage[id].matrix().is_some()) {
            emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta).expect("shared async proxy");
        }
        if !reads.is_empty() {
            self.reads.entry(role).or_default().extend(reads.iter().copied());
        }
        if !writes.is_empty() {
            self.writes.entry(role).or_default().extend(writes.iter().copied());
        }
    }

    fn clear_role(&mut self, role: u32) {
        self.slot_reads.retain(|&(reader, _, _)| reader != role);
        if let Some(s) = self.reads.get_mut(&role) {
            s.clear();
        }
        if let Some(s) = self.writes.get_mut(&role) {
            s.clear();
        }
    }

    fn clear_all(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.slot_reads.clear();
    }

    fn is_empty(&self) -> bool {
        self.reads.values().all(BTreeSet::is_empty) && self.writes.values().all(BTreeSet::is_empty)
    }
}

fn filter_mutable_views(
    view_storage: &BTreeMap<BufferId, ViewStorage>,
    ids: &[BufferId],
) -> Vec<BufferId> {
    ids.iter()
        .copied()
        .filter(|id| {
            matches!(
                view_storage.get(id),
                Some(ViewStorage::Smem { .. } | ViewStorage::Gmem { is_output: true, .. })
            )
        })
        .collect()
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
        ScalarDType::I8 => BufferDType::U8,
        ScalarDType::I32 => BufferDType::S32,
        ScalarDType::U32 => BufferDType::U32,
        ScalarDType::Bool => BufferDType::U8,
    }
}

const fn scalar_elem_bytes(dt: ScalarDType) -> u8 {
    match dt {
        ScalarDType::F4E2M1 | ScalarDType::F8E4M3 | ScalarDType::F8E5M2 | ScalarDType::I8 | ScalarDType::Bool => 1,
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
    let Some(min_isa) = target.min_ptx_isa() else {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "target {target} has no minimum PTX ISA"
        )));
    };
    let floor = if maj >= 10 {
        (8, 7)
    } else if maj == 9 {
        (8, 6)
    } else {
        (8, 0)
    };
    Ok(min_isa.max(floor))
}

fn supports_cp_async(target: TargetSm) -> bool {
    target.compute_capability().is_some_and(|(maj, _)| maj >= 8)
}

fn supports_mma_sync_16(target: TargetSm) -> bool {
    target.compute_capability().is_some_and(|(maj, _)| maj >= 8)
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

fn view_strides_u32(view: &TensorView) -> Result<(Vec<u32>, Vec<u32>), ScheduleLowerError> {
    let rank = view.shape.len();
    let mut log_s = vec![1u32; rank];
    let mut acc = 1u64;
    for a in (0..rank).rev() {
        log_s[a] = u32::try_from(acc).map_err(|_| {
            ScheduleLowerError::UnsupportedFeature(format!("view {} stride overflows u32", view.id))
        })?;
        acc = acc.checked_mul(view.shape[a]).ok_or_else(|| {
            ScheduleLowerError::UnsupportedFeature(format!("view {} extent overflows u64", view.id))
        })?;
    }
    let mut phys_s = vec![1u32; rank];
    let mut pacc = 1u64;
    for &ax_u32 in view.major_to_minor.iter().rev() {
        let a = ax_u32 as usize;
        phys_s[a] = u32::try_from(pacc).map_err(|_| {
            ScheduleLowerError::UnsupportedFeature(format!("view {} stride overflows u32", view.id))
        })?;
        pacc = pacc.checked_mul(view.shape[a]).ok_or_else(|| {
            ScheduleLowerError::UnsupportedFeature(format!("view {} extent overflows u64", view.id))
        })?;
    }
    Ok((log_s, phys_s))
}

/// Emits physical element address of `logical_idx_reg` honoring arbitrary N-D `major_to_minor`
/// strides while skipping singleton (`shape[a] <= 1`) axes so remainder coordinates are never
/// consumed twice.
fn emit_nd_logical_elem_addr(
    body: &mut Vec<String>,
    view: &TensorView,
    storage: ViewStorage,
    ring_slot_override: Option<tma_ring::RingBinding>,
    logical_idx_reg: &str,
    dst_gmem: &str,
    dst_smem: &str,
) -> Result<bool, ScheduleLowerError> {
    let (log_s, phys_s) = view_strides_u32(view)?;
    let non_unit: Vec<usize> = (0..view.shape.len())
        .filter(|&a| view.shape[a] > 1)
        .collect();
    let phys_idx_reg = if non_unit.iter().all(|&a| log_s[a] == phys_s[a]) {
        logical_idx_reg
    } else {
        body.push(format!("mov.u32 %r_lrem, {logical_idx_reg};"));
        body.push("mov.u32 %r_pidx, 0;".into());
        for (pos, &a) in non_unit.iter().enumerate() {
            let ls = log_s[a];
            let ps = phys_s[a];
            if pos + 1 == non_unit.len() {
                body.push(format!("mad.lo.u32 %r_pidx, %r_lrem, {ps}, %r_pidx;"));
            } else {
                if ls.is_power_of_two() {
                    body.push(format!("shr.u32 %r_lcoord, %r_lrem, {};", ls.trailing_zeros()));
                    body.push(format!("and.b32 %r_lrem, %r_lrem, {};", ls - 1));
                } else {
                    body.push(format!("div.u32 %r_lcoord, %r_lrem, {ls};"));
                    body.push(format!("rem.u32 %r_lrem, %r_lrem, {ls};"));
                }
                body.push(format!("mad.lo.u32 %r_pidx, %r_lcoord, {ps}, %r_pidx;"));
            }
        }
        "%r_pidx"
    };
    emit_phys_elem_addr(body, view, storage, ring_slot_override, phys_idx_reg, dst_gmem, dst_smem)
}

fn emit_phys_elem_addr(
    body: &mut Vec<String>,
    view: &TensorView,
    storage: ViewStorage,
    ring_slot_override: Option<tma_ring::RingBinding>,
    phys_idx_reg: &str,
    dst_gmem: &str,
    dst_smem: &str,
) -> Result<bool, ScheduleLowerError> {
    let eb = u32::from(scalar_elem_bytes(view.dtype));
    match storage {
        ViewStorage::Gmem { param_reg_idx, .. } => {
            body.push(format!("mul.wide.u32 %rd_off, {phys_idx_reg}, {eb};"));
            body.push(format!("add.u64 {dst_gmem}, %rd_buf{param_reg_idx}, %rd_off;"));
            Ok(true)
        }
        ViewStorage::Smem { offset, matrix } => {
            let base = ring_slot_override.map_or(offset, |b| b.static_off);
            let dyn_reg = if let Some(rb) = ring_slot_override
                && rb.dyn_cycle.is_some()
            {
                tma_ring::emit_ring_stage_offset(body, rb, "%r_rstage");
                Some("%r_rstage")
            } else {
                None
            };
            body.push(format!("mul.lo.u32 {dst_smem}, {phys_idx_reg}, {eb};"));
            if let Some(layout) = matrix {
                layout.pack_addr_with_reg(body, dst_smem, base, dyn_reg);
            } else {
                if base > 0 {
                    body.push(format!("add.u32 {dst_smem}, {dst_smem}, {base};"));
                }
                if let Some(dr) = dyn_reg {
                    body.push(format!("add.u32 {dst_smem}, {dst_smem}, {dr};"));
                }
                body.push(format!("add.u32 {dst_smem}, {dst_smem}, %r_smem;"));
            }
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
        ScalarDType::F8E4M3 => {
            crate::codegen::hooks::emit::emit_load_in(
                body, space, crate::codegen::hooks::Dtype::F8E4M3, addr_reg, dst_f32,
            );
        }
        ScalarDType::F8E5M2 => {
            crate::codegen::hooks::emit::emit_load_in(
                body, space, crate::codegen::hooks::Dtype::F8E5M2, addr_reg, dst_f32,
            );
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
        ScalarDType::F8E4M3 => {
            body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h_tmp, {src_f32}, {src_f32};"));
            body.push("mov.b32 %hkw0, {%h_tmp, %h_tmp};".into());
            body.push("and.b32 %r_tmp, %hkw0, 255;".into());
            body.push(format!("st.{space}.u8 [{addr_reg}], %r_tmp;"));
        }
        other => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "numeric compute store does not support {other:?}"
            )));
        }
    }
    Ok(())
}

struct TiledAddrCtx<'a> {
    tile_maps: &'a BTreeMap<BufferId, &'a ViewTileMap>,
    tail_views: &'a BTreeSet<BufferId>,
    active_loop_trips: &'a [u64],
}

fn global_phys_strides_u64(
    global_shape: &[u64],
    major_to_minor: &[u32],
    view_id: BufferId,
) -> Result<Vec<u64>, ScheduleLowerError> {
    let mut phys = vec![1u64; global_shape.len()];
    let mut acc = 1u64;
    for &ax_u32 in major_to_minor.iter().rev() {
        let a = ax_u32 as usize;
        phys[a] = acc;
        acc = acc.checked_mul(global_shape[a]).ok_or_else(|| {
            ScheduleLowerError::UnsupportedFeature(format!("view {view_id} global extent overflows u64"))
        })?;
    }
    Ok(phys)
}

fn emit_tile_axis_terms(
    body: &mut Vec<String>,
    tm: &ViewTileMap,
    axis: usize,
    dst_coord: &str,
    active_loop_trips: &[u64],
) -> Result<(), ScheduleLowerError> {
    for m in tm.mappings.iter().filter(|m| m.axis == axis) {
        match m.source {
            TileIndexSource::Grid(ga) => {
                let breg = match ga {
                    GridAxis::X => "%r_bx",
                    GridAxis::Y => "%r_by",
                    GridAxis::Z => "%r_bz",
                };
                body.push(format!("cvt.u64.u32 %rd_tmp, {breg};"));
                body.push(format!("mad.lo.u64 {dst_coord}, %rd_tmp, {}, {dst_coord};", m.step));
            }
            TileIndexSource::GridDiv { axis, div } => {
                let breg = match axis {
                    GridAxis::X => "%r_bx",
                    GridAxis::Y => "%r_by",
                    GridAxis::Z => "%r_bz",
                };
                body.push(format!("div.u32 %r_tmp, {breg}, {div};"));
                body.push("cvt.u64.u32 %rd_tmp, %r_tmp;".into());
                body.push(format!("mad.lo.u64 {dst_coord}, %rd_tmp, {}, {dst_coord};", m.step));
            }
            TileIndexSource::GridMod { axis, modulus } => {
                let breg = match axis {
                    GridAxis::X => "%r_bx",
                    GridAxis::Y => "%r_by",
                    GridAxis::Z => "%r_bz",
                };
                if modulus.is_power_of_two() {
                    body.push(format!("and.b32 %r_tmp, {breg}, {};", modulus - 1));
                } else {
                    body.push(format!("rem.u32 %r_tmp, {breg}, {modulus};"));
                }
                body.push("cvt.u64.u32 %rd_tmp, %r_tmp;".into());
                body.push(format!("mad.lo.u64 {dst_coord}, %rd_tmp, {}, {dst_coord};", m.step));
            }
            TileIndexSource::Const => {
                if m.step != 0 {
                    body.push(format!("add.u64 {dst_coord}, {dst_coord}, {};", m.step));
                }
            }
            TileIndexSource::Loop(depth) => {
                body.push(format!("mad.lo.u64 {dst_coord}, %rd_lp{depth}, {}, {dst_coord};", m.step));
            }
            TileIndexSource::LoopReverse(depth) => {
                let trips = active_loop_trips.get(depth as usize).copied().ok_or_else(|| {
                    ScheduleLowerError::Emit(format!("LoopReverse({depth}) outside enclosing loop"))
                })?;
                let last = trips.saturating_sub(1);
                body.push(format!("sub.u64 %rd_tmp, {last}, %rd_lp{depth};"));
                body.push(format!("mad.lo.u64 {dst_coord}, %rd_tmp, {}, {dst_coord};", m.step));
            }
        }
    }
    Ok(())
}

/// Addresses logical tile element `logical_idx_reg` (`0..view.elements()`), applying any
/// [`ViewTileMap`] (grid + loop coordinates) and emitting `%p_inb` when the view needs tail
/// bounds guarding. Returns `(is_global, has_tail_pred)`.
#[allow(clippy::too_many_arguments)]
fn emit_view_elem_addr(
    body: &mut Vec<String>,
    view: &TensorView,
    storage: ViewStorage,
    ring_slot_override: Option<tma_ring::RingBinding>,
    tiled: &TiledAddrCtx<'_>,
    logical_idx_reg: &str,
    dst_gmem: &str,
    dst_smem: &str,
) -> Result<(bool, bool), ScheduleLowerError> {
    if let ViewStorage::Gmem { param_reg_idx, .. } = storage
        && let Some(&tm) = tiled.tile_maps.get(&view.id)
    {
        let (tile_log_s, _) = view_strides_u32(view)?;
        let glob_phys_s = global_phys_strides_u64(&tm.global_shape, &view.major_to_minor, view.id)?;
        let needs_tail = tiled.tail_views.contains(&view.id);
        let non_unit: Vec<usize> = (0..view.shape.len()).filter(|&a| view.shape[a] > 1).collect();
        let last_non_unit = non_unit.last().copied();
        body.push(format!("mov.u32 %r_lrem, {logical_idx_reg};"));
        body.push("mov.u64 %rd_gidx, 0;".into());
        if needs_tail {
            body.push("setp.eq.u32 %p_inb, %r_tid, %r_tid;".into());
        }
        for a in 0..view.shape.len() {
            if view.shape[a] <= 1 {
                body.push("mov.u32 %r_lcoord, 0;".into());
            } else if Some(a) == last_non_unit {
                body.push("mov.u32 %r_lcoord, %r_lrem;".into());
            } else {
                let ls = tile_log_s[a];
                if ls.is_power_of_two() {
                    body.push(format!("shr.u32 %r_lcoord, %r_lrem, {};", ls.trailing_zeros()));
                    body.push(format!("and.b32 %r_lrem, %r_lrem, {};", ls - 1));
                } else {
                    body.push(format!("div.u32 %r_lcoord, %r_lrem, {ls};"));
                    body.push(format!("rem.u32 %r_lrem, %r_lrem, {ls};"));
                }
            }
            body.push("cvt.u64.u32 %rd_lcoord, %r_lcoord;".into());
            emit_tile_axis_terms(body, tm, a, "%rd_lcoord", tiled.active_loop_trips)?;
            if needs_tail {
                let gdim = tm.global_shape[a];
                body.push(format!("setp.lt.u64 %p_tchk, %rd_lcoord, {gdim};"));
                body.push("and.pred %p_inb, %p_inb, %p_tchk;".into());
            }
            if glob_phys_s[a] != 1 {
                body.push(format!("mul.lo.u64 %rd_off, %rd_lcoord, {};", glob_phys_s[a]));
                body.push("add.u64 %rd_gidx, %rd_gidx, %rd_off;".into());
            } else {
                body.push("add.u64 %rd_gidx, %rd_gidx, %rd_lcoord;".into());
            }
        }
        let eb = u64::from(scalar_elem_bytes(view.dtype));
        if eb != 1 {
            body.push(format!("mul.lo.u64 %rd_off, %rd_gidx, {eb};"));
            body.push(format!("add.u64 {dst_gmem}, %rd_buf{param_reg_idx}, %rd_off;"));
        } else {
            body.push(format!("add.u64 {dst_gmem}, %rd_buf{param_reg_idx}, %rd_gidx;"));
        }
        return Ok((true, needs_tail));
    }
    let is_glob = emit_nd_logical_elem_addr(
        body,
        view,
        storage,
        ring_slot_override,
        logical_idx_reg,
        dst_gmem,
        dst_smem,
    )?;
    Ok((is_glob, false))
}

fn emit_load_elem_f32(
    body: &mut Vec<String>,
    is_global: bool,
    has_pred: bool,
    addr_reg: &str,
    dtype: ScalarDType,
    dst_f32: &str,
) -> Result<(), ScheduleLowerError> {
    emit_load_elem_f32_default(body, is_global, has_pred, addr_reg, dtype, dst_f32, "0f00000000")
}

#[allow(clippy::too_many_arguments)]
fn emit_view_load_f32_default(
    body: &mut Vec<String>,
    view: &TensorView,
    storage: ViewStorage,
    ring_slot_override: Option<tma_ring::RingBinding>,
    tiled: &TiledAddrCtx<'_>,
    logical_idx_reg: &str,
    dst_f32: &str,
    default_f32_lit: &str,
) -> Result<bool, ScheduleLowerError> {
    let (is_glob, has_pred) = emit_view_elem_addr(
        body, view, storage, ring_slot_override, tiled, logical_idx_reg, "%rd_a", "%r_saddr",
    )?;
    emit_load_elem_f32_default(
        body,
        is_glob,
        has_pred,
        if is_glob { "%rd_a" } else { "%r_saddr" },
        view.dtype,
        dst_f32,
        default_f32_lit,
    )?;
    Ok(has_pred)
}

fn emit_load_elem_f32_default(
    body: &mut Vec<String>,
    is_global: bool,
    has_pred: bool,
    addr_reg: &str,
    dtype: ScalarDType,
    dst_f32: &str,
    default_f32_lit: &str,
) -> Result<(), ScheduleLowerError> {
    if !has_pred {
        return emit_load_as_f32(body, is_global, addr_reg, dtype, dst_f32);
    }
    let space = if is_global { "global" } else { "shared" };
    match dtype {
        ScalarDType::F32 => {
            body.push(format!("mov.f32 {dst_f32}, {default_f32_lit};"));
            body.push(format!("@%p_inb ld.{space}.f32 {dst_f32}, [{addr_reg}];"));
        }
        ScalarDType::Bf16 => {
            body.push("mov.b16 %h_tmp, 0;".into());
            body.push(format!("@%p_inb ld.{space}.b16 %h_tmp, [{addr_reg}];"));
            body.push(format!("cvt.f32.bf16 {dst_f32}, %h_tmp;"));
            if default_f32_lit != "0f00000000" {
                body.push(format!("@!%p_inb mov.f32 {dst_f32}, {default_f32_lit};"));
            }
        }
        ScalarDType::F16 => {
            body.push("mov.b16 %h_tmp, 0;".into());
            body.push(format!("@%p_inb ld.{space}.b16 %h_tmp, [{addr_reg}];"));
            body.push(format!("cvt.f32.f16 {dst_f32}, %h_tmp;"));
            if default_f32_lit != "0f00000000" {
                body.push(format!("@!%p_inb mov.f32 {dst_f32}, {default_f32_lit};"));
            }
        }
        ScalarDType::F8E4M3 | ScalarDType::F8E5M2 => {
            let hdt = if dtype == ScalarDType::F8E4M3 {
                crate::codegen::hooks::Dtype::F8E4M3
            } else {
                crate::codegen::hooks::Dtype::F8E5M2
            };
            let l_sk = format!("L_FP8_LD_{}", body.len());
            body.push(format!("mov.f32 {dst_f32}, {default_f32_lit};"));
            body.push(format!("@!%p_inb bra {l_sk};"));
            crate::codegen::hooks::emit::emit_load_in(body, space, hdt, addr_reg, dst_f32);
            body.push(format!("{l_sk}:"));
        }
        other => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "tiled guarded load does not support {other:?}"
            )));
        }
    }
    Ok(())
}

fn emit_store_elem_f32(
    body: &mut Vec<String>,
    is_global: bool,
    has_pred: bool,
    drain: DrainMode,
    addr_reg: &str,
    dtype: ScalarDType,
    src_f32: &str,
) -> Result<(), ScheduleLowerError> {
    let pfx = if has_pred { "@%p_inb " } else { "" };
    if drain == DrainMode::ReduceAdd {
        if !is_global || dtype != ScalarDType::F32 {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "DrainMode::ReduceAdd requires GMEM F32 destination, got global={is_global} dtype={dtype:?}"
            )));
        }
        body.push(format!("{pfx}red.global.add.f32 [{addr_reg}], {src_f32};"));
        return Ok(());
    }
    if !has_pred {
        return emit_store_from_f32(body, is_global, addr_reg, dtype, src_f32);
    }
    let space = if is_global { "global" } else { "shared" };
    match dtype {
        ScalarDType::F32 => body.push(format!("{pfx}st.{space}.f32 [{addr_reg}], {src_f32};")),
        ScalarDType::Bf16 => {
            body.push(format!("cvt.rn.bf16.f32 %h_tmp, {src_f32};"));
            body.push(format!("{pfx}st.{space}.b16 [{addr_reg}], %h_tmp;"));
        }
        ScalarDType::F16 => {
            body.push(format!("cvt.rn.f16.f32 %h_tmp, {src_f32};"));
            body.push(format!("{pfx}st.{space}.b16 [{addr_reg}], %h_tmp;"));
        }
        ScalarDType::F8E4M3 => {
            body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h_tmp, {src_f32}, {src_f32};"));
            body.push("mov.b32 %hkw0, {%h_tmp, %h_tmp};".into());
            body.push("and.b32 %r_tmp, %hkw0, 255;".into());
            body.push(format!("{pfx}st.{space}.u8 [{addr_reg}], %r_tmp;"));
        }
        other => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "tiled guarded store does not support {other:?}"
            )));
        }
    }
    Ok(())
}

fn emit_kv_col_pred_inner(
    body: &mut Vec<String>,
    kv_tm: &ViewTileMap,
    kv_axis: usize,
    kv_gdim: u64,
    col_reg: &str,
    combine_existing: bool,
    active_loop_trips: &[u64],
) -> Result<(), ScheduleLowerError> {
    body.push(format!("cvt.u64.u32 %rd_lcoord, {col_reg};"));
    emit_tile_axis_terms(body, kv_tm, kv_axis, "%rd_lcoord", active_loop_trips)?;
    if combine_existing {
        body.push(format!("setp.lt.u64 %p_tchk, %rd_lcoord, {kv_gdim};"));
        body.push("and.pred %p_inb, %p_inb, %p_tchk;".into());
    } else {
        body.push(format!("setp.lt.u64 %p_inb, %rd_lcoord, {kv_gdim};"));
    }
    Ok(())
}

/// Emits the exact 32-bit 2D L2-swizzled panel bijection `linear -> (%r_bx, %r_by)` over
/// `[dim_m, dim_n]` with M-panel width `grp` (`1 < grp < dim_m`), using shifts/masks whenever
/// `panel_tiles` or `grp` are powers of two and `dim_m` is panel-aligned.
fn emit_swizzle_panel_coords_u32(
    body: &mut Vec<String>,
    linear_reg: &str,
    dim_m: u32,
    dim_n: u32,
    grp: u32,
) {
    let panel_tiles = grp * dim_n;
    if panel_tiles.is_power_of_two() {
        body.push(format!("shr.u32 %r_off, {linear_reg}, {};", panel_tiles.trailing_zeros()));
        body.push(format!("and.b32 %r_idx, {linear_reg}, {};", panel_tiles - 1));
    } else {
        body.push(format!("div.u32 %r_off, {linear_reg}, {panel_tiles};"));
        body.push(format!("rem.u32 %r_idx, {linear_reg}, {panel_tiles};"));
    }
    body.push(format!("mul.lo.u32 %r_off, %r_off, {grp};"));
    if dim_m.is_multiple_of(grp) && grp.is_power_of_two() {
        body.push(format!("shr.u32 %r_by, %r_idx, {};", grp.trailing_zeros()));
        body.push(format!("and.b32 %r_bx, %r_idx, {};", grp - 1));
    } else if dim_m.is_multiple_of(grp) {
        body.push(format!("div.u32 %r_by, %r_idx, {grp};"));
        body.push(format!("rem.u32 %r_bx, %r_idx, {grp};"));
    } else {
        body.push(format!("sub.u32 %r_k, {dim_m}, %r_off;"));
        body.push(format!("min.u32 %r_k, %r_k, {grp};"));
        body.push("div.u32 %r_by, %r_idx, %r_k;".into());
        body.push("rem.u32 %r_bx, %r_idx, %r_k;".into());
    }
    body.push("add.u32 %r_bx, %r_bx, %r_off;".into());
}

fn emit_grid_remap_prologue(body: &mut Vec<String>, grid: [u32; 3], remap: GridRemap) {
    body.push("mov.u32 %r_bx, %ctaid.x;".into());
    body.push("mov.u32 %r_by, %ctaid.y;".into());
    body.push("mov.u32 %r_bz, %ctaid.z;".into());
    let [gx, gy, _] = grid;
    let (group_x, longest_first) = match remap {
        GridRemap::Identity => return,
        GridRemap::SwizzleGroup { group_x } => (group_x.max(1), false),
        GridRemap::CausalBandPartition { group_x, longest_first } => (group_x.max(1), longest_first),
    };
    if gx > 1 && gy > 1 && group_x > 1 && group_x < gx {
        let gx64 = u64::from(gx);
        let gy64 = u64::from(gy);
        let grp64 = u64::from(group_x);
        if gx64.saturating_mul(gy64) <= u64::from(u32::MAX) {
            body.push(format!("mad.lo.u32 %r_tmp, %r_by, {gx}, %r_bx;"));
            emit_swizzle_panel_coords_u32(body, "%r_tmp", gx, gy, group_x);
        } else {
            let panel_tiles64 = grp64 * gy64;
            body.push("cvt.u64.u32 %rd_off, %r_by;".into());
            body.push("cvt.u64.u32 %rd_a, %r_bx;".into());
            body.push(format!("mad.lo.u64 %rd_tmp, %rd_off, {gx64}, %rd_a;"));
            body.push(format!("div.u64 %rd_gidx, %rd_tmp, {panel_tiles64};"));
            body.push(format!("rem.u64 %rd_lcoord, %rd_tmp, {panel_tiles64};"));
            body.push(format!("mul.lo.u64 %rd_off, %rd_gidx, {grp64};"));
            body.push(format!("mov.u64 %rd_a, {gx64};"));
            body.push("sub.u64 %rd_a, %rd_a, %rd_off;".into());
            body.push(format!("mov.u64 %rd_tmp, {grp64};"));
            body.push("min.u64 %rd_a, %rd_a, %rd_tmp;".into());
            body.push("div.u64 %rd_tmp, %rd_lcoord, %rd_a;".into());
            body.push("cvt.u32.u64 %r_by, %rd_tmp;".into());
            body.push("rem.u64 %rd_tmp, %rd_lcoord, %rd_a;".into());
            body.push("add.u64 %rd_tmp, %rd_tmp, %rd_off;".into());
            body.push("cvt.u32.u64 %r_bx, %rd_tmp;".into());
        }
    }
    if longest_first && gx > 1 {
        body.push(format!("sub.u32 %r_bx, {}, %r_bx;", gx - 1));
    }
}

fn emit_role_guard_enter(body: &mut Vec<String>, ctx: RoleCtx, guarded: bool, skip_label: &str) {
    if !guarded {
        return;
    }
    body.push(format!("setp.ge.u32 %p_r0, %r_tid, {};", ctx.span.start));
    body.push(format!("setp.lt.u32 %p_r1, %r_tid, {};", ctx.span.end));
    body.push("and.pred %p_r0, %p_r0, %p_r1;".into());
    body.push(format!("@!%p_r0 bra {skip_label};"));
}

/// Sets up the column loop header for packed TMEM <-> SMEM transfers (`LDTM`/`STTM`),
/// returning `(chunk, reg_names)`.
fn begin_packed_tmem_col_loop(
    body: &mut Vec<String>,
    span: RoleSpan,
    slice: &TmemSlice,
    n_cols: u32,
    l_cp: &str,
    l_cpe: &str,
    max_tmem_st_regs: &mut u32,
) -> (u32, Vec<String>) {
    let chunk = if slice.gaps.is_empty() {
        product::tmem_drain_chunk(n_cols, 8)
    } else {
        1
    };
    *max_tmem_st_regs = (*max_tmem_st_regs).max(chunk);
    let reg_names: Vec<String> = (0..chunk).map(|j| format!("%b_tst{j}")).collect();
    emit_role_local_tid(body, span, "%r_i");
    slice.emit_base(body, span);
    body.push("mov.u32 %r_col, 0;".into());
    body.push(format!("{l_cp}:"));
    body.push(format!("setp.ge.u32 %p_done, %r_col, {n_cols};"));
    body.push(format!("@%p_done bra {l_cpe};"));
    (chunk, reg_names)
}

fn emit_role_local_tid(body: &mut Vec<String>, span: RoleSpan, dst: &str) {
    if span.start == 0 {
        body.push(format!("mov.u32 {dst}, %r_tid;"));
    } else {
        body.push(format!("sub.u32 {dst}, %r_tid, {};", span.start));
    }
}

// Reserve the verified peak once. Logical intervals can end in any order and can
// repeat across a loop backedge. Assign the lowest available physical columns
// to each interval, recording discontinuities only for a fragmented slice.
#[derive(Default)]
struct TmemPlan {
    columns: u32,
    group: u8,
    slices: BTreeMap<usize, TmemSlice>,
    lhs_slices: BTreeMap<usize, TmemSlice>,
}

pub(super) struct TmemSlice {
    pub(super) start: u32,
    pub(super) gaps: Vec<(u32, u32)>,
}

impl TmemPlan {
    fn new(
        schedule: &KernelSchedule,
        access: &ScheduleAccessPlan,
        peak: u32,
        max_columns: u32,
        threads: u32,
    ) -> Result<Self, ScheduleLowerError> {
        let columns = checked_tmem_alloc_ncols(peak)
            .map_err(|e| ScheduleLowerError::UnsupportedFeature(e.into()))?;
        if columns == 0 {
            return Ok(Self::default());
        }
        if threads < 32 || columns > max_columns {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "TMEM requires a full allocating warp and {columns} columns, got {threads} threads and {max_columns} columns"
            )));
        }
        let mut free: BTreeSet<u32> = (0..columns).collect();
        let mut live = BTreeMap::new();
        let mut slices = BTreeMap::new();
        let mut lhs_slices = BTreeMap::new();
        let build_slice = |live: &BTreeMap<u32, Vec<u32>>, binding: rime_schedule::ir::TmemSliceBinding| {
            let alloc_cols = &live[&binding.alloc_id];
            let cols: Vec<u32> = (0..binding.cols)
                .map(|c| alloc_cols[binding.physical_col(c) as usize])
                .collect();
            let gaps = cols
                .windows(2)
                .enumerate()
                .filter_map(|(i, pair)| {
                    let gap = pair[1] - pair[0] - 1;
                    (gap != 0).then_some((i as u32 + 1, gap))
                })
                .collect();
            TmemSlice { start: cols[0], gaps }
        };
        for (idx, op) in schedule.ops.iter().enumerate() {
            match *op {
                ScheduleOp::TmemAlloc { alloc_id, columns: count, cta_group, .. } => {
                    if cta_group != schedule.cta_group {
                        return Err(ScheduleLowerError::OpContract(ScheduleContractError::TmemLifetimeError {
                            detail: format!("allocation {alloc_id} and kernel disagree on CTA group"),
                        }));
                    }
                    let slots: Vec<u32> = (0..count)
                        .map(|_| free.pop_first().expect("verified peak covers live columns"))
                        .collect();
                    live.insert(alloc_id, slots);
                }
                ScheduleOp::TmemDealloc { alloc_id, .. } => {
                    free.extend(live.remove(&alloc_id).expect("verified live allocation"));
                }
                _ => {}
            }
            if let Some(&binding) = access.tmem_bindings.get(&idx) {
                slices.insert(idx, build_slice(&live, binding));
            }
            if let Some(&binding) = access.tmem_lhs_bindings.get(&idx) {
                lhs_slices.insert(idx, build_slice(&live, binding));
            }
        }
        Ok(Self { columns, group: schedule.cta_group, slices, lhs_slices })
    }
}

impl TmemSlice {
    pub(super) fn emit_base(&self, body: &mut Vec<String>, span: RoleSpan) {
        if span.start == 0 {
            body.push("shr.u32 %r_row, %r_tid, 5;".into());
        } else {
            body.push(format!("sub.u32 %r_row, %r_tid, {};", span.start));
            body.push("shr.u32 %r_row, %r_row, 5;".into());
        }
        body.push("shl.b32 %r_off, %r_row, 21;".into());
        body.push("or.b32 %r_off, %r_off, %r_tmem;".into());
        if self.start != 0 {
            body.push(format!("add.u32 %r_off, %r_off, {};", self.start));
        }
    }

    pub(super) fn physical_col(&self, logical_col: u32) -> u32 {
        let mut col = self.start + logical_col;
        for &(boundary, skip) in &self.gaps {
            if logical_col >= boundary {
                col += skip;
            }
        }
        col
    }

    pub(super) fn emit_address(&self, body: &mut Vec<String>) {
        body.push("add.u32 %r_idx, %r_off, %r_col;".into());
        for (boundary, skip) in &self.gaps {
            body.push(format!("setp.ge.u32 %p_tchk, %r_col, {boundary};"));
            body.push(format!("@%p_tchk add.u32 %r_idx, %r_idx, {skip};"));
        }
    }
}

#[derive(Clone, Copy)]
struct QuadStoreDst<'a> {
    view: &'a TensorView,
    storage: ViewStorage,
    ring_override: Option<tma_ring::RingBinding>,
    mapped: bool,
    drain_mode: DrainMode,
    row_reg: &'a str,
    n_cols: u32,
}

fn emit_store_vec_f32(
    body: &mut Vec<String>,
    dst: QuadStoreDst<'_>,
    tiled_ctx: &TiledAddrCtx<'_>,
    regs: &[&str],
) -> Result<(), ScheduleLowerError> {
    body.push(format!("mad.lo.u32 %r_idx, {}, {}, %r_col;", dst.row_reg, dst.n_cols));
    let (dg, dp) = if dst.mapped {
        emit_view_elem_addr(body, dst.view, dst.storage, dst.ring_override, tiled_ctx, "%r_idx", "%rd_a", "%r_saddr")?
    } else {
        let g = emit_phys_elem_addr(body, dst.view, dst.storage, dst.ring_override, "%r_idx", "%rd_a", "%r_saddr")?;
        (g, false)
    };
    let pfx = if dp { "@%p_inb " } else { "" };
    let space = if dg { "global" } else { "shared" };
    let addr = if dg { "%rd_a" } else { "%r_saddr" };
    if dst.drain_mode == DrainMode::ReduceAdd {
        debug_assert!(dg && regs.len() == 4, "ReduceAdd v4 requires global destination");
        body.push(format!(
            "{pfx}red.global.add.v4.f32 [{addr}], {{{}, {}, {}, {}}};",
            regs[0], regs[1], regs[2], regs[3]
        ));
    } else if matches!(dst.view.dtype, ScalarDType::Bf16 | ScalarDType::F16) {
        let cvt = if dst.view.dtype == ScalarDType::Bf16 {
            "cvt.rn.bf16x2.f32"
        } else {
            "cvt.rn.f16x2.f32"
        };
        let pairs = regs.len() / 2;
        for p in 0..pairs {
            body.push(format!("{cvt} %b_pk{p}, {}, {};", regs[2 * p + 1], regs[2 * p]));
        }
        if pairs == 4 {
            body.push(format!(
                "{pfx}st.{space}.v4.b32 [{addr}], {{%b_pk0, %b_pk1, %b_pk2, %b_pk3}};"
            ));
        } else {
            body.push(format!("{pfx}st.{space}.v2.b32 [{addr}], {{%b_pk0, %b_pk1}};"));
        }
    } else {
        body.push(format!(
            "{pfx}st.{space}.v4.f32 [{addr}], {{{}, {}, {}, {}}};",
            regs[0], regs[1], regs[2], regs[3]
        ));
    }
    Ok(())
}

fn emit_store_quad_f32(
    body: &mut Vec<String>,
    dst: QuadStoreDst<'_>,
    tiled_ctx: &TiledAddrCtx<'_>,
    regs: [&str; 4],
) -> Result<(), ScheduleLowerError> {
    emit_store_vec_f32(body, dst, tiled_ctx, &regs)
}

fn emit_cp_async_mapped_matrix_copy(
    body: &mut Vec<String>,
    label_tag: &str,
    span_threads: u32,
    (src_v, src_st, src_byte_off): (&TensorView, ViewStorage, u32),
    (dst_v, dst_st, dst_ring_view_base, dst_view_byte_off): (
        &TensorView,
        ViewStorage,
        Option<tma_ring::RingBinding>,
        u32,
    ),
    copy_bytes: u32,
    tiled_ctx: &TiledAddrCtx<'_>,
) -> Result<(), ScheduleLowerError> {
    let src_eb = u32::from(scalar_elem_bytes(src_v.dtype));
    let dst_eb = u32::from(scalar_elem_bytes(dst_v.dtype));
    let panel_elems = 16 / src_eb;
    let panels = copy_bytes / 16;
    let l_cp = format!("L_CP_{label_tag}");
    let l_cpe = format!("L_CPE_{label_tag}");
    body.push(format!("{l_cp}:"));
    body.push(format!("setp.ge.u32 %p_done, %r_i, {panels};"));
    body.push(format!("@%p_done bra {l_cpe};"));
    body.push(format!(
        "mad.lo.u32 %r_idx, %r_i, {panel_elems}, {};",
        src_byte_off / src_eb
    ));
    let (_, pred) = emit_view_elem_addr(
        body, src_v, src_st, None, tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
    )?;
    if pred {
        body.push("selp.u32 %r_tmp, 16, 0, %p_inb;".into());
    }
    body.push(format!(
        "mad.lo.u32 %r_idx, %r_i, {panel_elems}, {};",
        dst_view_byte_off / dst_eb
    ));
    emit_view_elem_addr(
        body, dst_v, dst_st, dst_ring_view_base, tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
    )?;
    emit_cp_async(
        body,
        CopyAtom::CpAsync { bytes: 16, cache_global: true },
        "%r_saddr",
        "%rd_a",
        pred.then_some("%r_tmp"),
    );
    body.push(format!("add.u32 %r_i, %r_i, {span_threads};"));
    body.push(format!("bra {l_cp};"));
    body.push(format!("{l_cpe}:"));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finish_cp_async_loop(
    body: &mut Vec<String>,
    step_threads: u32,
    l_cp: &str,
    l_cpe: &str,
    role: u32,
    dst_view: BufferId,
    loop_depth: usize,
    ring_slot: Option<(u32, u32, u32)>,
    dirty: &mut BTreeSet<(u32, u32, u32)>,
    pending_unringed: &mut BTreeMap<u32, Vec<(BufferId, usize)>>,
) {
    body.push(format!("add.u32 %r_i, %r_i, {step_threads};"));
    body.push(format!("bra {l_cp};"));
    body.push(format!("{l_cpe}:"));
    if let Some(rs) = ring_slot {
        dirty.insert(rs);
    } else {
        pending_unringed.entry(role).or_default().push((dst_view, loop_depth));
    }
}

fn flush_unringed_cp_async(
    body: &mut Vec<String>,
    role_ctx: RoleCtx,
    guarded: bool,
    target: TargetSm,
    tag: &str,
) -> Result<(), ScheduleLowerError> {
    emit_role_guard_enter(body, role_ctx, guarded, tag);
    emit_cp_async_commit(body);
    emit_cp_async_wait(body, 0);
    if supports_mbarrier_parity(target) {
        emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
            .map_err(ScheduleLowerError::UnsupportedFeature)?;
    }
    if guarded {
        body.push(format!("{tag}:"));
    }
    Ok(())
}

fn emit_accum_prev_add(
    body: &mut Vec<String>,
    is_global: bool,
    has_pred: bool,
    addr: &str,
    dtype: ScalarDType,
    value: &str,
    depth: usize,
) -> Result<(), ScheduleLowerError> {
    body.push(format!("setp.ne.u64 %p_first, %rd_lp{depth}, 0;"));
    if has_pred {
        body.push("and.pred %p_first, %p_first, %p_inb;".into());
    }
    let space = if is_global { "global" } else { "shared" };
    match dtype {
        ScalarDType::F32 => {
            body.push("mov.f32 %f_b, 0f00000000;".into());
            body.push(format!("@%p_first ld.{space}.f32 %f_b, [{addr}];"));
        }
        ScalarDType::Bf16 => {
            body.push("mov.b16 %h_tmp, 0;".into());
            body.push(format!("@%p_first ld.{space}.b16 %h_tmp, [{addr}];"));
            body.push("cvt.f32.bf16 %f_b, %h_tmp;".into());
        }
        ScalarDType::F16 => {
            body.push("mov.b16 %h_tmp, 0;".into());
            body.push(format!("@%p_first ld.{space}.b16 %h_tmp, [{addr}];"));
            body.push("cvt.f32.f16 %f_b, %h_tmp;".into());
        }
        other => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "ProductAccum read-modify-write does not support accumulator dtype {other:?}"
            )));
        }
    }
    body.push(format!("add.f32 %f_b, {value}, %f_b;"));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_product_elem_store(
    body: &mut Vec<String>,
    dst_v: &TensorView,
    dst_st: ViewStorage,
    dst_mapped: bool,
    drain_mode: DrainMode,
    _acc_in_view: Option<(&TensorView, ViewStorage)>,
    tiled_ctx: &TiledAddrCtx<'_>,
    m: u32,
    n: u32,
    value: &str,
    linear: Option<&str>,
    accum_depth: Option<usize>,
) -> Result<(), ScheduleLowerError> {
    if dst_mapped || drain_mode == DrainMode::ReduceAdd {
        let index = if let Some(reg) = linear {
            reg
        } else {
            body.push(format!("mad.lo.u32 %r_idx, %r_row, {n}, %r_col;"));
            "%r_idx"
        };
        let (cg, cp) = emit_view_elem_addr(body, dst_v, dst_st, None, tiled_ctx, index, "%rd_a", "%r_saddr")?;
        let addr = if cg { "%rd_a" } else { "%r_saddr" };
        let store_val = if let Some(depth) = accum_depth {
            emit_accum_prev_add(body, cg, cp, addr, dst_v.dtype, value, depth)?;
            "%f_b"
        } else {
            value
        };
        emit_store_elem_f32(body, cg, cp, drain_mode, addr, dst_v.dtype, store_val)
    } else {
        let index = if is_col_major_2d(dst_v) {
            body.push(format!("mad.lo.u32 %r_idx, %r_col, {m}, %r_row;"));
            "%r_idx"
        } else if let Some(reg) = linear {
            reg
        } else {
            body.push(format!("mad.lo.u32 %r_idx, %r_row, {n}, %r_col;"));
            "%r_idx"
        };
        let global = emit_phys_elem_addr(body, dst_v, dst_st, None, index, "%rd_a", "%r_saddr")?;
        let addr = if global { "%rd_a" } else { "%r_saddr" };
        let store_val = if let Some(depth) = accum_depth {
            emit_accum_prev_add(body, global, false, addr, dst_v.dtype, value, depth)?;
            "%f_b"
        } else {
            value
        };
        emit_store_from_f32(body, global, addr, dst_v.dtype, store_val)
    }
}

fn can_wgmma_2d_pair_store(
    dst_v: &TensorView,
    dst_st: ViewStorage,
    drain_mode: DrainMode,
    tile_map: Option<&ViewTileMap>,
) -> bool {
    let ViewStorage::Gmem { .. } = dst_st else {
        return false;
    };
    let rank = dst_v.shape.len();
    let shape_ok = (rank == 2 && dst_v.major_to_minor == [0, 1])
        || (rank == 3 && dst_v.shape[0] == 1 && dst_v.major_to_minor == [0, 1, 2]);
    if drain_mode != DrainMode::Store
        || !shape_ok
        || !matches!(dst_v.dtype, ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16)
    {
        return false;
    }
    let col_ax = if rank == 3 { 2usize } else { 1usize };
    tile_map.is_some_and(|tm| {
        tm.global_shape.len() == rank
            && tm.global_shape[col_ax].is_multiple_of(2)
            && tm.mappings.iter().all(|m| m.axis != col_ax || m.step.is_multiple_of(2))
    })
}

fn emit_wgmma_pair_global_store(
    body: &mut Vec<String>,
    dtype: ScalarDType,
    pfx: &str,
    addr: &str,
    (r0, r1): (&str, &str),
) {
    match dtype {
        ScalarDType::Bf16 => {
            body.push(format!("cvt.rn.bf16x2.f32 %b_tst0, {r1}, {r0};"));
            body.push(format!("{pfx}st.global.b32 [{addr}], %b_tst0;"));
        }
        ScalarDType::F16 => {
            body.push(format!("cvt.rn.f16x2.f32 %b_tst0, {r1}, {r0};"));
            body.push(format!("{pfx}st.global.b32 [{addr}], %b_tst0;"));
        }
        ScalarDType::F32 => {
            body.push(format!("{pfx}st.global.v2.f32 [{addr}], {{{r0}, {r1}}};"));
        }
        _ => unreachable!(),
    }
}

fn emit_wgmma_2d_row_pair_stores(
    body: &mut Vec<String>,
    (dst_v, param_reg_idx): (&TensorView, usize),
    (drain_mode, tm, needs_tail): (DrainMode, &ViewTileMap, bool),
    active_loop_trips: &[u64],
    row_off: u32,
    col_off: u32,
    pairs: &[(String, String)],
) -> Result<(), ScheduleLowerError> {
    let rank = dst_v.shape.len();
    let (batch_ax, row_ax, col_ax) = if rank == 3 { (Some(0usize), 1usize, 2usize) } else { (None, 0usize, 1usize) };
    let g_rows = tm.global_shape[row_ax];
    let g_cols = tm.global_shape[col_ax];
    let eb = u64::from(scalar_elem_bytes(dst_v.dtype));
    let l_skip = format!("L_WGRP_SKIP_{}", body.len());
    if row_off == 0 {
        body.push("cvt.u64.u32 %rd_lcoord, %r_wrow;".into());
    } else {
        body.push(format!("add.u32 %r_row, %r_wrow, {row_off};"));
        body.push("cvt.u64.u32 %rd_lcoord, %r_row;".into());
    }
    emit_tile_axis_terms(body, tm, row_ax, "%rd_lcoord", active_loop_trips)?;
    if needs_tail {
        body.push(format!("setp.ge.u64 %p_tchk, %rd_lcoord, {g_rows};"));
        body.push(format!("@%p_tchk bra {l_skip};"));
    }
    let _ = drain_mode;
    let mut batch_plane_off = false;
    if let Some(b_ax) = batch_ax {
        body.push("mov.u64 %rd_off, 0;".into());
        emit_tile_axis_terms(body, tm, b_ax, "%rd_off", active_loop_trips)?;
        if needs_tail {
            body.push(format!("setp.ge.u64 %p_tchk, %rd_off, {};", tm.global_shape[b_ax]));
            body.push(format!("@%p_tchk bra {l_skip};"));
        }
        body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", g_rows.saturating_mul(g_cols)));
        batch_plane_off = true;
    }
    if col_off == 0 {
        body.push("cvt.u64.u32 %rd_gidx, %r_wcol;".into());
    } else {
        body.push(format!("add.u32 %r_col, %r_wcol, {col_off};"));
        body.push("cvt.u64.u32 %rd_gidx, %r_col;".into());
    }
    emit_tile_axis_terms(body, tm, col_ax, "%rd_gidx", active_loop_trips)?;
    if batch_plane_off {
        body.push(format!("mad.lo.u64 %rd_off, %rd_lcoord, {g_cols}, %rd_off;"));
        body.push("add.u64 %rd_off, %rd_off, %rd_gidx;".into());
    } else {
        body.push(format!("mad.lo.u64 %rd_off, %rd_lcoord, {g_cols}, %rd_gidx;"));
    }
    body.push(format!("mul.lo.u64 %rd_off, %rd_off, {eb};"));
    body.push(format!("add.u64 %rd_a, %rd_buf{param_reg_idx}, %rd_off;"));
    let col_stride_bytes = 8 * eb;
    for (g, (r0, r1)) in pairs.iter().enumerate() {
        if g > 0 {
            body.push(format!("add.u64 %rd_a, %rd_a, {col_stride_bytes};"));
        }
        let pfx = if needs_tail {
            if g == 0 {
                body.push(format!("setp.lt.u64 %p_inb, %rd_gidx, {g_cols};"));
            } else {
                body.push(format!("add.u64 %rd_tmp, %rd_gidx, {};", g * 8));
                body.push(format!("setp.lt.u64 %p_inb, %rd_tmp, {g_cols};"));
            }
            "@%p_inb "
        } else {
            ""
        };
        emit_wgmma_pair_global_store(body, dst_v.dtype, pfx, "%rd_a", (r0, r1));
    }
    if needs_tail || batch_plane_off {
        body.push(format!("{l_skip}:"));
    }
    Ok(())
}

fn can_v4_f32_store(
    dst_v: &TensorView,
    dst_st: ViewStorage,
    drain_mode: DrainMode,
    tile_map: Option<&ViewTileMap>,
    n_cols: u32,
    target: TargetSm,
) -> bool {
    let dtype_ok = match dst_v.dtype {
        ScalarDType::F32 => true,
        ScalarDType::Bf16 | ScalarDType::F16 => {
            matches!(drain_mode, DrainMode::Store | DrainMode::ReleaseBeforeStore)
        }
        _ => false,
    };
    if !dtype_ok
        || is_col_major_2d(dst_v)
        || !n_cols.is_multiple_of(4)
        || !dst_v.major_to_minor.iter().copied().eq(0..dst_v.shape.len() as u32)
        || dst_st.matrix().is_some()
    {
        return false;
    }
    if drain_mode == DrainMode::ReduceAdd
        && !(matches!(dst_st, ViewStorage::Gmem { .. })
            && crate::codegen::tma::target_reduces_vectors(target))
    {
        return false;
    }
    let Some(last_ax) = dst_v.shape.len().checked_sub(1) else {
        return false;
    };
    tile_map.is_none_or(|tm| {
        tm.global_shape[last_ax].is_multiple_of(4)
            && tm.mappings.iter().all(|m| m.axis != last_ax || m.step.is_multiple_of(4))
    })
}

fn can_oct_16b_store(
    dst_v: &TensorView,
    dst_st: ViewStorage,
    drain_mode: DrainMode,
    tile_map: Option<&ViewTileMap>,
    n_cols: u32,
    target: TargetSm,
) -> bool {
    if !matches!(dst_v.dtype, ScalarDType::Bf16 | ScalarDType::F16)
        || !matches!(drain_mode, DrainMode::Store | DrainMode::ReleaseBeforeStore)
        || !n_cols.is_multiple_of(8)
        || !can_v4_f32_store(dst_v, dst_st, drain_mode, tile_map, n_cols, target)
    {
        return false;
    }
    let Some(last_ax) = dst_v.shape.len().checked_sub(1) else {
        return false;
    };
    tile_map.is_none_or(|tm| {
        tm.global_shape[last_ax].is_multiple_of(8)
            && tm.mappings.iter().all(|m| m.axis != last_ax || m.step.is_multiple_of(8))
    })
}

fn emit_gmem_byte_addr(body: &mut Vec<String>, param_reg_idx: usize, idx_reg: &str, base_off: u32) {
    if base_off > 0 {
        body.push(format!("add.u32 %r_tmp, {idx_reg}, {base_off};"));
        body.push("cvt.u64.u32 %rd_off, %r_tmp;".into());
    } else {
        body.push(format!("cvt.u64.u32 %rd_off, {idx_reg};"));
    }
    body.push(format!("add.u64 %rd_a, %rd_buf{param_reg_idx}, %rd_off;"));
}

fn emit_legacy_mbar_fallback(
    target: TargetSm,
    has_partial_role: bool,
    scope: Scope,
    body: &mut Vec<String>,
    hazards: &mut RoleSmemHazards,
) -> Result<(), ScheduleLowerError> {
    if has_partial_role || scope == Scope::Cluster {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "scoped/partial-role mbarrier requires sm_90+, got {target}"
        )));
    }
    emit_bar_sync(body, 0);
    hazards.clear_all();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn commit_role_cp_async(
    body: &mut Vec<String>,
    role_ctx: RoleCtx,
    guarded: bool,
    skip_label: &str,
    ring_slot: (u32, u32),
    same_role: bool,
    target: TargetSm,
    unawaited: &mut BTreeMap<u32, Vec<(u32, u32)>>,
    hazards: &mut RoleSmemHazards,
) -> Result<(), ScheduleLowerError> {
    emit_role_guard_enter(body, role_ctx, guarded, skip_label);
    if same_role && supports_mbarrier_parity(target) {
        let q = unawaited.entry(role_ctx.id).or_default();
        if q.len() >= 8 {
            // Retire oldest group strictly BEFORE issuing the 9th commit, publishing to role peers.
            emit_cp_async_wait(body, 7);
            if supports_mbarrier_parity(target) {
                emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                    .map_err(ScheduleLowerError::UnsupportedFeature)?;
            }
            emit_role_sync(body, role_ctx)?;
            hazards.clear_role(role_ctx.id);
            q.remove(0);
        }
        emit_cp_async_commit(body);
        q.push(ring_slot);
    } else {
        emit_cp_async_commit(body);
        emit_cp_async_wait(body, 0);
        if supports_mbarrier_parity(target) {
            emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                .map_err(ScheduleLowerError::UnsupportedFeature)?;
        }
        unawaited.remove(&role_ctx.id);
    }
    if guarded {
        body.push(format!("{skip_label}:"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TmemRingInfo {
    stages: u32,
    turn_cols: u32,
    full_barrier: u32,
    empty_barrier: u32,
}

struct TmemDrainCompletionEnv<'a> {
    prog: &'a TiledProgram,
    schedule: &'a KernelSchedule,
    op_indices: &'a [usize],
    tmem_rings: &'a BTreeMap<u32, TmemRingInfo>,
    barrier_offsets: &'a BTreeMap<u32, u32>,
    tmem_peer_bar_off: Option<u32>,
}

fn emit_tmem_hook_coords(
    b: &mut Vec<String>,
    rank: usize,
    gshape: &[u64],
    tm_opt: Option<&ViewTileMap>,
    active_loop_trips: &[u64],
    hook_guarded: bool,
    l_skip: &str,
) -> Result<(), ScheduleLowerError> {
    let mut group_stride = 1u64;
    for axis in (0..rank).rev() {
        let is_col = axis + 1 == rank;
        let is_row = axis + 2 == rank;
        let (dst_u32, wide) = if is_col {
            ("%r_lrem", "%rd_gidx")
        } else if is_row {
            ("%r_lcoord", "%rd_lcoord")
        } else {
            ("%r_tmp", "%rd_group")
        };
        if is_col {
            b.push("cvt.u64.u32 %rd_gidx, %r_col;".into());
        } else if is_row {
            b.push("cvt.u64.u32 %rd_lcoord, %r_row;".into());
        } else {
            b.push("mov.u64 %rd_group, 0;".into());
        }
        if let Some(tm) = tm_opt {
            emit_tile_axis_terms(b, tm, axis, wide, active_loop_trips)?;
            if hook_guarded {
                b.push(format!("setp.ge.u64 %p_tchk, {wide}, {};", gshape[axis]));
                b.push(format!("@%p_tchk bra {l_skip};"));
            }
        }
        b.push(format!("cvt.u32.u64 {dst_u32}, {wide};"));
        if !is_col && !is_row {
            if axis + 3 == rank {
                b.push("mov.u32 %r_group, %r_tmp;".into());
            } else {
                b.push(format!("mad.lo.u32 %r_group, %r_tmp, {group_stride}, %r_group;"));
            }
            group_stride = group_stride.saturating_mul(gshape[axis]);
        }
    }
    Ok(())
}

fn emit_fused_product_drain_common(
    body: &mut Vec<String>,
    (prod, prod_op, role_ctx): (&product::Product, usize, RoleCtx),
    (dst_v, dst_st, dst_id, dst_mapped): (&TensorView, ViewStorage, BufferId, bool),
    (drain_mode, acc_in_view, rbs_shared_stage_off, target): (
        DrainMode,
        Option<(&TensorView, ViewStorage)>,
        Option<u32>,
        TargetSm,
    ),
    tiled_ctx: &TiledAddrCtx<'_>,
    (arg_starts, ret_starts): (&mut [u8], &mut [u8]),
    wg_pair: Option<product::StoreWgmmaRowPairsFn<'_>>,
) -> Result<(), ScheduleLowerError> {
    let (m, n) = (prod.m, prod.n);
    let v4_ok = can_v4_f32_store(
        dst_v,
        dst_st,
        drain_mode,
        tiled_ctx.tile_maps.get(&dst_id).copied(),
        n,
        target,
    );
    if v4_ok && let ViewStorage::Gmem { is_output, slot_idx, .. } = dst_st {
        let starts = if is_output { ret_starts } else { arg_starts };
        let cur = &mut starts[usize::from(slot_idx)];
        *cur = (*cur).max(16);
    }
    let emit_fused_store = |b: &mut Vec<String>, value: &str, linear: Option<&str>| {
        emit_product_elem_store(
            b, dst_v, dst_st, dst_mapped, drain_mode, acc_in_view, tiled_ctx, m, n, value, linear, None,
        )
    };
    let fused_quad = |b: &mut Vec<String>, regs: [&str; 4], _: u32| {
        emit_store_quad_f32(
            b,
            QuadStoreDst {
                view: dst_v,
                storage: dst_st,
                ring_override: None,
                mapped: dst_mapped,
                drain_mode,
                row_reg: "%r_row",
                n_cols: n,
            },
            tiled_ctx,
            regs,
        )
    };
    let _ = prod.emit_fused_drain(
        body,
        prod_op,
        role_ctx,
        drain_mode == DrainMode::ReleaseBeforeStore,
        rbs_shared_stage_off,
        emit_fused_store,
        v4_ok.then_some(&fused_quad as &dyn Fn(&mut Vec<String>, [&str; 4], u32) -> Result<(), ScheduleLowerError>),
        wg_pair,
    )?;
    Ok(())
}

fn emit_mapped_elem_copy_loop(
    body: &mut Vec<String>,
    (l_cp, l_cpe): (&str, &str),
    (elems, src_elem_off, span_threads): (u32, u32, u32),
    (src_v, src_st, src_ring): (&TensorView, ViewStorage, Option<tma_ring::RingBinding>),
    tiled_ctx: &TiledAddrCtx<'_>,
    emit_store: impl FnOnce(&mut Vec<String>) -> Result<(), ScheduleLowerError>,
) -> Result<(), ScheduleLowerError> {
    body.push(format!("{l_cp}:"));
    body.push(format!("setp.ge.u32 %p_done, %r_i, {elems};"));
    body.push(format!("@%p_done bra {l_cpe};"));
    if src_elem_off > 0 {
        body.push(format!("add.u32 %r_k, %r_i, {src_elem_off};"));
    } else {
        body.push("mov.u32 %r_k, %r_i;".into());
    }
    let (sg, sp) = emit_view_elem_addr(
        body, src_v, src_st, src_ring, tiled_ctx, "%r_k", "%rd_a", "%r_saddr",
    )?;
    emit_load_elem_f32(body, sg, sp, if sg { "%rd_a" } else { "%r_saddr" }, src_v.dtype, "%f_a")?;
    emit_store(body)?;
    body.push(format!("add.u32 %r_i, %r_i, {span_threads};"));
    body.push(format!("bra {l_cp};"));
    body.push(format!("{l_cpe}:"));
    Ok(())
}

fn emit_tmem_drain_completion(
    body: &mut Vec<String>,
    env: &TmemDrainCompletionEnv<'_>,
    (seg_pos, op_idx): (usize, usize),
    role_ctx: RoleCtx,
    ring_outer_k: impl Fn(u8) -> u64,
    (in_loop, wait_pos, record_last_wait): (bool, Option<usize>, bool),
    (spliced_tmem_empty_arrives, seg_last_tmem_wait): (&mut BTreeSet<usize>, &mut Option<usize>),
) -> Result<(), ScheduleLowerError> {
    let (prog, schedule, op_indices, tmem_rings, barrier_offsets, tmem_peer_bar_off) = (
        env.prog, env.schedule, env.op_indices, env.tmem_rings, env.barrier_offsets, env.tmem_peer_bar_off,
    );
    // Splice immediate `RingRelease(tmem_ring) + BarrierArrive(tmem_empty)` directly after the
    // final `tcgen05.wait::ld` (BEFORE final stores) so MMA overlaps the next wave (`ReleaseBeforeStore`).
    let mut eff_wait_pos = wait_pos;
    if let Some(pos) = wait_pos
        && let Some(&rel_idx) = op_indices.get(seg_pos + 1)
        && let Some(&arr_idx) = op_indices.get(seg_pos + 2)
        && let ScheduleOp::RingRelease { ring: trid, for_producer: false, .. } = schedule.ops[rel_idx]
        && let Some(&tr) = tmem_rings.get(&trid)
        && let ScheduleOp::BarrierArrive { barrier: arr_bar, slot: arr_slot, tx_bytes: 0, .. } = schedule.ops[arr_idx]
        && arr_bar == tr.empty_barrier
    {
        let arr_dyn = tma_ring::op_ring_cycle_depth(prog, arr_idx)
            .map(|d| (d, tr.stages, ring_outer_k(d), None));
        let mut rel_tmem = Vec::new();
        rel_tmem.push("tcgen05.fence::before_thread_sync;".into());
        emit_role_sync(&mut rel_tmem, role_ctx)?;
        let l_done = format!("L_TMREL_D_{op_idx}");
        rel_tmem.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", role_ctx.span.start));
        rel_tmem.push(format!("@!%p_r0 bra {l_done};"));
        emit_mbar_slot_addr(&mut rel_tmem, barrier_offsets[&arr_bar], arr_slot, arr_dyn);
        if schedule.cta_group == 2 {
            let l_foll = format!("L_TMREL_F_{op_idx}");
            rel_tmem.push(format!("@!%p_leader bra {l_foll};"));
            emit_mbar_arrive(&mut rel_tmem, "%r_bar", Scope::Cta, None, None)
                .map_err(ScheduleLowerError::UnsupportedFeature)?;
            rel_tmem.push(format!("bra {l_done};"));
            rel_tmem.push(format!("{l_foll}:"));
            rel_tmem.push("cvt.u64.u32 %rd_tmp, %r_bar;".into());
            rel_tmem.push("mapa.shared::cluster.u64 %rd_tmp, %rd_tmp, %r_clrank;".into());
            rel_tmem.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_tmp];".into());
        } else {
            emit_mbar_arrive(&mut rel_tmem, "%r_bar", Scope::Cta, None, None)
                .map_err(ScheduleLowerError::UnsupportedFeature)?;
        }
        rel_tmem.push(format!("{l_done}:"));
        let inserted = rel_tmem.len();
        body.splice(pos..pos, rel_tmem);
        eff_wait_pos = Some(pos + inserted);
        spliced_tmem_empty_arrives.insert(arr_idx);
    }
    if !in_loop && record_last_wait && eff_wait_pos.is_some() {
        *seg_last_tmem_wait = eff_wait_pos;
    } else {
        *seg_last_tmem_wait = None;
    }
    if let Some(peer_bar_off) = tmem_peer_bar_off
        && in_loop
    {
        let mut peer_sync = Vec::new();
        peer_sync.push("tcgen05.fence::before_thread_sync;".into());
        emit_role_sync(&mut peer_sync, role_ctx)?;
        let l_tp_skip = format!("L_TPBAR_SKIP_{op_idx}");
        let l_tp_foll = format!("L_TPBAR_FOLL_{op_idx}");
        let l_tp_done = format!("L_TPBAR_DONE_{op_idx}");
        peer_sync.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", role_ctx.span.start));
        peer_sync.push(format!("@!%p_r0 bra {l_tp_skip};"));
        peer_sync.push(format!("add.u32 %r_bar, %r_smem, {peer_bar_off};"));
        peer_sync.push(format!("@!%p_leader bra {l_tp_foll};"));
        emit_mbar_arrive(&mut peer_sync, "%r_bar", Scope::Cta, None, None)
            .map_err(ScheduleLowerError::UnsupportedFeature)?;
        emit_mbar_try_wait_spin(
            &mut peer_sync,
            &format!("L_TPBAR_W_{op_idx}"),
            "%p_wait",
            "%r_bar",
            "%r_bpar_tm",
            Scope::Cluster,
        )
        .map_err(ScheduleLowerError::UnsupportedFeature)?;
        peer_sync.push("xor.b32 %r_bpar_tm, %r_bpar_tm, 1;".into());
        peer_sync.push(format!("bra {l_tp_done};"));
        peer_sync.push(format!("{l_tp_foll}:"));
        peer_sync.push("cvt.u64.u32 %rd_tmp, %r_bar;".into());
        peer_sync.push("mapa.shared::cluster.u64 %rd_tmp, %rd_tmp, %r_clrank;".into());
        peer_sync.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_tmp];".into());
        peer_sync.push(format!("{l_tp_done}:"));
        peer_sync.push(format!("{l_tp_skip}:"));
        emit_role_sync(&mut peer_sync, role_ctx)?;
        if let Some(pos) = wait_pos {
            body.splice(pos..pos, peer_sync);
        } else {
            body.extend(peer_sync);
        }
    }
    Ok(())
}

fn emit_mbar_slot_addr(
    body: &mut Vec<String>,
    bar_base_off: u32,
    slot: u32,
    dyn_cycle: Option<(u8, u32, u64, Option<usize>)>,
) {
    if let Some((depth, stages, outer_k, tracked)) = dyn_cycle {
        tma_ring::emit_ring_cursor(
            body,
            tma_ring::RingCursorSpec {
                loop_depth: depth,
                offset: slot,
                stages,
                phase_xor: 0,
                sub_lap: 0,
                outer_k_tiles: outer_k,
                tracked_cursor: tracked,
            },
        );
        body.push(format!("mad.lo.u32 %r_bar, %r_rslot, 8, {bar_base_off};"));
        body.push("add.u32 %r_bar, %r_bar, %r_smem;".into());
    } else {
        body.push(format!("add.u32 %r_bar, %r_smem, {};", bar_base_off + slot * 8));
    }
}

struct DeferredArrivalBar {
    base_off: u32,
    slot: u32,
    dyn_cycle: Option<(u8, u32, u64, Option<usize>)>,
    scope: Scope,
    cluster_ctas: u32,
}

/// Emits a CTA-local arrival on `%r_bar` (`shared::cta` 32-bit address), remapping through
/// `mapa.shared::cluster.u64` to the owning CTA rank when `scope == Scope::Cluster && cluster_ctas > 1`
/// so `mbarrier.arrive.release.cluster.shared::cluster.b64` always receives a legal `mapa` address.
fn emit_local_mbar_arrive(
    body: &mut Vec<String>,
    scope: Scope,
    cluster_ctas: u32,
) -> Result<(), ScheduleLowerError> {
    if scope == Scope::Cluster {
        if cluster_ctas > 1 {
            body.push("mov.u32 %r_tmp, %cluster_ctarank;".into());
            emit_cluster_peer_mbar_arrive_reg(body, "%r_bar", "%r_tmp", "%rd_tmp");
            Ok(())
        } else {
            emit_mbar_arrive(body, "%r_bar", Scope::Cta, None, None)
                .map_err(ScheduleLowerError::UnsupportedFeature)
        }
    } else {
        emit_mbar_arrive(body, "%r_bar", scope, None, None)
            .map_err(ScheduleLowerError::UnsupportedFeature)
    }
}

fn flush_deferred_ring_arrivals(
    body: &mut Vec<String>,
    role_ctx: RoleCtx,
    guarded: bool,
    skip_label: &str,
    count: u32,
    target: DeferredArrivalBar,
    hazards: &mut RoleSmemHazards,
) -> Result<(), ScheduleLowerError> {
    let DeferredArrivalBar { base_off: bar_base_off, slot: fslot, dyn_cycle, scope, cluster_ctas } = target;
    if count == 0 {
        return Ok(());
    }
    emit_role_guard_enter(body, role_ctx, guarded, skip_label);
    emit_role_sync(body, role_ctx)?;
    hazards.clear_role(role_ctx.id);
    body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", role_ctx.span.start));
    body.push(format!("@!%p_r0 bra {skip_label};"));
    emit_mbar_slot_addr(body, bar_base_off, fslot, dyn_cycle);
    for _ in 0..count {
        emit_local_mbar_arrive(body, scope, cluster_ctas)?;
    }
    body.push(format!("{skip_label}:"));
    Ok(())
}

fn emit_role_sync(body: &mut Vec<String>, ctx: RoleCtx) -> Result<(), ScheduleLowerError> {
    if ctx.span.threads <= 1 {
        return Ok(());
    }
    if !ctx.is_partial() {
        emit_bar_sync(body, 0);
        return Ok(());
    }
    // Partial role confined to a single warp: derive its exact participating lane mask so
    // sub-warp spans (e.g. 16 threads) synchronize legally via `bar.warp.sync`.
    if ctx.span.start / 32 == (ctx.span.end - 1) / 32 {
        let lo = ctx.span.start % 32;
        let width_mask = if ctx.span.threads >= 32 {
            u32::MAX
        } else {
            ((1u32 << ctx.span.threads) - 1) << lo
        };
        emit_warp_sync(body, width_mask);
        return Ok(());
    }
    if !ctx.span.start.is_multiple_of(32) || !ctx.span.threads.is_multiple_of(32) {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "multi-warp partial role [{}, {}) must be warp-aligned (multiple of 32 threads) for PTX bar.sync",
            ctx.span.start, ctx.span.end
        )));
    }
    let bar_id = u32::try_from(ctx.idx + 1).map_err(|_| {
        ScheduleLowerError::UnsupportedFeature("role count exceeds named barrier limit".into())
    })?;
    if bar_id >= 15 {
        return Err(ScheduleLowerError::UnsupportedFeature(
            "multi-warp specialized roles exceed hardware named barriers 1..14 (bar 15 reserved for CTA cleanup)".into(),
        ));
    }
    // Divergent role-local named barrier: emit non-`.aligned` `barrier.sync` (PTX §9.7.14.2),
    // because `bar.sync` aliases `barrier.sync.aligned` and requires CTA-uniform execution.
    body.push(format!("barrier.sync {bar_id}, {};", ctx.span.threads));
    Ok(())
}

/// Verifies single-tile `schedule` against `target`'s `TargetCapabilities` and shared
/// `ScheduleAccessPlan` by delegating straight into the unified [`lower_tiled_schedule`] pipeline.
pub fn lower_verified_schedule(
    schedule: &KernelSchedule,
    target: TargetSm,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    if schedule.grid != [1, 1, 1] {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "multi-CTA grid {:?} requires explicit tile-index mapping via TiledProgram (only [1, 1, 1] is race-free for unindexed views)",
            schedule.grid
        )));
    }
    lower_tiled_schedule(&TiledProgram::single_tile(schedule.clone()), target)
}

fn dedup_reg_decls(decls: &mut Vec<PtxRegDecl>) {
    let mut seen_named: BTreeSet<String> = BTreeSet::new();
    let mut seen_banks: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::with_capacity(decls.len());
    for decl in decls.drain(..) {
        match decl {
            PtxRegDecl::Bank { ty, prefix, count } => {
                if seen_banks.insert(prefix.clone()) {
                    for i in 0..count {
                        seen_named.insert(format!("{prefix}{i}"));
                    }
                    out.push(PtxRegDecl::Bank { ty, prefix, count });
                }
            }
            PtxRegDecl::Named { ty, names } => {
                let kept: Vec<String> = names
                    .into_iter()
                    .filter(|n| seen_named.insert(n.clone()))
                    .collect();
                if !kept.is_empty() {
                    out.push(PtxRegDecl::Named { ty, names: kept });
                }
            }
        }
    }
    *decls = out;
}

/// How a lowered [`TiledProgram`] launches, beside what it computes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TiledLaunch {
    /// Gates idle CTAs against a word of the step's mapped [`DynamicWorkHeader`]: a trailing read-only
    /// `U8[4096]` (64-byte aligned) argument, whose word the CTAs of a whole cluster compare at entry,
    /// before any `tcgen05.alloc`, `mbarrier.init`, cluster barrier or `setmaxnreg`.
    ///
    /// [`DynamicWorkHeader`]: rime_schedule::dynamic_work::DynamicWorkHeader
    pub dynamic_work: Option<DynamicWorkBinding>,
    /// Programmatic Dependent Launch: every CTA waits for the grids it depends on
    /// (`griddepcontrol.wait`) before its first memory access, and lets its dependents launch as it
    /// finishes (`griddepcontrol.launch_dependents`), so a CUDA graph's programmatic edge overlaps
    /// their launch with this kernel's tail.
    pub uses_pdl: bool,
}

fn emit_sub_wg_guard(body: &mut Vec<String>, span: RoleSpan, wg: u8, skip_label: &str) {
    if span.start == 0 {
        body.push("shr.u32 %r_wg_idx, %r_tid, 7;".into());
    } else {
        body.push(format!("sub.u32 %r_wg_idx, %r_tid, {};", span.start));
        body.push("shr.u32 %r_wg_idx, %r_wg_idx, 7;".into());
    }
    body.push(format!("setp.ne.u32 %p_r0, %r_wg_idx, {wg};"));
    body.push(format!("@%p_r0 bra {skip_label};"));
}

fn emit_deferred_sub_wg_wait(
    body: &mut Vec<String>,
    op_idx: usize,
    span: RoleSpan,
    wait: Option<(u8, u32)>,
) -> Result<Option<String>, ScheduleLowerError> {
    wait.map(|(wg, rem)| {
        let l = format!("L_WGF_SWG_{op_idx}_{wg}");
        emit_sub_wg_guard(body, span, wg, &l);
        product::emit_wgmma_wait_flush(body, rem, true)?;
        Ok(l)
    })
    .transpose()
}

fn emit_tmem_exit_splice(
    body: &mut Vec<String>,
    rel: &mut Vec<String>,
    wait_pos: Option<usize>,
    emit_dealloc: bool,
    group: u8,
    columns: u32,
    freed_label: &str,
) {
    if emit_dealloc {
        rel.push("setp.lt.u32 %p_r0, %r_tid, 32;".into());
        rel.push(format!("@!%p_r0 bra {freed_label};"));
        emit_tmem_dealloc(rel, group, "%r_tmem", columns, None);
        rel.push(format!("{freed_label}:"));
    }
    if let Some(pos) = wait_pos {
        body.splice(pos..pos, std::mem::take(rel));
    } else {
        body.append(rel);
    }
}

enum LowerModeResult {
    SmemBytes(u32),
    Full(Box<LoweredSchedule>),
}

/// Computes the exact aligned physical SMEM byte count that [`lower_tiled_schedule`] allocates
/// for `program` on `target` (sharing the exact same `SmemStorage` + overlay + compact-tail
/// planner so external ABI derivation and PTX lowering can never disagree).
pub fn plan_tiled_schedule_smem(
    program: &TiledProgram,
    target: TargetSm,
) -> Result<u32, ScheduleLowerError> {
    match lower_tiled_schedule_impl(program, target, TiledLaunch::default(), true)? {
        LowerModeResult::SmemBytes(b) => Ok(b),
        LowerModeResult::Full(f) => Ok(f.smem_bytes),
    }
}

/// Verifies `program` (`KernelSchedule` + `GridRemap` + `ViewTileMap`s + `TileOpAttachment`s)
/// against `target`'s `TargetCapabilities`, shared `ScheduleAccessPlan`, and
/// `validate_tiled_program`, derives `FormalKernelAbi` + 128B-aligned `SmemStorage`, emits
/// certified multi-CTA PTX via `codegen::cute::{sync, copy}` and `codegen::hooks`, and validates
/// via `audit_kernel_ir`, `abi.validate_self()`, and `verify_ptx_header_matches_abi()`.
pub fn lower_tiled_schedule(
    program: &TiledProgram,
    target: TargetSm,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    lower_tiled_schedule_with(program, target, TiledLaunch::default())
}

/// Lowers `program` as [`lower_tiled_schedule`] does, launched as `launch` says.
pub fn lower_tiled_schedule_with(
    program: &TiledProgram,
    target: TargetSm,
    launch: TiledLaunch,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    match lower_tiled_schedule_impl(program, target, launch, false)? {
        LowerModeResult::Full(f) => Ok(*f),
        LowerModeResult::SmemBytes(_) => unreachable!("Full lowering returns LoweredSchedule"),
    }
}

fn lower_tiled_schedule_impl(
    program: &TiledProgram,
    target: TargetSm,
    launch: TiledLaunch,
    smem_only: bool,
) -> Result<LowerModeResult, ScheduleLowerError> {
    let TiledLaunch { dynamic_work, uses_pdl } = launch;
    if let Some(binding) = dynamic_work
        && !binding.is_valid()
    {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "invalid DynamicWorkBinding tile_limit_offset {} (must be 4B-aligned within {} bytes)",
            binding.tile_limit_offset, DYNAMIC_WORK_HEADER_BYTES
        )));
    }
    let ptx_version = ptx_version_for_target(target)?;
    let spec = rime_facts::catalog::target_for_sm(target)
        .map_err(|e| ScheduleLowerError::TargetLookup(e.to_string()))?;
    let caps = TargetCapabilities::from_target_spec(&spec);
    if uses_pdl && !spec.architecture().legality.dependent_launch {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "Programmatic Dependent Launch needs a target that launches dependents (sm_90+), not {target}"
        )));
    }
    let mut active_prog = program
        .normalize_zero_trip_loops()
        .map_err(ScheduleLowerError::Verify)?;
    let (mut report, access_plan) = TiledProgram::prepare_access(
        &mut active_prog, caps, ScheduleLowerError::Verify, ScheduleLowerError::OpContract,
    )?;
    let prog = active_prog.as_ref();
    let schedule = &prog.schedule;
    let tiled_report = validate_tiled_program_with_access_plan(prog, Some(&access_plan))?;
    if !smem_only
        && prog
            .op_attachments
            .values()
            .any(|att| matches!(att.unwrap_wrappers(), Some(TileOpAttachment::RowProgram { .. } | TileOpAttachment::RowReduceProgram { .. })))
    {
        if dynamic_work.is_some() {
            return Err(ScheduleLowerError::UnsupportedFeature(
                "DynamicWorkBinding is not supported on RowProgram/RowReduceProgram lowering".into(),
            ));
        }
        // A row program carries its own `uses_pdl`; the launch's asks for it too.
        if uses_pdl {
            let mut pdl = prog.clone();
            for att in pdl.op_attachments.values_mut() {
                if let TileOpAttachment::RowProgram { uses_pdl, .. }
                | TileOpAttachment::RowReduceProgram { uses_pdl, .. } = att
                {
                    *uses_pdl = true;
                }
            }
            return Ok(LowerModeResult::Full(Box::new(rows::lower_tiled_row_program(&pdl, target, report)?)));
        }
        return Ok(LowerModeResult::Full(Box::new(rows::lower_tiled_row_program(prog, target, report)?)));
    }
    let tile_map_by_id: BTreeMap<BufferId, &ViewTileMap> =
        prog.tile_maps.iter().map(|tm| (tm.view_id, tm)).collect();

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

    // 1. Role thread partitions `[start, end)` derived directly from `schedule.roles` spans.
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
            let Some(end) = cursor.checked_add(r.threads) else {
                return Err(ScheduleLowerError::UnsupportedFeature(
                    "combined role thread spans overflow u32".into(),
                ));
            };
            if end > total_threads {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "combined role spans ({end} threads) exceed CTA block size ({total_threads})"
                )));
            }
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
    let has_partial_role = role_spans
        .values()
        .any(|&(_, s)| s.start > 0 || s.end < total_threads);
    let role_of = |role: u32| -> RoleCtx {
        let (idx, span) = role_spans.get(&role).copied().unwrap_or((
            0,
            RoleSpan {
                start: 0,
                end: total_threads,
                threads: total_threads,
            },
        ));
        RoleCtx {
            id: role,
            idx,
            span,
            total_threads,
        }
    };

    // 2. Plan tensor products (for swizzle alignment & fused K-loop SMEM elision), then pack
    //    SMEM views, SMEM rings, barriers, and TMEM cells into one 128B-aligned `SmemStorage`.
    let view_by_id: BTreeMap<BufferId, &TensorView> =
        schedule.views.iter().map(|v| (v.id, v)).collect();
    let mut tmem = TmemPlan::new(
        schedule, &access_plan, report.peak_tmem_columns, caps.max_tmem_columns, total_threads,
    )?;
    let mut products = product::Products::plan(
        schedule, &prog.op_attachments, target, role_of, &view_by_id, &tmem,
    );
    let mut tma_plan = tma_ring::TmaSchedulePlan::plan(prog, &access_plan, caps, &view_by_id, &products)?;
    products.max_tmem_drain_regs = products.max_tmem_drain_regs.max(tma_plan.tmem_tma_max_chunk_cols);
    if products.scratch_columns != 0 {
        report.peak_tmem_columns = products.scratch_columns;
        tmem.columns = checked_tmem_alloc_ncols(products.scratch_columns)
            .map_err(|e| ScheduleLowerError::UnsupportedFeature(e.into()))?;
        tmem.group = if products.uses_cta_group_2 { 2 } else { 1 };
    }

    let mut smem = SmemStorage::new(128)
        .map_err(|e| ScheduleLowerError::Emit(format!("SmemStorage init failed: {e:?}")))?;
    let compact_tail = prog
        .physical_layout
        .as_ref()
        .is_some_and(|p| p.compact_tail_packing);
    let slab_base: u32 = if access_plan.smem_slab_total_bytes > 0 {
        let sb = u32::try_from(access_plan.smem_slab_total_bytes).map_err(|_| {
            ScheduleLowerError::SmemOverflow {
                needed: access_plan.smem_slab_total_bytes,
                limit: caps.max_smem_bytes,
            }
        })?;
        smem.tile(1, sb, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
            needed: u64::from(smem.bytes()).saturating_add(u64::from(sb)),
            limit: caps.max_smem_bytes,
        })?
    } else {
        0
    };
    let mut deferred_tail_views: Vec<(BufferId, u32)> = Vec::new();
    let mut view_storage: BTreeMap<BufferId, ViewStorage> = BTreeMap::new();
    let (mut params, mut param_roles, mut scalar_rules) = (Vec::new(), Vec::new(), Vec::new());
    let mut tma_expectations = Vec::new();
    let (mut arg_specs, mut ret_specs, mut arg_starts, mut ret_starts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut arg_id_to_slot, mut ret_alias_pairs): (BTreeMap<BufferId, u8>, Vec<(BufferId, u8)>) =
        Default::default();
    let mut zeroed_ret_indices: Vec<u8> = Vec::new();

    let mut gmem_param_count = 0usize;
    // Identify SMEM views written exclusively through a ring copy and read exclusively while held
    // by `RingAcquire`; their static non-ring SMEM slots are unreachable and must be elided so
    // pipelined schedules never waste dead SMEM or trip `LiveBuffers`.
    let mut ring_only_smem_views: BTreeSet<BufferId> = schedule
        .ops
        .iter()
        .filter_map(|op| match *op {
            ScheduleOp::AsyncCopy { dst, ring: Some(_), .. }
                if view_by_id[&dst].space == MemorySpace::Smem =>
            {
                Some(dst)
            }
            _ => None,
        })
        .collect();
    if !ring_only_smem_views.is_empty() {
        let mut held: BTreeMap<BufferId, (u32, u32)> = BTreeMap::new();
        for (op_idx, op) in schedule.ops.iter().enumerate() {
            match *op {
                ScheduleOp::RingAcquire { ring, slot, for_producer: false, .. } => {
                    if let Some(bound) = access_plan.consumer_ring_bindings.get(&op_idx) {
                        for &vid in bound.keys() {
                            held.insert(vid, (ring, slot));
                        }
                    }
                }
                ScheduleOp::RingRelease { ring, slot, for_producer: false, .. } => {
                    held.retain(|_, &mut rs| rs != (ring, slot));
                }
                ScheduleOp::AsyncCopy { src, ring: Some(_), .. } => {
                    if !held.contains_key(&src) {
                        ring_only_smem_views.remove(&src);
                    }
                }
                _ => {
                    let att = prog.op_attachment(op_idx);
                    ring_only_smem_views.retain(|&vid| {
                        let (r0, w0) = product::op_touches_view(op, vid);
                        let (r1, w1) = att.map_or((false, false), |a| product::attachment_touches(a, vid));
                        !(w0 || w1) && (!(r0 || r1) || held.contains_key(&vid))
                    });
                }
            }
        }
    }

    // Automatically software-pipeline top-level single-role `trips >= 2` loops whose leading
    // contiguous ops are unringed 16B `cp.async`-eligible GMEM -> SMEM matrix loads (`LoadsInFlight`
    // clean across Ampere/Ada/non-TMA schedules without duplicating ring boilerplate in every builder).
    struct AutoCpCopy {
        op_idx: usize,
        src: BufferId,
        dst: BufferId,
        bytes: u32,
        stage_off: u32,
    }
    struct AutoCpLoop {
        trips: u64,
        synth_ring_id: u32,
        base_off: u32,
        stage_stride: u32,
        copies: Vec<AutoCpCopy>,
    }
    let mut auto_cp_loops: BTreeMap<usize, AutoCpLoop> = BTreeMap::new();
    let mut auto_cp_end_dsts: BTreeMap<usize, Vec<BufferId>> = BTreeMap::new();
    let mut auto_cp_smem_views: BTreeSet<BufferId> = BTreeSet::new();
    let mut auto_cp_skipped_ops: BTreeSet<usize> = BTreeSet::new();
    if !has_partial_role
        && schedule.roles.len() <= 1
        && !schedule.roles.iter().any(|r| r.reg_target.is_some())
    {
        let mut top_loops: Vec<(usize, usize, u64)> = Vec::new();
        let mut lstack: Vec<(usize, u64, bool)> = Vec::new();
        for (i, op) in schedule.ops.iter().enumerate() {
            match *op {
                ScheduleOp::LoopStart { trip_count_hint, .. } => {
                    if let Some(top) = lstack.last_mut() {
                        top.2 = true;
                    }
                    lstack.push((i, trip_count_hint, false));
                }
                ScheduleOp::LoopEnd { .. } => {
                    if let Some((ls, trips, has_nested)) = lstack.pop()
                        && lstack.is_empty()
                        && !has_nested
                        && trips >= 2
                    {
                        top_loops.push((ls, i, trips));
                    }
                }
                _ => {}
            }
        }
        // Conservative SMEM budget estimate before adding 2-stage double buffers.
        let mut smem_est: u64 = schedule
            .views
            .iter()
            .filter(|v| {
                v.space == MemorySpace::Smem
                    && !products.elided_smem_views.contains(&v.id)
                    && !ring_only_smem_views.contains(&v.id)
            })
            .map(|v| v.bytes().next_multiple_of(128))
            .sum();
        smem_est += schedule
            .rings
            .iter()
            .filter(|r| r.space == MemorySpace::Smem)
            .map(|r| u64::from(r.stages) * r.bytes_per_stage.next_multiple_of(128))
            .sum::<u64>();
        smem_est += u64::from(tma_plan.tmem_tma_stage_bytes) * 2
            + u64::from(products.rbs_smem_stage_bytes.values().copied().max().unwrap_or(0))
            + products
                .atom32b_shadow_mats
                .keys()
                .map(|vid| view_by_id[vid].bytes().next_multiple_of(128))
                .sum::<u64>()
            + (schedule.barriers.len() as u64) * 64
            + 1024;

        for (l_start, l_end, trips) in top_loops {
            let mut seen_dsts: BTreeSet<BufferId> = BTreeSet::new();
            let mut cands: Vec<(usize, BufferId, BufferId, u32)> = Vec::new();
            for c_idx in (l_start + 1)..l_end {
                let ScheduleOp::AsyncCopy { src, dst, ring: None, bytes, .. } = schedule.ops[c_idx] else {
                    break;
                };
                if prog.op_attachments.contains_key(&c_idx)
                    || seen_dsts.contains(&dst)
                    || auto_cp_smem_views.contains(&dst)
                    || products.elided_smem_views.contains(&dst)
                    || ring_only_smem_views.contains(&dst)
                {
                    break;
                }
                let (src_v, dst_v) = (view_by_id[&src], view_by_id[&dst]);
                let Ok(copy_bytes) = u32::try_from(bytes) else { break };
                if src_v.space != MemorySpace::Gmem
                    || dst_v.space != MemorySpace::Smem
                    || tma_plan.views.contains_key(&src)
                    || src_v.dtype != dst_v.dtype
                    || src_v.dtype == ScalarDType::F4E2M1
                    || !copy_bytes.is_multiple_of(16)
                    || !tile_map_by_id.contains_key(&src)
                    || products.matrix_swizzle_for_view(schedule, dst).is_none()
                    || !product::contiguous_panels(src_v, tile_map_by_id.get(&src).copied())
                    || !product::contiguous_panels(dst_v, None)
                {
                    break;
                }
                seen_dsts.insert(dst);
                cands.push((c_idx, src, dst, copy_bytes));
            }
            if cands.is_empty() {
                continue;
            }
            let prefix_end = l_start + 1 + cands.len();
            let no_trailing_async_copy = (prefix_end..l_end)
                .all(|j| !matches!(schedule.ops[j], ScheduleOp::AsyncCopy { .. }));
            let safe = no_trailing_async_copy
                && cands.iter().all(|&(_, _, dst, _)| {
                let outside_untouched = (0..=l_start).chain(l_end..schedule.ops.len()).all(|j| {
                    let (r0, w0) = product::op_touches_view(&schedule.ops[j], dst);
                    let (r1, w1) = prog
                        .op_attachments
                        .get(&j)
                        .map_or((false, false), |a| product::attachment_touches(a, dst));
                    !(r0 || w0 || r1 || w1)
                });
                let body_unwritten = (prefix_end..l_end).all(|j| {
                    let (_, w0) = product::op_touches_view(&schedule.ops[j], dst);
                    let (_, w1) = prog
                        .op_attachments
                        .get(&j)
                        .map_or((false, false), |a| product::attachment_touches(a, dst));
                    !(w0 || w1)
                });
                outside_untouched && body_unwritten
            });
            if !safe {
                continue;
            }
            let mut cursor = 0u64;
            let mut copies = Vec::with_capacity(cands.len());
            let mut static_saved = 0u64;
            let mut overflow = false;
            for &(c_idx, src, dst, copy_bytes) in &cands {
                let v_align = u64::from(products.matrix_aligns.get(&dst).copied().unwrap_or(16));
                let aligned = cursor.next_multiple_of(v_align);
                let Ok(stage_off) = u32::try_from(aligned) else {
                    overflow = true;
                    break;
                };
                let dbytes = view_by_id[&dst].bytes();
                static_saved += dbytes.next_multiple_of(128);
                cursor = aligned + dbytes;
                copies.push(AutoCpCopy { op_idx: c_idx, src, dst, bytes: copy_bytes, stage_off });
            }
            if overflow {
                continue;
            }
            let stage_stride_u64 = cursor.next_multiple_of(128);
            let Ok(stage_stride) = u32::try_from(stage_stride_u64) else { continue };
            let next_est = smem_est.saturating_sub(static_saved).saturating_add(stage_stride_u64 * 2);
            if next_est > caps.max_smem_bytes {
                continue;
            }
            smem_est = next_est;
            let dst_ids: Vec<BufferId> = copies.iter().map(|c| c.dst).collect();
            for c in &copies {
                auto_cp_smem_views.insert(c.dst);
                auto_cp_skipped_ops.insert(c.op_idx);
            }
            auto_cp_end_dsts.insert(l_end, dst_ids);
            auto_cp_loops.insert(
                l_start,
                AutoCpLoop {
                    trips,
                    synth_ring_id: u32::MAX - (l_start as u32),
                    base_off: 0,
                    stage_stride,
                    copies,
                },
            );
        }
    }

    // When a multi-atom `TMEM -> GMEM` TMA store cannot fit `2×` 128-row staging buffers without
    // overflowing SMEM or crossing the half-SMEM 2-CTA/SM occupancy boundary, downgrade the TMA
    // store descriptor box to 64 rows (`8 KiB` per `B128` chunk) BEFORE building TMA expectations
    // so tight high-stage tiles (`256×384 st=5`, `256×192 st=7`, half-SMEM 2-CTA) get `2..=3`
    // overlapped TMA store buffers instead of serializing on `bufs = 1`.
    if tma_plan.tmem_tma_stage_bytes > 0 && tma_plan.tmem_tma_multi_atom {
        let non_tma_views: u64 = schedule
            .views
            .iter()
            .filter(|v| {
                v.space == MemorySpace::Smem
                    && !products.elided_smem_views.contains(&v.id)
                    && !ring_only_smem_views.contains(&v.id)
                    && !auto_cp_smem_views.contains(&v.id)
            })
            .map(|v| v.bytes().next_multiple_of(128))
            .sum();
        let ring_smem_est: u64 = schedule
            .rings
            .iter()
            .filter(|r| r.space == MemorySpace::Smem)
            .map(|r| u64::from(r.stages) * r.bytes_per_stage.next_multiple_of(128))
            .sum();
        let auto_cp_est: u64 = auto_cp_loops
            .values()
            .map(|a| u64::from(a.stage_stride) * 2)
            .sum();
        let rbs_est = u64::from(products.rbs_smem_stage_bytes.values().copied().max().unwrap_or(0));
        let bar_est = schedule
            .barriers
            .iter()
            .map(|b| {
                let slots = schedule
                    .rings
                    .iter()
                    .find(|r| r.full_barrier == b.id || r.empty_barrier == b.id)
                    .map_or(1u64, |r| u64::from(r.stages));
                slots * 8
            })
            .sum::<u64>()
            + 256;
        let base_est = (non_tma_views + ring_smem_est + auto_cp_est + rbs_est).next_multiple_of(1024);
        let single = u64::from(tma_plan.tmem_tma_stage_bytes);
        let half_room = (caps.max_smem_bytes / 2).saturating_sub(1024);
        let fits_half_1 = base_est + single + bar_est <= half_room;
        let fits_half_2 = base_est + single * 2 + bar_est <= half_room;
        let full_2_ok = (!fits_half_1 || fits_half_2)
            && base_est + single * 2 + bar_est <= caps.max_smem_bytes;
        if !full_2_ok {
            tma_plan.downgrade_tmem_tma_to_64_rows();
        }
    }

    // Resolve explicit `TileOpAttachment::SharedBacking` aliases (`alias_view -> canonical_backing_view`)
    // in two passes so Hopper 2-WG ping-pong halves and shared operands share one ABI param / TMA descriptor.
    let shared_backing = prog.shared_backing_map()?;

    for view in &schedule.views {
        match view.space {
            MemorySpace::Gmem => {
                if shared_backing.contains_key(&view.id) {
                    continue;
                }
                if view.rank() == 0 || view.rank() > 5 {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "GMEM view {} rank {} outside 1..=5",
                        view.id,
                        view.rank()
                    )));
                }
                let bdt = scalar_dtype_to_buffer(view.dtype);
                let global_shape = tiled_report
                    .global_shapes
                    .get(&view.id)
                    .map_or(view.shape.as_slice(), Vec::as_slice);
                let mut dims = [DimConstraint::AnyPos; 5];
                for (di, &d) in global_shape.iter().enumerate() {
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
                let tma_vp = tma_plan.views.get(&view.id);
                if view.is_output {
                    let ret_idx = u8::try_from(ret_specs.len()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("output count exceeds 255".into())
                    })?;
                    if tiled_report.reduce_add_outputs.contains(&view.id) {
                        zeroed_ret_indices.push(ret_idx);
                    }
                    let param_index = u8::try_from(params.len()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("parameter count exceeds 255".into())
                    })?;
                    if let Some(vp) = tma_vp {
                        params.push(PtxParam {
                            name: format!("tma_ret_{ret_idx}"),
                            kind: PtxParamKind::TensorMap,
                        });
                        param_roles.push(FormalParamRole::TmaOutput(ret_idx));
                        tma_expectations.push(vp.expectation(param_index)?);
                        view_storage.insert(
                            view.id,
                            ViewStorage::Tma { param_reg_idx, is_output: true, slot_idx: ret_idx },
                        );
                    } else {
                        params.push(PtxParam {
                            name: format!("p_ret_{ret_idx}"),
                            kind: PtxParamKind::Scalar(PtxType::U64),
                        });
                        param_roles.push(FormalParamRole::DeviceRet(ret_idx));
                        view_storage.insert(
                            view.id,
                            ViewStorage::Gmem { param_reg_idx, is_output: true, slot_idx: ret_idx },
                        );
                    }
                    scalar_rules.push(ScalarParamRule::Any);
                    ret_specs.push(spec_buf);
                    ret_starts.push(if tma_vp.is_some() { 16 } else { start_align });
                    if let Some(in_id) = view.aliased_input {
                        ret_alias_pairs.push((in_id, ret_idx));
                    }
                } else {
                    let arg_idx = u8::try_from(arg_specs.len()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("operand count exceeds 255".into())
                    })?;
                    let param_index = u8::try_from(params.len()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("parameter count exceeds 255".into())
                    })?;
                    if let Some(vp) = tma_vp {
                        params.push(PtxParam {
                            name: format!("tma_arg_{arg_idx}"),
                            kind: PtxParamKind::TensorMap,
                        });
                        param_roles.push(FormalParamRole::TmaInput(arg_idx));
                        tma_expectations.push(vp.expectation(param_index)?);
                        view_storage.insert(
                            view.id,
                            ViewStorage::Tma { param_reg_idx, is_output: false, slot_idx: arg_idx },
                        );
                    } else {
                        params.push(PtxParam {
                            name: format!("p_arg_{arg_idx}"),
                            kind: PtxParamKind::Scalar(PtxType::U64),
                        });
                        param_roles.push(FormalParamRole::DeviceArg(arg_idx));
                        view_storage.insert(
                            view.id,
                            ViewStorage::Gmem { param_reg_idx, is_output: false, slot_idx: arg_idx },
                        );
                    }
                    scalar_rules.push(ScalarParamRule::Any);
                    arg_specs.push(spec_buf);
                    arg_starts.push(if tma_vp.is_some() { 16 } else { start_align });
                    arg_id_to_slot.insert(view.id, arg_idx);
                }
            }
            MemorySpace::Smem => {
                if let Some(&rel_off) = access_plan
                    .smem_slab_offsets
                    .get(&rime_schedule::physical_layout::SmemRegion::View(view.id))
                {
                    let off = slab_base
                        .checked_add(u32::try_from(rel_off).map_err(|_| {
                            ScheduleLowerError::SmemOverflow { needed: rel_off, limit: caps.max_smem_bytes }
                        })?)
                        .ok_or(ScheduleLowerError::SmemOverflow {
                            needed: u64::from(slab_base) + rel_off,
                            limit: caps.max_smem_bytes,
                        })?;
                    view_storage.insert(view.id, ViewStorage::Smem { offset: off, matrix: None });
                } else if products.elided_smem_views.contains(&view.id)
                    || ring_only_smem_views.contains(&view.id)
                    || auto_cp_smem_views.contains(&view.id)
                {
                    view_storage.insert(view.id, ViewStorage::Smem { offset: 0, matrix: None });
                } else {
                    let bytes = u32::try_from(view.bytes()).map_err(|_| ScheduleLowerError::SmemOverflow {
                        needed: view.bytes(),
                        limit: caps.max_smem_bytes,
                    })?;
                    if compact_tail && bytes < 4096 && !products.matrix_aligns.contains_key(&view.id) {
                        deferred_tail_views.push((view.id, bytes));
                        view_storage.insert(view.id, ViewStorage::Smem { offset: 0, matrix: None });
                    } else {
                        let off = smem
                            .tile(1, bytes.max(1), 1)
                            .map_err(|_| ScheduleLowerError::SmemOverflow {
                                needed: u64::from(smem.bytes()).saturating_add(u64::from(bytes)),
                                limit: caps.max_smem_bytes,
                            })?;
                        view_storage.insert(view.id, ViewStorage::Smem { offset: off, matrix: None });
                    }
                }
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
    for (&alias_id, &backing_id) in &shared_backing {
        let Some(&st) = view_storage.get(&backing_id) else {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "shared_backing view {alias_id} references unallocated backing view {backing_id}"
            )));
        };
        if let Some(avp) = tma_plan.views.get(&alias_id) {
            let Some(bvp) = tma_plan.views.get(&backing_id) else {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "shared_backing TMA view {alias_id} requires TMA backing view {backing_id}"
                )));
            };
            if avp.rank != bvp.rank
                || avp.data_type != bvp.data_type
                || avp.outer_rows != bvp.outer_rows
                || avp.inner_elems != bvp.inner_elems
                || avp.swizzle != bvp.swizzle
            {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "shared_backing TMA view {alias_id} box/swizzle differs from backing view {backing_id}"
                )));
            }
        }
        view_storage.insert(alias_id, st);
    }

    if dynamic_work.is_some() {
        let arg_idx = u8::try_from(arg_specs.len()).map_err(|_| {
            ScheduleLowerError::UnsupportedFeature("operand count exceeds 255".into())
        })?;
        u8::try_from(params.len())
            .map_err(|_| ScheduleLowerError::UnsupportedFeature("parameter count exceeds 255".into()))?;
        params.push(PtxParam {
            name: "p_dyn_hdr".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        param_roles.push(FormalParamRole::DeviceArg(arg_idx));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::U8),
            rank: Some(1),
            dims: [
                DimConstraint::Fixed(DYNAMIC_WORK_HEADER_BYTES as u64),
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
            ],
            same_dtype_as_arg: None,
        });
        arg_starts.push(64);
    }

    // A CTA the dynamic-work gate sends away writes none of its tiles, so no result is written whole: each starts at
    // zeros, but one that is an operand's buffer, which keeps that operand's bytes where the gate left them (and so
    // must be it).
    let gated = dynamic_work.is_some();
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
            required: gated,
        });
    }
    if gated {
        let rets = u8::try_from(ret_specs.len())
            .map_err(|_| ScheduleLowerError::UnsupportedFeature("output count exceeds 255".into()))?;
        zeroed_ret_indices =
            (0..rets).filter(|ret| !allowed_aliases.iter().any(|rule| rule.ret_index == *ret)).collect();
    }

    // Pack each producer fill's sorted view set (`BTreeSet<BufferId>`) at 16B alignment and size
    // each ring stage to the maximum live fill:
    // - Independent sequential generations (e.g. 64 KiB `A`-only then 64 KiB `B`-only in slot 0)
    //   each start at offset 0 without growing stage bytes to their sum.
    // - Any loop-carried refill (validated by `ir.rs` to hold the exact same view set on the
    //   backedge) packs to the exact same offsets regardless of producer copy order (`[Bool1, A512]`
    //   vs `[A512, Bool1]`).
    products.attach_to_storage(schedule, &mut view_storage);

    // Verify that every SMEM overlay slab view meets the physical alignment required by its
    // swizzled MMA / TMA descriptor layout (`128 B` for B128, `64 B` for B64, `32 B` for B32).
    for (&vid, &req_align) in &products.matrix_aligns {
        if let Some(ViewStorage::Smem { offset, .. }) = view_storage.get(&vid)
            && !offset.is_multiple_of(req_align)
        {
            return Err(ScheduleLowerError::OpContract(
                ScheduleContractError::SmemOverlayConflict {
                    detail: format!(
                        "SMEM view {vid} resolved offset {offset} B is not aligned to required {req_align} B"
                    ),
                },
            ));
        }
    }

    let mut ring_phys_stage_bytes: BTreeMap<u32, u64> = schedule
        .rings
        .iter()
        .map(|r| (r.id, r.bytes_per_stage.next_multiple_of(16)))
        .collect();
    let mut ring_stage_align: BTreeMap<u32, u64> = schedule
        .rings
        .iter()
        .map(|r| (r.id, 16u64))
        .collect();
    let mut cur_fill_ops: BTreeMap<(u32, u32), Vec<(usize, BufferId)>> = BTreeMap::new();
    let mut ready_slot_phys: BTreeMap<(u32, u32), BTreeMap<BufferId, u32>> = BTreeMap::new();
    let mut ring_copy_phys_view_base: BTreeMap<usize, u32> = BTreeMap::new();
    let mut consumer_ring_phys_bindings: BTreeMap<usize, BTreeMap<BufferId, u32>> = BTreeMap::new();
    let pack_fill = |rid: u32,
                     ops: &[(usize, BufferId)],
                     stage_bytes: &mut BTreeMap<u32, u64>,
                     stage_aligns: &mut BTreeMap<u32, u64>,
                     copy_bases: &mut BTreeMap<usize, u32>|
     -> Result<BTreeMap<BufferId, u32>, ScheduleLowerError> {
        let vids: BTreeSet<BufferId> = ops.iter().map(|&(_, vid)| vid).collect();
        let mut cursor = 0u64;
        let mut max_align = 16u64;
        let mut vmap = BTreeMap::new();
        for vid in vids {
            let overflow = ScheduleLowerError::SmemOverflow {
                needed: u64::MAX,
                limit: caps.max_smem_bytes,
            };
            let v_align = u64::from(products.matrix_aligns.get(&vid).copied().unwrap_or(16));
            max_align = max_align.max(v_align);
            let aligned = cursor.checked_next_multiple_of(v_align).ok_or(overflow.clone())?;
            let end = aligned.checked_add(view_by_id[&vid].bytes()).ok_or(overflow)?;
            let base32 = u32::try_from(aligned).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: aligned,
                limit: caps.max_smem_bytes,
            })?;
            vmap.insert(vid, base32);
            cursor = end;
        }
        let align_e = stage_aligns.entry(rid).or_insert(16);
        *align_e = (*align_e).max(max_align);
        let stage_need = cursor.next_multiple_of(*align_e);
        let max_s = stage_bytes.entry(rid).or_insert(0);
        *max_s = (*max_s).max(stage_need).next_multiple_of(*align_e);
        for &(c_op, vid) in ops {
            copy_bases.insert(c_op, vmap[&vid]);
        }
        Ok(vmap)
    };
    for (op_idx, op) in schedule.ops.iter().enumerate() {
        match op {
            ScheduleOp::RingAcquire { ring, slot, for_producer: true, .. } => {
                ready_slot_phys.remove(&(*ring, *slot));
                cur_fill_ops.insert((*ring, *slot), Vec::new());
            }
            ScheduleOp::AsyncCopy { dst, ring: Some(rid), slot, .. } => {
                cur_fill_ops.entry((*rid, *slot)).or_default().push((op_idx, *dst));
            }
            ScheduleOp::RingRelease { ring, slot, for_producer: true, .. } => {
                if let Some(ops) = cur_fill_ops.remove(&(*ring, *slot))
                    && !ops.is_empty()
                {
                    let vmap = pack_fill(
                        *ring,
                        &ops,
                        &mut ring_phys_stage_bytes,
                        &mut ring_stage_align,
                        &mut ring_copy_phys_view_base,
                    )?;
                    ready_slot_phys.insert((*ring, *slot), vmap);
                }
            }
            ScheduleOp::RingAcquire { ring, slot, for_producer: false, .. } => {
                if let Some(logical_bound) = access_plan.consumer_ring_bindings.get(&op_idx) {
                    let phys_map = ready_slot_phys.get(&(*ring, *slot)).ok_or_else(|| {
                        ScheduleLowerError::Emit(format!(
                            "missing physical ring layout for consumer acquire op {op_idx} ring {ring} slot {slot}"
                        ))
                    })?;
                    let mut bound = BTreeMap::new();
                    for &vid in logical_bound.keys() {
                        let off32 = phys_map.get(&vid).copied().ok_or_else(|| {
                            ScheduleLowerError::Emit(format!(
                                "consumer acquire op {op_idx} references unstaged view {vid} in ring {ring} slot {slot}"
                            ))
                        })?;
                        bound.insert(vid, off32);
                    }
                    consumer_ring_phys_bindings.insert(op_idx, bound);
                }
            }
            _ => {}
        }
    }

    let mut ring_smem: BTreeMap<u32, (u32, u32, u32, u32)> = BTreeMap::new();
    let mut tmem_rings: BTreeMap<u32, TmemRingInfo> = BTreeMap::new();
    let mut barrier_slots: BTreeMap<u32, u32> = BTreeMap::new();
    let mut barrier_specs: BTreeMap<u32, &rime_schedule::ir::BarrierSpec> = BTreeMap::new();
    for bar in &schedule.barriers {
        barrier_specs.insert(bar.id, bar);
        barrier_slots.insert(bar.id, 1);
    }
    let mut deferred_tx_ring_barriers: BTreeSet<u32> = BTreeSet::new();
    for ring in &schedule.rings {
        if ring.space == MemorySpace::Tmem {
            if !supports_tmem_ops(target)
                || ring.bytes_per_stage == 0
                || !ring.bytes_per_stage.is_multiple_of(128 * 4)
            {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TMEM ring {} requires Blackwell tcgen05 and 512B-aligned stage size, got {}",
                    ring.id, ring.bytes_per_stage
                )));
            }
            let turn_cols = (ring.bytes_per_stage / (128 * 4)) as u32;
            let total_cols = turn_cols.saturating_mul(ring.stages);
            if total_cols > tmem.columns {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TMEM ring {} requires {} cols ({} turns × {}), exceeds TmemAlloc {}",
                    ring.id, total_cols, ring.stages, turn_cols, tmem.columns
                )));
            }
            tmem_rings.insert(
                ring.id,
                TmemRingInfo {
                    stages: ring.stages,
                    turn_cols,
                    full_barrier: ring.full_barrier,
                    empty_barrier: ring.empty_barrier,
                },
            );
            for bar_id in [ring.full_barrier, ring.empty_barrier] {
                let entry = barrier_slots.entry(bar_id).or_insert(1);
                *entry = (*entry).max(ring.stages);
            }
            continue;
        }
        if ring.space != MemorySpace::Smem {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "ring {} space {:?} requires non-SMEM backend",
                ring.id, ring.space
            )));
        }
        let phys_bps_u64 = ring_phys_stage_bytes
            .get(&ring.id)
            .copied()
            .unwrap_or(ring.bytes_per_stage.next_multiple_of(16));
        let bps = u32::try_from(phys_bps_u64).map_err(|_| ScheduleLowerError::SmemOverflow {
            needed: phys_bps_u64,
            limit: caps.max_smem_bytes,
        })?;
        let off = if let Some(&rel_off) = access_plan
            .smem_slab_offsets
            .get(&rime_schedule::physical_layout::SmemRegion::Ring(ring.id))
        {
            let need_ring_bytes = phys_bps_u64.saturating_mul(u64::from(ring.stages));
            if let Some(&extent) = access_plan
                .smem_slab_extents
                .get(&rime_schedule::physical_layout::SmemRegion::Ring(ring.id))
                && need_ring_bytes > extent
            {
                return Err(ScheduleLowerError::SmemOverflow {
                    needed: need_ring_bytes,
                    limit: extent,
                });
            }
            let abs_off = slab_base
                .checked_add(u32::try_from(rel_off).map_err(|_| {
                    ScheduleLowerError::SmemOverflow { needed: rel_off, limit: caps.max_smem_bytes }
                })?)
                .ok_or(ScheduleLowerError::SmemOverflow {
                    needed: u64::from(slab_base) + rel_off,
                    limit: caps.max_smem_bytes,
                })?;
            let req_ring_align = ring_stage_align
                .get(&ring.id)
                .copied()
                .unwrap_or(16)
                .max(if tma_ring::ring_is_tma(&tma_plan, ring.id) { 128 } else { 16 });
            if !u64::from(abs_off).is_multiple_of(req_ring_align) {
                return Err(ScheduleLowerError::OpContract(
                    ScheduleContractError::SmemOverlayConflict {
                        detail: format!(
                            "SMEM ring {} resolved offset {abs_off} B is not aligned to required {req_ring_align} B",
                            ring.id
                        ),
                    },
                ));
            }
            abs_off
        } else {
            smem.tile(ring.stages, bps.max(16), 1)
                .map_err(|_| ScheduleLowerError::SmemOverflow {
                    needed: u64::from(smem.bytes())
                        .saturating_add(u64::from(ring.stages) * u64::from(bps)),
                    limit: caps.max_smem_bytes,
                })?
        };
        ring_smem.insert(ring.id, (off, bps, ring.full_barrier, ring.empty_barrier));
        for bar_id in [ring.full_barrier, ring.empty_barrier] {
            let entry = barrier_slots.entry(bar_id).or_insert(1);
            *entry = (*entry).max(ring.stages);
        }
        // Defer non-TMA ring full-barrier arrivals to `RingRelease` so producer `BarrierArrive`
        // preceding `cp.async` publishes strictly after copies finish; TMA rings use hardware
        // `mbarrier.arrive.expect_tx` + `mbarrier::complete_tx::bytes` directly.
        if !tma_ring::ring_is_tma(&tma_plan, ring.id) {
            deferred_tx_ring_barriers.insert(ring.full_barrier);
        }
    }
    if !auto_cp_loops.is_empty() {
        tma_plan.uses_ring_cycle = true;
        for acp in auto_cp_loops.values_mut() {
            let off = smem
                .tile(2, acp.stage_stride.max(16), 1)
                .map_err(|_| ScheduleLowerError::SmemOverflow {
                    needed: u64::from(smem.bytes())
                        .saturating_add(2 * u64::from(acp.stage_stride)),
                    limit: caps.max_smem_bytes,
                })?;
            acp.base_off = off;
            for c in &acp.copies {
                if let ViewStorage::Gmem { is_output, slot_idx, .. } = view_storage[&c.src] {
                    let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                    let align = &mut starts[usize::from(slot_idx)];
                    *align = (*align).max(16);
                }
            }
        }
    }
    for bar in &schedule.barriers {
        let is_tma_bar = schedule
            .rings
            .iter()
            .any(|r| r.full_barrier == bar.id && tma_ring::ring_is_tma(&tma_plan, r.id));
        if bar.track_tx_bytes && !deferred_tx_ring_barriers.contains(&bar.id) && !is_tma_bar {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "non-ring barrier {} with track_tx_bytes=true requires TMA bulk descriptor binding",
                bar.id
            )));
        }
    }

    let static_wait_bars: BTreeSet<(u32, u32)> = schedule
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| match *op {
            ScheduleOp::BarrierWait { barrier, slot, .. }
                if tma_ring::op_ring_cycle_depth(prog, i).is_none() =>
            {
                Some((barrier, slot))
            }
            _ => None,
        })
        .collect();

    // Coalesce adjacent `TcgenCommit` pairs targeting barriers with identical scope, arrival count
    // (1), slot count, multicast mask, and `(dyn_depth, stages)` (cutting redundant `UTCBAR` ops).
    let mut coalesced_tcgen_bar: BTreeMap<u32, u32> = BTreeMap::new();
    if supports_tmem_ops(target) {
        let mut arrive_count: BTreeMap<u32, u32> = BTreeMap::new();
        let mut role_tc_ops: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (oi, op) in schedule.ops.iter().enumerate() {
            if let ScheduleOp::BarrierArrive { barrier, .. } = *op {
                *arrive_count.entry(barrier).or_insert(0) += 1;
            }
            if !matches!(op, ScheduleOp::RingRelease { for_producer: false, .. }) {
                role_tc_ops.entry(op.role()).or_default().push(oi);
            }
        }
        let tc_dyn_cycle = |oi: usize, bid: u32| -> Option<(u8, u32)> {
            let dyn_d = tma_ring::op_ring_cycle_depth(prog, oi).or_else(|| {
                tma_ring::ring_for_barrier(schedule, bid)
                    .and_then(|(rid, _, is_full)| (!is_full).then(|| tma_plan.ring_cycle_depth(rid)).flatten())
            });
            dyn_d.and_then(|d| tma_ring::ring_for_barrier(schedule, bid).map(|(_, st, _)| (d, st)))
        };
        for ops in role_tc_ops.values() {
            for win in ops.windows(2) {
                let (oi1, oi2) = (win[0], win[1]);
                if let (
                    ScheduleOp::BarrierArrive { barrier: b1, scope: s1, slot: 0, tx_bytes: 0, .. },
                    ScheduleOp::BarrierArrive { barrier: b2, scope: s2, slot: 0, tx_bytes: 0, .. },
                    Some(&TileOpAttachment::TcgenCommit { cta_group: cg1, multicast_mask: m1 }),
                    Some(&TileOpAttachment::TcgenCommit { cta_group: cg2, multicast_mask: m2 }),
                ) = (
                    &schedule.ops[oi1],
                    &schedule.ops[oi2],
                    prog.op_attachment(oi1),
                    prog.op_attachment(oi2),
                ) && b1 != b2
                    && s1 == s2
                    && cg1 == cg2
                    && m1 == m2
                    && arrive_count.get(b1).copied() == Some(1)
                    && arrive_count.get(b2).copied() == Some(1)
                    && barrier_specs[b1].expected_arrivals == 1
                    && barrier_specs[b2].expected_arrivals == 1
                    && barrier_slots.get(b1) == barrier_slots.get(b2)
                    && !static_wait_bars.iter().any(|&(b, _)| b == *b1)
                    && !tma_ring::ring_for_barrier(schedule, *b1)
                        .is_some_and(|(rid, _, _)| tma_plan.ring_multicast_issuer(rid).is_some())
                    && !tma_ring::ring_for_barrier(schedule, *b2)
                        .is_some_and(|(rid, _, _)| tma_plan.ring_multicast_issuer(rid).is_some())
                    && let Some(c1) = tc_dyn_cycle(oi1, *b1)
                    && tc_dyn_cycle(oi2, *b2) == Some(c1)
                    && !coalesced_tcgen_bar.contains_key(b1)
                    && !coalesced_tcgen_bar.contains_key(b2)
                {
                    coalesced_tcgen_bar.insert(*b1, *b2);
                }
            }
        }
        // Path-compress multi-hop coalescing chains (`b1 -> b2 -> b3` => `b1 -> b3, b2 -> b3`)
        // so every victim maps directly to an allocated surviving barrier.
        let keys: Vec<u32> = coalesced_tcgen_bar.keys().copied().collect();
        for k in keys {
            let mut root = coalesced_tcgen_bar[&k];
            let mut hops = 0usize;
            while let Some(&next) = coalesced_tcgen_bar.get(&root) {
                hops += 1;
                if next == k || hops > coalesced_tcgen_bar.len() {
                    break;
                }
                root = next;
            }
            coalesced_tcgen_bar.insert(k, root);
        }
    }

    let mut barrier_offsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut barrier_parity_reg: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut total_bar_slots = 0u32;
    for bar in &schedule.barriers {
        if coalesced_tcgen_bar.contains_key(&bar.id) {
            continue;
        }
        let slots = barrier_slots.get(&bar.id).copied().unwrap_or(1);
        for s in 0..slots {
            if static_wait_bars.contains(&(bar.id, s)) {
                let pidx = barrier_parity_reg.len();
                barrier_parity_reg.insert((bar.id, s), pidx);
            }
        }
        total_bar_slots = total_bar_slots.saturating_add(slots);
    }
    // Reserve 1024B-aligned chunked staging for `Tmem -> Gmem` TMA stores (2× double-buffered
    // when multi-atom and SMEM allows, else 1× single-chunk e.g. 16 KiB for B128).
    let tmem_tma_stage: Option<(u32, u32)> = if tma_plan.tmem_tma_stage_bytes > 0 {
        let rem = smem.bytes() % 1024;
        if rem != 0 {
            smem.tile(1, 1024 - rem, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()).saturating_add(u64::from(1024 - rem)),
                limit: caps.max_smem_bytes,
            })?;
        }
        let single = tma_plan.tmem_tma_stage_bytes;
        let tail_reserve = u64::from(total_bar_slots) * 8 + 128;
        let half_smem_room = (caps.max_smem_bytes / 2).saturating_sub(1024);
        let fits_half_1 = u64::from(smem.bytes())
            .saturating_add(u64::from(single))
            .saturating_add(tail_reserve)
            <= half_smem_room;
        // Never trade away 2 CTAs/SM half-SMEM occupancy for extra TMA epilogue buffers.
        let is_64row_tma = tma_plan
            .tmem_tma_views
            .iter()
            .any(|vid| tma_plan.views.get(vid).is_some_and(|vp| vp.outer_rows == 64));
        let max_bufs = if is_64row_tma { 3u32 } else { 2u32 };
        let fits_bufs = |b: u32| -> bool {
            let need = u64::from(smem.bytes())
                .saturating_add(u64::from(single) * u64::from(b))
                .saturating_add(tail_reserve);
            need <= caps.max_smem_bytes && (!fits_half_1 || need <= half_smem_room)
        };
        let bufs = if (tma_plan.tmem_tma_multi_atom || is_64row_tma) && max_bufs >= 3 && fits_bufs(3) {
            3u32
        } else if (tma_plan.tmem_tma_multi_atom || is_64row_tma) && fits_bufs(2) {
            2u32
        } else {
            1u32
        };
        let off = smem.tile(bufs, single, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
            needed: u64::from(smem.bytes()).saturating_add(u64::from(bufs) * u64::from(single)),
            limit: caps.max_smem_bytes,
        })?;
        Some((off, bufs))
    } else {
        None
    };

    let mut reg_tma_stage: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    if tma_plan.reg_tma_stage_bytes > 0 && !tma_plan.reg_tma_roles.is_empty() {
        let rem = smem.bytes() % 1024;
        if rem != 0 {
            smem.tile(1, 1024 - rem, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()).saturating_add(u64::from(1024 - rem)),
                limit: caps.max_smem_bytes,
            })?;
        }
        let single = tma_plan.reg_tma_stage_bytes;
        let n_roles = tma_plan.reg_tma_roles.len() as u64;
        let tail_reserve = u64::from(total_bar_slots) * 8 + 128;
        let half_smem_room = (caps.max_smem_bytes / 2).saturating_sub(1024);
        let fits_half_1 = u64::from(smem.bytes())
            .saturating_add(n_roles * u64::from(single))
            .saturating_add(tail_reserve)
            <= half_smem_room;
        let fits_2 = {
            let need = u64::from(smem.bytes())
                .saturating_add(n_roles * u64::from(single) * 2)
                .saturating_add(tail_reserve);
            need <= caps.max_smem_bytes && (!fits_half_1 || need <= half_smem_room)
        };
        let bufs = if tma_plan.reg_tma_multi_atom && fits_2 { 2u32 } else { 1u32 };
        for &rid in &tma_plan.reg_tma_roles {
            let off = smem.tile(bufs, single, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()).saturating_add(u64::from(bufs) * u64::from(single)),
                limit: caps.max_smem_bytes,
            })?;
            reg_tma_stage.insert(rid, (off, bufs));
        }
    }

    let persistent_loop: Option<(usize, u32, u32, u32, u32, u64)> =
        prog.op_attachments.iter().find_map(|(&idx, att)| match att.unwrap_wrappers() {
            Some(TileOpAttachment::PersistentTileLoop {
                tiles_m,
                tiles_n,
                group_x,
                unit_ctas,
                k_tiles,
            }) => Some((idx, *tiles_m, *tiles_n, *group_x, *unit_ctas, *k_tiles)),
            _ => None,
        });
    let persistent_k_tiles = persistent_loop.map_or(0u64, |p| p.5);

    let tmem_cell_bytes = if tmem.columns == 0 {
        0u32
    } else {
        if !supports_tmem_ops(target) {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "TMEM ops require Blackwell tcgen05 target, got {target}"
            )));
        }
        if products.uses_partial_pair_sync {
            20
        } else if products.uses_tcgen {
            12
        } else {
            4
        }
    };
    let mut assign_barrier_offsets = |mut cursor: u32| {
        for bar in &schedule.barriers {
            if coalesced_tcgen_bar.contains_key(&bar.id) {
                continue;
            }
            barrier_offsets.insert(bar.id, cursor);
            let slots = barrier_slots.get(&bar.id).copied().unwrap_or(1);
            cursor = cursor.saturating_add(slots * 8);
        }
        for (&victim, &target_bar) in &coalesced_tcgen_bar {
            barrier_offsets.insert(victim, barrier_offsets[&target_bar]);
        }
    };
    let tmem_cell = if compact_tail {
        // Pack small stats views, mbarriers, and TMEM control cell tightly via one 16B-aligned
        // `SmemStorage` tail block, then round the final extent once to 128B.
        let tail_base = smem.bytes();
        let mut tail = SmemStorage::new(16)
            .map_err(|e| ScheduleLowerError::Emit(format!("tail SmemStorage init failed: {e:?}")))?;
        for (vid, bytes) in deferred_tail_views {
            let rel = tail.tile(1, bytes.max(1), 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(tail_base).saturating_add(u64::from(tail.bytes())).saturating_add(u64::from(bytes)),
                limit: caps.max_smem_bytes,
            })?;
            if let Some(ViewStorage::Smem { offset, .. }) = view_storage.get_mut(&vid) {
                *offset = tail_base + rel;
            }
        }
        if total_bar_slots > 0 && supports_mbarrier_parity(target) {
            let rel_bar = tail.tile(total_bar_slots, 8, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(tail_base) + u64::from(tail.bytes()) + u64::from(total_bar_slots) * 8,
                limit: caps.max_smem_bytes,
            })?;
            assign_barrier_offsets(tail_base + rel_bar);
        }
        let cell = if tmem_cell_bytes > 0 {
            let rel_cell = tail.tile(1, tmem_cell_bytes, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(tail_base) + u64::from(tail.bytes()) + u64::from(tmem_cell_bytes),
                limit: caps.max_smem_bytes,
            })?;
            Some(tail_base + rel_cell)
        } else {
            None
        };
        if tail.bytes() > 0 {
            smem.tile(1, tail.bytes(), 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()).saturating_add(u64::from(tail.bytes())),
                limit: caps.max_smem_bytes,
            })?;
        }
        cell
    } else {
        if total_bar_slots > 0 && supports_mbarrier_parity(target) {
            let base_bar_off = smem
                .tile(total_bar_slots, 8, 1)
                .map_err(|_| ScheduleLowerError::SmemOverflow {
                    needed: u64::from(smem.bytes()) + u64::from(total_bar_slots) * 8,
                    limit: caps.max_smem_bytes,
                })?;
            assign_barrier_offsets(base_bar_off);
        }
        if tmem_cell_bytes == 0 {
            None
        } else {
            Some(smem.tile(1, tmem_cell_bytes, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()) + u64::from(tmem_cell_bytes),
                limit: caps.max_smem_bytes,
            })?)
        }
    };
    let tmem_peer_bar_off = if persistent_loop.is_some()
        && tmem.columns != 0
        && tmem.group == 2
        && tmem_rings.is_empty()
        && supports_mbarrier_parity(target)
    {
        Some(smem.tile(1, 8, 1).map_err(|_| ScheduleLowerError::SmemOverflow {
            needed: u64::from(smem.bytes()) + 8,
            limit: caps.max_smem_bytes,
        })?)
    } else {
        None
    };

    // Reuse ONE shared SMEM staging buffer across sequential wide (`N > 128`) `ReleaseBeforeStore` drains.
    let rbs_shared_stage_off = if let Some(max_rbs_bytes) =
        products.rbs_smem_stage_bytes.values().copied().max()
    {
        Some(
            smem.tile(1, max_rbs_bytes.max(1), 1).map_err(|_| ScheduleLowerError::SmemOverflow {
                needed: u64::from(smem.bytes()).saturating_add(u64::from(max_rbs_bytes)),
                limit: caps.max_smem_bytes,
            })?,
        )
    } else {
        None
    };

    // Allocate 128B-aligned second SMEM layouts (`B128_ATOM32B`) for views used in both standard
    // swizzle (K-major / non-TF32) and MN-major TF32 `tcgen05` roles (e.g. row-major `X @ X`).
    let mut atom32b_shadow_off: BTreeMap<BufferId, u32> = BTreeMap::new();
    for &vid in products.atom32b_shadow_mats.keys() {
        let bytes = u32::try_from(view_by_id[&vid].bytes()).map_err(|_| ScheduleLowerError::SmemOverflow {
            needed: view_by_id[&vid].bytes(),
            limit: caps.max_smem_bytes,
        })?;
        let off = smem.tile(1, bytes.max(1), 1).map_err(|_| ScheduleLowerError::SmemOverflow {
            needed: u64::from(smem.bytes()).saturating_add(u64::from(bytes)),
            limit: caps.max_smem_bytes,
        })?;
        atom32b_shadow_off.insert(vid, off);
    }

    let smem_bytes = smem.bytes();
    if u64::from(smem_bytes) > caps.max_smem_bytes {
        return Err(ScheduleLowerError::SmemOverflow {
            needed: u64::from(smem_bytes),
            limit: caps.max_smem_bytes,
        });
    }
    if smem_only {
        return Ok(LowerModeResult::SmemBytes(smem_bytes));
    }

    // 3. Emit PTX body.
    let mut body: Vec<String> = Vec::new();
    // Before any memory access of this kernel's, the header's too (a word of it a grid before this one may have
    // written): what the grids it depends on wrote is visible from here.
    if uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if let Some(binding) = dynamic_work {
        // Cluster-uniform idle-CTA early exit before any TMEM allocation, cluster barrier, or
        // `setmaxnreg` directive so paired 2-CTA clusters never deadlock on partial exits.
        body.push("mov.u32 %r_tmp, %ctaid.x;".into());
        let cx = schedule.cluster[0];
        if cx > 1 {
            if cx.is_power_of_two() {
                body.push(format!("and.b32 %r_tmp, %r_tmp, {};", !(cx - 1)));
            } else {
                body.push(format!("div.u32 %r_tmp, %r_tmp, {cx};"));
                body.push(format!("mul.lo.u32 %r_tmp, %r_tmp, {cx};"));
            }
        }
        body.push("ld.param.u64 %rd_a, [p_dyn_hdr];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        if binding.tile_limit_offset > 0 {
            body.push(format!("add.u64 %rd_a, %rd_a, {};", binding.tile_limit_offset));
        }
        body.push("ld.global.u32 %r_off, [%rd_a];".into());
        body.push("setp.lt.u32 %p_done, %r_tmp, %r_off;".into());
        body.push("@%p_done bra L_DYN_ACTIVE;".into());
        body.push("ret;".into());
        body.push("L_DYN_ACTIVE:".into());
    }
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
    let uses_sub_wg = prog.op_attachments.values().any(|a| a.sub_wg().is_some());
    let uses_grid_coords = schedule.grid != [1, 1, 1]
        || prog.grid_remap != GridRemap::Identity
        || persistent_loop.is_some()
        || prog.tile_maps.iter().any(|tm| {
            tm.mappings
                .iter()
                .any(|m| matches!(m.source, TileIndexSource::Grid(_)))
        });
    if uses_grid_coords {
        emit_grid_remap_prologue(&mut body, schedule.grid, prog.grid_remap);
    }
    for view in &schedule.views {
        if shared_backing.contains_key(&view.id) {
            continue;
        }
        match view_storage.get(&view.id).copied() {
            Some(ViewStorage::Gmem { param_reg_idx, is_output, slot_idx }) => {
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
            Some(ViewStorage::Tma { param_reg_idx, is_output, slot_idx }) => {
                let tname = if is_output {
                    format!("tma_ret_{slot_idx}")
                } else {
                    format!("tma_arg_{slot_idx}")
                };
                body.push(format!("mov.u64 %rd_buf{param_reg_idx}, {tname};"));
                body.push(format!(
                    "cvta.param.u64 %rd_buf{param_reg_idx}, %rd_buf{param_reg_idx};"
                ));
            }
            _ => {}
        }
    }
    if smem_bytes > 0 {
        body.push("mov.u64 %rd_smem, smem_sched;".into());
        body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    }
    let fuse_prologue_tmem_sync = tmem_cell.is_some()
        && cluster_ctas > 1
        && supports_mbarrier_parity(target)
        && matches!(schedule.ops.first(), Some(ScheduleOp::BarrierInit { .. }));
    let mut deferred_tmem_load_slot: Option<u32> = None;
    if let Some(cell) = tmem_cell {
        body.push("setp.lt.u32 %p_r0, %r_tid, 32;".into());
        let slot = if products.uses_partial_pair_sync {
            cell + 16
        } else if products.uses_tcgen {
            cell + 8
        } else {
            cell
        };
        body.push(format!("add.u32 %r_saddr, %r_smem, {slot};"));
        super::mma::emit_tmem_alloc(
            &mut body, u32::from(tmem.group), "%p_r0", "L_TMEM_READY", "%r_saddr", tmem.columns,
        );
        products.init_tcgen(&mut body, cell, fuse_prologue_tmem_sync);
        if let Some(peer_bar_off) = tmem_peer_bar_off {
            body.push("mov.u32 %r_bpar_tm, 0;".into());
            body.push("setp.eq.u32 %p_r0, %r_tid, 0;".into());
            body.push("@!%p_r0 bra L_TPBAR_INIT_DONE;".into());
            body.push(format!("add.u32 %r_bar, %r_smem, {peer_bar_off};"));
            emit_mbar_init(&mut body, "%r_bar", "2", Some("%p_leader"));
            emit_mbar_init(&mut body, "%r_bar", "1", Some("!%p_leader"));
            body.push("L_TPBAR_INIT_DONE:".into());
            if !fuse_prologue_tmem_sync {
                emit_fence_mbarrier_init_cluster(&mut body);
                emit_cluster_barrier(&mut body);
            }
        }
        if fuse_prologue_tmem_sync {
            deferred_tmem_load_slot = Some(slot);
        } else {
            if !(products.uses_tcgen && products.uses_cta_group_2) && tmem_peer_bar_off.is_none() {
                emit_bar_sync(&mut body, 0);
            }
            body.push("ld.shared.u32 %r_tmem, [%r_saddr];".into());
        }
    }

    {
        let mut loop_depth = 0usize;
        for (op_idx, op) in schedule.ops.iter().enumerate() {
            match op {
                ScheduleOp::LoopStart { .. } => loop_depth += 1,
                ScheduleOp::LoopEnd { .. } => loop_depth = loop_depth.saturating_sub(1),
                _ => {
                    if let Some(TileOpAttachment::ProductAccum {
                        accumulate_after_first: true,
                        ..
                    }) = prog.op_attachment(op_idx)
                        && loop_depth == 0
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: ProductAccum accumulate_after_first requires an enclosing loop"
                        )));
                    }
                }
            }
        }
    }
    for (&op_idx, att) in &prog.op_attachments {
        if matches!(att.unwrap_wrappers(), Some(TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore))) {
            let is_tmem_drain = matches!(
                schedule.ops.get(op_idx),
                Some(ScheduleOp::AsyncCopy { src, .. })
                    if view_by_id[src].space == MemorySpace::Tmem
                        || products.is_fused_tcgen_direct_copy(op_idx)
            );
            if !is_tmem_drain {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "op {op_idx}: DrainMode::ReleaseBeforeStore requires a TMEM AsyncCopy drain"
                )));
            }
        }
    }

    // Validate Hopper/Blackwell warpgroup `setmaxnreg.{dec,inc}` budgets (PTX §9.7.21.5):
    // partition contiguous 128-thread WG spans first (allowing warp-aligned sub-roles inside a
    // single WG such as 512t 144/144/144/80 or 384t 232/232/40), validate uniform `reg_target`
    // across all sub-roles of each 128t WG, verify balanced dec >= inc > 0 against the entry budget,
    // emit convergent `setmaxnreg` per WG then warp-local sub-role dispatch, and keep terminal
    // paths permanently disjoint (zero C7507 rejoin).
    struct WgRegGroup {
        start: u32,
        end: u32,
        delta: Option<(bool, u32)>,
        roles: Vec<u32>,
    }
    let any_reg_target = schedule.roles.iter().any(|r| r.reg_target.is_some());
    let mut wg_setmaxnreg_groups: Vec<WgRegGroup> = Vec::new();
    let mut emits_setmaxnreg = false;
    let half_smem_room = (caps.max_smem_bytes / 2).saturating_sub(1024);
    let half_smem_tmem_ok = cluster_ctas == 1
        && total_threads <= 512
        && u64::from(smem_bytes) <= half_smem_room
        && tmem.columns <= 256;
    let mut min_ctas_per_sm: Option<u32> = None;
    if any_reg_target {
        if !supports_mbarrier_parity(target) {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "setmaxnreg requires sm_90+, got {target}"
            )));
        }
        if schedule.roles.len() < 2 {
            return Err(ScheduleLowerError::UnsupportedFeature(
                "setmaxnreg requires at least 2 roles".into(),
            ));
        }
        let covered_threads: u32 = schedule.roles.iter().map(|r| r.threads).sum();
        if covered_threads != total_threads
            || !total_threads.is_multiple_of(128)
            || total_threads > 1024
        {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "setmaxnreg requires all {total_threads} CTA threads (128-aligned, <=1024) assigned to roles, got {covered_threads}"
            )));
        }
        let req_reg_total: u64 = schedule
            .roles
            .iter()
            .map(|r| u64::from(r.threads) * u64::from(r.reg_target.unwrap_or(128)))
            .sum();
        let target_ctas = if half_smem_tmem_ok && req_reg_total * 2 <= caps.max_sm_registers {
            2u32
        } else {
            1u32
        };
        let entry_regs = (((caps.max_sm_registers / (u64::from(target_ctas) * u64::from(total_threads)))
            .min(248) as u32)
            / 8)
            * 8;
        if entry_regs < 24 {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "entry register budget {entry_regs} below setmaxnreg minimum 24"
            )));
        }
        // Group roles by contiguous 128-thread WG spans (`[wg_start, wg_end)`).
        let mut by_wg: BTreeMap<(u32, u32), (u32, Vec<u32>)> = BTreeMap::new();
        for r in &schedule.roles {
            let ctx = role_of(r.id);
            if ctx.span.threads < 32
                || !ctx.span.start.is_multiple_of(32)
                || !ctx.span.threads.is_multiple_of(32)
            {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "role {} setmaxnreg requires warp-aligned span >= 32 threads, got [{}, {})",
                    r.id, ctx.span.start, ctx.span.end
                )));
            }
            let whole_wg = ctx.span.start.is_multiple_of(128) && ctx.span.threads.is_multiple_of(128);
            let same_wg = (ctx.span.start / 128) == ((ctx.span.end - 1) / 128);
            if !whole_wg && !same_wg {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "role {} span [{}, {}) straddles a 128-thread warpgroup boundary",
                    r.id, ctx.span.start, ctx.span.end
                )));
            }
            let regs = r.reg_target.unwrap_or(entry_regs);
            if !(24..=256).contains(&regs) || !regs.is_multiple_of(8) {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "role {} reg_target={regs} must be 24..=256 and multiple of 8",
                    r.id
                )));
            }
            let key = if whole_wg {
                (ctx.span.start, ctx.span.end)
            } else {
                let wg_base = (ctx.span.start / 128) * 128;
                (wg_base, wg_base + 128)
            };
            let entry = by_wg.entry(key).or_insert_with(|| (regs, Vec::new()));
            if entry.0 != regs {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "sub-roles in warpgroup [{}, {}) disagree on reg_target ({} vs {regs})",
                    key.0, key.1, entry.0
                )));
            }
            entry.1.push(r.id);
        }
        let mut total_dec = 0u64;
        let mut total_inc = 0u64;
        let mut any_delta = false;
        for ((wg_start, wg_end), (regs, rids)) in by_wg {
            let wg_threads = wg_end - wg_start;
            let covered_wg: u32 = rids.iter().map(|&id| role_of(id).span.threads).sum();
            if covered_wg != wg_threads {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "warpgroup [{wg_start}, {wg_end}) sub-roles cover {covered_wg} != {wg_threads} threads"
                )));
            }
            let delta = if regs < entry_regs {
                total_dec += u64::from(wg_threads) * u64::from(entry_regs - regs);
                any_delta = true;
                Some((false, regs))
            } else if regs > entry_regs {
                total_inc += u64::from(wg_threads) * u64::from(regs - entry_regs);
                any_delta = true;
                Some((true, regs))
            } else {
                None
            };
            wg_setmaxnreg_groups.push(WgRegGroup {
                start: wg_start,
                end: wg_end,
                delta,
                roles: rids,
            });
        }
        if any_delta {
            if total_dec == 0 || total_inc > total_dec {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "setmaxnreg budget must balance dec ({total_dec}) >= inc ({total_inc}) against entry={entry_regs} at minnctapersm={target_ctas}"
                )));
            }
            emits_setmaxnreg = true;
            min_ctas_per_sm = Some(target_ctas);
        }
    } else if supports_tmem_ops(target)
        && half_smem_tmem_ok
        && tmem.columns > 0
        && products.max_tmem_drain_regs.saturating_add(40) <= 65_536 / (2 * total_threads.max(1))
    {
        min_ctas_per_sm = Some(2);
    } else if supports_tmem_ops(target)
        && tmem.columns > 0
        && u64::from(smem_bytes) > half_smem_room
    {
        // Dynamic SMEM alone exceeds half-SM capacity (at most 1 CTA/SM can be resident); emit
        // `.minnctapersm 1` so `ptxas` does not spill registers chasing unattainable occupancy.
        min_ctas_per_sm = Some(1);
    }

    let mut has_in_role_tmem_dealloc = false;
    let emit_segments: Vec<(Option<u32>, Vec<usize>)> = if emits_setmaxnreg {
        let pe = schedule
            .ops
            .iter()
            .take_while(|op| matches!(op, ScheduleOp::BarrierInit { .. } | ScheduleOp::TmemAlloc { .. }))
            .count();
        let mut ep_start = schedule.ops.len();
        while ep_start > pe
            && matches!(
                schedule.ops[ep_start - 1],
                ScheduleOp::TmemDealloc { .. } | ScheduleOp::ClusterPeerRelease { .. }
            )
        {
            ep_start -= 1;
        }
        // Identify top-level multi-role loops (`LoopStart..LoopEnd`) so each participating role
        // receives its own copy of the loop envelope while preserving strict non-nested role checks.
        let mut loop_pairs: Vec<(usize, usize, bool)> = Vec::new();
        let mut loop_stack: Vec<(usize, u32, bool)> = Vec::new();
        for (idx, op) in schedule.ops[pe..ep_start].iter().enumerate() {
            let op_idx = pe + idx;
            match op {
                ScheduleOp::TmemDealloc { role, .. }
                    if role_of(*role).span.start == 0 && schedule.cta_group == 1 =>
                {
                    has_in_role_tmem_dealloc = true;
                }
                ScheduleOp::BarrierInit { .. }
                | ScheduleOp::RematBarrier { .. }
                | ScheduleOp::TmemAlloc { .. }
                | ScheduleOp::TmemDealloc { .. }
                | ScheduleOp::ClusterPeerRelease { .. } => {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "op {op_idx}: CTA-wide op cannot follow setmaxnreg role split"
                    )));
                }
                ScheduleOp::LoopStart { role, .. } => {
                    let is_pers = persistent_loop.is_some_and(|p| p.0 == op_idx);
                    let in_pers = loop_stack.len() == 1
                        && persistent_loop.is_some_and(|p| p.0 == loop_stack[0].0);
                    if let Some(&(_, lr, cross)) = loop_stack.last()
                        && !in_pers
                        && (cross || lr != *role)
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: nested loop across distinct roles ({lr} -> {role}) unsupported with setmaxnreg"
                        )));
                    }
                    loop_stack.push((op_idx, *role, is_pers));
                }
                ScheduleOp::LoopEnd { role, .. } => {
                    let Some((ls, lr, cross)) = loop_stack.pop() else {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: unbalanced LoopEnd with setmaxnreg"
                        )));
                    };
                    if lr != *role {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: loop across distinct roles unsupported with setmaxnreg"
                        )));
                    }
                    if cross {
                        loop_pairs.push((ls, op_idx, true));
                    }
                }
                _ => {
                    let stack_len = loop_stack.len();
                    let in_pers_inner = stack_len == 2
                        && persistent_loop.is_some_and(|p| p.0 == loop_stack[0].0);
                    if let Some(&mut (ls, lr, ref mut cross)) = loop_stack.last_mut()
                        && lr != op.role()
                    {
                        // Top-level producer/consumer loop (or inner loop nested directly inside
                        // `PersistentTileLoop`) spanning disjoint roles is supported when
                        // synchronized by `RingCycle` / TMA / explicit mbarriers.
                        if ((stack_len == 1 || in_pers_inner)
                            && (ls + 1..ep_start).any(|j| {
                                tma_ring::op_ring_cycle_depth(prog, j).is_some()
                                    || matches!(
                                        schedule.ops[j],
                                        ScheduleOp::BarrierArrive { .. } | ScheduleOp::BarrierWait { .. }
                                    )
                            }))
                            || (stack_len == 1 && persistent_loop.is_some_and(|p| p.0 == ls))
                        {
                            *cross = true;
                        } else {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "op {op_idx}: cross-role loop body unsupported with setmaxnreg"
                            )));
                        }
                    }
                }
            }
            if let Some(&(bar, _, _, prod_role)) = access_plan.ring_full_flushes.get(&op_idx)
                && prod_role != op.role()
                && !schedule
                    .rings
                    .iter()
                    .any(|r| {
                        r.full_barrier == bar
                            && (tma_ring::ring_is_tma(&tma_plan, r.id)
                                || tmem_rings.contains_key(&r.id))
                    })
            {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "op {op_idx}: cross-role deferred ring flush unsupported with setmaxnreg"
                )));
            }
        }
        let cross_loop_bounds: BTreeMap<usize, usize> =
            loop_pairs.iter().map(|&(ls, le, _)| (ls, le)).collect();
        let cross_loop_ends: BTreeMap<usize, usize> =
            loop_pairs.iter().map(|&(ls, le, _)| (le, ls)).collect();
        let mut segs = Vec::with_capacity(1 + schedule.roles.len());
        segs.push((None, (0..pe).collect()));
        for r in &schedule.roles {
            let mut ops_for_role = Vec::new();
            for i in pe..ep_start {
                if let Some(&le) = cross_loop_bounds.get(&i) {
                    if (i + 1..le).any(|j| schedule.ops[j].role() == r.id) {
                        ops_for_role.push(i);
                    }
                } else if let Some(&ls) = cross_loop_ends.get(&i) {
                    if (ls + 1..i).any(|j| schedule.ops[j].role() == r.id) {
                        ops_for_role.push(i);
                    }
                } else if schedule.ops[i].role() == r.id {
                    ops_for_role.push(i);
                }
            }
            segs.push((Some(r.id), ops_for_role));
        }
        segs
    } else {
        vec![(None, (0..schedule.ops.len()).collect())]
    };

    let (
        mut used_hook,
        mut used_zmr_u64,
        mut used_softmax,
        mut used_tc_mma,
        mut used_vec_cp,
        mut used_cluster_warp_arrive,
        mut used_h_pair,
    ) = (false, false, false, false, false, false, false);
    let mut max_tmem_st_regs = 0u32;
    let mut product_exec_kinds: BTreeMap<usize, ProductExecKind> = BTreeMap::new();
    let mut copy_exec_kinds: BTreeMap<usize, CopyExecKind> = BTreeMap::new();

    let ring_specs: BTreeMap<u32, &rime_schedule::ir::RingSpec> =
        schedule.rings.iter().map(|r| (r.id, r)).collect();
    // Derive per-barrier warp-level arrival granularity: when every `BarrierArrive` targeting a
    // cluster barrier is a plain (non-TMA, non-TcgenCommit, non-multicast, non-TMEM-ring) arrival
    // from a multi-warp role of uniform warp count `w > 1`, lower each warp with `bar.warp.sync`
    // + lane-0 arrival (zero WG-wide `barrier.sync`) and scale `mbarrier.init` by `w`.
    let mut warp_arrive_barriers: BTreeMap<u32, u32> = BTreeMap::new();
    {
        let mut bar_warps: BTreeMap<u32, Option<u32>> = BTreeMap::new();
        for (oi, op) in schedule.ops.iter().enumerate() {
            if let ScheduleOp::BarrierArrive { barrier, role, .. } = *op {
                let is_tc = matches!(prog.op_attachment(oi), Some(TileOpAttachment::TcgenCommit { .. }));
                let is_tma_full = tma_ring::ring_for_barrier(schedule, barrier)
                    .is_some_and(|(rid, _, is_full)| is_full && tma_ring::ring_is_tma(&tma_plan, rid));
                let is_mcast_empty = tma_ring::ring_for_barrier(schedule, barrier)
                    .is_some_and(|(rid, _, is_full)| !is_full && tma_plan.ring_multicast_issuer(rid).is_some());
                let is_tmem_ring_bar = tmem_rings
                    .values()
                    .any(|tr| tr.full_barrier == barrier || tr.empty_barrier == barrier);
                let is_hopper_2wg_tma = target == TargetSm::Sm90a
                    && role_of(role).span.threads == 256
                    && role_of(role).span.start.is_multiple_of(128)
                    && tma_ring::ring_for_barrier(schedule, barrier)
                        .is_some_and(|(rid, _, is_full)| !is_full && tma_ring::ring_is_tma(&tma_plan, rid));
                let is_auto_tcgen_empty = products.uses_tcgen
                    && barrier_specs[&barrier].expected_arrivals == 1
                    && tma_ring::ring_for_barrier(schedule, barrier).is_some_and(|(rid, _, is_full)| {
                        !is_full && role_of(ring_specs[&rid].consumer_role).span.start == products.tcgen_issuer_tid
                    });
                let is_def_tx = deferred_tx_ring_barriers.contains(&barrier);
                let sp = role_of(role).span;
                let eff_threads = if prog.op_sub_wg(oi).is_some() { 128 } else { sp.threads };
                let w = if !is_tc
                    && !is_tma_full
                    && !is_mcast_empty
                    && !is_tmem_ring_bar
                    && !is_hopper_2wg_tma
                    && !is_auto_tcgen_empty
                    && !is_def_tx
                    && eff_threads >= 32
                    && (eff_threads > 32 || cluster_ctas > 1)
                    && eff_threads.is_multiple_of(32)
                    && barrier_specs[&barrier].scope == Scope::Cluster
                {
                    Some(eff_threads / 32)
                } else {
                    None
                };
                match bar_warps.get(&barrier).copied() {
                    None => {
                        bar_warps.insert(barrier, w);
                    }
                    Some(prev) if prev == w => {}
                    Some(_) => {
                        bar_warps.insert(barrier, None);
                    }
                }
            }
        }
        for (bid, w) in bar_warps {
            if let Some(warps) = w {
                warp_arrive_barriers.insert(bid, warps);
            }
        }
    }
    // Centralize named hardware barrier ID allocation (`0` = CTA-wide `bar.sync 0`,
    // `1..=schedule.roles.len()` = per-role `emit_role_sync`) so concurrent `(role, wg)` SubWg
    // arrives, per-role 256t `Reg -> GMEM` TMA staging, and CTA-wide TMEM exit cleanup always
    // receive strictly disjoint barrier IDs within hardware's 16-barrier space (`0..=15`).
    let mut next_named_bar = u32::try_from(schedule.roles.len() + 1).map_err(|_| {
        ScheduleLowerError::UnsupportedFeature("role barrier id overflow".into())
    })?;
    let mut alloc_named_bar = |what: &str| -> Result<u32, ScheduleLowerError> {
        if next_named_bar > 15 {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "{what} requires a spare named barrier (<= 15; hardware provides 0..=15)"
            )));
        }
        let id = next_named_bar;
        next_named_bar += 1;
        Ok(id)
    };
    let mut sub_wg_arrive_bars: BTreeMap<(u32, u8), u32> = BTreeMap::new();
    for (oi, op) in schedule.ops.iter().enumerate() {
        if let ScheduleOp::BarrierArrive { barrier, role, .. } = *op
            && !deferred_tx_ring_barriers.contains(&barrier)
            && !coalesced_tcgen_bar.contains_key(&barrier)
            && !warp_arrive_barriers.contains_key(&barrier)
            && !matches!(prog.op_attachment(oi), Some(TileOpAttachment::TcgenCommit { .. }))
            && let Some(wg) = prog.op_sub_wg(oi)
            && !sub_wg_arrive_bars.contains_key(&(role, wg))
        {
            let id = alloc_named_bar("SubWg BarrierArrive")?;
            sub_wg_arrive_bars.insert((role, wg), id);
        }
    }
    let mut reg_tma_wg_bars: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    for &role in reg_tma_stage.keys() {
        if role_of(role).span.threads == 256 {
            let b0 = alloc_named_bar("256t per-WG Reg -> GMEM TMA store")?;
            let b1 = alloc_named_bar("256t per-WG Reg -> GMEM TMA store")?;
            reg_tma_wg_bars.insert(role, (b0, b1));
        }
    }
    let tmem_dealloc_bar: Option<u32> = if emits_setmaxnreg && tmem.columns != 0 && !has_in_role_tmem_dealloc {
        Some(alloc_named_bar("TMEM exit cleanup")?)
    } else {
        None
    };
    // Identify `Scope::Cluster` warp-arrived barriers eligible for PTX 8.6+ directional restricted
    // release + `.relaxed.cluster` arrival (zero `MEMBAR.ALL.GPU`), excluding barriers preceded
    // by an explicit `ProxyFence { scope: Scope::Cluster }` in the same role.
    let mut restricted_cluster_bars: BTreeSet<u32> = BTreeSet::new();
    if supports_tmem_ops(target) && cluster_ctas > 1 {
        let mut cluster_fenced_bars: BTreeSet<u32> = BTreeSet::new();
        for (_, seg_ops) in &emit_segments {
            let mut prev_cluster_fence = false;
            for &oi in seg_ops {
                match schedule.ops[oi] {
                    ScheduleOp::ProxyFence { scope: Scope::Cluster, .. } => {
                        prev_cluster_fence = true;
                    }
                    ScheduleOp::BarrierArrive { barrier, scope: Scope::Cluster, .. } => {
                        if prev_cluster_fence {
                            cluster_fenced_bars.insert(barrier);
                        }
                        prev_cluster_fence = false;
                    }
                    _ => {
                        prev_cluster_fence = false;
                    }
                }
            }
        }
        for &bid in warp_arrive_barriers.keys() {
            if barrier_specs[&bid].scope == Scope::Cluster && !cluster_fenced_bars.contains(&bid) {
                restricted_cluster_bars.insert(bid);
            }
        }
    }
    // Hoist `TileOpAttachment::LoopReuseWait { loop_depth, before_view }` waits to immediately
    // precede the enclosing role's first op inside that loop writing `before_view`, guarded by
    // the waiting role (when non-disjoint), role-local sub-WG (when present), and
    // `ord >= 1` (`%rd_lp{loop_depth} > 0`) so iteration 0 never stalls on a prior lap.
    type ReuseWaitEntry = (u32, u32, Scope, u8, Option<u8>);
    let mut reuse_waits_before: BTreeMap<(usize, usize), Vec<ReuseWaitEntry>> = BTreeMap::new();
    let mut skipped_reuse_waits: BTreeSet<usize> = BTreeSet::new();
    for (s_idx, (s_role, seg_ops)) in emit_segments.iter().enumerate() {
        let mut lstack_r: Vec<(usize, Vec<usize>)> = Vec::new();
        for &oi in seg_ops {
            match schedule.ops[oi] {
                ScheduleOp::LoopStart { .. } => {
                    lstack_r.push((lstack_r.len(), Vec::new()));
                }
                ScheduleOp::LoopEnd { .. } => {
                    if let Some((depth_now, body_ops)) = lstack_r.pop() {
                        for &w_oi in &body_ops {
                            if let ScheduleOp::BarrierWait { barrier, scope, .. } = schedule.ops[w_oi]
                                && let Some(&TileOpAttachment::LoopReuseWait { loop_depth, before_view }) =
                                    prog.op_attachment(w_oi)
                                && usize::from(loop_depth) == depth_now
                            {
                                let w_role = s_role.unwrap_or_else(|| schedule.ops[w_oi].role());
                                let target_oi = body_ops.iter().copied().find(|&cand| {
                                    s_role.unwrap_or_else(|| schedule.ops[cand].role()) == w_role
                                        && (product::op_touches_view(&schedule.ops[cand], before_view).1
                                            || prog
                                                .op_attachments
                                                .get(&cand)
                                                .is_some_and(|a| product::attachment_touches(a, before_view).1))
                                });
                                let Some(target_oi) = target_oi else {
                                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                        "LoopReuseWait op {w_oi} (role {w_role}, depth {loop_depth}) found no write to view {before_view} in the same role and loop"
                                    )));
                                };
                                reuse_waits_before
                                    .entry((s_idx, target_oi))
                                    .or_default()
                                    .push((w_role, barrier, scope, loop_depth, prog.op_sub_wg(w_oi)));
                                skipped_reuse_waits.insert(w_oi);
                            }
                        }
                    }
                }
                _ => {
                    if let Some((_, body_ops)) = lstack_r.last_mut() {
                        body_ops.push(oi);
                    }
                }
            }
        }
    }
    for (&w_oi, raw_att) in &prog.op_attachments {
        if let Some(TileOpAttachment::LoopReuseWait { loop_depth, before_view }) = raw_att.unwrap_wrappers()
            && !skipped_reuse_waits.contains(&w_oi)
        {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "LoopReuseWait op {w_oi} (depth {loop_depth}, before_view {before_view}) was not hoisted into an enclosing loop"
            )));
        }
    }
    // Persistent wave-overlap (`cp.async.bulk.wait_group.read N-1` without in-loop `wait_group 0`)
    // is only sound when a TMA drain op is the sole user of its staging buffer in that top-level
    // `depth == 0` loop, no other op in that loop consumes its GMEM destination, and (for CTA-shared
    // `tmem_tma_stage`) no other disjoint `setmaxnreg` segment concurrently uses `tmem_tma_stage`.
    let mut tmem_tma_segments: BTreeSet<usize> = BTreeSet::new();
    for (s_idx, (_, seg_ops)) in emit_segments.iter().enumerate() {
        for &oi in seg_ops {
            if let ScheduleOp::AsyncCopy { src, dst, .. } = schedule.ops[oi]
                && matches!(prog.op_attachment(oi), Some(TileOpAttachment::TmaTransfer { .. }))
                && matches!(view_storage.get(&src), Some(ViewStorage::Tmem))
                && matches!(view_storage.get(&dst), Some(ViewStorage::Tma { .. }))
            {
                tmem_tma_segments.insert(s_idx);
            }
        }
    }
    let mut allow_tmem_tma_overlap: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut allow_reg_tma_overlap: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (s_idx, (s_role, seg_ops)) in emit_segments.iter().enumerate() {
        let mut lstack_o: Vec<(usize, Vec<usize>)> = Vec::new();
        for &oi in seg_ops {
            match schedule.ops[oi] {
                ScheduleOp::LoopStart { .. } => lstack_o.push((lstack_o.len(), Vec::new())),
                ScheduleOp::LoopEnd { .. } => {
                    if let Some((depth_now, body_ops)) = lstack_o.pop()
                        && depth_now == 0
                    {
                        let mut tmem_tma_ops: Vec<(usize, BufferId)> = Vec::new();
                        let mut reg_tma_by_role: BTreeMap<u32, Vec<(usize, BufferId)>> = BTreeMap::new();
                        for &cand in &body_ops {
                            if let ScheduleOp::AsyncCopy { src, dst, .. } = schedule.ops[cand]
                                && matches!(prog.op_attachment(cand), Some(TileOpAttachment::TmaTransfer { .. }))
                                && matches!(view_storage.get(&dst), Some(ViewStorage::Tma { .. }))
                            {
                                let cand_role = s_role.unwrap_or_else(|| schedule.ops[cand].role());
                                if matches!(view_storage.get(&src), Some(ViewStorage::Tmem)) {
                                    tmem_tma_ops.push((cand, dst));
                                } else if products.reg_drain_copies.contains_key(&cand)
                                    || products.fused_loops.iter().any(|fl| fl.direct_copy_op == Some(cand))
                                {
                                    reg_tma_by_role.entry(cand_role).or_default().push((cand, dst));
                                }
                            }
                        }
                        let dst_is_untouched = |op_self: usize, dst: BufferId| -> bool {
                            body_ops.iter().all(|&other| {
                                other == op_self
                                    || (product::op_touches_view(&schedule.ops[other], dst) == (false, false)
                                        && !prog
                                            .op_attachments
                                            .get(&other)
                                            .is_some_and(|a| product::attachment_touches(a, dst) != (false, false)))
                            })
                        };
                        if tmem_tma_ops.len() == 1 && tmem_tma_segments.len() == 1 {
                            let (cand, dst) = tmem_tma_ops[0];
                            if dst_is_untouched(cand, dst) {
                                allow_tmem_tma_overlap.insert((s_idx, cand));
                            }
                        }
                        for ops_for_role in reg_tma_by_role.values() {
                            if ops_for_role.len() == 1 {
                                let (cand, dst) = ops_for_role[0];
                                if dst_is_untouched(cand, dst) {
                                    allow_reg_tma_overlap.insert((s_idx, cand));
                                }
                            }
                        }
                    }
                }
                _ => {
                    if let Some((_, top_ops)) = lstack_o.first_mut() {
                        top_ops.push(oi);
                    }
                }
            }
        }
    }
    let fused_by_product: BTreeMap<usize, product::FusedKLoop> =
        products.fused_loops.iter().map(|&fl| (fl.product_op, fl)).collect();
    let fused_by_end: BTreeMap<usize, product::FusedKLoop> =
        products.fused_loops.iter().map(|&fl| (fl.loop_end_op, fl)).collect();
    let fused_by_direct_copy: BTreeMap<usize, product::FusedKLoop> = products
        .fused_loops
        .iter()
        .filter_map(|&fl| fl.direct_copy_op.map(|c| (c, fl)))
        .collect();

    struct PendingTcgen {
        cta_group: u8,
        role_ctx: RoleCtx,
        tag: String,
        input_views: BTreeSet<BufferId>,
        ring_slots: BTreeSet<(u32, u32)>,
        acc_view: BufferId,
        lhs_tmem: Option<rime_schedule::ir::TmemSliceBinding>,
        acc_tmem: Option<rime_schedule::ir::TmemSliceBinding>,
    }
    struct PendingWgmma {
        input_views: BTreeSet<BufferId>,
        ring_slots: BTreeSet<(u32, u32)>,
        acc_view: BufferId,
        /// RS-form register `lhs` view (`MemorySpace::Reg`); PTX §9.7.14.5.12 forbids ANY read or
        /// write of RS-A registers while the `wgmma` group is still in flight.
        rs_a_view: Option<BufferId>,
        /// Bitmask of participating sub-WGs inside a multi-WG role (`0` = all WGs in the role).
        wg_mask: u8,
    }
    let mut hazards = RoleSmemHazards {
        async_proxy: supports_mbarrier_parity(target),
        ..RoleSmemHazards::default()
    };
    for (&vid, st) in &view_storage {
        if let ViewStorage::Smem { offset, .. } = *st {
            let len = u32::try_from(view_by_id[&vid].bytes()).unwrap_or(u32::MAX);
            hazards.phys_ranges.insert(vid, (offset, offset.saturating_add(len)));
        }
    }
    let conflicts_pending = |input_views: &BTreeSet<BufferId>,
                             ring_slots: &BTreeSet<(u32, u32)>,
                             acc_view: BufferId,
                             lhs_tmem: Option<rime_schedule::ir::TmemSliceBinding>,
                             acc_tmem: Option<rime_schedule::ir::TmemSliceBinding>,
                             op_idx: usize,
                             op: &ScheduleOp,
                             att: Option<&TileOpAttachment>,
                             hz: &RoleSmemHazards|
     -> bool {
        let att_hit = |v: BufferId| -> (bool, bool) {
            att.map_or((false, false), |a| product::attachment_touches(a, v))
        };
        let input_aliases = |v: BufferId| input_views.iter().any(|&iv| hz.aliases(iv, v));
        // Physical TMEM column conflict check across different BufferIds sharing one TmemAlloc.
        if let Some(&op_tb) = access_plan.tmem_bindings.get(&op_idx) {
            let is_tmem_write = matches!(op, ScheduleOp::Product { .. })
                || matches!(op, ScheduleOp::AsyncCopy { dst, .. } if view_by_id.get(dst).is_some_and(|v| v.space == MemorySpace::Tmem));
            if acc_tmem.is_some_and(|b| b.overlaps_physical(op_tb))
                || (is_tmem_write && lhs_tmem.is_some_and(|b| b.overlaps_physical(op_tb)))
            {
                return true;
            }
        }
        if let Some(&op_lb) = access_plan.tmem_lhs_bindings.get(&op_idx)
            && acc_tmem.is_some_and(|b| b.overlaps_physical(op_lb))
        {
            return true;
        }
        match op {
            ScheduleOp::Product { .. }
            | ScheduleOp::ClusterPeerRelease { .. }
            | ScheduleOp::TmemDealloc { .. }
            | ScheduleOp::LoopStart { .. }
            | ScheduleOp::LoopEnd { .. } => true,
            ScheduleOp::RingAcquire { ring, slot, for_producer: true, .. }
            | ScheduleOp::RingRelease { ring, slot, for_producer: false, .. } => {
                ring_slots.contains(&(*ring, *slot))
            }
            ScheduleOp::AsyncCopy { src, dst, ring, slot, .. } => {
                *src == acc_view
                    || *dst == acc_view
                    || input_aliases(*dst)
                    || ring.is_some_and(|r| ring_slots.contains(&(r, *slot)))
            }
            ScheduleOp::GenericStore { dst, .. } => *dst == acc_view || input_aliases(*dst),
            ScheduleOp::Reduce { src, dst, .. } => {
                *src == acc_view
                    || *dst == acc_view
                    || input_aliases(*dst)
                    || att_hit(acc_view) != (false, false)
                    || input_views.iter().any(|&v| att_hit(v).1)
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                *state == acc_view
                    || *input == acc_view
                    || *output == acc_view
                    || input_aliases(*state)
                    || input_aliases(*output)
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                inputs.contains(&acc_view)
                    || *output == acc_view
                    || input_aliases(*output)
                    || att_hit(acc_view) != (false, false)
                    || input_views.iter().any(|&v| att_hit(v).1)
            }
            _ => false,
        }
    };

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum AsyncLoopKind {
        TmaProducer,
        TcgenConsumer,
        WgmmaConsumer,
    }
    let mut pure_async_role_loops: BTreeMap<(usize, u32), AsyncLoopKind> = BTreeMap::new();
    if emits_setmaxnreg {
        let mut lstack: Vec<usize> = Vec::new();
        let mut all_loops: Vec<(usize, usize)> = Vec::new();
        for (i, op) in schedule.ops.iter().enumerate() {
            match op {
                ScheduleOp::LoopStart { .. } => lstack.push(i),
                ScheduleOp::LoopEnd { .. } => {
                    if let Some(ls) = lstack.pop() {
                        all_loops.push((ls, i));
                    }
                }
                _ => {}
            }
        }
        for &(ls, le) in &all_loops {
            let has_nested = schedule.ops[ls + 1..le]
                .iter()
                .any(|o| matches!(o, ScheduleOp::LoopStart { .. } | ScheduleOp::LoopEnd { .. }));
            for r in &schedule.roles {
                let mut seen_tma_ld = false;
                let mut seen_tcgen = false;
                let mut seen_wgmma = false;
                let mut ok = true;
                let mut any_role_op = false;
                for j in (ls + 1)..le {
                    let op_j = &schedule.ops[j];
                    if matches!(op_j, ScheduleOp::LoopStart { .. } | ScheduleOp::LoopEnd { .. }) {
                        continue;
                    }
                    if op_j.role() != r.id {
                        continue;
                    }
                    any_role_op = true;
                    match *op_j {
                        ScheduleOp::RingAcquire { .. }
                        | ScheduleOp::RingRelease { .. }
                        | ScheduleOp::ProxyFence { .. } => {}
                        ScheduleOp::BarrierWait { barrier, .. } => {
                            if tma_ring::op_ring_cycle_depth(prog, j).is_none()
                                || tma_ring::ring_for_barrier(schedule, barrier).is_none()
                            {
                                ok = false;
                                break;
                            }
                        }
                        ScheduleOp::BarrierArrive { barrier, tx_bytes, .. } => {
                            let is_ring_bar = tma_ring::op_ring_cycle_depth(prog, j).is_some()
                                && tma_ring::ring_for_barrier(schedule, barrier).is_some();
                            if !is_ring_bar {
                                ok = false;
                                break;
                            }
                            if tx_bytes == 0
                                && let Some((rid, _, false)) = tma_ring::ring_for_barrier(schedule, barrier)
                            {
                                let _ = rid;
                            }
                        }
                        ScheduleOp::AsyncCopy { src, dst, ring: Some(rid), .. } => {
                            if matches!(
                                prog.op_attachment(j),
                                Some(TileOpAttachment::TmaTransfer { .. })
                            ) && tma_ring::ring_is_tma(&tma_plan, rid)
                                && matches!(view_storage[&src], ViewStorage::Tma { .. })
                                && matches!(view_storage[&dst], ViewStorage::Smem { .. })
                            {
                                seen_tma_ld = true;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        ScheduleOp::Product { .. } => {
                            if let Some(prod) = products.by_op.get(&j)
                                && prod.defer_wait
                                && prod.hoist_tmem_sync
                                && matches!(prod.atom.kind, rime_cute::MmaAtomKind::Tcgen05 { .. })
                            {
                                seen_tcgen = true;
                            } else if let Some(prod) = products.by_op.get(&j)
                                && prod.defer_wait
                                && prod.reg_dst
                                && matches!(prod.atom.kind, rime_cute::MmaAtomKind::Wgmma)
                            {
                                seen_wgmma = true;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || !any_role_op {
                    continue;
                }
                if seen_tma_ld
                    && !seen_tcgen
                    && !seen_wgmma
                    && role_of(r.id).span.threads >= 32
                    && role_of(r.id).span.start.is_multiple_of(32)
                {
                    pure_async_role_loops.insert((ls, r.id), AsyncLoopKind::TmaProducer);
                } else if seen_tcgen
                    && !seen_tma_ld
                    && !seen_wgmma
                    && role_of(r.id).span.threads >= 32
                {
                    // Ensure every `BarrierArrive` in the tcgen05 consumer loop is an async
                    // `tcgen05.commit` on a count-1 SMEM `empty_barrier` or TMEM `full_barrier`.
                    let all_arrives_async = ((ls + 1)..le).all(|j| match schedule.ops[j] {
                        ScheduleOp::BarrierArrive { barrier, tx_bytes: 0, role: br, .. }
                            if br == r.id =>
                        {
                            tma_ring::ring_for_barrier(schedule, barrier).is_some_and(
                                |(rid, _, is_full)| {
                                    (!is_full && !tmem_rings.contains_key(&rid))
                                        || (is_full && tmem_rings.contains_key(&rid))
                                },
                            ) && barrier_specs[&barrier].expected_arrivals == 1
                        }
                        ScheduleOp::BarrierArrive { role: br, .. } if br == r.id => false,
                        _ => true,
                    });
                    if all_arrives_async {
                        pure_async_role_loops.insert((ls, r.id), AsyncLoopKind::TcgenConsumer);
                    }
                } else if !has_nested && seen_wgmma && !seen_tma_ld && !seen_tcgen {
                    pure_async_role_loops.insert((ls, r.id), AsyncLoopKind::WgmmaConsumer);
                }
            }
        }
    }

    type LoopRingAdvances = BTreeMap<(usize, Option<u32>), Vec<(usize, u32)>>;
    let mut tracked_ring_idx: BTreeMap<u32, usize> = BTreeMap::new();
    let mut tracked_loop_advances: LoopRingAdvances = BTreeMap::new();
    if tma_plan.uses_ring_cycle {
        let mut lstack: Vec<(usize, u8, u64)> = Vec::new();
        let mut inner_loops: Vec<(usize, usize, u8, u64)> = Vec::new();
        for (i, op) in schedule.ops.iter().enumerate() {
            match *op {
                ScheduleOp::LoopStart { trip_count_hint, .. } => {
                    lstack.push((i, lstack.len() as u8, trip_count_hint));
                }
                ScheduleOp::LoopEnd { .. } => {
                    if let Some((ls, ldepth, trips)) = lstack.pop()
                        && !schedule.ops[ls + 1..i]
                            .iter()
                            .any(|o| matches!(o, ScheduleOp::LoopStart { .. } | ScheduleOp::LoopEnd { .. }))
                    {
                        inner_loops.push((ls, i, ldepth, trips));
                    }
                }
                _ => {}
            }
        }
        for ring in &schedule.rings {
            if ring.space != MemorySpace::Smem || ring.stages <= 1 || ring.stages.is_power_of_two() {
                continue;
            }
            let mut touched_loops: Vec<(usize, usize, Option<u32>)> = Vec::new();
            let mut eligible = true;
            for &(ls, le, ldepth, trips) in &inner_loops {
                let mut roles_seen: BTreeSet<u32> = BTreeSet::new();
                for (j, op_j) in schedule.ops.iter().enumerate().take(le).skip(ls + 1) {
                    let Some(op_d) = tma_ring::op_ring_cycle_depth(prog, j) else {
                        continue;
                    };
                    let hits = match *op_j {
                        ScheduleOp::RingAcquire { ring: rid, .. }
                        | ScheduleOp::RingRelease { ring: rid, .. }
                        | ScheduleOp::AsyncCopy { ring: Some(rid), .. } => rid == ring.id,
                        ScheduleOp::BarrierArrive { barrier, .. }
                        | ScheduleOp::BarrierWait { barrier, .. } => {
                            barrier == ring.full_barrier || barrier == ring.empty_barrier
                        }
                        _ => false,
                    };
                    if hits {
                        if op_d != ldepth || (ldepth > 0 && persistent_k_tiles > 0 && trips != persistent_k_tiles) {
                            eligible = false;
                            break;
                        }
                        roles_seen.insert(op_j.role());
                    }
                }
                if !eligible {
                    break;
                }
                if !roles_seen.is_empty() {
                    if emits_setmaxnreg {
                        for rid in roles_seen {
                            touched_loops.push((ls, le, Some(rid)));
                        }
                    } else {
                        touched_loops.push((ls, le, None));
                    }
                }
            }
            // Each role segment may advance a tracked cursor in at most one innermost loop.
            let mut seen_seg: BTreeSet<Option<u32>> = BTreeSet::new();
            if eligible && touched_loops.iter().all(|&(_, _, sr)| seen_seg.insert(sr)) && !touched_loops.is_empty() {
                let ci = tracked_ring_idx.len();
                tracked_ring_idx.insert(ring.id, ci);
                for &(_, le, seg_r) in &touched_loops {
                    tracked_loop_advances.entry((le, seg_r)).or_default().push((ci, ring.stages));
                }
            }
        }
        tma_plan.tracked_ring_cursors = tracked_ring_idx.len();
    }

    // Hoist `RingCycle` producer `empty_barrier` waits to their matching `RingAcquire(for_producer)`
    // (`cur >= stages` pre-issue wait instead of trailing lookahead `cur + 1 >= stages && cur + 1 < limit`),
    // eliminating cross-ring stalls (e.g. Hopper Ping-Pong Ring 0 -> Ring 1) and saving 3+ ops/step.
    let mut pre_issue_empty_wait: BTreeMap<usize, (u32, Scope, u32, u8)> = BTreeMap::new();
    let mut hoisted_empty_waits: BTreeSet<usize> = BTreeSet::new();
    if supports_mbarrier_parity(target) && tma_plan.uses_ring_cycle {
        let mut lstack: Vec<usize> = Vec::new();
        let mut acq_by_loop_ring: BTreeMap<(usize, u32, u32), usize> = BTreeMap::new();
        for (i, op) in schedule.ops.iter().enumerate() {
            match *op {
                ScheduleOp::LoopStart { .. } => lstack.push(i),
                ScheduleOp::LoopEnd { .. } => {
                    let _ = lstack.pop();
                }
                ScheduleOp::RingAcquire { ring, for_producer: true, role, .. } => {
                    if let Some(d) = tma_ring::op_ring_cycle_depth(prog, i)
                        && let Some(&ls) = lstack.get(usize::from(d))
                    {
                        acq_by_loop_ring.insert((ls, ring, role), i);
                    }
                }
                ScheduleOp::BarrierWait { barrier, scope, slot, phase, role } => {
                    if let Some(d) = tma_ring::op_ring_cycle_depth(prog, i)
                        && let Some((rid, _, false)) = tma_ring::ring_for_barrier(schedule, barrier)
                        && let Some(&ls) = lstack.get(usize::from(d))
                        && let Some(&acq_idx) = acq_by_loop_ring.get(&(ls, rid, role))
                    {
                        pre_issue_empty_wait.insert(acq_idx, (barrier, scope, slot, phase));
                        hoisted_empty_waits.insert(i);
                    }
                }
                _ => {}
            }
        }
    }

    let mut max_loop_depth = 0usize;
    let mut active_loops: Vec<(usize, u32, u64, Option<AsyncLoopKind>)> = Vec::new();
    let mut active_loop_trips: Vec<u64> = Vec::new();
    let mut loop_counter = 0usize;
    let mut consumer_ring_view_off: BTreeMap<BufferId, tma_ring::RingBinding> = BTreeMap::new();
    let mut dirty_cp_async_slots: BTreeSet<(u32, u32, u32)> = BTreeSet::new();
    let mut unawaited_cp_commits: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    struct WgmmaRingPipe {
        arr_idx: usize,
        bar_base_off: u32,
        stages: u32,
        depth: u8,
        outer_k: u64,
        tracked: Option<usize>,
        scope: Scope,
        mcast_empty_issuer: Option<u32>,
        peer_sliced_mcast: bool,
        is_tma_ring: bool,
        loop_depth: usize,
    }
    let emit_wgmma_prev_empty_arrive = |body: &mut Vec<String>,
                                        p: &WgmmaRingPipe,
                                        role_ctx: RoleCtx,
                                        skip_lbl: &str|
     -> Result<(), ScheduleLowerError> {
        let per_wg = p.is_tma_ring
            && role_ctx.span.threads == 256
            && role_ctx.span.start.is_multiple_of(128);
        if per_wg {
            // `wgmma.wait_group.sync.aligned` already synchronizes all 128 threads within each WG;
            // each WG's lane 0 arrives independently (with relaxed cluster peer arrive) so WG0 and
            // WG1 never stall each other on a cross-WG barrier and both publish their `group_comp`.
            body.push("and.b32 %r_tmp, %r_tid, 127;".into());
            body.push("setp.eq.u32 %p_r0, %r_tmp, 0;".into());
        } else {
            if !p.is_tma_ring {
                emit_role_sync(body, role_ctx)?;
            }
            body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", role_ctx.span.start));
        }
        body.push(format!("@!%p_r0 bra {skip_lbl};"));
        if let Some(ci) = p.tracked {
            body.push(format!("setp.eq.u32 %p_rskip, %r_rs{ci}, 0;"));
            body.push(format!("sub.u32 %r_rslot, %r_rs{ci}, 1;"));
            body.push(format!("selp.u32 %r_rslot, {}, %r_rslot, %p_rskip;", p.stages - 1));
        } else {
            body.push(format!("cvt.u32.u64 %r_rcur, %rd_lp{};", p.depth));
            if p.outer_k > 0 {
                body.push("cvt.u32.u64 %r_rpar, %rd_lp0;".into());
                body.push(format!("mad.lo.u32 %r_rcur, %r_rpar, {}, %r_rcur;", p.outer_k));
            }
            body.push("sub.u32 %r_rcur, %r_rcur, 1;".into());
            if p.stages.is_power_of_two() {
                body.push(format!("and.b32 %r_rslot, %r_rcur, {};", p.stages - 1));
            } else {
                body.push(format!("rem.u32 %r_rslot, %r_rcur, {};", p.stages));
            }
        }
        body.push(format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", p.bar_base_off));
        body.push("add.u32 %r_bar, %r_bar, %r_smem;".into());
        emit_local_mbar_arrive(body, p.scope, cluster_ctas)?;
        if p.peer_sliced_mcast {
            body.push("mov.u32 %r_tmp, %cluster_ctarank;".into());
            body.push("xor.b32 %r_tmp, %r_tmp, 1;".into());
            if p.is_tma_ring {
                emit_cluster_peer_mbar_arrive_reg_relaxed(body, "%r_bar", "%r_tmp", "%rd_tmp");
            } else {
                emit_cluster_peer_mbar_arrive_reg(body, "%r_bar", "%r_tmp", "%rd_tmp");
            }
        } else if let Some(issuer) = p.mcast_empty_issuer {
            body.push("mov.u32 %r_tmp, %cluster_ctarank;".into());
            body.push(format!("setp.eq.u32 %p_tma, %r_tmp, {issuer};"));
            body.push(format!("@%p_tma bra {skip_lbl};"));
            if p.is_tma_ring {
                emit_cluster_peer_mbar_arrive_relaxed(body, "%r_bar", issuer, "%rd_tmp");
            } else {
                emit_cluster_peer_mbar_arrive(body, "%r_bar", issuer, "%rd_tmp");
            }
        }
        Ok(())
    };
    let mut pending_unringed_cp: BTreeMap<u32, Vec<(BufferId, usize)>> = BTreeMap::new();
    let mut pending_tcgen_waits: Vec<PendingTcgen> = Vec::new();
    let mut async_tcgen_empty_bar: Option<(usize, u8)> = None;
    let mut pending_wgmma_fifo: VecDeque<PendingWgmma> = VecDeque::new();
    let mut pending_wgmma_ring_pipe: Option<WgmmaRingPipe> = None;
    let mut active_tmem_turn_reg: Option<&'static str> = None;
    let mut spliced_tmem_empty_arrives: BTreeSet<usize> = BTreeSet::new();
    let ring_outer_k = |d: u8| if d > 0 { persistent_k_tiles } else { 0 };

    let mut final_tmem_wait_pos: Option<usize> = None;

    for (seg_idx, (seg_role, op_indices)) in emit_segments.into_iter().enumerate() {
        let mut seg_last_tmem_wait: Option<usize> = None;
        let mut pending_bar_init_cluster = false;
        let mut pending_reg_tma_exit_drains: Vec<(RoleCtx, usize, usize)> = Vec::new();
        let mut pending_tmem_tma_exit_drains: Vec<(RoleCtx, usize, usize)> = Vec::new();
        let in_disjoint_role = seg_role.is_some();
        if let Some(rid) = seg_role {
            if seg_idx == 1 {
                // Level-1 dispatch into 128-thread warpgroup buckets so `setmaxnreg.{dec,inc}`
                // executes convergently across each WG before optional Level-2 warp sub-role dispatch.
                for (gi, g) in wg_setmaxnreg_groups.iter().enumerate() {
                    body.push(format!("setp.ge.u32 %p_r0, %r_tid, {};", g.start));
                    body.push(format!("setp.lt.u32 %p_r1, %r_tid, {};", g.end));
                    body.push("and.pred %p_r0, %p_r0, %p_r1;".into());
                    body.push(format!("@%p_r0 bra L_WG_{gi};"));
                }
                body.push("ret;".into());
                for (gi, g) in wg_setmaxnreg_groups.iter().enumerate() {
                    body.push(format!("L_WG_{gi}:"));
                    if let Some((raise, regs)) = g.delta {
                        let dir = if raise { "inc" } else { "dec" };
                        body.push(format!("setmaxnreg.{dir}.sync.aligned.u32 {regs};"));
                    }
                    if g.roles.len() == 1 {
                        body.push(format!("bra L_ROLE_{};", g.roles[0]));
                    } else {
                        for &sub_rid in &g.roles {
                            let sctx = role_of(sub_rid);
                            body.push(format!("setp.ge.u32 %p_r0, %r_tid, {};", sctx.span.start));
                            body.push(format!("setp.lt.u32 %p_r1, %r_tid, {};", sctx.span.end));
                            body.push("and.pred %p_r0, %p_r0, %p_r1;".into());
                            body.push(format!("@%p_r0 bra L_ROLE_{sub_rid};"));
                        }
                        body.push("ret;".into());
                    }
                }
            }
            body.push(format!("L_ROLE_{rid}:"));
            hazards.clear_all();
            consumer_ring_view_off.clear();
            active_loops.clear();
            active_loop_trips.clear();
            dirty_cp_async_slots.clear();
            unawaited_cp_commits.clear();
            pending_unringed_cp.clear();
            pending_tcgen_waits.clear();
            async_tcgen_empty_bar = None;
            pending_wgmma_fifo.clear();
            pending_wgmma_ring_pipe = None;
            active_tmem_turn_reg = None;
            spliced_tmem_empty_arrives.clear();
            for &ci in tracked_ring_idx.values() {
                body.push(format!("mov.u32 %r_rs{ci}, 0;"));
                body.push(format!("mov.u32 %r_rp{ci}, 0;"));
            }
        } else if seg_idx == 0 && !emits_setmaxnreg {
            for &ci in tracked_ring_idx.values() {
                body.push(format!("mov.u32 %r_rs{ci}, 0;"));
                body.push(format!("mov.u32 %r_rp{ci}, 0;"));
            }
        }
        let td_env = TmemDrainCompletionEnv {
            prog,
            schedule,
            op_indices: &op_indices,
            tmem_rings: &tmem_rings,
            barrier_offsets: &barrier_offsets,
            tmem_peer_bar_off,
        };
        for (seg_pos, op_idx) in op_indices.iter().copied().enumerate() {
            if products.skipped_ops.contains(&op_idx) || auto_cp_skipped_ops.contains(&op_idx) {
                continue;
            }
            if let Some(rwaits) = reuse_waits_before.get(&(seg_idx, op_idx))
                && supports_mbarrier_parity(target)
            {
                for (wi, &(w_role, wbar, wscope, wdepth, r_sub_wg)) in rwaits.iter().enumerate() {
                    let w_ctx = role_of(w_role);
                    let w_guarded = !in_disjoint_role && w_ctx.is_partial();
                    let off = barrier_offsets[&wbar];
                    let pidx = barrier_parity_reg[&(wbar, 0)];
                    let l_rskip = format!("L_REUSE_SKIP_{op_idx}_{wi}");
                    emit_role_guard_enter(&mut body, w_ctx, w_guarded, &l_rskip);
                    if let Some(wg) = r_sub_wg {
                        emit_sub_wg_guard(&mut body, w_ctx.span, wg, &l_rskip);
                    }
                    body.push(format!("setp.eq.u64 %p_rskip, %rd_lp{wdepth}, 0;"));
                    body.push(format!("@%p_rskip bra {l_rskip};"));
                    body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                    emit_mbar_try_wait_spin(
                        &mut body,
                        &format!("L_REUSE_W_{op_idx}_{wi}"),
                        "%p_wait",
                        "%r_bar",
                        &format!("%r_bpar{pidx}"),
                        wscope,
                    )
                    .map_err(ScheduleLowerError::UnsupportedFeature)?;
                    body.push(format!("xor.b32 %r_bpar{pidx}, %r_bpar{pidx}, 1;"));
                    if restricted_cluster_bars.contains(&wbar) && supports_tmem_ops(target) {
                        body.push("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into());
                    }
                    if tmem.columns != 0 && supports_tmem_ops(target) {
                        body.push("tcgen05.fence::after_thread_sync;".into());
                    }
                    if tma_plan.uses_tma
                        || products.uses_tcgen
                        || products
                            .by_op
                            .values()
                            .any(|p| matches!(p.atom.kind, rime_cute::MmaAtomKind::Wgmma))
                    {
                        emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                            .map_err(ScheduleLowerError::UnsupportedFeature)?;
                    }
                    body.push(format!("{l_rskip}:"));
                }
            }
            let tiled_ctx = TiledAddrCtx {
                tile_maps: &tile_map_by_id,
                tail_views: &tiled_report.views_needing_tail_bounds,
                active_loop_trips: &active_loop_trips,
            };
            let op = &schedule.ops[op_idx];
            let op_sub_wg = prog.op_sub_wg(op_idx);
            let op_att = prog.op_attachment(op_idx);
            let remaining_only_tmem_close = seg_last_tmem_wait.is_some()
                && op_indices[seg_pos..].iter().all(|&j| {
                    matches!(
                        schedule.ops[j],
                        ScheduleOp::ClusterPeerRelease { .. } | ScheduleOp::TmemDealloc { .. }
                    )
                });
            if seg_last_tmem_wait.is_some()
                && !remaining_only_tmem_close
                && matches!(
                    op,
                    ScheduleOp::Product { .. }
                        | ScheduleOp::BarrierInit { .. }
                        | ScheduleOp::BarrierArrive { .. }
                        | ScheduleOp::BarrierWait { .. }
                        | ScheduleOp::RematBarrier { .. }
                        | ScheduleOp::TmemAlloc { .. }
                        | ScheduleOp::TmemDealloc { .. }
                        | ScheduleOp::ClusterPeerRelease { .. }
                        | ScheduleOp::LoopStart { .. }
                        | ScheduleOp::LoopEnd { .. }
                )
            {
                seg_last_tmem_wait = None;
            }
            let skip = format!("L_OP_SKIP_{op_idx}");
            // Inside a disjoint `setmaxnreg` role segment, replicated `LoopStart`/`LoopEnd`
            // envelopes sync on the enclosing segment's own role rather than `op.role()`.
            let role = seg_role.unwrap_or_else(|| op.role());
            let role_ctx = role_of(role);
            let span = role_ctx.span;
            let guarded = !in_disjoint_role && role_ctx.is_partial();
            // When a consumer releases a ring slot immediately followed by arriving on that ring's
            // count-1 `empty_barrier`, hand off completion asynchronously via `tcgen05.commit` on
            // the `empty_barrier` so pipelined K-loops never stall MMA-on-MMA.
            if let ScheduleOp::RingRelease { ring, slot, for_producer: false, .. } = op
                && supports_mbarrier_parity(target)
                && let Some(&next_idx) = op_indices.get(seg_pos + 1)
                && let ScheduleOp::BarrierArrive { barrier, tx_bytes: 0, .. } = schedule.ops[next_idx]
                && barrier == ring_specs[ring].empty_barrier
                && barrier_specs[&barrier].expected_arrivals == 1
                && !warp_arrive_barriers.contains_key(&barrier)
            {
                let next_role = seg_role.unwrap_or_else(|| schedule.ops[next_idx].role());
                for p in pending_tcgen_waits.iter_mut() {
                    if p.role_ctx.id == next_role && p.ring_slots.remove(&(*ring, *slot)) {
                        async_tcgen_empty_bar = Some((next_idx, p.cta_group));
                    }
                }
            }
            // Flush only those keyed deferred async MMA records that conflict with `op` (retaining
            // independent in-flight batches until their explicit `TcgenCommit` or consumer barrier).
            let mut remaining_tcgen = Vec::with_capacity(pending_tcgen_waits.len());
            let mut to_flush_tcgen = Vec::new();
            for p in pending_tcgen_waits.drain(..) {
                let needs = match op {
                    ScheduleOp::BarrierArrive { .. }
                        if matches!(prog.op_attachment(op_idx), Some(TileOpAttachment::TcgenCommit { .. }))
                            && role == p.role_ctx.id =>
                    {
                        false
                    }
                    ScheduleOp::LoopEnd { .. } => !p.ring_slots.is_empty() || !p.input_views.is_empty(),
                    ScheduleOp::Product { lhs, rhs, .. }
                        if *lhs != p.acc_view
                            && *rhs != p.acc_view
                            && p.acc_tmem.is_none_or(|at| {
                                access_plan
                                    .tmem_lhs_bindings
                                    .get(&op_idx)
                                    .is_none_or(|&lt| !at.overlaps_physical(lt))
                            })
                            && role == p.role_ctx.id
                            && products.by_op.get(&op_idx).is_some_and(|np| {
                                np.defer_wait
                                    && np.cta_group == p.cta_group
                                    && !np.a_atom32b_shadow
                                    && !np.b_atom32b_shadow
                                    && matches!(np.atom.kind, rime_cute::MmaAtomKind::Tcgen05 { .. })
                            }) =>
                    {
                        false
                    }
                    _ => conflicts_pending(
                        &p.input_views, &p.ring_slots, p.acc_view, p.lhs_tmem, p.acc_tmem,
                        op_idx, op, prog.op_attachment(op_idx), &hazards,
                    ),
                };
                if needs {
                    to_flush_tcgen.push(p);
                } else {
                    remaining_tcgen.push(p);
                }
            }
            // `tcgen05.commit` + `mbarrier.try_wait` retires every preceding MMA in that role's
            // FIFO queue: emit at most ONE flush per role and drop all retired siblings.
            let mut flushed_roles: BTreeSet<u32> = BTreeSet::new();
            let mut unique_flushes = Vec::new();
            for p in to_flush_tcgen {
                if flushed_roles.insert(p.role_ctx.id) {
                    unique_flushes.push(p);
                }
            }
            remaining_tcgen.retain(|p| !flushed_roles.contains(&p.role_ctx.id));
            pending_tcgen_waits = remaining_tcgen;
            for (fi, p) in unique_flushes.into_iter().enumerate() {
                let p_guarded = !in_disjoint_role && p.role_ctx.is_partial();
                let p_skip = format!("L_TCFLUSH_SKIP_{op_idx}_{fi}");
                emit_role_guard_enter(&mut body, p.role_ctx, p_guarded, &p_skip);
                product::emit_tcgen_wait_flush(&mut body, p.cta_group, p.role_ctx, &format!("{}_{fi}", p.tag), true)?;
                if p_guarded {
                    body.push(format!("{p_skip}:"));
                }
            }
            let mut deferred_sub_wg_wait: Option<(u8, u32)> = None;
            if !pending_wgmma_fifo.is_empty() {
                let raw_att = prog.op_attachment(op_idx);
                let num_wgs = (span.threads / 128).max(1) as u8;
                let all_wgs_mask: u8 = if num_wgs >= 8 { u8::MAX } else { (1u8 << num_wgs) - 1 };
                let op_conflicts_entry = |p: &PendingWgmma| -> bool {
                    let touches_rs_a = p.rs_a_view.is_some_and(|rv| {
                        product::op_touches_view(op, rv) != (false, false)
                            || raw_att.is_some_and(|a| product::attachment_touches(a, rv) != (false, false))
                    });
                    if touches_rs_a {
                        return true;
                    }
                    match op {
                        ScheduleOp::Product { lhs, rhs, acc, .. }
                            if products.by_op.get(&op_idx).is_some_and(|np| {
                                matches!(np.atom.kind, rime_cute::MmaAtomKind::Wgmma)
                                    && np.acc_reg_bank.is_some()
                            }) =>
                        {
                            *lhs == p.acc_view
                                || *rhs == p.acc_view
                                || *acc == p.acc_view
                                || p.input_views.contains(acc)
                        }
                        _ => conflicts_pending(
                            &p.input_views, &p.ring_slots, p.acc_view, None, None,
                            op_idx, op, raw_att, &hazards,
                        ),
                    }
                };
                let mut wg_waits: Vec<(u8, u32, usize)> = Vec::new();
                let target_wgs: Vec<u8> = match op_sub_wg {
                    Some(wg) => {
                        let hits_shared = num_wgs > 1
                            && pending_wgmma_fifo
                                .iter()
                                .any(|p| p.wg_mask == all_wgs_mask && op_conflicts_entry(p));
                        if hits_shared { (0..num_wgs).collect() } else { vec![wg] }
                    }
                    None => (0..num_wgs).collect(),
                };
                for wg in target_wgs {
                    let bit = 1u8 << wg;
                    let wg_indices: Vec<usize> = pending_wgmma_fifo
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| (p.wg_mask & bit) != 0)
                        .map(|(i, _)| i)
                        .collect();
                    if let Some(pos) = wg_indices.iter().rposition(|&i| op_conflicts_entry(&pending_wgmma_fifo[i])) {
                        let rem = (wg_indices.len() - 1 - pos) as u32;
                        wg_waits.push((wg, rem, wg_indices[pos]));
                    }
                }
                if !wg_waits.is_empty() {
                    let uniform = wg_waits.len() == usize::from(num_wgs)
                        && wg_waits.iter().all(|&(_, r, _)| r == wg_waits[0].1);
                    let is_reg_tma_copy = matches!(
                        prog.op_attachment(op_idx),
                        Some(TileOpAttachment::TmaTransfer { .. })
                    ) && matches!(
                        op,
                        ScheduleOp::AsyncCopy { dst, .. }
                            if matches!(view_storage.get(dst), Some(ViewStorage::Tma { .. }))
                    );
                    let fuse_into_op_guard = !uniform
                        && wg_waits.len() == 1
                        && op_sub_wg == Some(wg_waits[0].0)
                        && ((products.reg_drain_copies.contains_key(&op_idx) && !is_reg_tma_copy)
                            || products.by_op.contains_key(&op_idx));
                    if uniform {
                        product::emit_wgmma_wait_flush(&mut body, wg_waits[0].1, true)?;
                    } else if fuse_into_op_guard {
                        deferred_sub_wg_wait = Some((wg_waits[0].0, wg_waits[0].1));
                    } else {
                        for &(wg, rem, _) in &wg_waits {
                            let l_skip = format!("L_WGF_SWG_{op_idx}_{wg}");
                            emit_sub_wg_guard(&mut body, span, wg, &l_skip);
                            product::emit_wgmma_wait_flush(&mut body, rem, true)?;
                            body.push(format!("{l_skip}:"));
                        }
                    }
                    for &(wg, _, drain_to) in &wg_waits {
                        let bit = 1u8 << wg;
                        for (i, p) in pending_wgmma_fifo.iter_mut().enumerate() {
                            if i <= drain_to {
                                p.wg_mask &= !bit;
                            }
                        }
                    }
                    pending_wgmma_fifo.retain(|p| p.wg_mask != 0);
                }
            }
            // Coalesce consecutive independent unringed `Gmem -> Smem` `cp.async` ops into one
            // overlapped batch, flushing before any consumer/overwrite (including physical SMEM
            // overlay aliases), sync boundary, ring op sharing the lane FIFO, or loop end.
            if !pending_unringed_cp.is_empty() {
                let att = prog.op_attachment(op_idx);
                let cur_depth = active_loops.len();
                let sync_boundary = matches!(
                    op,
                    ScheduleOp::BarrierInit { .. }
                        | ScheduleOp::BarrierArrive { .. }
                        | ScheduleOp::BarrierWait { .. }
                        | ScheduleOp::ProxyFence { .. }
                        | ScheduleOp::RematBarrier { .. }
                        | ScheduleOp::TmemAlloc { .. }
                        | ScheduleOp::TmemDealloc { .. }
                        | ScheduleOp::ClusterPeerRelease { .. }
                        | ScheduleOp::LoopStart { trip_count_hint: 0, .. }
                );
                let same_role_ring = matches!(
                    op,
                    ScheduleOp::RingAcquire { .. }
                        | ScheduleOp::RingRelease { .. }
                        | ScheduleOp::AsyncCopy { ring: Some(_), .. }
                );
                let is_loop_end = matches!(op, ScheduleOp::LoopEnd { .. });
                let roles_to_flush: Vec<u32> = pending_unringed_cp
                    .iter()
                    .filter(|&(&cp_role, entries)| {
                        sync_boundary
                            || (same_role_ring && cp_role == role)
                            || (is_loop_end && entries.iter().any(|&(_, d)| d >= cur_depth))
                            || entries.iter().any(|&(vid, _)| {
                                // Check BOTH direct `vid` AND any physical SMEM overlay alias of `vid`!
                                hazards.phys_ranges.keys().copied().filter(|&ov| hazards.aliases(vid, ov)).any(|ov| {
                                    product::op_touches_view(op, ov) != (false, false)
                                        || att.is_some_and(|a| product::attachment_touches(a, ov) != (false, false))
                                }) || product::op_touches_view(op, vid) != (false, false)
                                    || att.is_some_and(|a| product::attachment_touches(a, vid) != (false, false))
                            })
                    })
                    .map(|(&cp_role, _)| cp_role)
                    .collect();
                for cp_role in roles_to_flush {
                    if let Some(entries) = pending_unringed_cp.remove(&cp_role) {
                        let cp_ctx = role_of(cp_role);
                        let cp_g = !in_disjoint_role && cp_ctx.is_partial();
                        flush_unringed_cp_async(
                            &mut body,
                            cp_ctx,
                            cp_g,
                            target,
                            &format!("L_UCP_{op_idx}_{cp_role}"),
                        )?;
                        hazards.writes.entry(cp_role).or_default().extend(entries.into_iter().map(|(v, _)| v));
                    }
                }
            }
        match op {
            ScheduleOp::BarrierInit { barrier, .. } => {
                if !supports_mbarrier_parity(target) {
                    if has_partial_role {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "warp-specialized/partial-role barriers require sm_90+, got {target}"
                        )));
                    }
                    continue;
                }
                if coalesced_tcgen_bar.contains_key(barrier) {
                    continue;
                }
                let bar_spec = barrier_specs[barrier];
                let base_off = barrier_offsets[barrier];
                let slots = barrier_slots.get(barrier).copied().unwrap_or(1);
                let mcast_ring = tma_ring::ring_for_barrier(schedule, *barrier).and_then(|(rid, _, is_full)| {
                    tma_plan
                        .ring_multicast_issuer(rid)
                        .map(|iss| (iss, is_full, tma_plan.peer_sliced_mcast_rings.contains(&rid)))
                });
                for s in 0..slots {
                    if let Some(&pidx) = barrier_parity_reg.get(&(*barrier, s)) {
                        body.push(format!("mov.u32 %r_bpar{pidx}, 0;"));
                    }
                }
                body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                body.push(format!("@!%p_r0 bra {skip};"));
                let is_paired_tmem_empty = schedule.cta_group == 2
                    && tmem_rings.values().any(|tr| tr.empty_barrier == *barrier);
                let is_paired_a_mcast_empty = tma_ring::ring_for_barrier(schedule, *barrier)
                    .is_some_and(|(rid, _, is_full)| !is_full && tma_plan.paired_a_mcast_rings.contains(&rid));
                let bar_has_sub_wg_arrive = schedule.ops.iter().enumerate().any(|(oi, o)| {
                    matches!(o, ScheduleOp::BarrierArrive { barrier: b, .. } if b == barrier)
                        && prog.op_sub_wg(oi).is_some()
                });
                let is_hopper_2wg_empty = target == TargetSm::Sm90a
                    && !bar_has_sub_wg_arrive
                    && tma_ring::ring_for_barrier(schedule, *barrier).is_some_and(|(rid, _, is_full)| {
                        !is_full
                            && tma_ring::ring_is_tma(&tma_plan, rid)
                            && ring_specs.get(&rid).is_some_and(|rs| {
                                let c = role_of(rs.consumer_role).span;
                                c.threads == 256 && c.start.is_multiple_of(128)
                            })
                    });
                let is_plain_cluster_fanout = bar_spec.scope == Scope::Cluster
                    && cluster_ctas > 1
                    && mcast_ring.is_none()
                    && !is_paired_a_mcast_empty
                    && !is_paired_tmem_empty
                    && !deferred_tx_ring_barriers.contains(barrier)
                    && !tma_ring::ring_for_barrier(schedule, *barrier)
                        .is_some_and(|(rid, _, _)| tma_ring::ring_is_tma(&tma_plan, rid))
                    && !tmem_rings.values().any(|tr| tr.full_barrier == *barrier || tr.empty_barrier == *barrier)
                    && !access_plan.tcgen_commit_barriers.contains(barrier);
                let warp_mult = warp_arrive_barriers.get(barrier).copied().unwrap_or(1);
                let cta_mult = if (warp_arrive_barriers.contains_key(barrier) || is_plain_cluster_fanout)
                    && bar_spec.scope == Scope::Cluster
                    && cluster_ctas > 1
                {
                    cluster_ctas
                } else {
                    1
                };
                let base_arr = if is_hopper_2wg_empty {
                    bar_spec.expected_arrivals.saturating_mul(2)
                } else {
                    bar_spec
                        .expected_arrivals
                        .saturating_mul(warp_mult)
                        .saturating_mul(cta_mult)
                };
                if let Some((issuer, false, peer_sliced)) = mcast_ring {
                    let leader_cnt = base_arr.checked_mul(cluster_ctas).ok_or_else(|| {
                        ScheduleLowerError::UnsupportedFeature("multicast empty_barrier arrival count overflow".into())
                    })?;
                    if peer_sliced {
                        for s in 0..slots {
                            let off = base_off + s * 8;
                            body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                            emit_mbar_init(&mut body, "%r_bar", &leader_cnt.to_string(), None);
                        }
                    } else {
                        body.push("mov.u32 %r_tmp, %cluster_ctarank;".into());
                        body.push(format!("setp.eq.u32 %p_tma, %r_tmp, {issuer};"));
                        for s in 0..slots {
                            let off = base_off + s * 8;
                            body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                            emit_mbar_init(&mut body, "%r_bar", &leader_cnt.to_string(), Some("%p_tma"));
                            emit_mbar_init(&mut body, "%r_bar", &base_arr.to_string(), Some("!%p_tma"));
                        }
                    }
                } else if is_paired_a_mcast_empty {
                    let peer_cnt = base_arr.saturating_mul(2);
                    for s in 0..slots {
                        let off = base_off + s * 8;
                        body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                        emit_mbar_init(&mut body, "%r_bar", &peer_cnt.to_string(), None);
                    }
                } else if is_paired_tmem_empty {
                    let leader_cnt = base_arr.saturating_mul(2);
                    for s in 0..slots {
                        let off = base_off + s * 8;
                        body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                        emit_mbar_init(&mut body, "%r_bar", &leader_cnt.to_string(), Some("%p_leader"));
                        emit_mbar_init(&mut body, "%r_bar", &base_arr.to_string(), Some("!%p_leader"));
                    }
                } else {
                    for s in 0..slots {
                        let off = base_off + s * 8;
                        body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                        emit_mbar_init(
                            &mut body,
                            "%r_bar",
                            &base_arr.to_string(),
                            None,
                        );
                    }
                }
                body.push(format!("{skip}:"));
                let paired_ring_bar = schedule.cta_group == 2
                    && tma_ring::ring_for_barrier(schedule, *barrier).is_some();
                let needs_cluster = (bar_spec.scope == Scope::Cluster || mcast_ring.is_some() || paired_ring_bar)
                    && cluster_ctas > 1;
                pending_bar_init_cluster |= needs_cluster;
                let next_is_bar_init = op_indices[seg_pos + 1..]
                    .iter()
                    .find(|&&ni| {
                        !matches!(schedule.ops[ni], ScheduleOp::BarrierInit { barrier: nb, .. } if coalesced_tcgen_bar.contains_key(&nb))
                    })
                    .is_some_and(|&next_idx| matches!(schedule.ops[next_idx], ScheduleOp::BarrierInit { .. }));
                if !next_is_bar_init {
                    let fused_tmem = seg_idx == 0 && deferred_tmem_load_slot.is_some();
                    if pending_bar_init_cluster || fused_tmem {
                        emit_fence_mbarrier_init_cluster(&mut body);
                        emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                            .map_err(ScheduleLowerError::UnsupportedFeature)?;
                        emit_cluster_barrier(&mut body);
                    } else {
                        emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                            .map_err(ScheduleLowerError::UnsupportedFeature)?;
                        emit_bar_sync(&mut body, 0);
                    }
                    if let Some(slot) = deferred_tmem_load_slot.take() {
                        body.push(format!("add.u32 %r_saddr, %r_smem, {slot};"));
                        body.push("ld.shared.u32 %r_tmem, [%r_saddr];".into());
                    }
                    pending_bar_init_cluster = false;
                    hazards.clear_all();
                }
            }
            ScheduleOp::BarrierArrive { barrier, scope, slot, tx_bytes, .. } => {
                if !supports_mbarrier_parity(target) {
                    emit_legacy_mbar_fallback(target, has_partial_role, *scope, &mut body, &mut hazards)?;
                    continue;
                }
                if deferred_tx_ring_barriers.contains(barrier)
                    || coalesced_tcgen_bar.contains_key(barrier)
                    || spliced_tmem_empty_arrives.remove(&op_idx)
                {
                    continue;
                }
                let dyn_depth = tma_ring::op_ring_cycle_depth(prog, op_idx).or_else(|| {
                    matches!(op_att, Some(TileOpAttachment::TcgenCommit { .. }))
                        .then(|| {
                            tma_ring::ring_for_barrier(schedule, *barrier).and_then(|(rid, _, is_full)| {
                                (!is_full).then(|| tma_plan.ring_cycle_depth(rid)).flatten()
                            })
                        })
                        .flatten()
                });
                let dyn_cycle = dyn_depth.and_then(|d| {
                    tma_ring::ring_for_barrier(schedule, *barrier)
                        .map(|(rid, stages, _)| (d, stages, ring_outer_k(d), tracked_ring_idx.get(&rid).copied()))
                });
                let mcast_empty_issuer = tma_ring::ring_for_barrier(schedule, *barrier).and_then(|(rid, _, is_full)| {
                    (!is_full).then(|| tma_plan.ring_multicast_issuer(rid)).flatten()
                });
                let is_peer_sliced_mcast_empty = tma_ring::ring_for_barrier(schedule, *barrier)
                    .is_some_and(|(rid, _, is_full)| !is_full && tma_plan.peer_sliced_mcast_rings.contains(&rid));
                let paired_a_mcast_empty_mask = tma_ring::ring_for_barrier(schedule, *barrier)
                    .filter(|&(rid, _, is_full)| {
                        !is_full
                            && (tma_plan.paired_a_mcast_rings.contains(&rid)
                                || tma_plan.peer_sliced_mcast_rings.contains(&rid))
                    })
                    .map(|(rid, _, _)| {
                        if tma_plan.paired_a_mcast_rings.contains(&rid) {
                            0x000fu16
                        } else {
                            0x0003u16
                        }
                    });
                if let Some(&TileOpAttachment::TcgenCommit { cta_group: cg_override, multicast_mask }) = op_att {
                    if !products.uses_tcgen || span.start != products.tcgen_issuer_tid {
                        return Err(ScheduleLowerError::Emit(format!(
                            "TcgenCommit op {op_idx} role {role} (start={}) does not match tcgen05 issuer (start={})",
                            span.start, products.tcgen_issuer_tid
                        )));
                    }
                    let eff_cg = if cg_override == 0 { schedule.cta_group } else { cg_override };
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    let in_single_lane_mma = in_disjoint_role
                        && active_loops
                            .iter()
                            .any(|l| l.3 == Some(AsyncLoopKind::TcgenConsumer));
                    if !in_single_lane_mma {
                        if span.threads == 32 {
                            emit_warp_sync(&mut body, 0xffff_ffff);
                        } else if span.threads > 32 {
                            emit_role_sync(&mut body, role_ctx)?;
                        }
                    }
                    emit_mbar_slot_addr(&mut body, barrier_offsets[barrier], *slot, dyn_cycle);
                    product::emit_tcgen_commit_bar(&mut body, eff_cg, &format!("{op_idx}"), multicast_mask);
                    // Ownership of these deferred MMA completions transfers to `(barrier, slot)`
                    // (verified through downstream `BarrierWait` in `physical_layout.rs`).
                    pending_tcgen_waits.retain(|p| p.role_ctx.id != role);
                    async_tcgen_empty_bar = None;
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                // Asynchronous MMA -> Epilogue handoff on a `MemorySpace::Tmem` ring's `full_barrier`:
                // issue ONE multicast `tcgen05.commit` onto `tmem_full[turn]` and immediately start
                // the next wave without stalling MMA on the epilogue.
                if *tx_bytes == 0
                    && tmem_rings.values().any(|tr| tr.full_barrier == *barrier)
                    && let Some(pos) = pending_tcgen_waits.iter().position(|p| p.role_ctx.id == role)
                {
                    let p = pending_tcgen_waits.remove(pos);
                    pending_tcgen_waits.retain(|q| q.role_ctx.id != role);
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    emit_mbar_slot_addr(&mut body, barrier_offsets[barrier], *slot, dyn_cycle);
                    product::emit_tcgen_empty_commit(&mut body, p.cta_group, &format!("TF_{op_idx}"), None, None);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if let Some(ref p) = pending_wgmma_ring_pipe
                    && p.arr_idx == op_idx
                {
                    // Pipelined Hopper WGMMA (`wgmma.wait_group.sync.aligned 1`): keep step `k`
                    // running in the tensor cores while draining step `k - 1` and releasing its
                    // SMEM ring slot (`k == 0` holds slot 0 with zero stall).
                    let wgp_skip = format!("L_WGP_SKIP_{op_idx}");
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    body.push(format!("setp.eq.u64 %p_done, %rd_lp{}, 0;", p.depth));
                    body.push(format!("@%p_done bra {wgp_skip};"));
                    product::emit_wgmma_wait_flush(&mut body, 1, !p.is_tma_ring)?;
                    emit_wgmma_prev_empty_arrive(&mut body, p, role_ctx, &wgp_skip)?;
                    body.push(format!("{wgp_skip}:"));
                    hazards.clear_role(role);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if let Some((exp_idx, tc_group)) = async_tcgen_empty_bar
                    && exp_idx == op_idx
                {
                    async_tcgen_empty_bar = None;
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    emit_mbar_slot_addr(&mut body, barrier_offsets[barrier], *slot, dyn_cycle);
                    product::emit_tcgen_empty_commit(
                        &mut body,
                        tc_group,
                        &format!("{op_idx}"),
                        mcast_empty_issuer,
                        paired_a_mcast_empty_mask,
                    );
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if let Some((rid, stages, true)) = tma_ring::ring_for_barrier(schedule, *barrier)
                    && tma_ring::ring_is_tma(&tma_plan, rid)
                {
                    let single_lane_tma = in_disjoint_role
                        && active_loops
                            .iter()
                            .any(|l| l.3 == Some(AsyncLoopKind::TmaProducer));
                    tma_ring::emit_tma_expect_tx_arrive(
                        &mut body,
                        role_ctx,
                        guarded,
                        single_lane_tma,
                        op_idx,
                        barrier_offsets[barrier],
                        *slot,
                        stages,
                        dyn_depth,
                        dyn_depth.map_or(0, ring_outer_k),
                        tracked_ring_idx.get(&rid).copied(),
                        *tx_bytes,
                        *scope,
                        schedule.cta_group == 2,
                    )?;
                    continue;
                }
                if *tx_bytes == 0 && tmem_rings.values().any(|tr| tr.empty_barrier == *barrier) {
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    body.push("tcgen05.fence::before_thread_sync;".into());
                    emit_role_sync(&mut body, role_ctx)?;
                    hazards.clear_role(role);
                    body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                    body.push(format!("@!%p_r0 bra {skip};"));
                    emit_mbar_slot_addr(&mut body, barrier_offsets[barrier], *slot, dyn_cycle);
                    if schedule.cta_group == 2 {
                        let l_foll = format!("L_TMARR_F_{op_idx}");
                        body.push(format!("@!%p_leader bra {l_foll};"));
                        emit_mbar_arrive(&mut body, "%r_bar", Scope::Cta, None, None)
                            .map_err(ScheduleLowerError::UnsupportedFeature)?;
                        body.push(format!("bra {skip};"));
                        body.push(format!("{l_foll}:"));
                        body.push("cvt.u64.u32 %rd_tmp, %r_bar;".into());
                        body.push("mapa.shared::cluster.u64 %rd_tmp, %rd_tmp, %r_clrank;".into());
                        body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_tmp];".into());
                    } else {
                        emit_mbar_arrive(&mut body, "%r_bar", Scope::Cta, None, None)
                            .map_err(ScheduleLowerError::UnsupportedFeature)?;
                    }
                    body.push(format!("{skip}:"));
                    continue;
                }
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                if let Some(wg) = op_sub_wg {
                    emit_sub_wg_guard(&mut body, span, wg, &skip);
                }
                let is_cluster_warp_arrive = warp_arrive_barriers.contains_key(barrier)
                    && *scope == Scope::Cluster
                    && cluster_ctas > 1;
                let is_plain_cluster_fanout = !is_cluster_warp_arrive
                    && *scope == Scope::Cluster
                    && cluster_ctas > 1
                    && !is_peer_sliced_mcast_empty
                    && mcast_empty_issuer.is_none()
                    && !tma_ring::ring_for_barrier(schedule, *barrier)
                        .is_some_and(|(rid, _, _)| tma_ring::ring_is_tma(&tma_plan, rid))
                    && !tmem_rings.values().any(|tr| tr.full_barrier == *barrier || tr.empty_barrier == *barrier);
                let is_restricted_cluster =
                    is_cluster_warp_arrive && restricted_cluster_bars.contains(barrier);
                // Any generic-proxy SMEM writer or reader in a TMA kernel must fence its generic
                // SMEM accesses to the async proxy before lane 0 arrives on an mbarrier, so a
                // cross-role TMA store (`cp.async.bulk.tensor.global.shared`) or TMA ring refill
                // observes every generic SMEM store/load across proxies (PTX §9.7.12.4).
                let role_touched_smem = hazards.writes.get(&role).is_some_and(|s| !s.is_empty())
                    || hazards.reads.get(&role).is_some_and(|s| !s.is_empty());
                if !is_cluster_warp_arrive
                    && tma_plan.uses_tma
                    && (role_touched_smem
                        || tma_ring::ring_for_barrier(schedule, *barrier)
                            .is_some_and(|(rid, _, is_full)| !is_full && tma_ring::ring_is_tma(&tma_plan, rid)))
                {
                    emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                        .map_err(ScheduleLowerError::UnsupportedFeature)?;
                }
                if tmem.columns != 0 && supports_tmem_ops(target) {
                    body.push("tcgen05.fence::before_thread_sync;".into());
                }
                let is_hopper_2wg_empty = target == TargetSm::Sm90a
                    && op_sub_wg.is_none()
                    && span.threads == 256
                    && span.start.is_multiple_of(128)
                    && tma_ring::ring_for_barrier(schedule, *barrier)
                        .is_some_and(|(rid, _, is_full)| !is_full && tma_ring::ring_is_tma(&tma_plan, rid));
                if is_hopper_2wg_empty {
                    body.push("and.b32 %r_tmp, %r_tid, 127;".into());
                    body.push("setp.eq.u32 %p_r0, %r_tmp, 0;".into());
                } else if warp_arrive_barriers.contains_key(barrier) {
                    emit_warp_sync(&mut body, u32::MAX);
                    body.push("and.b32 %r_tmp, %r_tid, 31;".into());
                    body.push("setp.eq.u32 %p_r0, %r_tmp, 0;".into());
                } else if let Some(wg) = op_sub_wg {
                    let wg_bar = sub_wg_arrive_bars[&(role, wg)];
                    body.push(format!("barrier.sync {wg_bar}, 128;"));
                    body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start + u32::from(wg) * 128));
                } else {
                    emit_role_sync(&mut body, role_ctx)?;
                    hazards.clear_role(role);
                    body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                }
                body.push(format!("@!%p_r0 bra {skip};"));
                emit_mbar_slot_addr(&mut body, barrier_offsets[barrier], *slot, dyn_cycle);
                if is_restricted_cluster {
                    used_cluster_warp_arrive = true;
                    emit_mbar_arrive_cluster_restricted(&mut body, "%r_bar", "%rd_p_peer", cluster_ctas);
                } else if is_cluster_warp_arrive || is_plain_cluster_fanout {
                    used_cluster_warp_arrive = true;
                    for dst_rank in 0..cluster_ctas {
                        body.extend([
                            "cvt.u64.u32 %rd_p_peer, %r_bar;".into(),
                            format!("mapa.shared::cluster.u64 %rd_p_peer, %rd_p_peer, {dst_rank};"),
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_p_peer];".into(),
                        ]);
                    }
                } else {
                    emit_local_mbar_arrive(&mut body, *scope, cluster_ctas)?;
                }
                if is_peer_sliced_mcast_empty {
                    body.push("mov.u32 %r_tmp, %cluster_ctarank;".into());
                    body.push("xor.b32 %r_tmp, %r_tmp, 1;".into());
                    if is_hopper_2wg_empty {
                        emit_cluster_peer_mbar_arrive_reg_relaxed(&mut body, "%r_bar", "%r_tmp", "%rd_tmp");
                    } else {
                        emit_cluster_peer_mbar_arrive_reg(&mut body, "%r_bar", "%r_tmp", "%rd_tmp");
                    }
                } else if let Some(issuer) = mcast_empty_issuer {
                    body.push("mov.u32 %r_tmp, %cluster_ctarank;".into());
                    body.push(format!("setp.eq.u32 %p_tma, %r_tmp, {issuer};"));
                    body.push(format!("@%p_tma bra {skip};"));
                    if is_hopper_2wg_empty {
                        emit_cluster_peer_mbar_arrive_relaxed(&mut body, "%r_bar", issuer, "%rd_tmp");
                    } else {
                        emit_cluster_peer_mbar_arrive(&mut body, "%r_bar", issuer, "%rd_tmp");
                    }
                }
                body.push(format!("{skip}:"));
            }
            ScheduleOp::BarrierWait { barrier, scope, slot, phase, .. } => {
                if hoisted_empty_waits.contains(&op_idx) || skipped_reuse_waits.contains(&op_idx) {
                    continue;
                }
                if !supports_mbarrier_parity(target) {
                    emit_legacy_mbar_fallback(target, has_partial_role, *scope, &mut body, &mut hazards)?;
                    continue;
                }
                let is_tma_bar = tma_ring::ring_for_barrier(schedule, *barrier)
                    .is_some_and(|(rid, _, is_full)| is_full && tma_ring::ring_is_tma(&tma_plan, rid));
                let is_tmem_ring_full = tmem_rings.values().any(|tr| tr.full_barrier == *barrier);
                let is_tmem_ring_empty = tmem_rings.values().any(|tr| tr.empty_barrier == *barrier);
                if !is_tma_bar
                    && !is_tmem_ring_full
                    && let Some(&(bar, fslot, count, prod_role)) = access_plan.ring_full_flushes.get(&op_idx)
                {
                    let prod_ctx = role_of(prod_role);
                    let p_guarded = !in_disjoint_role && prod_ctx.is_partial();
                    if let Some(rs) = schedule.rings.iter().find(|r| r.full_barrier == bar)
                        && dirty_cp_async_slots.remove(&(prod_role, rs.id, fslot))
                    {
                        commit_role_cp_async(
                            &mut body,
                            prod_ctx,
                            p_guarded,
                            &format!("L_FLUSH_CP_{op_idx}"),
                            (rs.id, fslot),
                            rs.producer_role == rs.consumer_role,
                            target,
                            &mut unawaited_cp_commits,
                            &mut hazards,
                        )?;
                    }
                    let bar_spec = barrier_specs[&bar];
                    let flush_dyn = tma_ring::op_ring_cycle_depth(prog, op_idx).and_then(|d| {
                        tma_ring::ring_for_barrier(schedule, bar)
                            .map(|(rid, stages, _)| (d, stages, ring_outer_k(d), tracked_ring_idx.get(&rid).copied()))
                    });
                    flush_deferred_ring_arrivals(
                        &mut body,
                        prod_ctx,
                        p_guarded,
                        &format!("L_FLUSH_ARR_{op_idx}"),
                        count,
                        DeferredArrivalBar {
                            base_off: barrier_offsets[&bar],
                            slot: fslot,
                            dyn_cycle: flush_dyn,
                            scope: bar_spec.scope,
                            cluster_ctas,
                        },
                        &mut hazards,
                    )?;
                }
                let dyn_depth = tma_ring::op_ring_cycle_depth(prog, op_idx);
                // When a rolling ring never wraps (`total_max_steps <= stages`), the lookahead
                // producer `empty_barrier` wait (`stages <= step + 1 < total`) is statically
                // unreachable; elide it so short-K launches never emit dead waits in `audit_protocol`.
                if let Some(depth) = dyn_depth
                    && let Some((_, stages, false)) = tma_ring::ring_for_barrier(schedule, *barrier)
                {
                    let inner_trips = active_loop_trips.get(depth as usize).copied().unwrap_or(0);
                    let max_steps = if persistent_k_tiles > 0 && depth > 0 {
                        active_loop_trips.first().copied().unwrap_or(1).saturating_mul(persistent_k_tiles)
                    } else {
                        inner_trips
                    };
                    if max_steps <= u64::from(stages) {
                        continue;
                    }
                }
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                let sub_wg_wait_skip = op_sub_wg.map(|wg| {
                    let l = format!("L_SWGW_SKIP_{op_idx}");
                    emit_sub_wg_guard(&mut body, span, wg, &l);
                    l
                });
                // In paired 2-CTA TMA, both CTAs credit the pair leader's `full_barrier`, so
                // only the pair leader polls it (paired `tcgen05` consumes both CTAs' SMEM and
                // wakes the follower via multicast `%r_tcbar`).
                let paired_tma_full = is_tma_bar && schedule.cta_group == 2;
                let paired_skip = format!("L_PTMA_WAIT_{op_idx}");
                if paired_tma_full {
                    body.push(format!("@!%p_leader bra {paired_skip};"));
                }
                // For a TMEM ring's `full_barrier` (epilogue waiting on MMA), spin on lane 0 of
                // the epilogue warpgroup then wake all 128 threads via `emit_tmem_role_sync` so
                // threads 1..127 sleep on a hardware barrier instead of polling SMEM mbarrier.
                let tmem_full_l0_skip = is_tmem_ring_full.then(|| format!("L_TMFULL_W_{op_idx}"));
                if let Some(ref lbl) = tmem_full_l0_skip {
                    body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                    body.push(format!("@!%p_r0 bra {lbl};"));
                }
                let is_mcast_ring_bar = tma_ring::ring_for_barrier(schedule, *barrier)
                    .is_some_and(|(rid, _, _)| tma_plan.ring_multicast_issuer(rid).is_some());
                let is_paired_ring_bar = schedule.cta_group == 2
                    && tma_ring::ring_for_barrier(schedule, *barrier).is_some();
                let wait_scope = if is_mcast_ring_bar || is_paired_ring_bar {
                    Scope::Cluster
                } else {
                    *scope
                };
                if let Some(depth) = dyn_depth
                    && let Some((rid, stages, is_full)) = tma_ring::ring_for_barrier(schedule, *barrier)
                {
                    let bar_base = barrier_offsets[barrier];
                    let l_rskip = format!("L_RWAIT_SKIP_{op_idx}");
                    let outer_k = ring_outer_k(depth);
                    let tracked = tracked_ring_idx.get(&rid).copied();
                    if !is_full {
                        // In a pure-async TMA producer loop, single-lane `elect.sync` already
                        // elected lane 0 at loop entry so zero per-step thread-ID checks are needed.
                        // Lookahead producer empty-barrier wait: only wait when next iteration
                        // (`step + 1`) will reuse a slot (`stages <= step + 1 < total_steps`).
                        if persistent_k_tiles > 0 && depth > 0 {
                            body.push(format!("cvt.u32.u64 %r_rcur, %rd_lp{depth};"));
                            body.push("cvt.u32.u64 %r_rpar, %rd_lp0;".into());
                            body.push(format!(
                                "mad.lo.u32 %r_rcur, %r_rpar, {persistent_k_tiles}, %r_rcur;"
                            ));
                            body.push("add.u32 %r_rcur, %r_rcur, 1;".into());
                            body.push(format!("setp.lt.u32 %p_rskip, %r_rcur, {stages};"));
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                            body.push("setp.ge.u32 %p_rskip, %r_rcur, %r_psteps;".into());
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                        } else if persistent_k_tiles > 0 && depth == 0 {
                            body.push("cvt.u32.u64 %r_rcur, %rd_lp0;".into());
                            body.push("add.u32 %r_rcur, %r_rcur, 1;".into());
                            body.push(format!("setp.lt.u32 %p_rskip, %r_rcur, {stages};"));
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                            body.push("setp.ge.u32 %p_rskip, %r_rcur, %r_pwaves;".into());
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                        } else {
                            let trips = active_loop_trips.get(depth as usize).copied().unwrap_or(0);
                            body.push(format!("add.u64 %rd_tmp, %rd_lp{depth}, 1;"));
                            body.push(format!("setp.lt.u64 %p_rskip, %rd_tmp, {stages};"));
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                            body.push(format!("setp.ge.u64 %p_rskip, %rd_tmp, {trips};"));
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                        }
                        tma_ring::emit_ring_cursor(
                            &mut body,
                            tma_ring::RingCursorSpec {
                                loop_depth: depth,
                                offset: 1,
                                stages,
                                phase_xor: u32::from(*phase),
                                sub_lap: 1,
                                outer_k_tiles: outer_k,
                                tracked_cursor: tracked,
                            },
                        );
                    } else {
                        tma_ring::emit_ring_cursor(
                            &mut body,
                            tma_ring::RingCursorSpec {
                                loop_depth: depth,
                                offset: *slot,
                                stages,
                                phase_xor: u32::from(*phase),
                                sub_lap: 0,
                                outer_k_tiles: outer_k,
                                tracked_cursor: tracked,
                            },
                        );
                    }
                    body.push(format!("mad.lo.u32 %r_bar, %r_rslot, 8, {bar_base};"));
                    body.push("add.u32 %r_bar, %r_bar, %r_smem;".into());
                    emit_mbar_try_wait_spin(
                        &mut body,
                        &format!("L_WAIT_{op_idx}"),
                        "%p_wait",
                        "%r_bar",
                        "%r_rpar",
                        wait_scope,
                    )
                    .map_err(ScheduleLowerError::UnsupportedFeature)?;
                    if is_tmem_ring_empty {
                        body.push("tcgen05.fence::after_thread_sync;".into());
                    }
                    if !is_full {
                        body.push(format!("{l_rskip}:"));
                    }
                } else {
                    let off = barrier_offsets[barrier] + slot * 8;
                    let pidx = barrier_parity_reg[&(*barrier, *slot)];
                    body.push(format!("add.u32 %r_bar, %r_smem, {off};"));
                    emit_mbar_try_wait_spin(
                        &mut body,
                        &format!("L_WAIT_{op_idx}"),
                        "%p_wait",
                        "%r_bar",
                        &format!("%r_bpar{pidx}"),
                        wait_scope,
                    )
                    .map_err(ScheduleLowerError::UnsupportedFeature)?;
                    body.push(format!("xor.b32 %r_bpar{pidx}, %r_bpar{pidx}, 1;"));
                    if is_tmem_ring_empty {
                        body.push("tcgen05.fence::after_thread_sync;".into());
                    }
                }
                if let Some(ref lbl) = tmem_full_l0_skip {
                    body.push(format!("{lbl}:"));
                    product::emit_tmem_role_sync(&mut body, tmem.group, role_ctx)?;
                }
                if paired_tma_full {
                    body.push(format!("{paired_skip}:"));
                }
                if restricted_cluster_bars.contains(barrier) && supports_tmem_ops(target) {
                    body.push("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into());
                }
                if supports_tmem_ops(target)
                    && (access_plan.tcgen_commit_barriers.contains(barrier)
                        || (tmem.columns != 0
                            && !is_tma_bar
                            && !is_tmem_ring_empty
                            && tmem_full_l0_skip.is_none()
                            && !tma_ring::ring_for_barrier(schedule, *barrier)
                                .is_some_and(|(rid, _, _)| tma_ring::ring_is_tma(&tma_plan, rid))))
                {
                    body.push("tcgen05.fence::after_thread_sync;".into());
                }
                if let Some(l) = sub_wg_wait_skip {
                    body.push(format!("{l}:"));
                }
                if guarded {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::ProxyFence { space, scope, .. } => {
                if let Some(&TileOpAttachment::TmaBulkWait { read_remaining }) = op_att {
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    tma_ring::emit_tma_bulk_wait(&mut body, role_ctx, op_idx, read_remaining)?;
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                let pf_skip = op_sub_wg.map(|wg| {
                    let l = format!("L_PF_SWG_{op_idx}");
                    emit_sub_wg_guard(&mut body, span, wg, &l);
                    l
                });
                if supports_mbarrier_parity(target) {
                    emit_proxy_fence(&mut body, *space, *scope)
                        .map_err(ScheduleLowerError::UnsupportedFeature)?;
                } else if *space == MemorySpace::Smem {
                    emit_bar_sync(&mut body, 0);
                    hazards.clear_all();
                }
                if let Some(l) = pf_skip {
                    body.push(format!("{l}:"));
                }
            }
            ScheduleOp::RingAcquire {
                ring,
                slot,
                for_producer,
                ..
            } => {
                if *for_producer
                    && let Some(&(wbar, wscope, wslot, wphase)) = pre_issue_empty_wait.get(&op_idx)
                    && let Some(depth) = tma_ring::op_ring_cycle_depth(prog, op_idx)
                {
                    let stages = ring_specs[ring].stages;
                    let inner_trips = active_loop_trips.get(depth as usize).copied().unwrap_or(0);
                    let max_steps = if persistent_k_tiles > 0 && depth > 0 {
                        active_loop_trips.first().copied().unwrap_or(1).saturating_mul(persistent_k_tiles)
                    } else {
                        inner_trips
                    };
                    if max_steps > u64::from(stages) {
                        let bar_base = barrier_offsets[&wbar];
                        let is_tmem_ring_empty = tmem_rings.contains_key(ring);
                        let is_mcast_ring_bar = tma_plan.ring_multicast_issuer(*ring).is_some();
                        let is_paired_ring_bar = schedule.cta_group == 2;
                        let wait_scope = if is_mcast_ring_bar || is_paired_ring_bar {
                            Scope::Cluster
                        } else {
                            wscope
                        };
                        let pre_skip = format!("L_PREG_SKIP_{op_idx}");
                        let l_rskip = format!("L_PREWAIT_SKIP_{op_idx}");
                        let outer_k = ring_outer_k(depth);
                        let tracked = tracked_ring_idx.get(ring).copied();
                        emit_role_guard_enter(&mut body, role_ctx, guarded, &pre_skip);
                        if persistent_k_tiles > 0 && depth > 0 {
                            body.push(format!("cvt.u32.u64 %r_rcur, %rd_lp{depth};"));
                            body.push("cvt.u32.u64 %r_rpar, %rd_lp0;".into());
                            body.push(format!(
                                "mad.lo.u32 %r_rcur, %r_rpar, {persistent_k_tiles}, %r_rcur;"
                            ));
                            body.push(format!("setp.lt.u32 %p_rskip, %r_rcur, {stages};"));
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                        } else {
                            body.push(format!("setp.lt.u64 %p_rskip, %rd_lp{depth}, {stages};"));
                            body.push(format!("@%p_rskip bra {l_rskip};"));
                        }
                        tma_ring::emit_ring_cursor(
                            &mut body,
                            tma_ring::RingCursorSpec {
                                loop_depth: depth,
                                offset: wslot,
                                stages,
                                phase_xor: u32::from(wphase),
                                sub_lap: 1,
                                outer_k_tiles: outer_k,
                                tracked_cursor: tracked,
                            },
                        );
                        body.push(format!("mad.lo.u32 %r_bar, %r_rslot, 8, {bar_base};"));
                        body.push("add.u32 %r_bar, %r_bar, %r_smem;".into());
                        emit_mbar_try_wait_spin(
                            &mut body,
                            &format!("L_PREWAIT_{op_idx}"),
                            "%p_wait",
                            "%r_bar",
                            "%r_rpar",
                            wait_scope,
                        )
                        .map_err(ScheduleLowerError::UnsupportedFeature)?;
                        if is_tmem_ring_empty {
                            body.push("tcgen05.fence::after_thread_sync;".into());
                        }
                        body.push(format!("{l_rskip}:"));
                        if guarded {
                            body.push(format!("{pre_skip}:"));
                        }
                    }
                }
                if let Some(&tr) = tmem_rings.get(ring) {
                    if let Some(depth) = tma_ring::op_ring_cycle_depth(prog, op_idx) {
                        tma_ring::emit_ring_cursor(
                            &mut body,
                            tma_ring::RingCursorSpec {
                                loop_depth: depth,
                                offset: *slot,
                                stages: tr.stages,
                                phase_xor: 0,
                                sub_lap: 0,
                                outer_k_tiles: ring_outer_k(depth),
                                tracked_cursor: None,
                            },
                        );
                        body.push(format!("mul.lo.u32 %r_tmem_turn, %r_rslot, {};", tr.turn_cols));
                    } else {
                        body.push(format!("mov.u32 %r_tmem_turn, {};", slot * tr.turn_cols));
                    }
                    active_tmem_turn_reg = Some("%r_tmem_turn");
                    continue;
                }
                if *for_producer && hazards.slot_reads.contains(&(role, *ring, *slot)) {
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    emit_role_sync(&mut body, role_ctx)?;
                    hazards.clear_role(role);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                }
                if !*for_producer {
                    if let Some(q) = unawaited_cp_commits.get_mut(&role)
                        && let Some(pos) = q.iter().position(|&x| x == (*ring, *slot))
                    {
                        let newer = (q.len() - 1 - pos) as u32;
                        emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                        emit_cp_async_wait(&mut body, newer);
                        if supports_mbarrier_parity(target) {
                            emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                                .map_err(ScheduleLowerError::UnsupportedFeature)?;
                        }
                        emit_role_sync(&mut body, role_ctx)?;
                        hazards.clear_role(role);
                        if guarded {
                            body.push(format!("{skip}:"));
                        }
                        q.drain(..=pos);
                    }
                    if let Some(bound) = consumer_ring_phys_bindings.get(&op_idx) {
                        let (base, bps, _, _) = ring_smem[ring];
                        let dyn_depth = tma_ring::op_ring_cycle_depth(prog, op_idx);
                        let stages = ring_specs[ring].stages;
                        let tracked = tracked_ring_idx.get(ring).copied();
                        for (&vid, &phys_off) in bound {
                            let binding = if let Some(depth) = dyn_depth {
                                tma_ring::RingBinding {
                                    ring: *ring,
                                    slot: *slot,
                                    static_off: base + phys_off,
                                    dyn_cycle: Some((depth, stages, bps, ring_outer_k(depth), tracked)),
                                }
                            } else {
                                tma_ring::RingBinding {
                                    ring: *ring,
                                    slot: *slot,
                                    static_off: base + slot * bps + phys_off,
                                    dyn_cycle: None,
                                }
                            };
                            consumer_ring_view_off.insert(vid, binding);
                        }
                    }
                }
            }
            ScheduleOp::RingRelease {
                ring,
                slot,
                for_producer,
                ..
            } => {
                if tmem_rings.contains_key(ring) {
                    active_tmem_turn_reg = None;
                    continue;
                }
                if *for_producer {
                    if dirty_cp_async_slots.remove(&(role, *ring, *slot)) {
                        let rs = ring_specs[ring];
                        commit_role_cp_async(
                            &mut body,
                            role_ctx,
                            guarded,
                            &skip,
                            (*ring, *slot),
                            rs.producer_role == rs.consumer_role,
                            target,
                            &mut unawaited_cp_commits,
                            &mut hazards,
                        )?;
                    }
                    if supports_mbarrier_parity(target)
                        && !tma_ring::ring_is_tma(&tma_plan, *ring)
                        && let Some(&(bar, fslot, count, prod_role)) =
                            access_plan.ring_full_flushes.get(&op_idx)
                    {
                        let bar_spec = barrier_specs[&bar];
                        let prod_ctx = role_of(prod_role);
                        let rel_dyn = tma_ring::op_ring_cycle_depth(prog, op_idx)
                            .map(|d| (d, ring_specs[ring].stages, ring_outer_k(d), tracked_ring_idx.get(ring).copied()));
                        flush_deferred_ring_arrivals(
                            &mut body,
                            prod_ctx,
                            !in_disjoint_role && prod_ctx.is_partial(),
                            &format!("L_REL_ARR_{op_idx}"),
                            count,
                            DeferredArrivalBar {
                                base_off: barrier_offsets[&bar],
                                slot: fslot,
                                dyn_cycle: rel_dyn,
                                scope: bar_spec.scope,
                                cluster_ctas,
                            },
                            &mut hazards,
                        )?;
                    }
                } else {
                    consumer_ring_view_off.retain(|_, b| !(b.ring == *ring && b.slot == *slot));
                }
            }
            ScheduleOp::TmemAlloc { .. } => {
                if in_disjoint_role {
                    emit_role_sync(&mut body, role_ctx)?;
                    hazards.clear_role(role);
                } else if !hazards.is_empty() {
                    emit_bar_sync(&mut body, 0);
                    hazards.clear_all();
                }
            }
            ScheduleOp::ClusterPeerRelease { .. } => {
                if !remaining_only_tmem_close {
                    if in_disjoint_role {
                        product::emit_tmem_role_sync(&mut body, tmem.group, role_ctx)?;
                        hazards.clear_role(role);
                    } else {
                        emit_tmem_sync_barrier(&mut body, tmem.group);
                        hazards.clear_all();
                    }
                }
            }
            ScheduleOp::TmemDealloc { .. } => {
                if in_disjoint_role && has_in_role_tmem_dealloc {
                    body.push("tcgen05.fence::before_thread_sync;".into());
                    emit_role_sync(&mut body, role_ctx)?;
                    hazards.clear_role(role);
                    body.push("setp.lt.u32 %p_r0, %r_tid, 32;".into());
                    body.push(format!("@!%p_r0 bra L_TMEM_FREED_{op_idx};"));
                    body.push("tcgen05.fence::after_thread_sync;".into());
                    emit_tmem_dealloc(&mut body, tmem.group, "%r_tmem", tmem.columns, None);
                    body.push(format!("L_TMEM_FREED_{op_idx}:"));
                } else if !remaining_only_tmem_close {
                    if in_disjoint_role {
                        product::emit_tmem_role_sync(&mut body, tmem.group, role_ctx)?;
                        hazards.clear_role(role);
                    } else {
                        emit_tmem_sync_barrier(&mut body, tmem.group);
                        hazards.clear_all();
                    }
                }
            }
            ScheduleOp::AsyncCopy { src, dst, ring, slot, bytes, multicast_mask, .. } => {
                if let Some((prod_op, dst_id)) = fused_by_direct_copy
                    .get(&op_idx)
                    .map(|fl| (fl.product_op, fl.drain_dst_view))
                    .or_else(|| products.reg_drain_copies.get(&op_idx).copied())
                    && let Some(prod) = products.by_op.get(&prod_op)
                {
                    let dst_v = view_by_id[&dst_id];
                    let dst_st = view_storage[&dst_id];
                    if let (
                        Some(TileOpAttachment::TmaTransfer { drain, .. }),
                        ViewStorage::Tma { param_reg_idx, .. },
                    ) = (prog.op_attachment(op_idx), dst_st)
                    {
                        let vp = &tma_plan.views[&dst_id];
                        let &(stage_off, buf_cnt) = reg_tma_stage.get(&role).ok_or_else(|| {
                            ScheduleLowerError::UnsupportedFeature(
                                "Reg -> GMEM TmaTransfer missing SMEM staging allocation".into(),
                            )
                        })?;
                        let (wg_bar0, wg_bar1) = reg_tma_wg_bars.get(&role).copied().unwrap_or((0, 0));
                        if op_sub_wg.is_some() {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "SubWg is not supported on Reg -> GMEM TmaTransfer".into(),
                            ));
                        }
                        let tma_reg = format!("%rd_buf{param_reg_idx}");
                        emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                        let reg_overlap = tma_ring::emit_wgmma_reg_tma_store(
                            &mut body,
                            role_ctx,
                            op_idx,
                            tma_ring::WgmmaRegTmaStoreSpec {
                                wg_bar_ids: (wg_bar0, wg_bar1),
                                atom_n: prod.atom.n,
                                tma_reg: &tma_reg,
                                vp,
                                dst_dtype: dst_v.dtype,
                                n_cols: prod.n,
                                stage_off,
                                buf_cnt,
                                cluster_gt1: cluster_ctas > 1,
                                tile_map: tile_map_by_id.get(&dst_id).copied(),
                                active_loop_trips: &active_loop_trips,
                                drain_mode: *drain,
                                allow_overlap_waves: allow_reg_tma_overlap.contains(&(seg_idx, op_idx)),
                            },
                        )?;
                        if reg_overlap {
                            pending_reg_tma_exit_drains.push((role_ctx, active_loops.len(), op_idx));
                        }
                        if guarded {
                            body.push(format!("{skip}:"));
                        }
                        continue;
                    }
                    let dst_mapped = tile_map_by_id.contains_key(&dst_id);
                    let drain_mode = match prog.op_attachment(op_idx) {
                        Some(TileOpAttachment::Drain(m)) => *m,
                        _ => DrainMode::Store,
                    };
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    let wg_pair_ok = matches!(prod.atom.kind, rime_cute::MmaAtomKind::Wgmma)
                        && can_wgmma_2d_pair_store(
                            dst_v,
                            dst_st,
                            drain_mode,
                            tile_map_by_id.get(&dst_id).copied(),
                        );
                    if wg_pair_ok {
                        if matches!(dst_v.dtype, ScalarDType::Bf16 | ScalarDType::F16) {
                            max_tmem_st_regs = max_tmem_st_regs.max(1);
                        }
                        if let ViewStorage::Gmem { is_output, slot_idx, .. } = dst_st {
                            let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                            let align = if dst_v.dtype == ScalarDType::F32 { 8 } else { 4 };
                            let cur = &mut starts[usize::from(slot_idx)];
                            *cur = (*cur).max(align);
                        }
                    }
                    let wg_pair_closure = |b: &mut Vec<String>, row_off: u32, col_off: u32, pairs: &[(String, String)]| {
                        let ViewStorage::Gmem { param_reg_idx, .. } = dst_st else {
                            unreachable!()
                        };
                        emit_wgmma_2d_row_pair_stores(
                            b,
                            (dst_v, param_reg_idx),
                            (
                                drain_mode,
                                tile_map_by_id[&dst_id],
                                tiled_report.views_needing_tail_bounds.contains(&dst_id),
                            ),
                            &active_loop_trips,
                            row_off,
                            col_off,
                            pairs,
                        )
                    };
                    let swg_drain_skip = emit_deferred_sub_wg_wait(&mut body, op_idx, span, deferred_sub_wg_wait)?;
                    emit_fused_product_drain_common(
                        &mut body,
                        (prod, prod_op, role_ctx),
                        (dst_v, dst_st, dst_id, dst_mapped),
                        (drain_mode, None, rbs_shared_stage_off, target),
                        &tiled_ctx,
                        (&mut arg_starts, &mut ret_starts),
                        wg_pair_ok.then_some(&wg_pair_closure as product::StoreWgmmaRowPairsFn<'_>),
                    )?;
                    if let Some(l) = swg_drain_skip {
                        body.push(format!("{l}:"));
                    }
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if let Some(TileOpAttachment::TmaTransfer { ring_cycle_depth, drain, defer_wait }) = op_att {
                    copy_exec_kinds.insert(op_idx, CopyExecKind::HardwareAsync);
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    match (view_storage[src], view_storage[dst]) {
                        (ViewStorage::Tma { param_reg_idx, .. }, ViewStorage::Smem { .. }) => {
                            let rid = ring.expect("validated TmaTransfer load ring");
                            let (ring_base, bps, full_bar, _) = ring_smem[&rid];
                            let d_base = ring_copy_phys_view_base[&op_idx];
                            let vp = &tma_plan.views[src];
                            let tma_reg = format!("%rd_buf{param_reg_idx}");
                            let single_lane_tma = in_disjoint_role
                                && active_loops
                                    .iter()
                                    .any(|l| l.3 == Some(AsyncLoopKind::TmaProducer));
                            tma_ring::emit_tma_ring_load(
                                &mut body,
                                role_ctx,
                                single_lane_tma,
                                op_idx,
                                &tma_reg,
                                vp,
                                ring_base,
                                bps,
                                d_base,
                                barrier_offsets[&full_bar],
                                *slot,
                                ring_specs[&rid].stages,
                                *ring_cycle_depth,
                                ring_cycle_depth.map_or(0, ring_outer_k),
                                tracked_ring_idx.get(&rid).copied(),
                                tile_map_by_id.get(src).copied(),
                                &active_loop_trips,
                                *multicast_mask,
                                schedule.cta_group,
                            )?;
                        }
                        (ViewStorage::Smem { offset: src_off, .. }, ViewStorage::Tma { param_reg_idx, .. }) => {
                            let vp = &tma_plan.views[dst];
                            let src_ring = consumer_ring_view_off.get(src).copied();
                            let smem_src_off = src_ring.map_or(src_off, |b| b.static_off);
                            let tma_reg = format!("%rd_buf{param_reg_idx}");
                            tma_ring::emit_tma_store(
                                &mut body,
                                role_ctx,
                                op_idx,
                                &tma_reg,
                                vp,
                                smem_src_off,
                                src_ring,
                                tile_map_by_id.get(dst).copied(),
                                &active_loop_trips,
                                *drain,
                                *defer_wait,
                            )?;
                        }
                        (ViewStorage::Tmem, ViewStorage::Tma { param_reg_idx, .. }) => {
                            let vp = &tma_plan.views[dst];
                            let (stage_off, buf_cnt) = tmem_tma_stage.ok_or_else(|| {
                                ScheduleLowerError::UnsupportedFeature(
                                    "TMEM -> GMEM TmaTransfer missing SMEM staging allocation".into(),
                                )
                            })?;
                            let slice = &tmem.slices[&op_idx];
                            let n_cols = view_by_id[src].shape[1] as u32;
                            let tma_reg = format!("%rd_buf{param_reg_idx}");
                            let (wait_pos, overlap_waves) = tma_ring::emit_tmem_tma_store(
                                &mut body,
                                role_ctx,
                                op_idx,
                                tma_ring::TmemTmaStoreSpec {
                                    cta_group: tmem.group,
                                    tmem_rows: view_by_id[src].shape[0] as u32,
                                    tma_reg: &tma_reg,
                                    vp,
                                    dst_dtype: view_by_id[dst].dtype,
                                    n_cols,
                                    slice,
                                    stage_off,
                                    buf_cnt,
                                    tmem_turn_reg: active_tmem_turn_reg,
                                    tile_map: tile_map_by_id.get(dst).copied(),
                                    active_loop_trips: &active_loop_trips,
                                    drain_mode: *drain,
                                    allow_overlap_waves: allow_tmem_tma_overlap.contains(&(seg_idx, op_idx)),
                                },
                            )?;
                            if overlap_waves {
                                pending_tmem_tma_exit_drains.push((role_ctx, active_loops.len(), op_idx));
                            }
                            emit_tmem_drain_completion(
                                &mut body,
                                &td_env,
                                (seg_pos, op_idx),
                                role_ctx,
                                ring_outer_k,
                                (!active_loops.is_empty(), wait_pos, !guarded),
                                (&mut spliced_tmem_empty_arrives, &mut seg_last_tmem_wait),
                            )?;
                        }
                        _ => {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "TmaTransfer requires TMA<->SMEM or TMEM->TMA endpoints".into(),
                            ));
                        }
                    }
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                let copy_bytes = u32::try_from(*bytes).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature(format!(
                        "AsyncCopy byte count {bytes} exceeds u32"
                    ))
                })?;
                let src_v = view_by_id[src];
                let dst_v = view_by_id[dst];
                let src_st = view_storage[src];
                let dst_st = view_storage[dst];
                let smem_reads = filter_mutable_views(&view_storage, std::slice::from_ref(src));
                let smem_writes = filter_mutable_views(&view_storage, std::slice::from_ref(dst));
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                let drain_mode = match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::Drain(m)) => *m,
                    _ => DrainMode::Store,
                };
                let src_mapped = tile_map_by_id.contains_key(src);
                let dst_mapped = tile_map_by_id.contains_key(dst);
                let l_cp = format!("L_CP_{op_idx}");
                let l_cpe = format!("L_CPE_{op_idx}");
                let cp_dyn_depth = tma_ring::op_ring_cycle_depth(prog, op_idx);
                let ring_copy_phys = |rid: u32, rslot: u32| -> Result<(u32, tma_ring::RingBinding, u32), ScheduleLowerError> {
                    let cp = access_plan.ring_copies[&op_idx];
                    let (base, bps, _, _) = ring_smem[&rid];
                    let s_off = u32::try_from(cp.src_byte_offset).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("ring src offset exceeds u32".into())
                    })?;
                    let d_base = ring_copy_phys_view_base[&op_idx];
                    let d_rel = u32::try_from(cp.dst_view_byte_offset).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("ring dst rel offset exceeds u32".into())
                    })?;
                    let binding = if let Some(depth) = cp_dyn_depth {
                        tma_ring::RingBinding {
                            ring: rid,
                            slot: rslot,
                            static_off: base + d_base,
                            dyn_cycle: Some((
                                depth,
                                ring_specs[&rid].stages,
                                bps,
                                ring_outer_k(depth),
                                tracked_ring_idx.get(&rid).copied(),
                            )),
                        }
                    } else {
                        tma_ring::RingBinding::static_only(base + rslot * bps + d_base)
                    };
                    Ok((s_off, binding, d_rel))
                };
                let mut deferred_cp = false;
                if !matches!(src_st, ViewStorage::Tmem)
                    && !matches!(dst_st, ViewStorage::Tmem)
                    && (src_mapped || dst_mapped || drain_mode == DrainMode::ReduceAdd)
                {
                    if src_v.dtype == ScalarDType::F4E2M1 || dst_v.dtype == ScalarDType::F4E2M1 {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "tiled mapped AsyncCopy does not support sub-byte F4E2M1 directly".into(),
                        ));
                    }
                    let src_eb = u32::from(scalar_elem_bytes(src_v.dtype));
                    let dst_eb = u32::from(scalar_elem_bytes(dst_v.dtype));
                    let src_ring = consumer_ring_view_off.get(src).copied();
                    let (src_byte_off, dst_ring_view_base, dst_view_byte_off) = if let Some(rid) = ring {
                        let (s_off, v_bind, d_rel) = ring_copy_phys(*rid, *slot)?;
                        (s_off, Some(v_bind), d_rel)
                    } else {
                        if matches!(dst_st, ViewStorage::Smem { .. }) {
                            consumer_ring_view_off.remove(dst);
                        }
                        (0u32, None, 0u32)
                    };
                    let smem_base_aligned = |st: ViewStorage,
                                             ring_bind: Option<tma_ring::RingBinding>,
                                             rel_off: u32,
                                             align: u32|
                     -> bool {
                        match st {
                            ViewStorage::Smem { offset, .. } => {
                                rel_off.is_multiple_of(align)
                                    && if let Some(rb) = ring_bind {
                                        rb.static_off.is_multiple_of(align)
                                            && rb.dyn_cycle.is_none_or(|(_, _, bps, _, _)| bps.is_multiple_of(align))
                                    } else {
                                        offset.is_multiple_of(align)
                                    }
                            }
                            _ => true,
                        }
                    };
                    let find_panel_width = |dst_map: Option<&ViewTileMap>| -> Option<u8> {
                        if drain_mode != DrainMode::Store
                            || src_v.dtype != dst_v.dtype
                            || !matches!(src_eb, 1 | 2 | 4)
                        {
                            return None;
                        }
                        [16u8, 4u8].into_iter().find(|&w| {
                            let w32 = u32::from(w);
                            copy_bytes.is_multiple_of(w32)
                                && src_byte_off.is_multiple_of(w32)
                                && dst_view_byte_off.is_multiple_of(w32)
                                && smem_base_aligned(src_st, src_ring, src_byte_off, w32)
                                && smem_base_aligned(dst_st, dst_ring_view_base, dst_view_byte_off, w32)
                                && product::contiguous_panels_bytes(src_v, tile_map_by_id.get(src).copied(), w32)
                                && product::contiguous_panels_bytes(dst_v, dst_map, w32)
                        })
                    };
                    // Use `cp.async` for ringed copies, MMA matrix tiles, and top-level coalesced
                    // prologues; unringed non-matrix copies inside loops use vectorized `v4.b32`
                    // loads/stores so single-stage staging loops stay `LoadsInFlight`-clean.
                    let cp_width: Option<u8> = if matches!(src_st, ViewStorage::Gmem { .. })
                        && matches!(dst_st, ViewStorage::Smem { .. })
                        && supports_cp_async(target)
                        && (ring.is_some() || dst_st.matrix().is_some() || active_loops.is_empty())
                    {
                        find_panel_width(None)
                    } else {
                        None
                    };
                    let vec_store_width: Option<u8> = if cp_width.is_none() {
                        find_panel_width(tile_map_by_id.get(dst).copied())
                    } else {
                        None
                    };
                    emit_role_local_tid(&mut body, span, "%r_i");
                    if let Some(cp_w) = cp_width
                        && let ViewStorage::Gmem { is_output, slot_idx, .. } = src_st
                    {
                        // A mapped row can end at the tile boundary or beyond it. Each panel
                        // is entirely valid or entirely padding, so cp.async zero fill suffices.
                        let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                        let align = &mut starts[usize::from(slot_idx)];
                        *align = (*align).max(cp_w);
                        if cp_w == 16 && dst_st.matrix().is_some() {
                            emit_cp_async_mapped_matrix_copy(
                                &mut body,
                                &format!("{op_idx}"),
                                span.threads,
                                (src_v, src_st, src_byte_off),
                                (dst_v, dst_st, dst_ring_view_base, dst_view_byte_off),
                                copy_bytes,
                                &tiled_ctx,
                            )?;
                        } else {
                            let w32 = u32::from(cp_w);
                            let elems_per = w32 / src_eb;
                            let panels = copy_bytes / w32;
                            body.push(format!("{l_cp}:"));
                            body.push(format!("setp.ge.u32 %p_done, %r_i, {panels};"));
                            body.push(format!("@%p_done bra {l_cpe};"));
                            body.push(format!(
                                "mad.lo.u32 %r_idx, %r_i, {elems_per}, {};",
                                src_byte_off / src_eb
                            ));
                            let (_, pred) = emit_view_elem_addr(
                                &mut body, src_v, src_st, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            if pred {
                                body.push(format!("selp.u32 %r_tmp, {w32}, 0, %p_inb;"));
                            }
                            body.push(format!(
                                "mad.lo.u32 %r_idx, %r_i, {elems_per}, {};",
                                dst_view_byte_off / dst_eb
                            ));
                            emit_view_elem_addr(
                                &mut body, dst_v, dst_st, dst_ring_view_base, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            emit_cp_async(
                                &mut body,
                                CopyAtom::CpAsync { bytes: cp_w, cache_global: cp_w == 16 },
                                "%r_saddr",
                                "%rd_a",
                                pred.then_some("%r_tmp"),
                            );
                            body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                            body.push(format!("bra {l_cp};"));
                            body.push(format!("{l_cpe}:"));
                        }
                        if let Some(rs) = ring.map(|r| (role, r, *slot)) {
                            dirty_cp_async_slots.insert(rs);
                        } else {
                            pending_unringed_cp.entry(role).or_default().push((*dst, active_loops.len()));
                        }
                        copy_exec_kinds.insert(op_idx, CopyExecKind::HardwareAsync);
                        deferred_cp = ring.is_none();
                    } else if let Some(vw) = vec_store_width {
                        used_vec_cp = true;
                        let w32 = u32::from(vw);
                        let elems_per = w32 / src_eb;
                        for st in [src_st, dst_st] {
                            if let ViewStorage::Gmem { is_output, slot_idx, .. } = st {
                                let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                                let cur = &mut starts[usize::from(slot_idx)];
                                *cur = (*cur).max(vw);
                            }
                        }
                        let panels = copy_bytes / w32;
                        body.push(format!("{l_cp}:"));
                        body.push(format!("setp.ge.u32 %p_done, %r_i, {panels};"));
                        body.push(format!("@%p_done bra {l_cpe};"));
                        body.push(format!("mad.lo.u32 %r_idx, %r_i, {elems_per}, {};", src_byte_off / src_eb));
                        let (sg, sp) = emit_view_elem_addr(
                            &mut body, src_v, src_st, src_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        let s_space = if sg { "global" } else { "shared" };
                        let s_addr = if sg { "%rd_a" } else { "%r_saddr" };
                        if vw == 16 {
                            if sp {
                                body.push("mov.b32 %r_cp0, 0; mov.b32 %r_cp1, 0; mov.b32 %r_cp2, 0; mov.b32 %r_cp3, 0;".into());
                                body.push(format!("@%p_inb ld.{s_space}.v4.b32 {{%r_cp0, %r_cp1, %r_cp2, %r_cp3}}, [{s_addr}];"));
                            } else {
                                body.push(format!("ld.{s_space}.v4.b32 {{%r_cp0, %r_cp1, %r_cp2, %r_cp3}}, [{s_addr}];"));
                            }
                        } else if sp {
                            body.push("mov.b32 %r_cp0, 0;".into());
                            body.push(format!("@%p_inb ld.{s_space}.b32 %r_cp0, [{s_addr}];"));
                        } else {
                            body.push(format!("ld.{s_space}.b32 %r_cp0, [{s_addr}];"));
                        }
                        body.push(format!("mad.lo.u32 %r_idx, %r_i, {elems_per}, {};", dst_view_byte_off / src_eb));
                        let (dg, dp) = emit_view_elem_addr(
                            &mut body, dst_v, dst_st, dst_ring_view_base, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        let d_space = if dg { "global" } else { "shared" };
                        let d_addr = if dg { "%rd_a" } else { "%r_saddr" };
                        let pfx = if dp { "@%p_inb " } else { "" };
                        if vw == 16 {
                            body.push(format!("{pfx}st.{d_space}.v4.b32 [{d_addr}], {{%r_cp0, %r_cp1, %r_cp2, %r_cp3}};"));
                        } else {
                            body.push(format!("{pfx}st.{d_space}.b32 [{d_addr}], %r_cp0;"));
                        }
                        body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                        body.push(format!("bra {l_cp};"));
                        body.push(format!("{l_cpe}:"));
                        copy_exec_kinds.insert(op_idx, CopyExecKind::VectorizedTmem);
                    } else if drain_mode == DrainMode::ReduceAdd {
                        copy_exec_kinds.insert(op_idx, CopyExecKind::ElementReduceAdd);
                        if !copy_bytes.is_multiple_of(4) || !src_byte_off.is_multiple_of(src_eb) {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "ReduceAdd AsyncCopy op {op_idx} requires F32 element-aligned byte interval"
                            )));
                        }
                        emit_mapped_elem_copy_loop(
                            &mut body, (&l_cp, &l_cpe), (copy_bytes / 4, src_byte_off / src_eb, span.threads),
                            (src_v, src_st, src_ring), &tiled_ctx, |b| {
                                let (dg, dp) = emit_view_elem_addr(
                                    b, dst_v, dst_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                                )?;
                                emit_store_elem_f32(
                                    b, dg, dp, drain_mode, if dg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_a",
                                )
                            },
                        )?;
                    } else {
                        // Exact byte-interval raw copy `[src_byte_off .. src_byte_off + copy_bytes)`
                        // preserving raw element bits across all dtypes, mapped prefixes, and split
                        // ring copies (tail-out-of-bounds reads zero-pad, tail stores skip).
                        copy_exec_kinds.insert(
                            op_idx,
                            CopyExecKind::ByteLoop { with_div_rem: src_eb > 1 || dst_eb > 1 },
                        );
                        body.push(format!("{l_cp}:"));
                        body.push(format!("setp.ge.u32 %p_done, %r_i, {copy_bytes};"));
                        body.push(format!("@%p_done bra {l_cpe};"));
                        if src_byte_off > 0 {
                            body.push(format!("add.u32 %r_k, %r_i, {src_byte_off};"));
                        } else {
                            body.push("mov.u32 %r_k, %r_i;".into());
                        }
                        if src_eb > 1 {
                            body.push(format!("div.u32 %r_idx, %r_k, {src_eb};"));
                            body.push(format!("rem.u32 %r_col, %r_k, {src_eb};"));
                        } else {
                            body.push("mov.u32 %r_idx, %r_k;".into());
                        }
                        let (sg, sp) = emit_view_elem_addr(
                            &mut body, src_v, src_st, src_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        if src_eb > 1 {
                            if sg {
                                body.push("cvt.u64.u32 %rd_off, %r_col;".into());
                                body.push("add.u64 %rd_a, %rd_a, %rd_off;".into());
                            } else {
                                body.push("add.u32 %r_saddr, %r_saddr, %r_col;".into());
                            }
                        }
                        let s_space = if sg { "global" } else { "shared" };
                        let s_addr = if sg { "%rd_a" } else { "%r_saddr" };
                        if sp {
                            body.push("mov.u32 %r_row, 0;".into());
                            body.push(format!("@%p_inb ld.{s_space}.u8 %r_row, [{s_addr}];"));
                        } else {
                            body.push(format!("ld.{s_space}.u8 %r_row, [{s_addr}];"));
                        }
                        if dst_view_byte_off > 0 {
                            body.push(format!("add.u32 %r_k, %r_i, {dst_view_byte_off};"));
                        } else {
                            body.push("mov.u32 %r_k, %r_i;".into());
                        }
                        if dst_eb > 1 {
                            body.push(format!("div.u32 %r_idx, %r_k, {dst_eb};"));
                            body.push(format!("rem.u32 %r_col, %r_k, {dst_eb};"));
                        } else {
                            body.push("mov.u32 %r_idx, %r_k;".into());
                        }
                        let (dg, dp) = emit_view_elem_addr(
                            &mut body, dst_v, dst_st, dst_ring_view_base, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        if dst_eb > 1 {
                            if dg {
                                body.push("cvt.u64.u32 %rd_off, %r_col;".into());
                                body.push("add.u64 %rd_a, %rd_a, %rd_off;".into());
                            } else {
                                body.push("add.u32 %r_saddr, %r_saddr, %r_col;".into());
                            }
                        }
                        let d_space = if dg { "global" } else { "shared" };
                        let d_addr = if dg { "%rd_a" } else { "%r_saddr" };
                        if dp {
                            body.push(format!("@%p_inb st.{d_space}.u8 [{d_addr}], %r_row;"));
                        } else {
                            body.push(format!("st.{d_space}.u8 [{d_addr}], %r_row;"));
                        }
                        body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                        body.push(format!("bra {l_cp};"));
                        body.push(format!("{l_cpe}:"));
                    }
                } else {
                match (src_st, dst_st) {
                    (
                        ViewStorage::Gmem {
                            param_reg_idx: src_p,
                            is_output: src_out,
                            slot_idx: src_slot,
                        },
                        ViewStorage::Smem { offset: dst_off, .. },
                    ) => {
                        let (src_byte_off, dst_base, dst_dyn_reg, dst_off_in_view) = if let Some(rid) = ring {
                            let (s_off, v_bind, d_rel) = ring_copy_phys(*rid, *slot)?;
                            let dreg = if v_bind.dyn_cycle.is_some() {
                                tma_ring::emit_ring_stage_offset(&mut body, v_bind, "%r_rstage");
                                Some("%r_rstage")
                            } else {
                                None
                            };
                            (s_off, v_bind.static_off, dreg, d_rel)
                        } else {
                            consumer_ring_view_off.remove(dst);
                            (0u32, dst_off, None, 0)
                        };
                        let smem_dst_base = dst_base + dst_off_in_view;
                        emit_role_local_tid(&mut body, span, "%r_i");
                        let aligned_cp = supports_cp_async(target)
                            && copy_bytes.is_multiple_of(4)
                            && src_byte_off.is_multiple_of(4)
                            && smem_dst_base.is_multiple_of(4);
                        if aligned_cp {
                            copy_exec_kinds.insert(op_idx, CopyExecKind::HardwareAsync);
                            let width: u8 = if copy_bytes.is_multiple_of(16)
                                && src_byte_off.is_multiple_of(16)
                                && smem_dst_base.is_multiple_of(16)
                            {
                                16
                            } else {
                                4
                            };
                            let w32 = u32::from(width);
                            let starts = if src_out { &mut ret_starts } else { &mut arg_starts };
                            let cur = &mut starts[usize::from(src_slot)];
                            *cur = (*cur).max(width);
                            let chunks = copy_bytes / w32;
                            body.push(format!("{l_cp}:"));
                            body.push(format!("setp.ge.u32 %p_done, %r_i, {chunks};"));
                            body.push(format!("@%p_done bra {l_cpe};"));
                            body.push(format!("mul.lo.u32 %r_off, %r_i, {w32};"));
                            emit_gmem_byte_addr(&mut body, src_p, "%r_off", src_byte_off);
                            dst_st.copy_address(&mut body, dst_base, dst_off_in_view, "%r_off", dst_dyn_reg);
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
                            finish_cp_async_loop(
                                &mut body, span.threads, &l_cp, &l_cpe, role, *dst, active_loops.len(),
                                ring.map(|r| (role, r, *slot)), &mut dirty_cp_async_slots, &mut pending_unringed_cp,
                            );
                            deferred_cp = ring.is_none();
                        } else {
                            copy_exec_kinds.insert(
                                op_idx,
                                CopyExecKind::ByteLoop { with_div_rem: false },
                            );
                            body.push(format!("{l_cp}:"));
                            body.push(format!("setp.ge.u32 %p_done, %r_i, {copy_bytes};"));
                            body.push(format!("@%p_done bra {l_cpe};"));
                            emit_gmem_byte_addr(&mut body, src_p, "%r_i", src_byte_off);
                            body.push("ld.global.u8 %r_tmp, [%rd_a];".into());
                            dst_st.copy_address(&mut body, dst_base, dst_off_in_view, "%r_i", dst_dyn_reg);
                            body.push("st.shared.u8 [%r_saddr], %r_tmp;".into());
                            body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                            body.push(format!("bra {l_cp};"));
                            body.push(format!("{l_cpe}:"));
                        }
                    }
                    (ViewStorage::Tmem, ViewStorage::Gmem { .. } | ViewStorage::Smem { .. }) => {
                        copy_exec_kinds.insert(op_idx, CopyExecKind::VectorizedTmem);
                        if span.threads != 128 || !span.start.is_multiple_of(128) {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "TMEM drain requires a 128-thread warpgroup-aligned role".into(),
                            ));
                        }
                        if src_v.shape.len() != 2 || !matches!(src_v.shape[0], 64 | 128) {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "TMEM drain requires 2D [64|128, N] view, got {:?}",
                                src_v.shape
                            )));
                        }
                        let dst_ring_override = if let Some(rid) = ring {
                            let (_, mut v_bind, d_rel) = ring_copy_phys(*rid, *slot)?;
                            v_bind.static_off += d_rel;
                            Some(v_bind)
                        } else {
                            if matches!(dst_st, ViewStorage::Smem { .. }) {
                                consumer_ring_view_off.remove(dst);
                            }
                            None
                        };
                        let slice = &tmem.slices[&op_idx];
                        if matches!(src_v.dtype, ScalarDType::Bf16 | ScalarDType::F16)
                            && src_v.dtype == dst_v.dtype
                            && let ViewStorage::Smem { offset: dst_off, .. } = dst_st
                        {
                            // Packed 16-bit TMEM -> SMEM drain (`LDTM.32x32b.x{chunk}.b32` +
                            // `st.shared.b32`, honoring swizzled SMEM matrices and gapped slices).
                            let binding = access_plan.tmem_bindings[&op_idx];
                            let d_base = dst_ring_override.map_or(dst_off, |b| b.static_off);
                            let dst_dyn_reg = if let Some(rb) = dst_ring_override
                                && rb.dyn_cycle.is_some()
                            {
                                tma_ring::emit_ring_stage_offset(&mut body, rb, "%r_rstage");
                                Some("%r_rstage")
                            } else {
                                None
                            };
                            let k_elems = src_v.shape[1] as u32;
                            let dst_col_major = is_col_major_2d(dst_v);
                            let (chunk, reg_names) = begin_packed_tmem_col_loop(
                                &mut body, span, slice, binding.cols, &l_cp, &l_cpe, &mut max_tmem_st_regs,
                            );
                            let reg_refs: Vec<&str> = reg_names.iter().map(String::as_str).collect();
                            slice.emit_address(&mut body);
                            emit_tcgen05_ld(&mut body, Tcgen05LdShape::S32x32b, &reg_refs, "%r_idx");
                            emit_tcgen05_wait_ld(&mut body);
                            for j in 0..chunk {
                                let src_reg = reg_refs[j as usize];
                                if j == 0 {
                                    body.push("mov.u32 %r_k, %r_col;".into());
                                } else {
                                    body.push(format!("add.u32 %r_k, %r_col, {j};"));
                                }
                                body.push("shl.b32 %r_k, %r_k, 1;".into());
                                if !dst_col_major {
                                    body.push(format!("mad.lo.u32 %r_idx, %r_i, {k_elems}, %r_k;"));
                                    body.push("mul.lo.u32 %r_saddr, %r_idx, 2;".into());
                                    if let Some(m) = dst_st.matrix() {
                                        m.pack_addr_with_reg(&mut body, "%r_saddr", d_base, dst_dyn_reg);
                                    } else {
                                        if d_base != 0 {
                                            body.push(format!("add.u32 %r_saddr, %r_saddr, {d_base};"));
                                        }
                                        if let Some(dr) = dst_dyn_reg {
                                            body.push(format!("add.u32 %r_saddr, %r_saddr, {dr};"));
                                        }
                                        body.push("add.u32 %r_saddr, %r_saddr, %r_smem;".into());
                                    }
                                    body.push(format!("st.shared.b32 [%r_saddr], {src_reg};"));
                                } else {
                                    used_h_pair = true;
                                    body.push("mad.lo.u32 %r_idx, %r_k, 128, %r_i;".into());
                                    product::emit_pair_store(&mut body, dst_st, d_base, dst_dyn_reg, 256, src_reg);
                                }
                            }
                            body.push(format!("add.u32 %r_col, %r_col, {chunk};"));
                            body.push(format!("bra {l_cp};"));
                            body.push(format!("{l_cpe}:"));
                            product::emit_tmem_role_sync(&mut body, tmem.group, role_ctx)?;
                            hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                            if guarded {
                                body.push(format!("{skip}:"));
                            }
                            continue;
                        }
                        if src_v.dtype != ScalarDType::F32 {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "TMEM drain requires F32 view or packed BF16/F16 TMEM -> SMEM view".into(),
                            ));
                        }
                        let n_cols = src_v.shape[1] as u32;
                        let dst_col_major = is_col_major_2d(dst_v);
                        let is_rbs = drain_mode == DrainMode::ReleaseBeforeStore;
                        let oct_ok = (slice.gaps.is_empty() || is_rbs)
                            && can_oct_16b_store(
                                dst_v,
                                dst_st,
                                drain_mode,
                                tile_map_by_id.get(dst).copied(),
                                n_cols,
                                target,
                            );
                        let v4_ok = (slice.gaps.is_empty() || is_rbs)
                            && can_v4_f32_store(
                                dst_v,
                                dst_st,
                                drain_mode,
                                tile_map_by_id.get(dst).copied(),
                                n_cols,
                                target,
                            );
                        if (oct_ok || v4_ok) && let ViewStorage::Gmem { is_output, slot_idx, .. } = dst_st {
                            let req_align = if oct_ok || dst_v.dtype == ScalarDType::F32 { 16 } else { 8 };
                            let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                            let cur = &mut starts[usize::from(slot_idx)];
                            *cur = (*cur).max(req_align);
                        }
                        let store_scalar = |b: &mut Vec<String>, reg: &str, _: u32| -> Result<(), ScheduleLowerError> {
                            if dst_mapped || drain_mode == DrainMode::ReduceAdd {
                                b.push(format!("mad.lo.u32 %r_idx, %r_row, {n_cols}, %r_col;"));
                                let (dg, dp) = emit_view_elem_addr(
                                    b, dst_v, dst_st, dst_ring_override, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                                )?;
                                emit_store_elem_f32(
                                    b, dg, dp, drain_mode, if dg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, reg,
                                )
                            } else {
                                if dst_col_major {
                                    b.push(format!("mad.lo.u32 %r_idx, %r_col, {}, %r_row;", src_v.shape[0]));
                                } else {
                                    b.push(format!("mad.lo.u32 %r_idx, %r_row, {n_cols}, %r_col;"));
                                }
                                let d_glob = emit_phys_elem_addr(
                                    b, dst_v, dst_st, dst_ring_override, "%r_idx", "%rd_a", "%r_saddr",
                                )?;
                                emit_store_from_f32(
                                    b, d_glob, if d_glob { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, reg,
                                )
                            }
                        };
                        let quad_dst = QuadStoreDst {
                            view: dst_v,
                            storage: dst_st,
                            ring_override: dst_ring_override,
                            mapped: dst_mapped,
                            drain_mode,
                            row_reg: "%r_row",
                            n_cols,
                        };
                        let store_quad_closure = |b: &mut Vec<String>, regs: [&str; 4], _: u32| {
                            emit_store_quad_f32(b, quad_dst, &tiled_ctx, regs)
                        };
                        let store_oct_closure = |b: &mut Vec<String>, regs: [&str; 8], _: u32| {
                            emit_store_vec_f32(b, quad_dst, &tiled_ctx, &regs)
                        };
                        let (layout_b_delta, layout_f, segments) = product::tmem_drain_layout_segments(
                            tmem.group,
                            src_v.shape[0] as u32,
                            n_cols,
                            !slice.gaps.is_empty(),
                        );
                        let drain_tag = format!("CP_{op_idx}");
                        let drain_spec = product::TmemDrainSegmentsSpec::new(
                            &drain_tag, (tmem.group, n_cols), role_ctx, active_tmem_turn_reg,
                            (layout_b_delta, layout_f), slice, &segments,
                        )
                        .with_rbs(is_rbs, rbs_shared_stage_off);
                        let drain_wait = product::emit_tmem_drain_segments(
                            &mut body,
                            drain_spec,
                            store_scalar,
                            v4_ok.then_some(&store_quad_closure as product::StoreQuadFn<'_>),
                            oct_ok.then_some(&store_oct_closure as product::StoreOctFn<'_>),
                        )?;
                        emit_tmem_drain_completion(
                            &mut body,
                            &td_env,
                            (seg_pos, op_idx),
                            role_ctx,
                            ring_outer_k,
                            (!active_loops.is_empty(), drain_wait, !guarded && matches!(dst_st, ViewStorage::Gmem { .. })),
                            (&mut spliced_tmem_empty_arrives, &mut seg_last_tmem_wait),
                        )?;
                    }
                    (ViewStorage::Smem { offset: src_off, .. }, ViewStorage::Tmem) => {
                        copy_exec_kinds.insert(op_idx, CopyExecKind::VectorizedTmem);
                        if span.threads != 128 || !span.start.is_multiple_of(128) || dst_v.shape.len() != 2 || dst_v.shape[0] != 128 {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "Smem -> TMEM stage requires 128-thread warpgroup-aligned [128, K] view".into(),
                            ));
                        }
                        if src_v.dtype != dst_v.dtype {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "Smem -> TMEM stage requires matching dtypes".into(),
                            ));
                        }
                        let src_ring = consumer_ring_view_off.get(src).copied();
                        let s_base = src_ring.map_or(src_off, |b| b.static_off);
                        let src_dyn_reg = if let Some(rb) = src_ring
                            && rb.dyn_cycle.is_some()
                        {
                            tma_ring::emit_ring_stage_offset(&mut body, rb, "%r_rstage");
                            Some("%r_rstage")
                        } else {
                            None
                        };
                        let binding = access_plan.tmem_bindings[&op_idx];
                        let slice = &tmem.slices[&op_idx];
                        let n_cols = binding.cols;
                        let is_16 = matches!(dst_v.dtype, ScalarDType::Bf16 | ScalarDType::F16);
                        let src_col_major = is_col_major_2d(src_v);
                        let k_elems = dst_v.shape[1] as u32;
                        let (chunk, reg_names) = begin_packed_tmem_col_loop(
                            &mut body, span, slice, n_cols, &l_cp, &l_cpe, &mut max_tmem_st_regs,
                        );
                        let reg_refs: Vec<&str> = reg_names.iter().map(String::as_str).collect();
                        for j in 0..chunk {
                            let dst_reg = reg_refs[j as usize];
                            if j == 0 {
                                body.push("mov.u32 %r_k, %r_col;".into());
                            } else {
                                body.push(format!("add.u32 %r_k, %r_col, {j};"));
                            }
                            if is_16 {
                                if !src_col_major {
                                    body.push("shl.b32 %r_k, %r_k, 1;".into());
                                    body.push(format!("mad.lo.u32 %r_idx, %r_i, {k_elems}, %r_k;"));
                                    body.push("mul.lo.u32 %r_saddr, %r_idx, 2;".into());
                                    if let Some(m) = src_st.matrix() {
                                        m.pack_addr_with_reg(&mut body, "%r_saddr", s_base, src_dyn_reg);
                                    } else {
                                        if s_base != 0 {
                                            body.push(format!("add.u32 %r_saddr, %r_saddr, {s_base};"));
                                        }
                                        if let Some(dr) = src_dyn_reg {
                                            body.push(format!("add.u32 %r_saddr, %r_saddr, {dr};"));
                                        }
                                        body.push("add.u32 %r_saddr, %r_saddr, %r_smem;".into());
                                    }
                                    body.push(format!("ld.shared.b32 {dst_reg}, [%r_saddr];"));
                                } else {
                                    used_h_pair = true;
                                    body.push("shl.b32 %r_k, %r_k, 1;".into());
                                    body.push("mad.lo.u32 %r_idx, %r_k, 128, %r_i;".into());
                                    product::emit_pair(&mut body, src_st, s_base, src_dyn_reg, false, 256, dst_reg);
                                }
                            } else {
                                if src_col_major {
                                    body.push("mad.lo.u32 %r_idx, %r_k, 128, %r_i;".into());
                                } else {
                                    body.push(format!("mad.lo.u32 %r_idx, %r_i, {k_elems}, %r_k;"));
                                }
                                let _ = emit_phys_elem_addr(
                                    &mut body, src_v, src_st, src_ring.or(Some(tma_ring::RingBinding::static_only(s_base))), "%r_idx", "%rd_a", "%r_saddr",
                                )?;
                                body.push(format!("ld.shared.b32 {dst_reg}, [%r_saddr];"));
                            }
                        }
                        slice.emit_address(&mut body);
                        emit_tcgen05_st(&mut body, Tcgen05LdShape::S32x32b, "%r_idx", &reg_refs);
                        emit_tcgen05_wait_st(&mut body);
                        body.push(format!("add.u32 %r_col, %r_col, {chunk};"));
                        body.push(format!("bra {l_cp};"));
                        body.push(format!("{l_cpe}:"));
                        product::emit_tmem_role_sync(&mut body, tmem.group, role_ctx)?;
                    }
                    (ViewStorage::Smem { .. }, ViewStorage::Gmem { .. })
                    | (ViewStorage::Smem { .. }, ViewStorage::Smem { .. })
                    | (ViewStorage::Gmem { .. }, ViewStorage::Gmem { .. }) => {
                        copy_exec_kinds.insert(
                            op_idx,
                            CopyExecKind::ByteLoop { with_div_rem: false },
                        );
                        let src_ring = consumer_ring_view_off.get(src).copied();
                        let smem_src_base = match src_st {
                            ViewStorage::Smem { offset, .. } => Some(src_ring.map_or(offset, |b| b.static_off)),
                            _ => None,
                        };
                        let src_dyn_reg = if let Some(rb) = src_ring
                            && rb.dyn_cycle.is_some()
                        {
                            tma_ring::emit_ring_stage_offset(&mut body, rb, "%r_rstage");
                            Some("%r_rstage")
                        } else {
                            None
                        };
                        let (src_byte_off, smem_dst_base, dst_dyn_reg, dst_off_in_view) = if let Some(rid) = ring {
                            let (s_off, v_bind, d_rel) = ring_copy_phys(*rid, *slot)?;
                            let dreg = if v_bind.dyn_cycle.is_some() {
                                tma_ring::emit_ring_stage_offset(&mut body, v_bind, "%r_rb_b");
                                Some("%r_rb_b")
                            } else {
                                None
                            };
                            (s_off, Some(v_bind.static_off), dreg, d_rel)
                        } else {
                            let dst_base = match dst_st {
                                ViewStorage::Smem { offset, .. } => {
                                    consumer_ring_view_off.remove(dst);
                                    Some(offset)
                                }
                                _ => None,
                            };
                            (0u32, dst_base, None, 0)
                        };
                        emit_role_local_tid(&mut body, span, "%r_i");
                        let unmapped_vec_w: Option<u8> = [16u8, 4u8].into_iter().find(|&w| {
                            let w32 = u32::from(w);
                            copy_bytes.is_multiple_of(w32)
                                && src_byte_off.is_multiple_of(w32)
                                && dst_off_in_view.is_multiple_of(w32)
                                && smem_src_base.is_none_or(|b| b.is_multiple_of(w32))
                                && smem_dst_base.is_none_or(|b| b.is_multiple_of(w32))
                                && src_ring.is_none_or(|rb| rb.dyn_cycle.is_none_or(|(_, _, bps, _, _)| bps.is_multiple_of(w32)))
                                && ring.is_none_or(|rid| ring_smem[&rid].1.is_multiple_of(w32))
                        });
                        if let Some(vw) = unmapped_vec_w {
                            used_vec_cp = true;
                            let w32 = u32::from(vw);
                            for st in [src_st, dst_st] {
                                if let ViewStorage::Gmem { is_output, slot_idx, .. } = st {
                                    let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                                    let cur = &mut starts[usize::from(slot_idx)];
                                    *cur = (*cur).max(vw);
                                }
                            }
                            let chunks = copy_bytes / w32;
                            body.push(format!("{l_cp}:"));
                            body.push(format!("setp.ge.u32 %p_done, %r_i, {chunks};"));
                            body.push(format!("@%p_done bra {l_cpe};"));
                            body.push(format!("mul.lo.u32 %r_off, %r_i, {w32};"));
                            match (src_st, smem_src_base) {
                                (ViewStorage::Smem { .. }, Some(sbase)) => {
                                    src_st.copy_address(&mut body, sbase, src_byte_off, "%r_off", src_dyn_reg);
                                    if vw == 16 {
                                        body.push("ld.shared.v4.b32 {%r_cp0, %r_cp1, %r_cp2, %r_cp3}, [%r_saddr];".into());
                                    } else {
                                        body.push("ld.shared.b32 %r_cp0, [%r_saddr];".into());
                                    }
                                }
                                (ViewStorage::Gmem { param_reg_idx: sp, .. }, _) => {
                                    emit_gmem_byte_addr(&mut body, sp, "%r_off", src_byte_off);
                                    if vw == 16 {
                                        body.push("ld.global.v4.b32 {%r_cp0, %r_cp1, %r_cp2, %r_cp3}, [%rd_a];".into());
                                    } else {
                                        body.push("ld.global.b32 %r_cp0, [%rd_a];".into());
                                    }
                                }
                                _ => unreachable!(),
                            }
                            match (dst_st, smem_dst_base) {
                                (ViewStorage::Gmem { param_reg_idx: dp, .. }, _) => {
                                    emit_gmem_byte_addr(&mut body, dp, "%r_off", 0);
                                    if vw == 16 {
                                        body.push("st.global.v4.b32 [%rd_a], {%r_cp0, %r_cp1, %r_cp2, %r_cp3};".into());
                                    } else {
                                        body.push("st.global.b32 [%rd_a], %r_cp0;".into());
                                    }
                                }
                                (ViewStorage::Smem { .. }, Some(dbase)) => {
                                    dst_st.copy_address(&mut body, dbase, dst_off_in_view, "%r_off", dst_dyn_reg);
                                    if vw == 16 {
                                        body.push("st.shared.v4.b32 [%r_saddr], {%r_cp0, %r_cp1, %r_cp2, %r_cp3};".into());
                                    } else {
                                        body.push("st.shared.b32 [%r_saddr], %r_cp0;".into());
                                    }
                                }
                                _ => unreachable!(),
                            }
                            body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                            body.push(format!("bra {l_cp};"));
                            body.push(format!("{l_cpe}:"));
                        } else {
                            body.push(format!("{l_cp}:"));
                            body.push(format!("setp.ge.u32 %p_done, %r_i, {copy_bytes};"));
                            body.push(format!("@%p_done bra {l_cpe};"));
                            match (src_st, smem_src_base) {
                                (ViewStorage::Smem { .. }, Some(sbase)) => {
                                    src_st.copy_address(&mut body, sbase, src_byte_off, "%r_i", src_dyn_reg);
                                    body.push("ld.shared.u8 %r_tmp, [%r_saddr];".into());
                                }
                                (ViewStorage::Gmem { param_reg_idx: sp, .. }, _) => {
                                    emit_gmem_byte_addr(&mut body, sp, "%r_i", src_byte_off);
                                    body.push("ld.global.u8 %r_tmp, [%rd_a];".into());
                                }
                                _ => unreachable!(),
                            }
                            match (dst_st, smem_dst_base) {
                                (ViewStorage::Gmem { param_reg_idx: dp, .. }, _) => {
                                    emit_gmem_byte_addr(&mut body, dp, "%r_i", 0);
                                    body.push("st.global.u8 [%rd_a], %r_tmp;".into());
                                }
                                (ViewStorage::Smem { .. }, Some(dbase)) => {
                                    dst_st.copy_address(&mut body, dbase, dst_off_in_view, "%r_i", dst_dyn_reg);
                                    body.push("st.shared.u8 [%r_saddr], %r_tmp;".into());
                                }
                                _ => unreachable!(),
                            }
                            body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                            body.push(format!("bra {l_cp};"));
                            body.push(format!("{l_cpe}:"));
                        }
                    }
                    other => {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "AsyncCopy between {other:?} is unsupported"
                        )));
                    }
                }
                }
                if deferred_cp {
                    hazards.writes.entry(role).or_default().extend(smem_writes.iter().copied());
                } else {
                    hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                }
                if guarded {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dst_view = view_by_id[dst];
                let dst_st = view_storage[dst];
                consumer_ring_view_off.remove(dst);
                let smem_writes = filter_mutable_views(&view_storage, std::slice::from_ref(dst));
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &[], &smem_writes)?;
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_gs = format!("L_GS_{op_idx}");
                let l_gse = format!("L_GSE_{op_idx}");
                if tile_map_by_id.contains_key(dst) {
                    let elems = u32::try_from(dst_view.elements()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("GenericStore elements exceed u32".into())
                    })?;
                    body.push("mov.f32 %f_a, 0f00000000;".into());
                    body.push(format!("{l_gs}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_i, {elems};"));
                    body.push(format!("@%p_done bra {l_gse};"));
                    let (dg, dp) = emit_view_elem_addr(
                        &mut body, dst_view, dst_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(
                        &mut body, dg, dp, DrainMode::Store, if dg { "%rd_a" } else { "%r_saddr" }, dst_view.dtype, "%f_a",
                    )?;
                    body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                    body.push(format!("bra {l_gs};"));
                    body.push(format!("{l_gse}:"));
                } else {
                    let total_bytes = u32::try_from(dst_view.bytes()).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("GenericStore size exceeds u32".into())
                    })?;
                    body.push(format!("{l_gs}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_i, {total_bytes};"));
                    body.push(format!("@%p_done bra {l_gse};"));
                    match dst_st {
                        ViewStorage::Smem { offset, .. } => {
                            body.push(format!("add.u32 %r_saddr, %r_smem, {offset};"));
                            body.push("add.u32 %r_saddr, %r_saddr, %r_i;".into());
                            body.push("st.shared.u8 [%r_saddr], 0;".into());
                        }
                        ViewStorage::Gmem { param_reg_idx, .. } => {
                            emit_gmem_byte_addr(&mut body, param_reg_idx, "%r_i", 0);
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
                }
                hazards.record(&mut body, &view_storage, role, &[], &smem_writes);
                if guarded {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group, .. } => {
                let lhs_v = view_by_id[lhs];
                let rhs_v = view_by_id[rhs];
                let acc_v = view_by_id[acc];
                let lhs_st = view_storage[lhs];
                let rhs_st = view_storage[rhs];
                let acc_st = view_storage[acc];
                let lhs_ring = consumer_ring_view_off.get(lhs).copied();
                let rhs_ring = consumer_ring_view_off.get(rhs).copied();
                let lhs_col = is_col_major_2d(lhs_v);
                let rhs_col = is_col_major_2d(rhs_v);
                let lhs_mapped = tile_map_by_id.contains_key(lhs);
                let rhs_mapped = tile_map_by_id.contains_key(rhs);
                let acc_mapped = tile_map_by_id.contains_key(acc);
                let drain_mode = match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::Drain(m)) => *m,
                    _ => DrainMode::Store,
                };
                let (transpose_lhs, transpose_rhs, acc_after_first, _) =
                    product::product_attachment_flags(&prog.op_attachments, op_idx);
                let fallback_accum_depth = if acc_after_first {
                    active_loops.last().map(|&(_, d, _, _)| d as usize)
                } else {
                    None
                };
                let smem_reads = filter_mutable_views(&view_storage, &[*lhs, *rhs]);
                let smem_writes = filter_mutable_views(&view_storage, std::slice::from_ref(acc));
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                let emit_acc_store_with = |body: &mut Vec<String>, value: &str, linear: Option<&str>, depth: Option<usize>| {
                    emit_product_elem_store(
                        body, acc_v, acc_st, acc_mapped, drain_mode, None, &tiled_ctx, *m, *n, value, linear, depth,
                    )
                };
                let emit_acc_store = |body: &mut Vec<String>, value: &str, linear: Option<&str>| {
                    emit_acc_store_with(body, value, linear, fallback_accum_depth)
                };
                let emit_k_dot =
                    |body: &mut Vec<String>, row_reg: &str, l_k: &str, l_ke: &str| -> Result<(), ScheduleLowerError> {
                        body.push("mov.f32 %f_acc, 0f00000000;".into());
                        body.push("mov.u32 %r_k, 0;".into());
                        body.push(format!("{l_k}:"));
                        body.push(format!("setp.ge.u32 %p_kdone, %r_k, {k};"));
                        body.push(format!("@%p_kdone bra {l_ke};"));
                        if lhs_mapped {
                            if transpose_lhs {
                                body.push(format!("mad.lo.u32 %r_idx, %r_k, {m}, {row_reg};"));
                            } else {
                                body.push(format!("mad.lo.u32 %r_idx, {row_reg}, {k}, %r_k;"));
                            }
                            let (ag, ap) = emit_view_elem_addr(
                                body, lhs_v, lhs_st, lhs_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(body, ag, ap, if ag { "%rd_a" } else { "%r_saddr" }, lhs_v.dtype, "%f_a")?;
                        } else {
                            if lhs_col ^ transpose_lhs {
                                body.push(format!("mad.lo.u32 %r_idx, %r_k, {m}, {row_reg};"));
                            } else {
                                body.push(format!("mad.lo.u32 %r_idx, {row_reg}, {k}, %r_k;"));
                            }
                            let a_glob = emit_phys_elem_addr(
                                body, lhs_v, lhs_st, lhs_ring, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_as_f32(body, a_glob, if a_glob { "%rd_a" } else { "%r_saddr" }, lhs_v.dtype, "%f_a")?;
                        }
                        if rhs_mapped {
                            if transpose_rhs {
                                body.push(format!("mad.lo.u32 %r_idx, %r_col, {k}, %r_k;"));
                            } else {
                                body.push(format!("mad.lo.u32 %r_idx, %r_k, {n}, %r_col;"));
                            }
                            let (bg, bp) = emit_view_elem_addr(
                                body, rhs_v, rhs_st, rhs_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(body, bg, bp, if bg { "%rd_a" } else { "%r_saddr" }, rhs_v.dtype, "%f_b")?;
                        } else {
                            if rhs_col ^ transpose_rhs {
                                body.push(format!("mad.lo.u32 %r_idx, %r_col, {k}, %r_k;"));
                            } else {
                                body.push(format!("mad.lo.u32 %r_idx, %r_k, {n}, %r_col;"));
                            }
                            let b_glob = emit_phys_elem_addr(
                                body, rhs_v, rhs_st, rhs_ring, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_as_f32(body, b_glob, if b_glob { "%rd_a" } else { "%r_saddr" }, rhs_v.dtype, "%f_b")?;
                        }
                        body.push("fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;".into());
                        body.push("add.u32 %r_k, %r_k, 1;".into());
                        body.push(format!("bra {l_k};"));
                        body.push(format!("{l_ke}:"));
                        Ok(())
                    };
                let tc_mma_dtype = match (lhs_v.dtype, rhs_v.dtype) {
                    (ScalarDType::Bf16, ScalarDType::Bf16) => Some(crate::codegen::ir::MmaDType::Bf16),
                    (ScalarDType::F16, ScalarDType::F16) => Some(crate::codegen::ir::MmaDType::F16),
                    _ => None,
                };
                if let Some(product) = products.by_op.get(&op_idx) {
                    product_exec_kinds.insert(op_idx, ProductExecKind::Tcgen05OrWgmma);
                    let in_fused_loop = fused_by_product.contains_key(&op_idx);
                    consumer_ring_view_off.remove(acc);
                    let emit_shadow_repack = |body: &mut Vec<String>,
                                              tag: &str,
                                              src_v: &TensorView,
                                              src_st: ViewStorage,
                                              src_ring: Option<tma_ring::RingBinding>,
                                              vid: BufferId|
                     -> Result<(), ScheduleLowerError> {
                        let shadow_off = atom32b_shadow_off[&vid];
                        let shadow_mat = products.atom32b_shadow_mats[&vid];
                        let elems = u32::try_from(src_v.elements()).map_err(|_| {
                            ScheduleLowerError::UnsupportedFeature(
                                "atom32b shadow view exceeds u32 elements".into(),
                            )
                        })?;
                        let l_loop = format!("L_A32S_{op_idx}_{tag}");
                        let l_end = format!("L_A32SE_{op_idx}_{tag}");
                        emit_role_local_tid(body, span, "%r_i");
                        body.push(format!("{l_loop}:"));
                        body.push(format!("setp.ge.u32 %p_done, %r_i, {elems};"));
                        body.push(format!("@%p_done bra {l_end};"));
                        let _ = emit_phys_elem_addr(
                            body, src_v, src_st, src_ring, "%r_i", "%rd_a", "%r_saddr",
                        )?;
                        body.push("ld.shared.b32 %r_tmp, [%r_saddr];".into());
                        body.push("mul.lo.u32 %r_saddr, %r_i, 4;".into());
                        shadow_mat.pack_addr_with_reg(body, "%r_saddr", shadow_off, None);
                        body.push("st.shared.b32 [%r_saddr], %r_tmp;".into());
                        body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                        body.push(format!("bra {l_loop};"));
                        body.push(format!("{l_end}:"));
                        emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                            .map_err(ScheduleLowerError::UnsupportedFeature)?;
                        emit_role_sync(body, role_ctx)?;
                        Ok(())
                    };
                    if product.a_atom32b_shadow {
                        emit_shadow_repack(&mut body, "A", lhs_v, lhs_st, lhs_ring, *lhs)?;
                    }
                    if product.b_atom32b_shadow {
                        emit_shadow_repack(&mut body, "B", rhs_v, rhs_st, rhs_ring, *rhs)?;
                    }
                    let a_base = if product.a_atom32b_shadow {
                        atom32b_shadow_off[lhs]
                    } else if matches!(lhs_st, ViewStorage::Smem { .. }) {
                        lhs_st.smem_base(lhs_ring.map(|b| b.static_off))
                    } else {
                        0
                    };
                    let b_base = if product.b_atom32b_shadow {
                        atom32b_shadow_off[rhs]
                    } else {
                        rhs_st.smem_base(rhs_ring.map(|b| b.static_off))
                    };
                    let v4_ok = !in_fused_loop
                        && product.tmem_dst.is_none()
                        && product.store_accum_depth.is_none()
                        && can_v4_f32_store(
                            acc_v,
                            acc_st,
                            drain_mode,
                            tile_map_by_id.get(acc).copied(),
                            *n,
                            target,
                        );
                    if v4_ok && let ViewStorage::Gmem { is_output, slot_idx, .. } = acc_st {
                        let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                        let cur = &mut starts[usize::from(slot_idx)];
                        *cur = (*cur).max(16);
                    }
                    let prod_store_accum = product.store_accum_depth;
                    let emit_prod_store = |body: &mut Vec<String>, value: &str, linear: Option<&str>| {
                        emit_acc_store_with(body, value, linear, prod_store_accum)
                    };
                    let acc_quad_closure = |b: &mut Vec<String>, regs: [&str; 4], _: u32| {
                        emit_store_quad_f32(
                            b,
                            QuadStoreDst {
                                view: acc_v,
                                storage: acc_st,
                                ring_override: None,
                                mapped: acc_mapped,
                                drain_mode,
                                row_reg: "%r_row",
                                n_cols: *n,
                            },
                            &tiled_ctx,
                            regs,
                        )
                    };
                    // Resolve dynamic rolling ring stage base registers for `A` and `B` (if cycled).
                    let lhs_dyn = (!product.a_atom32b_shadow)
                        .then(|| lhs_ring.filter(|b| b.dyn_cycle.is_some()))
                        .flatten();
                    let rhs_dyn = (!product.b_atom32b_shadow)
                        .then(|| rhs_ring.filter(|b| b.dyn_cycle.is_some()))
                        .flatten();
                    let (smem_base_reg, a_extra_reg): (&str, Option<&str>) = match (lhs_dyn, rhs_dyn) {
                        (None, None) => ("%r_smem", None),
                        (Some(la), Some(rb)) if la.ring == rb.ring && la.slot == rb.slot && la.dyn_cycle == rb.dyn_cycle => {
                            tma_ring::emit_ring_stage_offset(&mut body, la, "%r_rstage");
                            body.push("add.u32 %r_rstage, %r_smem, %r_rstage;".into());
                            ("%r_rstage", None)
                        }
                        (Some(la), None) => {
                            tma_ring::emit_ring_stage_offset(&mut body, la, "%r_rb_a");
                            ("%r_smem", Some("%r_rb_a"))
                        }
                        (None, Some(rb)) => {
                            tma_ring::emit_ring_stage_offset(&mut body, rb, "%r_rb_b");
                            body.push("add.u32 %r_rstage, %r_smem, %r_rb_b;".into());
                            if product.a_tmem_cols.is_some() {
                                ("%r_rstage", None)
                            } else {
                                body.push("sub.u32 %r_rb_diff, 0, %r_rb_b;".into());
                                ("%r_rstage", Some("%r_rb_diff"))
                            }
                        }
                        (Some(la), Some(rb)) => {
                            tma_ring::emit_ring_stage_offset(&mut body, la, "%r_rb_a");
                            tma_ring::emit_ring_stage_offset(&mut body, rb, "%r_rb_b");
                            body.push("add.u32 %r_rstage, %r_smem, %r_rb_b;".into());
                            body.push("sub.u32 %r_rb_diff, %r_rb_a, %r_rb_b;".into());
                            ("%r_rstage", Some("%r_rb_diff"))
                        }
                    };
                    let final_iter_drain = (!in_fused_loop && product.wgmma_in_place_accum)
                        .then(|| {
                            product.native_accum_depth.and_then(|d| {
                                active_loop_trips
                                    .get(d)
                                    .copied()
                                    .filter(|&trips| trips > 1)
                                    .map(|trips| (d, trips))
                            })
                        })
                        .flatten();
                    let swg_prod_skip = emit_deferred_sub_wg_wait(&mut body, op_idx, span, deferred_sub_wg_wait)?;
                    product.emit(
                        &mut body,
                        op_idx,
                        role_ctx,
                        (a_base, b_base),
                        (smem_base_reg, a_extra_reg),
                        (lhs_col ^ transpose_lhs, !(rhs_col ^ transpose_rhs)),
                        in_fused_loop,
                        final_iter_drain,
                        active_tmem_turn_reg,
                        emit_prod_store,
                        v4_ok.then_some(&acc_quad_closure as &dyn Fn(&mut Vec<String>, [&str; 4], u32) -> Result<(), ScheduleLowerError>),
                    )?;
                    if let Some(l) = swg_prod_skip {
                        body.push(format!("{l}:"));
                    }
                    if product.defer_wait {
                        let mut input_views = BTreeSet::new();
                        let mut ring_slots = BTreeSet::new();
                        for &vid in &[*lhs, *rhs] {
                            if let Some(b) = consumer_ring_view_off.get(&vid) {
                                ring_slots.insert((b.ring, b.slot));
                            } else {
                                input_views.insert(vid);
                            }
                        }
                        if matches!(product.atom.kind, rime_cute::MmaAtomKind::Tcgen05 { .. })
                            && (product.tmem_dst.is_some() || in_fused_loop)
                        {
                            pending_tcgen_waits.push(PendingTcgen {
                                cta_group: product.cta_group,
                                role_ctx,
                                tag: format!("{op_idx}"),
                                input_views,
                                ring_slots,
                                acc_view: *acc,
                                lhs_tmem: access_plan.tmem_lhs_bindings.get(&op_idx).copied(),
                                acc_tmem: access_plan.tmem_bindings.get(&op_idx).copied(),
                            });
                        } else if matches!(product.atom.kind, rime_cute::MmaAtomKind::Wgmma)
                            && (in_fused_loop || product.reg_dst || product.acc_reg_bank.is_some())
                        {
                            let mut piped = false;
                            if product.acc_reg_bank.is_none()
                                && let Some(&(_, _, cur_trips, _)) = active_loops.last()
                                && cur_trips > 1
                                && let Some(&rel_idx) = op_indices.get(seg_pos + 1)
                                && let Some(&arr_idx) = op_indices.get(seg_pos + 2)
                                && let ScheduleOp::RingRelease { ring: rid, for_producer: false, .. } = schedule.ops[rel_idx]
                                && let ScheduleOp::BarrierArrive { barrier: ebar, scope: escp, tx_bytes: 0, .. } = schedule.ops[arr_idx]
                                && let Some(rs) = ring_specs.get(&rid)
                                && rs.empty_barrier == ebar
                                && rs.stages >= 3
                                && let Some(depth) = tma_ring::op_ring_cycle_depth(prog, arr_idx)
                            {
                                pending_wgmma_ring_pipe = Some(WgmmaRingPipe {
                                    arr_idx,
                                    bar_base_off: barrier_offsets[&ebar],
                                    stages: rs.stages,
                                    depth,
                                    outer_k: ring_outer_k(depth),
                                    tracked: tracked_ring_idx.get(&rid).copied(),
                                    scope: escp,
                                    mcast_empty_issuer: tma_plan.ring_multicast_issuer(rid),
                                    peer_sliced_mcast: tma_plan.peer_sliced_mcast_rings.contains(&rid),
                                    is_tma_ring: tma_ring::ring_is_tma(&tma_plan, rid),
                                    loop_depth: active_loops.len(),
                                });
                                piped = true;
                            }
                            if !piped {
                                let nw = (span.threads / 128).max(1) as u8;
                                let all_wgs: u8 = if nw >= 8 { u8::MAX } else { (1u8 << nw) - 1 };
                                pending_wgmma_fifo.push_back(PendingWgmma {
                                    input_views,
                                    ring_slots,
                                    acc_view: *acc,
                                    rs_a_view: product.a_reg_bank.is_some().then_some(*lhs),
                                    wg_mask: product.sub_wg.map_or(all_wgs, |w| 1u8 << w),
                                });
                            }
                        }
                    }
                } else if *cta_group == 2
                    && rhs_v.shape.get(usize::from(!transpose_rhs)).copied() == Some(u64::from(*n / 2))
                {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "op {op_idx}: cta_group=2 split-B product requires Blackwell tcgen05 (got M={m}, N={n}, K={k})"
                    )));
                } else if let (
                    Some(mma_dt),
                    ViewStorage::Smem { offset: lhs_smem_off, .. },
                    ViewStorage::Smem { offset: rhs_smem_off, .. },
                ) = (tc_mma_dtype, lhs_st, rhs_st)
                    && op_sub_wg.is_none()
                    && supports_mma_sync_16(target)
                    && acc_v.dtype == ScalarDType::F32
                    && !matches!(acc_st, ViewStorage::Tmem)
                    && *m >= 16
                    && m.is_multiple_of(16)
                    && *n >= 8
                    && n.is_multiple_of(8)
                    && *k >= 16
                    && k.is_multiple_of(16)
                    && span.start.is_multiple_of(32)
                    && span.threads >= 32
                    && span.threads.is_multiple_of(32)
                {
                    // Hardware tensor-core `mma.sync.aligned.m16n8k16` path via `codegen::cute::mma`
                    // supporting BF16 & F16 across sm_80..sm_120a, all 4 transpose combinations,
                    // arbitrary row/col SMEM majors, multi-warp CTAs, and SMEM/GMEM/tail/ReduceAdd
                    // accumulators. Every warp executes full-mask warp-uniform tiles.
                    product_exec_kinds.insert(op_idx, ProductExecKind::MmaSync);
                    used_tc_mma = true;
                    consumer_ring_view_off.remove(acc);
                    let a_base = lhs_ring.map_or(lhs_smem_off, |b| b.static_off);
                    let b_base = rhs_ring.map_or(rhs_smem_off, |b| b.static_off);
                    let a_dyn_reg = if let Some(la) = lhs_ring
                        && la.dyn_cycle.is_some()
                    {
                        tma_ring::emit_ring_stage_offset(&mut body, la, "%r_rb_a");
                        Some("%r_rb_a")
                    } else {
                        None
                    };
                    let b_dyn_reg = if let Some(rb) = rhs_ring
                        && rb.dyn_cycle.is_some()
                    {
                        tma_ring::emit_ring_stage_offset(&mut body, rb, "%r_rb_b");
                        Some("%r_rb_b")
                    } else {
                        None
                    };
                    debug_assert!(a_base.is_multiple_of(4) && b_base.is_multiple_of(4));
                    let a_trans_eff = lhs_col ^ transpose_lhs;
                    let b_k_contig = rhs_col ^ transpose_rhs;
                    let a_b32_ok = !a_trans_eff && a_base.is_multiple_of(4);
                    let b_b32_ok = b_k_contig && b_base.is_multiple_of(4);
                    let num_warps = span.threads / 32;
                    let m_tiles = *m / 16;
                    let n_tiles = *n / 8;
                    let total_tiles = m_tiles.checked_mul(n_tiles).ok_or_else(|| {
                        ScheduleLowerError::UnsupportedFeature("Product tile grid overflows u32".into())
                    })?;

                    let emit_a_pair = |body: &mut Vec<String>,
                                       row_off: u32,
                                       k_off: u32,
                                       dst_b32: &str| {
                        body.push("add.u32 %r_row, %r_tcm, %r_tcg;".into());
                        if row_off > 0 {
                            body.push(format!("add.u32 %r_row, %r_row, {row_off};"));
                        }
                        body.push("add.u32 %r_k, %r_tck, %r_tcc;".into());
                        if k_off > 0 {
                            body.push(format!("add.u32 %r_k, %r_k, {k_off};"));
                        }
                        if a_trans_eff {
                            body.push(format!("mad.lo.u32 %r_idx, %r_k, {m}, %r_row;"));
                        } else {
                            body.push(format!("mad.lo.u32 %r_idx, %r_row, {k}, %r_k;"));
                        }
                        product::emit_pair(body, lhs_st, a_base, a_dyn_reg, a_b32_ok, m * 2, dst_b32);
                    };
                    let emit_b_pair = |body: &mut Vec<String>, k_off: u32, dst_b32: &str| {
                        body.push("add.u32 %r_col, %r_tcn, %r_tcg;".into());
                        body.push("add.u32 %r_k, %r_tck, %r_tcc;".into());
                        if k_off > 0 {
                            body.push(format!("add.u32 %r_k, %r_k, {k_off};"));
                        }
                        if b_k_contig {
                            body.push(format!("mad.lo.u32 %r_idx, %r_col, {k}, %r_k;"));
                        } else {
                            body.push(format!("mad.lo.u32 %r_idx, %r_k, {n}, %r_col;"));
                        }
                        product::emit_pair(body, rhs_st, b_base, b_dyn_reg, b_b32_ok, n * 2, dst_b32);
                    };

                    emit_role_local_tid(&mut body, span, "%r_i");
                    body.push("div.u32 %r_tcw, %r_i, 32;".into());
                    body.push("rem.u32 %r_tmp, %r_i, 32;".into());
                    body.push("div.u32 %r_tcg, %r_tmp, 4;".into());
                    body.push("rem.u32 %r_tcc, %r_tmp, 4;".into());
                    body.push("mul.lo.u32 %r_tcc, %r_tcc, 2;".into());
                    let l_tc = format!("L_TCW_{op_idx}");
                    let l_tce = format!("L_TCWE_{op_idx}");
                    let l_tck = format!("L_TCK_{op_idx}");
                    let l_tcke = format!("L_TCKE_{op_idx}");
                    body.push(format!("{l_tc}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_tcw, {total_tiles};"));
                    body.push(format!("@%p_done bra {l_tce};"));
                    body.push(format!("div.u32 %r_tcm, %r_tcw, {n_tiles};"));
                    body.push("mul.lo.u32 %r_tcm, %r_tcm, 16;".into());
                    body.push(format!("rem.u32 %r_tcn, %r_tcw, {n_tiles};"));
                    body.push("mul.lo.u32 %r_tcn, %r_tcn, 8;".into());
                    body.push("mov.f32 %f_tcd0, 0f00000000;".into());
                    body.push("mov.f32 %f_tcd1, 0f00000000;".into());
                    body.push("mov.f32 %f_tcd2, 0f00000000;".into());
                    body.push("mov.f32 %f_tcd3, 0f00000000;".into());
                    body.push("mov.u32 %r_tck, 0;".into());
                    body.push(format!("{l_tck}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_tck, {k};"));
                    body.push(format!("@%p_kdone bra {l_tcke};"));
                    emit_a_pair(&mut body, 0, 0, "%r_tca0");
                    emit_a_pair(&mut body, 8, 0, "%r_tca1");
                    emit_a_pair(&mut body, 0, 8, "%r_tca2");
                    emit_a_pair(&mut body, 8, 8, "%r_tca3");
                    emit_b_pair(&mut body, 0, "%r_tcb0");
                    emit_b_pair(&mut body, 8, "%r_tcb1");
                    crate::codegen::cute::mma::emit_mma_sync_atom(
                        &mut body,
                        mma_dt,
                        &["%f_tcd0", "%f_tcd1", "%f_tcd2", "%f_tcd3"],
                        &["%r_tca0", "%r_tca1", "%r_tca2", "%r_tca3"],
                        &["%r_tcb0", "%r_tcb1"],
                        &["%f_tcd0", "%f_tcd1", "%f_tcd2", "%f_tcd3"],
                        crate::codegen::cute::mma::MmaSyncScale::None,
                    );
                    body.push("add.u32 %r_tck, %r_tck, 16;".into());
                    body.push(format!("bra {l_tck};"));
                    body.push(format!("{l_tcke}:"));
                    for (row_off, col_off, f_reg) in [
                        (0u32, 0u32, "%f_tcd0"),
                        (0, 1, "%f_tcd1"),
                        (8, 0, "%f_tcd2"),
                        (8, 1, "%f_tcd3"),
                    ] {
                        body.push("add.u32 %r_row, %r_tcm, %r_tcg;".into());
                        if row_off > 0 {
                            body.push(format!("add.u32 %r_row, %r_row, {row_off};"));
                        }
                        body.push("add.u32 %r_col, %r_tcn, %r_tcc;".into());
                        if col_off > 0 {
                            body.push(format!("add.u32 %r_col, %r_col, {col_off};"));
                        }
                        emit_acc_store(&mut body, f_reg, None)?;
                    }
                    body.push(format!("add.u32 %r_tcw, %r_tcw, {num_warps};"));
                    body.push(format!("bra {l_tc};"));
                    body.push(format!("{l_tce}:"));
                } else if matches!(acc_st, ViewStorage::Tmem) {
                    product_exec_kinds.insert(op_idx, ProductExecKind::ScalarFma);
                    if !supports_tmem_ops(target)
                        || guarded
                        || span.threads != 128
                        || !span.start.is_multiple_of(128)
                        || *m != 128
                        || acc_v.dtype != ScalarDType::F32
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "TMEM Product requires Blackwell uniform 128-thread M=128 F32 accumulator".into(),
                        ));
                    }
                    let slice = &tmem.slices[&op_idx];
                    let l_col = format!("L_TC_{op_idx}");
                    let l_cole = format!("L_TCE_{op_idx}");
                    slice.emit_base(&mut body, span);
                    body.push("mov.u32 %r_col, 0;".into());
                    body.push(format!("{l_col}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_col, {n};"));
                    body.push(format!("@%p_done bra {l_cole};"));
                    emit_k_dot(&mut body, "%r_tid", &format!("L_TK_{op_idx}"), &format!("L_TKE_{op_idx}"))?;
                    slice.emit_address(&mut body);
                    if let Some(depth) = fallback_accum_depth {
                        body.push(format!("setp.ne.u64 %p_first, %rd_lp{depth}, 0;"));
                        body.push(format!("@!%p_first bra L_TKA_{op_idx};"));
                        emit_tcgen05_ld(&mut body, Tcgen05LdShape::S32x32b, &["%f_b"], "%r_idx");
                        emit_tcgen05_wait_ld(&mut body);
                        body.push("add.f32 %f_acc, %f_acc, %f_b;".into());
                        body.push(format!("L_TKA_{op_idx}:"));
                    }
                    emit_tcgen05_st(&mut body, Tcgen05LdShape::S32x32b, "%r_idx", &["%f_acc"]);
                    emit_tcgen05_wait_st(&mut body);
                    body.push("add.u32 %r_col, %r_col, 1;".into());
                    body.push(format!("bra {l_col};"));
                    body.push(format!("{l_cole}:"));
                } else {
                    product_exec_kinds.insert(op_idx, ProductExecKind::ScalarFma);
                    let mn = m.checked_mul(*n).ok_or_else(|| {
                        ScheduleLowerError::UnsupportedFeature("Product M*N overflows u32".into())
                    })?;
                    consumer_ring_view_off.remove(acc);
                    let l_mn = format!("L_PMN_{op_idx}");
                    let l_mne = format!("L_PMNE_{op_idx}");
                    let eff_span = if let Some(wg) = op_sub_wg {
                        emit_sub_wg_guard(&mut body, span, wg, &l_mne);
                        let sub_start = span.start + u32::from(wg) * 128;
                        RoleSpan { start: sub_start, end: sub_start + 128, threads: 128 }
                    } else {
                        span
                    };
                    emit_role_local_tid(&mut body, eff_span, "%r_i");
                    body.push(format!("{l_mn}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_i, {mn};"));
                    body.push(format!("@%p_done bra {l_mne};"));
                    body.push(format!("div.u32 %r_row, %r_i, {n};"));
                    body.push(format!("rem.u32 %r_col, %r_i, {n};"));
                    emit_k_dot(&mut body, "%r_row", &format!("L_PK_{op_idx}"), &format!("L_PKE_{op_idx}"))?;
                    emit_acc_store(&mut body, "%f_acc", Some("%r_i"))?;
                    body.push(format!("add.u32 %r_i, %r_i, {};", eff_span.threads));
                    body.push(format!("bra {l_mn};"));
                    body.push(format!("{l_mne}:"));
                }
                hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                if guarded {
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
                let src_ring = consumer_ring_view_off.get(src).copied();
                let red_kind = match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::Reduce(k)) => *k,
                    _ => ReduceKind::Sum,
                };
                let drain_mode = match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::Drain(m)) => *m,
                    _ => DrainMode::Store,
                };
                if matches!(red_kind, ReduceKind::FlashSoftmaxSinkBwd { .. }) {
                    return Err(ScheduleLowerError::UnsupportedFeature(
                        "FlashSoftmaxSinkBwd not yet wired in NVIDIA cute::schedule lowerer".into(),
                    ));
                }
                if let ReduceKind::FlashSoftmaxFinalize {
                    max_view, sum_view, lse_view, sinks_view, q_bounds_from, lse_log2,
                } = red_kind
                {
                    used_softmax = true;
                    let m_rows = u32::try_from(src_v.shape[0]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("FlashSoftmaxFinalize M exceeds u32".into())
                    })?;
                    let n_cols = u32::try_from(src_v.shape[1]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("FlashSoftmaxFinalize Dv exceeds u32".into())
                    })?;
                    let (m_v, m_st) = (view_by_id[&max_view], view_storage[&max_view]);
                    let (l_v, l_st) = (view_by_id[&sum_view], view_storage[&sum_view]);
                    let (lse_v, lse_st) = (view_by_id[&lse_view], view_storage[&lse_view]);
                    let mut r_ids = vec![*src, max_view, sum_view];
                    if let Some(sv) = sinks_view {
                        r_ids.push(sv);
                    }
                    let smem_reads = filter_mutable_views(&view_storage, &r_ids);
                    let smem_writes = filter_mutable_views(&view_storage, &[*dst, lse_view]);
                    let q_tail_info: Option<(&ViewTileMap, usize, u64)> =
                        if let Some((q_vid, q_axis)) = q_bounds_from
                            && let Some(&q_tm) = tile_map_by_id.get(&q_vid)
                            && tiled_report.views_needing_tail_bounds.contains(&q_vid)
                        {
                            Some((q_tm, q_axis, q_tm.global_shape[q_axis]))
                        } else {
                            None
                        };
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                    emit_role_local_tid(&mut body, span, "%r_row");
                    let (l_r, l_re, l_c, l_ce) = (
                        format!("L_FSF_R_{op_idx}"),
                        format!("L_FSF_RE_{op_idx}"),
                        format!("L_FSF_C_{op_idx}"),
                        format!("L_FSF_CE_{op_idx}"),
                    );
                    let ln2_bits = std::f32::consts::LN_2.to_bits();
                    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
                    body.push(format!("{l_r}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_row, {m_rows};"));
                    body.push(format!("@%p_done bra {l_re};"));
                    let (mg, mp) = emit_view_elem_addr(
                        &mut body, m_v, m_st, consumer_ring_view_off.get(&max_view).copied(),
                        &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                    )?;
                    emit_load_elem_f32(&mut body, mg, mp, if mg { "%rd_a" } else { "%r_saddr" }, m_v.dtype, "%f_m")?;
                    let (lg, lp) = emit_view_elem_addr(
                        &mut body, l_v, l_st, consumer_ring_view_off.get(&sum_view).copied(),
                        &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                    )?;
                    emit_load_elem_f32(&mut body, lg, lp, if lg { "%rd_a" } else { "%r_saddr" }, l_v.dtype, "%f_l")?;
                    body.push("setp.gt.f32 %p_vld, %f_l, 0f00000000;".into());
                    if let Some((q_tm, q_axis, q_gdim)) = q_tail_info {
                        emit_kv_col_pred_inner(&mut body, q_tm, q_axis, q_gdim, "%r_row", false, tiled_ctx.active_loop_trips)?;
                        body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                    }
                    body.push("mov.f32 %f_a, 0f3F800000;".into());
                    if let Some(sv_id) = sinks_view {
                        let sv = view_by_id[&sv_id];
                        let sst = view_storage[&sv_id];
                        let sring = consumer_ring_view_off.get(&sv_id).copied();
                        let s_idx = if sv.shape[0] == 1 {
                            body.push("mov.u32 %r_idx, 0;".into());
                            "%r_idx"
                        } else {
                            "%r_row"
                        };
                        let (skg, skp) = emit_view_elem_addr(&mut body, sv, sst, sring, &tiled_ctx, s_idx, "%rd_a", "%r_saddr")?;
                        emit_load_elem_f32(&mut body, skg, skp, if skg { "%rd_a" } else { "%r_saddr" }, sv.dtype, "%f_sc")?;
                        body.push("setp.eq.f32 %p_tchk, %f_sc, %f_sc;".into());
                        body.push("abs.f32 %f_vis, %f_sc;".into());
                        body.push("setp.lt.f32 %p_qok, %f_vis, 0f7F800000;".into());
                        body.push("and.pred %p_tchk, %p_tchk, %p_qok;".into());
                        body.push("and.pred %p_tchk, %p_tchk, %p_vld;".into());
                        body.push("max.f32 %f_vis, %f_m, %f_sc;".into());
                        body.push("sub.f32 %f_alpha, %f_m, %f_vis;".into());
                        body.push(format!("mul.f32 %f_alpha, %f_alpha, 0f{log2e_bits:08X};"));
                        body.push("ex2.approx.f32 %f_alpha, %f_alpha;".into());
                        body.push("sub.f32 %f_b, %f_sc, %f_vis;".into());
                        body.push(format!("mul.f32 %f_b, %f_b, 0f{log2e_bits:08X};"));
                        body.push("ex2.approx.f32 %f_b, %f_b;".into());
                        body.push("fma.rn.f32 %f_b, %f_l, %f_alpha, %f_b;".into());
                        body.push("selp.f32 %f_m, %f_vis, %f_m, %p_tchk;".into());
                        body.push("selp.f32 %f_l, %f_b, %f_l, %p_tchk;".into());
                        body.push("selp.f32 %f_a, %f_alpha, %f_a, %p_tchk;".into());
                    }
                    if schedule.precision == PrecisionMode::Accurate {
                        body.push("div.rn.f32 %f_alpha, %f_a, %f_l;".into());
                    } else {
                        body.push("rcp.approx.ftz.f32 %f_alpha, %f_l;".into());
                        body.push("mul.f32 %f_alpha, %f_a, %f_alpha;".into());
                    }
                    body.push("@!%p_vld mov.f32 %f_alpha, 0f00000000;".into());
                    body.push("lg2.approx.f32 %f_b, %f_l;".into());
                    if lse_log2 {
                        body.push(format!("fma.rn.f32 %f_b, %f_m, 0f{log2e_bits:08X}, %f_b;"));
                    } else {
                        body.push(format!("fma.rn.f32 %f_b, %f_b, 0f{ln2_bits:08X}, %f_m;"));
                    }
                    body.push("@!%p_vld mov.f32 %f_b, 0fFF800000;".into());
                    let (lseg, lsep) = emit_view_elem_addr(
                        &mut body, lse_v, lse_st, None, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(
                        &mut body, lseg, lsep, DrainMode::Store,
                        if lseg { "%rd_a" } else { "%r_saddr" }, lse_v.dtype, "%f_b",
                    )?;
                    body.push(format!("mul.lo.u32 %r_col, %r_row, {n_cols};"));
                    body.push("mov.u32 %r_k, 0;".into());
                    body.push(format!("{l_c}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {n_cols};"));
                    body.push(format!("@%p_kdone bra {l_ce};"));
                    body.push("add.u32 %r_i, %r_col, %r_k;".into());
                    let (sg, sp) = emit_view_elem_addr(
                        &mut body, src_v, src_st, src_ring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                    )?;
                    emit_load_elem_f32(&mut body, sg, sp, if sg { "%rd_a" } else { "%r_saddr" }, src_v.dtype, "%f_a")?;
                    body.push("mul.f32 %f_a, %f_a, %f_alpha;".into());
                    let (dg, dp) = emit_view_elem_addr(
                        &mut body, dst_v, dst_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(
                        &mut body, dg, dp, drain_mode, if dg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_a",
                    )?;
                    body.push("add.u32 %r_k, %r_k, 1;".into());
                    body.push(format!("bra {l_c};"));
                    body.push(format!("{l_ce}:"));
                    body.push(format!("add.u32 %r_row, %r_row, {};", span.threads));
                    body.push(format!("bra {l_r};"));
                    body.push(format!("{l_re}:"));
                    consumer_ring_view_off.remove(dst);
                    consumer_ring_view_off.remove(&lse_view);
                    hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if let ReduceKind::OnlineSoftmax {
                    p_view, sum_view, acc_view, mask_view, bias_view, scale_bits, kv_bounds_from, score_cfg,
                } = red_kind
                {
                    used_softmax = true;
                    let m_rows = u32::try_from(src_v.shape[0]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("OnlineSoftmax M exceeds u32".into())
                    })?;
                    let n_cols = u32::try_from(src_v.shape[1]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("OnlineSoftmax N exceeds u32".into())
                    })?;
                    let need_kv_pos = score_cfg.causal
                        || score_cfg.window_left.is_some()
                        || score_cfg.window_right.is_some();
                    let kv_coord_info: Option<(&ViewTileMap, usize, u64, bool)> =
                        if let Some((kv_vid, kv_axis)) = kv_bounds_from
                            && let Some(&kv_tm) = tile_map_by_id.get(&kv_vid)
                        {
                            let need_tail = tiled_report.views_needing_tail_bounds.contains(&kv_vid);
                            if need_tail || need_kv_pos {
                                Some((kv_tm, kv_axis, kv_tm.global_shape[kv_axis], need_tail))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let q_coord_info: Option<(&ViewTileMap, usize, u64, bool)> =
                        if let Some((q_vid, q_axis)) = score_cfg.q_bounds_from
                            && let Some(&q_tm) = tile_map_by_id.get(&q_vid)
                        {
                            let need_tail = tiled_report.views_needing_tail_bounds.contains(&q_vid);
                            if need_tail || need_kv_pos {
                                Some((q_tm, q_axis, q_tm.global_shape[q_axis], need_tail))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let softcap_pair: Option<(u32, u32)> = if score_cfg.softcap_bits != 0 {
                        let cap = f32::from_bits(score_cfg.softcap_bits);
                        if !cap.is_finite() || cap <= 0.0 {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "OnlineSoftmax softcap must be finite positive".into(),
                            ));
                        }
                        Some(((1.0f32 / cap).to_bits(), score_cfg.softcap_bits))
                    } else {
                        None
                    };
                    let p_v = view_by_id[&p_view];
                    let p_st = view_storage[&p_view];
                    let l_v = view_by_id[&sum_view];
                    let l_st = view_storage[&sum_view];
                    let mut r_ids = vec![*src, *dst, sum_view];
                    r_ids.extend(
                        [
                            mask_view,
                            bias_view,
                            score_cfg.q_seg_view,
                            score_cfg.kv_seg_view,
                            score_cfg.q_start_view,
                        ]
                        .into_iter()
                        .flatten(),
                    );
                    let mut w_ids = vec![*dst, p_view, sum_view];
                    if let Some(av) = acc_view {
                        r_ids.push(av);
                        w_ids.push(av);
                    }
                    let smem_reads = filter_mutable_views(&view_storage, &r_ids);
                    let smem_writes = filter_mutable_views(&view_storage, &w_ids);
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                    emit_role_local_tid(&mut body, span, "%r_row");
                    let l_o = format!("L_SM_{op_idx}");
                    let l_oe = format!("L_SME_{op_idx}");
                    let l_m = format!("L_SMM_{op_idx}");
                    let l_me = format!("L_SMME_{op_idx}");
                    let l_p = format!("L_SMP_{op_idx}");
                    let l_pe = format!("L_SMPE_{op_idx}");
                    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
                    let emit_load_u32 = |body: &mut Vec<String>, vid: BufferId, idx_reg: &str, dst_reg: &str| -> Result<(), ScheduleLowerError> {
                        let v = view_by_id[&vid];
                        let st = view_storage[&vid];
                        let ring_off = consumer_ring_view_off.get(&vid).copied();
                        let (is_g, is_p) = emit_view_elem_addr(body, v, st, ring_off, &tiled_ctx, idx_reg, "%rd_a", "%r_saddr")?;
                        let spc = if is_g { "global" } else { "shared" };
                        let adr = if is_g { "%rd_a" } else { "%r_saddr" };
                        if is_p {
                            body.push(format!("mov.u32 {dst_reg}, 0;"));
                            body.push(format!("@%p_inb ld.{spc}.u32 {dst_reg}, [{adr}];"));
                        } else {
                            body.push(format!("ld.{spc}.u32 {dst_reg}, [{adr}];"));
                        }
                        Ok(())
                    };
                    let emit_softmax_logit = |body: &mut Vec<String>, aux_freg: &str| -> Result<(), ScheduleLowerError> {
                        body.push("add.u32 %r_idx, %r_off, %r_k;".into());
                        body.push("mov.pred %p_vld, %p_qok;".into());
                        let (sg, sp) = emit_view_elem_addr(
                            body, src_v, src_st, src_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        if sp {
                            body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                        }
                        emit_load_elem_f32(body, sg, sp, if sg { "%rd_a" } else { "%r_saddr" }, src_v.dtype, "%f_a")?;
                        body.push("mul.f32 %f_a, %f_a, %f_sc;".into());
                        if let Some((inv_cap, cap_bits)) = softcap_pair {
                            body.push(format!("mul.f32 %f_a, %f_a, 0f{inv_cap:08X};"));
                            body.push("tanh.approx.f32 %f_a, %f_a;".into());
                            body.push(format!("mul.f32 %f_a, %f_a, 0f{cap_bits:08X};"));
                        }
                        if let Some(bv_id) = bias_view {
                            let bv = view_by_id[&bv_id];
                            let bst = view_storage[&bv_id];
                            let bring = consumer_ring_view_off.get(&bv_id).copied();
                            let (bg, bp) = emit_view_elem_addr(
                                body, bv, bst, bring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            if bp {
                                body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                            }
                            emit_load_elem_f32(body, bg, bp, if bg { "%rd_a" } else { "%r_saddr" }, bv.dtype, aux_freg)?;
                            body.push(format!("add.f32 %f_a, %f_a, {aux_freg};"));
                        }
                        body.push("setp.gt.f32 %p_tchk, %f_a, 0fFF800000;".into());
                        body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                        if let Some((kv_tm, kv_axis, kv_gdim, need_tail)) = kv_coord_info {
                            body.push("cvt.u64.u32 %rd_lcoord, %r_k;".into());
                            emit_tile_axis_terms(body, kv_tm, kv_axis, "%rd_lcoord", tiled_ctx.active_loop_trips)?;
                            if need_tail {
                                body.push(format!("setp.lt.u64 %p_tchk, %rd_lcoord, {kv_gdim};"));
                                body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                            }
                        } else if need_kv_pos {
                            body.push("cvt.u64.u32 %rd_lcoord, %r_k;".into());
                        }
                        if need_kv_pos {
                            if score_cfg.causal {
                                body.push("setp.le.s64 %p_tchk, %rd_lcoord, %rd_qpos;".into());
                                body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                            }
                            if let Some(wl) = score_cfg.window_left {
                                body.push("sub.u64 %rd_tmp, %rd_qpos, %rd_lcoord;".into());
                                body.push(format!("setp.le.s64 %p_tchk, %rd_tmp, {wl};"));
                                body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                            }
                            if let Some(wr) = score_cfg.window_right {
                                body.push("sub.u64 %rd_tmp, %rd_lcoord, %rd_qpos;".into());
                                body.push(format!("setp.le.s64 %p_tchk, %rd_tmp, {wr};"));
                                body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                            }
                        }
                        if let Some(kvseg_id) = score_cfg.kv_seg_view {
                            emit_load_u32(body, kvseg_id, "%r_k", "%r_tmp")?;
                            body.push("setp.eq.u32 %p_tchk, %r_tmp, %r_qseg;".into());
                            body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                        }
                        if let Some(mv_id) = mask_view {
                            let mv = view_by_id[&mv_id];
                            let mst = view_storage[&mv_id];
                            let mring = consumer_ring_view_off.get(&mv_id).copied();
                            let (mg, mp) = emit_view_elem_addr(
                                body, mv, mst, mring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            if mp {
                                body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                            }
                            let spc = if mg { "global" } else { "shared" };
                            let adr = if mg { "%rd_a" } else { "%r_saddr" };
                            match mv.dtype {
                                ScalarDType::Bool | ScalarDType::I8 => {
                                    if mp {
                                        body.push("mov.u32 %r_tmp, 0;".into());
                                        body.push(format!("@%p_inb ld.{spc}.u8 %r_tmp, [{adr}];"));
                                    } else {
                                        body.push(format!("ld.{spc}.u8 %r_tmp, [{adr}];"));
                                    }
                                    body.push("setp.ne.u32 %p_tchk, %r_tmp, 0;".into());
                                }
                                _ => {
                                    emit_load_elem_f32(body, mg, mp, adr, mv.dtype, aux_freg)?;
                                    body.push(format!("setp.gt.f32 %p_tchk, {aux_freg}, 0f00000000;"));
                                }
                            }
                            body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                        }
                        Ok(())
                    };
                    body.push(format!("mov.f32 %f_sc, 0f{scale_bits:08X};"));
                    body.push(format!("{l_o}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_row, {m_rows};"));
                    body.push(format!("@%p_done bra {l_oe};"));
                    body.push(format!("mul.lo.u32 %r_off, %r_row, {n_cols};"));
                    body.push("setp.eq.u32 %p_qok, %r_tid, %r_tid;".into());
                    if let Some((q_tm, q_axis, q_gdim, need_tail)) = q_coord_info {
                        body.push("cvt.u64.u32 %rd_qpos, %r_row;".into());
                        emit_tile_axis_terms(&mut body, q_tm, q_axis, "%rd_qpos", tiled_ctx.active_loop_trips)?;
                        if need_tail {
                            body.push(format!("setp.lt.u64 %p_tchk, %rd_qpos, {q_gdim};"));
                            body.push("and.pred %p_qok, %p_qok, %p_tchk;".into());
                        }
                    } else if need_kv_pos {
                        body.push("cvt.u64.u32 %rd_qpos, %r_row;".into());
                    }
                    if need_kv_pos
                        && let Some(qst_id) = score_cfg.q_start_view
                    {
                        body.push("mov.u32 %r_idx, 0;".into());
                        emit_load_u32(&mut body, qst_id, "%r_idx", "%r_tmp")?;
                        body.push("cvt.s64.s32 %rd_tmp, %r_tmp;".into());
                        body.push("add.u64 %rd_qpos, %rd_qpos, %rd_tmp;".into());
                    }
                    if let Some(qseg_id) = score_cfg.q_seg_view {
                        emit_load_u32(&mut body, qseg_id, "%r_row", "%r_qseg")?;
                        body.push("setp.ne.u32 %p_tchk, %r_qseg, 0;".into());
                        body.push("and.pred %p_qok, %p_qok, %p_tchk;".into());
                    }
                    body.push("mov.f32 %f_m, 0fFF800000;".into());
                    body.push("mov.u32 %r_k, 0;".into());
                    body.push(format!("{l_m}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {n_cols};"));
                    body.push(format!("@%p_kdone bra {l_me};"));
                    emit_softmax_logit(&mut body, "%f_b")?;
                    body.push("@%p_vld max.f32 %f_m, %f_m, %f_a;".into());
                    body.push("add.u32 %r_k, %r_k, 1;".into());
                    body.push(format!("bra {l_m};"));
                    body.push(format!("{l_me}:"));
                    body.push("mov.f32 %f_a, 0fFF800000;".into());
                    body.push("mov.f32 %f_l, 0f00000000;".into());
                    if let Some(&(_, depth, _, _)) = active_loops.last() {
                        let l_init = format!("L_SM_INIT_{op_idx}");
                        body.push(format!("setp.eq.u64 %p_first, %rd_lp{depth}, 0;"));
                        body.push(format!("@%p_first bra {l_init};"));
                        let (mg, mp) = emit_view_elem_addr(
                            &mut body, dst_v, dst_st, consumer_ring_view_off.get(dst).copied(),
                            &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                        )?;
                        emit_load_elem_f32_default(
                            &mut body, mg, mp, if mg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_a", "0fFF800000",
                        )?;
                        let (lg, lp) = emit_view_elem_addr(
                            &mut body, l_v, l_st, consumer_ring_view_off.get(&sum_view).copied(),
                            &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                        )?;
                        emit_load_elem_f32(&mut body, lg, lp, if lg { "%rd_a" } else { "%r_saddr" }, l_v.dtype, "%f_l")?;
                        body.push(format!("{l_init}:"));
                    } else {
                        body.push("setp.eq.u32 %p_first, %r_tid, %r_tid;".into());
                    }
                    body.push("max.f32 %f_b, %f_a, %f_m;".into());
                    let (mg2, mp2) = emit_view_elem_addr(
                        &mut body, dst_v, dst_st, None, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(&mut body, mg2, mp2, DrainMode::Store, if mg2 { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_b")?;
                    body.push("setp.eq.f32 %p_tchk, %f_a, %f_b;".into());
                    body.push("sub.f32 %f_alpha, %f_a, %f_b;".into());
                    body.push("@%p_tchk mov.f32 %f_alpha, 0f00000000;".into());
                    body.push(format!("mul.f32 %f_alpha, %f_alpha, 0f{log2e_bits:08X};"));
                    body.push("ex2.approx.f32 %f_alpha, %f_alpha;".into());
                    body.push("mul.f32 %f_l, %f_l, %f_alpha;".into());
                    if let Some(av_id) = acc_view {
                        let av = view_by_id[&av_id];
                        let ast = view_storage[&av_id];
                        let dv = u32::try_from(av.shape[1]).map_err(|_| {
                            ScheduleLowerError::UnsupportedFeature("OnlineSoftmax acc Dv exceeds u32".into())
                        })?;
                        let l_a = format!("L_SMA_{op_idx}");
                        let l_ast = format!("L_SMAST_{op_idx}");
                        let l_ae = format!("L_SMAE_{op_idx}");
                        body.push(format!("mul.lo.u32 %r_col, %r_row, {dv};"));
                        body.push("mov.u32 %r_k, 0;".into());
                        body.push(format!("{l_a}:"));
                        body.push(format!("setp.ge.u32 %p_kdone, %r_k, {dv};"));
                        body.push(format!("@%p_kdone bra {l_ae};"));
                        body.push("add.u32 %r_idx, %r_col, %r_k;".into());
                        body.push("mov.f32 %f_a, 0f00000000;".into());
                        body.push(format!("@%p_first bra {l_ast};"));
                        let (ag, ap) = emit_view_elem_addr(
                            &mut body, av, ast, consumer_ring_view_off.get(&av_id).copied(),
                            &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        emit_load_elem_f32(&mut body, ag, ap, if ag { "%rd_a" } else { "%r_saddr" }, av.dtype, "%f_a")?;
                        body.push("mul.f32 %f_a, %f_a, %f_alpha;".into());
                        body.push(format!("{l_ast}:"));
                        let (ag2, ap2) = emit_view_elem_addr(
                            &mut body, av, ast, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        emit_store_elem_f32(&mut body, ag2, ap2, DrainMode::Store, if ag2 { "%rd_a" } else { "%r_saddr" }, av.dtype, "%f_a")?;
                        body.push("add.u32 %r_k, %r_k, 1;".into());
                        body.push(format!("bra {l_a};"));
                        body.push(format!("{l_ae}:"));
                    }
                    body.push("mov.u32 %r_k, 0;".into());
                    body.push(format!("{l_p}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {n_cols};"));
                    body.push(format!("@%p_kdone bra {l_pe};"));
                    emit_softmax_logit(&mut body, "%f_alpha")?;
                    body.push("sub.f32 %f_a, %f_a, %f_b;".into());
                    // Guard BEFORE LOG2_E/ex2 so all-masked or `-inf`-biased tiles never evaluate `-inf - (-inf) = NaN`
                    // and visible biases down to `-f32::MAX` subtract `m_new` cleanly before scaling by `LOG2_E`.
                    body.push("@!%p_vld mov.f32 %f_a, 0f00000000;".into());
                    body.push(format!("mul.f32 %f_a, %f_a, 0f{log2e_bits:08X};"));
                    body.push("ex2.approx.f32 %f_a, %f_a;".into());
                    body.push("@!%p_vld mov.f32 %f_a, 0f00000000;".into());
                    let (pg, pp) = emit_view_elem_addr(
                        &mut body, p_v, p_st, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(&mut body, pg, pp, DrainMode::Store, if pg { "%rd_a" } else { "%r_saddr" }, p_v.dtype, "%f_a")?;
                    body.push("add.f32 %f_l, %f_l, %f_a;".into());
                    body.push("add.u32 %r_k, %r_k, 1;".into());
                    body.push(format!("bra {l_p};"));
                    body.push(format!("{l_pe}:"));
                    let (lg2, lp2) = emit_view_elem_addr(
                        &mut body, l_v, l_st, None, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(&mut body, lg2, lp2, DrainMode::Store, if lg2 { "%rd_a" } else { "%r_saddr" }, l_v.dtype, "%f_l")?;
                    body.push(format!("add.u32 %r_row, %r_row, {};", span.threads));
                    body.push(format!("bra {l_o};"));
                    body.push(format!("{l_oe}:"));
                    consumer_ring_view_off.remove(dst);
                    consumer_ring_view_off.remove(&p_view);
                    consumer_ring_view_off.remove(&sum_view);
                    if let Some(av) = acc_view {
                        consumer_ring_view_off.remove(&av);
                    }
                    hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if let Some(rime_schedule::tile_graph::SoftmaxBackward {
                    dp_view, lse_view, mask_view, bias_view, vis_view, dbias_view, scale_bits, kv_bounds_from, score_cfg, lse_log2,
                }) = red_kind.softmax_backward() {
                    if !score_cfg.is_default() || dbias_view.is_some() {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "SoftmaxBackward extended score_cfg/dbias not yet wired in NVIDIA cute::schedule lowerer".into(),
                        ));
                    }
                    used_softmax = true;
                    let m_rows = u32::try_from(src_v.shape[0]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("SoftmaxBwd M exceeds u32".into())
                    })?;
                    let n_cols = u32::try_from(src_v.shape[1]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("SoftmaxBwd N exceeds u32".into())
                    })?;
                    let dp_v = view_by_id[&dp_view];
                    let dp_st = view_storage[&dp_view];
                    let dp_ring = consumer_ring_view_off.get(&dp_view).copied();
                    let lse_v = view_by_id[&lse_view];
                    let lse_st = view_storage[&lse_view];
                    let lse_ring = consumer_ring_view_off.get(&lse_view).copied();
                    let kv_tail_info: Option<(&ViewTileMap, usize, u64)> =
                        if let Some((kv_vid, kv_axis)) = kv_bounds_from
                            && let Some(&kv_tm) = tile_map_by_id.get(&kv_vid)
                            && tiled_report.views_needing_tail_bounds.contains(&kv_vid)
                        {
                            Some((kv_tm, kv_axis, kv_tm.global_shape[kv_axis]))
                        } else {
                            None
                        };
                    let mut r_ids = vec![*src, dp_view, lse_view];
                    if let Some(mv) = mask_view {
                        r_ids.push(mv);
                    }
                    if let Some(bv) = bias_view {
                        r_ids.push(bv);
                    }
                    let mut w_ids = vec![*dst];
                    match red_kind {
                        ReduceKind::SoftmaxBwdGrad {
                            d_view,
                            p_view,
                            d_out_view,
                            ..
                        } => {
                            r_ids.push(d_view);
                            if let Some(vv) = vis_view {
                                r_ids.push(vv);
                            }
                            w_ids.push(p_view);
                            if let Some(dov) = d_out_view {
                                w_ids.push(dov);
                            }
                        }
                        ReduceKind::SoftmaxBwdAccumD { .. } => {
                            if let Some(vv) = vis_view {
                                w_ids.push(vv);
                            }
                        }
                        _ => {}
                    }
                    let smem_reads = filter_mutable_views(&view_storage, &r_ids);
                    let smem_writes = filter_mutable_views(&view_storage, &w_ids);
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                    emit_role_local_tid(&mut body, span, "%r_row");
                    let l_o = format!("L_SB_{op_idx}");
                    let l_oe = format!("L_SBE_{op_idx}");
                    let l_k = format!("L_SBK_{op_idx}");
                    let l_ke = format!("L_SBKE_{op_idx}");
                    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
                    body.push(format!("mov.f32 %f_sc, 0f{scale_bits:08X};"));
                    body.push(format!("{l_o}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_row, {m_rows};"));
                    body.push(format!("@%p_done bra {l_oe};"));
                    body.push(format!("mul.lo.u32 %r_off, %r_row, {n_cols};"));
                    let (lg, lp) = emit_view_elem_addr(
                        &mut body, lse_v, lse_st, lse_ring, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                    )?;
                    emit_load_elem_f32_default(
                        &mut body, lg, lp, if lg { "%rd_a" } else { "%r_saddr" }, lse_v.dtype, "%f_l", "0fFF800000",
                    )?;
                    // `%p_first` holds `lse[row].is_finite()` (false for ±inf / NaN -> zero P & dS).
                    body.push("abs.f32 %f_alpha, %f_l;".into());
                    body.push("setp.lt.f32 %p_first, %f_alpha, 0f7F800000;".into());
                    if let ReduceKind::SoftmaxBwdGrad {
                        d_view,
                        d_out_view,
                        ..
                    } = red_kind
                    {
                        let dv = view_by_id[&d_view];
                        let dst_s = view_storage[&d_view];
                        let d_ring = consumer_ring_view_off.get(&d_view).copied();
                        let (dg, dp_pred) = emit_view_elem_addr(
                            &mut body, dv, dst_s, d_ring, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                        )?;
                        emit_load_elem_f32(
                            &mut body, dg, dp_pred, if dg { "%rd_a" } else { "%r_saddr" }, dv.dtype, "%f_m",
                        )?;
                        if let Some(vv_id) = vis_view {
                            let vv = view_by_id[&vv_id];
                            let vst = view_storage[&vv_id];
                            let vring = consumer_ring_view_off.get(&vv_id).copied();
                            let (vg, vp) = emit_view_elem_addr(
                                &mut body, vv, vst, vring, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(
                                &mut body, vg, vp, if vg { "%rd_a" } else { "%r_saddr" }, vv.dtype, "%f_vis",
                            )?;
                        }
                        if d_out_view.is_some() {
                            body.push("mov.f32 %f_acc, 0f00000000;".into());
                        }
                    } else {
                        body.push("mov.f32 %f_acc, 0f00000000;".into());
                        if vis_view.is_some() {
                            body.push("mov.f32 %f_vis, 0f00000000;".into());
                        }
                    }
                    body.push("mov.u32 %r_k, 0;".into());
                    body.push(format!("{l_k}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {n_cols};"));
                    body.push(format!("@%p_kdone bra {l_ke};"));
                    body.push("add.u32 %r_idx, %r_off, %r_k;".into());
                    // Maintain score validity strictly in `%p_vld`, keeping `%p_inb` exclusively
                    // for `emit_view_elem_addr` memory bounds so direct GMEM mapped loads/stores
                    // never clobber row/score validity.
                    body.push("and.pred %p_vld, %p_first, %p_first;".into());
                    let (sg, sp) = emit_view_elem_addr(
                        &mut body, src_v, src_st, src_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                    )?;
                    if sp {
                        body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                    }
                    emit_load_elem_f32(&mut body, sg, sp, if sg { "%rd_a" } else { "%r_saddr" }, src_v.dtype, "%f_a")?;
                    body.push("mul.f32 %f_a, %f_a, %f_sc;".into());
                    if let Some(bv_id) = bias_view {
                        let bv = view_by_id[&bv_id];
                        let bst = view_storage[&bv_id];
                        let bring = consumer_ring_view_off.get(&bv_id).copied();
                        let (bg, bp) = emit_view_elem_addr(
                            &mut body, bv, bst, bring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        if bp {
                            body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                        }
                        emit_load_elem_f32(&mut body, bg, bp, if bg { "%rd_a" } else { "%r_saddr" }, bv.dtype, "%f_b")?;
                        body.push("add.f32 %f_a, %f_a, %f_b;".into());
                    }
                    body.push("setp.gt.f32 %p_tchk, %f_a, 0fFF800000;".into());
                    body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                    if lse_log2 {
                        body.push(format!("mul.f32 %f_a, %f_a, 0f{log2e_bits:08X};"));
                    }
                    body.push("sub.f32 %f_a, %f_a, %f_l;".into());
                    if let Some((kv_tm, kv_axis, kv_gdim)) = kv_tail_info {
                        emit_kv_col_pred_inner(&mut body, kv_tm, kv_axis, kv_gdim, "%r_k", false, tiled_ctx.active_loop_trips)?;
                        body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                    }
                    if let Some(mv_id) = mask_view {
                        let mv = view_by_id[&mv_id];
                        let mst = view_storage[&mv_id];
                        let mring = consumer_ring_view_off.get(&mv_id).copied();
                        let (mg, mp) = emit_view_elem_addr(
                            &mut body, mv, mst, mring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        if mp {
                            body.push("and.pred %p_vld, %p_vld, %p_inb;".into());
                        }
                        emit_load_elem_f32(&mut body, mg, mp, if mg { "%rd_a" } else { "%r_saddr" }, mv.dtype, "%f_b")?;
                        body.push("setp.gt.f32 %p_tchk, %f_b, 0f00000000;".into());
                        body.push("and.pred %p_vld, %p_vld, %p_tchk;".into());
                    }
                    body.push("@!%p_vld mov.f32 %f_a, 0f00000000;".into());
                    if !lse_log2 {
                        body.push(format!("mul.f32 %f_a, %f_a, 0f{log2e_bits:08X};"));
                    }
                    body.push("ex2.approx.f32 %f_a, %f_a;".into());
                    body.push("@!%p_vld mov.f32 %f_a, 0f00000000;".into());
                    // Load dP[row, k] -> %f_b (memory predicate `%p_inb` does not touch `%p_vld`).
                    let (dpg, dpp) = emit_view_elem_addr(
                        &mut body, dp_v, dp_st, dp_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                    )?;
                    emit_load_elem_f32(&mut body, dpg, dpp, if dpg { "%rd_a" } else { "%r_saddr" }, dp_v.dtype, "%f_b")?;
                    if let ReduceKind::SoftmaxBwdGrad {
                        p_view,
                        d_out_view,
                        ..
                    } = red_kind
                    {
                        if vis_view.is_some() {
                            // Exact singleton row handling (`vis_acc <= 1.0`): forces `P = 1.0`
                            // on the sole visible key and `dS = 0.0` bit-exact even when forward
                            // LSE rounded differently in f64 vs f32.
                            body.push("setp.le.f32 %p_tchk, %f_vis, 0f3F800000;".into());
                            body.push("and.pred %p_tchk, %p_tchk, %p_vld;".into());
                            body.push("@%p_tchk mov.f32 %f_a, 0f3F800000;".into());
                        }
                        if d_out_view.is_some() {
                            body.push("@%p_vld fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;".into());
                        }
                        let pv = view_by_id[&p_view];
                        let pst = view_storage[&p_view];
                        let (pg, pp) = emit_view_elem_addr(
                            &mut body, pv, pst, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        emit_store_elem_f32(&mut body, pg, pp, DrainMode::Store, if pg { "%rd_a" } else { "%r_saddr" }, pv.dtype, "%f_a")?;
                        body.push("sub.f32 %f_b, %f_b, %f_m;".into());
                        body.push("mul.f32 %f_b, %f_a, %f_b;".into());
                        body.push("mul.f32 %f_b, %f_b, %f_sc;".into());
                        body.push("@!%p_vld mov.f32 %f_b, 0f00000000;".into());
                        if vis_view.is_some() {
                            body.push("setp.le.f32 %p_tchk, %f_vis, 0f3F800000;".into());
                            body.push("@%p_tchk mov.f32 %f_b, 0f00000000;".into());
                        }
                        let (dsg, dsp) = emit_view_elem_addr(
                            &mut body, dst_v, dst_st, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        emit_store_elem_f32(&mut body, dsg, dsp, drain_mode, if dsg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_b")?;
                    } else {
                        body.push("@%p_vld fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;".into());
                        if vis_view.is_some() {
                            body.push("@%p_vld add.f32 %f_vis, %f_vis, 0f3F800000;".into());
                        }
                    }
                    body.push("add.u32 %r_k, %r_k, 1;".into());
                    body.push(format!("bra {l_k};"));
                    body.push(format!("{l_ke}:"));
                    if matches!(red_kind, ReduceKind::SoftmaxBwdAccumD { .. }) {
                        let (dg, dp_out) = emit_view_elem_addr(
                            &mut body, dst_v, dst_st, None, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                        )?;
                        emit_store_elem_f32(&mut body, dg, dp_out, drain_mode, if dg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_acc")?;
                        if let Some(vv_id) = vis_view {
                            let vv = view_by_id[&vv_id];
                            let vst = view_storage[&vv_id];
                            let (vg, vp) = emit_view_elem_addr(
                                &mut body, vv, vst, None, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                            )?;
                            emit_store_elem_f32(&mut body, vg, vp, DrainMode::Store, if vg { "%rd_a" } else { "%r_saddr" }, vv.dtype, "%f_vis")?;
                            consumer_ring_view_off.remove(&vv_id);
                        }
                    }
                    if let ReduceKind::SoftmaxBwdGrad {
                        d_out_view: Some(dov_id),
                        ..
                    } = red_kind
                    {
                        let dov = view_by_id[&dov_id];
                        let dost = view_storage[&dov_id];
                        let (dog, dop) = emit_view_elem_addr(
                            &mut body, dov, dost, None, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                        )?;
                        emit_store_elem_f32(
                            &mut body,
                            dog,
                            dop,
                            DrainMode::Store,
                            if dog { "%rd_a" } else { "%r_saddr" },
                            dov.dtype,
                            "%f_acc",
                        )?;
                        consumer_ring_view_off.remove(&dov_id);
                    }
                    body.push(format!("add.u32 %r_row, %r_row, {};", span.threads));
                    body.push(format!("bra {l_o};"));
                    body.push(format!("{l_oe}:"));
                    consumer_ring_view_off.remove(dst);
                    if let ReduceKind::SoftmaxBwdGrad { p_view, .. } = red_kind {
                        consumer_ring_view_off.remove(&p_view);
                    }
                    hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if matches!(red_kind, ReduceKind::RmsNorm { .. } | ReduceKind::RmsNormBwd { .. }) {
                    used_softmax = true;
                    let m_rows = u32::try_from(src_v.shape[0]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("RMSNorm M exceeds u32".into())
                    })?;
                    let k_cols = u32::try_from(src_v.shape[1]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("RMSNorm K exceeds u32".into())
                    })?;
                    let mut r_ids = vec![*src];
                    let mut w_ids = vec![*dst];
                    red_kind.visit_auxiliary_views(|id, read| {
                        if read {
                            r_ids.push(id);
                        } else {
                            w_ids.push(id);
                        }
                        Ok::<_, ScheduleLowerError>(())
                    })?;
                    let smem_reads = filter_mutable_views(&view_storage, &r_ids);
                    let smem_writes = filter_mutable_views(&view_storage, &w_ids);
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                    for id in &w_ids {
                        consumer_ring_view_off.remove(id);
                    }
                    let load = |body: &mut Vec<String>, id: BufferId, index: &str, reg: &str| {
                        let view = view_by_id[&id];
                        let ring = consumer_ring_view_off.get(&id).copied();
                        let (global, pred) = emit_view_elem_addr(
                            body, view, view_storage[&id], ring, &tiled_ctx, index, "%rd_a", "%r_saddr",
                        )?;
                        emit_load_elem_f32(body, global, pred, if global { "%rd_a" } else { "%r_saddr" }, view.dtype, reg)
                    };
                    let store = |body: &mut Vec<String>, id: BufferId, index: &str, reg: &str, mode| {
                        let view = view_by_id[&id];
                        let (global, pred) = emit_view_elem_addr(
                            body, view, view_storage[&id], None, &tiled_ctx, index, "%rd_a", "%r_saddr",
                        )?;
                        emit_store_elem_f32(body, global, pred, mode, if global { "%rd_a" } else { "%r_saddr" }, view.dtype, reg)
                    };
                    let (weight, x) = match red_kind {
                        ReduceKind::RmsNorm { weight_view, .. } => (weight_view, None),
                        ReduceKind::RmsNormBwd { weight_view, x_view, .. } => (weight_view, Some(x_view)),
                        _ => unreachable!(),
                    };
                    let inv_k_bits = (1.0f32 / (k_cols as f32)).to_bits();
                    emit_role_local_tid(&mut body, span, "%r_row");
                    let l_o = format!("L_RN_{op_idx}");
                    let l_oe = format!("L_RNE_{op_idx}");
                    body.push(format!("{l_o}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_row, {m_rows};"));
                    body.push(format!("@%p_done bra {l_oe};"));
                    body.push(format!("mul.lo.u32 %r_off, %r_row, {k_cols};"));
                    if let ReduceKind::RmsNormBwd { inv_view, .. } = red_kind {
                        load(&mut body, inv_view, "%r_row", "%f_m")?;
                    }
                    body.push("mov.f32 %f_acc, 0f00000000;".into());
                    // Both passes reduce a row before writing it. Backward reduces (dY * W) * X,
                    // forward reduces X * X and applies W only after normalization.
                    for write in [false, true] {
                        let tag = if write { "RNW" } else { "RNS" };
                        let start = format!("L_{tag}_{op_idx}");
                        let end = format!("L_{tag}E_{op_idx}");
                        body.push("mov.u32 %r_k, 0;".into());
                        body.push(format!("{start}:"));
                        body.push(format!("setp.ge.u32 %p_kdone, %r_k, {k_cols};"));
                        body.push(format!("@%p_kdone bra {end};"));
                        body.push("add.u32 %r_idx, %r_off, %r_k;".into());
                        load(&mut body, *src, "%r_idx", "%f_a")?;
                        if x.is_none() && write {
                            body.push("mul.f32 %f_a, %f_a, %f_m;".into());
                        }
                        if let Some(w) = weight && (x.is_some() || write) {
                            load(&mut body, w, "%r_k", "%f_b")?;
                            body.push("mul.f32 %f_a, %f_a, %f_b;".into());
                        }
                        if let Some(x_id) = x {
                            load(&mut body, x_id, "%r_idx", "%f_b")?;
                        }
                        if write {
                            if x.is_some() {
                                body.push("mul.f32 %f_b, %f_b, %f_l;".into());
                                body.push("sub.f32 %f_a, %f_a, %f_b;".into());
                                body.push("mul.f32 %f_a, %f_a, %f_m;".into());
                            }
                            store(&mut body, *dst, "%r_idx", "%f_a", drain_mode)?;
                        } else {
                            let rhs = if x.is_some() { "%f_b" } else { "%f_a" };
                            body.push(format!("fma.rn.f32 %f_acc, %f_a, {rhs}, %f_acc;"));
                        }
                        body.push("add.u32 %r_k, %r_k, 1;".into());
                        body.push(format!("bra {start};"));
                        body.push(format!("{end}:"));
                        if !write {
                            body.push(format!("mul.f32 %f_acc, %f_acc, 0f{inv_k_bits:08X};"));
                            if let ReduceKind::RmsNorm { inv_view, eps_bits, .. } = red_kind {
                                body.push(format!("add.f32 %f_acc, %f_acc, 0f{eps_bits:08X};"));
                                body.push("rsqrt.approx.f32 %f_m, %f_acc;".into());
                                if let Some(id) = inv_view {
                                    store(&mut body, id, "%r_row", "%f_m", DrainMode::Store)?;
                                }
                            } else {
                                body.push("mul.f32 %f_l, %f_m, %f_m;".into());
                                body.push("mul.f32 %f_l, %f_l, %f_acc;".into());
                            }
                        }
                    }
                    body.push(format!("add.u32 %r_row, %r_row, {};", span.threads));
                    body.push(format!("bra {l_o};"));
                    body.push(format!("{l_oe}:"));
                    if let ReduceKind::RmsNormBwd { x_view, inv_view, dw_view: Some(dw_id), .. } = red_kind {
                        emit_role_local_tid(&mut body, span, "%r_col");
                        let l_c = format!("L_RNBC_{op_idx}");
                        let l_ce = format!("L_RNBCE_{op_idx}");
                        let l_r = format!("L_RNBR_{op_idx}");
                        let l_re = format!("L_RNBRE_{op_idx}");
                        body.push(format!("{l_c}:"));
                        body.push(format!("setp.ge.u32 %p_done, %r_col, {k_cols};"));
                        body.push(format!("@%p_done bra {l_ce};"));
                        body.push("mov.f32 %f_acc, 0f00000000;".into());
                        body.push("mov.u32 %r_row, 0;".into());
                        body.push(format!("{l_r}:"));
                        body.push(format!("setp.ge.u32 %p_kdone, %r_row, {m_rows};"));
                        body.push(format!("@%p_kdone bra {l_re};"));
                        body.push(format!("mul.lo.u32 %r_idx, %r_row, {k_cols};"));
                        body.push("add.u32 %r_idx, %r_idx, %r_col;".into());
                        load(&mut body, *src, "%r_idx", "%f_a")?;
                        load(&mut body, x_view, "%r_idx", "%f_b")?;
                        body.push("mul.f32 %f_a, %f_a, %f_b;".into());
                        load(&mut body, inv_view, "%r_row", "%f_b")?;
                        body.push("fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;".into());
                        body.push("add.u32 %r_row, %r_row, 1;".into());
                        body.push(format!("bra {l_r};"));
                        body.push(format!("{l_re}:"));
                        store(&mut body, dw_id, "%r_col", "%f_acc", DrainMode::Store)?;
                        body.push(format!("add.u32 %r_col, %r_col, {};", span.threads));
                        body.push(format!("bra {l_c};"));
                        body.push(format!("{l_ce}:"));
                    }
                    hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if let ReduceKind::ChunkDecay { g_view, starts_view, seq_bounds_from, scale_bits, mode, base2 } = red_kind {
                    if starts_view.is_some() || seq_bounds_from.is_some() {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "ChunkDecay starts_view/seq_bounds_from is not yet lowered on NVIDIA PTX".into(),
                        ));
                    }
                    if let Some(gv_id) = g_view
                        && view_by_id[&gv_id].shape.len() != 1
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "ChunkDecay 2D PerKeyDim g_view is not yet lowered on NVIDIA PTX".into(),
                        ));
                    }
                    used_softmax = true;
                    let m_rows = u32::try_from(src_v.shape[0]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("ChunkDecay M exceeds u32".into())
                    })?;
                    let n_cols = u32::try_from(src_v.shape.get(1).copied().unwrap_or(1)).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("ChunkDecay N exceeds u32".into())
                    })?;
                    let mut r_ids = vec![*src];
                    if let Some(gv) = g_view {
                        r_ids.push(gv);
                    }
                    let w_ids = vec![*dst];
                    let smem_reads = filter_mutable_views(&view_storage, &r_ids);
                    let smem_writes = filter_mutable_views(&view_storage, &w_ids);
                    emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                    hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                    consumer_ring_view_off.remove(dst);
                    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
                    let emit_exp_reg = |body: &mut Vec<String>, dst_r: &str, src_r: &str| {
                        if base2 {
                            body.push(format!("ex2.approx.f32 {dst_r}, {src_r};"));
                        } else {
                            body.push(format!("mul.f32 {dst_r}, {src_r}, 0f{log2e_bits:08X};"));
                            body.push(format!("ex2.approx.f32 {dst_r}, {dst_r};"));
                        }
                    };
                    body.push(format!("mov.f32 %f_sc, 0f{scale_bits:08X};"));
                    if matches!(mode, ChunkDecayMode::RowToTerminal | ChunkDecayMode::TileTerminal) {
                        if let Some(gv_id) = g_view {
                            let gv = view_by_id[&gv_id];
                            let gst = view_storage[&gv_id];
                            let gring = consumer_ring_view_off.get(&gv_id).copied();
                            let c_last = u32::try_from(gv.shape[0] - 1).map_err(|_| {
                                ScheduleLowerError::UnsupportedFeature("ChunkDecay g length exceeds u32".into())
                            })?;
                            body.push(format!("mov.u32 %r_tmp, {c_last};"));
                            let (gg, gp) = emit_view_elem_addr(
                                &mut body, gv, gst, gring, &tiled_ctx, "%r_tmp", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(&mut body, gg, gp, if gg { "%rd_a" } else { "%r_saddr" }, gv.dtype, "%f_l")?;
                            if mode == ChunkDecayMode::TileTerminal {
                                emit_exp_reg(&mut body, "%f_alpha", "%f_l");
                                body.push("mul.f32 %f_alpha, %f_alpha, %f_sc;".into());
                            }
                        } else if mode == ChunkDecayMode::TileTerminal {
                            body.push("mov.f32 %f_alpha, %f_sc;".into());
                        }
                    }
                    emit_role_local_tid(&mut body, span, "%r_row");
                    let l_o = format!("L_CD_{op_idx}");
                    let l_oe = format!("L_CDE_{op_idx}");
                    let l_k = format!("L_CDK_{op_idx}");
                    let l_ke = format!("L_CDKE_{op_idx}");
                    let l_st = format!("L_CDST_{op_idx}");
                    body.push(format!("{l_o}:"));
                    body.push(format!("setp.ge.u32 %p_done, %r_row, {m_rows};"));
                    body.push(format!("@%p_done bra {l_oe};"));
                    body.push(format!("mul.lo.u32 %r_off, %r_row, {n_cols};"));
                    if mode != ChunkDecayMode::TileTerminal {
                        if let Some(gv_id) = g_view {
                            let gv = view_by_id[&gv_id];
                            let gst = view_storage[&gv_id];
                            let gring = consumer_ring_view_off.get(&gv_id).copied();
                            let (gg, gp) = emit_view_elem_addr(
                                &mut body, gv, gst, gring, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(&mut body, gg, gp, if gg { "%rd_a" } else { "%r_saddr" }, gv.dtype, "%f_m")?;
                            if !matches!(mode, ChunkDecayMode::CausalIntra | ChunkDecayMode::StrictCausalIntra) {
                                if mode == ChunkDecayMode::RowScale {
                                    body.push("mul.f32 %f_alpha, %f_m, %f_sc;".into());
                                } else {
                                    let exponent = if mode == ChunkDecayMode::RowToTerminal {
                                        body.push("sub.f32 %f_alpha, %f_l, %f_m;".into());
                                        "%f_alpha"
                                    } else {
                                        "%f_m"
                                    };
                                    emit_exp_reg(&mut body, "%f_alpha", exponent);
                                    body.push("mul.f32 %f_alpha, %f_alpha, %f_sc;".into());
                                }
                            }
                        } else if !matches!(mode, ChunkDecayMode::CausalIntra | ChunkDecayMode::StrictCausalIntra) {
                            body.push("mov.f32 %f_alpha, %f_sc;".into());
                        }
                    }
                    body.push("mov.u32 %r_k, 0;".into());
                    body.push(format!("{l_k}:"));
                    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {n_cols};"));
                    body.push(format!("@%p_kdone bra {l_ke};"));
                    body.push("add.u32 %r_idx, %r_off, %r_k;".into());
                    if matches!(mode, ChunkDecayMode::CausalIntra | ChunkDecayMode::StrictCausalIntra) {
                        // Guard `j <= i` (or `j < i` for StrictCausalIntra) BEFORE evaluating
                        // `exp(g[i] - g[j])` so upper-triangular differences never overflow.
                        let cmp = if mode == ChunkDecayMode::StrictCausalIntra { "lt" } else { "le" };
                        body.push(format!("setp.{cmp}.u32 %p_vld, %r_k, %r_row;"));
                        body.push("mov.f32 %f_a, 0f00000000;".into());
                        body.push(format!("@!%p_vld bra {l_st};"));
                        let (sg, sp) = emit_view_elem_addr(
                            &mut body, src_v, src_st, src_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        emit_load_elem_f32(&mut body, sg, sp, if sg { "%rd_a" } else { "%r_saddr" }, src_v.dtype, "%f_a")?;
                        body.push("mul.f32 %f_a, %f_a, %f_sc;".into());
                        if let Some(gv_id) = g_view {
                            let gv = view_by_id[&gv_id];
                            let gst = view_storage[&gv_id];
                            let gring = consumer_ring_view_off.get(&gv_id).copied();
                            let (gg, gp) = emit_view_elem_addr(
                                &mut body, gv, gst, gring, &tiled_ctx, "%r_k", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(&mut body, gg, gp, if gg { "%rd_a" } else { "%r_saddr" }, gv.dtype, "%f_b")?;
                            body.push("sub.f32 %f_b, %f_m, %f_b;".into());
                            emit_exp_reg(&mut body, "%f_b", "%f_b");
                            body.push("mul.f32 %f_a, %f_a, %f_b;".into());
                        }
                        body.push(format!("{l_st}:"));
                    } else {
                        let (sg, sp) = emit_view_elem_addr(
                            &mut body, src_v, src_st, src_ring, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                        )?;
                        emit_load_elem_f32(&mut body, sg, sp, if sg { "%rd_a" } else { "%r_saddr" }, src_v.dtype, "%f_a")?;
                        body.push("mul.f32 %f_a, %f_a, %f_alpha;".into());
                    }
                    let (dg, dp) = emit_view_elem_addr(
                        &mut body, dst_v, dst_st, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(&mut body, dg, dp, drain_mode, if dg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_a")?;
                    body.push("add.u32 %r_k, %r_k, 1;".into());
                    body.push(format!("bra {l_k};"));
                    body.push(format!("{l_ke}:"));
                    body.push(format!("add.u32 %r_row, %r_row, {};", span.threads));
                    body.push(format!("bra {l_o};"));
                    body.push(format!("{l_oe}:"));
                    hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                    if guarded {
                        body.push(format!("{skip}:"));
                    }
                    continue;
                }
                if !matches!(red_kind, ReduceKind::Sum | ReduceKind::Max) {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "ReduceKind::{red_kind:?} is not yet lowered on NVIDIA PTX"
                    )));
                }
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
                let smem_reads = filter_mutable_views(&view_storage, std::slice::from_ref(src));
                let smem_writes = filter_mutable_views(&view_storage, std::slice::from_ref(dst));
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_o = format!("L_RO_{op_idx}");
                let l_oe = format!("L_ROE_{op_idx}");
                let l_r = format!("L_RR_{op_idx}");
                let l_re = format!("L_RRE_{op_idx}");
                let (init_lit, combine_op) = match red_kind {
                    ReduceKind::Max => ("0fFF800000", "max.f32"),
                    _ => ("0f00000000", "add.f32"),
                };
                body.push(format!("{l_o}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {dst_elems};"));
                body.push(format!("@%p_done bra {l_oe};"));
                body.push(format!("div.u32 %r_row, %r_i, {inner_stride};"));
                body.push(format!("rem.u32 %r_col, %r_i, {inner_stride};"));
                let outer_stride = reduce_len.checked_mul(inner_stride).ok_or_else(|| {
                    ScheduleLowerError::UnsupportedFeature("Reduce outer stride overflows u32".into())
                })?;
                body.push(format!("mad.lo.u32 %r_off, %r_row, {outer_stride}, %r_col;"));
                body.push(format!("mov.f32 %f_acc, {init_lit};"));
                body.push("mov.u32 %r_k, 0;".into());
                body.push(format!("{l_r}:"));
                body.push(format!("setp.ge.u32 %p_kdone, %r_k, {reduce_len};"));
                body.push(format!("@%p_kdone bra {l_re};"));
                body.push(format!("mad.lo.u32 %r_idx, %r_k, {inner_stride}, %r_off;"));
                let _ = emit_view_load_f32_default(
                    &mut body, src_v, src_st, src_ring, &tiled_ctx, "%r_idx", "%f_a", init_lit,
                )?;
                body.push(format!("{combine_op} %f_acc, %f_acc, %f_a;"));
                body.push("add.u32 %r_k, %r_k, 1;".into());
                body.push(format!("bra {l_r};"));
                body.push(format!("{l_re}:"));
                let (dg, dp) = emit_view_elem_addr(
                    &mut body, dst_v, dst_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                )?;
                emit_store_elem_f32(&mut body, dg, dp, drain_mode, if dg { "%rd_a" } else { "%r_saddr" }, dst_v.dtype, "%f_acc")?;
                body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                body.push(format!("bra {l_o};"));
                body.push(format!("{l_oe}:"));
                consumer_ring_view_off.remove(dst);
                hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                if guarded {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                let st_v = view_by_id[state];
                let in_v = view_by_id[input];
                let out_v = view_by_id[output];
                let st_st = view_storage[state];
                let in_st = view_storage[input];
                let out_st = view_storage[output];
                let st_ring = consumer_ring_view_off.get(state).copied();
                let in_ring = consumer_ring_view_off.get(input).copied();
                let drain_mode = match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::Drain(m)) => *m,
                    _ => DrainMode::Store,
                };
                let elems = u32::try_from(st_v.elements()).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("ScanStep elements exceed u32".into())
                })?;
                let smem_reads = filter_mutable_views(&view_storage, &[*state, *input]);
                let smem_writes = filter_mutable_views(&view_storage, &[*state, *output]);
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_s = format!("L_SC_{op_idx}");
                let l_se = format!("L_SCE_{op_idx}");
                body.push(format!("{l_s}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {elems};"));
                body.push(format!("@%p_done bra {l_se};"));
                let (sg, sp) = emit_view_elem_addr(&mut body, st_v, st_st, st_ring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr")?;
                emit_load_elem_f32(&mut body, sg, sp, if sg { "%rd_a" } else { "%r_saddr" }, st_v.dtype, "%f_a")?;
                let (ig, ip) = emit_view_elem_addr(&mut body, in_v, in_st, in_ring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr")?;
                emit_load_elem_f32(&mut body, ig, ip, if ig { "%rd_a" } else { "%r_saddr" }, in_v.dtype, "%f_b")?;
                body.push("add.f32 %f_acc, %f_a, %f_b;".into());
                let (sg2, sp2) = emit_view_elem_addr(&mut body, st_v, st_st, st_ring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr")?;
                emit_store_elem_f32(&mut body, sg2, sp2, DrainMode::Store, if sg2 { "%rd_a" } else { "%r_saddr" }, st_v.dtype, "%f_acc")?;
                consumer_ring_view_off.remove(output);
                let (og, op_p) = emit_view_elem_addr(&mut body, out_v, out_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr")?;
                emit_store_elem_f32(&mut body, og, op_p, drain_mode, if og { "%rd_a" } else { "%r_saddr" }, out_v.dtype, "%f_acc")?;
                body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                body.push(format!("bra {l_s};"));
                body.push(format!("{l_se}:"));
                hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                if guarded {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                let out_v = view_by_id[output];
                let out_st = view_storage[output];
                let elems = u32::try_from(out_v.elements()).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("Elementwise elements exceed u32".into())
                })?;
                let drain_mode = match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::Drain(m)) => *m,
                    _ => DrainMode::Store,
                };
                let smem_reads = filter_mutable_views(&view_storage, inputs);
                let smem_writes = filter_mutable_views(&view_storage, std::slice::from_ref(output));
                emit_role_guard_enter(&mut body, role_ctx, guarded, &skip);
                hazards.sync_if_needed(&mut body, role_ctx, &consumer_ring_view_off, &smem_reads, &smem_writes)?;
                emit_role_local_tid(&mut body, span, "%r_i");
                let l_e = format!("L_EW_{op_idx}");
                let l_ee = format!("L_EWE_{op_idx}");
                body.push(format!("{l_e}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {elems};"));
                body.push(format!("@%p_done bra {l_ee};"));
                if let Some(TileOpAttachment::Hook { program_canonical }) = prog.op_attachment(op_idx) {
                    use crate::codegen::abi::{BufferRef, buffer_violation};
                    use crate::codegen::hooks::Extent;
                    use crate::codegen::tma::BufferContract;
                    used_hook = true;
                    let hprog = crate::codegen::hooks::Program::parse(program_canonical).map_err(|e| {
                        ScheduleLowerError::UnsupportedFeature(format!("invalid Hook program: {e}"))
                    })?;
                    if hprog.lanes() != 1
                        || hprog.outputs().len() != 1
                        || hprog.outputs()[0].summed.is_some()
                        || inputs.len() != 1 + hprog.sides().len()
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "Hook attachment expects 1 lane, 1 unsummarized output, and {} side inputs",
                            hprog.sides().len()
                        )));
                    }
                    if scalar_dtype_to_buffer(out_v.dtype) != crate::codegen::hooks::buffer_dtype(hprog.outputs()[0].dtype) {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "Hook output view {output} dtype {:?} mismatches hook output {:?}",
                            out_v.dtype, hprog.outputs()[0].dtype
                        )));
                    }
                    let gshape = tiled_report
                        .global_shapes
                        .get(output)
                        .map_or(out_v.shape.as_slice(), Vec::as_slice);
                    let (groups, global_rows, global_cols) = match *gshape {
                        [n] => (None, 1, n),
                        [m, n] => (None, m, n),
                        [g, m, n] => (Some(g), m, n),
                        [ref leading @ .., m, n] if leading.len() >= 2 => {
                            let mut g = 1u64;
                            for &d in leading {
                                g = g.checked_mul(d).ok_or_else(|| {
                                    ScheduleLowerError::UnsupportedFeature("hook leading group dim overflow".into())
                                })?;
                            }
                            (Some(g), m, n)
                        }
                        _ => return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "hook expects a non-empty tensor, got {gshape:?}",
                        ))),
                    };
                    if [groups.unwrap_or(1), global_rows, global_cols].into_iter().any(|d| d > u64::from(u32::MAX)) {
                        return Err(ScheduleLowerError::UnsupportedFeature("hook coordinates exceed u32".into()));
                    }
                    let domain = BufferContract {
                        dtype: scalar_dtype_to_buffer(out_v.dtype),
                        rank: 2,
                        dims: [global_rows, global_cols, 1, 1, 1],
                    };
                    let side_specs = crate::codegen::hooks::side_specs(
                        &hprog, Extent::of(0, 0), Extent::of(0, 1), DimConstraint::Fixed(groups.unwrap_or(1)),
                    ).ok_or_else(|| ScheduleLowerError::UnsupportedFeature("unrepresentable hook side".into()))?;
                    let mut side_regs = Vec::with_capacity(side_specs.len());
                    for (&sv_id, spec) in inputs[1..].iter().zip(side_specs) {
                        let sv = view_by_id[&sv_id];
                        let sv_shape = tiled_report.global_shapes.get(&sv_id)
                            .map_or(sv.shape.as_slice(), Vec::as_slice);
                        let ViewStorage::Gmem { param_reg_idx, slot_idx, is_output: false } = view_storage[&sv_id]
                        else {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "hook side {sv_id} must be a global input"
                            )));
                        };
                        if !sv.major_to_minor.iter().copied().eq(0..sv_shape.len() as u32) {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "hook side {sv_id} requires row-major storage"
                            )));
                        }
                        let mut dims = [1; 5];
                        dims[..sv_shape.len()].copy_from_slice(sv_shape);
                        let buffer = BufferContract {
                            dtype: scalar_dtype_to_buffer(sv.dtype), rank: sv_shape.len() as u8, dims,
                        };
                        if let Some(e) = buffer_violation(
                            BufferRef::Arg(slot_idx), buffer, spec, &[domain], &[], false,
                        ) {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!("hook side {sv_id}: {e:?}")));
                        }
                        side_regs.push(format!("%rd_buf{param_reg_idx}"));
                    }
                    // Direct TMEM -> GMEM Hook drain (zero SMEM staging): reads `%f_tld*` via
                    // vectorized `tcgen05.ld`, evaluates `hprog` per element, and stores to `out_v`.
                    let primary = inputs[0];
                    let pv = view_by_id[&primary];
                    let pst = view_storage[&primary];
                    if matches!(pst, ViewStorage::Tmem) {
                        if guarded || span.threads != 128 || !span.start.is_multiple_of(128) || pv.dtype != ScalarDType::F32 {
                            return Err(ScheduleLowerError::UnsupportedFeature(
                                "TMEM Hook drain requires 128-thread warpgroup-aligned F32 TMEM input".into(),
                            ));
                        }
                        if pv.shape.len() != 2 || !matches!(pv.shape[0], 64 | 128) {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "TMEM Hook drain requires 2D [64|128, N] TMEM view, got {:?}",
                                pv.shape
                            )));
                        }
                        // Pop the unused scalar loop header (`L_EW_{op_idx}` + `setp`/`bra`).
                        body.truncate(body.len() - 3);
                        let slice = &tmem.slices[&op_idx];
                        let n_cols = pv.shape[1] as u32;
                        let hook_guarded = tiled_report.views_needing_tail_bounds.contains(output);
                        let rank = out_v.shape.len();
                        let rows_lit = global_rows.to_string();
                        let cols_lit = global_cols.to_string();
                        let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
                        let store_tmem_hook = |b: &mut Vec<String>, reg: &str, _: u32| -> Result<(), ScheduleLowerError> {
                            let l_skip = format!("L_TMHK_SKIP_{op_idx}_{}", b.len());
                            b.push(format!("mad.lo.u32 %r_idx, %r_row, {n_cols}, %r_col;"));
                            emit_tmem_hook_coords(
                                b, rank, gshape, tile_map_by_id.get(output).copied(),
                                tiled_ctx.active_loop_trips, hook_guarded, &l_skip,
                            )?;
                            let site = crate::codegen::hooks::emit::Site {
                                lanes: &[reg],
                                row: "%r_lcoord",
                                col: "%r_lrem",
                                group: groups.map(|_| "%r_group"),
                                rows: &rows_lit,
                                cols: &cols_lit,
                                sides: &side_refs,
                                accurate: schedule.precision == PrecisionMode::Accurate,
                            };
                            let outs = crate::codegen::hooks::emit::emit(b, &hprog, &site)
                                .map_err(|e| ScheduleLowerError::Emit(e.to_string()))?;
                            let (og, op) = emit_view_elem_addr(
                                b, out_v, out_st, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            emit_store_elem_f32(
                                b, og, op, drain_mode, if og { "%rd_a" } else { "%r_saddr" }, out_v.dtype, &outs[0],
                            )?;
                            if hook_guarded {
                                b.push(format!("{l_skip}:"));
                            }
                            Ok(())
                        };
                        let (layout_b_delta, layout_f, segments) = product::tmem_drain_layout_segments(
                            tmem.group,
                            pv.shape[0] as u32,
                            n_cols,
                            !slice.gaps.is_empty(),
                        );
                        let vec_len: Option<u32> = if matches!(out_st, ViewStorage::Gmem { .. })
                            && drain_mode == DrainMode::Store
                            && out_v.major_to_minor.iter().copied().eq(0..rank as u32)
                            && tile_map_by_id.contains_key(output)
                        {
                            let cand = match out_v.dtype {
                                ScalarDType::F32 if n_cols.is_multiple_of(4) && global_cols.is_multiple_of(4) => Some(4),
                                ScalarDType::Bf16 | ScalarDType::F16 if n_cols.is_multiple_of(8) && global_cols.is_multiple_of(8) => Some(8),
                                _ => None,
                            };
                            cand.filter(|&vl| {
                                segments
                                    .iter()
                                    .all(|&(_, out_col, seg_w)| out_col.is_multiple_of(vl) && seg_w.is_multiple_of(vl))
                            })
                        } else {
                            None
                        };
                        if let Some(vl) = vec_len
                            && let ViewStorage::Gmem { is_output, slot_idx, .. } = out_st
                        {
                            let starts = if is_output { &mut ret_starts } else { &mut arg_starts };
                            let cur = &mut starts[usize::from(slot_idx)];
                            *cur = (*cur).max(16);
                            let _ = vl;
                        }
                        let preloaded_sides: Vec<(u8, u32)> = vec_len
                            .map(|vl| crate::codegen::hooks::emit::col_vector_sides(&hprog, vl))
                            .unwrap_or_default();
                        let emit_tmem_hook_vec = |b: &mut Vec<String>, regs: &[&str]| -> Result<(), ScheduleLowerError> {
                            let vl = regs.len() as u32;
                            let tag = format!("TMHKV_{op_idx}_{}", b.len());
                            let l_skip = format!("L_{tag}_SKIP");
                            let l_fb = format!("L_{tag}_FB");
                            let l_end = format!("L_{tag}_END");
                            emit_tmem_hook_coords(
                                b, rank, gshape, tile_map_by_id.get(output).copied(),
                                tiled_ctx.active_loop_trips, hook_guarded, &l_skip,
                            )?;
                            let base_site = crate::codegen::hooks::emit::Site {
                                lanes: &[regs[0]],
                                row: "%r_lcoord",
                                col: "%r_lrem",
                                group: groups.map(|_| "%r_group"),
                                rows: &rows_lit,
                                cols: &cols_lit,
                                sides: &side_refs,
                                accurate: schedule.precision == PrecisionMode::Accurate,
                            };
                            for &(side, base_slot) in &preloaded_sides {
                                crate::codegen::hooks::emit::emit_load_col_side_vec(
                                    b,
                                    &hprog,
                                    &base_site,
                                    side,
                                    vl,
                                    base_slot,
                                    &format!("{tag}_S{side}"),
                                );
                            }
                            let mut out_regs = Vec::with_capacity(regs.len());
                            for (e, &reg) in regs.iter().enumerate() {
                                let e_u32 = e as u32;
                                let col_reg = if e == 0 {
                                    "%r_lrem".to_owned()
                                } else {
                                    b.push(format!("add.u32 %r_tmp, %r_lrem, {e_u32};"));
                                    "%r_tmp".to_owned()
                                };
                                let esite = crate::codegen::hooks::emit::Site {
                                    lanes: &[reg],
                                    row: "%r_lcoord",
                                    col: &col_reg,
                                    group: groups.map(|_| "%r_group"),
                                    rows: &rows_lit,
                                    cols: &cols_lit,
                                    sides: &side_refs,
                                    accurate: schedule.precision == PrecisionMode::Accurate,
                                };
                                let outs = crate::codegen::hooks::emit::emit_where_preloaded(
                                    b,
                                    &hprog,
                                    &esite,
                                    |_| true,
                                    &preloaded_sides,
                                    e_u32,
                                )
                                .map_err(|err| ScheduleLowerError::Emit(err.to_string()))?;
                                let dst_r = format!("%f_tld{e}");
                                // Capture hook output into a distinct F32 reg (`%f_tld` is already free for <=e).
                                b.push(format!("mov.f32 {dst_r}, {};", outs[0]));
                                out_regs.push(dst_r);
                            }
                            b.push(format!("mad.lo.u32 %r_idx, %r_row, {n_cols}, %r_col;"));
                            let (_, _) = emit_view_elem_addr(
                                b, out_v, out_st, None, &tiled_ctx, "%r_idx", "%rd_a", "%r_saddr",
                            )?;
                            // Guard 16B alignment on global output address (falls back to scalar if unaligned).
                            b.push("cvt.u32.u64 %r_tmp, %rd_a;".into());
                            b.push("and.b32 %r_tmp, %r_tmp, 15;".into());
                            b.push("setp.ne.u32 %p_tchk, %r_tmp, 0;".into());
                            b.push(format!("@%p_tchk bra {l_fb};"));
                            match out_v.dtype {
                                ScalarDType::F32 => {
                                    b.push(format!(
                                        "st.global.v4.f32 [%rd_a], {{{}, {}, {}, {}}};",
                                        out_regs[0], out_regs[1], out_regs[2], out_regs[3]
                                    ));
                                }
                                ScalarDType::Bf16 | ScalarDType::F16 => {
                                    let cvt = if out_v.dtype == ScalarDType::Bf16 {
                                        "cvt.rn.bf16x2.f32"
                                    } else {
                                        "cvt.rn.f16x2.f32"
                                    };
                                    for p in 0..4usize {
                                        b.push(format!(
                                            "{cvt} %hkw{p}, {}, {};",
                                            out_regs[2 * p + 1],
                                            out_regs[2 * p]
                                        ));
                                    }
                                    b.push("st.global.v4.b32 [%rd_a], {%hkw0, %hkw1, %hkw2, %hkw3};".into());
                                }
                                _ => unreachable!(),
                            }
                            b.push(format!("bra {l_end};"));
                            b.push(format!("{l_fb}:"));
                            let eb = u64::from(scalar_elem_bytes(out_v.dtype));
                            for (e, r) in out_regs.iter().enumerate() {
                                if e > 0 {
                                    b.push(format!("add.u64 %rd_a, %rd_a, {eb};"));
                                }
                                emit_store_from_f32(b, true, "%rd_a", out_v.dtype, r)?;
                            }
                            b.push(format!("{l_end}:"));
                            if hook_guarded {
                                b.push(format!("{l_skip}:"));
                            }
                            Ok(())
                        };
                        let store_quad_hook = |b: &mut Vec<String>, regs: [&str; 4], _: u32| emit_tmem_hook_vec(b, &regs);
                        let store_oct_hook = |b: &mut Vec<String>, regs: [&str; 8], _: u32| emit_tmem_hook_vec(b, &regs);
                        consumer_ring_view_off.remove(output);
                        let hook_tag = format!("TMHK_{op_idx}");
                        let hook_spec = product::TmemDrainSegmentsSpec::new(
                            &hook_tag, (tmem.group, n_cols), role_ctx, active_tmem_turn_reg,
                            (layout_b_delta, layout_f), slice, &segments,
                        );
                        let wait_pos = product::emit_tmem_drain_segments(
                            &mut body,
                            hook_spec,
                            store_tmem_hook,
                            (vec_len == Some(4)).then_some(&store_quad_hook as product::StoreQuadFn<'_>),
                            (vec_len == Some(8)).then_some(&store_oct_hook as product::StoreOctFn<'_>),
                        )?;
                        emit_tmem_drain_completion(
                            &mut body,
                            &td_env,
                            (seg_pos, op_idx),
                            role_ctx,
                            ring_outer_k,
                            (!active_loops.is_empty(), wait_pos, !guarded && matches!(out_st, ViewStorage::Gmem { .. })),
                            (&mut spliced_tmem_empty_arrives, &mut seg_last_tmem_wait),
                        )?;
                        if guarded {
                            body.push(format!("{skip}:"));
                        }
                        continue;
                    }
                    // Compute all mapped coordinates and their bounds before reading any
                    // hook sides. Keep the local flat index for the primary and output.
                    let l_ewn = format!("L_EWN_{op_idx}");
                    let hook_guarded = tiled_report.views_needing_tail_bounds.contains(output);
                    let rank = out_v.shape.len();
                    body.push("mov.u32 %r_lrem, %r_i;".into());
                    if rank == 1 {
                        body.push("mov.u32 %r_row, 0;".into());
                    }
                    let mut group_stride = 1u64;
                    for axis in (0..rank).rev() {
                        let dim = out_v.shape[axis];
                        let is_col = axis + 1 == rank;
                        let is_row = axis + 2 == rank;
                        let (local, wide) = if is_col {
                            ("%r_col", "%rd_gidx")
                        } else if is_row {
                            ("%r_row", "%rd_lcoord")
                        } else {
                            ("%r_tmp", "%rd_group")
                        };
                        body.push(format!("rem.u32 {local}, %r_lrem, {dim};"));
                        if axis != 0 {
                            body.push(format!("div.u32 %r_lrem, %r_lrem, {dim};"));
                        }
                        if let Some(&tm) = tile_map_by_id.get(output) {
                            body.push(format!("cvt.u64.u32 {wide}, {local};"));
                            emit_tile_axis_terms(&mut body, tm, axis, wide, tiled_ctx.active_loop_trips)?;
                            if hook_guarded {
                                body.push(format!("setp.ge.u64 %p_tchk, {wide}, {};", gshape[axis]));
                                body.push(format!("@%p_tchk bra {l_ewn};"));
                            }
                            body.push(format!("cvt.u32.u64 {local}, {wide};"));
                        }
                        if !is_col && !is_row {
                            if axis + 3 == rank {
                                body.push("mov.u32 %r_group, %r_tmp;".into());
                            } else {
                                body.push(format!("mad.lo.u32 %r_group, %r_tmp, {group_stride}, %r_group;"));
                            }
                            group_stride = group_stride.saturating_mul(gshape[axis]);
                        }
                    }
                    let rows_lit = global_rows.to_string();
                    let cols_lit = global_cols.to_string();
                    let pring = consumer_ring_view_off.get(&primary).copied();
                    let (pg, pp) = emit_view_elem_addr(
                        &mut body, pv, pst, pring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                    )?;
                    emit_load_elem_f32(&mut body, pg, pp, if pg { "%rd_a" } else { "%r_saddr" }, pv.dtype, "%f_a")?;
                    let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
                    let site = crate::codegen::hooks::emit::Site {
                        lanes: &["%f_a"],
                        row: "%r_row",
                        col: "%r_col",
                        group: groups.map(|_| "%r_group"),
                        rows: &rows_lit,
                        cols: &cols_lit,
                        sides: &side_refs,
                        accurate: schedule.precision == PrecisionMode::Accurate,
                    };
                    let outs = crate::codegen::hooks::emit::emit(&mut body, &hprog, &site)
                        .map_err(|e| ScheduleLowerError::Emit(e.to_string()))?;
                    consumer_ring_view_off.remove(output);
                    let (og, op) = emit_view_elem_addr(
                        &mut body, out_v, out_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(&mut body, og, op, drain_mode, if og { "%rd_a" } else { "%r_saddr" }, out_v.dtype, &outs[0])?;
                    if hook_guarded {
                        body.push(format!("{l_ewn}:"));
                    }
                } else if matches!(prog.op_attachment(op_idx), Some(TileOpAttachment::ZeroMaskedRows)) {
                    let data_id = inputs[0];
                    let mask_id = inputs[1];
                    let dv = view_by_id[&data_id];
                    let mv = view_by_id[&mask_id];
                    let dst = view_storage[&data_id];
                    let mst = view_storage[&mask_id];
                    if out_v.dtype == ScalarDType::F4E2M1 {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "ZeroMaskedRows does not support sub-byte F4E2M1".into(),
                        ));
                    }
                    let eb = scalar_elem_bytes(out_v.dtype);
                    let (ptx_ty, val_reg, zero_inst) = match eb {
                        1 => ("u8", "%r_k", "mov.u32 %r_k, 0;"),
                        2 => ("b16", "%h_tmp", "mov.b16 %h_tmp, 0;"),
                        4 => ("u32", "%r_k", "mov.u32 %r_k, 0;"),
                        8 => {
                            used_zmr_u64 = true;
                            ("u64", "%rd_zmr", "mov.u64 %rd_zmr, 0;")
                        }
                        _ => {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "ZeroMaskedRows unsupported element width {eb} for {:?}",
                                out_v.dtype
                            )));
                        }
                    };
                    let cols = u32::try_from(dv.shape[1]).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("ZeroMaskedRows cols exceed u32".into())
                    })?;
                    // Capture active ring-slot override BEFORE removing `output` so a ring-bound
                    // view writing into ordinary SMEM copies live rows instead of skipping them.
                    let src_ring = consumer_ring_view_off.get(&data_id).copied();
                    let mask_ring = consumer_ring_view_off.get(&mask_id).copied();
                    let same_phys = data_id == *output && src_ring.is_none();
                    body.push(format!("div.u32 %r_row, %r_i, {cols};"));
                    let (mg, mp) = emit_view_elem_addr(
                        &mut body, mv, mst, mask_ring, &tiled_ctx, "%r_row", "%rd_a", "%r_saddr",
                    )?;
                    let mspace = if mg { "global" } else { "shared" };
                    let maddr = if mg { "%rd_a" } else { "%r_saddr" };
                    if mp {
                        body.push("mov.u32 %r_tmp, 0;".into());
                        body.push(format!("@%p_inb ld.{mspace}.u32 %r_tmp, [{maddr}];"));
                    } else {
                        body.push(format!("ld.{mspace}.u32 %r_tmp, [{maddr}];"));
                    }
                    body.push("setp.ne.u32 %p_tchk, %r_tmp, 0;".into());
                    let l_zskip = format!("L_ZMR_S_{op_idx}");
                    let l_zdone = format!("L_ZMR_D_{op_idx}");
                    consumer_ring_view_off.remove(output);
                    if same_phys {
                        body.push(format!("@%p_tchk bra {l_zdone};"));
                        body.push(zero_inst.into());
                    } else {
                        body.push(zero_inst.into());
                        body.push(format!("@!%p_tchk bra {l_zskip};"));
                        let (dg, dp) = emit_view_elem_addr(
                            &mut body, dv, dst, src_ring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                        )?;
                        let dspace = if dg { "global" } else { "shared" };
                        let daddr = if dg { "%rd_a" } else { "%r_saddr" };
                        let pfx = if dp { "@%p_inb " } else { "" };
                        body.push(format!("{pfx}ld.{dspace}.{ptx_ty} {val_reg}, [{daddr}];"));
                        body.push(format!("{l_zskip}:"));
                    }
                    let (og, op) = emit_view_elem_addr(
                        &mut body, out_v, out_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                    )?;
                    let ospace = if og { "global" } else { "shared" };
                    let oaddr = if og { "%rd_a" } else { "%r_saddr" };
                    let pfx = if op { "@%p_inb " } else { "" };
                    body.push(format!("{pfx}st.{ospace}.{ptx_ty} [{oaddr}], {val_reg};"));
                    if same_phys {
                        body.push(format!("{l_zdone}:"));
                    }
                } else if matches!(op_att, Some(TileOpAttachment::RaggedGroupedGemm { .. })) {
                    return Err(ScheduleLowerError::UnsupportedFeature(
                        "RaggedGroupedGemm is not yet lowered via cute/schedule NVIDIA PTX".into(),
                    ));
                } else {
                    let bin_op = match prog.op_attachment(op_idx) {
                        Some(TileOpAttachment::ElementwiseOp(op)) => Some(*op),
                        _ => None,
                    };
                    if let Some(op) = bin_op {
                        for (idx, inp) in inputs.iter().enumerate() {
                            let iv = view_by_id[inp];
                            let ist = view_storage[inp];
                            let iring = consumer_ring_view_off.get(inp).copied();
                            let (ig, ip) = emit_view_elem_addr(
                                &mut body, iv, ist, iring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(
                                &mut body,
                                ig,
                                ip,
                                if ig { "%rd_a" } else { "%r_saddr" },
                                iv.dtype,
                                if idx == 0 { "%f_acc" } else { "%f_a" },
                            )?;
                        }
                        let ptx_op = match op {
                            rime_schedule::tile_graph::ElementwiseBinOp::Add => "add.f32",
                            rime_schedule::tile_graph::ElementwiseBinOp::Sub => "sub.f32",
                            rime_schedule::tile_graph::ElementwiseBinOp::Mul => "mul.f32",
                        };
                        body.push(format!("{ptx_op} %f_acc, %f_acc, %f_a;"));
                    } else {
                        body.push("mov.f32 %f_acc, 0f00000000;".into());
                        for inp in inputs {
                            let iv = view_by_id[inp];
                            let ist = view_storage[inp];
                            let iring = consumer_ring_view_off.get(inp).copied();
                            let (ig, ip) = emit_view_elem_addr(
                                &mut body, iv, ist, iring, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                            )?;
                            emit_load_elem_f32(&mut body, ig, ip, if ig { "%rd_a" } else { "%r_saddr" }, iv.dtype, "%f_a")?;
                            body.push("add.f32 %f_acc, %f_acc, %f_a;".into());
                        }
                    }
                    consumer_ring_view_off.remove(output);
                    let (og, op) = emit_view_elem_addr(
                        &mut body, out_v, out_st, None, &tiled_ctx, "%r_i", "%rd_a", "%r_saddr",
                    )?;
                    emit_store_elem_f32(&mut body, og, op, drain_mode, if og { "%rd_a" } else { "%r_saddr" }, out_v.dtype, "%f_acc")?;
                }
                body.push(format!("add.u32 %r_i, %r_i, {};", span.threads));
                body.push(format!("bra {l_e};"));
                body.push(format!("{l_ee}:"));
                hazards.record(&mut body, &view_storage, role, &smem_reads, &smem_writes);
                if guarded {
                    body.push(format!("{skip}:"));
                }
            }
            ScheduleOp::RematBarrier { .. } => {
                emit_bar_sync(&mut body, 0);
                hazards.clear_all();
            }
            ScheduleOp::LoopStart {
                trip_count_hint, ..
            } => {
                let trips = *trip_count_hint;
                if let Some(prod_ops) = products.pre_zero_loops.get(&op_idx) {
                    for &p_op in prod_ops {
                        if seg_role.is_none_or(|sr| sr == schedule.ops[p_op].role())
                            && let Some(prod) = products.by_op.get(&p_op)
                        {
                            prod.emit_pre_loop_zero(&mut body, role_of(schedule.ops[p_op].role()));
                        }
                    }
                }
                if tmem_rings.is_empty()
                    && let Some(prod_ops) = products.pre_loop_tmem_sync.get(&op_idx)
                {
                    for &p_op in prod_ops {
                        if seg_role.is_none_or(|sr| sr == schedule.ops[p_op].role())
                            && let Some(prod) = products.by_op.get(&p_op)
                        {
                            let p_ctx = role_of(schedule.ops[p_op].role());
                            let p_g = !in_disjoint_role && p_ctx.is_partial();
                            let p_skip = format!("L_PRETMEM_SKIP_{op_idx}_{p_op}");
                            emit_role_guard_enter(&mut body, p_ctx, p_g, &p_skip);
                            product::emit_tmem_role_sync(&mut body, prod.cta_group, p_ctx)?;
                            if p_g {
                                body.push(format!("{p_skip}:"));
                            }
                        }
                    }
                }
                let async_kind = in_disjoint_role
                    .then(|| pure_async_role_loops.get(&(op_idx, role)).copied())
                    .flatten();
                let already_warp0_guarded = active_loops
                    .iter()
                    .any(|l| l.3 == Some(AsyncLoopKind::TmaProducer));
                let already_mma_guarded = active_loops
                    .iter()
                    .any(|l| l.3 == Some(AsyncLoopKind::TcgenConsumer));
                let emit_async_entry = |body: &mut Vec<String>, id: usize, with_tcgen_fence: bool| {
                    if async_kind == Some(AsyncLoopKind::TmaProducer) && !already_warp0_guarded {
                        body.push(format!("setp.ge.u32 %p_done, %r_tid, {};", span.start + 32));
                        body.push(format!("@%p_done bra L_LPE_{id};"));
                        body.push("elect.sync _|%p_done, 0xffffffff;".into());
                        body.push(format!("@!%p_done bra L_LPE_{id};"));
                    } else if async_kind == Some(AsyncLoopKind::TcgenConsumer) && !already_mma_guarded {
                        body.push(format!("@!%p_mma bra L_LPE_{id};"));
                        if with_tcgen_fence {
                            body.push("tcgen05.fence::after_thread_sync;".into());
                        }
                    }
                };
                if let Some((_, tiles_m, tiles_n, group_x, unit_ctas, k_tiles)) =
                    persistent_loop.filter(|p| p.0 == op_idx)
                {
                    let depth = active_loops.len();
                    let id = loop_counter;
                    loop_counter += 1;
                    max_loop_depth = max_loop_depth.max(depth + 1);
                    emit_async_entry(&mut body, id, true);
                    let cx_unit = schedule.cluster[0].max(1);
                    let cy_unit = schedule.cluster[1].max(1);
                    let x_stride = if cy_unit > 1 { cx_unit } else { unit_ctas };
                    let resident_workers = schedule.grid[0] / x_stride;
                    let total_tiles = u64::from(tiles_m).saturating_mul(u64::from(tiles_n));
                    let total_tiles_u32 = u32::try_from(total_tiles).map_err(|_| {
                        ScheduleLowerError::UnsupportedFeature("PersistentTileLoop total_tiles exceeds u32".into())
                    })?;
                    // Compute worker ID, cluster peer rank, and this worker's exact total K-steps.
                    body.push("mov.u32 %r_tmp, %ctaid.x;".into());
                    if x_stride == 1 {
                        body.push("mov.u32 %r_pwid, %r_tmp;".into());
                        body.push("mov.u32 %r_ppeer, 0;".into());
                    } else if x_stride.is_power_of_two() {
                        body.push(format!("shr.u32 %r_pwid, %r_tmp, {};", x_stride.trailing_zeros()));
                        body.push(format!("and.b32 %r_ppeer, %r_tmp, {};", x_stride - 1));
                    } else {
                        body.push(format!("div.u32 %r_pwid, %r_tmp, {x_stride};"));
                        body.push(format!("rem.u32 %r_ppeer, %r_tmp, {x_stride};"));
                    }
                    let l_pzero = format!("L_PZ_{id}");
                    body.push("mov.u32 %r_psteps, 0;".into());
                    body.push("mov.u32 %r_pwaves, 0;".into());
                    body.push(format!("setp.ge.u32 %p_done, %r_pwid, {total_tiles_u32};"));
                    body.push(format!("@%p_done bra {l_pzero};"));
                    body.push(format!("sub.u32 %r_tmp, {}, %r_pwid;", total_tiles_u32 - 1));
                    body.push(format!("div.u32 %r_tmp, %r_tmp, {resident_workers};"));
                    body.push("add.u32 %r_tmp, %r_tmp, 1;".into());
                    body.push("mov.u32 %r_pwaves, %r_tmp;".into());
                    body.push(format!("mul.lo.u32 %r_psteps, %r_tmp, {k_tiles};"));
                    body.push(format!("{l_pzero}:"));
                    body.push(format!("mov.u64 %rd_lp{depth}, 0;"));
                    body.push(format!("L_LP_{id}:"));
                    body.push(format!("cvt.u32.u64 %r_tmp, %rd_lp{depth};"));
                    body.push(format!("mad.lo.u32 %r_tmp, %r_tmp, {resident_workers}, %r_pwid;"));
                    body.push(format!("setp.ge.u32 %p_done, %r_tmp, {total_tiles_u32};"));
                    body.push(format!("@%p_done bra L_LPE_{id};"));
                    // Exact 2D L2-swizzled panel bijection `linear -> (tile_m, tile_n)`.
                    // Pure `TcgenConsumer` MMA loops never touch GMEM/TMA coordinates (`%r_bx/%r_by`).
                    if async_kind != Some(AsyncLoopKind::TcgenConsumer) {
                        let grp = group_x.max(1);
                        if tiles_m > 1 && tiles_n > 1 && grp > 1 && grp < tiles_m {
                            emit_swizzle_panel_coords_u32(&mut body, "%r_tmp", tiles_m, tiles_n, grp);
                        } else if tiles_m == 1 {
                            body.push("mov.u32 %r_bx, 0;".into());
                            body.push("mov.u32 %r_by, %r_tmp;".into());
                        } else if tiles_n > 1 {
                            if tiles_m.is_power_of_two() {
                                body.push(format!("shr.u32 %r_by, %r_tmp, {};", tiles_m.trailing_zeros()));
                                body.push(format!("and.b32 %r_bx, %r_tmp, {};", tiles_m - 1));
                            } else {
                                body.push(format!("div.u32 %r_by, %r_tmp, {tiles_m};"));
                                body.push(format!("rem.u32 %r_bx, %r_tmp, {tiles_m};"));
                            }
                        } else {
                            body.push("mov.u32 %r_bx, %r_tmp;".into());
                            body.push("mov.u32 %r_by, 0;".into());
                        }
                        if x_stride > 1 {
                            body.push(format!("mad.lo.u32 %r_bx, %r_bx, {x_stride}, %r_ppeer;"));
                        }
                        if cy_unit > 1 {
                            body.push("mov.u32 %r_tmp, %ctaid.y;".into());
                            body.push(format!("mad.lo.u32 %r_by, %r_by, {cy_unit}, %r_tmp;"));
                        }
                        body.push("mov.u32 %r_bz, 0;".into());
                    }
                    active_loops.push((id, depth as u32, trips, async_kind));
                    active_loop_trips.push(trips);
                    continue;
                }
                if let Some(acp) = auto_cp_loops.get(&op_idx) {
                    if !hazards.is_empty() {
                        emit_bar_sync(&mut body, 0);
                        hazards.clear_all();
                    }
                    let depth = active_loops.len();
                    let id = loop_counter;
                    loop_counter += 1;
                    max_loop_depth = max_loop_depth.max(depth + 1);
                    active_loops.push((id, depth as u32, acp.trips, None));
                    active_loop_trips.push(acp.trips);
                    let loop_tiled_ctx = TiledAddrCtx {
                        tile_maps: &tile_map_by_id,
                        tail_views: &tiled_report.views_needing_tail_bounds,
                        active_loop_trips: &active_loop_trips,
                    };
                    // Prologue: prefetch K-step 0 into stage 0 before entering the loop.
                    body.push(format!("mov.u64 %rd_lp{depth}, 0;"));
                    for c in &acp.copies {
                        emit_role_local_tid(&mut body, span, "%r_i");
                        emit_cp_async_mapped_matrix_copy(
                            &mut body,
                            &format!("ACP0_{id}_{}", c.op_idx),
                            span.threads,
                            (view_by_id[&c.src], view_storage[&c.src], 0),
                            (
                                view_by_id[&c.dst],
                                view_storage[&c.dst],
                                Some(tma_ring::RingBinding::static_only(acp.base_off + c.stage_off)),
                                0,
                            ),
                            c.bytes,
                            &loop_tiled_ctx,
                        )?;
                    }
                    emit_cp_async_commit(&mut body);
                    body.push(format!("L_LP_{id}:"));
                    body.push(format!("setp.ge.u64 %p_done, %rd_lp{depth}, {};", acp.trips));
                    body.push(format!("@%p_done bra L_LPE_{id};"));
                    // Software-pipelined lookahead: issue K-step `lp + 1` into `stage[(lp + 1) & 1]`
                    // while keeping `wait_group 1` so `stage[lp & 1]` arrives with step `lp + 1` in flight.
                    body.push(format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"));
                    body.push(format!("setp.ge.u64 %p_rskip, %rd_lp{depth}, {};", acp.trips));
                    body.push(format!("@%p_rskip bra L_ACP_LAST_{id};"));
                    for c in &acp.copies {
                        emit_role_local_tid(&mut body, span, "%r_i");
                        let dyn_bind = tma_ring::RingBinding {
                            ring: acp.synth_ring_id,
                            slot: 0,
                            static_off: acp.base_off + c.stage_off,
                            dyn_cycle: Some((depth as u8, 2, acp.stage_stride, 0, None)),
                        };
                        emit_cp_async_mapped_matrix_copy(
                            &mut body,
                            &format!("ACPN_{id}_{}", c.op_idx),
                            span.threads,
                            (view_by_id[&c.src], view_storage[&c.src], 0),
                            (view_by_id[&c.dst], view_storage[&c.dst], Some(dyn_bind), 0),
                            c.bytes,
                            &loop_tiled_ctx,
                        )?;
                    }
                    emit_cp_async_commit(&mut body);
                    emit_cp_async_wait(&mut body, 1);
                    body.push(format!("bra L_ACP_RDY_{id};"));
                    body.push(format!("L_ACP_LAST_{id}:"));
                    emit_cp_async_wait(&mut body, 0);
                    body.push(format!("L_ACP_RDY_{id}:"));
                    body.push(format!("sub.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"));
                    if supports_mbarrier_parity(target) {
                        emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                            .map_err(ScheduleLowerError::UnsupportedFeature)?;
                    }
                    emit_bar_sync(&mut body, 0);
                    hazards.clear_all();
                    for c in &acp.copies {
                        consumer_ring_view_off.insert(
                            c.dst,
                            tma_ring::RingBinding {
                                ring: acp.synth_ring_id,
                                slot: 0,
                                static_off: acp.base_off + c.stage_off,
                                dyn_cycle: Some((depth as u8, 2, acp.stage_stride, 0, None)),
                            },
                        );
                    }
                    continue;
                }
                if !hazards.is_empty() || (trips > 1 && async_kind.is_none()) {
                    if in_disjoint_role {
                        emit_role_sync(&mut body, role_ctx)?;
                        hazards.clear_role(role);
                    } else {
                        emit_bar_sync(&mut body, 0);
                        hazards.clear_all();
                    }
                }
                let depth = active_loops.len();
                let id = loop_counter;
                loop_counter += 1;
                max_loop_depth = max_loop_depth.max(depth + 1);
                emit_async_entry(&mut body, id, false);
                body.push(format!("mov.u64 %rd_lp{depth}, 0;"));
                body.push(format!("L_LP_{id}:"));
                body.push(format!("setp.ge.u64 %p_done, %rd_lp{depth}, {trips};"));
                body.push(format!("@%p_done bra L_LPE_{id};"));
                active_loops.push((id, depth as u32, trips, async_kind));
                active_loop_trips.push(trips);
            }
            ScheduleOp::LoopEnd { .. } => {
                if let Some((id, depth, trips, async_kind)) = active_loops.pop() {
                    active_loop_trips.pop();
                    for (cp_role, q) in std::mem::take(&mut unawaited_cp_commits) {
                        if !q.is_empty() {
                            let cp_ctx = role_of(cp_role);
                            let cp_g = !in_disjoint_role && cp_ctx.is_partial();
                            let cp_s = format!("L_LPCP_{op_idx}_{cp_role}");
                            emit_role_guard_enter(&mut body, cp_ctx, cp_g, &cp_s);
                            emit_cp_async_wait(&mut body, 0);
                            if supports_mbarrier_parity(target) {
                                emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                                    .map_err(ScheduleLowerError::UnsupportedFeature)?;
                            }
                            if cp_g {
                                body.push(format!("{cp_s}:"));
                            }
                        }
                    }
                    let cur_loop_depth = active_loops.len() + 1;
                    let skip_tmem_ep_sync = in_disjoint_role
                        && hazards.is_empty()
                        && !tmem_rings.is_empty()
                        && pending_tmem_tma_exit_drains.iter().any(|&(ctx, d, _)| {
                            ctx.id == role && d == cur_loop_depth
                        });
                    if async_kind.is_some() || skip_tmem_ep_sync {
                        hazards.clear_role(role);
                    } else if !hazards.is_empty() || trips > 1 {
                        if in_disjoint_role {
                            emit_role_sync(&mut body, role_ctx)?;
                            hazards.clear_role(role);
                        } else {
                            emit_bar_sync(&mut body, 0);
                            hazards.clear_all();
                        }
                    }
                    if let Some(advs) = tracked_loop_advances.get(&(op_idx, seg_role)) {
                        for &(ci, st) in advs {
                            body.push(format!("add.u32 %r_rs{ci}, %r_rs{ci}, 1;"));
                            body.push(format!("setp.eq.u32 %p_rskip, %r_rs{ci}, {st};"));
                            body.push(format!("@%p_rskip mov.u32 %r_rs{ci}, 0;"));
                            body.push(format!("@%p_rskip xor.b32 %r_rp{ci}, %r_rp{ci}, 1;"));
                        }
                    }
                    body.push(format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"));
                    body.push(format!("bra L_LP_{id};"));
                    body.push(format!("L_LPE_{id}:"));
                    let mut rem_reg_drains = Vec::new();
                    for (drain_ctx, drain_depth, drain_op) in pending_reg_tma_exit_drains.drain(..) {
                        if drain_depth == cur_loop_depth {
                            let d_guarded = !in_disjoint_role && drain_ctx.is_partial();
                            let d_skip = format!("L_RTMAD_SKIP_{drain_op}_{id}");
                            emit_role_guard_enter(&mut body, drain_ctx, d_guarded, &d_skip);
                            tma_ring::emit_wgmma_reg_tma_exit_drain(
                                &mut body,
                                drain_ctx,
                                &format!("{drain_op}_{id}"),
                            );
                            if d_guarded {
                                body.push(format!("{d_skip}:"));
                            }
                        } else {
                            rem_reg_drains.push((drain_ctx, drain_depth, drain_op));
                        }
                    }
                    pending_reg_tma_exit_drains = rem_reg_drains;
                    let mut rem_tmem_drains = Vec::new();
                    for (drain_ctx, drain_depth, drain_op) in pending_tmem_tma_exit_drains.drain(..) {
                        if drain_depth == cur_loop_depth {
                            let d_guarded = !in_disjoint_role && drain_ctx.is_partial();
                            let d_skip = format!("L_TTMAD_SKIP_{drain_op}_{id}");
                            emit_role_guard_enter(&mut body, drain_ctx, d_guarded, &d_skip);
                            tma_ring::emit_tmem_tma_exit_drain(
                                &mut body,
                                drain_ctx,
                                &format!("{drain_op}_{id}"),
                            )?;
                            if d_guarded {
                                body.push(format!("{d_skip}:"));
                            }
                        } else {
                            rem_tmem_drains.push((drain_ctx, drain_depth, drain_op));
                        }
                    }
                    pending_tmem_tma_exit_drains = rem_tmem_drains;
                    if pending_wgmma_ring_pipe
                        .as_ref()
                        .is_some_and(|p| p.loop_depth == active_loops.len() + 1)
                    {
                        let p = pending_wgmma_ring_pipe.take().unwrap();
                        // CUTLASS sm90 ping-pong: signal any immediate post-loop MMA-order barrier
                        // BEFORE draining the final WGMMA group (`wait_group 0`), so the peer WG
                        // starts issuing WGMMA while our final K-step finishes in hardware.
                        if let Some(&next_idx) = op_indices.get(seg_pos + 1)
                            && let ScheduleOp::BarrierArrive { barrier: obar, scope: oscp, slot: oslot, tx_bytes: 0, role: orole, .. } = schedule.ops[next_idx]
                            && orole == role
                            && tma_ring::ring_for_barrier(schedule, obar).is_none()
                            && !tmem_rings.values().any(|tr| tr.full_barrier == obar || tr.empty_barrier == obar)
                        {
                            let ord_skip = format!("L_WGP_ORD_{next_idx}_{id}");
                            emit_role_sync(&mut body, role_ctx)?;
                            body.push(format!("setp.eq.u32 %p_r0, %r_tid, {};", span.start));
                            body.push(format!("@!%p_r0 bra {ord_skip};"));
                            emit_mbar_slot_addr(&mut body, barrier_offsets[&obar], oslot, None);
                            emit_local_mbar_arrive(&mut body, oscp, cluster_ctas)?;
                            body.push(format!("{ord_skip}:"));
                            spliced_tmem_empty_arrives.insert(next_idx);
                        }
                        let wgp_end = format!("L_WGP_END_{op_idx}_{id}");
                        product::emit_wgmma_wait_flush(&mut body, 0, !p.is_tma_ring)?;
                        emit_wgmma_prev_empty_arrive(&mut body, &p, role_ctx, &wgp_end)?;
                        body.push(format!("{wgp_end}:"));
                    }
                    if let Some(dsts) = auto_cp_end_dsts.get(&op_idx) {
                        for vid in dsts {
                            consumer_ring_view_off.remove(vid);
                        }
                    }
                    if let Some(&fl) = fused_by_end.get(&op_idx)
                        && seg_role.is_none_or(|sr| sr == schedule.ops[fl.product_op].role())
                        && let Some(prod) = products.by_op.get(&fl.product_op)
                    {
                        let prod_ctx = role_of(schedule.ops[fl.product_op].role());
                        let prod_guarded = !in_disjoint_role && prod_ctx.is_partial();
                        let prod_skip = format!("L_FUSED_SKIP_{op_idx}_{id}");
                        emit_role_guard_enter(&mut body, prod_ctx, prod_guarded, &prod_skip);
                        // Flush any loop-carried deferred `tcgen05` / `wgmma` product right at the
                        // loop exit label BEFORE `emit_fused_drain` reads TMEM/accumulator state
                        // (covering both SMEM-state and direct-copy fused drains).
                        let mut flushed_fl_roles: BTreeSet<u32> = BTreeSet::new();
                        for (fi, p) in pending_tcgen_waits.drain(..).enumerate() {
                            if !flushed_fl_roles.insert(p.role_ctx.id) {
                                continue;
                            }
                            product::emit_tcgen_wait_flush(
                                &mut body,
                                p.cta_group,
                                p.role_ctx,
                                &format!("FL_{op_idx}_{fi}"),
                                true,
                            )?;
                        }
                        if !pending_wgmma_fifo.is_empty() {
                            pending_wgmma_fifo.clear();
                            product::emit_wgmma_wait_flush(&mut body, 0, true)?;
                        }
                        // Direct GMEM fused drains (`fl.direct_copy_op == Some(c_idx)`) run at
                        // `c_idx` so intervening order barriers (e.g. Hopper Ping-Pong MMA order)
                        // unblock the next warpgroup before this warpgroup drains to GMEM.
                        if fl.direct_copy_op.is_none() {
                            let dst_id = fl.drain_dst_view;
                            let dst_v = view_by_id[&dst_id];
                            let dst_st = view_storage[&dst_id];
                            let dst_mapped = tile_map_by_id.contains_key(&dst_id);
                            let post_tiled_ctx = TiledAddrCtx {
                                tile_maps: &tile_map_by_id,
                                tail_views: &tiled_report.views_needing_tail_bounds,
                                active_loop_trips: &active_loop_trips,
                            };
                            emit_fused_product_drain_common(
                                &mut body,
                                (prod, fl.product_op, prod_ctx),
                                (dst_v, dst_st, dst_id, dst_mapped),
                                (DrainMode::Store, None, rbs_shared_stage_off, target),
                                &post_tiled_ctx,
                                (&mut arg_starts, &mut ret_starts),
                                None,
                            )?;
                            let smem_writes = filter_mutable_views(&view_storage, &[fl.state_view]);
                            hazards.record(&mut body, &view_storage, prod_ctx.id, &[], &smem_writes);
                        }
                        if prod_guarded {
                            body.push(format!("{prod_skip}:"));
                        }
                    }
                }
            }
            ScheduleOp::MaskedStart { .. } | ScheduleOp::MaskedEnd { .. } => unreachable!(),
        }
        }
        let mut flushed_seg_roles: BTreeSet<u32> = BTreeSet::new();
        for (fi, p) in pending_tcgen_waits.drain(..).enumerate() {
            if !flushed_seg_roles.insert(p.role_ctx.id) {
                continue;
            }
            let p_guarded = !in_disjoint_role && p.role_ctx.is_partial();
            let p_skip = format!("L_SEGTC_SKIP_{seg_idx}_{fi}");
            emit_role_guard_enter(&mut body, p.role_ctx, p_guarded, &p_skip);
            product::emit_tcgen_wait_flush(&mut body, p.cta_group, p.role_ctx, &format!("{}_{fi}", p.tag), true)?;
            if p_guarded {
                body.push(format!("{p_skip}:"));
            }
        }
        if !pending_wgmma_fifo.is_empty() {
            pending_wgmma_fifo.clear();
            product::emit_wgmma_wait_flush(&mut body, 0, true)?;
        }
        for (cp_role, _) in std::mem::take(&mut pending_unringed_cp) {
            let cp_ctx = role_of(cp_role);
            let cp_g = !in_disjoint_role && cp_ctx.is_partial();
            flush_unringed_cp_async(
                &mut body,
                cp_ctx,
                cp_g,
                target,
                &format!("L_SEGUCP_{seg_idx}_{cp_role}"),
            )?;
        }
        for (cp_role, q) in std::mem::take(&mut unawaited_cp_commits) {
            if !q.is_empty() {
                let cp_ctx = role_of(cp_role);
                let cp_g = !in_disjoint_role && cp_ctx.is_partial();
                let cp_s = format!("L_SEGCP_{seg_idx}_{cp_role}");
                emit_role_guard_enter(&mut body, cp_ctx, cp_g, &cp_s);
                emit_cp_async_wait(&mut body, 0);
                if supports_mbarrier_parity(target) {
                    emit_proxy_fence(&mut body, MemorySpace::Smem, Scope::Cta)
                        .map_err(ScheduleLowerError::UnsupportedFeature)?;
                }
                if cp_g {
                    body.push(format!("{cp_s}:"));
                }
            }
        }
        if let Some(rid) = seg_role {
            // Keep disjoint `setmaxnreg.{dec,inc}` terminal paths (never rejoin at a shared
            // cleanup label, which triggers ptxas C7507): synchronize via non-aligned CTA
            // barrier 15 before warp 0 deallocates TMEM on its own role path.
            // When the segment ends with a peeled TMEM -> GMEM drain, splice the release
            // immediately after the final `tcgen05.wait::ld` and before the final global stores
            // (`OverlapRule::ReleaseBeforeStore`).
            if tmem.columns != 0 && !has_in_role_tmem_dealloc {
                let dealloc_bar = tmem_dealloc_bar.ok_or_else(|| {
                    ScheduleLowerError::UnsupportedFeature("missing TMEM exit cleanup barrier id".into())
                })?;
                let mut rel = Vec::new();
                rel.push("tcgen05.fence::before_thread_sync;".into());
                rel.push(format!("barrier.sync {dealloc_bar}, {total_threads};"));
                rel.push("tcgen05.fence::after_thread_sync;".into());
                if tmem.group == 2 || cluster_ctas > 1 {
                    emit_cluster_barrier(&mut rel);
                }
                emit_tmem_exit_splice(
                    &mut body,
                    &mut rel,
                    seg_last_tmem_wait,
                    role_of(rid).span.start == 0,
                    tmem.group,
                    tmem.columns,
                    &format!("L_TMEM_FREED_{rid}"),
                );
            } else if cluster_ctas > 1 {
                // Converge the cluster before any CTA exits so peer remote `mapa` arrivals
                // (e.g. terminal Hopper `WgmmaRingPipe` empty-barrier releases) never target an
                // already-exited CTA's distributed SMEM.
                emit_cluster_barrier(&mut body);
            }
            if uses_pdl {
                body.push("griddepcontrol.launch_dependents;".into());
            }
            body.push("ret;".into());
        } else {
            final_tmem_wait_pos = seg_last_tmem_wait;
        }
    }
    if !emits_setmaxnreg {
        if tmem.columns != 0 {
            let mut rel = Vec::new();
            emit_tmem_sync_barrier(&mut rel, tmem.group);
            if cluster_ctas > 1 && tmem.group != 2 {
                emit_cluster_barrier(&mut rel);
            }
            emit_tmem_exit_splice(
                &mut body,
                &mut rel,
                final_tmem_wait_pos,
                true,
                tmem.group,
                tmem.columns,
                "L_TMEM_FREED",
            );
        } else if cluster_ctas > 1 {
            emit_cluster_barrier(&mut body);
        }
        // Every thread's work is done: the dependents may launch.
        if uses_pdl {
            body.push("griddepcontrol.launch_dependents;".into());
        }
        body.push("ret;".into());
    }

    // 4. Build exact register declarations & certified `PtxKernel` / `PtxModule`.
    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            if used_softmax {
                &["%p_r0", "%p_r1", "%p_wait", "%p_done", "%p_kdone", "%p_inb", "%p_tchk", "%p_first", "%p_vld", "%p_qok"]
            } else {
                &["%p_r0", "%p_r1", "%p_wait", "%p_done", "%p_kdone", "%p_inb", "%p_tchk", "%p_first", "%p_vld"]
            },
        ),
        PtxRegDecl::named(
            PtxType::U32,
            if used_softmax {
                &[
                    "%r_tid", "%r_smem", "%r_bar", "%r_saddr", "%r_i", "%r_off", "%r_tmp", "%r_row",
                    "%r_col", "%r_k", "%r_idx", "%r_lrem", "%r_lcoord", "%r_pidx", "%r_bx", "%r_by",
                    "%r_bz", "%r_qseg",
                ]
            } else {
                &[
                    "%r_tid", "%r_smem", "%r_bar", "%r_saddr", "%r_i", "%r_off", "%r_tmp", "%r_row",
                    "%r_col", "%r_k", "%r_idx", "%r_lrem", "%r_lcoord", "%r_pidx", "%r_bx", "%r_by",
                    "%r_bz",
                ]
            },
        ),
        PtxRegDecl::named(
            PtxType::U64,
            if used_softmax {
                &["%rd_smem", "%rd_off", "%rd_a", "%rd_gidx", "%rd_lcoord", "%rd_tmp", "%rd_qpos"]
            } else {
                &["%rd_smem", "%rd_off", "%rd_a", "%rd_gidx", "%rd_lcoord", "%rd_tmp"]
            },
        ),
        PtxRegDecl::named(
            PtxType::F32,
            if used_softmax {
                &["%f_acc", "%f_a", "%f_b", "%f_m", "%f_l", "%f_alpha", "%f_sc", "%f_vis"]
            } else {
                &["%f_acc", "%f_a", "%f_b"]
            },
        ),
        PtxRegDecl::named(PtxType::B16, &["%h_tmp"]),
    ];
    if used_tc_mma {
        reg_decls.push(PtxRegDecl::named(
            PtxType::B32,
            &["%r_tca0", "%r_tca1", "%r_tca2", "%r_tca3", "%r_tcb0", "%r_tcb1"],
        ));
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_tcw", "%r_tcm", "%r_tcn", "%r_tck", "%r_tcg", "%r_tcc"],
        ));
        reg_decls.push(PtxRegDecl::named(
            PtxType::F32,
            &["%f_tcd0", "%f_tcd1", "%f_tcd2", "%f_tcd3"],
        ));
        reg_decls.push(PtxRegDecl::named(PtxType::B16, &["%h_lo", "%h_hi"]));
    } else if used_h_pair {
        reg_decls.push(PtxRegDecl::named(PtxType::B16, &["%h_lo", "%h_hi"]));
    }
    if max_tmem_st_regs > 0 {
        reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%b_tst", max_tmem_st_regs));
    }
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
    if tmem.columns != 0 {
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_tmem"]));
    }
    if max_loop_depth > 0 {
        reg_decls.push(PtxRegDecl::bank(
            PtxType::U64,
            "%rd_lp",
            max_loop_depth as u32,
        ));
    }

    if used_hook {
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_group"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_group"]));
    }
    if used_zmr_u64 {
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_zmr"]));
    }
    if uses_sub_wg {
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_wg_idx"]));
    }
    if !reuse_waits_before.is_empty() {
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_rskip"]));
    }
    if used_cluster_warp_arrive {
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_p_peer"]));
    }
    if used_vec_cp {
        reg_decls.push(PtxRegDecl::named(
            PtxType::B32,
            &["%r_cp0", "%r_cp1", "%r_cp2", "%r_cp3"],
        ));
    }
    if body.iter().any(|s| s.contains("%b_pk")) {
        reg_decls.push(PtxRegDecl::named(
            PtxType::B32,
            &["%b_pk0", "%b_pk1", "%b_pk2", "%b_pk3"],
        ));
    }
    products.registers(&mut reg_decls);
    tma_plan.registers(&mut reg_decls);
    dedup_reg_decls(&mut reg_decls);
    let raw_kernel = PtxKernel {
        name: schedule.name.clone(),
        params,
        directives: KernelDirectives {
            reqntid: Some(schedule.block),
            maxntid: None,
            minnctapersm: min_ctas_per_sm,
            reqnctapercluster: (cluster_ctas > 1).then_some(schedule.cluster),
        },
        extern_shared_sym: (smem_bytes > 0).then(|| "smem_sched".into()),
        reg_decls,
        body: body.into(),
    };
    let kernel = if used_hook
        || schedule.views.iter().any(|v| matches!(v.dtype, ScalarDType::F8E4M3 | ScalarDType::F8E5M2))
    {
        crate::codegen::hooks::emit::declared(raw_kernel).map_err(ScheduleLowerError::Emit)?
    } else {
        raw_kernel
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
        tma_expectations,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases,
        zeroed_ret_indices,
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

    Ok(LowerModeResult::Full(Box::new(LoweredSchedule {
        kernel,
        module,
        ptx_text,
        abi,
        smem_bytes,
        peak_tmem_columns: report.peak_tmem_columns,
        report,
        product_exec_kinds,
        copy_exec_kinds,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rime_schedule::ir::{
        BarrierSpec, KernelFamily, LaunchVariant, PrecisionMode, RingSpec, RoleKind, RoleSpec,
    };

    use crate::codegen::inst::{PtxInst, PtxStmt};
    use crate::codegen::legalize::NvidiaTargetFacts;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, f32_bytes as to_f32_bytes, f32_to_bf16, f32_to_f16,
        read_bf16s, read_f32s, run_ptx_grid,
    };
    use crate::codegen::protocol::audit_protocol;

    fn buffer_params<const N: usize>(names: [&'static str; N]) -> [(&'static str, ParamVal); N] {
        std::array::from_fn(|i| (names[i], ParamVal::Buf(i)))
    }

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

    fn ws_2slot_ring_schedule() -> KernelSchedule {
        KernelSchedule {
            name: "sched_ws_2slot_2arr_gemm".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [128, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 64, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 64, reg_target: None },
            ],
            views: vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(5, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Smem, false),
            ],
            barriers: vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 2, track_tx_bytes: true },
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
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 64, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: Some(0), slot: 0, bytes: 64, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 64, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: Some(0), slot: 0, bytes: 64, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 64, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: Some(0), slot: 1, bytes: 64, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 64, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: Some(0), slot: 1, bytes: 64, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::Product { lhs: 5, rhs: 2, acc: 6, m: 4, n: 4, k: 8, cta_group: 1, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::AsyncCopy { src: 6, dst: 3, ring: None, slot: 0, bytes: 64, role: 1, multicast_mask: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 1, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::Product { lhs: 5, rhs: 2, acc: 6, m: 4, n: 4, k: 8, cta_group: 1, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 1 },
                ScheduleOp::AsyncCopy { src: 6, dst: 4, ring: None, slot: 0, bytes: 64, role: 1, multicast_mask: 0 },
            ],
            requires_gradient_barrier: false,
        }
    }

    #[test]
    fn lowers_and_executes_verified_schedule_with_exact_numerics_and_rejects_unsound() {
        // 1. Typed contract & verifier rejections.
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
            Err(ScheduleLowerError::OpContract(ScheduleContractError::ShapeMismatch { .. }))
        ));
        let mut bad_copy = gemm_smem_schedule();
        bad_copy.views[0].shape = vec![4, 4];
        assert!(matches!(
            lower_verified_schedule(&bad_copy, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::CopyOutOfBounds { .. }))
        ));
        let mut bad_alias = gemm_smem_schedule();
        bad_alias.views[1].shape = vec![8, 8];
        bad_alias.views[2].shape = vec![4, 8];
        bad_alias.views[2].aliased_input = Some(0);
        bad_alias.ops = vec![ScheduleOp::Product {
            lhs: 0, rhs: 1, acc: 2, m: 4, n: 8, k: 8, cta_group: 1, role: 0,
        }];
        assert!(matches!(
            lower_verified_schedule(&bad_alias, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::AliasConflict { output: 2, input: 0, .. }))
        ));
        let mut bad_ring_src = ws_2slot_ring_schedule();
        bad_ring_src.views[0].shape = vec![4, 4];
        assert!(matches!(
            lower_verified_schedule(&bad_ring_src, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::CopyOutOfBounds { .. }))
        ));
        let mut bad_after_release = ws_2slot_ring_schedule();
        bad_after_release.ops.push(ScheduleOp::Product {
            lhs: 5, rhs: 2, acc: 6, m: 4, n: 4, k: 8, cta_group: 1, role: 1,
        });
        assert!(matches!(
            lower_verified_schedule(&bad_after_release, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::UninitializedRead { view: 5, .. }))
        ));
        // Inter-role data race on plain SMEM without BarrierArrive/BarrierWait must be refused.
        let mut inter_role_race = gemm_smem_schedule();
        inter_role_race.block = [64, 1, 1];
        inter_role_race.roles = vec![
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 32, reg_target: None },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: None },
        ];
        inter_role_race.barriers.clear();
        inter_role_race.ops = vec![
            ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
            ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
            ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 4, n: 4, k: 8, cta_group: 1, role: 1 },
            ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 64, role: 1, multicast_mask: 0 },
        ];
        assert!(matches!(
            lower_verified_schedule(&inter_role_race, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::InterRoleDataRace { view: 3, writer_role: 0, reader_role: 1 }))
        ));
        // Inter-role data race on GMEM output across an empty 1-trip loop (no barrier) must fail.
        let mut gmem_out_race = gemm_smem_schedule();
        gmem_out_race.block = [64, 1, 1];
        gmem_out_race.roles = vec![
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 32, reg_target: None },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: None },
        ];
        gmem_out_race.views.push(TensorView::row_major(6, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true));
        gmem_out_race.ops.push(ScheduleOp::LoopStart { trip_count_hint: 1, role: 0 });
        gmem_out_race.ops.push(ScheduleOp::LoopEnd { role: 0 });
        gmem_out_race.ops.push(ScheduleOp::AsyncCopy {
            src: 2, dst: 6, ring: None, slot: 0, bytes: 64, role: 1, multicast_mask: 0,
        });
        assert!(matches!(
            lower_verified_schedule(&gmem_out_race, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::InterRoleDataRace { view: 2, writer_role: 0, reader_role: 1 }))
        ));
        // Third role reading a consumer-acquired ring view must be refused as InterRoleDataRace.
        let mut ring_third_role = ws_2slot_ring_schedule();
        ring_third_role.block = [160, 1, 1];
        ring_third_role.roles.push(RoleSpec { id: 2, kind: RoleKind::Epilogue, threads: 32, reg_target: None });
        ring_third_role.views.push(TensorView::row_major(7, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Smem, false));
        ring_third_role.ops.insert(17, ScheduleOp::Elementwise {
            inputs: vec![5], output: 7, role: 2, accurate_subnormal_lift: false, fast_flush_approx: false,
        });
        assert!(matches!(
            lower_verified_schedule(&ring_third_role, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::InterRoleDataRace { view: 5, writer_role: 1, reader_role: 2 }))
        ));
        // Zero-trip loop wrapping the ONLY write to a declared GMEM output must fail UnwrittenOutput.
        let mut dead_out_loop = gemm_smem_schedule();
        dead_out_loop.barriers.clear();
        dead_out_loop.ops = vec![
            ScheduleOp::LoopStart { trip_count_hint: 0, role: 0 },
            ScheduleOp::GenericStore { dst: 2, space: MemorySpace::Gmem, role: 0 },
            ScheduleOp::LoopEnd { role: 0 },
        ];
        assert!(matches!(
            lower_verified_schedule(&dead_out_loop, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::UnwrittenOutput { view: 2 }))
        ));
        // Ring-backed ScanStep state must NOT enter static initialized set after RingRelease.
        let mut ring_scan_leak = ws_2slot_ring_schedule();
        ring_scan_leak.views.push(TensorView::row_major(7, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Smem, false));
        ring_scan_leak.ops.insert(17, ScheduleOp::ScanStep { state: 5, input: 0, output: 7, role: 1 });
        ring_scan_leak.ops.push(ScheduleOp::Elementwise {
            inputs: vec![5], output: 7, role: 1, accurate_subnormal_lift: false, fast_flush_approx: false,
        });
        assert!(matches!(
            lower_verified_schedule(&ring_scan_leak, TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::UninitializedRead { view: 5, .. }))
        ));

        // 2. Valid staged GEMM across Sm75 (non-cp.async), Sm80, Sm90a, Sm103a + partial-role CTA.
        let sched = gemm_smem_schedule();
        let a: Vec<f32> = (0..32).map(|i| ((i / 8) as f32 + 1.0) * 0.5 + ((i % 8) as f32) * 0.25).collect();
        let a1: Vec<f32> = (0..32).map(|i| ((i / 8) as f32) * 0.25 - ((i % 8) as f32) * 0.125 + 2.0).collect();
        let b: Vec<f32> = (0..32).map(|i| ((i / 4) as f32) * 0.125 - ((i % 4) as f32) * 0.5 + 1.0).collect();
        let matmul = |lhs: &[f32], rhs: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; 16];
            for r in 0..4 {
                for c in 0..4 {
                    out[r * 4 + c] = (0..8).map(|k| lhs[r * 8 + k] * rhs[k * 4 + c]).sum();
                }
            }
            out
        };
        let want0 = matmul(&a, &b);
        let want1 = matmul(&a1, &b);

        for sm in [TargetSm::Sm75, TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let lowered = NvidiaPtxLowerer
                .lower(&sched, &sm)
                .unwrap_or_else(|e| panic!("lower {sm} failed: {e}"));
            if sm != TargetSm::Sm75 {
                let facts = NvidiaTargetFacts::for_sm(sm).expect("target facts");
                audit_protocol(&lowered.kernel, &lowered.abi, facts, 0)
                    .unwrap_or_else(|e| panic!("audit_protocol {sm} failed: {e}"));
            }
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
                assert!((got[i] - want0[i]).abs() < 1e-5, "{sm} C[{i}] got={} want={}", got[i], want0[i]);
            }
        }

        // Partial single roles (`block = [64, 1, 1]` with one 32-thread warp role AND one
        // 16-thread sub-warp role via scoped `bar.warp.sync 0xffff`) pass BOTH `audit_protocol`
        // and `run_ptx_grid`, and a dead SMEM `GenericStore` inside a 0-trip loop before a live
        // `AsyncCopy` does NOT trigger spurious `MissingAsyncProxyFence`.
        for role_threads in [32u32, 16u32] {
            let mut partial_role = gemm_smem_schedule();
            partial_role.block = [64, 1, 1];
            partial_role.roles[0].threads = role_threads;
            partial_role.ops.insert(1, ScheduleOp::LoopEnd { role: 0 });
            partial_role.ops.insert(1, ScheduleOp::GenericStore { dst: 3, space: MemorySpace::Smem, role: 0 });
            partial_role.ops.insert(1, ScheduleOp::LoopStart { trip_count_hint: 0, role: 0 });
            partial_role.ops.push(ScheduleOp::LoopStart { trip_count_hint: 0, role: 0 });
            partial_role.ops.push(ScheduleOp::GenericStore { dst: 2, space: MemorySpace::Gmem, role: 0 });
            partial_role.ops.push(ScheduleOp::LoopEnd { role: 0 });
            let lowered_pr = NvidiaPtxLowerer
                .lower(&partial_role, &TargetSm::Sm103a)
                .expect("partial role lowers");
            audit_protocol(
                &lowered_pr.kernel,
                &lowered_pr.abi,
                NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
                0,
            )
            .expect("audit_protocol partial role");
            let out_pr = run_ptx_grid(
                &lowered_pr.ptx_text,
                [1, 1],
                64,
                lowered_pr.smem_bytes,
                &[
                    ("p_arg_0", ParamVal::Buf(0)),
                    ("p_arg_1", ParamVal::Buf(1)),
                    ("p_ret_0", ParamVal::Buf(2)),
                ],
                vec![to_f32_bytes(&a), to_f32_bytes(&b), vec![0u8; 64]],
            );
            let got_pr = read_f32s(&out_pr.buffers[2]);
            for i in 0..16 {
                assert!((got_pr[i] - want0[i]).abs() < 1e-5, "partial-{role_threads}t C[{i}] got={} want={}", got_pr[i], want0[i]);
            }
        }

        // Scoped `bar.warp.sync` transitive visibility: lane 0 writes SMEM -> sync 0x3 (lanes 0,1)
        // -> sync 0x6 (lanes 1,2) -> lane 2 reads passes, while omitting sync 0x6 reports a race.
        // Branches around collectives match generated PTX's unguarded collective convention.
        for (with_relay, expect_ok) in [(true, true), (false, false)] {
            let mut lines = vec![
                "mov.u32 %r_t, %tid.x;",
                "mov.u64 %rd_s, smem_relay;",
                "cvt.u32.u64 %r_s, %rd_s;",
                "setp.eq.u32 %p_w, %r_t, 0;",
                "@%p_w st.shared.u32 [%r_s], 42;",
                "setp.lt.u32 %p_g1, %r_t, 2;",
                "@!%p_g1 bra L_SKIP_G1;",
                "bar.warp.sync 0x00000003;",
                "L_SKIP_G1:",
            ];
            if with_relay {
                lines.extend([
                    "setp.ge.u32 %p_lo, %r_t, 1;",
                    "setp.le.u32 %p_hi, %r_t, 2;",
                    "and.pred %p_g2, %p_lo, %p_hi;",
                    "@!%p_g2 bra L_SKIP_G2;",
                    "bar.warp.sync 0x00000006;",
                    "L_SKIP_G2:",
                ]);
            }
            lines.extend([
                "setp.eq.u32 %p_r, %r_t, 2;",
                "@%p_r ld.shared.u32 %r_v, [%r_s];",
                "@%p_r ld.param.u64 %rd_o, [p_out];",
                "@%p_r cvta.to.global.u64 %rd_o, %rd_o;",
                "@%p_r st.global.u32 [%rd_o], %r_v;",
                "ret;",
            ]);
            let stmts = crate::codegen::inst::parse_ptx_body(&lines).expect("parse relay");
            let res = crate::codegen::machine::launch::try_run_ptx_stmts(
                &stmts,
                Some("smem_relay"),
                [1, 1, 1],
                [1, 1, 1],
                32,
                16,
                &[("p_out", ParamVal::Buf(0))],
                vec![vec![0u8; 4]],
            );
            if expect_ok {
                let out = res.expect("transitive bar.warp.sync relay must pass");
                assert_eq!(u32::from_le_bytes(out.buffers[0][..4].try_into().unwrap()), 42);
            } else {
                assert!(res.is_err(), "disjoint bar.warp.sync mask must report a race");
            }
        }
        // Sub-warp `bar.warp.sync` mbarrier poll coverage: lanes 0..15 polling phase 0 then
        // synchronizing on mask 0xffff lets lane 0 advance phase 1 safely, whereas an extra
        // non-participating waiter (lane 16) outside 0xffff must still be caught as a poll race.
        for (poll_lanes, expect_ok) in [(16u32, true), (17u32, false)] {
            let poll_limit = format!("setp.lt.u32 %p_pl, %r_t, {poll_lanes};");
            let lines = [
                "mov.u32 %r_t, %tid.x;",
                "mov.u64 %rd_s, smem_relay;",
                "cvt.u32.u64 %r_s, %rd_s;",
                "setp.eq.u32 %p_w, %r_t, 0;",
                "@%p_w mbarrier.init.shared::cta.b64 [%r_s], 1;",
                "bar.sync 0;",
                "@%p_w mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_s];",
                poll_limit.as_str(),
                "@!%p_pl bra L_SKIP_POLL;",
                "L_POLL0:",
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_ok, [%r_s], 0;",
                "@!%p_ok bra L_POLL0;",
                "L_SKIP_POLL:",
                "setp.lt.u32 %p_g16, %r_t, 16;",
                "@!%p_g16 bra L_SKIP_SYNC16;",
                "bar.warp.sync 0x0000ffff;",
                "L_SKIP_SYNC16:",
                "@%p_w mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_s];",
                "ret;",
            ];
            let stmts = crate::codegen::inst::parse_ptx_body(&lines).expect("parse poll coverage");
            let res = crate::codegen::machine::launch::try_run_ptx_stmts(
                &stmts,
                Some("smem_relay"),
                [1, 1, 1],
                [1, 1, 1],
                32,
                16,
                &[],
                vec![],
            );
            assert_eq!(
                res.is_ok(),
                expect_ok,
                "sub-warp mbarrier poll_lanes={poll_lanes} verdict mismatch: {:?}",
                res.as_ref().err()
            );
        }

        let uniform_sched = |name: &str,
                             family: KernelFamily,
                             threads: u32,
                             views: Vec<TensorView>,
                             barriers: Vec<BarrierSpec>,
                             rings: Vec<RingSpec>,
                             ops: Vec<ScheduleOp>,
                             requires_gradient_barrier: bool| {
            KernelSchedule {
                name: name.into(),
                family,
                variant: LaunchVariant::Main,
                precision: PrecisionMode::FastDefault,
                grid: [1, 1, 1],
                block: [threads, 1, 1],
                cluster: [1, 1, 1],
                cta_group: 1,
                roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads, reg_target: None }],
                views,
                barriers,
                rings,
                ops,
                requires_gradient_barrier,
            }
        };

        // Same-role early `BarrierWait` before `RingRelease(P)` (`Acquire(P)->Arrive->Copy->Wait->Release(P)->Acquire(C)`)
        // must flush deferred ring arrivals before waiting and execute cleanly without deadlock.
        let early_wait = uniform_sched(
            "sched_same_role_early_ring_wait",
            KernelFamily::Gemm,
            32,
            vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Smem, false),
            ],
            vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ],
            vec![RingSpec {
                id: 0,
                space: MemorySpace::Smem,
                stages: 1,
                bytes_per_stage: 128,
                full_barrier: 0,
                empty_barrier: 1,
                producer_role: 0,
                consumer_role: 0,
            }],
            vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 1, acc: 2, m: 4, n: 4, k: 8, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
            ],
            false,
        );
        // Two-role plain SMEM write by P between early Wait(C) (which already flushed the ring
        // full barrier) and Release(P) is NOT published to C and must be caught as InterRoleDataRace.
        let mut early_wait_race = early_wait.clone();
        early_wait_race.block = [64, 1, 1];
        early_wait_race.roles = vec![
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 32, reg_target: None },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: None },
        ];
        early_wait_race.rings[0].consumer_role = 1;
        early_wait_race.views.push(TensorView::row_major(4, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Smem, false));
        for idx in [5usize, 7, 8, 9] {
            match &mut early_wait_race.ops[idx] {
                ScheduleOp::BarrierWait { role, .. }
                | ScheduleOp::RingAcquire { role, .. }
                | ScheduleOp::RingRelease { role, .. } => *role = 1,
                ScheduleOp::Product { rhs, role, .. } => {
                    *rhs = 4;
                    *role = 1;
                }
                _ => {}
            }
        }
        early_wait_race.ops.insert(
            6,
            ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
        );
        assert!(matches!(
            NvidiaPtxLowerer.lower(&early_wait_race, &TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::InterRoleDataRace { view: 4, writer_role: 0, reader_role: 1 }))
        ));

        let lowered_ew = NvidiaPtxLowerer.lower(&early_wait, &TargetSm::Sm103a).expect("early ring wait lowers");
        audit_protocol(&lowered_ew.kernel, &lowered_ew.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0)
            .expect("audit_protocol early ring wait");
        let out_ew = run_ptx_grid(
            &lowered_ew.ptx_text,
            [1, 1],
            32,
            lowered_ew.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_arg_1", ParamVal::Buf(1)), ("p_ret_0", ParamVal::Buf(2))],
            vec![to_f32_bytes(&a), to_f32_bytes(&b), vec![0u8; 64]],
        );
        let got_ew = read_f32s(&out_ew.buffers[2]);
        for i in 0..16 {
            assert!((got_ew[i] - want0[i]).abs() < 1e-5, "early-wait C[{i}] got={} want={}", got_ew[i], want0[i]);
        }

        // 3. Cross-warp 2-slot 2-arrival ring + positive consumer ring-backed ScanStep execution.
        let mut ws_ring = ws_2slot_ring_schedule();
        ws_ring.views.push(TensorView::row_major(7, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Gmem, true));
        ws_ring.ops.insert(17, ScheduleOp::ScanStep { state: 5, input: 1, output: 7, role: 1 });
        let lowered_ws = NvidiaPtxLowerer.lower(&ws_ring, &TargetSm::Sm103a).expect("lower ws 2slot");
        audit_protocol(
            &lowered_ws.kernel,
            &lowered_ws.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol ws 2slot");
        let out_ws = run_ptx_grid(
            &lowered_ws.ptx_text,
            [1, 1],
            128,
            lowered_ws.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_arg_2", ParamVal::Buf(2)),
                ("p_ret_0", ParamVal::Buf(3)),
                ("p_ret_1", ParamVal::Buf(4)),
                ("p_ret_2", ParamVal::Buf(5)),
            ],
            vec![to_f32_bytes(&a), to_f32_bytes(&a1), to_f32_bytes(&b), vec![0u8; 64], vec![0u8; 64], vec![0u8; 128]],
        );
        let got0 = read_f32s(&out_ws.buffers[3]);
        let got1 = read_f32s(&out_ws.buffers[4]);
        let got_scan = read_f32s(&out_ws.buffers[5]);
        for i in 0..16 {
            assert!((got0[i] - want0[i]).abs() < 1e-5, "slot0 C0[{i}] got={} want={}", got0[i], want0[i]);
            assert!((got1[i] - want1[i]).abs() < 1e-5, "slot1 C1[{i}] got={} want={}", got1[i], want1[i]);
        }
        for i in 0..32 {
            assert!((got_scan[i] - (a[i] + a1[i])).abs() < 1e-5, "ring ScanStep[{i}] mismatch");
        }

        // 4. Column-major (`[2, 3]` `major_to_minor=[1, 0]`) Reduce + singleton trailing-dim
        //    (`[2, 1]` `major_to_minor=[1, 0]`) Elementwise (zero OOB) + ScanStep.
        let mut col_in = TensorView::row_major(0, ScalarDType::F32, vec![2, 3], &["r", "c"], MemorySpace::Gmem, false);
        col_in.major_to_minor = vec![1, 0];
        let mut singleton_bias = TensorView::row_major(1, ScalarDType::F32, vec![2, 1], &["r", "u"], MemorySpace::Gmem, false);
        singleton_bias.major_to_minor = vec![1, 0];
        let col_rse = uniform_sched(
            "sched_colmajor_reduce_scan_ew",
            KernelFamily::Reduction,
            32,
            vec![
                col_in,
                singleton_bias,
                TensorView::row_major(2, ScalarDType::F32, vec![2], &["r"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![2], &["r"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![2], &["r"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![2], &["r"], MemorySpace::Smem, false),
            ],
            vec![],
            vec![],
            vec![
                ScheduleOp::Reduce { src: 0, dst: 3, axis: 1, role: 0 },
                ScheduleOp::RematBarrier { kind: rime_schedule::ir::GradientBarrierKind::GradientsFormed, buffer: 3, role: 0 },
                ScheduleOp::GenericStore { dst: 4, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 },
                ScheduleOp::RematBarrier { kind: rime_schedule::ir::GradientBarrierKind::GradientsFormed, buffer: 4, role: 0 },
                ScheduleOp::ScanStep { state: 4, input: 3, output: 5, role: 0 },
                ScheduleOp::RematBarrier { kind: rime_schedule::ir::GradientBarrierKind::GradientsFormed, buffer: 5, role: 0 },
                ScheduleOp::Elementwise { inputs: vec![5, 1], output: 2, role: 0, accurate_subnormal_lift: false, fast_flush_approx: false },
            ],
            true,
        );
        let lowered_rse = NvidiaPtxLowerer.lower(&col_rse, &TargetSm::Sm103a).expect("lower col rse");
        audit_protocol(
            &lowered_rse.kernel,
            &lowered_rse.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol col rse");
        let col_mat = [1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0];
        let bias = [0.5f32, -1.0];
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
            vec![to_f32_bytes(&col_mat), to_f32_bytes(&bias), vec![0u8; 8]],
        );
        assert_eq!(read_f32s(&out_rse.buffers[2]), [6.5, 14.0]);

        // 5. Blackwell TMEM 128x8 @ 8x4 with two DISTINCT RHS matrices into two disjoint column
        //    slices (proving zero slice overlap), equal-bytes/wrong-shape drain rejection, and
        //    overlapping logical allocations with a paired physical allocation.
        let tmem_sched = uniform_sched(
            "sched_blackwell_tmem_128x4",
            KernelFamily::Gemm,
            128,
            vec![
                TensorView::row_major(0, ScalarDType::F32, vec![128, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![128, 8], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 4], &["m", "n"], MemorySpace::Tmem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![128, 4], &["m", "n"], MemorySpace::Tmem, false),
                TensorView::row_major(7, ScalarDType::F32, vec![128, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(8, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(9, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Smem, false),
            ],
            vec![BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false }],
            vec![],
            vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 4096, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 8, dst: 9, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 4, k: 8, cta_group: 1, role: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 9, acc: 6, m: 128, n: 4, k: 8, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 2048, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 7, ring: None, slot: 0, bytes: 2048, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
            ],
            false,
        );
        // Equal-bytes but wrong-shape TMEM drain (`F32[128,4]` -> `F16[128,8]`) must fail typed contract.
        let mut bad_tmem_drain = tmem_sched.clone();
        bad_tmem_drain.views[2].dtype = ScalarDType::F16;
        bad_tmem_drain.views[2].shape = vec![128, 8];
        assert!(matches!(
            NvidiaPtxLowerer.lower(&bad_tmem_drain, &TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::TmemDrainShapeMismatch { src: 5, dst: 2 }))
        ));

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
        let b_tm0: Vec<f32> = (0..32).map(|i| ((i / 4) as f32) * 0.5 - ((i % 4) as f32) * 0.25 + 1.0).collect();
        let b_tm1: Vec<f32> = (0..32).map(|i| -((i / 4) as f32) * 0.25 + ((i % 4) as f32) * 0.75 - 0.5).collect();
        let stmts = lowered_tmem.kernel.body.stmts().expect("parse tmem ptx");
        let run_tmem = |stmts: &[PtxStmt], ctas: u32, smem| {
            crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [ctas, 1, 1], [ctas, 1, 1], 128, smem,
                &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0", "p_ret_1"]),
                vec![
                    to_f32_bytes(&a_tm), to_f32_bytes(&b_tm0), to_f32_bytes(&b_tm1),
                    vec![0u8; 2048 * ctas as usize], vec![0u8; 2048 * ctas as usize],
                ],
            )
        };
        let out_tm = run_tmem(stmts, 1, lowered_tmem.smem_bytes).unwrap();
        let got_tm0 = read_f32s(&out_tm.buffers[3]);
        let got_tm1 = read_f32s(&out_tm.buffers[4]);
        for r in 0..128 {
            for c in 0..4 {
                let want0_rc: f32 = (0..8).map(|k| a_tm[r * 8 + k] * b_tm0[k * 4 + c]).sum();
                let want1_rc: f32 = (0..8).map(|k| a_tm[r * 8 + k] * b_tm1[k * 4 + c]).sum();
                assert!((got_tm0[r * 4 + c] - want0_rc).abs() < 1e-4);
                assert!((got_tm1[r * 4 + c] - want1_rc).abs() < 1e-4);
            }
        }

        // Two overlapping logical lifetimes of increasing sizes must share one physical
        // allocation, even when two CTAs participate and the first lifetime ends first.
        let mut dual_tmem = tmem_sched.clone();
        dual_tmem.ops.insert(8, ScheduleOp::TmemAlloc { alloc_id: 1, columns: 64, cta_group: 1, role: 0 });
        dual_tmem.ops.insert(11, ScheduleOp::TmemDealloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 });
        dual_tmem.ops.pop();
        dual_tmem.ops.push(ScheduleOp::TmemDealloc { alloc_id: 1, columns: 64, cta_group: 1, role: 0 });
        let mut pair = TiledProgram::single_tile(dual_tmem.clone());
        pair.schedule.cluster = [2, 1, 1];
        pair.schedule.grid = pair.schedule.cluster;
        pair.schedule.cta_group = 2;
        for id in [2, 7] {
            pair.tile_maps.push(ViewTileMap {
                view_id: id,
                global_shape: vec![256, 4],
                mappings: vec![rime_schedule::tile_graph::TileDimMap {
                    axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128,
                }],
            });
        }
        let mut paired_ops = Vec::new();
        for mut op in pair.schedule.ops {
            if let ScheduleOp::TmemDealloc { alloc_id, .. } = op {
                paired_ops.push(ScheduleOp::ClusterPeerRelease { alloc_id, scope: Scope::Cluster, role: 0 });
            }
            match &mut op {
                ScheduleOp::TmemAlloc { cta_group, .. }
                | ScheduleOp::TmemDealloc { cta_group, .. }
                | ScheduleOp::Product { cta_group, .. } => *cta_group = 2,
                _ => {}
            }
            paired_ops.push(op);
        }
        pair.schedule.ops = paired_ops;
        let lowered_pair = NvidiaPtxLowerer.lower_tiled(&pair, &TargetSm::Sm103a).unwrap();
        assert_eq!(lowered_pair.peak_tmem_columns, 96);
        let paired = lowered_pair.kernel.body.stmts().unwrap();
        let result = run_tmem(paired, 2, lowered_pair.smem_bytes).unwrap();
        for slot in [3, 4] {
            assert_eq!(result.buffers[slot], out_tm.buffers[slot].repeat(2));
        }
        // Drop only the startup meeting. Post-allocation barriers cannot protect the pair.
        let mut started = false;
        let mut missing = paired.to_vec();
        missing.retain(|s| match s {
            PtxStmt::Op { inst: PtxInst::Tcgen05Alloc { .. }, .. } => {
                started = true;
                true
            }
            PtxStmt::Op { inst: PtxInst::ClusterArrive | PtxInst::ClusterWait, .. } => started,
            _ => true,
        });
        assert!(run_tmem(&missing, 2, lowered_pair.smem_bytes).is_err());

        let mut unwritten_out = dual_tmem.clone();
        unwritten_out.ops.remove(10); // drops write to declared GMEM output view 2
        assert!(matches!(
            NvidiaPtxLowerer.lower(&unwritten_out, &TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::UnwrittenOutput { view: 2 }))
        ));
        let mut use_freed_tmem = dual_tmem;
        if let ScheduleOp::AsyncCopy { src, .. } = &mut use_freed_tmem.ops[12] {
            *src = 5; // owned by already-deallocated alloc_id 0
        }
        assert!(matches!(
            NvidiaPtxLowerer.lower(&use_freed_tmem, &TargetSm::Sm103a),
            Err(ScheduleLowerError::OpContract(ScheduleContractError::UninitializedRead { view: 5, .. }))
        ));
    }

    #[test]
    fn split_ring_fills_preserve_physical_order_across_consumer_widths() {
        // A [M,16] is staged in column-major order. A byte copy keeps its
        // physical order, including a split inside the first column. The next
        // generation overwrites the same slot under a different view ID.
        let b: Vec<f32> = (0..256).map(|i| if i % 17 == 0 { 1.0 } else { 0.0 }).collect();
        for (target, m, threads) in [
            (TargetSm::Sm90a, 64u32, 32u32),
            (TargetSm::Sm90a, 64, 256),
            (TargetSm::Sm103a, 128, 128),
        ] {
            let shape = vec![u64::from(m), 16];
            let bytes = u64::from(m) * 16 * 2;
            let mut views = Vec::new();
            for id in 0..6 {
                let mut view = TensorView::row_major(
                    id, if id >= 4 { ScalarDType::F32 } else { ScalarDType::Bf16 },
                    shape.clone(), &["m", "k"],
                    if (2..4).contains(&id) { MemorySpace::Smem } else { MemorySpace::Gmem },
                    id >= 4,
                );
                if view.space == MemorySpace::Smem {
                    view.major_to_minor.swap(0, 1);
                }
                views.push(view);
            }
            for (id, space) in [(6, MemorySpace::Gmem), (7, MemorySpace::Smem)] {
                views.push(TensorView::row_major(id, ScalarDType::Bf16, vec![16, 16], &["k", "n"], space, false));
            }
            let mut ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 7, ring: None, slot: 0, bytes: 512, role: 0, multicast_mask: 0 },
            ];
            for src in 0..2 {
                let phase = src as u8;
                let lhs = src + 2;
                ops.push(ScheduleOp::RingAcquire { ring: 0, slot: 0, phase, for_producer: true, role: 0 });
                for part in [48, bytes - 48] {
                    ops.push(ScheduleOp::BarrierArrive {
                        barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: part, masked_drain: false,
                    });
                    ops.push(ScheduleOp::AsyncCopy {
                        src, dst: lhs, ring: Some(0), slot: 0, bytes: part, role: 0, multicast_mask: 0,
                    });
                }
                ops.extend([
                    ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                    ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase },
                    ScheduleOp::RingAcquire { ring: 0, slot: 0, phase, for_producer: false, role: 0 },
                    ScheduleOp::Product { lhs, rhs: 7, acc: src + 4, m, n: 16, k: 16, cta_group: 1, role: 0 },
                    ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ]);
            }
            let mut schedule = KernelSchedule::uniform_single_role(
                "split_matrix_copy", KernelFamily::Gemm, LaunchVariant::Main, [1; 3], threads, views, ops,
            );
            schedule.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 2, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            schedule.rings.push(RingSpec {
                id: 0, space: MemorySpace::Smem, stages: 1, bytes_per_stage: bytes,
                full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 0,
            });
            let lowered = NvidiaPtxLowerer.lower(&schedule, &target).unwrap();
            let m = m as usize;
            let a: Vec<_> = (0..m * 16).map(|i| (i % 67) as f32).collect();
            let neg: Vec<_> = a.iter().map(|v| -v).collect();
            let result = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3],
                threads, lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0", "p_ret_1", "p_arg_2"]),
                vec![bf16_bytes(&a), bf16_bytes(&neg), vec![0; m * 64], vec![0; m * 64], bf16_bytes(&b)],
            ).unwrap();
            for (slot, operand) in [(2, a), (3, neg)] {
                for (i, value) in read_f32s(&result.buffers[slot]).iter().enumerate() {
                    assert_eq!(*value, operand[i / 16 + m * (i % 16)]);
                }
            }
        }
    }

    #[test]
    fn explicit_tensor_memory_products_publish_every_atom_before_reuse() {
        // A single output wider than one instruction requires several independent
        // commits through the same completion barrier before the first load.
        let width = 264u32;
        let mut program = rime_schedule::tile_graph::build_tiled_gemm_program(
            "wide_tensor_drain", (128, u64::from(width), 16), (128, width, 16),
            ScalarDType::Bf16, MemorySpace::Smem, 128, GridRemap::Identity, 1,
        ).unwrap();
        let schedule = &mut program.schedule;
        schedule.views.retain(|view| view.id <= 5);
        schedule.views[5].space = MemorySpace::Tmem;
        let columns = checked_tmem_alloc_ncols(width).unwrap();
        schedule.ops.retain(|op| matches!(op, ScheduleOp::AsyncCopy { .. } | ScheduleOp::Product { .. }));
        schedule.ops.insert(0, ScheduleOp::TmemAlloc { alloc_id: 0, columns, cta_group: 1, role: 0 });
        if let Some(ScheduleOp::AsyncCopy { src, .. }) = schedule.ops.last_mut() {
            *src = 5;
        }
        schedule.ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns, cta_group: 1, role: 0 });
        // There is only one full K tile. Its two inputs are now unindexed.
        program.tile_maps.retain(|map| map.view_id == 2);
        let lowered = NvidiaPtxLowerer.lower_tiled(&program, &TargetSm::Sm103a).unwrap();
        let n = width as usize;
        let a: Vec<_> = (0..128 * 16).map(|i| if i % 17 == 0 { 1.0 } else { 0.0 }).collect();
        let b: Vec<_> = (0..16 * n).map(|i| (i % 113) as f32).collect();
        let stmts = lowered.kernel.body.stmts().unwrap();
        let run = crate::codegen::machine::launch::try_run_ptx_stmts(
            stmts, Some("smem_sched"), [1; 3], [1; 3], 128, lowered.smem_bytes,
            &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
            vec![bf16_bytes(&a), bf16_bytes(&b), vec![0; 128 * n * 4]],
        ).unwrap();
        let result = read_f32s(&run.buffers[2]);
        for (row, output) in result.chunks_exact(n).enumerate() {
            let offset = (row % 17) * n;
            if offset == b.len() {
                assert!(output.iter().all(|&val| val == 0.0));
            } else {
                assert_eq!(output, &b[offset..offset + n]);
            }
        }
    }

    #[test]
    fn grouped_products_replay_k_tiles_and_apply_the_group_bias_at_the_drain() {
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index};
        use rime_schedule::tile_graph::build_tiled_grouped_gemm_program;

        let mut hook = Builder::new(1);
        let x = hook.lane(0).unwrap();
        let bias = hook.side(Dtype::F32, Index { group: true, ..Index::COL }).unwrap();
        let y = hook.binary(Binary::Add, x, bias).unwrap();
        hook.output(y, Dtype::F32).unwrap();
        let formula = hook.finish().unwrap().canonical();

        // K spans two loop iterations of two tensor operations each. The final
        // panel on N exercises the guarded copy and the hook's global indexing.
        let (groups, m, n, k) = (2usize, 128usize, 24usize, 33usize);
        let a: Vec<_> = (0..groups * m * k).map(|i| (i % 11) as f32 - 5.0).collect();
        let b: Vec<_> = (0..groups * k * n).map(|i| (i % 7) as f32 - 3.0).collect();
        let bias: Vec<_> = (0..groups * n).map(|i| i as f32 * 0.5).collect();
        for (target, transposed) in [(TargetSm::Sm90a, false), (TargetSm::Sm103a, true)] {
            let mut prog = build_tiled_grouped_gemm_program(
                "grouped_bias", (groups as u32, m as u64, n as u64, k as u64),
                (128, 16, 32), ScalarDType::Bf16, MemorySpace::Smem, 128, GridRemap::Identity,
                transposed,
            ).unwrap();
            let side = prog.schedule.views.len() as BufferId;
            prog.schedule.views.push(TensorView::row_major(
                side, ScalarDType::F32, vec![groups as u64, n as u64], &["e", "n"], MemorySpace::Gmem, false,
            ));
            assert!(prog.clone().with_output_hook(3, &[side], formula.clone()).is_err());
            let mut overwritten = prog.clone();
            overwritten.schedule.ops.push(ScheduleOp::GenericStore { dst: 2, space: MemorySpace::Gmem, role: 0 });
            assert!(overwritten.with_output_hook(2, &[side], formula.clone()).is_err());
            let prog = prog.with_output_hook(2, &[side], formula.clone()).unwrap();
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &target).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(target).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(stmts.iter().any(|s| matches!((target, s),
                (TargetSm::Sm90a, PtxStmt::Op { inst: PtxInst::WgmmaMma { .. }, .. })
                | (TargetSm::Sm103a, PtxStmt::Op { inst: PtxInst::Tcgen05Mma { .. }, .. })
            )));
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), prog.schedule.grid, prog.schedule.cluster, 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), to_f32_bytes(&bias), vec![0; 4 * groups * m * n]],
            ).unwrap();
            let result = read_f32s(&run.buffers[3]);
            for (i, got) in result.into_iter().enumerate() {
                let (group, col) = (i / (m * n), i % n);
                let dot: f32 = (0..k).map(|j| {
                    let b_off = if transposed { col * k + j } else { j * n + col };
                    a[i / n * k + j] * b[group * k * n + b_off]
                }).sum();
                assert_eq!(got, dot + bias[group * n + col], "{target} element {i}");
            }
        }
    }

    #[test]
    fn lowers_and_executes_tiled_gemm_splitk_online_softmax_hooks_and_setmaxnreg() {
        use rime_schedule::tile_graph::{TileDimMap, build_tiled_gemm_program};

        // 1. Multi-CTA [2, 3, 1] SwizzleGroup{group_x: 2} odd-tail 7x12x16 GEMM (tile 4x4x8, K-loop=2)
        //    built via shared device-agnostic `build_tiled_gemm_program`.
        let odd_gemm = build_tiled_gemm_program(
            "sched_tiled_swizzle_odd_gemm_7x12x16",
            (7, 12, 16),
            (4, 4, 8),
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            GridRemap::SwizzleGroup { group_x: 2 },
            1,
        )
        .expect("build_tiled_gemm_program valid");
        let lowered_gemm = NvidiaPtxLowerer
            .lower_tiled(&odd_gemm, &TargetSm::Sm103a)
            .expect("lower_tiled odd swizzled GEMM");
        assert_eq!(lowered_gemm.abi.grid_rules, [GridDimRule::Fixed(2), GridDimRule::Fixed(3), GridDimRule::Fixed(1)]);
        audit_protocol(
            &lowered_gemm.kernel,
            &lowered_gemm.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol tiled odd swizzled GEMM");
        let a_odd: Vec<f32> = (0..7 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.25 + ((i / 16) as f32) * 0.1).collect();
        let b_odd: Vec<f32> = (0..16 * 12).map(|i| ((i % 5) as f32 - 2.0) * 0.2 + ((i / 12) as f32) * 0.05).collect();
        let gemm_stmts = lowered_gemm.kernel.body.stmts().expect("parse odd gemm");
        let out_odd = crate::codegen::machine::launch::try_run_ptx_stmts(
            gemm_stmts,
            Some("smem_sched"),
            [2, 3, 1],
            [1, 1, 1],
            32,
            lowered_gemm.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_arg_1", ParamVal::Buf(1)), ("p_ret_0", ParamVal::Buf(2))],
            vec![to_f32_bytes(&a_odd), to_f32_bytes(&b_odd), vec![0u8; 7 * 12 * 4]],
        )
        .expect("run 2x3x1 swizzled odd-tail GEMM");
        let got_odd = read_f32s(&out_odd.buffers[2]);
        for r in 0..7 {
            for c in 0..12 {
                let want: f32 = (0..16).map(|k| a_odd[r * 16 + k] * b_odd[k * 12 + c]).sum();
                assert!((got_odd[r * 12 + c] - want).abs() < 1e-4, "odd GEMM [{r},{c}] got={} want={want}", got_odd[r * 12 + c]);
            }
        }

        // 2. Split-K [2, 2, 2] DrainMode::ReduceAdd GEMM (8x8x16, tile 4x4x8, split_k=2).
        let splitk_gemm = build_tiled_gemm_program(
            "sched_tiled_splitk_reduce_add_8x8x16",
            (8, 8, 16),
            (4, 4, 8),
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            GridRemap::Identity,
            2,
        )
        .expect("build_tiled_gemm_program split-K valid");
        let lowered_sk = NvidiaPtxLowerer
            .lower_tiled(&splitk_gemm, &TargetSm::Sm103a)
            .expect("lower_tiled split-K GEMM");
        assert_eq!(lowered_sk.abi.zeroed_ret_indices, vec![0]);
        audit_protocol(
            &lowered_sk.kernel,
            &lowered_sk.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol split-K GEMM");
        let a_sk: Vec<f32> = (0..8 * 16).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
        let b_sk: Vec<f32> = (0..16 * 8).map(|i| ((i % 7) as f32 - 3.0) * 0.125).collect();
        let sk_stmts = lowered_sk.kernel.body.stmts().expect("parse split-K gemm");
        let out_sk = crate::codegen::machine::launch::try_run_ptx_stmts(
            sk_stmts,
            Some("smem_sched"),
            [2, 2, 2],
            [1, 1, 1],
            32,
            lowered_sk.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_arg_1", ParamVal::Buf(1)), ("p_ret_0", ParamVal::Buf(2))],
            vec![to_f32_bytes(&a_sk), to_f32_bytes(&b_sk), vec![0u8; 8 * 8 * 4]],
        )
        .expect("run 2x2x2 split-K ReduceAdd GEMM");
        let got_sk = read_f32s(&out_sk.buffers[2]);
        for r in 0..8 {
            for c in 0..8 {
                let want: f32 = (0..16).map(|k| a_sk[r * 16 + k] * b_sk[k * 8 + c]).sum();
                assert!((got_sk[r * 8 + c] - want).abs() < 1e-4, "split-K [{r},{c}] got={} want={want}", got_sk[r * 8 + c]);
            }
        }

        // 3. Multi-CTA CausalBandPartition + 2-KV-tile FlashAttention OnlineSoftmax (`Q[8,4]`,
        //    `K^T[4,8]`, `V[8,4]`, tile `4x4`, rescaling running `acc` + outputting `O_unnorm`, `M`, `L`)
        //    constructed via shared device-agnostic `build_tiled_flash_attention_program`.
        let scale_fa = 0.5f32;
        let flash_prog = rime_schedule::tile_graph::build_tiled_flash_attention_program(
            "sched_tiled_causal_online_softmax_attn",
            (8, 8, 4),
            (4, 4),
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            GridRemap::CausalBandPartition { group_x: 2, longest_first: true },
            scale_fa,
        )
        .expect("build_tiled_flash_attention_program valid");
        let lowered_fa = NvidiaPtxLowerer
            .lower_tiled(&flash_prog, &TargetSm::Sm103a)
            .expect("lower_tiled FlashAttention OnlineSoftmax");
        audit_protocol(
            &lowered_fa.kernel,
            &lowered_fa.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol FlashAttention OnlineSoftmax");
        let q_fa: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let kt_fa: Vec<f32> = (0..32).map(|i| ((i % 5) as f32 - 2.0) * 0.3 + ((i / 8) as f32) * 0.1).collect();
        let v_fa: Vec<f32> = (0..32).map(|i| ((i % 6) as f32 - 2.5) * 0.2).collect();
        let fa_params = [
            ("p_arg_0", ParamVal::Buf(0)),
            ("p_arg_1", ParamVal::Buf(1)),
            ("p_arg_2", ParamVal::Buf(2)),
            ("p_ret_0", ParamVal::Buf(3)),
            ("p_ret_1", ParamVal::Buf(4)),
            ("p_ret_2", ParamVal::Buf(5)),
        ];
        let fa_stmts = lowered_fa.kernel.body.stmts().expect("parse flash attn");
        let out_fa = crate::codegen::machine::launch::try_run_ptx_stmts(
            fa_stmts,
            Some("smem_sched"),
            [2, 1, 1],
            [1, 1, 1],
            32,
            lowered_fa.smem_bytes,
            &fa_params,
            vec![
                to_f32_bytes(&q_fa),
                to_f32_bytes(&kt_fa),
                to_f32_bytes(&v_fa),
                vec![0u8; 32 * 4],
                vec![0u8; 8 * 4],
                vec![0u8; 8 * 4],
            ],
        )
        .expect("run 2-CTA 2-tile FlashAttention OnlineSoftmax");
        let got_o = read_f32s(&out_fa.buffers[3]);
        let got_m = read_f32s(&out_fa.buffers[4]);
        let got_l = read_f32s(&out_fa.buffers[5]);
        for qr in 0..8 {
            let mut scores = [0.0f32; 8];
            let mut row_max = f32::NEG_INFINITY;
            for kv in 0..8 {
                let dot: f32 = (0..4).map(|d| q_fa[qr * 4 + d] * kt_fa[d * 8 + kv]).sum();
                let sc = dot * scale_fa;
                scores[kv] = sc;
                row_max = row_max.max(sc);
            }
            let mut row_sum = 0.0f32;
            let mut weights = [0.0f32; 8];
            for kv in 0..8 {
                weights[kv] = (scores[kv] - row_max).exp();
                row_sum += weights[kv];
            }
            assert!((got_m[qr] - row_max).abs() < 1e-4, "FA M[{qr}] got={} want={row_max}", got_m[qr]);
            assert!((got_l[qr] - row_sum).abs() < 1e-3, "FA L[{qr}] got={} want={row_sum}", got_l[qr]);
            for dv in 0..4 {
                let want_o: f32 = (0..8).map(|kv| weights[kv] * v_fa[kv * 4 + dv]).sum();
                assert!((got_o[qr * 4 + dv] - want_o).abs() < 1e-3, "FA O[{qr},{dv}] got={} want={want_o}", got_o[qr * 4 + dv]);
            }
        }

        // 4. Multi-CTA [2, 2, 1] odd-tail [7, 6] Elementwise with `TileOpAttachment::Hook`
        //    (`SiLU(x) + col_bias[col]` via `hooks::Builder`), verifying global `(row, col)` side
        //    indexing and tail-safe skipping without OOB reads.
        let mut hb = crate::codegen::hooks::Builder::new(1);
        let x = hb.lane(0).unwrap();
        let b_val = hb.side(crate::codegen::hooks::Dtype::F32, crate::codegen::hooks::Index::COL).unwrap();
        let s = hb.unary(crate::codegen::hooks::Unary::Silu, x).unwrap();
        let y = hb.binary(crate::codegen::hooks::Binary::Add, s, b_val).unwrap();
        hb.output(y, crate::codegen::hooks::Dtype::F32).unwrap();
        let hprog = hb.finish().unwrap();
        let mut hook_att = BTreeMap::new();
        hook_att.insert(0, TileOpAttachment::Hook { program_canonical: hprog.canonical() });
        let hook_prog = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "sched_tiled_hook_silu_bias_7x6",
                KernelFamily::Reduction,
                LaunchVariant::Hooked,
                [2, 2, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![4, 4], &["r", "c"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![6], &["c"], MemorySpace::Gmem, false),
                    TensorView::row_major(2, ScalarDType::F32, vec![4, 4], &["r", "c"], MemorySpace::Gmem, true),
                ],
                vec![ScheduleOp::elementwise(vec![0, 1], 2, 0)],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap {
                    view_id: 0,
                    global_shape: vec![7, 6],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 4 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 4 },
                    ],
                },
                ViewTileMap {
                    view_id: 2,
                    global_shape: vec![7, 6],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 4 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 4 },
                    ],
                },
            ],
            op_attachments: hook_att,
            physical_layout: None,
        };
        let lowered_hk = NvidiaPtxLowerer
            .lower_tiled(&hook_prog, &TargetSm::Sm103a)
            .expect("lower_tiled hooked Elementwise");
        audit_protocol(
            &lowered_hk.kernel,
            &lowered_hk.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol hooked Elementwise");
        let x_hk: Vec<f32> = (0..42).map(|i| (i as f32 - 20.0) * 0.1).collect();
        let bias_hk = [0.25f32, -0.5, 1.0, 0.125, -0.75, 0.5];
        let hk_stmts = lowered_hk.kernel.body.stmts().expect("parse hooked ew");
        let out_hk = crate::codegen::machine::launch::try_run_ptx_stmts(
            hk_stmts,
            None,
            [2, 2, 1],
            [1, 1, 1],
            32,
            lowered_hk.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_arg_1", ParamVal::Buf(1)), ("p_ret_0", ParamVal::Buf(2))],
            vec![to_f32_bytes(&x_hk), to_f32_bytes(&bias_hk), vec![0u8; 42 * 4]],
        )
        .expect("run 2x2x1 odd-tail Hook SiLU+bias");
        let got_hk = read_f32s(&out_hk.buffers[2]);
        for r in 0..7 {
            for c in 0..6 {
                let xv = x_hk[r * 6 + c];
                let want = xv / (1.0 + (-xv).exp()) + bias_hk[c];
                assert!((got_hk[r * 6 + c] - want).abs() < 1e-3, "hook [{r},{c}] got={} want={want}", got_hk[r * 6 + c]);
            }
        }

        // 5. Warp-specialized 384t (128t Producer `reg_target=Some(40)` + 256t Consumer
        //    `reg_target=Some(232)`) `setmaxnreg.{dec,inc}` ring GEMM on Sm103a: verifies
        //    `.minnctapersm 1`, disjoint dec/inc CFG (`audit_kernel_ir`), protocol audit, AND
        //    numerical execution across all 384 threads, plus negative budget/target/role checks.
        let mut ws_reg = ws_2slot_ring_schedule();
        ws_reg.name = "sched_ws_setmaxnreg_384t".into();
        ws_reg.block = [384, 1, 1];
        ws_reg.roles[0].threads = 128;
        ws_reg.roles[0].reg_target = Some(40);
        ws_reg.roles[1].threads = 256;
        ws_reg.roles[1].reg_target = Some(232);
        let lowered_reg = NvidiaPtxLowerer
            .lower(&ws_reg, &TargetSm::Sm103a)
            .expect("lower 384t setmaxnreg schedule");
        assert_eq!(lowered_reg.kernel.directives.minnctapersm, Some(1));
        let reg_stmts = lowered_reg.kernel.body.stmts().expect("parse setmaxnreg");
        assert!(reg_stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: false, count: 40 }, .. })));
        assert!(reg_stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: true, count: 232 }, .. })));
        audit_protocol(
            &lowered_reg.kernel,
            &lowered_reg.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol 384t setmaxnreg");
        let a_reg: Vec<f32> = (0..32).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let a1_reg: Vec<f32> = (0..32).map(|i| (i as f32 + 1.0) * -0.125 + 2.0).collect();
        let b_reg: Vec<f32> = (0..32).map(|i| ((i % 4) as f32) * 0.5 - 0.5).collect();
        let out_reg = crate::codegen::machine::launch::try_run_ptx_stmts(
            reg_stmts,
            Some("smem_sched"),
            [1, 1, 1],
            [1, 1, 1],
            384,
            lowered_reg.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_arg_2", ParamVal::Buf(2)),
                ("p_ret_0", ParamVal::Buf(3)),
                ("p_ret_1", ParamVal::Buf(4)),
            ],
            vec![to_f32_bytes(&a_reg), to_f32_bytes(&a1_reg), to_f32_bytes(&b_reg), vec![0u8; 64], vec![0u8; 64]],
        )
        .expect("run 384t setmaxnreg disjoint-role ring GEMM");
        let got_r0 = read_f32s(&out_reg.buffers[3]);
        let got_r1 = read_f32s(&out_reg.buffers[4]);
        for r in 0..4 {
            for c in 0..4 {
                let w0: f32 = (0..8).map(|k| a_reg[r * 8 + k] * b_reg[k * 4 + c]).sum();
                let w1: f32 = (0..8).map(|k| a1_reg[r * 8 + k] * b_reg[k * 4 + c]).sum();
                assert!((got_r0[r * 4 + c] - w0).abs() < 1e-4, "ws_reg C0[{r},{c}] mismatch");
                assert!((got_r1[r * 4 + c] - w1).abs() < 1e-4, "ws_reg C1[{r},{c}] mismatch");
            }
        }
        // Negative setmaxnreg checks: unsupported target, unassigned warps, over-budget, singleton role.
        assert!(matches!(NvidiaPtxLowerer.lower(&ws_reg, &TargetSm::Sm86), Err(ScheduleLowerError::UnsupportedFeature(_))));
        let mut ws_unassigned = ws_reg.clone();
        ws_unassigned.block = [512, 1, 1];
        assert!(matches!(NvidiaPtxLowerer.lower(&ws_unassigned, &TargetSm::Sm103a), Err(ScheduleLowerError::UnsupportedFeature(_))));
        let mut ws_over_sm = ws_reg.clone();
        ws_over_sm.roles[1].reg_target = Some(240);
        assert!(matches!(
            NvidiaPtxLowerer.lower(&ws_over_sm, &TargetSm::Sm103a),
            Err(ScheduleLowerError::Verify(rime_schedule::verify::VerifyFailure::RegisterBudgetExceeded))
        ));
        // 48*128 + 232*256 = 65536 passes SM file verify, but dec=15360 < inc=16384 at entry=168.
        let mut ws_over_entry = ws_reg.clone();
        ws_over_entry.roles[0].reg_target = Some(48);
        assert!(matches!(
            NvidiaPtxLowerer.lower(&ws_over_entry, &TargetSm::Sm103a),
            Err(ScheduleLowerError::UnsupportedFeature(_))
        ));
        // Legal 256-register `setmaxnreg.inc` immediate on 256t (2 warpgroups: 40 dec / 256 inc).
        let mut ws_256 = ws_reg.clone();
        ws_256.block = [256, 1, 1];
        ws_256.roles[0].threads = 128;
        ws_256.roles[0].reg_target = Some(40);
        ws_256.roles[1].threads = 128;
        ws_256.roles[1].reg_target = Some(256);
        let lowered_256 = NvidiaPtxLowerer
            .lower(&ws_256, &TargetSm::Sm103a)
            .expect("256-reg setmaxnreg.inc lowers cleanly on Sm103a");
        assert!(lowered_256.kernel.body.stmts().expect("parse 256").iter().any(|s| {
            matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: true, count: 256 }, .. })
        }));
        let mut singleton_reg = odd_gemm.schedule.clone();
        singleton_reg.block = [128, 1, 1];
        singleton_reg.roles[0].threads = 128;
        singleton_reg.roles[0].reg_target = Some(64);
        assert!(matches!(NvidiaPtxLowerer.lower(&singleton_reg, &TargetSm::Sm103a), Err(ScheduleLowerError::UnsupportedFeature(_))));
        // Nested loop-mapped store inside a `setmaxnreg` disjoint role (2x3=6 distinct writes via
        // `Loop(0)*3 + Loop(1)*1`) executes numerically AND rejects cross-role nested LoopStart.
        let nested_reg_prog = TiledProgram {
            schedule: KernelSchedule {
                name: "sched_ws_setmaxnreg_nested_loop".into(),
                family: KernelFamily::Reduction,
                variant: LaunchVariant::Main,
                precision: PrecisionMode::FastDefault,
                grid: [1, 1, 1],
                block: [384, 1, 1],
                cluster: [1, 1, 1],
                cta_group: 1,
                roles: vec![
                    RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
                    RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 256, reg_target: Some(232) },
                ],
                views: vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![1], &["i"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![1], &["i"], MemorySpace::Gmem, true),
                ],
                barriers: vec![],
                rings: vec![],
                ops: vec![
                    ScheduleOp::LoopStart { trip_count_hint: 2, role: 1 },
                    ScheduleOp::LoopStart { trip_count_hint: 3, role: 1 },
                    ScheduleOp::elementwise(vec![0], 1, 1),
                    ScheduleOp::LoopEnd { role: 1 },
                    ScheduleOp::LoopEnd { role: 1 },
                ],
                requires_gradient_barrier: false,
            },
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap {
                    view_id: 0,
                    global_shape: vec![6],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 3 },
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(1), step: 1 },
                    ],
                },
                ViewTileMap {
                    view_id: 1,
                    global_shape: vec![6],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 3 },
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(1), step: 1 },
                    ],
                },
            ],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        let l_nreg = NvidiaPtxLowerer
            .lower_tiled(&nested_reg_prog, &TargetSm::Sm103a)
            .expect("nested loop-mapped store under setmaxnreg lowers cleanly");
        let nreg_in = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        let out_nreg = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_nreg.kernel.body.stmts().expect("parse nested setmaxnreg"),
            None,
            [1, 1, 1],
            [1, 1, 1],
            384,
            l_nreg.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_ret_0", ParamVal::Buf(1))],
            vec![to_f32_bytes(&nreg_in), vec![0u8; 24]],
        )
        .expect("run nested loop-mapped store under setmaxnreg");
        assert_eq!(read_f32s(&out_nreg.buffers[1]), nreg_in);
        let mut cross_role_nest = nested_reg_prog;
        if let ScheduleOp::LoopStart { role, .. } = &mut cross_role_nest.schedule.ops[0] {
            *role = 0;
        }
        if let ScheduleOp::LoopEnd { role } = &mut cross_role_nest.schedule.ops[4] {
            *role = 0;
        }
        assert!(matches!(
            NvidiaPtxLowerer.lower_tiled(&cross_role_nest, &TargetSm::Sm103a),
            Err(ScheduleLowerError::UnsupportedFeature(_))
        ));

        // 6. Negative contract checks: overlapping outputs without ReduceAdd, unsupported
        //    DrainMode::ReleaseBeforeStore, mismatched Hook side/output dtype & non-row-major side.
        let mut overlap = splitk_gemm.clone();
        overlap.op_attachments.clear();
        assert!(matches!(
            NvidiaPtxLowerer.lower_tiled(&overlap, &TargetSm::Sm103a),
            Err(ScheduleLowerError::Tiled(TiledProgramError::OverlappingOutputTiles { view: 2, grid_axis: GridAxis::Z }))
        ));
        let mut bad_side = hook_prog.clone();
        bad_side.schedule.views[1].shape = vec![5];
        assert!(matches!(
            NvidiaPtxLowerer.lower_tiled(&bad_side, &TargetSm::Sm103a),
            Err(ScheduleLowerError::UnsupportedFeature(_))
        ));
        let mut bad_hook_out = hook_prog;
        bad_hook_out.schedule.views[2].dtype = ScalarDType::Bf16;
        assert!(matches!(
            NvidiaPtxLowerer.lower_tiled(&bad_hook_out, &TargetSm::Sm103a),
            Err(ScheduleLowerError::UnsupportedFeature(_))
        ));

        // 6b. Large 64-bit grid (`[44_739_243, 97, 1]`, `ry*gx+rx > u32::MAX`, `SwizzleGroup{group_x: 2}`)
        //     + 96-wide last tile overhanging `u32::MAX` (`4_294_967_232 + 96 > u32::MAX`) lowers cleanly
        //     with 64-bit coordinates, AND `DrainMode::ReleaseBeforeStore` is explicitly rejected.
        let large_grid_prog = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "sched_large_grid_u64_coords",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [44_739_243, 97, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![1, 96], &["r", "c"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![1, 96], &["r", "c"], MemorySpace::Gmem, true),
                ],
                vec![ScheduleOp::elementwise(vec![0], 1, 0)],
            ),
            grid_remap: GridRemap::SwizzleGroup { group_x: 2 },
            tile_maps: vec![
                ViewTileMap {
                    view_id: 0,
                    global_shape: vec![97, u64::from(u32::MAX)],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: 96 },
                    ],
                },
                ViewTileMap {
                    view_id: 1,
                    global_shape: vec![97, u64::from(u32::MAX)],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: 96 },
                    ],
                },
            ],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        let mut bad_drain = large_grid_prog.clone();
        bad_drain.op_attachments.insert(0, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
        assert!(matches!(
            NvidiaPtxLowerer.lower_tiled(&bad_drain, &TargetSm::Sm103a),
            Err(ScheduleLowerError::UnsupportedFeature(_))
        ));
        let l_lg = NvidiaPtxLowerer
            .lower_tiled(&large_grid_prog, &TargetSm::Sm103a)
            .expect("64-bit large grid + u32::MAX tail lowers cleanly");
        assert!(l_lg.kernel.body.stmts().expect("parse large grid").iter().any(|s| {
            matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: crate::codegen::inst::ScalarOp::SetpLtU64, .. }, .. })
        }));

        // 7. Odd-KV FlashAttention tail witness (`seq_kv = 3, tile_kv = 2`, all Q=K=0 with both
        //    scale=0.0 and negative scale=-1.0 -> exact L = 3.0, never 4.0) + standalone
        //    ReduceKind::Max on all-negative direct GMEM tail (`[-3,-5,-2]` in tile [4] -> -2.0).
        for scale in [0.0f32, -1.0f32] {
            let tail_fa = rime_schedule::tile_graph::build_tiled_flash_attention_program(
                "sched_tiled_fa_odd_kv_tail",
                (2, 3, 2),
                (2, 2),
                ScalarDType::F32,
                MemorySpace::Smem,
                32,
                GridRemap::Identity,
                scale,
            )
            .expect("odd-KV FlashAttention valid");
            let l_tfa = NvidiaPtxLowerer.lower_tiled(&tail_fa, &TargetSm::Sm103a).expect("lower odd-KV FA");
            let tfa_stmts = l_tfa.kernel.body.stmts().expect("parse odd-KV FA");
            let out_tfa = crate::codegen::machine::launch::try_run_ptx_stmts(
                tfa_stmts,
                Some("smem_sched"),
                [1, 1, 1],
                [1, 1, 1],
                32,
                l_tfa.smem_bytes,
                &fa_params,
                vec![
                    to_f32_bytes(&[0.0; 4]),
                    to_f32_bytes(&[0.0; 6]),
                    to_f32_bytes(&[1.0; 6]),
                    vec![0u8; 4 * 4],
                    vec![0u8; 2 * 4],
                    vec![0u8; 2 * 4],
                ],
            )
            .expect("run odd-KV FA");
            let got_l = read_f32s(&out_tfa.buffers[5]);
            let got_o = read_f32s(&out_tfa.buffers[3]);
            for r in 0..2 {
                assert!((got_l[r] - 3.0).abs() < 1e-4, "scale={scale} odd-KV L[{r}]={} want=3.0", got_l[r]);
                assert!((got_o[r * 2] - 3.0).abs() < 1e-4, "scale={scale} odd-KV O[{r},0]={} want=3.0", got_o[r * 2]);
            }
        }

        let mut max_att = BTreeMap::new();
        max_att.insert(0, TileOpAttachment::Reduce(ReduceKind::Max));
        let neg_max_prog = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "sched_tiled_neg_max_tail",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [1, 1, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![1, 4], &["r", "c"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![1], &["r"], MemorySpace::Gmem, true),
                ],
                vec![ScheduleOp::Reduce { src: 0, dst: 1, axis: 1, role: 0 }],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![ViewTileMap {
                view_id: 0,
                global_shape: vec![1, 3],
                mappings: vec![],
            }],
            op_attachments: max_att,
            physical_layout: None,
        };
        let l_nmax = NvidiaPtxLowerer.lower_tiled(&neg_max_prog, &TargetSm::Sm103a).expect("lower neg max");
        let nmax_stmts = l_nmax.kernel.body.stmts().expect("parse neg max");
        let out_nmax = crate::codegen::machine::launch::try_run_ptx_stmts(
            nmax_stmts,
            None,
            [1, 1, 1],
            [1, 1, 1],
            32,
            l_nmax.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_ret_0", ParamVal::Buf(1))],
            vec![to_f32_bytes(&[-3.0, -5.0, -2.0]), vec![0u8; 4]],
        )
        .expect("run neg max");
        assert_eq!(read_f32s(&out_nmax.buffers[1]), [-2.0]);

        // 8. Mapped AsyncCopy prefix (`F32` mapped `[8]` -> SMEM `[4]`, `bytes=16`, raw bit
        //    preservation incl. `-0.0` & quiet NaN payload) AND split `16+16` ring copies into
        //    SMEM `[8]` slot with `RingCopyPlan.src_byte_offset` + `dst_slot_byte_offset`.
        let mut split_ring_sched = KernelSchedule::uniform_single_role(
            "sched_mapped_prefix_and_split_ring",
            KernelFamily::Reduction,
            LaunchVariant::Main,
            [2, 1, 1],
            32,
            vec![
                TensorView::row_major(0, ScalarDType::F32, vec![8], &["n"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![4], &["n"], MemorySpace::Smem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![8], &["n"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![8], &["n"], MemorySpace::Gmem, true),
            ],
            vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 16, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: Some(0), slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 16, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: Some(0), slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 4, ring: None, slot: 0, bytes: 32, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
            ],
        );
        split_ring_sched.barriers = vec![
            BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 2, track_tx_bytes: true },
            BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        ];
        split_ring_sched.rings = vec![RingSpec {
            id: 0,
            space: MemorySpace::Smem,
            stages: 1,
            bytes_per_stage: 32,
            full_barrier: 0,
            empty_barrier: 1,
            producer_role: 0,
            consumer_role: 0,
        }];
        let split_mapped_ring = TiledProgram {
            schedule: split_ring_sched,
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap { view_id: 0, global_shape: vec![16], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 8 }] },
                ViewTileMap { view_id: 3, global_shape: vec![8], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 4 }] },
                ViewTileMap { view_id: 4, global_shape: vec![16], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 8 }] },
            ],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        let l_smr = NvidiaPtxLowerer.lower_tiled(&split_mapped_ring, &TargetSm::Sm103a).expect("lower mapped prefix+split ring");
        audit_protocol(&l_smr.kernel, &l_smr.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0)
            .expect("audit_protocol mapped prefix+split ring");
        let raw_bits: Vec<u32> = vec![
            0x8000_0000, 0x7FC1_2345, 0x3F80_0000, 0x4000_0000,
            0x4040_0000, 0x4080_0000, 0x40A0_0000, 0x40C0_0000,
            0xC0E0_0000, 0x7FC0_ABCD, 0xBF80_0000, 0x0000_0001,
            0x4120_0000, 0x4130_0000, 0x4140_0000, 0x4150_0000,
        ];
        let raw_in: Vec<u8> = raw_bits.iter().flat_map(|w| w.to_le_bytes()).collect();
        let smr_stmts = l_smr.kernel.body.stmts().expect("parse mapped prefix+split ring");
        let out_smr = crate::codegen::machine::launch::try_run_ptx_stmts(
            smr_stmts,
            Some("smem_sched"),
            [2, 1, 1],
            [1, 1, 1],
            32,
            l_smr.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_ret_0", ParamVal::Buf(1)), ("p_ret_1", ParamVal::Buf(2))],
            vec![raw_in, vec![0u8; 8 * 4], vec![0u8; 16 * 4]],
        )
        .expect("run mapped prefix+split ring");
        let got_pfx: Vec<u32> = out_smr.buffers[1].as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        let got_full: Vec<u32> = out_smr.buffers[2].as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        assert_eq!(got_pfx, [raw_bits[0], raw_bits[1], raw_bits[2], raw_bits[3], raw_bits[8], raw_bits[9], raw_bits[10], raw_bits[11]]);
        assert_eq!(got_full, raw_bits);

        // 9. Mapped column-major `2x2` A (`major_to_minor = [1, 0]`) split into two 8-byte ring
        //    copies into a column-major SMEM ring view, multiplied by I -> must produce A (not A^T).
        let mut col_a_gmem = TensorView::row_major(0, ScalarDType::F32, vec![2, 2], &["m", "k"], MemorySpace::Gmem, false);
        col_a_gmem.major_to_minor = vec![1, 0];
        let mut col_a_smem = TensorView::row_major(1, ScalarDType::F32, vec![2, 2], &["m", "k"], MemorySpace::Smem, false);
        col_a_smem.major_to_minor = vec![1, 0];
        let mut col_ring_sched = KernelSchedule::uniform_single_role(
            "sched_mapped_colmajor_split_ring",
            KernelFamily::Gemm,
            LaunchVariant::Main,
            [1, 1, 1],
            32,
            vec![
                col_a_gmem,
                col_a_smem,
                TensorView::row_major(2, ScalarDType::F32, vec![2, 2], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![2, 2], &["m", "n"], MemorySpace::Gmem, true),
            ],
            vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 8, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 8, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 8, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 8, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 1, rhs: 2, acc: 3, m: 2, n: 2, k: 2, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
            ],
        );
        col_ring_sched.barriers = vec![
            BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 2, track_tx_bytes: true },
            BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        ];
        col_ring_sched.rings = vec![RingSpec {
            id: 0,
            space: MemorySpace::Smem,
            stages: 1,
            bytes_per_stage: 16,
            full_barrier: 0,
            empty_barrier: 1,
            producer_role: 0,
            consumer_role: 0,
        }];
        let col_ring_prog = TiledProgram {
            schedule: col_ring_sched,
            grid_remap: GridRemap::Identity,
            tile_maps: vec![ViewTileMap { view_id: 0, global_shape: vec![2, 2], mappings: vec![] }],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        let l_col = NvidiaPtxLowerer
            .lower_tiled(&col_ring_prog, &TargetSm::Sm103a)
            .expect("lower col-major split ring");
        // Col-major A = [[1, 2], [3, 4]] stored physically as [1, 3, 2, 4]; A @ I must equal [1, 2, 3, 4].
        let a_col_phys = [1.0f32, 3.0, 2.0, 4.0];
        let eye2 = [1.0f32, 0.0, 0.0, 1.0];
        let out_col = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_col.kernel.body.stmts().expect("parse col-major split ring"),
            Some("smem_sched"),
            [1, 1, 1],
            [1, 1, 1],
            32,
            l_col.smem_bytes,
            &[("p_arg_0", ParamVal::Buf(0)), ("p_arg_1", ParamVal::Buf(1)), ("p_ret_0", ParamVal::Buf(2))],
            vec![to_f32_bytes(&a_col_phys), to_f32_bytes(&eye2), vec![0u8; 16]],
        )
        .expect("run col-major split ring");
        assert_eq!(read_f32s(&out_col.buffers[2]), [1.0, 2.0, 3.0, 4.0]);

        // 10. Device-agnostic FlashAttention backward (`build_tiled_flash_attention_bwd_program`)
        //     multi-tile odd-KV numerical witness (`seq_q=6, seq_kv=7, head_dim=4, tile_q=4, tile_kv=4`):
        //     - Row 0: single-key document-start row (ONLY key 0 visible) -> `dQ[0, :] == [0.0; 4]`
        //       BIT-EXACT (`D = sum_k P * dP` in FP32, never `rowsum(bf16(o) * do)`),
        //     - Row 5: fully masked/padded row (`mask[5, :] = 0`, `lse[5] = -inf`) -> strictly
        //       finite `dQ[5]=0`, `D[5]=0`, zero NaN/Inf across all `dQ`/`dK`/`dV`,
        //     - Rows 1..4: two disjoint `segment_ids` documents + non-zero additive `bias` ->
        //       exact parity with independent f64 reference across `dQ`, `dK`, `dV`, `D`!
        let (sq, sk, hd) = (6usize, 7usize, 4usize);
        let scale = 0.5f32;
        let bwd_prog = rime_schedule::tile_graph::build_tiled_flash_attention_bwd_program(
            "sched_tiled_fa_bwd_exact_fp32_d",
            (sq as u64, sk as u64, hd as u64),
            (4, 4),
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            GridRemap::Identity,
            scale,
            true,
            true,
        )
        .expect("build_tiled_flash_attention_bwd_program valid");
        let l_bwd = NvidiaPtxLowerer
            .lower_tiled(&bwd_prog, &TargetSm::Sm103a)
            .expect("lower_tiled FlashAttention bwd");
        audit_protocol(
            &l_bwd.kernel,
            &l_bwd.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol FlashAttention bwd");

        let q_b: Vec<f32> = (0..sq * hd).map(|i| ((i % 7) as f32 - 3.0) * 0.25 + 0.1).collect();
        let k_b: Vec<f32> = (0..sk * hd).map(|i| ((i % 5) as f32 - 2.0) * 0.3 - 0.05).collect();
        let v_b: Vec<f32> = (0..sk * hd).map(|i| ((i % 6) as f32 - 2.5) * 0.2 + 0.4).collect();
        let do_b: Vec<f32> = (0..sq * hd).map(|i| ((i % 9) as f32 - 4.0) * 0.15 + 0.2).collect();
        // Mask: row 0 sees ONLY key 0 (document start); rows 1..=2 see keys 0..=2 (doc A);
        // rows 3..=4 see keys 3..=6 (doc B, spanning both KV tiles + odd tail); row 5 fully masked!
        let mut mask_b = vec![0.0f32; sq * sk];
        mask_b[0] = 1.0;
        for r in 1..=2 {
            for c in 0..=2 {
                mask_b[r * sk + c] = 1.0;
            }
        }
        for r in 3..=4 {
            for c in 3..sk {
                mask_b[r * sk + c] = 1.0;
            }
        }
        let bias_b: Vec<f32> = (0..sq * sk).map(|i| ((i % 5) as f32 - 2.0) * 0.125).collect();

        // Exact f64 forward LSE (natural-log scale matching unified forward OnlineSoftmax) and exact f64 backward reference.
        let mut lse_b = vec![f32::NEG_INFINITY; sq];
        let mut p_ref = vec![0.0f64; sq * sk];
        let mut dp_ref = vec![0.0f64; sq * sk];
        let mut d_ref = vec![0.0f64; sq];
        for r in 0..sq {
            let mut max_l = f64::NEG_INFINITY;
            let mut logits = vec![f64::NEG_INFINITY; sk];
            for c in 0..sk {
                if mask_b[r * sk + c] > 0.0 {
                    let s: f64 = (0..hd).map(|d| f64::from(q_b[r * hd + d]) * f64::from(k_b[c * hd + d])).sum();
                    let l = s * f64::from(scale) + f64::from(bias_b[r * sk + c]);
                    logits[c] = l;
                    max_l = max_l.max(l);
                }
            }
            if max_l.is_finite() {
                let mut sum_exp = 0.0f64;
                for c in 0..sk {
                    if mask_b[r * sk + c] > 0.0 {
                        sum_exp += (logits[c] - max_l).exp();
                    }
                }
                let lse = max_l + sum_exp.ln();
                lse_b[r] = lse as f32;
                for c in 0..sk {
                    if mask_b[r * sk + c] > 0.0 {
                        let p = (logits[c] - lse).exp();
                        let dp: f64 = (0..hd).map(|d| f64::from(do_b[r * hd + d]) * f64::from(v_b[c * hd + d])).sum();
                        p_ref[r * sk + c] = p;
                        dp_ref[r * sk + c] = dp;
                        d_ref[r] += p * dp;
                    }
                }
            }
        }
        let mut dq_ref = vec![0.0f64; sq * hd];
        let mut dk_ref = vec![0.0f64; sk * hd];
        let mut dv_ref = vec![0.0f64; sk * hd];
        for r in 0..sq {
            for c in 0..sk {
                let p = p_ref[r * sk + c];
                let ds = p * (dp_ref[r * sk + c] - d_ref[r]) * f64::from(scale);
                for d in 0..hd {
                    dq_ref[r * hd + d] += ds * f64::from(k_b[c * hd + d]);
                    dk_ref[c * hd + d] += ds * f64::from(q_b[r * hd + d]);
                    dv_ref[c * hd + d] += p * f64::from(do_b[r * hd + d]);
                }
            }
        }

        let backward_params = buffer_params([
            "p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_arg_5", "p_arg_6",
            "p_ret_0", "p_ret_1", "p_ret_2", "p_ret_3",
        ]);
        let out_bwd = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_bwd.kernel.body.stmts().expect("parse fa bwd"),
            Some("smem_sched"),
            [2, 1, 1],
            [1, 1, 1],
            32,
            l_bwd.smem_bytes,
            &backward_params,
            vec![
                to_f32_bytes(&q_b),
                to_f32_bytes(&k_b),
                to_f32_bytes(&v_b),
                to_f32_bytes(&do_b),
                to_f32_bytes(&lse_b),
                to_f32_bytes(&mask_b),
                to_f32_bytes(&bias_b),
                vec![0u8; sq * hd * 4],
                vec![0u8; sk * hd * 4],
                vec![0u8; sk * hd * 4],
                vec![0u8; sq * 4],
            ],
        )
        .expect("run FlashAttention backward");
        let got_dq = read_f32s(&out_bwd.buffers[7]);
        let got_dk = read_f32s(&out_bwd.buffers[8]);
        let got_dv = read_f32s(&out_bwd.buffers[9]);
        let got_d = read_f32s(&out_bwd.buffers[10]);
        // Single-key document-start row 0: EXACT bit-level 0.0 dQ (no bf16(o) cancellation error).
        for d in 0..hd {
            assert_eq!(got_dq[d], 0.0, "single-key row 0 dQ[{d}] must be exact 0.0");
            assert_eq!(got_dq[5 * hd + d], 0.0, "fully-masked row 5 dQ[{d}] must be exact 0.0");
        }
        assert_eq!(got_d[5], 0.0, "fully-masked row 5 D must be exact 0.0");
        for i in 0..sq {
            assert!(got_d[i].is_finite() && (f64::from(got_d[i]) - d_ref[i]).abs() < 1e-4, "D[{i}] got={} want={}", got_d[i], d_ref[i]);
        }
        for i in 0..sq * hd {
            assert!(got_dq[i].is_finite() && (f64::from(got_dq[i]) - dq_ref[i]).abs() < 1e-4, "dQ[{i}] got={} want={}", got_dq[i], dq_ref[i]);
        }
        for i in 0..sk * hd {
            assert!(got_dk[i].is_finite() && (f64::from(got_dk[i]) - dk_ref[i]).abs() < 1e-4, "dK[{i}] got={} want={}", got_dk[i], dk_ref[i]);
            assert!(got_dv[i].is_finite() && (f64::from(got_dv[i]) - dv_ref[i]).abs() < 1e-4, "dV[{i}] got={} want={}", got_dv[i], dv_ref[i]);
        }

        // Base-2 LSE (`lse_log2 = true`) forward + backward parity witness:
        // (1) BHSD forward with PerHead sink + empty masked row checks `O`, `LSE = m*log2(e) + log2(l)`,
        //     and `O=0, LSE=-inf` on the empty row;
        // (2) Backward with base-2 LSE (`lse_nat * log2(e)`) reproduces identical `dQ/dK/dV/D` + exact
        //     zero on single-key row 0 and fully-masked row 5.
        {
            let mut l2_bwd = bwd_prog.clone();
            for att in l2_bwd.op_attachments.values_mut() {
                match att {
                    TileOpAttachment::Reduce(ReduceKind::SoftmaxBwdAccumD { lse_log2, .. })
                    | TileOpAttachment::Reduce(ReduceKind::SoftmaxBwdGrad { lse_log2, .. }) => *lse_log2 = true,
                    _ => {}
                }
            }
            let l_bwd_l2 = NvidiaPtxLowerer.lower_tiled(&l2_bwd, &TargetSm::Sm103a).expect("lower lse_log2 bwd");
            let lse_b_l2: Vec<f32> = lse_b
                .iter()
                .map(|&x| if x.is_finite() { (f64::from(x) * std::f64::consts::LOG2_E) as f32 } else { f32::NEG_INFINITY })
                .collect();
            let out_bwd_l2 = crate::codegen::machine::launch::try_run_ptx_stmts(
                l_bwd_l2.kernel.body.stmts().expect("parse fa bwd lse_log2"),
                Some("smem_sched"), [2, 1, 1], [1, 1, 1], 32, l_bwd_l2.smem_bytes,
                &backward_params,
                vec![
                    to_f32_bytes(&q_b), to_f32_bytes(&k_b), to_f32_bytes(&v_b), to_f32_bytes(&do_b),
                    to_f32_bytes(&lse_b_l2), to_f32_bytes(&mask_b), to_f32_bytes(&bias_b),
                    vec![0u8; sq * hd * 4], vec![0u8; sk * hd * 4], vec![0u8; sk * hd * 4], vec![0u8; sq * 4],
                ],
            ).expect("run FlashAttention backward lse_log2");
            let (dq2, dk2, dv2, d2) = (
                read_f32s(&out_bwd_l2.buffers[7]),
                read_f32s(&out_bwd_l2.buffers[8]),
                read_f32s(&out_bwd_l2.buffers[9]),
                read_f32s(&out_bwd_l2.buffers[10]),
            );
            for d in 0..hd {
                assert_eq!(dq2[d], 0.0, "lse_log2 single-key row 0 dQ[{d}]");
                assert_eq!(dq2[5 * hd + d], 0.0, "lse_log2 empty row 5 dQ[{d}]");
            }
            assert_eq!(d2[5], 0.0, "lse_log2 empty row 5 D");
            for i in 0..sq {
                assert!((f64::from(d2[i]) - d_ref[i]).abs() < 1e-4, "lse_log2 D[{i}]");
            }
            for i in 0..sq * hd {
                assert!((f64::from(dq2[i]) - dq_ref[i]).abs() < 1e-4, "lse_log2 dQ[{i}]");
            }
            for i in 0..sk * hd {
                assert!((f64::from(dk2[i]) - dk_ref[i]).abs() < 1e-4, "lse_log2 dK[{i}]");
                assert!((f64::from(dv2[i]) - dv_ref[i]).abs() < 1e-4, "lse_log2 dV[{i}]");
            }

            let fwd_l2_cfg = rime_schedule::tile_graph::FlashAttentionConfig {
                batch: 1, num_q_heads: 1, num_kv_heads: 1, seq_q: 4, seq_kv: 4, head_dim: 4,
                tile_q: 4, tile_kv: 4, io_dtype: ScalarDType::F32, out_dtype: ScalarDType::F32,
                scale_bits: 0.5f32.to_bits(), softcap_bits: 0, causal: false,
                window_left: None, window_right: None, bias: None,
                mask: Some((1, 1, ScalarDType::Bool)), sinks: rime_schedule::tile_graph::SinksKind::PerHead,
                has_segment_ids: false, has_q_start: false, lse_log2: true,
            };
            let fwd_l2 = rime_schedule::tile_graph::build_tiled_bhsd_flash_attention_fwd(
                "sched_bhsd_fwd_lse_log2_sink", fwd_l2_cfg, MemorySpace::Smem, 32, GridRemap::Identity,
            ).expect("bhsd fwd lse_log2 builds");
            let l_fwd_l2 = NvidiaPtxLowerer.lower_tiled(&fwd_l2, &TargetSm::Sm90a).expect("lower fwd lse_log2");
            let q4: Vec<f32> = (0..16).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let k4: Vec<f32> = (0..16).map(|i| ((i % 3) as f32 - 1.0) * 0.5).collect();
            let v4: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.125).collect();
            // Row 0: all visible; row 1: singleton k=2; row 2: fully masked (empty); row 3: k=0,3.
            let m4: Vec<u8> = vec![1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1];
            let sink_val = 0.75f32;
            let out_fl2 = crate::codegen::machine::launch::try_run_ptx_stmts(
                l_fwd_l2.kernel.body.stmts().expect("parse fwd lse_log2"),
                Some("smem_sched"), fwd_l2.schedule.grid, [1, 1, 1], 32, l_fwd_l2.smem_bytes,
                &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_ret_0", "p_ret_1"]),
                vec![
                    to_f32_bytes(&q4), to_f32_bytes(&k4), to_f32_bytes(&v4), m4.clone(),
                    to_f32_bytes(&[sink_val]), vec![0u8; 16 * 4], vec![0u8; 4 * 4],
                ],
            ).expect("run fwd lse_log2 with sink + empty row");
            let o_got = read_f32s(&out_fl2.buffers[5]);
            let lse_got = read_f32s(&out_fl2.buffers[6]);
            assert_eq!(lse_got[2], f32::NEG_INFINITY, "empty row 2 base-2 LSE must be -inf even with finite sink");
            for d in 0..4 {
                assert_eq!(o_got[2 * 4 + d], 0.0, "empty row 2 O must be 0.0");
            }
            for r in [0usize, 1, 3] {
                let mut logits = Vec::new();
                for c in 0..4 {
                    if m4[r * 4 + c] != 0 {
                        let dot: f64 = (0..4).map(|d| f64::from(q4[r * 4 + d]) * f64::from(k4[c * 4 + d])).sum();
                        logits.push((c, dot * 0.5));
                    }
                }
                let m_fin = logits.iter().map(|&(_, s)| s).fold(f64::from(sink_val), f64::max);
                let l_fin = logits.iter().map(|&(_, s)| (s - m_fin).exp()).sum::<f64>() + (f64::from(sink_val) - m_fin).exp();
                let lse_want = m_fin * std::f64::consts::LOG2_E + l_fin.log2();
                assert!((f64::from(lse_got[r]) - lse_want).abs() < 1e-4, "row {r} base-2 LSE got={} want={lse_want}", lse_got[r]);
                for d in 0..4 {
                    let o_want: f64 = logits.iter().map(|&(c, s)| (s - m_fin).exp() * f64::from(v4[c * 4 + d])).sum::<f64>() / l_fin;
                    assert!((f64::from(o_got[r * 4 + d]) - o_want).abs() < 1e-4, "row {r} O[{d}]");
                }
            }
        }

        // Nontrivial rounding multi-tile singleton witness (`Q=1, K=[2,4,6,7], V=[3,5,7,1],
        // dO=1, scale=1/3`, sole visible key in tile 1 where `round32(7.0/3.0) != 7.0f32 * scale_f32`):
        // explicit `vis_view` + Pass-2 `d_out_view` guarantees bit-exact `dQ == 0.0`, `dK == 0.0`,
        // `dV == [0,0,0,1]`, AND exported `D == 1.0` despite f64->f32 LSE rounding!
        let scale_sgl = (1.0f64 / 3.0f64) as f32;
        let sgl_prog = rime_schedule::tile_graph::build_tiled_flash_attention_bwd_program(
            "sched_tiled_fa_bwd_nontrivial_singleton",
            (1, 4, 1),
            (1, 2),
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            GridRemap::Identity,
            scale_sgl,
            true,
            false,
        )
        .expect("singleton rounding program valid");
        let l_sgl = NvidiaPtxLowerer
            .lower_tiled(&sgl_prog, &TargetSm::Sm103a)
            .expect("lower singleton rounding");
        let lse_7_f64 = (7.0f64 / 3.0f64) as f32;
        assert_ne!(lse_7_f64, 7.0f32 * scale_sgl);
        let out_sgl = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_sgl.kernel.body.stmts().expect("parse singleton"),
            Some("smem_sched"),
            [1, 1, 1],
            [1, 1, 1],
            32,
            l_sgl.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_arg_2", ParamVal::Buf(2)),
                ("p_arg_3", ParamVal::Buf(3)),
                ("p_arg_4", ParamVal::Buf(4)),
                ("p_arg_5", ParamVal::Buf(5)),
                ("p_ret_0", ParamVal::Buf(6)),
                ("p_ret_1", ParamVal::Buf(7)),
                ("p_ret_2", ParamVal::Buf(8)),
                ("p_ret_3", ParamVal::Buf(9)),
            ],
            vec![
                to_f32_bytes(&[1.0]),
                to_f32_bytes(&[2.0, 4.0, 6.0, 7.0]),
                to_f32_bytes(&[3.0, 5.0, 7.0, 1.0]),
                to_f32_bytes(&[1.0]),
                to_f32_bytes(&[lse_7_f64]),
                to_f32_bytes(&[0.0, 0.0, 0.0, 1.0]),
                vec![0u8; 4],
                vec![0u8; 16],
                vec![0u8; 16],
                vec![0u8; 4],
            ],
        )
        .expect("run nontrivial rounding singleton");
        assert_eq!(read_f32s(&out_sgl.buffers[6]), [0.0], "dQ must be bit-exact 0.0 on singleton");
        assert_eq!(read_f32s(&out_sgl.buffers[7]), [0.0, 0.0, 0.0, 0.0], "dK must be bit-exact 0.0 on singleton");
        assert_eq!(read_f32s(&out_sgl.buffers[8]), [0.0, 0.0, 0.0, 1.0], "dV must be bit-exact dO on singleton");
        assert_eq!(read_f32s(&out_sgl.buffers[9]), [1.0], "exported D must be bit-exact 1.0 on singleton");

        // Direct GMEM tail-mapped `mask_view` on an `lse = -inf` row must NOT clobber `%p_vld`
        // when `emit_view_elem_addr` resets `%p_inb` for the in-range mask element.
        let mut dm_att = BTreeMap::new();
        dm_att.insert(
            0,
            TileOpAttachment::Reduce(ReduceKind::SoftmaxBwdGrad {
                dp_view: 1,
                lse_view: 2,
                d_view: 3,
                p_view: 5,
                mask_view: Some(4),
                bias_view: None,
                vis_view: None,
                d_out_view: None,
                dbias_view: None,
                scale_bits: 1.0f32.to_bits(),
                kv_bounds_from: None,
                score_cfg: Default::default(),
                lse_log2: false,
            }),
        );
        let dm_prog = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "sched_direct_gmem_tail_mask_lse_ninf",
                KernelFamily::Attention,
                LaunchVariant::Backward,
                [1, 1, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![1, 4], &["q", "k"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![1, 4], &["q", "k"], MemorySpace::Gmem, false),
                    TensorView::row_major(2, ScalarDType::F32, vec![1], &["q"], MemorySpace::Gmem, false),
                    TensorView::row_major(3, ScalarDType::F32, vec![1], &["q"], MemorySpace::Gmem, false),
                    TensorView::row_major(4, ScalarDType::F32, vec![1, 4], &["q", "k"], MemorySpace::Gmem, false),
                    TensorView::row_major(5, ScalarDType::F32, vec![1, 4], &["q", "k"], MemorySpace::Gmem, true),
                    TensorView::row_major(6, ScalarDType::F32, vec![1, 4], &["q", "k"], MemorySpace::Gmem, true),
                ],
                vec![ScheduleOp::Reduce { src: 0, dst: 6, axis: 1, role: 0 }],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap { view_id: 0, global_shape: vec![1, 3], mappings: vec![] },
                ViewTileMap { view_id: 1, global_shape: vec![1, 3], mappings: vec![] },
                ViewTileMap { view_id: 4, global_shape: vec![1, 3], mappings: vec![] },
                ViewTileMap { view_id: 5, global_shape: vec![1, 3], mappings: vec![] },
                ViewTileMap { view_id: 6, global_shape: vec![1, 3], mappings: vec![] },
            ],
            op_attachments: dm_att,
            physical_layout: None,
        };
        let l_dm = NvidiaPtxLowerer
            .lower_tiled(&dm_prog, &TargetSm::Sm103a)
            .expect("lower direct GMEM tail mask");
        let out_dm = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_dm.kernel.body.stmts().expect("parse direct mask"),
            None,
            [1, 1, 1],
            [1, 1, 1],
            32,
            l_dm.smem_bytes,
            &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_ret_0", "p_ret_1"]),
            vec![
                to_f32_bytes(&[1.0, 2.0, 3.0]),
                to_f32_bytes(&[1.0, 1.0, 1.0]),
                to_f32_bytes(&[f32::NEG_INFINITY]),
                to_f32_bytes(&[0.0]),
                to_f32_bytes(&[1.0, 1.0, 1.0]),
                to_f32_bytes(&[f32::NAN; 3]),
                to_f32_bytes(&[f32::NAN; 3]),
            ],
        )
        .expect("run direct GMEM tail mask on lse=-inf");
        assert_eq!(read_f32s(&out_dm.buffers[5]), [0.0, 0.0, 0.0], "P must remain 0.0 for lse=-inf");
        assert_eq!(read_f32s(&out_dm.buffers[6]), [0.0, 0.0, 0.0], "dS must remain 0.0 for lse=-inf");

        // 11. Device-agnostic tiled RMSNorm (`build_tiled_row_norm_program`, odd rows 7x8, weight +
        //     residual + inv_rms) multi-CTA [2, 1, 1] execution witness.
        let rn_prog = rime_schedule::tile_graph::build_tiled_row_norm_program(
            "sched_tiled_rmsnorm_7x8",
            (7, 8),
            4,
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            1e-5,
            true,
            true,
            true,
        )
        .expect("build_tiled_row_norm_program valid");
        let l_rn = NvidiaPtxLowerer
            .lower_tiled(&rn_prog, &TargetSm::Sm103a)
            .expect("lower_tiled RMSNorm");
        audit_protocol(
            &l_rn.kernel,
            &l_rn.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol tiled RMSNorm");
        let x_rn: Vec<f32> = (0..56).map(|i| ((i % 7) as f32 - 3.0) * 0.4 + 0.1).collect();
        let w_rn: Vec<f32> = (0..8).map(|i| 0.5 + (i as f32) * 0.125).collect();
        let r_rn: Vec<f32> = (0..56).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
        let out_rn = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_rn.kernel.body.stmts().expect("parse tiled rmsnorm"),
            Some("smem_sched"),
            [2, 1, 1],
            [1, 1, 1],
            32,
            l_rn.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_arg_2", ParamVal::Buf(2)),
                ("p_ret_0", ParamVal::Buf(3)),
                ("p_ret_1", ParamVal::Buf(4)),
            ],
            vec![to_f32_bytes(&x_rn), to_f32_bytes(&w_rn), to_f32_bytes(&r_rn), vec![0u8; 56 * 4], vec![0u8; 7 * 4]],
        )
        .expect("run 2x1x1 odd-row tiled RMSNorm");
        let got_ry = read_f32s(&out_rn.buffers[3]);
        let got_rinv = read_f32s(&out_rn.buffers[4]);
        for r in 0..7 {
            let msq: f64 = (0..8).map(|c| { let v = f64::from(x_rn[r * 8 + c] + r_rn[r * 8 + c]); v * v }).sum::<f64>() / 8.0;
            let inv = (msq + 1e-5f64).sqrt().recip();
            assert!((f64::from(got_rinv[r]) - inv).abs() < 1e-4, "inv_rms[{r}] mismatch");
            for c in 0..8 {
                let want = f64::from(x_rn[r * 8 + c] + r_rn[r * 8 + c]) * inv * f64::from(w_rn[c]);
                assert!((f64::from(got_ry[r * 8 + c]) - want).abs() < 1e-4, "rmsnorm Y[{r},{c}] mismatch");
            }
        }

        // 12. Device-agnostic tiled RMSNorm backward (`build_tiled_row_norm_bwd_program`, odd rows
        //     7x8, tile_rows=4, grid [2, 1, 1], dX Store + dW ReduceAdd) vs exact f64 gradients.
        let rnb_prog = rime_schedule::tile_graph::build_tiled_row_norm_bwd_program(
            "sched_tiled_rmsnorm_bwd_7x8",
            (7, 8),
            4,
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            true,
        )
        .expect("build_tiled_row_norm_bwd_program valid");
        let l_rnb = NvidiaPtxLowerer
            .lower_tiled(&rnb_prog, &TargetSm::Sm103a)
            .expect("lower_tiled RMSNorm backward");
        audit_protocol(
            &l_rnb.kernel,
            &l_rnb.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol tiled RMSNorm backward");
        let dy_rn: Vec<f32> = (0..56).map(|i| ((i % 9) as f32 - 4.0) * 0.3 + 0.05).collect();
        let inv_rn: Vec<f32> = (0..7)
            .map(|r| {
                let msq: f64 = (0..8).map(|c| { let v = f64::from(x_rn[r * 8 + c]); v * v }).sum::<f64>() / 8.0;
                (msq + 1e-5f64).sqrt().recip() as f32
            })
            .collect();
        let out_rnb = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_rnb.kernel.body.stmts().expect("parse tiled rmsnorm bwd"),
            Some("smem_sched"),
            [2, 1, 1],
            [1, 1, 1],
            32,
            l_rnb.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_arg_2", ParamVal::Buf(2)),
                ("p_arg_3", ParamVal::Buf(3)),
                ("p_ret_0", ParamVal::Buf(4)),
                ("p_ret_1", ParamVal::Buf(5)),
            ],
            vec![
                to_f32_bytes(&x_rn),
                to_f32_bytes(&dy_rn),
                to_f32_bytes(&inv_rn),
                to_f32_bytes(&w_rn),
                vec![0u8; 56 * 4],
                vec![0u8; 8 * 4],
            ],
        )
        .expect("run 2x1x1 odd-row tiled RMSNorm backward");
        let got_dx = read_f32s(&out_rnb.buffers[4]);
        let got_dw = read_f32s(&out_rnb.buffers[5]);
        let mut dw_ref = [0.0f64; 8];
        for r in 0..7 {
            let inv = f64::from(inv_rn[r]);
            let dot: f64 = (0..8)
                .map(|c| f64::from(dy_rn[r * 8 + c]) * f64::from(w_rn[c]) * f64::from(x_rn[r * 8 + c]))
                .sum();
            let coeff = (dot / 8.0) * inv * inv;
            for c in 0..8 {
                let want_dx = inv * (f64::from(dy_rn[r * 8 + c]) * f64::from(w_rn[c]) - f64::from(x_rn[r * 8 + c]) * coeff);
                assert!((f64::from(got_dx[r * 8 + c]) - want_dx).abs() < 1e-4, "dX[{r},{c}] got={} want={want_dx}", got_dx[r * 8 + c]);
                dw_ref[c] += f64::from(dy_rn[r * 8 + c]) * f64::from(x_rn[r * 8 + c]) * inv;
            }
        }
        for c in 0..8 {
            assert!((f64::from(got_dw[c]) - dw_ref[c]).abs() < 1e-4, "dW[{c}] got={} want={}", got_dw[c], dw_ref[c]);
        }

        // 13. Device-agnostic tiled gated chunked recurrence forward (`seq_len=8, chunk=4, dk=4, dv=4`,
        //     non-zero `H_0`, emitting `H_chunks` entry-state tape, `a_tok[2] = -100.0` causal
        //     NaN-safety) verified against exact token-by-token f64 recurrence truth (`O`, `H_final`,
        //     `H_chunks`), then feeding the REAL compiled forward `H_chunks` directly into backward (#16).
        let rec_prog = rime_schedule::tile_graph::build_tiled_chunk_recurrence_fwd_with_options(
            "sched_tiled_chunk_rec_fwd_8x4x4",
            (8, 4, 4),
            4,
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            0.5,
            true,
            true,
            true,
        )
        .expect("build_tiled_chunk_recurrence_fwd_with_options valid");
        let l_rec = NvidiaPtxLowerer
            .lower_tiled(&rec_prog, &TargetSm::Sm103a)
            .expect("lower_tiled chunk recurrence");
        audit_protocol(
            &l_rec.kernel,
            &l_rec.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol tiled chunk recurrence");
        let q_rec: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.2 + 0.1).collect();
        let k_rec: Vec<f32> = (0..32).map(|i| ((i % 5) as f32 - 2.0) * 0.25 + 0.05).collect();
        let v_rec: Vec<f32> = (0..32).map(|i| ((i % 6) as f32 - 2.5) * 0.3).collect();
        let h0_rec: Vec<f32> = (0..16).map(|i| ((i % 5) as f32 - 2.0) * 0.125 + 0.075).collect();
        // Per-token negative log-decays (including -100.0 so upper-triangular g[i]-g[j] >= 100.0
        // exceeds ln(FLT_MAX) ≈ 88.72 and overflows expf to +inf if causal masking were not applied
        // before exp).
        let a_tok = [-0.2f32, -0.5, -100.0, -0.3, -0.4, -0.1, -0.6, -0.25];
        let mut g_cum = [0.0f32; 8];
        for ch in 0..2 {
            let mut acc = 0.0f64;
            for i in 0..4 {
                acc += f64::from(a_tok[ch * 4 + i]);
                g_cum[ch * 4 + i] = acc as f32;
            }
        }
        let out_rec = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_rec.kernel.body.stmts().expect("parse tiled chunk rec"),
            Some("smem_sched"),
            [1, 1, 1],
            [1, 1, 1],
            32,
            l_rec.smem_bytes,
            &buffer_params([
                "p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4",
                "p_ret_0", "p_ret_1", "p_ret_2",
            ]),
            vec![
                to_f32_bytes(&q_rec),
                to_f32_bytes(&k_rec),
                to_f32_bytes(&v_rec),
                to_f32_bytes(&g_cum),
                to_f32_bytes(&h0_rec),
                vec![0u8; 32 * 4],
                vec![0u8; 16 * 4],
                vec![0u8; 32 * 4],
            ],
        )
        .expect("run tiled gated chunk recurrence forward");
        let got_ro = read_f32s(&out_rec.buffers[5]);
        let got_rh = read_f32s(&out_rec.buffers[6]);
        let got_rhc = read_f32s(&out_rec.buffers[7]);
        let mut h_trace = vec![[0.0f64; 16]; 9];
        for i in 0..16 {
            h_trace[0][i] = f64::from(h0_rec[i]);
        }
        let mut o_ref = [0.0f64; 32];
        for t in 0..8 {
            let dec = f64::from(a_tok[t]).exp();
            for dk_i in 0..4 {
                for dv_i in 0..4 {
                    h_trace[t + 1][dk_i * 4 + dv_i] =
                        h_trace[t][dk_i * 4 + dv_i] * dec + f64::from(k_rec[t * 4 + dk_i]) * f64::from(v_rec[t * 4 + dv_i]);
                }
            }
            for dv_i in 0..4 {
                let mut acc = 0.0f64;
                for dk_i in 0..4 {
                    acc += f64::from(q_rec[t * 4 + dk_i]) * h_trace[t + 1][dk_i * 4 + dv_i];
                }
                o_ref[t * 4 + dv_i] = 0.5 * acc;
            }
        }
        for i in 0..32 {
            assert!(
                got_ro[i].is_finite() && (f64::from(got_ro[i]) - o_ref[i]).abs() < 1e-4,
                "chunk_rec O[{i}] got={} want={}",
                got_ro[i],
                o_ref[i]
            );
        }
        for i in 0..16 {
            assert!(
                got_rh[i].is_finite() && (f64::from(got_rh[i]) - h_trace[8][i]).abs() < 1e-4,
                "chunk_rec H[{i}] got={} want={}",
                got_rh[i],
                h_trace[8][i]
            );
            assert!(
                (f64::from(got_rhc[i]) - h_trace[0][i]).abs() < 1e-5
                    && (f64::from(got_rhc[16 + i]) - h_trace[4][i]).abs() < 1e-4,
                "chunk_rec H_chunks[{i}] mismatch"
            );
        }

        // 14. Legal 2-slot ring provenance witness lowered end-to-end through `NvidiaPtxLowerer`:
        //     slot 0 stages full 8-wide GMEM into SMEM view 2 for RmsNorm while slot 1 stages short
        //     7-wide GMEM into view 2 for Elementwise before either is consumed.
        let mut ring_att = BTreeMap::new();
        ring_att.insert(
            12,
            TileOpAttachment::Reduce(ReduceKind::RmsNorm {
                weight_view: None,
                inv_view: None,
                eps_bits: 1e-5f32.to_bits(),
            }),
        );
        let mut ring_rms_sched = KernelSchedule::uniform_single_role(
            "sched_2slot_ring_rms_and_tail_ew",
            KernelFamily::Reduction,
            LaunchVariant::Main,
            [1, 1, 1],
            32,
            vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Gmem, true),
            ],
            vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 4 * 8 * 4, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: Some(0), slot: 0, bytes: 4 * 8 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 4 * 8 * 4, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: Some(0), slot: 1, bytes: 4 * 8 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Reduce { src: 2, dst: 3, axis: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::elementwise(vec![2], 4, 0),
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 0 },
            ],
        );
        ring_rms_sched.barriers = vec![
            BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
            BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        ];
        ring_rms_sched.rings = vec![RingSpec {
            id: 0,
            space: MemorySpace::Smem,
            stages: 2,
            bytes_per_stage: 4 * 8 * 4,
            full_barrier: 0,
            empty_barrier: 1,
            producer_role: 0,
            consumer_role: 0,
        }];
        let ring_rms_prog = TiledProgram {
            schedule: ring_rms_sched,
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap { view_id: 0, global_shape: vec![4, 8], mappings: vec![] },
                ViewTileMap { view_id: 1, global_shape: vec![4, 7], mappings: vec![] },
                ViewTileMap { view_id: 3, global_shape: vec![4, 8], mappings: vec![] },
                ViewTileMap { view_id: 4, global_shape: vec![4, 8], mappings: vec![] },
            ],
            op_attachments: ring_att,
            physical_layout: None,
        };
        let l_ring_rms = NvidiaPtxLowerer
            .lower_tiled(&ring_rms_prog, &TargetSm::Sm103a)
            .expect("lower 2-slot ring RmsNorm + tail Elementwise");
        audit_protocol(
            &l_ring_rms.kernel,
            &l_ring_rms.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol 2-slot ring RmsNorm + tail Elementwise");

        // 15. Hardware tensor-core `mma.sync.aligned.m16n8k16` multi-warp (64t = 2 warps) BF16
        //     and F16 GEMM (`32x16x32`, tile `16x16x16`, grid `[2, 1, 1]`), odd-ring-layout
        //     alignment witnesses (`bytes_per_stage = 513` slot 1 + 1-byte `Bool[1]` prefix in slot 0),
        //     and regular + irregular 3D MoE grouped GEMM (`E=3, 16x16x16`, `E=3, 13x13x16`,
        //     `E=2, 13x11x19`) proving zero cross-expert tail bleeding and exact hardware `mma.sync`.
        let trunc_bf16 = |v: f32| -> f32 { bf16_to_f32(f32_to_bf16(v)) };
        let tc_gemm_prog = rime_schedule::tile_graph::build_tiled_gemm_program(
            "sched_tc_mma_bf16_32x16x32",
            (32, 16, 32),
            (16, 16, 16),
            ScalarDType::Bf16,
            MemorySpace::Smem,
            64,
            GridRemap::Identity,
            1,
        )
        .expect("BF16 tensor-core GEMM builds");
        let l_tc = NvidiaPtxLowerer
            .lower_tiled(&tc_gemm_prog, &TargetSm::Sm103a)
            .expect("lower BF16 tensor-core GEMM");
        assert!(
            l_tc.kernel
                .body
                .stmts()
                .expect("parse tc gemm")
                .iter()
                .any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: crate::codegen::inst::PtxInst::MmaSync { .. }, .. })),
            "BF16 16x16x16 Product must lower via hardware mma.sync"
        );
        audit_protocol(
            &l_tc.kernel,
            &l_tc.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol BF16 tensor-core GEMM");
        let a_tc: Vec<f32> = (0..32 * 32)
            .map(|i| trunc_bf16(((i % 7) as f32 - 3.0) * 0.25))
            .collect();
        let b_tc: Vec<f32> = (0..32 * 16)
            .map(|i| trunc_bf16(((i % 5) as f32 - 2.0) * 0.5))
            .collect();
        let out_tc = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_tc.kernel.body.stmts().expect("parse tc gemm"),
            Some("smem_sched"),
            [2, 1, 1],
            [1, 1, 1],
            64,
            l_tc.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_ret_0", ParamVal::Buf(2)),
            ],
            vec![bf16_bytes(&a_tc), bf16_bytes(&b_tc), vec![0u8; 32 * 16 * 4]],
        )
        .expect("run 2-CTA 64-thread BF16 mma.sync GEMM");
        let got_tc = read_f32s(&out_tc.buffers[2]);
        for r in 0..32 {
            for c in 0..16 {
                let want: f64 = (0..32)
                    .map(|k| f64::from(a_tc[r * 32 + k]) * f64::from(b_tc[k * 16 + c]))
                    .sum();
                assert!(
                    (f64::from(got_tc[r * 16 + c]) - want).abs() < 1e-3,
                    "tc mma BF16 C[{r},{c}] got={} want={want}",
                    got_tc[r * 16 + c]
                );
            }
        }

        let exec_tiled = |prog: &TiledProgram, bufs: Vec<Vec<u8>>| {
            let lowered = NvidiaPtxLowerer
                .lower_tiled(prog, &TargetSm::Sm103a)
                .unwrap_or_else(|e| panic!("lower_tiled {}: {e}", prog.schedule.name));
            audit_protocol(
                &lowered.kernel,
                &lowered.abi,
                NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
                0,
            )
            .unwrap_or_else(|e| panic!("audit_protocol {}: {e}", prog.schedule.name));
            let (mut n_args, mut n_rets) = (0usize, 0usize);
            let names: Vec<String> = prog
                .schedule
                .views
                .iter()
                .filter(|v| v.space == MemorySpace::Gmem)
                .map(|v| {
                    if v.is_output {
                        let i = n_rets;
                        n_rets += 1;
                        format!("p_ret_{i}")
                    } else {
                        let i = n_args;
                        n_args += 1;
                        format!("p_arg_{i}")
                    }
                })
                .collect();
            let params: Vec<(&str, ParamVal)> = names
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), ParamVal::Buf(i)))
                .collect();
            let smem = (lowered.smem_bytes > 0).then_some("smem_sched");
            crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().expect("parse tiled ptx"),
                smem,
                prog.schedule.grid,
                [1, 1, 1],
                prog.schedule.block[0],
                lowered.smem_bytes,
                &params,
                bufs,
            )
            .unwrap_or_else(|e| panic!("run {}: {e}", prog.schedule.name))
        };

        // P0 odd-ring-layout MMA alignment witnesses:
        // (a) `bytes_per_stage = 513`, `stages = 2`: slot 1 holds 512B BF16 `A [16, 16]`;
        // (b) `bytes_per_stage = 513`, `stages = 1`: 1-byte `Bool[1]` prefix in slot 0 followed by
        //     512B BF16 `A [16, 16]` in slot 0. Both must align physical ring slots identically for
        //     producer & consumer, pass `audit_protocol`, and compute exact `mma.sync` numerics!
        {
            let attach_ring = |mut s: KernelSchedule, stages: u32, arrivals: u32, bps: u64| -> TiledProgram {
                s.barriers = vec![
                    BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: arrivals, track_tx_bytes: true },
                    BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                ];
                s.rings = vec![RingSpec {
                    id: 0, space: MemorySpace::Smem, stages, bytes_per_stage: bps,
                    full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 0,
                }];
                TiledProgram::single_tile(s)
            };
            let odd_bps_prog = attach_ring(
                KernelSchedule::uniform_single_role(
                    "sched_tc_mma_odd_ring_bps513_slot1", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 32,
                    vec![
                        TensorView::row_major(0, ScalarDType::Bf16, vec![16, 16], &["m", "k"], MemorySpace::Gmem, false),
                        TensorView::row_major(1, ScalarDType::Bf16, vec![16, 16], &["m", "k"], MemorySpace::Gmem, false),
                        TensorView::row_major(2, ScalarDType::Bf16, vec![16, 8], &["k", "n"], MemorySpace::Gmem, false),
                        TensorView::row_major(3, ScalarDType::F32, vec![16, 8], &["m", "n"], MemorySpace::Gmem, true),
                        TensorView::row_major(4, ScalarDType::Bf16, vec![16, 16], &["m", "k"], MemorySpace::Smem, false),
                        TensorView::row_major(5, ScalarDType::Bf16, vec![16, 8], &["k", "n"], MemorySpace::Smem, false),
                    ],
                    vec![
                        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                        ScheduleOp::AsyncCopy { src: 2, dst: 5, ring: None, slot: 0, bytes: 16 * 8 * 2, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                        ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 512, masked_drain: false },
                        ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: Some(0), slot: 0, bytes: 512, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
                        ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 512, masked_drain: false },
                        ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 1, bytes: 512, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },
                        ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                        ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, phase: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 0 },
                        ScheduleOp::Product { lhs: 4, rhs: 5, acc: 3, m: 16, n: 8, k: 16, cta_group: 1, role: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 0 },
                    ],
                ),
                2, 1, 513,
            );
            let a0_ob = vec![0.0f32; 256];
            let a1_ob: Vec<f32> = (0..256).map(|i| trunc_bf16(((i % 7) as f32 - 3.0) * 0.25)).collect();
            let b_ob: Vec<f32> = (0..128).map(|i| trunc_bf16(((i % 5) as f32 - 2.0) * 0.5)).collect();
            let out_ob = exec_tiled(
                &odd_bps_prog,
                vec![bf16_bytes(&a0_ob), bf16_bytes(&a1_ob), bf16_bytes(&b_ob), vec![0u8; 16 * 8 * 4]],
            );
            let got_ob = read_f32s(&out_ob.buffers[3]);
            for r in 0..16 {
                for c in 0..8 {
                    let want: f64 = (0..16).map(|k| f64::from(a1_ob[r * 16 + k]) * f64::from(b_ob[k * 8 + c])).sum();
                    assert!((f64::from(got_ob[r * 8 + c]) - want).abs() < 1e-3, "bps=513 slot1 [{r},{c}] mismatch");
                }
            }

            let pfx1_views = vec![
                TensorView::row_major(0, ScalarDType::Bool, vec![1], &["f"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![16, 16], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![16, 8], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::Bool, vec![1], &["f"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![16, 8], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(5, ScalarDType::Bool, vec![1], &["f"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::Bf16, vec![16, 16], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(7, ScalarDType::Bf16, vec![16, 8], &["k", "n"], MemorySpace::Smem, false),
            ];
            let pfx1_prefill = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 7, ring: None, slot: 0, bytes: 16 * 8 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 1, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: Some(0), slot: 0, bytes: 1, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 512, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 6, ring: Some(0), slot: 0, bytes: 512, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
            ];
            let consume_slot0 = |phase: u8| {
                [
                    ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase },
                    ScheduleOp::RingAcquire { ring: 0, slot: 0, phase, for_producer: false, role: 0 },
                    ScheduleOp::AsyncCopy { src: 5, dst: 3, ring: None, slot: 0, bytes: 1, role: 0, multicast_mask: 0 },
                    ScheduleOp::Product { lhs: 6, rhs: 7, acc: 4, m: 16, n: 8, k: 16, cta_group: 1, role: 0 },
                    ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ]
            };
            let mut pfx1_ops = pfx1_prefill.clone();
            pfx1_ops.extend(consume_slot0(0));
            let pfx1_prog = attach_ring(
                KernelSchedule::uniform_single_role(
                    "sched_tc_mma_1byte_prefix_slot0", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 32,
                    pfx1_views.clone(),
                    pfx1_ops,
                ),
                1, 2, 513,
            );
            let out_p1 = exec_tiled(
                &pfx1_prog,
                vec![vec![1u8], bf16_bytes(&a1_ob), bf16_bytes(&b_ob), vec![0u8; 1], vec![0u8; 16 * 8 * 4]],
            );
            assert_eq!(out_p1.buffers[3], vec![1u8], "1B prefix Bool[1] must round-trip intact");
            assert_eq!(read_f32s(&out_p1.buffers[4]), got_ob, "1B-prefix BF16 MMA must match slot-1 MMA exactly");

            // (c) Reversed-order loop refill witness with DISTINCT refill data (`a1_ob` + `flag=1`
            //     in prefill `[Bool1, A512]`; distinct `a2_ob` + `flag=7` in `Loop(2)` reversed
            //     refill `[A512, Bool1]`), storing BOTH iterations into loop-mapped `[2, ...]`
            //     outputs and draining post-loop via wait/acquire/release ONLY (zero overwrite!).
            let mut lrf_views = pfx1_views;
            lrf_views.push(TensorView::row_major(8, ScalarDType::Bool, vec![1], &["f2"], MemorySpace::Gmem, false));
            lrf_views.push(TensorView::row_major(9, ScalarDType::Bf16, vec![16, 16], &["m", "k"], MemorySpace::Gmem, false));
            let mut lrf_ops = pfx1_prefill;
            lrf_ops.push(ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 });
            lrf_ops.extend(consume_slot0(0));
            lrf_ops.extend([
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 512, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 9, dst: 6, ring: Some(0), slot: 0, bytes: 512, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 1, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 8, dst: 5, ring: Some(0), slot: 0, bytes: 1, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 1 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: false, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
            ]);
            let mut loop_rev_fill = attach_ring(
                KernelSchedule::uniform_single_role(
                    "sched_tc_mma_loop_rev_fill_order", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 32,
                    lrf_views,
                    lrf_ops,
                ),
                1, 2, 513,
            );
            loop_rev_fill.tile_maps = vec![
                ViewTileMap {
                    view_id: 3,
                    global_shape: vec![2],
                    mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 1 }],
                },
                ViewTileMap {
                    view_id: 4,
                    global_shape: vec![32, 8],
                    mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 16 }],
                },
            ];
            let a2_ob: Vec<f32> = (0..256).map(|i| trunc_bf16(((i % 9) as f32 - 4.0) * 0.5 + 0.25)).collect();
            let out_lrf = exec_tiled(
                &loop_rev_fill,
                vec![
                    vec![1u8], bf16_bytes(&a1_ob), bf16_bytes(&b_ob),
                    vec![0u8; 2], vec![0u8; 32 * 8 * 4],
                    vec![7u8], bf16_bytes(&a2_ob),
                ],
            );
            assert_eq!(out_lrf.buffers[3], vec![1u8, 7u8], "iter 0 (prefill) & iter 1 (reversed refill) Bool must match distinct sources");
            let got_lrf_c = read_f32s(&out_lrf.buffers[4]);
            assert_eq!(&got_lrf_c[..128], got_ob.as_slice(), "iter 0 MMA must match prefill A1 @ B");
            for r in 0..16 {
                for c in 0..8 {
                    let want2: f64 = (0..16).map(|k| f64::from(a2_ob[r * 16 + k]) * f64::from(b_ob[k * 8 + c])).sum();
                    assert!(
                        (f64::from(got_lrf_c[128 + r * 8 + c]) - want2).abs() < 1e-3,
                        "iter 1 reversed-refill MMA [{r},{c}] got={} want={want2}",
                        got_lrf_c[128 + r * 8 + c]
                    );
                }
            }

            // (d) Independent sequential slot reuse: one 64 KiB ring slot holding 64 KiB A-only in
            //     generation 1 then 64 KiB B-only in generation 2 must pack each fill at offset 0
            //     (64 KiB ring, NOT 128 KiB union!) so 2x64 KiB base views + 64 KiB ring fit on Sm103a.
            let seq_64k = attach_ring(
                KernelSchedule::uniform_single_role(
                    "sched_seq_64k_ring_reuse_no_bloat", KernelFamily::Reduction, LaunchVariant::Main, [1, 1, 1], 256,
                    vec![
                        TensorView::row_major(0, ScalarDType::F32, vec![16384], &["n"], MemorySpace::Gmem, false),
                        TensorView::row_major(1, ScalarDType::F32, vec![16384], &["n"], MemorySpace::Gmem, false),
                        TensorView::row_major(2, ScalarDType::F32, vec![16384], &["n"], MemorySpace::Gmem, true),
                        TensorView::row_major(3, ScalarDType::F32, vec![16384], &["n"], MemorySpace::Gmem, true),
                        TensorView::row_major(4, ScalarDType::F32, vec![16384], &["n"], MemorySpace::Smem, false),
                        TensorView::row_major(5, ScalarDType::F32, vec![16384], &["n"], MemorySpace::Smem, false),
                    ],
                    vec![
                        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                        ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 65536, masked_drain: false },
                        ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: Some(0), slot: 0, bytes: 65536, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                        ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                        ScheduleOp::elementwise(vec![4], 4, 0),
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: true, role: 0 },
                        ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 65536, masked_drain: false },
                        ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: Some(0), slot: 0, bytes: 65536, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                        ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 1 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: false, role: 0 },
                        ScheduleOp::AsyncCopy { src: 4, dst: 2, ring: None, slot: 0, bytes: 65536, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 5, dst: 3, ring: None, slot: 0, bytes: 65536, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                    ],
                ),
                1, 1, 65536,
            );
            let first = to_f32_bytes(&vec![0.25; 16384]);
            let second = vec![0x22; 65536];
            let reused = exec_tiled(&seq_64k, vec![
                first.clone(), second.clone(), vec![0; 65536], vec![0; 65536],
            ]);
            assert_eq!(reused.buffers[2], first);
            assert_eq!(reused.buffers[3], second);

            // The ring stays acquired across both laps. The second lap must
            // consume the first lap's base write, not reread the held slot.
            let mut carried = seq_64k;
            let ops = &mut carried.schedule.ops;
            let update = ops.iter().position(|op| matches!(op,
                ScheduleOp::Elementwise { output: 4, .. }
            )).unwrap();
            ops.splice(update..=update, [
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::elementwise(vec![4, 4], 4, 0),
                ScheduleOp::LoopEnd { role: 0 },
            ]);
            let repeated = exec_tiled(&carried, vec![
                first, second.clone(), vec![0; 65536], vec![0; 65536],
            ]);
            assert_eq!(read_f32s(&repeated.buffers[2]), vec![1.0; 16384]);
            assert_eq!(repeated.buffers[3], second);

            // Negative backedge witness 1: loop refill omitting view 5 (`Bool1`) must fail `RingSlotConflict`.
            let mut bad_backedge = loop_rev_fill.clone();
            bad_backedge.schedule.barriers[0].expected_arrivals = 1;
            bad_backedge.schedule.ops.remove(19);
            bad_backedge.schedule.ops.remove(18);
            bad_backedge.schedule.ops.remove(4);
            bad_backedge.schedule.ops.insert(4, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 513, masked_drain: false });
            bad_backedge.schedule.ops.remove(6);
            assert!(matches!(
                NvidiaPtxLowerer.lower_tiled(&bad_backedge, &TargetSm::Sm103a),
                Err(ScheduleLowerError::OpContract(ScheduleContractError::RingSlotConflict { ring: 0, slot: 0, .. }))
            ));

            // Negative backedge witness 2: empty prefill (tx=0, no ring copy, reading Base(view 1))
            // followed by Loop(2) consuming empty slot 0 then refilling view 1 -> empty != {1} must fail!
            let empty_to_full = attach_ring(
                KernelSchedule::uniform_single_role(
                    "sched_empty_prefill_to_nonempty_loop_refill", KernelFamily::Reduction, LaunchVariant::Main, [1, 1, 1], 32,
                    vec![
                        TensorView::row_major(0, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, false),
                        TensorView::row_major(1, ScalarDType::F32, vec![4], &["n"], MemorySpace::Smem, false),
                        TensorView::row_major(2, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, true),
                    ],
                    vec![
                        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                        ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                        ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                        ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                        ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                        ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: true, role: 0 },
                        ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 16, masked_drain: false },
                        ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                        ScheduleOp::LoopEnd { role: 0 },
                        ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 1 },
                        ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: false, role: 0 },
                        ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                    ],
                ),
                1, 1, 16,
            );
            assert!(matches!(
                NvidiaPtxLowerer.lower_tiled(&empty_to_full, &TargetSm::Sm103a),
                Err(ScheduleLowerError::OpContract(ScheduleContractError::RingSlotConflict { ring: 0, slot: 0, .. }))
            ));
        }

        // F16 `transpose_lhs=true` (`A^T @ B`, 16x8x16, 32 threads) exercising BOTH `.f16.f16`
        // tensor-core `mma.sync` AND `.b16`+`mov.b32` pack path for transposed A + non-transposed B.
        let mut f16_tl_att = BTreeMap::new();
        f16_tl_att.insert(
            2,
            TileOpAttachment::Product {
                transpose_lhs: true,
                transpose_rhs: false,
            },
        );
        let f16_tl_prog = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "sched_tc_mma_f16_tl_16x8x16",
                KernelFamily::Gemm,
                LaunchVariant::Main,
                [1, 1, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F16, vec![16, 16], &["k", "m"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F16, vec![16, 8], &["k", "n"], MemorySpace::Gmem, false),
                    TensorView::row_major(2, ScalarDType::F32, vec![16, 8], &["m", "n"], MemorySpace::Gmem, true),
                    TensorView::row_major(3, ScalarDType::F16, vec![16, 16], &["k", "m"], MemorySpace::Smem, false),
                    TensorView::row_major(4, ScalarDType::F16, vec![16, 8], &["k", "n"], MemorySpace::Smem, false),
                ],
                vec![
                    ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 16 * 16 * 2, role: 0, multicast_mask: 0 },
                    ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 16 * 8 * 2, role: 0, multicast_mask: 0 },
                    ScheduleOp::Product { lhs: 3, rhs: 4, acc: 2, m: 16, n: 8, k: 16, cta_group: 1, role: 0 },
                ],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![],
            op_attachments: f16_tl_att,
            physical_layout: None,
        };
        let l_f16 = NvidiaPtxLowerer
            .lower_tiled(&f16_tl_prog, &TargetSm::Sm103a)
            .expect("lower F16 transpose_lhs mma.sync");
        assert!(
            l_f16
                .kernel
                .body
                .stmts()
                .expect("parse f16 tc")
                .iter()
                .any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: crate::codegen::inst::PtxInst::MmaSync { .. }, .. })),
            "F16 16x8x16 Product must lower via hardware mma.sync"
        );
        let a_f16: Vec<f32> = (0..256).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let b_f16: Vec<f32> = (0..128).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect();
        let a_f16_bytes: Vec<u8> = a_f16.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let b_f16_bytes: Vec<u8> = b_f16.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let out_f16 = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_f16.kernel.body.stmts().expect("parse f16 tc"),
            Some("smem_sched"),
            [1, 1, 1],
            [1, 1, 1],
            32,
            l_f16.smem_bytes,
            &[
                ("p_arg_0", ParamVal::Buf(0)),
                ("p_arg_1", ParamVal::Buf(1)),
                ("p_ret_0", ParamVal::Buf(2)),
            ],
            vec![a_f16_bytes, b_f16_bytes, vec![0u8; 16 * 8 * 4]],
        )
        .expect("run F16 transpose_lhs mma.sync");
        let got_f16 = read_f32s(&out_f16.buffers[2]);
        for r in 0..16 {
            for c in 0..8 {
                let want: f64 = (0..16)
                    .map(|k| f64::from(a_f16[k * 16 + r]) * f64::from(b_f16[k * 8 + c]))
                    .sum();
                assert!(
                    (f64::from(got_f16[r * 8 + c]) - want).abs() < 1e-4,
                    "tc mma F16 tl C[{r},{c}] got={} want={want}",
                    got_f16[r * 8 + c]
                );
            }
        }

        // Regular + irregular 3D MoE grouped GEMM (`E=3, 16x16x16` tb=true; `E=3, 13x13x16` tb=false;
        // `E=2, 13x11x19` tb=true): proves expert-local bounds (zero cross-expert bleed) on hardware `mma.sync`.
        for (label, (es, ms, ns, ks), tiles, tb) in [
            ("sched_tc_moe_reg_bf16", (3u32, 16usize, 16usize, 16usize), (16u32, 16u32, 16u32), true),
            ("sched_tc_moe_irr_nt_bf16", (3, 13, 13, 16), (16, 16, 16), false),
            ("sched_tc_moe_irr_tb_bf16", (2, 13, 11, 19), (16, 8, 16), true),
        ] {
            let moe_prog = rime_schedule::tile_graph::build_tiled_grouped_gemm_program(
                label,
                (es, ms as u64, ns as u64, ks as u64),
                tiles,
                ScalarDType::Bf16,
                MemorySpace::Smem,
                64,
                GridRemap::Identity,
                tb,
            )
            .expect("MoE grouped GEMM builds");
            let l_moe = NvidiaPtxLowerer
                .lower_tiled(&moe_prog, &TargetSm::Sm103a)
                .expect("lower MoE grouped GEMM");
            audit_protocol(
                &l_moe.kernel,
                &l_moe.abi,
                NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
                0,
            )
            .expect("audit_protocol MoE grouped GEMM");
            let a_moe: Vec<f32> = (0..es as usize * ms * ks)
                .map(|i| trunc_bf16(((i % 9) as f32 - 4.0) * 0.25))
                .collect();
            let b_moe: Vec<f32> = (0..es as usize * ns * ks)
                .map(|i| trunc_bf16(((i % 7) as f32 - 3.0) * 0.25))
                .collect();
            let out_moe = crate::codegen::machine::launch::try_run_ptx_stmts(
                l_moe.kernel.body.stmts().expect("parse moe gemm"),
                Some("smem_sched"),
                moe_prog.schedule.grid,
                [1, 1, 1],
                64,
                l_moe.smem_bytes,
                &[
                    ("p_arg_0", ParamVal::Buf(0)),
                    ("p_arg_1", ParamVal::Buf(1)),
                    ("p_ret_0", ParamVal::Buf(2)),
                ],
                vec![bf16_bytes(&a_moe), bf16_bytes(&b_moe), vec![0u8; es as usize * ms * ns * 4]],
            )
            .expect("run BF16 mma.sync MoE grouped GEMM");
            let got_moe = read_f32s(&out_moe.buffers[2]);
            for e in 0..es as usize {
                for r in 0..ms {
                    for c in 0..ns {
                        let want: f64 = (0..ks)
                            .map(|k| {
                                let av = f64::from(a_moe[(e * ms + r) * ks + k]);
                                let bv = if tb {
                                    f64::from(b_moe[(e * ns + c) * ks + k])
                                } else {
                                    f64::from(b_moe[(e * ks + k) * ns + c])
                                };
                                av * bv
                            })
                            .sum();
                        assert!(
                            (f64::from(got_moe[(e * ms + r) * ns + c]) - want).abs() < 1e-3,
                            "{label} E={e} C[{r},{c}] got={} want={want}",
                            got_moe[(e * ms + r) * ns + c]
                        );
                    }
                }
            }
        }

        // 16. Composed device-agnostic chunked gated recurrence forward -> backward (`LoopReverse(0)`,
        //     `8x4x4`, non-zero `H_0`, `a_tok[2] = -100.0`): feeds the REAL compiled forward kernel's
        //     emitted `H_chunks` buffer (`out_rec.buffers[7]`) straight into the backward kernel and
        //     verifies `dQ`, `dK`, `dV`, and `dH_0` against an independent f64 reverse-mode oracle.
        let rec_bwd_prog = rime_schedule::tile_graph::build_tiled_chunk_recurrence_bwd_program(
            "sched_tiled_chunk_rec_bwd_8x4x4",
            (8, 4, 4),
            4,
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            0.5,
            true,
        )
        .expect("build_tiled_chunk_recurrence_bwd_program valid");
        let l_rbwd = NvidiaPtxLowerer
            .lower_tiled(&rec_bwd_prog, &TargetSm::Sm103a)
            .expect("lower_tiled chunk recurrence backward");
        audit_protocol(
            &l_rbwd.kernel,
            &l_rbwd.abi,
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
            0,
        )
        .expect("audit_protocol tiled chunk recurrence backward");
        let do_rec: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.2 + 0.05).collect();
        let dhf_rec: Vec<f32> = (0..16).map(|i| ((i % 5) as f32 - 2.0) * 0.15 + 0.1).collect();
        let out_rbwd = crate::codegen::machine::launch::try_run_ptx_stmts(
            l_rbwd.kernel.body.stmts().expect("parse chunk rec bwd"),
            Some("smem_sched"),
            [1, 1, 1],
            [1, 1, 1],
            32,
            l_rbwd.smem_bytes,
            &backward_params,
            vec![
                to_f32_bytes(&q_rec),
                to_f32_bytes(&k_rec),
                to_f32_bytes(&v_rec),
                to_f32_bytes(&do_rec),
                out_rec.buffers[7].clone(),
                to_f32_bytes(&dhf_rec),
                to_f32_bytes(&g_cum),
                vec![0u8; 32 * 4],
                vec![0u8; 32 * 4],
                vec![0u8; 32 * 4],
                vec![0u8; 16 * 4],
            ],
        )
        .expect("run composed tiled chunk recurrence backward");
        // Exact token-by-token reverse-mode autograd in f64:
        let mut dh_cur = [0.0f64; 16];
        for i in 0..16 {
            dh_cur[i] = f64::from(dhf_rec[i]);
        }
        let mut dq_ref = [0.0f64; 32];
        let mut dk_ref = [0.0f64; 32];
        let mut dv_ref = [0.0f64; 32];
        for t in (0..8).rev() {
            for dk_i in 0..4 {
                let mut dq_acc = 0.0f64;
                for dv_i in 0..4 {
                    let g_o = 0.5 * f64::from(do_rec[t * 4 + dv_i]);
                    dq_acc += g_o * h_trace[t + 1][dk_i * 4 + dv_i];
                    dh_cur[dk_i * 4 + dv_i] += g_o * f64::from(q_rec[t * 4 + dk_i]);
                }
                dq_ref[t * 4 + dk_i] = dq_acc;
            }
            for dk_i in 0..4 {
                let mut acc = 0.0f64;
                for dv_i in 0..4 {
                    acc += dh_cur[dk_i * 4 + dv_i] * f64::from(v_rec[t * 4 + dv_i]);
                }
                dk_ref[t * 4 + dk_i] = acc;
            }
            for dv_i in 0..4 {
                let mut acc = 0.0f64;
                for dk_i in 0..4 {
                    acc += dh_cur[dk_i * 4 + dv_i] * f64::from(k_rec[t * 4 + dk_i]);
                }
                dv_ref[t * 4 + dv_i] = acc;
            }
            let dec = f64::from(a_tok[t]).exp();
            for v in &mut dh_cur {
                *v *= dec;
            }
        }
        let got_rb_dq = read_f32s(&out_rbwd.buffers[7]);
        let got_rb_dk = read_f32s(&out_rbwd.buffers[8]);
        let got_rb_dv = read_f32s(&out_rbwd.buffers[9]);
        let got_rb_dh0 = read_f32s(&out_rbwd.buffers[10]);
        for i in 0..32 {
            assert!(got_rb_dq[i].is_finite() && (f64::from(got_rb_dq[i]) - dq_ref[i]).abs() < 1e-4, "rec_bwd dQ[{i}] got={} want={}", got_rb_dq[i], dq_ref[i]);
            assert!(got_rb_dk[i].is_finite() && (f64::from(got_rb_dk[i]) - dk_ref[i]).abs() < 1e-4, "rec_bwd dK[{i}] got={} want={}", got_rb_dk[i], dk_ref[i]);
            assert!(got_rb_dv[i].is_finite() && (f64::from(got_rb_dv[i]) - dv_ref[i]).abs() < 1e-4, "rec_bwd dV[{i}] got={} want={}", got_rb_dv[i], dv_ref[i]);
        }
        for i in 0..16 {
            assert!(got_rb_dh0[i].is_finite() && (f64::from(got_rb_dh0[i]) - dh_cur[i]).abs() < 1e-4, "rec_bwd dH0[{i}] got={} want={}", got_rb_dh0[i], dh_cur[i]);
        }

        // 17. FlashAttention forward + backward unified natural-log bias & `-inf`-exclusion witnesses:
        //     (a) All-masked first KV tile + `-f32::MAX` bias on visible key 2 (with NaN biases on masked keys);
        //     (b) Paired forward -> backward bias parity (`bias = [0, 1]`, `QK = 0` -> exact `P = [1/(1+e), e/(1+e)]` and paired `dV`);
        //     (c) Bias-only (NO mask!) `[-inf, -inf]` first tile + `[-f32::MAX, -inf]` second tile
        //         composed forward -> backward (verifies `-inf` exclusion in forward M/L/O AND backward `vis_view`!).
        let fa_m_prog = rime_schedule::tile_graph::build_tiled_flash_attention_masked_program(
            "sched_tiled_fa_fwd_allmasked_tile_and_minbias",
            (2, 4, 2), (2, 2), ScalarDType::F32, MemorySpace::Smem, 32, GridRemap::Identity, 1.0, true, true,
        )
        .expect("masked/biased FA fwd valid");
        let out_fam = exec_tiled(
            &fa_m_prog,
            vec![
                to_f32_bytes(&[0.0; 4]),
                to_f32_bytes(&[0.0; 8]),
                to_f32_bytes(&[9.0, 9.0, 8.0, 8.0, 2.5, -1.25, 7.0, 7.0]),
                vec![0u8; 16], vec![0u8; 8], vec![0u8; 8],
                to_f32_bytes(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                to_f32_bytes(&[f32::NAN, f32::NEG_INFINITY, -f32::MAX, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN]),
            ],
        );
        assert_eq!(read_f32s(&out_fam.buffers[3]), [2.5, -1.25, 0.0, 0.0]);
        assert_eq!(read_f32s(&out_fam.buffers[5]), [1.0, 0.0]);
        assert_eq!(read_f32s(&out_fam.buffers[4]), [-f32::MAX, f32::NEG_INFINITY]);

        // (b) Paired forward -> backward natural-log bias parity (`bias = [0, 1]`, `QK = 0`):
        let fa_bp_fwd = rime_schedule::tile_graph::build_tiled_flash_attention_masked_program(
            "sched_fa_paired_bias_fwd", (1, 2, 2), (1, 2), ScalarDType::F32, MemorySpace::Smem, 32, GridRemap::Identity, 1.0, false, true,
        ).expect("paired bias fwd builds");
        let fa_bp_bwd = rime_schedule::tile_graph::build_tiled_flash_attention_bwd_program(
            "sched_fa_paired_bias_bwd", (1, 2, 2), (1, 2), ScalarDType::F32, MemorySpace::Smem, 32, GridRemap::Identity, 1.0, false, true,
        ).expect("paired bias bwd builds");
        let (bias_01, v_01, do_01) = ([0.0f32, 1.0], [1.0f32, 0.0, 0.0, 1.0], [2.0f32, -3.0]);
        let out_bpf = exec_tiled(
            &fa_bp_fwd,
            vec![to_f32_bytes(&[0.0; 2]), to_f32_bytes(&[0.0; 4]), to_f32_bytes(&v_01), vec![0u8; 8], vec![0u8; 4], vec![0u8; 4], to_f32_bytes(&bias_01)],
        );
        let (m_01, l_01, o_01) = (read_f32s(&out_bpf.buffers[4])[0], read_f32s(&out_bpf.buffers[5])[0], read_f32s(&out_bpf.buffers[3]));
        let (p0_want, p1_want) = (1.0f64 / (1.0 + std::f64::consts::E), std::f64::consts::E / (1.0 + std::f64::consts::E));
        assert!((f64::from(o_01[0] / l_01) - p0_want).abs() < 1e-5 && (f64::from(o_01[1] / l_01) - p1_want).abs() < 1e-5);
        let out_bpb = exec_tiled(
            &fa_bp_bwd,
            vec![to_f32_bytes(&[0.0; 2]), to_f32_bytes(&[0.0; 4]), to_f32_bytes(&v_01), to_f32_bytes(&do_01), to_f32_bytes(&[m_01 + l_01.ln()]), to_f32_bytes(&bias_01), vec![0u8; 8], vec![0u8; 16], vec![0u8; 16], vec![0u8; 4]],
        );
        let dv_01 = read_f32s(&out_bpb.buffers[8]);
        assert!((f64::from(dv_01[0]) - p0_want * 2.0).abs() < 1e-4 && (f64::from(dv_01[1]) - p0_want * -3.0).abs() < 1e-4);
        assert!((f64::from(dv_01[2]) - p1_want * 2.0).abs() < 1e-4 && (f64::from(dv_01[3]) - p1_want * -3.0).abs() < 1e-4);

        // (c) Bias-only (NO mask!) `[-inf, -inf]` first tile + `[-f32::MAX, -inf]` second tile
        //     composed forward -> backward: `-inf` excluded in BOTH forward AND backward `vis_view`!
        let fa_bo_fwd = rime_schedule::tile_graph::build_tiled_flash_attention_masked_program(
            "sched_fa_biasonly_ninf_fwd", (1, 4, 2), (1, 2), ScalarDType::F32, MemorySpace::Smem, 32, GridRemap::Identity, 1.0, false, true,
        ).expect("bias-only fwd builds");
        let fa_bo_bwd = rime_schedule::tile_graph::build_tiled_flash_attention_bwd_program(
            "sched_fa_biasonly_ninf_bwd", (1, 4, 2), (1, 2), ScalarDType::F32, MemorySpace::Smem, 32, GridRemap::Identity, 1.0, false, true,
        ).expect("bias-only bwd builds");
        let v_bo = [9.0f32, 9.0, 8.0, 8.0, 2.5, -1.25, 7.0, 7.0];
        let bias_bo = [f32::NEG_INFINITY, f32::NEG_INFINITY, -f32::MAX, f32::NEG_INFINITY];
        let do_bo = [1.5f32, -2.0];
        let out_bof = exec_tiled(
            &fa_bo_fwd,
            vec![to_f32_bytes(&[0.0; 2]), to_f32_bytes(&[0.0; 8]), to_f32_bytes(&v_bo), vec![0u8; 8], vec![0u8; 4], vec![0u8; 4], to_f32_bytes(&bias_bo)],
        );
        let (m_bo, l_bo) = (read_f32s(&out_bof.buffers[4])[0], read_f32s(&out_bof.buffers[5])[0]);
        assert_eq!(read_f32s(&out_bof.buffers[3]), [2.5, -1.25]);
        assert_eq!((m_bo, l_bo), (-f32::MAX, 1.0));
        let out_bob = exec_tiled(
            &fa_bo_bwd,
            vec![to_f32_bytes(&[0.0; 2]), to_f32_bytes(&[0.0; 8]), to_f32_bytes(&v_bo), to_f32_bytes(&do_bo), to_f32_bytes(&[m_bo + l_bo.ln()]), to_f32_bytes(&bias_bo), vec![0u8; 8], vec![0u8; 32], vec![0u8; 32], vec![0u8; 4]],
        );
        assert_eq!(read_f32s(&out_bob.buffers[6]), [0.0, 0.0], "bias-only singleton dQ must be bit-exact 0.0");
        assert_eq!(read_f32s(&out_bob.buffers[7]), [0.0; 8], "bias-only singleton dK must be bit-exact 0.0");
        assert_eq!(read_f32s(&out_bob.buffers[8]), [0.0, 0.0, 0.0, 0.0, 1.5, -2.0, 0.0, 0.0]);
        assert_eq!(read_f32s(&out_bob.buffers[9]), [6.25], "bias-only singleton D must be exact dP[2]");
    }


    #[test]
    fn tiled_product_swizzled_fused_2cta_ts_release_and_pipelined_ring() {
        use crate::codegen::inst::{Space, Tcgen05A};
        use rime_schedule::ir::{BarrierSpec, RingSpec, RoleKind, RoleSpec};
        use rime_schedule::tile_graph::{
            TileDimMap, build_tiled_flash_attention_bwd_program,
            build_tiled_flash_attention_masked_program, build_tiled_gemm_program,
        };

        let check_release_before_global_store = |stmts: &[PtxStmt], expect_cluster: bool, tag: &str| {
            let last_ld = stmts
                .iter()
                .rposition(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Ld { .. }, .. }))
                .unwrap_or_else(|| panic!("{tag}: missing Tcgen05Ld"));
            let first_st = stmts
                .iter()
                .position(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, .. }, .. }))
                .unwrap_or_else(|| panic!("{tag}: missing global Store"));
            assert!(last_ld < first_st, "{tag}: all Tcgen05Ld must precede global Store");
            let has_rel = stmts[last_ld..first_st].iter().any(|s| {
                if expect_cluster {
                    matches!(s, PtxStmt::Op { inst: PtxInst::ClusterWait, .. })
                } else {
                    matches!(s, PtxStmt::Op { inst: PtxInst::BarSync { .. }, .. })
                }
            });
            assert!(has_rel, "{tag}: ReleaseBeforeStore must emit TMEM release barrier before global stores");
        };

        // 1. Swizzled B128/B64 + Fused in-place K-loop + vectorized x32 TMEM drain + v4 stores.
        for (target, k_total, tile_k, threads) in [
            (TargetSm::Sm103a, 128u64, 64u32, 128u32),
            (TargetSm::Sm90a, 64u64, 32u32, 256u32),
        ] {
            let prog = build_tiled_gemm_program(
                "fused_swiz_gemm", (128, 64, k_total), (128, 64, tile_k),
                ScalarDType::Bf16, MemorySpace::Smem, threads, GridRemap::Identity, 1,
            ).unwrap();
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &target).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(target).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(lowered.smem_bytes < 56 * 1024, "{target}: dead SMEM accumulators must be elided (got {})", lowered.smem_bytes);
            if target == TargetSm::Sm103a {
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Ld { dst, .. }, .. } if dst.len() == 16)));
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() == 4)));
            } else {
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::WgmmaMma { .. }, .. })));
            }
            let kt = k_total as usize;
            let a: Vec<f32> = (0..128 * kt).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..kt * 64).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], threads,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 128 * 64 * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for r in 0..128 {
                for c in 0..64 {
                    let want: f32 = (0..kt).map(|k| a[r * kt + k] * b[k * 64 + c]).sum();
                    assert_eq!(got[r * 64 + c], want, "{target} fused GEMM ({r},{c})");
                }
            }
        }

        // 2. Blackwell cta_group::2 paired 2-CTA split-B GEMM (both tr=false and tr=true) +
        //    DrainMode::ReleaseBeforeStore + negative split-B escape/multi-atom rejections.
        for tr_b in [false, true] {
            let b_tile = if tr_b { vec![32, 64] } else { vec![64, 32] };
            let b_gshape = vec![64, 64];
            let b_axis = usize::from(!tr_b);
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, b_tile.clone(), &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, b_tile, &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 64 * 32 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 64, k: 64, cta_group: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 128 * 64 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 2, role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "paired_2cta_gemm_rbs", KernelFamily::Gemm, LaunchVariant::Main, [2, 1, 1], 128, views, ops,
            );
            sched.cluster = [2, 1, 1];
            sched.cta_group = 2;
            let mut atts = BTreeMap::new();
            if tr_b {
                atts.insert(3, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
            }
            atts.insert(4, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![256, 64], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                    ViewTileMap { view_id: 1, global_shape: b_gshape, mappings: vec![TileDimMap { axis: b_axis, source: TileIndexSource::Grid(GridAxis::X), step: 32 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![256, 64], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                ],
                op_attachments: atts,
                physical_layout: None,
            };
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Mma { group: 2, .. }, .. })));
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Commit { group: 2, peers: Some(_), .. }, .. })));
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Ld { dst, .. }, .. } if dst.len() == 64)));
            check_release_before_global_store(stmts, true, "paired_2cta");
            let a: Vec<f32> = (0..256 * 64).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
            let b: Vec<f32> = (0..64 * 64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [2, 1, 1], [2, 1, 1], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 256 * 64 * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for r in 0..256 {
                for c in 0..64 {
                    let want: f32 = if tr_b {
                        (0..64).map(|k| a[r * 64 + k] * b[c * 64 + k]).sum()
                    } else {
                        (0..64).map(|k| a[r * 64 + k] * b[k * 64 + c]).sum()
                    };
                    assert_eq!(got[r * 64 + c], want, "2-CTA GEMM tr_b={tr_b} ({r},{c})");
                }
            }
        }
        // Positive 2-CTA split-B witnesses: M=64/CTA (Layout B, 128x64) AND M=128/CTA multi-atom N=384 (256x384)!
        for (pair_m, pair_n, pair_k) in [(64u64, 64u64, 32u64), (128, 384, 64)] {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![pair_m, pair_k], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![pair_k, pair_n / 2], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![pair_m, pair_n], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![pair_m, pair_k], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![pair_k, pair_n / 2], &["k", "n"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: pair_m * pair_k * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: pair_k * (pair_n / 2) * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 2, m: pair_m as u32, n: pair_n as u32, k: pair_k as u32, cta_group: 2, role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "pair_2cta_ext", KernelFamily::Gemm, LaunchVariant::Main, [2, 1, 1], 128, views, ops,
            );
            sched.cluster = [2, 1, 1];
            sched.cta_group = 2;
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![pair_m * 2, pair_k], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: pair_m }] },
                    ViewTileMap { view_id: 1, global_shape: vec![pair_k, pair_n], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: pair_n / 2 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![pair_m * 2, pair_n], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: pair_m }] },
                ],
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            };
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let (pm, pn, pk) = ((pair_m * 2) as usize, pair_n as usize, pair_k as usize);
            let a: Vec<f32> = (0..pm * pk).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..pk * pn).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; pm * pn * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, pair_m as usize - 1, pair_m as usize, pm - 1] {
                for c in [0usize, 1, 95, 96, pn / 2 - 1, pn / 2, pn - 1].into_iter().filter(|&c| c < pn) {
                    let want: f32 = (0..pk).map(|k| a[r * pk + k] * b[k * pn + c]).sum();
                    assert_eq!(got[r * pn + c], want, "2-CTA ({pair_m}x{pair_n}) at ({r},{c})");
                }
            }
        }

        // 3. Blackwell TS-form Tcgen05A::Tmem (`P -> TMEM` via tcgen05.st.x8 -> TS `P @ V -> O` -> ReleaseBeforeStore).
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 32], &["q", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![32, 64], &["k", "d"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 64], &["q", "d"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![128, 32], &["q", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![128, 32], &["q", "k"], MemorySpace::Tmem, false),
                TensorView::row_major(5, ScalarDType::Bf16, vec![32, 64], &["k", "d"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![128, 64], &["q", "d"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 128, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128 * 32 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 3, dst: 4, ring: None, slot: 0, bytes: 128 * 32 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: None, slot: 0, bytes: 32 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 4, rhs: 5, acc: 6, m: 128, n: 64, k: 32, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 2, ring: None, slot: 0, bytes: 128 * 64 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 128, cta_group: 1, role: 0 },
            ];
            let sched = KernelSchedule::uniform_single_role(
                "ts_tmem_pv", KernelFamily::Attention, LaunchVariant::Main, [1; 3], 128, views, ops,
            );
            let mut prog = TiledProgram::single_tile(sched);
            prog.op_attachments.insert(5, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05St { src, .. }, .. } if src.len() == 8)));
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Mma { a: Tcgen05A::Tmem(_), .. }, .. })));
            check_release_before_global_store(stmts, false, "ts_tmem_pv");
            let p: Vec<f32> = (0..128 * 32).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let v: Vec<f32> = (0..32 * 64).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&p), bf16_bytes(&v), vec![0u8; 128 * 64 * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for r in 0..128 {
                for c in 0..64 {
                    let want: f32 = (0..32).map(|k| p[r * 32 + k] * v[k * 64 + c]).sum();
                    assert_eq!(got[r * 64 + c], want, "TS P@V ({r},{c})");
                }
            }
        }

        // 4. Pipelined 2-stage cp.async ring lookahead + disjoint warp-role per-role cp.async FIFO.
        {
            let a_bytes = 64 * 32 * 2u64;
            let b_bytes = 32 * 32 * 2u64;
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 32], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 32], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![32, 32], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![64, 32], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![64, 32], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(5, ScalarDType::Bf16, vec![64, 32], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::Bf16, vec![32, 32], &["k", "n"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 6, ring: None, slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: a_bytes, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: a_bytes, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: Some(0), slot: 1, bytes: a_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 5, rhs: 6, acc: 3, m: 64, n: 32, k: 32, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 5, rhs: 6, acc: 4, m: 64, n: 32, k: 32, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "pipelined_ring_cp_async", KernelFamily::Gemm, LaunchVariant::Main, [1; 3], 128, views, ops,
            );
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            sched.rings.push(RingSpec {
                id: 0, space: MemorySpace::Smem, stages: 2, bytes_per_stage: a_bytes,
                full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 0,
            });
            let lowered = NvidiaPtxLowerer.lower(&sched, &TargetSm::Sm90a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::CpAsyncWait { pending: 1 }, .. })));
            let a0: Vec<f32> = (0..64 * 32).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let a1: Vec<f32> = a0.iter().map(|&v| -v).collect();
            let b: Vec<f32> = (0..32 * 32).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0", "p_ret_1"]),
                vec![bf16_bytes(&a0), bf16_bytes(&a1), bf16_bytes(&b), vec![0u8; 64 * 32 * 4], vec![0u8; 64 * 32 * 4]],
            ).unwrap();
            let c0 = read_f32s(&run.buffers[3]);
            let c1 = read_f32s(&run.buffers[4]);
            for r in 0..64 {
                for c in 0..32 {
                    let want: f32 = (0..32).map(|k| a0[r * 32 + k] * b[k * 32 + c]).sum();
                    assert_eq!(c0[r * 32 + c], want, "ring slot0 ({r},{c})");
                    assert_eq!(c1[r * 32 + c], -want, "ring slot1 ({r},{c})");
                }
            }
        }

        // 5. Real multi-tile FlashAttention fwd + bwd: fused K-loop MUST NOT corrupt
        //    OnlineSoftmax(acc_view=Some(acc_s)) or share scratch TMEM/WGMMA across QK & PV
        //    even when `acc_s` has an explicit pre-loop `GenericStore`.
        {
            let mut fwd = build_tiled_flash_attention_masked_program(
                "fa_no_clobber", (128, 128, 64), (128, 64),
                ScalarDType::Bf16, MemorySpace::Smem, 128, GridRemap::Identity, 1.0 / 8.0, false, false,
            ).unwrap();
            fwd.schedule.ops.insert(0, ScheduleOp::GenericStore { dst: 13, space: MemorySpace::Smem, role: 0 });
            fwd.schedule.ops.insert(1, ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
            fwd.op_attachments = fwd.op_attachments.into_iter().map(|(k, v)| (k + 2, v)).collect();
            let lowered = NvidiaPtxLowerer.lower_tiled(&fwd, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let q = vec![0.0f32; 128 * 64];
            let kt = vec![0.0f32; 64 * 128];
            let v = vec![1.0f32; 128 * 64];
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0", "p_ret_1", "p_ret_2"]),
                vec![
                    bf16_bytes(&q), bf16_bytes(&kt), bf16_bytes(&v),
                    vec![0u8; 128 * 64 * 4], vec![0u8; 128 * 4], vec![0u8; 128 * 4],
                ],
            ).unwrap();
            let got_o = read_f32s(&run.buffers[3]);
            let got_l = read_f32s(&run.buffers[5]);
            for (idx, &val) in got_o.iter().enumerate() {
                let norm = val / got_l[idx / 64];
                assert!((val - 128.0).abs() < 1e-3 && (norm - 1.0).abs() < 1e-4, "FA fwd tile {idx}: O={val}, L={}", got_l[idx / 64]);
            }

            // Multi-tile FlashAttention backward at tile_q=128, tile_kv=32, seq_kv=64 (fits Sm103a
            // SMEM and exercises tcgen05 on dQ=dS@K) with exact closed-form nonzero dQ, dK, dV, D!
            let bwd = build_tiled_flash_attention_bwd_program(
                "fa_bwd_no_clobber", (128, 64, 64), (128, 32),
                ScalarDType::Bf16, MemorySpace::Smem, 128, GridRemap::Identity, 1.0 / 8.0, false, false,
            ).unwrap();
            let lowered_bwd = NvidiaPtxLowerer.lower_tiled(&bwd, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered_bwd.kernel, &lowered_bwd.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let mut qb = vec![0.0f32; 128 * 64];
            let mut dob = vec![0.0f32; 128 * 64];
            for i in 0..128 {
                qb[i * 64] = 1.0;
                dob[i * 64] = 1.0;
            }
            let mut kb = vec![0.0f32; 64 * 64];
            let mut vb = vec![1.0f32; 64 * 64];
            for j in 32..64 {
                kb[j * 64] = 4.0;
                for d in 0..64 { vb[j * 64 + d] = 2.0; }
            }
            let z = 32.0f32 + 32.0f32 * (0.5f32).exp();
            let lse = vec![z.ln(); 128];
            let p0 = 1.0 / z;
            let p1 = (0.5f32).exp() / z;
            let d_row = 32.0 * p0 * 1.0 + 32.0 * p1 * 2.0;
            let ds0_b = bf16_to_f32(f32_to_bf16(0.125 * p0 * (1.0 - d_row)));
            let ds1_b = bf16_to_f32(f32_to_bf16(0.125 * p1 * (2.0 - d_row)));
            let p0_b = bf16_to_f32(f32_to_bf16(p0));
            let p1_b = bf16_to_f32(f32_to_bf16(p1));
            let want_dq0 = 32.0 * ds1_b * 4.0;
            let want_dk0 = 128.0 * ds0_b;
            let want_dk1 = 128.0 * ds1_b;
            let want_dv0 = 128.0 * p0_b;
            let want_dv1 = 128.0 * p1_b;
            assert!(want_dq0.abs() > 1e-2 && want_dk0.abs() > 1e-2 && want_dv1.abs() > 1e-2);
            let run_bwd = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered_bwd.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered_bwd.smem_bytes,
                &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_ret_0", "p_ret_1", "p_ret_2", "p_ret_3"]),
                vec![
                    bf16_bytes(&qb), bf16_bytes(&kb), bf16_bytes(&vb), bf16_bytes(&dob), to_f32_bytes(&lse),
                    vec![0u8; 128 * 64 * 4], vec![0u8; 64 * 64 * 4], vec![0u8; 64 * 64 * 4], vec![0u8; 128 * 4],
                ],
            ).unwrap();
            let got_dq = read_f32s(&run_bwd.buffers[5]);
            let got_dk = read_f32s(&run_bwd.buffers[6]);
            let got_dv = read_f32s(&run_bwd.buffers[7]);
            let got_d = read_f32s(&run_bwd.buffers[8]);
            for i in 0..128 {
                assert!((got_dq[i * 64] - want_dq0).abs() < 2e-3, "FA bwd dQ[{i},0]: got {}, want {want_dq0}", got_dq[i * 64]);
                assert!((got_d[i] - d_row).abs() < 2e-3, "FA bwd D[{i}]: got {}, want {d_row}", got_d[i]);
            }
            for j in 0..64 {
                let wdk = if j < 32 { want_dk0 } else { want_dk1 };
                let wdv = if j < 32 { want_dv0 } else { want_dv1 };
                assert!((got_dk[j * 64] - wdk).abs() < 2e-3, "FA bwd dK[{j},0]: got {}, want {wdk}", got_dk[j * 64]);
                assert!((got_dv[j * 64] - wdv).abs() < 2e-3, "FA bwd dV[{j},0]: got {}, want {wdv}", got_dv[j * 64]);
            }
        }

        // 6. ReleaseBeforeStore for N > 128 (128x192 F32 via SMEM staging) AND fragmented TMEM slice.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 32], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![32, 192], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 192], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![128, 32], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![32, 192], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 192], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128 * 32 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 32 * 192 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 192, k: 32, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 128 * 192 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
            ];
            let mut prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
                "rbs_wide_192", KernelFamily::Gemm, LaunchVariant::Main, [1; 3], 128, views, ops,
            ));
            prog.op_attachments.insert(4, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            check_release_before_global_store(stmts, false, "rbs_wide_192");
            let a: Vec<f32> = (0..128 * 32).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect();
            let b: Vec<f32> = (0..32 * 192).map(|i| ((i % 3) as f32 - 1.0) * 0.5).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 128 * 192 * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for r in 0..128 {
                for c in 0..192 {
                    let want: f32 = (0..32).map(|k| a[r * 32 + k] * b[k * 192 + c]).sum();
                    assert_eq!(got[r * 192 + c], want, "rbs_wide_192 ({r},{c})");
                }
            }
        }
        {
            // Fragmented TMEM slice (`[0..32) U [64..96)`) with ReleaseBeforeStore.
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![128, 4], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![4, 48], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 48], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![128, 48], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 1, columns: 32, cta_group: 1, role: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 2, columns: 64, cta_group: 1, role: 0 },
                ScheduleOp::Product { lhs: 0, rhs: 1, acc: 3, m: 128, n: 48, k: 4, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 3, dst: 2, ring: None, slot: 0, bytes: 128 * 48 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 2, columns: 64, cta_group: 1, role: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 1, columns: 32, cta_group: 1, role: 0 },
            ];
            let mut prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
                "rbs_frag_48", KernelFamily::Gemm, LaunchVariant::Main, [1; 3], 128, views, ops,
            ));
            prog.op_attachments.insert(5, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            check_release_before_global_store(stmts, false, "rbs_frag_48");
            let a = vec![1.0f32; 128 * 4];
            let b: Vec<f32> = (0..4 * 48).map(|i| (i % 7) as f32).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![to_f32_bytes(&a), to_f32_bytes(&b), vec![0u8; 128 * 48 * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for c in 0..48 {
                let want: f32 = (0..4).map(|k| b[k * 48 + c]).sum();
                assert_eq!(got[c], want, "rbs_frag_48 col {c}");
            }
        }

        // 7. Explicit ProductAccum (`16 + 32 = 48` across 2 K-tiles) on Sm103a, Sm90a, and Sm80 (mma.sync),
        //    plus rejection outside any loop.
        for (target, m, threads) in [
            (TargetSm::Sm103a, 128u64, 128u32),
            (TargetSm::Sm90a, 64, 128),
            (TargetSm::Sm80, 64, 128),
        ] {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![m, 16], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![16, 16], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![m, 16], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![m, 16], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![16, 16], &["k", "n"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: m * 16 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 16 * 16 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 2, m: m as u32, n: 16, k: 16, cta_group: 1, role: 0 },
                ScheduleOp::LoopEnd { role: 0 },
            ];
            let mut atts = BTreeMap::new();
            atts.insert(3, TileOpAttachment::ProductAccum {
                transpose_lhs: false, transpose_rhs: false, accumulate_after_first: true, defer_wait: true,
            });
            let prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "explicit_pa", KernelFamily::Gemm, LaunchVariant::Main, [1; 3], threads, views, ops,
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![m, 32], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 16 }] },
                    ViewTileMap { view_id: 1, global_shape: vec![32, 16], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 16 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![m, 16], mappings: vec![] },
                ],
                op_attachments: atts,
                physical_layout: None,
            };
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &target).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(target).unwrap(), 0).unwrap();
            // Tile 0: A=1, B=1 -> 16; Tile 1: A=2, B=1 -> 32; sum = 48.
            let mut a = vec![0.0f32; (m as usize) * 32];
            for r in 0..m as usize {
                for k in 0..16 { a[r * 32 + k] = 1.0; }
                for k in 16..32 { a[r * 32 + k] = 2.0; }
            }
            let b = vec![1.0f32; 32 * 16];
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], threads,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; (m as usize) * 16 * 4]],
            ).unwrap();
            for &val in &read_f32s(&run.buffers[2]) {
                assert_eq!(val, 48.0, "{target}: explicit ProductAccum must yield 16+32=48");
            }
        }
        {
            // Explicit ProductAccum outside a loop must be rejected cleanly.
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 16], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![16, 16], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![64, 16], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 16], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![16, 16], &["k", "n"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 64 * 16 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 16 * 16 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 2, m: 64, n: 16, k: 16, cta_group: 1, role: 0 },
            ];
            let mut prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
                "pa_no_loop", KernelFamily::Gemm, LaunchVariant::Main, [1; 3], 128, views, ops,
            ));
            prog.op_attachments.insert(2, TileOpAttachment::ProductAccum {
                transpose_lhs: false, transpose_rhs: false, accumulate_after_first: true, defer_wait: false,
            });
            assert!(NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm90a).is_err());
        }

        // 8. Fused direct-copy prefix safety (`SMEM [128,64]` -> `GMEM [64,64]` prefix copy) +
        //    deferred 128x384 single commit + operand overwrite flush + nonzero-base B128 swizzle.
        {
            let mut prog = build_tiled_gemm_program(
                "fused_prefix_safe", (128, 64, 64), (128, 64, 32),
                ScalarDType::Bf16, MemorySpace::Smem, 128, GridRemap::Identity, 1,
            ).unwrap();
            prog.schedule.views[2].shape = vec![64, 64];
            prog.tile_maps.retain(|tm| tm.view_id != 2);
            if let Some(ScheduleOp::AsyncCopy { bytes, .. }) = prog.schedule.ops.last_mut() {
                *bytes = 64 * 64 * 4;
            }
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let a = vec![1.0f32; 128 * 64];
            let b = vec![0.5f32; 64 * 64];
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 64 * 64 * 4]],
            ).unwrap();
            assert_eq!(read_f32s(&run.buffers[2])[0], 32.0);

            // Unmapped column-major dst must preserve raw physical byte order (no silent reorder).
            let mut col_prog = build_tiled_gemm_program(
                "fused_col_dst", (128, 64, 64), (128, 64, 32),
                ScalarDType::Bf16, MemorySpace::Smem, 128, GridRemap::Identity, 1,
            ).unwrap();
            col_prog.schedule.views[2].major_to_minor.swap(0, 1);
            col_prog.tile_maps.retain(|tm| tm.view_id != 2);
            let col_low = NvidiaPtxLowerer.lower_tiled(&col_prog, &TargetSm::Sm103a).unwrap();
            let a_ramp: Vec<f32> = (0..128 * 64).map(|i| ((i / 64) % 7) as f32).collect();
            let b_id: Vec<f32> = (0..64 * 64).map(|i| if i / 64 == i % 64 { 1.0 } else { 0.0 }).collect();
            let col_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                col_low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 128,
                col_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a_ramp), bf16_bytes(&b_id), vec![0u8; 128 * 64 * 4]],
            ).unwrap();
            let col_got = read_f32s(&col_run.buffers[2]);
            // Row 1, col 0 sits at physical index 64 (raw row-major copy from SMEM state).
            assert_eq!(col_got[64], 1.0, "unmapped col-major dst must keep raw physical byte copy order");
        }
        {
            // Deferred multi-atom 128x384 TMEM ProductAccum -> 1 Tcgen05Commit AND clobber-safe A overwrite!
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 16], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![128, 16], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![16, 384], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![128, 384], &["m", "n"], MemorySpace::Gmem, true),
                // Dummy 128B SMEM view forces A (view 5, B128) to nonzero base offset 128!
                TensorView::row_major(4, ScalarDType::F32, vec![32], &["pad"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::Bf16, vec![128, 16], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::Bf16, vec![16, 384], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(7, ScalarDType::F32, vec![128, 384], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 512, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: None, slot: 0, bytes: 128 * 16 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 6, ring: None, slot: 0, bytes: 16 * 384 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 5, rhs: 6, acc: 7, m: 128, n: 384, k: 16, cta_group: 1, role: 0 },
                // Overwrite SMEM A (view 5) immediately after deferred Product — MUST flush before clobber!
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: None, slot: 0, bytes: 128 * 16 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 7, dst: 3, ring: None, slot: 0, bytes: 128 * 384 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 512, cta_group: 1, role: 0 },
            ];
            let mut prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
                "defer_384_clobber_nzbase", KernelFamily::Gemm, LaunchVariant::Main, [1; 3], 128, views, ops,
            ));
            prog.op_attachments.insert(3, TileOpAttachment::ProductAccum {
                transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true,
            });
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            let commit_count = stmts.iter().filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Commit { .. }, .. })).count();
            assert_eq!(commit_count, 1, "deferred 128x384 Product must emit exactly 1 Tcgen05Commit");
            let a0 = vec![1.0f32; 128 * 16];
            let a1 = vec![-9.0f32; 128 * 16];
            let b = vec![0.5f32; 16 * 384];
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 128,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0"]),
                vec![bf16_bytes(&a0), bf16_bytes(&a1), bf16_bytes(&b), vec![0u8; 128 * 384 * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[3]);
            assert_eq!(got[0], 8.0, "deferred Product must flush before A overwrite (nonzero SMEM base 128)");
            assert_eq!(got[383], 8.0);
            if let Ok(Some(ptxas)) = crate::ptxas::resolve_ptxas_from_env() {
                let ver = crate::ptxas::fingerprint_ptxas(&ptxas, &[]).unwrap().version;
                if crate::ptxas::ptxas_supports_target(ver, TargetSm::Sm103a) {
                    let base = std::env::var_os("CARGO_TARGET_DIR")
                        .map(std::path::PathBuf::from)
                        .unwrap_or_else(|| std::env::current_dir().unwrap().join("target"));
                    let scratch = crate::ptxas::ptxas_scratch_dir(&base).unwrap();
                    let asm = crate::ptxas::assemble_ptx(&lowered.ptx_text, TargetSm::Sm103a, &ptxas, &scratch, &[]).unwrap();
                    let entry = asm.info.kernels.iter().find(|k| k.name == lowered.kernel.name).unwrap();
                    assert_eq!((entry.frame_bytes, entry.min_stack_bytes), (0, 0), "nonzero-base swizzled kernel must assemble with 0 spills");
                }
            }
        }
        {
            // Disjoint warp-role per-role cp.async FIFO: Role 0 commits, Role 1 commits, Role 0 acquires -> wait_group 0!
            let bytes = 128u64;
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![32], &["x"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![32], &["x"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![32], &["x"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![32], &["x"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![32], &["x"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![32], &["x"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::BarrierInit { barrier: 2, role: 0 },
                ScheduleOp::BarrierInit { barrier: 3, role: 0 },
                // Role 0 fills ring 0, Role 1 fills ring 1, Role 0 consumes ring 0, Role 1 consumes ring 1.
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: bytes, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: Some(0), slot: 0, bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: true, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: bytes, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: Some(1), slot: 0, bytes, role: 1, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: true, role: 1 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::AsyncCopy { src: 4, dst: 2, ring: None, slot: 0, bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ScheduleOp::BarrierWait { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::AsyncCopy { src: 5, dst: 3, ring: None, slot: 0, bytes, role: 1, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: false, role: 1 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "disjoint_role_cp_fifo", KernelFamily::Reduction, LaunchVariant::Main, [1; 3], 64, views, ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 32, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: None },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            sched.rings = vec![
                RingSpec { id: 0, space: MemorySpace::Smem, stages: 1, bytes_per_stage: bytes, full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 0 },
                RingSpec { id: 1, space: MemorySpace::Smem, stages: 1, bytes_per_stage: bytes, full_barrier: 2, empty_barrier: 3, producer_role: 1, consumer_role: 1 },
            ];
            let lowered = NvidiaPtxLowerer.lower(&sched, &TargetSm::Sm90a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(
                stmts.iter().all(|s| !matches!(s, PtxStmt::Op { inst: PtxInst::CpAsyncWait { pending }, .. } if *pending > 0)),
                "disjoint-role single-slot rings must emit wait_group 0 per role"
            );
            let x0: Vec<f32> = (0..32).map(|i| i as f32 + 1.0).collect();
            let x1: Vec<f32> = (0..32).map(|i| -(i as f32) - 10.0).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 64,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0", "p_ret_1"]),
                vec![to_f32_bytes(&x0), to_f32_bytes(&x1), vec![0u8; 128], vec![0u8; 128]],
            ).unwrap();
            assert_eq!(read_f32s(&run.buffers[2]), x0);
            assert_eq!(read_f32s(&run.buffers[3]), x1);
        }
    }


    #[test]
    fn zero_masked_rows_prevents_nan_doc0_poisoning_in_fwd_and_bwd_products() {
        let to_i32_bytes = |xs: &[i32]| -> Vec<u8> {
            xs.iter().flat_map(|x| x.to_le_bytes()).collect()
        };

        // 1. Forward `P @ V` where `kv_seg = [1, 0, 2, 0]` and doc-0 rows (1, 3) of `V` carry `NaN`,
        //    while `P[:, 1] = 0.0, P[:, 3] = 0.0`: WITHOUT `ZeroMaskedRows`, `0 * NaN` poisons live
        //    outputs; WITH `ZeroMaskedRows`, live rows are exact finite across both F32 and BF16.
        let p_vals: Vec<f32> = vec![
            0.25, 0.0, 0.75, 0.0,
            0.0,  0.0, 0.0,  0.0,
            0.50, 0.0, 0.50, 0.0,
            0.0,  0.0, 0.0,  0.0,
        ];
        let v_vals: Vec<f32> = vec![
            2.0,  -4.0,  6.0,  -8.0,
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
            10.0, 20.0, -30.0, 40.0,
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
        ];
        let kv_seg = [1i32, 0, 2, 0];
        let expected_pv: Vec<f32> = vec![
            8.0, 14.0, -21.0, 28.0,
            0.0,  0.0,   0.0,  0.0,
            6.0,  8.0, -12.0, 16.0,
            0.0,  0.0,   0.0,  0.0,
        ];

        for (dtype, sanitize) in [
            (ScalarDType::F32, false),
            (ScalarDType::F32, true),
            (ScalarDType::Bf16, true),
        ] {
            let views = vec![
                TensorView::row_major(0, dtype, vec![4, 4], &["q", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, dtype, vec![4, 4], &["k", "d"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::I32, vec![4], &["k"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![4, 4], &["q", "d"], MemorySpace::Gmem, true),
                TensorView::row_major(4, dtype, vec![4, 4], &["q", "k"], MemorySpace::Smem, false),
                TensorView::row_major(5, dtype, vec![4, 4], &["k", "d"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::I32, vec![4], &["k"], MemorySpace::Smem, false),
                TensorView::row_major(7, ScalarDType::F32, vec![4, 4], &["q", "d"], MemorySpace::Smem, false),
            ];
            let mut ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: None, slot: 0, bytes: views[0].bytes(), role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: None, slot: 0, bytes: views[1].bytes(), role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 6, ring: None, slot: 0, bytes: views[2].bytes(), role: 0, multicast_mask: 0 },
            ];
            let mut atts = BTreeMap::new();
            if sanitize {
                atts.insert(ops.len(), TileOpAttachment::ZeroMaskedRows);
                ops.push(ScheduleOp::elementwise(vec![5, 6], 5, 0));
                ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
            }
            ops.push(ScheduleOp::Product { lhs: 4, rhs: 5, acc: 7, m: 4, n: 4, k: 4, cta_group: 1, role: 0 });
            ops.push(ScheduleOp::AsyncCopy { src: 7, dst: 3, ring: None, slot: 0, bytes: views[3].bytes(), role: 0, multicast_mask: 0 });
            let mut prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
                "zmr_pv_nan", KernelFamily::Attention, LaunchVariant::Main, [1; 3], 32, views, ops,
            ));
            prog.op_attachments = atts;
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let enc = |v: &[f32]| if dtype == ScalarDType::Bf16 { bf16_bytes(v) } else { to_f32_bytes(v) };
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 32,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0"]),
                vec![enc(&p_vals), enc(&v_vals), to_i32_bytes(&kv_seg), vec![0u8; 64]],
            ).unwrap();
            let got = read_f32s(&run.buffers[3]);
            if !sanitize {
                assert!(got[0].is_nan(), "unsanitized 0 * NaN must reproduce NaN poisoning, got {got:?}");
            } else {
                assert_eq!(got, expected_pv, "sanitized {dtype:?} P @ V must match exact finite live output");
            }
        }

        // 2. Backward-style contractions `dQ = dS @ K`, `dK = dS^T @ Q`, `dV = P^T @ dO` with
        //    mixed live/doc-0 tiles (`q_seg = [1, 0, 1, 0]`, `kv_seg = [0, 1, 0, 1]`) and `NaN` in
        //    every doc-0 row of `Q`, `dO`, and `K` (plus out-of-place `ZeroMaskedRows` on `K`).
        let ds_vals: Vec<f32> = vec![
            0.0,  2.0, 0.0, -1.0,
            0.0,  0.0, 0.0,  0.0,
            0.0, -3.0, 0.0,  4.0,
            0.0,  0.0, 0.0,  0.0,
        ];
        let q_vals: Vec<f32> = vec![
            1.0, 2.0, 3.0, 4.0,
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
            5.0, 6.0, 7.0, 8.0,
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
        ];
        let do_vals: Vec<f32> = vec![
            -1.0, 0.5, 2.0, -0.5,
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
            3.0, -2.0, 1.0, 4.0,
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
        ];
        let k_vals: Vec<f32> = vec![
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
            2.0, 0.0, -1.0, 3.0,
            f32::NAN, f32::NAN, f32::NAN, f32::NAN,
            -4.0, 1.0, 2.0, 0.0,
        ];
        let q_seg = [1i32, 0, 1, 0];
        let kv_seg_bwd = [0i32, 1, 0, 1];
        let views = vec![
            TensorView::row_major(0, ScalarDType::Bf16, vec![4, 4], &["q", "k"], MemorySpace::Gmem, false), // dS (and P)
            TensorView::row_major(1, ScalarDType::Bf16, vec![4, 4], &["q", "d"], MemorySpace::Gmem, false), // Q
            TensorView::row_major(2, ScalarDType::Bf16, vec![4, 4], &["q", "d"], MemorySpace::Gmem, false), // dO
            TensorView::row_major(3, ScalarDType::Bf16, vec![4, 4], &["k", "d"], MemorySpace::Gmem, false), // K
            TensorView::row_major(4, ScalarDType::I32, vec![4], &["q"], MemorySpace::Gmem, false),          // q_seg
            TensorView::row_major(5, ScalarDType::I32, vec![4], &["k"], MemorySpace::Gmem, false),          // kv_seg
            TensorView::row_major(6, ScalarDType::F32, vec![4, 4], &["q", "d"], MemorySpace::Gmem, true),   // dQ
            TensorView::row_major(7, ScalarDType::F32, vec![4, 4], &["k", "d"], MemorySpace::Gmem, true),   // dK
            TensorView::row_major(8, ScalarDType::F32, vec![4, 4], &["k", "d"], MemorySpace::Gmem, true),   // dV
            TensorView::row_major(9, ScalarDType::Bf16, vec![4, 4], &["q", "k"], MemorySpace::Smem, false),  // ds_s
            TensorView::row_major(10, ScalarDType::Bf16, vec![4, 4], &["q", "d"], MemorySpace::Smem, false), // q_s
            TensorView::row_major(11, ScalarDType::Bf16, vec![4, 4], &["q", "d"], MemorySpace::Smem, false), // do_s
            TensorView::row_major(12, ScalarDType::Bf16, vec![4, 4], &["k", "d"], MemorySpace::Smem, false), // k_s
            TensorView::row_major(13, ScalarDType::Bf16, vec![4, 4], &["k", "d"], MemorySpace::Smem, false), // k_clean_s (out-of-place!)
            TensorView::row_major(14, ScalarDType::I32, vec![4], &["q"], MemorySpace::Smem, false),          // q_seg_s
            TensorView::row_major(15, ScalarDType::I32, vec![4], &["k"], MemorySpace::Smem, false),          // kv_seg_s
            TensorView::row_major(16, ScalarDType::F32, vec![4, 4], &["q", "d"], MemorySpace::Smem, false),  // dq_s
            TensorView::row_major(17, ScalarDType::F32, vec![4, 4], &["k", "d"], MemorySpace::Smem, false),  // dk_s
            TensorView::row_major(18, ScalarDType::F32, vec![4, 4], &["k", "d"], MemorySpace::Smem, false),  // dv_s
        ];
        let mut ops = vec![
            ScheduleOp::AsyncCopy { src: 0, dst: 9, ring: None, slot: 0, bytes: 32, role: 0, multicast_mask: 0 },
            ScheduleOp::AsyncCopy { src: 1, dst: 10, ring: None, slot: 0, bytes: 32, role: 0, multicast_mask: 0 },
            ScheduleOp::AsyncCopy { src: 2, dst: 11, ring: None, slot: 0, bytes: 32, role: 0, multicast_mask: 0 },
            ScheduleOp::AsyncCopy { src: 3, dst: 12, ring: None, slot: 0, bytes: 32, role: 0, multicast_mask: 0 },
            ScheduleOp::AsyncCopy { src: 4, dst: 14, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
            ScheduleOp::AsyncCopy { src: 5, dst: 15, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
        ];
        let mut atts = BTreeMap::new();
        for (src, mask, dst) in [(10, 14, 10), (11, 14, 11), (12, 15, 13)] {
            atts.insert(ops.len(), TileOpAttachment::ZeroMaskedRows);
            ops.push(ScheduleOp::elementwise(vec![src, mask], dst, 0));
        }
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        ops.push(ScheduleOp::Product { lhs: 9, rhs: 13, acc: 16, m: 4, n: 4, k: 4, cta_group: 1, role: 0 });
        atts.insert(ops.len(), TileOpAttachment::Product { transpose_lhs: true, transpose_rhs: false });
        ops.push(ScheduleOp::Product { lhs: 9, rhs: 10, acc: 17, m: 4, n: 4, k: 4, cta_group: 1, role: 0 });
        atts.insert(ops.len(), TileOpAttachment::Product { transpose_lhs: true, transpose_rhs: false });
        ops.push(ScheduleOp::Product { lhs: 9, rhs: 11, acc: 18, m: 4, n: 4, k: 4, cta_group: 1, role: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 16, dst: 6, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 17, dst: 7, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 18, dst: 8, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 });
        let mut bwd_prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
            "zmr_bwd_nan", KernelFamily::Attention, LaunchVariant::Backward, [1; 3], 32, views, ops,
        ));
        bwd_prog.op_attachments = atts;
        let lowered_b = NvidiaPtxLowerer.lower_tiled(&bwd_prog, &TargetSm::Sm103a).unwrap();
        audit_protocol(&lowered_b.kernel, &lowered_b.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
        let run_b = crate::codegen::machine::launch::try_run_ptx_stmts(
            lowered_b.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 32,
            lowered_b.smem_bytes,
            &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_arg_5", "p_ret_0", "p_ret_1", "p_ret_2"]),
            vec![
                bf16_bytes(&ds_vals), bf16_bytes(&q_vals), bf16_bytes(&do_vals), bf16_bytes(&k_vals),
                to_i32_bytes(&q_seg), to_i32_bytes(&kv_seg_bwd),
                vec![0u8; 64], vec![0u8; 64], vec![0u8; 64],
            ],
        ).unwrap();
        let got_dq = read_f32s(&run_b.buffers[6]);
        let got_dk = read_f32s(&run_b.buffers[7]);
        let got_dv = read_f32s(&run_b.buffers[8]);
        assert_eq!(got_dq, vec![
            8.0, -1.0, -4.0, 6.0,
            0.0,  0.0,  0.0, 0.0,
            -22.0, 4.0, 11.0, -9.0,
            0.0,  0.0,  0.0, 0.0,
        ]);
        assert_eq!(got_dk, vec![
            0.0, 0.0, 0.0, 0.0,
            -13.0, -14.0, -15.0, -16.0,
            0.0, 0.0, 0.0, 0.0,
            19.0, 22.0, 25.0, 28.0,
        ]);
        assert_eq!(got_dv, vec![
            0.0, 0.0, 0.0, 0.0,
            -11.0, 7.0, 1.0, -13.0,
            0.0, 0.0, 0.0, 0.0,
            13.0, -8.5, 2.0, 16.5,
        ]);

        // 3. Ring-override same-view-ID (`ZeroMaskedRows([ring_view, mask] -> ring_view)`) AND
        //    typed non-float (`I32`) bit preservation: reading a ring-bound view and writing the
        //    same logical view ID targets ordinary SMEM (different physical storage!), so live rows
        //    MUST copy exact raw bits rather than skipping writes or converting through F32.
        {
            let ring_bytes = 4 * 4 * 4u64;
            let views = vec![
                TensorView::row_major(0, ScalarDType::I32, vec![4, 4], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::I32, vec![4], &["r"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::I32, vec![4, 4], &["r", "c"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::I32, vec![4, 4], &["r", "c"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::I32, vec![4], &["r"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: ring_bytes, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: ring_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::elementwise(vec![3, 4], 3, 0),
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ScheduleOp::AsyncCopy { src: 3, dst: 2, ring: None, slot: 0, bytes: ring_bytes, role: 0, multicast_mask: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "zmr_ring_i32_exact", KernelFamily::Attention, LaunchVariant::Main, [1; 3], 32, views, ops,
            );
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            sched.rings.push(RingSpec {
                id: 0, space: MemorySpace::Smem, stages: 1, bytes_per_stage: ring_bytes,
                full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 0,
            });
            let mut prog = TiledProgram::single_tile(sched);
            prog.op_attachments.insert(9, TileOpAttachment::ZeroMaskedRows);
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            // Include large I32 integers > 2^24 that would lose bits under F32 conversion!
            let raw_i32: Vec<i32> = vec![
                0x1234_5678, -0x7654_3210, 1, 2,
                0x7FFF_FFFF, -1, 42, 99,
                0x3456_789A, 0x0102_0304, -0x1122_3344, 7,
                -0x5566_7788, 13, 14, 15,
            ];
            let mask_i32 = [1i32, 0, 2, 0];
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 32,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![to_i32_bytes(&raw_i32), to_i32_bytes(&mask_i32), vec![0u8; 64]],
            ).unwrap();
            let got_i32: Vec<i32> = run.buffers[2]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            assert_eq!(got_i32, vec![
                0x1234_5678, -0x7654_3210, 1, 2,
                0, 0, 0, 0,
                0x3456_789A, 0x0102_0304, -0x1122_3344, 7,
                0, 0, 0, 0,
            ]);
        }

        // 4. 8-byte `F64` `ZeroMaskedRows` (in-place AND out-of-place): exact 64-bit bit-copy
        //    preserves 53-bit live doubles and zeroes doc-0 `f64::NAN` rows cleanly.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::F64, vec![4, 2], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::I32, vec![4], &["r"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F64, vec![4, 2], &["r", "c"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F64, vec![4, 2], &["r", "c"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::I32, vec![4], &["r"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 16, role: 0, multicast_mask: 0 },
                ScheduleOp::elementwise(vec![3, 4], 3, 0),
                ScheduleOp::elementwise(vec![3, 4], 2, 0),
            ];
            let mut prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
                "zmr_f64_exact", KernelFamily::Attention, LaunchVariant::Main, [1; 3], 32, views, ops,
            ));
            prog.op_attachments.insert(2, TileOpAttachment::ZeroMaskedRows);
            prog.op_attachments.insert(3, TileOpAttachment::ZeroMaskedRows);
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let raw_f64 = [
                1.000_000_000_000_001f64, -std::f64::consts::PI,
                f64::NAN, f64::INFINITY,
                std::f64::consts::E, -42.125,
                f64::NAN, f64::NEG_INFINITY,
            ];
            let raw_bytes: Vec<u8> = raw_f64.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 32,
                lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![raw_bytes, to_i32_bytes(&[1, 0, 2, 0]), vec![0u8; 64]],
            ).unwrap();
            let got_bits: Vec<u64> = run.buffers[2]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect();
            assert_eq!(got_bits, vec![
                raw_f64[0].to_bits(), raw_f64[1].to_bits(),
                0, 0,
                raw_f64[4].to_bits(), raw_f64[5].to_bits(),
                0, 0,
            ]);
        }
    }

    #[test]
    fn tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e() {
        use crate::codegen::tma::TmaSwizzle;
        use rime_schedule::fused_dag::{
            BridgePlacement, BridgeSpace, FusedBridge, FusedDecayKind, FusedOutputSlot,
            FusedReadout, FusedRecurrenceKind, FusedStage, FusedStageKind, FusedTensorSlot,
            FusedValueRef, TILED_FUSED_DAG_VERSION, TiledFusedDag, build_tiled_fused_program,
        };
        use rime_schedule::tile_graph::{RowReduceMode, build_tiled_pipelined_gemm_program};

        // 1. Warp-specialized 3-stage rolling TMA + RingCycle + ProductAccum(defer_wait) +
        //    ReleaseBeforeStore GEMM across Blackwell `tcgen05` (128×64), Hopper `wgmma` (64×64),
        //    and Hopper non-WGMMA `mma.sync` fallback (32×64, unswizzled TMA over 3-stage ring).
        for (target, use_tmem, tr_b, m, n, k, expect_swz) in [
            (TargetSm::Sm103a, true, false, 128usize, 64usize, 256usize, true),
            (TargetSm::Sm90a, false, true, 64usize, 64usize, 256usize, true),
            (TargetSm::Sm90a, false, false, 32usize, 64usize, 256usize, false),
        ] {
            let prog = build_tiled_pipelined_gemm_program(
                if use_tmem { "p2_ws_tma_tcgen_gemm" } else { "p2_ws_tma_wgmma_gemm" },
                (m as u64, n as u64, k as u64),
                (m as u32, n as u32, 64),
                ScalarDType::Bf16,
                3,
                use_tmem,
                tr_b,
                GridRemap::Identity,
            )
            .expect("build_tiled_pipelined_gemm_program valid");
            // Removing one `RingCycle` endpoint tag must be rejected cleanly at lowering entry.
            if m == 32 {
                let mut broken = prog.clone();
                if let Some(&k_rm) = broken.op_attachments.keys().next() {
                    broken.op_attachments.remove(&k_rm);
                }
                assert!(NvidiaPtxLowerer.lower_tiled(&broken, &target).is_err());
            }
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &target).unwrap();
            assert_eq!(lowered.abi.tma_expectations.len(), 2);
            let audited = audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(target).unwrap(), 0).unwrap();
            assert!(audited.defects.is_empty(), "{target} WS TMA GEMM ({m}x{n}) overlap defects: {:?}", audited.defects);
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: false, count: 40 }, .. })));
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: true, count: 256 }, .. })));
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::TmaLoad { .. }, .. })));
            if use_tmem {
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Mma { .. }, .. })));
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Ld { .. }, .. })));
            } else if expect_swz {
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::WgmmaMma { .. }, .. })));
            } else {
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::MmaSync { .. }, .. })));
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::LdMatrix { .. }, .. })));
                assert!(lowered.abi.tma_expectations.iter().all(|e| e.swizzle == TmaSwizzle::B128));
            }
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let (b_rows, b_cols, b_box_r, b_box_c) = if tr_b { (n as u32, k as u32, n as u32, 64) } else { (k as u32, n as u32, 64, n as u32) };
            let raw_a = ParamVal::Tma2d { buf: 0, rows: m as u32, cols: k as u32, box_rows: m as u32, box_cols: 64, elem_bytes: 2 };
            let raw_b = ParamVal::Tma2d { buf: 1, rows: b_rows, cols: b_cols, box_rows: b_box_r, box_cols: b_box_c, elem_bytes: 2 };
            let swz = TmaSwizzle::B128;
            let (tma_a, tma_b) = (
                ParamVal::Swizzled(Box::new(raw_a), swz),
                ParamVal::Swizzled(Box::new(raw_b), swz),
            );
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 256,
                lowered.smem_bytes,
                &[("tma_arg_0", tma_a), ("tma_arg_1", tma_b), ("p_ret_0", ParamVal::Buf(2))],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, 1, m / 2, m - 1] {
                for c in [0usize, 1, n / 2, n - 1] {
                    let want: f32 = if tr_b {
                        (0..k).map(|kk| a[r * k + kk] * b[c * k + kk]).sum()
                    } else {
                        (0..k).map(|kk| a[r * k + kk] * b[kk * n + c]).sum()
                    };
                    assert_eq!(got[r * n + c], want, "{target} WS TMA GEMM ({m}x{n}) ({r},{c})");
                }
            }
            // Non-TMA `RingCycle` (`cp.async` producer ring with dynamic slot + barrier cursor):
            // replacing both `TmaTransfer` attachments with `RingCycle { loop_depth: 0 }` must
            // advance producer writes and deferred barrier arrivals across all 3 ring stages.
            if m == 64 {
                let mut cp_prog = prog.clone();
                for att in cp_prog.op_attachments.values_mut() {
                    if let TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(d), .. } = *att {
                        *att = TileOpAttachment::RingCycle { loop_depth: d };
                    }
                }
                let cp_low = NvidiaPtxLowerer.lower_tiled(&cp_prog, &target).unwrap();
                audit_protocol(&cp_low.kernel, &cp_low.abi, NvidiaTargetFacts::for_sm(target).unwrap(), 0).unwrap();
                let cp_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                    cp_low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 256,
                    cp_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
                ).unwrap();
                let cp_got = read_f32s(&cp_run.buffers[2]);
                for r in [0usize, 31, 63] {
                    for c in [0usize, 31, 63] {
                        let want: f32 = (0..k).map(|kk| a[r * k + kk] * b[c * k + kk]).sum();
                        assert_eq!(cp_got[r * n + c], want, "non-TMA cp.async RingCycle ({r},{c})");
                    }
                }
            }
        }

        // 1b. Paired 2-CTA `cta_group::2` TMA ring + `tcgen05.mma.cta_group::2` GEMM: both CTAs
        //     load their own half via TMA crediting leader's full_barrier while follower does not
        //     deadlock on local full_barrier, verified on `[2, 1, 1]` cluster.
        {
            let (pm, pn, pk) = (128u64, 64u64, 64u64);
            let a_b = pm * pk * 2;
            let b_b = pk * (pn / 2) * 2;
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![pm, pk], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![pk, pn / 2], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![pm, pn], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![pm, pk], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![pk, pn / 2], &["k", "n"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, tx_bytes: a_b + b_b, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_b, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: b_b, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 2, m: pm as u32, n: pn as u32, k: pk as u32, cta_group: 2, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "p2_paired_tma_2cta", KernelFamily::Gemm, LaunchVariant::Main, [2, 1, 1], 128, views, ops,
            );
            sched.cluster = [2, 1, 1];
            sched.cta_group = 2;
            sched.barriers.push(rime_schedule::ir::BarrierSpec { id: 0, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: true });
            sched.barriers.push(rime_schedule::ir::BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
            sched.rings.push(rime_schedule::ir::RingSpec {
                id: 0, space: MemorySpace::Smem, stages: 1,
                bytes_per_stage: (a_b + b_b).next_multiple_of(128),
                full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 0,
            });
            let mut atts = BTreeMap::new();
            atts.insert(4, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false });
            atts.insert(5, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false });
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![pm * 2, pk], mappings: vec![rime_schedule::tile_graph::TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: pm }] },
                    ViewTileMap { view_id: 1, global_shape: vec![pk, pn], mappings: vec![rime_schedule::tile_graph::TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: pn / 2 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![pm * 2, pn], mappings: vec![rime_schedule::tile_graph::TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: pm }] },
                ],
                op_attachments: atts,
                physical_layout: None,
            };
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            let a: Vec<f32> = (0..(pm * 2 * pk) as usize).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..(pk * pn) as usize).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
            let tma_a = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: (pm * 2) as u32, cols: pk as u32, box_rows: pm as u32, box_cols: pk as u32, elem_bytes: 2 }), TmaSwizzle::B128);
            let tma_b = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 1, rows: pk as u32, cols: pn as u32, box_rows: pk as u32, box_cols: (pn / 2) as u32, elem_bytes: 2 }), TmaSwizzle::B64);
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 128,
                lowered.smem_bytes,
                &[("tma_arg_0", tma_a), ("tma_arg_1", tma_b), ("p_ret_0", ParamVal::Buf(2))],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; (pm * 2 * pn * 4) as usize]],
            ).unwrap();
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, 127, 128, 255] {
                for c in [0usize, 31, 32, 63] {
                    let want: f32 = (0..pk as usize).map(|k| a[r * pk as usize + k] * b[k * pn as usize + c]).sum();
                    assert_eq!(got[r * pn as usize + c], want, "paired 2-CTA TMA ({r},{c})");
                }
            }
        }

        // 1c. Multi-lap (4 laps / 2 stages) cluster multicast TMA GEMM (`cluster=[2,1,1]`,
        //     local per-CTA `A` + multicast `B` with `mask=3`) verifying all-recipient cluster
        //     `empty_barrier` release across distinct per-lap data + `GridDiv(X,3)`/`GridRemap` rejection.
        {
            let (mc_m, mc_n, mc_k) = (256usize, 64usize, 256usize);
            let mut mprog = build_tiled_pipelined_gemm_program(
                "p2_mcast_tma_4lap",
                (mc_m as u64, mc_n as u64, mc_k as u64),
                (128, 64, 64),
                ScalarDType::Bf16,
                2,
                true,
                false,
                GridRemap::Identity,
            )
            .unwrap();
            mprog.schedule.cluster = [2, 1, 1];
            for op in &mut mprog.schedule.ops {
                if let ScheduleOp::AsyncCopy { src: 1, multicast_mask, .. } = op {
                    *multicast_mask = 3;
                }
            }
            // Reject non-divisible `GridDiv(X, 3)` on `grid=[6,1,1], cluster=[2,1,1]` and a real
            // varying-Y remap (`grid=[6,2,1], cluster=[2,1,1], SwizzleGroup(3)`), while accepting
            // no-op `SwizzleGroup(2)` when `gy == 1` (`tile_graph.rs:81`).
            {
                let mut bad_div = mprog.clone();
                bad_div.schedule.grid = [6, 1, 1];
                bad_div.tile_maps[0].global_shape[0] = 6 * 128;
                bad_div.tile_maps[2].global_shape[0] = 6 * 128;
                bad_div.tile_maps[1].global_shape = vec![mc_k as u64, 128];
                bad_div.tile_maps[1].mappings = vec![
                    rime_schedule::tile_graph::TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 },
                    rime_schedule::tile_graph::TileDimMap { axis: 1, source: TileIndexSource::GridDiv { axis: GridAxis::X, div: 3 }, step: 64 },
                ];
                assert!(matches!(
                    NvidiaPtxLowerer.lower_tiled(&bad_div, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::UnsupportedFeature(_))
                ));
                let mut noop_remap = mprog.clone();
                noop_remap.grid_remap = GridRemap::SwizzleGroup { group_x: 2 };
                assert!(NvidiaPtxLowerer.lower_tiled(&noop_remap, &TargetSm::Sm103a).is_ok());
                let mut large_ok = mprog.clone();
                large_ok.schedule.grid = [1024, 16, 1];
                large_ok.tile_maps[0].global_shape = vec![1024 * 128, mc_k as u64];
                large_ok.tile_maps[1].global_shape = vec![mc_k as u64, 16 * 64];
                large_ok.tile_maps[2].global_shape = vec![1024 * 128, 16 * 64];
                large_ok.grid_remap = GridRemap::SwizzleGroup { group_x: 2 };
                assert!(NvidiaPtxLowerer.lower_tiled(&large_ok, &TargetSm::Sm103a).is_ok());
                let mut bad_remap = mprog.clone();
                bad_remap.schedule.grid = [6, 2, 1];
                bad_remap.tile_maps[0].global_shape = vec![6 * 128, mc_k as u64];
                bad_remap.tile_maps[1].global_shape = vec![mc_k as u64, 2 * 64];
                bad_remap.tile_maps[2].global_shape = vec![6 * 128, 2 * 64];
                bad_remap.grid_remap = GridRemap::SwizzleGroup { group_x: 3 };
                assert!(matches!(
                    NvidiaPtxLowerer.lower_tiled(&bad_remap, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::UnsupportedFeature(_))
                ));
                // Valid quotient alignment under SwizzleGroup(3): `x / 3` is constant per X-pair.
                let mut swz_div_ok = bad_remap.clone();
                swz_div_ok.tile_maps[1].mappings = vec![
                    rime_schedule::tile_graph::TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 },
                    rime_schedule::tile_graph::TileDimMap { axis: 1, source: TileIndexSource::GridDiv { axis: GridAxis::X, div: 3 }, step: 64 },
                ];
                assert!(NvidiaPtxLowerer.lower_tiled(&swz_div_ok, &TargetSm::Sm103a).is_ok());
            }
            let mlow = NvidiaPtxLowerer.lower_tiled(&mprog, &TargetSm::Sm103a).unwrap();
            let maud = audit_protocol(&mlow.kernel, &mlow.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(maud.defects.is_empty(), "multicast 4-lap overlap defects: {:?}", maud.defects);
            let a_mc: Vec<f32> = (0..mc_m * mc_k).map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) * 0.25).collect();
            let b_mc: Vec<f32> = (0..mc_k * mc_n).map(|i| (((i * 3 + 2) % 7) as f32 - 3.0) * 0.25).collect();
            let ma = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: mc_m as u32, cols: mc_k as u32, box_rows: 128, box_cols: 64, elem_bytes: 2 }), TmaSwizzle::B128);
            let mb_box_rows = mlow.abi.tma_expectations[1].box_dim[1];
            let mb = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 1, rows: mc_k as u32, cols: mc_n as u32, box_rows: mb_box_rows, box_cols: 64, elem_bytes: 2 }), TmaSwizzle::B128);
            let mrun = crate::codegen::machine::launch::try_run_ptx_stmts(
                mlow.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 256,
                mlow.smem_bytes, &[("tma_arg_0", ma), ("tma_arg_1", mb), ("p_ret_0", ParamVal::Buf(2))],
                vec![bf16_bytes(&a_mc), bf16_bytes(&b_mc), vec![0u8; mc_m * mc_n * 4]],
            ).unwrap();
            let mgot = read_f32s(&mrun.buffers[2]);
            for r in [0usize, 127, 128, 255] {
                for c in [0usize, 31, 63] {
                    let want: f32 = (0..mc_k).map(|kk| a_mc[r * mc_k + kk] * b_mc[kk * mc_n + c]).sum();
                    assert_eq!(mgot[r * mc_n + c], want, "multicast 4-lap GEMM ({r},{c})");
                }
            }
        }

        // 1d. Pipelined 2-role warp-specialized M128 A+B ring with `GenericStore(state)` -> deferred
        //     `Product(partial)` -> `ScanStep(state, partial -> out)` -> `RingRelease -> BarrierArrive(empty)`
        //     -> `LoopEnd` -> `ReleaseBeforeStore` direct drain (verifies `pending_tcgen_wait` flushes right
        //     at loop exit BEFORE `emit_fused_drain` reads TMEM and clears all overlap rules).
        {
            let (fm, fn_, fk) = (128u64, 64u64, 192u64);
            let (ab, bb, cb) = (fm * 64 * 2, 64 * fn_ * 2, fm * fn_ * 4);
            let fviews = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![fm, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, fn_], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![fm, fn_], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![fm, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![64, fn_], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![fm, fn_], &["m", "n"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![fm, fn_], &["m", "n"], MemorySpace::Smem, false),
                TensorView::row_major(7, ScalarDType::F32, vec![fm, fn_], &["m", "n"], MemorySpace::Smem, false),
            ];
            let fops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::GenericStore { dst: 5, space: MemorySpace::Smem, role: 1 },
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 1 },
                ScheduleOp::LoopStart { trip_count_hint: 3, role: 1 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: ab + bb, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: ab, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: bb, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 6, m: 128, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::ScanStep { state: 5, input: 6, output: 7, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::LoopEnd { role: 1 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: cb, role: 1, multicast_mask: 0 },
            ];
            let fsched = KernelSchedule {
                name: "p2_fused_deferred_tcgen_drain".into(),
                family: KernelFamily::Gemm,
                variant: LaunchVariant::Main,
                precision: rime_schedule::ir::PrecisionMode::FastDefault,
                grid: [1, 1, 1],
                block: [256, 1, 1],
                cluster: [1, 1, 1],
                cta_group: 1,
                roles: vec![
                    rime_schedule::ir::RoleSpec { id: 0, kind: rime_schedule::ir::RoleKind::Producer, threads: 128, reg_target: Some(40) },
                    rime_schedule::ir::RoleSpec { id: 1, kind: rime_schedule::ir::RoleKind::Consumer, threads: 128, reg_target: Some(256) },
                ],
                views: fviews,
                barriers: vec![
                    rime_schedule::ir::BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                    rime_schedule::ir::BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                ],
                rings: vec![rime_schedule::ir::RingSpec {
                    id: 0, space: MemorySpace::Smem, stages: 2, bytes_per_stage: (ab + bb).next_multiple_of(128),
                    full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 1,
                }],
                ops: fops,
                requires_gradient_barrier: false,
            };
            let mut fatts = BTreeMap::new();
            for idx in [5usize, 6, 9, 10, 11, 14, 15, 16] {
                fatts.insert(idx, TileOpAttachment::RingCycle { loop_depth: 0 });
            }
            fatts.insert(7, TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
            fatts.insert(8, TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
            fatts.insert(12, TileOpAttachment::ProductAccum { transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true });
            fatts.insert(18, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
            let fprog = TiledProgram {
                schedule: fsched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![fm, fk], mappings: vec![rime_schedule::tile_graph::TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 64 }] },
                    ViewTileMap { view_id: 1, global_shape: vec![fk, fn_], mappings: vec![rime_schedule::tile_graph::TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![fm, fn_], mappings: vec![] },
                ],
                op_attachments: fatts,
                physical_layout: None,
            };
            let flow = NvidiaPtxLowerer.lower_tiled(&fprog, &TargetSm::Sm103a).unwrap();
            assert!(flow.smem_bytes < 60_000, "fused K-loop must elide state/partial/output SMEM (got {} B)", flow.smem_bytes);
            let faud = audit_protocol(&flow.kernel, &flow.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(faud.defects.is_empty(), "fused deferred tcgen drain overlap defects: {:?}", faud.defects);
            let fa: Vec<f32> = (0..(fm * fk) as usize).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let fb: Vec<f32> = (0..(fk * fn_) as usize).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let fta = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: fm as u32, cols: fk as u32, box_rows: 128, box_cols: 64, elem_bytes: 2 }), TmaSwizzle::B128);
            let ftb = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 1, rows: fk as u32, cols: fn_ as u32, box_rows: 64, box_cols: 64, elem_bytes: 2 }), TmaSwizzle::B128);
            let frun = crate::codegen::machine::launch::try_run_ptx_stmts(
                flow.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 256,
                flow.smem_bytes, &[("tma_arg_0", fta), ("tma_arg_1", ftb), ("p_ret_0", ParamVal::Buf(2))],
                vec![bf16_bytes(&fa), bf16_bytes(&fb), vec![0u8; cb as usize]],
            ).unwrap();
            let fgot = read_f32s(&frun.buffers[2]);
            for r in [0usize, 63, 127] {
                for c in [0usize, 31, 63] {
                    let want: f32 = (0..fk as usize).map(|kk| fa[r * fk as usize + kk] * fb[kk * fn_ as usize + c]).sum();
                    assert_eq!(fgot[r * fn_ as usize + c], want, "fused deferred tcgen drain ({r},{c})");
                }
            }
        }

        // 2. Hardware TMA Store & TMA ReduceAdd (`Smem -> Gmem`), including wide unswizzled F32
        //    `[8, 64]` (single 64-col box) AND `[8, 512]` (row-wise `[1, 256]` multi-atom boxes
        //    preserving exact row-major SMEM strides without aliasing row 0 col 256 onto row 4 col 0).
        for (drain, cols) in [
            (DrainMode::Store, 8u64),
            (DrainMode::ReduceAdd, 8u64),
            (DrainMode::Store, 64u64),
            (DrainMode::Store, 512u64),
        ] {
            let gx = if drain == DrainMode::ReduceAdd { 2u32 } else { 1u32 };
            let nbytes = 8 * cols * 4;
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![8, cols], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![8, cols], &["r", "c"], MemorySpace::Gmem, true),
                TensorView::row_major(2, ScalarDType::F32, vec![8, cols], &["r", "c"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: nbytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 1, ring: None, slot: 0, bytes: nbytes, role: 0, multicast_mask: 0 },
            ];
            let prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "p2_tma_store", KernelFamily::Reduction, LaunchVariant::Main, [gx, 1, 1], 32, views, ops,
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![8, cols], mappings: vec![] },
                    ViewTileMap { view_id: 1, global_shape: vec![8, cols], mappings: vec![] },
                ],
                op_attachments: BTreeMap::from([(1, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain, defer_wait: false })]),
                physical_layout: None,
            };
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).unwrap();
            let audited = audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(audited.defects.is_empty(), "TMA {drain:?} cols={cols} overlap defects: {:?}", audited.defects);
            let stmts = lowered.kernel.body.stmts().unwrap();
            if drain == DrainMode::ReduceAdd {
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::TmaReduceAdd { .. }, .. })));
            } else {
                assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::TmaStore { .. }, .. })));
            }
            let inp: Vec<f32> = (0..(8 * cols) as usize).map(|i| (i as f32) * 0.5 - 8.0).collect();
            let (box_r, box_c) = if cols > 256 { (1u32, 256u32) } else { (8u32, cols as u32) };
            let tma_out = ParamVal::Writable(Box::new(ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf: 1, rows: 8, cols: cols as u32, box_rows: box_r, box_cols: box_c, elem_bytes: 4 }),
                TmaSwizzle::None,
            )));
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [gx, 1, 1], [1; 3], 32,
                lowered.smem_bytes,
                &[("p_arg_0", ParamVal::Buf(0)), ("tma_ret_0", tma_out)],
                vec![to_f32_bytes(&inp), vec![0u8; nbytes as usize]],
            ).unwrap();
            let got = read_f32s(&run.buffers[1]);
            let mult = gx as f32;
            for i in [0usize, 1, (cols as usize) / 2, cols as usize - 1, (4 * cols) as usize, (8 * cols) as usize - 1] {
                assert_eq!(got[i], inp[i] * mult, "TMA {drain:?} cols={cols} [{i}]");
            }
        }

        // 3. End-to-end `TiledFusedDag` -> `build_tiled_fused_program` -> `NvidiaPtxLowerer` ->
        //    `try_run_ptx_stmts`:
        //    (a) `Gemm1 -> Gemm2` on Blackwell (TS TMEM!) and Hopper (SMEM WGMMA)
        //    (b) `RowReduce(RmsNorm) -> Gemm`
        //    (c) `Attention -> Gemm`
        {
            let mk_gemm = |m, n, k, lhs, rhs, out_dt| FusedStage {
                kind: FusedStageKind::Gemm {
                    m, n, k, batch: 1, transpose_a: false, transpose_b: false,
                    accum_dtype: ScalarDType::F32, cta_group: 1,
                },
                operands: vec![lhs, rhs],
                result_dtypes: vec![out_dt],
                result_shapes: vec![vec![m, n]],
            };
            let mk_dag = |inputs, out_shape, stages, space| TiledFusedDag {
                version: TILED_FUSED_DAG_VERSION,
                inputs,
                outputs: vec![FusedOutputSlot {
                    source: FusedValueRef::StageOutput { stage: 1, output: 0 },
                    dtype: ScalarDType::F32,
                    shape: out_shape,
                    escapes: true,
                }],
                stages,
                bridges: vec![FusedBridge {
                    producer_stage: 0, producer_output: 0,
                    consumer_stage: 1, consumer_operand: 0,
                    handoff_dtype: ScalarDType::Bf16,
                    placement: BridgePlacement::OnChipOnly,
                    space,
                }],
                accurate: false,
            };
            let gemm2_dag = mk_dag(
                vec![
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 32] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
                ],
                vec![128, 32],
                vec![
                    mk_gemm(128, 32, 32, FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), ScalarDType::Bf16),
                    mk_gemm(128, 32, 32, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2), ScalarDType::F32),
                ],
                BridgeSpace::Auto,
            );
            let a: Vec<f32> = (0..128 * 32).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let w1: Vec<f32> = (0..32 * 32).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let w2: Vec<f32> = (0..32 * 32).map(|i| ((i % 3) as f32 - 1.0) * 0.5).collect();
            for target in [TargetSm::Sm103a, TargetSm::Sm90a] {
                let spec = rime_facts::catalog::target_for_sm(target).unwrap();
                let caps = rime_schedule::ir::TargetCapabilities::from_target_spec(&spec);
                let prog = build_tiled_fused_program("fused_g1_g2", &gemm2_dag, &caps).unwrap();
                let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &target).unwrap();
                let audited = audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(target).unwrap(), 0).unwrap();
                assert!(audited.defects.is_empty(), "{target} fused_g1_g2 overlap defects: {:?}", audited.defects);
                let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                    lowered.kernel.body.stmts().unwrap(), Some("smem_sched"),
                    prog.schedule.grid, [1; 3], prog.schedule.block[0],
                    lowered.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0"]),
                    vec![bf16_bytes(&a), bf16_bytes(&w1), bf16_bytes(&w2), vec![0u8; 128 * 32 * 4]],
                ).unwrap();
                let got = read_f32s(&run.buffers[3]);
                for r in [0usize, 63, 127] {
                    let h: Vec<f32> = (0..32)
                        .map(|j| bf16_to_f32(f32_to_bf16((0..32).map(|k| a[r * 32 + k] * w1[k * 32 + j]).sum())))
                        .collect();
                    for c in [0usize, 15, 31] {
                        let want: f32 = (0..32).map(|j| h[j] * w2[j * 32 + c]).sum();
                        assert!((got[r * 32 + c] - want).abs() < 1e-3, "{target} TiledFusedDag G1->G2 ({r},{c})");
                    }
                }
            }

            // (a2) Swapped ExternalInput(1)<->(2) noncommuting W1/W2 + narrow BF16 drain.
            let mut swapped_dag = gemm2_dag.clone();
            swapped_dag.stages[0].operands[1] = FusedValueRef::ExternalInput(2);
            swapped_dag.stages[1].operands[1] = FusedValueRef::ExternalInput(1);
            swapped_dag.stages[1].result_dtypes[0] = ScalarDType::Bf16;
            swapped_dag.outputs[0].dtype = ScalarDType::Bf16;
            let caps_h_sw = rime_schedule::ir::TargetCapabilities::from_target_spec(
                &rime_facts::catalog::target_for_sm(TargetSm::Sm90a).unwrap(),
            );
            let sw_prog = build_tiled_fused_program("fused_g1_g2_swap", &swapped_dag, &caps_h_sw).unwrap();
            let sw_low = NvidiaPtxLowerer.lower_tiled(&sw_prog, &TargetSm::Sm90a).unwrap();
            let sw_aud = audit_protocol(&sw_low.kernel, &sw_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
            assert!(sw_aud.defects.is_empty(), "swapped G1->G2 overlap defects: {:?}", sw_aud.defects);
            // Pass [A, W2, W1] matching ExternalInput(0)=A, ExternalInput(1)=W2, ExternalInput(2)=W1.
            let sw_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                sw_low.kernel.body.stmts().unwrap(), Some("smem_sched"),
                sw_prog.schedule.grid, [1; 3], sw_prog.schedule.block[0],
                sw_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&w2), bf16_bytes(&w1), vec![0u8; 128 * 32 * 2]],
            ).unwrap();
            let sw_got = read_bf16s(&sw_run.buffers[3]);
            for r in [0usize, 63, 127] {
                let h: Vec<f32> = (0..32)
                    .map(|j| bf16_to_f32(f32_to_bf16((0..32).map(|k| a[r * 32 + k] * w1[k * 32 + j]).sum())))
                    .collect();
                for c in [0usize, 15, 31] {
                    let want = bf16_to_f32(f32_to_bf16((0..32).map(|j| h[j] * w2[j * 32 + c]).sum()));
                    assert!((sw_got[r * 32 + c] - want).abs() <= 2e-2, "swapped G1->G2 BF16 ({r},{c})");
                }
            }

            // (a3) `Gemm -> Elementwise(Silu)` and rank-4 BHSD `Attention -> Elementwise(Silu)`
            //      (without undeclared LSE, proving rank-4 Hook lowering & LSE stripping).
            let silu_hook = {
                use crate::codegen::hooks::{Builder, Dtype as HookDtype, Unary};
                let mut b = Builder::new(1);
                let acc = b.lane(0).unwrap();
                let act = b.unary(Unary::Silu, acc).unwrap();
                b.output(act, HookDtype::F32).unwrap();
                b.finish().unwrap().canonical()
            };
            let gemm_ew_dag = mk_dag(
                vec![
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 32] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
                ],
                vec![64, 32],
                vec![
                    mk_gemm(64, 32, 32, FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), ScalarDType::F32),
                    FusedStage {
                        kind: FusedStageKind::Elementwise { hook_program: silu_hook.clone() },
                        operands: vec![FusedValueRef::StageOutput { stage: 0, output: 0 }],
                        result_dtypes: vec![ScalarDType::F32],
                        result_shapes: vec![vec![64, 32]],
                    },
                ],
                BridgeSpace::Smem,
            );
            let ge_prog = build_tiled_fused_program("fused_gemm_silu", &gemm_ew_dag, &caps_h_sw).unwrap();
            let ge_low = NvidiaPtxLowerer.lower_tiled(&ge_prog, &TargetSm::Sm90a).unwrap();
            let ge_aud = audit_protocol(&ge_low.kernel, &ge_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
            assert!(ge_aud.defects.is_empty(), "Gemm->EW overlap defects: {:?}", ge_aud.defects);
            // Verify BF16 handoff rounding before SiLU: dot = 1 + 1/512 -> round_bf16 = 1.0 -> SiLU(1.0).
            let mut a_rnd = vec![0.0f32; 64 * 32];
            let mut b_rnd = vec![0.0f32; 32 * 32];
            a_rnd[0] = 1.0;
            a_rnd[1] = 1.0 / 512.0;
            b_rnd[0] = 1.0;
            b_rnd[32] = 1.0;
            let ge_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                ge_low.kernel.body.stmts().unwrap(), Some("smem_sched"),
                ge_prog.schedule.grid, [1; 3], ge_prog.schedule.block[0],
                ge_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a_rnd), bf16_bytes(&b_rnd), vec![0u8; 64 * 32 * 4]],
            ).unwrap();
            let ge_got = read_f32s(&ge_run.buffers[2]);
            let silu_one = 1.0f32 / (1.0 + (-1.0f32).exp());
            assert!((ge_got[0] - silu_one).abs() < 3e-4, "Gemm->Silu BF16 handoff must round 1+1/512 to 1.0: got {}, want {silu_one}", ge_got[0]);

            let attn_ew_dag = mk_dag(
                vec![
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 2, 8, 8] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 2, 8, 8] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 2, 8, 8] },
                ],
                vec![1, 2, 8, 8],
                vec![
                    FusedStage {
                        kind: FusedStageKind::Attention {
                            heads_q: 2, heads_kv: 2, head_dim: 8, value_dim: 8,
                            scale_bits: 0.25f32.to_bits(), causal: false, softcap_bits: 0,
                            window_left: None, window_right: None,
                            has_bias: false, has_mask: false, has_sinks: false, has_seg_ids: false, bshd: false, lse_log2: false,
                        },
                        operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), FusedValueRef::ExternalInput(2)],
                        result_dtypes: vec![ScalarDType::Bf16, ScalarDType::F32],
                        result_shapes: vec![vec![1, 2, 8, 8], vec![1, 2, 8]],
                    },
                    FusedStage {
                        kind: FusedStageKind::Elementwise { hook_program: silu_hook },
                        operands: vec![FusedValueRef::StageOutput { stage: 0, output: 0 }],
                        result_dtypes: vec![ScalarDType::F32],
                        result_shapes: vec![vec![1, 2, 8, 8]],
                    },
                ],
                BridgeSpace::Smem,
            );
            let ae_prog = build_tiled_fused_program("fused_attn_silu", &attn_ew_dag, &caps_h_sw).unwrap();
            let ae_low = NvidiaPtxLowerer.lower_tiled(&ae_prog, &TargetSm::Sm90a).unwrap();
            assert_eq!(ae_low.abi.ret_specs.len(), 1, "Attention->EW must drop undeclared LSE output");
            let ae_aud = audit_protocol(&ae_low.kernel, &ae_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
            assert!(ae_aud.defects.is_empty(), "Attention->EW overlap defects: {:?}", ae_aud.defects);
            let qa = vec![0.0f32; 2 * 8 * 8];
            let va: Vec<f32> = (0..2 * 8 * 8).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect();
            let ae_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                ae_low.kernel.body.stmts().unwrap(), Some("smem_sched"),
                ae_prog.schedule.grid, [1; 3], ae_prog.schedule.block[0],
                ae_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0"]),
                vec![bf16_bytes(&qa), bf16_bytes(&qa), bf16_bytes(&va), vec![0u8; 2 * 8 * 8 * 4]],
            ).unwrap();
            let ae_got = read_f32s(&ae_run.buffers[3]);
            for h in 0..2usize {
                for d in 0..8usize {
                    let mean_v: f32 = (0..8).map(|k| va[(h * 8 + k) * 8 + d]).sum::<f32>() / 8.0;
                    let o_h = bf16_to_f32(f32_to_bf16(mean_v));
                    let want = o_h / (1.0 + (-o_h).exp());
                    assert!((ae_got[(h * 8) * 8 + d] - want).abs() < 2e-2, "Attention->Silu ({h},{d})");
                }
            }

            // (b) `RowReduce(RmsNorm) -> Gemm`
            let rms_dag = mk_dag(
                vec![
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 32] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
                ],
                vec![64, 32],
                vec![
                    FusedStage {
                        kind: FusedStageKind::RowReduce {
                            mode: RowReduceMode::RmsNorm { eps_bits: 1e-6f32.to_bits() },
                            has_weight: false,
                        },
                        operands: vec![FusedValueRef::ExternalInput(0)],
                        result_dtypes: vec![ScalarDType::Bf16],
                        result_shapes: vec![vec![64, 32]],
                    },
                    mk_gemm(64, 32, 32, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(1), ScalarDType::F32),
                ],
                BridgeSpace::Smem,
            );
            let caps_h = rime_schedule::ir::TargetCapabilities::from_target_spec(
                &rime_facts::catalog::target_for_sm(TargetSm::Sm90a).unwrap(),
            );
            let rms_prog = build_tiled_fused_program("fused_rms_gemm", &rms_dag, &caps_h).unwrap();
            let rms_low = NvidiaPtxLowerer.lower_tiled(&rms_prog, &TargetSm::Sm90a).unwrap();
            let rms_audited = audit_protocol(&rms_low.kernel, &rms_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
            assert!(rms_audited.defects.is_empty(), "fused_rms_gemm overlap defects: {:?}", rms_audited.defects);
            let x_rms = vec![2.0f32; 64 * 32];
            let rms_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                rms_low.kernel.body.stmts().unwrap(), Some("smem_sched"),
                rms_prog.schedule.grid, [1; 3], rms_prog.schedule.block[0],
                rms_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&x_rms), bf16_bytes(&w2), vec![0u8; 64 * 32 * 4]],
            ).unwrap();
            let rms_got = read_f32s(&rms_run.buffers[2]);
            for c in [0usize, 15, 31] {
                let want: f32 = (0..32).map(|k| w2[k * 32 + c]).sum();
                assert!((rms_got[c] - want).abs() < 2e-2, "TiledFusedDag RmsNorm->Gemm col {c}: got {}, want {want}", rms_got[c]);
            }

            // (c) Production multi-head GQA causal + softcap `Attention -> Gemm` (BOTH BHSD & BSHD,
            //     contracting `W_o [Hq*D, N]` across heads via `ReduceAdd` + exporting `LSE[B, Hq, Sq]`).
            let mk_reduce_dag = |inputs, outputs, stages| TiledFusedDag {
                version: TILED_FUSED_DAG_VERSION,
                inputs,
                outputs,
                stages,
                bridges: vec![FusedBridge {
                    producer_stage: 0, producer_output: 0,
                    consumer_stage: 1, consumer_operand: 0,
                    handoff_dtype: ScalarDType::Bf16,
                    placement: BridgePlacement::ReduceAcrossGrid,
                    space: BridgeSpace::Smem,
                }],
                accurate: false,
            };
            for (bshd, lse_log2) in [(false, false), (true, true)] {
                let (b, hq, hkv, sq, skv, d, n_out) = (2usize, 4usize, 2usize, 8usize, 8usize, 8usize, 8usize);
                let q_sh = if bshd { vec![b as u64, sq as u64, hq as u64, d as u64] } else { vec![b as u64, hq as u64, sq as u64, d as u64] };
                let kv_sh = if bshd { vec![b as u64, skv as u64, hkv as u64, d as u64] } else { vec![b as u64, hkv as u64, skv as u64, d as u64] };
                let softcap = 30.0f32;
                let scale = 0.25f32;
                let attn_dag = mk_reduce_dag(
                    vec![
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: q_sh.clone() },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: kv_sh.clone() },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: kv_sh },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![(hq * d) as u64, n_out as u64] },
                    ],
                    vec![
                        FusedOutputSlot {
                            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
                            dtype: ScalarDType::F32,
                            shape: vec![(b * sq) as u64, n_out as u64],
                            escapes: true,
                        },
                        FusedOutputSlot {
                            source: FusedValueRef::StageOutput { stage: 0, output: 1 },
                            dtype: ScalarDType::F32,
                            shape: vec![b as u64, hq as u64, sq as u64],
                            escapes: true,
                        },
                    ],
                    vec![
                        FusedStage {
                            kind: FusedStageKind::Attention {
                                heads_q: hq as u32, heads_kv: hkv as u32,
                                head_dim: d as u32, value_dim: d as u32,
                                scale_bits: scale.to_bits(), causal: true,
                                softcap_bits: softcap.to_bits(),
                                window_left: Some(4), window_right: None,
                                has_bias: false, has_mask: false, has_sinks: false, has_seg_ids: false, bshd, lse_log2,
                            },
                            operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), FusedValueRef::ExternalInput(2)],
                            result_dtypes: vec![ScalarDType::Bf16, ScalarDType::F32],
                            result_shapes: vec![q_sh, vec![b as u64, hq as u64, sq as u64]],
                        },
                        mk_gemm(
                            (b * sq) as u64, n_out as u64, (hq * d) as u64,
                            FusedValueRef::StageOutput { stage: 0, output: 0 },
                            FusedValueRef::ExternalInput(3),
                            ScalarDType::F32,
                        ),
                    ],
                );
                let ag_prog = build_tiled_fused_program("fused_gqa_attn_gemm", &attn_dag, &caps_h).unwrap();
                let ag_low = NvidiaPtxLowerer.lower_tiled(&ag_prog, &TargetSm::Sm90a).unwrap();
                assert_eq!(ag_low.abi.zeroed_ret_indices, vec![0]);
                let ag_audited = audit_protocol(&ag_low.kernel, &ag_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
                assert!(ag_audited.defects.is_empty(), "bshd={bshd} fused_gqa_attn_gemm overlap defects: {:?}", ag_audited.defects);
                let q_in: Vec<f32> = (0..b * hq * sq * d).map(|i| ((i % 7) as f32 - 3.0) * 0.125).collect();
                let k_in: Vec<f32> = (0..b * hkv * skv * d).map(|i| ((i % 5) as f32 - 2.0) * 0.125).collect();
                let v_in: Vec<f32> = (0..b * hkv * skv * d).map(|i| ((i % 9) as f32 - 4.0) * 0.125).collect();
                let wo_in: Vec<f32> = (0..hq * d * n_out).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
                let ag_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                    ag_low.kernel.body.stmts().unwrap(), Some("smem_sched"),
                    ag_prog.schedule.grid, [1; 3], ag_prog.schedule.block[0],
                    ag_low.smem_bytes,
                    &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_ret_0", "p_ret_1"]),
                    vec![
                        bf16_bytes(&q_in), bf16_bytes(&k_in), bf16_bytes(&v_in), bf16_bytes(&wo_in),
                        vec![0u8; b * sq * n_out * 4], vec![0u8; b * hq * sq * 4],
                    ],
                ).unwrap();
                let y_got = read_f32s(&ag_run.buffers[4]);
                let lse_got = read_f32s(&ag_run.buffers[5]);
                let idx_q = |bi: usize, hi: usize, qi: usize, di: usize| {
                    if bshd { ((bi * sq + qi) * hq + hi) * d + di } else { ((bi * hq + hi) * sq + qi) * d + di }
                };
                let idx_kv = |bi: usize, hki: usize, ki: usize, di: usize| {
                    if bshd { ((bi * skv + ki) * hkv + hki) * d + di } else { ((bi * hkv + hki) * skv + ki) * d + di }
                };
                for bi in 0..b {
                    for qi in [0usize, 3, 7] {
                        let mut y_want = vec![0.0f32; n_out];
                        for hi in 0..hq {
                            let hki = hi / (hq / hkv);
                            let mut scs = Vec::new();
                            let mut m_max = f32::NEG_INFINITY;
                            for ki in 0..skv {
                                if ki <= qi && qi - ki <= 4 {
                                    let dot: f32 = (0..d).map(|di| q_in[idx_q(bi, hi, qi, di)] * k_in[idx_kv(bi, hki, ki, di)]).sum();
                                    let s = softcap * (dot * scale / softcap).tanh();
                                    m_max = m_max.max(s);
                                    scs.push((ki, s));
                                }
                            }
                            let l_sum: f32 = scs.iter().map(|&(_, s)| (s - m_max).exp()).sum();
                            let lse_w = if lse_log2 {
                                m_max * std::f32::consts::LOG2_E + l_sum.log2()
                            } else {
                                m_max + l_sum.ln()
                            };
                            assert!((lse_got[(bi * hq + hi) * sq + qi] - lse_w).abs() < 2e-2, "bshd={bshd} lse_log2={lse_log2} LSE");
                            let o_h: Vec<f32> = (0..d)
                                .map(|di| bf16_to_f32(f32_to_bf16(
                                    scs.iter().map(|&(ki, s)| (s - m_max).exp() * v_in[idx_kv(bi, hki, ki, di)]).sum::<f32>() / l_sum
                                )))
                                .collect();
                            for c in 0..n_out {
                                y_want[c] += (0..d).map(|di| o_h[di] * wo_in[(hi * d + di) * n_out + c]).sum::<f32>();
                            }
                        }
                        for c in [0usize, 3, 7] {
                            let g = y_got[(bi * sq + qi) * n_out + c];
                            assert!((g - y_want[c]).abs() < 3e-2, "bshd={bshd} GQA Attn->Gemm ({bi},{qi},{c}): got {g}, want {}", y_want[c]);
                        }
                    }
                }
            }

            // (c2) Multi-warp 64×64 BHSD `Attention -> Gemm` with `Bool` mask (verifying
            //      `FlashSoftmaxFinalize` CTA barrier synchronization & integer/bool mask loads).
            {
                let (b, hq, sq, skv, d, n_out) = (1usize, 1usize, 64usize, 64usize, 16usize, 16usize);
                let bool_attn_dag = TiledFusedDag {
                    version: TILED_FUSED_DAG_VERSION,
                    inputs: vec![
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 1, sq as u64, d as u64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 1, skv as u64, d as u64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 1, skv as u64, d as u64] },
                        FusedTensorSlot { dtype: ScalarDType::Bool, shape: vec![1, 1, sq as u64, skv as u64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![d as u64, n_out as u64] },
                    ],
                    outputs: vec![FusedOutputSlot {
                        source: FusedValueRef::StageOutput { stage: 1, output: 0 },
                        dtype: ScalarDType::F32,
                        shape: vec![sq as u64, n_out as u64],
                        escapes: true,
                    }],
                    stages: vec![
                        FusedStage {
                            kind: FusedStageKind::Attention {
                                heads_q: hq as u32, heads_kv: hq as u32,
                                head_dim: d as u32, value_dim: d as u32,
                                scale_bits: 0.25f32.to_bits(), causal: false, softcap_bits: 0,
                                window_left: None, window_right: None,
                                has_bias: false, has_mask: true, has_sinks: false, has_seg_ids: false, bshd: false, lse_log2: false,
                            },
                            operands: (0..4u32).map(FusedValueRef::ExternalInput).collect(),
                            result_dtypes: vec![ScalarDType::Bf16, ScalarDType::F32],
                            result_shapes: vec![vec![1, 1, sq as u64, d as u64], vec![1, 1, sq as u64]],
                        },
                        mk_gemm(
                            (b * sq) as u64, n_out as u64, d as u64,
                            FusedValueRef::StageOutput { stage: 0, output: 0 },
                            FusedValueRef::ExternalInput(4),
                            ScalarDType::F32,
                        ),
                    ],
                    bridges: vec![FusedBridge {
                        producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
                        handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Smem,
                    }],
                    accurate: false,
                };
                let bm_prog = build_tiled_fused_program("fused_attn64_bool_mask", &bool_attn_dag, &caps_h).unwrap();
                let bm_low = NvidiaPtxLowerer.lower_tiled(&bm_prog, &TargetSm::Sm90a).unwrap();
                let bm_aud = audit_protocol(&bm_low.kernel, &bm_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
                assert!(bm_aud.defects.is_empty(), "64x64 bool-mask Attn->Gemm defects: {:?}", bm_aud.defects);
                let q64 = vec![0.0f32; sq * d];
                let v64: Vec<f32> = (0..skv * d).map(|i| if i / d == 0 { 2.0 } else { -10.0 }).collect();
                let mask64: Vec<u8> = (0..sq * skv).map(|i| u8::from(i % skv == 0)).collect();
                let w64: Vec<f32> = (0..d * n_out).map(|i| if i / n_out == i % n_out { 1.0 } else { 0.0 }).collect();
                let bm_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                    bm_low.kernel.body.stmts().unwrap(), Some("smem_sched"),
                    bm_prog.schedule.grid, [1; 3], bm_prog.schedule.block[0],
                    bm_low.smem_bytes,
                    &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_ret_0"]),
                    vec![bf16_bytes(&q64), bf16_bytes(&q64), bf16_bytes(&v64), mask64, bf16_bytes(&w64), vec![0u8; sq * n_out * 4]],
                ).unwrap();
                let bm_got = read_f32s(&bm_run.buffers[5]);
                for r in [0usize, 31, 32, 63] {
                    assert!((bm_got[r * n_out] - 2.0).abs() < 1e-3, "64x64 bool-mask row {r}: got {}", bm_got[r * n_out]);
                }
            }

            // (d) Production `rime.recurrence_chunk_o` (`[q, k, v_new, h_chunks, decay, W_o] -> [Y, scores, qg]`)
            //     multi-head GQA (`Hk=2, Hv=4`, `B=1, T=16, C=8, Dk=8, Dv=8, N=8`, base-2 `PerHead` decay),
            //     matching standalone `chunk_fwd.rs` `round(Q * 2^g) @ H` rounding parity.
            {
                let (b, t, c_sz, hk, hv, dk, dv, n_out) = (1usize, 16usize, 8usize, 2usize, 4usize, 8usize, 8usize, 8usize);
                let nc = t / c_sz;
                let rec_dag = mk_reduce_dag(
                    vec![
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![b as u64, t as u64, hk as u64, dk as u64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![b as u64, t as u64, hk as u64, dk as u64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![b as u64, t as u64, hv as u64, dv as u64] },
                        FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![b as u64, hv as u64, nc as u64, dk as u64, dv as u64] },
                        FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![b as u64, t as u64, hv as u64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![(hv * dv) as u64, n_out as u64] },
                    ],
                    vec![
                        FusedOutputSlot {
                            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
                            dtype: ScalarDType::F32,
                            shape: vec![(b * t) as u64, n_out as u64],
                            escapes: true,
                        },
                        FusedOutputSlot {
                            source: FusedValueRef::StageOutput { stage: 0, output: 1 },
                            dtype: ScalarDType::Bf16,
                            shape: vec![b as u64, t as u64, hv as u64, c_sz as u64],
                            escapes: true,
                        },
                        FusedOutputSlot {
                            source: FusedValueRef::StageOutput { stage: 0, output: 2 },
                            dtype: ScalarDType::Bf16,
                            shape: vec![b as u64, t as u64, hv as u64, dk as u64],
                            escapes: true,
                        },
                    ],
                    vec![
                        FusedStage {
                            kind: FusedStageKind::Recurrence {
                                kind: FusedRecurrenceKind::ChunkO,
                                chunk_size: c_sz as u32,
                                heads_k: hk as u32,
                                heads_v: hv as u32,
                                head_dim: dk as u32,
                                value_dim: dv as u32,
                                decay: FusedDecayKind::PerHead,
                                delta_rule: true,
                                has_write_gate: false,
                                has_chunks: false,
                                has_own: false,
                                score_tape: true,
                                query_tape: true,
                                readout: FusedReadout::After,
                                ranks: 1,
                                wide: false,
                                whole: false,
                                step_exponents: false,
                            },
                            operands: (0..5u32).map(FusedValueRef::ExternalInput).collect(),
                            result_dtypes: vec![ScalarDType::Bf16, ScalarDType::Bf16, ScalarDType::Bf16],
                            result_shapes: vec![
                                vec![b as u64, t as u64, hv as u64, dv as u64],
                                vec![b as u64, t as u64, hv as u64, c_sz as u64],
                                vec![b as u64, t as u64, hv as u64, dk as u64],
                            ],
                        },
                        mk_gemm(
                            (b * t) as u64, n_out as u64, (hv * dv) as u64,
                            FusedValueRef::StageOutput { stage: 0, output: 0 },
                            FusedValueRef::ExternalInput(5),
                            ScalarDType::F32,
                        ),
                    ],
                );
                let rec_bytes = rec_dag.encode();
                assert_eq!(TiledFusedDag::decode(&rec_bytes).unwrap(), rec_dag);
                let rg_prog = build_tiled_fused_program("fused_chunk_o_gemm", &rec_dag, &caps_h).unwrap();
                let rg_low = NvidiaPtxLowerer.lower_tiled(&rg_prog, &TargetSm::Sm90a).unwrap();
                assert_eq!(rg_low.abi.zeroed_ret_indices, vec![0]);
                let rg_audited = audit_protocol(&rg_low.kernel, &rg_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0).unwrap();
                assert!(rg_audited.defects.is_empty(), "fused_chunk_o_gemm overlap defects: {:?}", rg_audited.defects);
                let qr: Vec<f32> = (0..b * t * hk * dk).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
                let kr: Vec<f32> = (0..b * t * hk * dk).map(|i| ((i % 7) as f32 - 3.0) * 0.125).collect();
                let vr: Vec<f32> = (0..b * t * hv * dv).map(|i| ((i % 3) as f32 - 1.0) * 0.5).collect();
                let hr: Vec<f32> = (0..b * hv * nc * dk * dv).map(|i| ((i % 5) as f32 - 2.0) * 0.125).collect();
                let gr: Vec<f32> = (0..b * t * hv).map(|i| -0.05 * ((i % c_sz) as f32 + 1.0)).collect();
                let wr: Vec<f32> = (0..hv * dv * n_out).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
                let rg_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                    rg_low.kernel.body.stmts().unwrap(), Some("smem_sched"),
                    rg_prog.schedule.grid, [1; 3], rg_prog.schedule.block[0],
                    rg_low.smem_bytes,
                    &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_arg_5", "p_ret_0", "p_ret_1", "p_ret_2"]),
                    vec![
                        bf16_bytes(&qr), bf16_bytes(&kr), bf16_bytes(&vr), to_f32_bytes(&hr),
                        to_f32_bytes(&gr), bf16_bytes(&wr),
                        vec![0u8; b * t * n_out * 4],
                        vec![0u8; b * t * hv * c_sz * 2],
                        vec![0u8; b * t * hv * dk * 2],
                    ],
                ).unwrap();
                let y_got = read_f32s(&rg_run.buffers[6]);
                let sc_got = read_bf16s(&rg_run.buffers[7]);
                let qg_got = read_bf16s(&rg_run.buffers[8]);
                for ci in 0..nc {
                    for li in [0usize, 3, 7] {
                        let ti = ci * c_sz + li;
                        let mut y_want = vec![0.0f32; n_out];
                        for hvi in 0..hv {
                            let hki = hvi / (hv / hk);
                            let gi = gr[ti * hv + hvi];
                            let dec_i = 2.0f32.powf(gi);
                            let qg_w = bf16_to_f32(f32_to_bf16(qr[(ti * hk + hki) * dk] * dec_i));
                            assert!((qg_got[(ti * hv + hvi) * dk] - qg_w).abs() < 2e-2, "ChunkO qg tape");
                            let mut s_row = vec![0.0f32; c_sz];
                            for (lj, slot) in s_row.iter_mut().enumerate().take(li + 1) {
                                let tj = ci * c_sz + lj;
                                let gj = gr[tj * hv + hvi];
                                let dot: f32 = (0..dk).map(|d| qr[(ti * hk + hki) * dk + d] * kr[(tj * hk + hki) * dk + d]).sum();
                                *slot = bf16_to_f32(f32_to_bf16(dot * 2.0f32.powf(gi - gj)));
                            }
                            assert!((sc_got[(ti * hv + hvi) * c_sz + li] - s_row[li]).abs() < 2e-2, "ChunkO score tape");
                            let o_h: Vec<f32> = (0..dv)
                                .map(|dj| {
                                    let inter: f32 = (0..dk)
                                        .map(|di| {
                                            let qg_d = bf16_to_f32(f32_to_bf16(qr[(ti * hk + hki) * dk + di] * dec_i));
                                            let h_d = bf16_to_f32(f32_to_bf16(hr[((hvi * nc + ci) * dk + di) * dv + dj]));
                                            qg_d * h_d
                                        })
                                        .sum::<f32>();
                                    let intra: f32 = (0..=li)
                                        .map(|lj| s_row[lj] * vr[((ci * c_sz + lj) * hv + hvi) * dv + dj])
                                        .sum();
                                    bf16_to_f32(f32_to_bf16(inter + intra))
                                })
                                .collect();
                            for c in 0..n_out {
                                y_want[c] += (0..dv).map(|dj| o_h[dj] * wr[(hvi * dv + dj) * n_out + c]).sum::<f32>();
                            }
                        }
                        for c in [0usize, 3, 7] {
                            let g = y_got[ti * n_out + c];
                            assert!((g - y_want[c]).abs() < 3e-2, "ChunkO->Gemm ({ti},{c}): got {g}, want {}", y_want[c]);
                        }
                    }
                }

                // Exact inter-chunk rounding discriminator (`Q=(0.5, 0.75), g=-0.25, H=(3, -2), V=0, W=I`):
                // `round_bf16(Q * 2^g) @ H` gives `1/512`, whereas `(Q @ H) * 2^g` gives `0`!
                // Also verify `whole=true` keeps F32 `H` & `scores` un-narrowed into products.
                for whole in [false, true] {
                    let disc_dag = TiledFusedDag {
                        version: TILED_FUSED_DAG_VERSION,
                        inputs: vec![
                            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 2, 1, 2] },
                            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 2, 1, 2] },
                            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 2, 1, 2] },
                            FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![1, 1, 1, 2, 2] },
                            FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![1, 2, 1] },
                            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![2, 2] },
                        ],
                        outputs: vec![FusedOutputSlot {
                            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
                            dtype: ScalarDType::F32, shape: vec![2, 2], escapes: true,
                        }],
                        stages: vec![
                            FusedStage {
                                kind: FusedStageKind::Recurrence {
                                    kind: FusedRecurrenceKind::ChunkO, chunk_size: 2, heads_k: 1, heads_v: 1,
                                    head_dim: 2, value_dim: 2, decay: FusedDecayKind::PerHead, delta_rule: true,
                                    has_write_gate: false, has_chunks: false, has_own: false,
                                    score_tape: false, query_tape: false, readout: FusedReadout::After,
                                    ranks: 1, wide: false, whole, step_exponents: false,
                                },
                                operands: (0..5u32).map(FusedValueRef::ExternalInput).collect(),
                                result_dtypes: vec![ScalarDType::Bf16],
                                result_shapes: vec![vec![1, 2, 1, 2]],
                            },
                            mk_gemm(2, 2, 2, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(5), ScalarDType::F32),
                        ],
                        bridges: vec![FusedBridge {
                            producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
                            handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Smem,
                        }],
                        accurate: false,
                    };
                    let dp = build_tiled_fused_program("fused_chunk_o_disc", &disc_dag, &caps_h).unwrap();
                    let dl = NvidiaPtxLowerer.lower_tiled(&dp, &TargetSm::Sm90a).unwrap();
                    let dr = crate::codegen::machine::launch::try_run_ptx_stmts(
                        dl.kernel.body.stmts().unwrap(), Some("smem_sched"),
                        dp.schedule.grid, [1; 3], dp.schedule.block[0], dl.smem_bytes,
                        &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_arg_3", "p_arg_4", "p_arg_5", "p_ret_0"]),
                        vec![
                            bf16_bytes(&[0.5, 0.75, 0.0, 0.0]),
                            bf16_bytes(&[0.0; 4]),
                            bf16_bytes(&[0.0; 4]),
                            to_f32_bytes(&[3.0, 0.0, -2.0, 0.0]),
                            to_f32_bytes(&[-0.25, 0.0]),
                            bf16_bytes(&[1.0, 0.0, 0.0, 1.0]),
                            vec![0u8; 4 * 4],
                        ],
                    ).unwrap();
                    let y0 = read_f32s(&dr.buffers[6])[0];
                    if !whole {
                        assert!((y0 - (1.0 / 512.0)).abs() < 1e-6, "whole=false ChunkO must match round_bf16(Q*2^g)@H == 1/512, got {y0}");
                    } else {
                        assert!(y0.abs() < 1e-6, "whole=true ChunkO keeps FP32 Q*2^g@H == 0, got {y0}");
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_phase1_foundation_primitives_e2e() {
        use crate::codegen::tma::TmaSwizzle;
        use rime_schedule::tile_graph::TileDimMap;

        // 1. Blackwell 2-CTA `cta_group::2` persistent 2-wave (`512×256×192`, `local_m=128`,
        //    `tile_n=256`, `tile_k=64`, `stages=2`) with swizzled `B128` TMA `RingCycle`,
        //    `GridMod(X, 2)` split-B, chunked `TMEM -> GMEM` BF16 `B128` TMA store, `setmaxnreg`,
        //    and exact `plan_tiled_schedule_smem` agreement.
        {
            let (m, n, k) = (512usize, 256usize, 192usize);
            let (local_m, tile_n, tile_k, stages) = (128u64, 256u64, 64u64, 2u32);
            let a_bytes = local_m * tile_k * 2;
            let b_bytes = tile_k * (tile_n / 2) * 2;
            let c_bytes = local_m * tile_n * 2;
            let stage_bytes = (a_bytes + b_bytes).next_multiple_of(128);
            let mut a_s = TensorView::row_major(3, ScalarDType::Bf16, vec![local_m, tile_k], &["m", "k"], MemorySpace::Smem, false);
            a_s.swizzle = rime_cute::SwizzleMode::B128;
            let mut b_s = TensorView::row_major(4, ScalarDType::Bf16, vec![tile_k, tile_n / 2], &["k", "n"], MemorySpace::Smem, false);
            b_s.swizzle = rime_cute::SwizzleMode::B128;
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![local_m, tile_k], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![tile_k, tile_n / 2], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![local_m, tile_n], &["m", "n"], MemorySpace::Gmem, true),
                a_s,
                b_s,
                TensorView::row_major(5, ScalarDType::F32, vec![local_m, tile_n], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: tile_n as u32, cta_group: 2, role: 1 },
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                // Unified rolling TMA `RingCycle` K-loop (split into disjoint producer/consumer roles).
                ScheduleOp::LoopStart { trip_count_hint: 3, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive {
                    barrier: 0, role: 0, scope: Scope::Cluster, slot: 0,
                    tx_bytes: a_bytes + b_bytes, masked_drain: false,
                },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cluster, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 256, k: 64, cta_group: 2, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 1, multicast_mask: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: 1 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: tile_n as u32, cta_group: 2, role: 1 },
            ];
            let sched = KernelSchedule {
                name: "e2e_p1_bw_2cta_pers_tma_store".into(),
                family: KernelFamily::Gemm,
                variant: LaunchVariant::Main,
                precision: PrecisionMode::FastDefault,
                grid: [2, 1, 1],
                block: [256, 1, 1],
                cluster: [2, 1, 1],
                cta_group: 2,
                roles: vec![
                    RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
                    RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
                ],
                views,
                barriers: vec![
                    BarrierSpec { id: 0, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: true },
                    BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                ],
                rings: vec![RingSpec {
                    id: 0, space: MemorySpace::Smem, stages,
                    bytes_per_stage: stage_bytes, full_barrier: 0, empty_barrier: 1,
                    producer_role: 0, consumer_role: 1,
                }],
                ops,
                requires_gradient_barrier: false,
            };
            let tile_maps = vec![
                ViewTileMap {
                    view_id: 0,
                    global_shape: vec![m as u64, k as u64],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: local_m },
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(1), step: tile_k },
                    ],
                },
                ViewTileMap {
                    view_id: 1,
                    global_shape: vec![k as u64, n as u64],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(1), step: tile_k },
                        TileDimMap {
                            axis: 1,
                            source: TileIndexSource::GridMod { axis: GridAxis::X, modulus: 2 },
                            step: tile_n / 2,
                        },
                    ],
                },
                ViewTileMap {
                    view_id: 2,
                    global_shape: vec![m as u64, n as u64],
                    mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: local_m }],
                },
            ];
            let op_attachments = BTreeMap::from([
                (3, TileOpAttachment::PersistentTileLoop { tiles_m: 2, tiles_n: 1, group_x: 1, unit_ctas: 2, k_tiles: 3 }),
                (5, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (6, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (7, TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(1), drain: DrainMode::Store, defer_wait: false }),
                (8, TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(1), drain: DrainMode::Store, defer_wait: false }),
                (9, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (10, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (11, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (12, TileOpAttachment::ProductAccum {
                    transpose_lhs: false, transpose_rhs: false, accumulate_after_first: true, defer_wait: true,
                }),
                (13, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (14, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (15, TileOpAttachment::RingCycle { loop_depth: 1 }),
                (17, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false }),
            ]);
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps,
                op_attachments,
                physical_layout: None,
            };
            let planned_smem = plan_tiled_schedule_smem(&prog, TargetSm::Sm103a)
                .expect("plan_tiled_schedule_smem");
            let lowered = NvidiaPtxLowerer
                .lower_tiled(&prog, &TargetSm::Sm103a)
                .expect("lower Blackwell 2-CTA persistent TMA store");
            assert_eq!(planned_smem, lowered.smem_bytes, "plan_tiled_schedule_smem must match lowered smem_bytes");
            assert_eq!(lowered.abi.tma_expectations.len(), 3);
            assert_eq!(lowered.abi.tma_expectations[2].swizzle, TmaSwizzle::B128);
            let aud = audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0)
                .expect("audit Blackwell 2-CTA persistent");
            assert!(aud.defects.is_empty(), "Blackwell 2-CTA persistent defects: {:?}", aud.defects);
            let a: Vec<f32> = (0..m * k).map(|i| (((i * 5 + 1) % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..k * n).map(|i| (((i * 3 + 2) % 9) as f32 - 4.0) * 0.25).collect();
            let b_exp = &lowered.abi.tma_expectations[1];
            let c_exp = &lowered.abi.tma_expectations[2];
            let tma_a = ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf: 0, rows: m as u32, cols: k as u32, box_rows: 128, box_cols: 64, elem_bytes: 2 }),
                TmaSwizzle::B128,
            );
            let tma_b = ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf: 1, rows: k as u32, cols: n as u32, box_rows: 64, box_cols: b_exp.box_dim[0], elem_bytes: 2 }),
                b_exp.swizzle,
            );
            let tma_c = ParamVal::Writable(Box::new(ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf: 2, rows: m as u32, cols: n as u32, box_rows: c_exp.box_dim[1], box_cols: 64, elem_bytes: 2 }),
                TmaSwizzle::B128,
            )));
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(),
                Some("smem_sched"),
                [2, 1, 1],
                [2, 1, 1],
                256,
                lowered.smem_bytes,
                &[("tma_arg_0", tma_a), ("tma_arg_1", tma_b), ("tma_ret_0", tma_c)],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0xADu8; m * n * 2]],
            )
            .expect("run Blackwell 2-CTA persistent");
            for r in [0usize, 63, 127, 128, 255, 256, 383, 384, 511] {
                for c in [0usize, 63, 127, 128, 191, 255] {
                    let want: f32 = (0..k).map(|kk| a[r * k + kk] * b[kk * n + c]).sum();
                    let want_bits = (want.to_bits().wrapping_add(0x7fff + ((want.to_bits() >> 16) & 1)) >> 16) as u16;
                    let idx = (r * n + c) * 2;
                    let got_bits = u16::from_le_bytes([run.buffers[2][idx], run.buffers[2][idx + 1]]);
                    assert_eq!(got_bits, want_bits, "Blackwell 2-CTA persistent mismatch at ({r},{c})");
                }
            }
        }

        // 2. Hopper `Sm90a` 3-role 384t 2-WG (`setmaxnreg(40, 232, 232)`) + `with_shared_backing`
        //    (WG0 & WG1 sharing `tma_arg_0`, `tma_arg_1`, `tma_ret_0`) + `TileIndexSource::Const` +
        //    3-stage `WgmmaRingPipe` `RingCycle` + `Reg -> GMEM` `stmatrix` TMA store.
        {
            let (m, n, k, stages) = (128usize, 64usize, 192usize, 3u32);
            let ab = 64u64 * 64 * 2;
            let bb = 64u64 * 64 * 2;
            let cb = 64u64 * 64 * 2;
            let stage_b = (ab + bb).next_multiple_of(128);
            let mk_s = |id, n0, n1| {
                let mut v = TensorView::row_major(id, ScalarDType::Bf16, vec![64, 64], &[n0, n1], MemorySpace::Smem, false);
                v.swizzle = rime_cute::SwizzleMode::B128;
                v
            };
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Gmem, false), // A0 backing
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Gmem, false), // A1 alias -> 0
                TensorView::row_major(2, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false), // B0 backing
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false), // B1 alias -> 2
                TensorView::row_major(4, ScalarDType::Bf16, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),  // C0 backing
                TensorView::row_major(5, ScalarDType::Bf16, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),  // C1 alias -> 4
                mk_s(6, "m", "k"),
                mk_s(7, "k", "n"),
                mk_s(8, "m", "k"),
                mk_s(9, "k", "n"),
                TensorView::row_major(10, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),  // Acc0
                TensorView::row_major(11, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),  // Acc1
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::BarrierInit { barrier: 2, role: 0 },
                ScheduleOp::BarrierInit { barrier: 3, role: 0 },
                // Unified rolling TMA `RingCycle` K-loop across Producer (role 0) + WG0 (role 1) + WG1 (role 2).
                ScheduleOp::LoopStart { trip_count_hint: 3, role: 0 },
                // Ring 0: Producer -> WG0
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: ab + bb, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 6, ring: Some(0), slot: 0, bytes: ab, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 7, ring: Some(0), slot: 0, bytes: bb, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::Product { lhs: 6, rhs: 7, acc: 10, m: 64, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                // Ring 1: Producer -> WG1
                ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 2, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: ab + bb, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 8, ring: Some(1), slot: 0, bytes: ab, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 3, dst: 9, ring: Some(1), slot: 0, bytes: bb, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 2, role: 2, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: false, role: 2 },
                ScheduleOp::Product { lhs: 8, rhs: 9, acc: 11, m: 64, n: 64, k: 64, cta_group: 1, role: 2 },
                ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: false, role: 2 },
                ScheduleOp::BarrierArrive { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 3, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                // WG0 -> rows `[0..64)`, WG1 -> rows `[64..128)` via `Reg -> GMEM` `stmatrix` TMA store.
                ScheduleOp::AsyncCopy { src: 10, dst: 4, ring: None, slot: 0, bytes: cb, role: 1, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 11, dst: 5, ring: None, slot: 0, bytes: cb, role: 2, multicast_mask: 0 },
            ];
            let sched = KernelSchedule {
                name: "e2e_p1_hopper_shared_backing_reg_tma".into(),
                family: KernelFamily::Gemm, variant: LaunchVariant::Main,
                precision: PrecisionMode::FastDefault,
                grid: [1, 1, 1], block: [384, 1, 1], cluster: [1, 1, 1], cta_group: 1,
                roles: vec![
                    RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
                    RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
                    RoleSpec { id: 2, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
                ],
                views,
                barriers: (0..4)
                    .map(|id| BarrierSpec { id, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: id % 2 == 0 })
                    .collect(),
                rings: vec![
                    RingSpec {
                        id: 0, space: MemorySpace::Smem, stages,
                        bytes_per_stage: stage_b, full_barrier: 0, empty_barrier: 1,
                        producer_role: 0, consumer_role: 1,
                    },
                    RingSpec {
                        id: 1, space: MemorySpace::Smem, stages,
                        bytes_per_stage: stage_b, full_barrier: 2, empty_barrier: 3,
                        producer_role: 0, consumer_role: 2,
                    },
                ],
                ops,
                requires_gradient_barrier: false,
            };
            let tile_maps = vec![
                ViewTileMap {
                    view_id: 0, global_shape: vec![128, 192],
                    mappings: vec![
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 64 },
                    ],
                },
                ViewTileMap {
                    view_id: 1, global_shape: vec![128, 192],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Const, step: 64 },
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 64 },
                    ],
                },
                ViewTileMap {
                    view_id: 2, global_shape: vec![192, 64],
                    mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 }],
                },
                ViewTileMap {
                    view_id: 3, global_shape: vec![192, 64],
                    mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 }],
                },
                ViewTileMap {
                    view_id: 4, global_shape: vec![128, 64],
                    mappings: vec![],
                },
                ViewTileMap {
                    view_id: 5, global_shape: vec![128, 64],
                    mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Const, step: 64 }],
                },
            ];
            let mut op_attachments = BTreeMap::new();
            for base in [5usize, 16usize] {
                for off in [0, 1, 4, 5, 6, 8, 9, 10] {
                    op_attachments.insert(base + off, TileOpAttachment::RingCycle { loop_depth: 0 });
                }
                for off in [2, 3] {
                    op_attachments.insert(base + off, TileOpAttachment::TmaTransfer {
                        ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false,
                    });
                }
                op_attachments.insert(base + 7, TileOpAttachment::ProductAccum {
                    transpose_lhs: false, transpose_rhs: false, accumulate_after_first: true, defer_wait: true,
                });
            }
            for idx in [28usize, 29usize] {
                op_attachments.insert(idx, TileOpAttachment::TmaTransfer {
                    ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false,
                });
            }
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps,
                op_attachments,
                physical_layout: None,
            }
            .with_shared_backing(1, 0)
            .with_shared_backing(3, 2)
            .with_shared_backing(5, 4);

            // Negative witness: conflicting `with_shared_backing` on same alias must reject.
            let bad_conflict = prog.clone().with_shared_backing(1, 2);
            assert!(NvidiaPtxLowerer.lower_tiled(&bad_conflict, &TargetSm::Sm90a).is_err());

            let lowered = NvidiaPtxLowerer
                .lower_tiled(&prog, &TargetSm::Sm90a)
                .expect("lower Hopper shared_backing + Reg TMA store");
            assert_eq!(lowered.abi.tma_expectations.len(), 3, "shared_backing must collapse to 3 TMA args/rets");
            assert_eq!(lowered.abi.ret_specs.len(), 1, "shared_backing must expose 1 shared output C");
            let aud = audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), 0)
                .expect("audit Hopper shared_backing");
            assert!(aud.defects.is_empty(), "Hopper shared_backing defects: {:?}", aud.defects);
            let ha: Vec<f32> = (0..m * k).map(|i| (((i * 3 + 1) % 7) as f32 - 3.0) * 0.25).collect();
            let hb: Vec<f32> = (0..k * n).map(|i| (((i * 5 + 2) % 9) as f32 - 4.0) * 0.25).collect();
            let tma_a = ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf: 0, rows: 128, cols: 192, box_rows: 64, box_cols: 64, elem_bytes: 2 }),
                TmaSwizzle::B128,
            );
            let tma_b = ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf: 1, rows: 192, cols: 64, box_rows: 64, box_cols: 64, elem_bytes: 2 }),
                TmaSwizzle::B128,
            );
            let tma_c = ParamVal::Writable(Box::new(ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf: 2, rows: 128, cols: 64, box_rows: 64, box_cols: 64, elem_bytes: 2 }),
                TmaSwizzle::B128,
            )));
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                lowered.kernel.body.stmts().unwrap(),
                Some("smem_sched"),
                [1, 1, 1],
                [1, 1, 1],
                384,
                lowered.smem_bytes,
                &[("tma_arg_0", tma_a), ("tma_arg_1", tma_b), ("tma_ret_0", tma_c)],
                vec![bf16_bytes(&ha), bf16_bytes(&hb), vec![0xADu8; m * n * 2]],
            )
            .expect("run Hopper shared_backing + Reg TMA store");
            for r in [0usize, 31, 63, 64, 95, 127] {
                for c in [0usize, 31, 63] {
                    let want: f32 = (0..k).map(|kk| ha[r * k + kk] * hb[kk * n + c]).sum();
                    let want_bits = (want.to_bits().wrapping_add(0x7fff + ((want.to_bits() >> 16) & 1)) >> 16) as u16;
                    let idx = (r * n + c) * 2;
                    let got_bits = u16::from_le_bytes([run.buffers[2][idx], run.buffers[2][idx + 1]]);
                    assert_eq!(got_bits, want_bits, "Hopper shared_backing mismatch at ({r},{c})");
                }
            }
        }

        // 3. Hopper `Sm90a` 256t single-role `SubWg(0)`/`SubWg(1)` + multi-accumulator
        //    `pending_wgmma_fifo` + `TileIndexSource::Const`.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),
                TensorView::row_major(7, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 4, rhs: 5, acc: 6, m: 64, n: 64, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::Product { lhs: 4, rhs: 5, acc: 7, m: 64, n: 64, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 2, ring: None, slot: 0, bytes: 64 * 64 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 7, dst: 3, ring: None, slot: 0, bytes: 64 * 64 * 4, role: 0, multicast_mask: 0 },
            ];
            let sched = KernelSchedule::uniform_single_role(
                "e2e_p1_hopper_subwg_fifo", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 256, views, ops,
            );
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([
                    (2, TileOpAttachment::SubWg {
                        wg: 0,
                        inner: Some(Box::new(TileOpAttachment::ProductAccum {
                            transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true,
                        })),
                    }),
                    (3, TileOpAttachment::SubWg {
                        wg: 1,
                        inner: Some(Box::new(TileOpAttachment::ProductAccum {
                            transpose_lhs: false, transpose_rhs: true, accumulate_after_first: false, defer_wait: true,
                        })),
                    }),
                    (4, TileOpAttachment::SubWg { wg: 0, inner: None }),
                    (5, TileOpAttachment::SubWg { wg: 1, inner: None }),
                ]),
                physical_layout: None,
            };
            let low = NvidiaPtxLowerer
                .lower_tiled(&prog, &TargetSm::Sm90a)
                .expect("lower Hopper 256t SubWg FIFO");
            assert!(low.ptx_text.contains("shr.u32 %r_wg_idx, %r_tid, 7;"), "SubWg must derive %r_wg_idx");
            let a: Vec<f32> = (0..64 * 64).map(|i| (((i * 3 + 1) % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..64 * 64).map(|i| (((i * 5 + 2) % 9) as f32 - 4.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 256, low.smem_bytes,
                &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0", "p_ret_1"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 64 * 64 * 4], vec![0u8; 64 * 64 * 4]],
            )
            .expect("run Hopper 256t SubWg FIFO");
            let c0 = read_f32s(&run.buffers[2]);
            let c1 = read_f32s(&run.buffers[3]);
            for r in [0usize, 31, 63] {
                for c in [0usize, 31, 63] {
                    let want0: f32 = (0..64).map(|kk| a[r * 64 + kk] * b[kk * 64 + c]).sum();
                    let want1: f32 = (0..64).map(|kk| a[r * 64 + kk] * b[c * 64 + kk]).sum();
                    assert_eq!(c0[r * 64 + c], want0, "SubWg(0) mismatch at ({r},{c})");
                    assert_eq!(c1[r * 64 + c], want1, "SubWg(1) mismatch at ({r},{c})");
                }
            }
        }

        // 4. Blackwell `Sm103a` vectorized 16B `Bf16` direct `TMEM -> GMEM` (`st.global.v4.b32`)
        //    + `LoopReuseWait` hoisting + detached 32t `TcgenCommit` sub-role WG partitioning.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![128, 64], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::BarrierInit { barrier: 2, role: 0 },
                ScheduleOp::BarrierInit { barrier: 3, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 2 },
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::BarrierArrive { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 2, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 2 },
            ];
            let sched = KernelSchedule {
                name: "e2e_p1_bw_reuse_wait_v4_bf16".into(),
                family: KernelFamily::Gemm,
                variant: LaunchVariant::Main,
                precision: PrecisionMode::FastDefault,
                grid: [1, 1, 1],
                block: [256, 1, 1],
                cluster: [1, 1, 1],
                cta_group: 1,
                roles: vec![
                    RoleSpec { id: 0, kind: RoleKind::Producer, threads: 96, reg_target: Some(40) },
                    RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: Some(40) },
                    RoleSpec { id: 2, kind: RoleKind::Epilogue, threads: 128, reg_target: Some(232) },
                ],
                views,
                barriers: (0..4)
                    .map(|id| BarrierSpec { id, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false })
                    .collect(),
                rings: Vec::new(),
                ops,
                requires_gradient_barrier: false,
            };
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![128, 128], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 64 }] },
                    ViewTileMap { view_id: 1, global_shape: vec![128, 64], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![128, 64], mappings: vec![] },
                ],
                op_attachments: BTreeMap::from([
                    (11, TileOpAttachment::ProductAccum {
                        transpose_lhs: false, transpose_rhs: false, accumulate_after_first: true, defer_wait: true,
                    }),
                    (12, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 }),
                    (13, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 }),
                    (15, TileOpAttachment::LoopReuseWait { loop_depth: 0, before_view: 3 }),
                ]),
                physical_layout: None,
            };
            let low = NvidiaPtxLowerer
                .lower_tiled(&prog, &TargetSm::Sm103a)
                .expect("lower Blackwell LoopReuseWait + v4 BF16 TMEM drain");
            assert!(low.ptx_text.contains("st.global.v4.b32"), "direct BF16 TMEM->GMEM drain must vectorize to 16B");
            let a: Vec<f32> = (0..128 * 128).map(|i| (((i * 3 + 1) % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..128 * 64).map(|i| (((i * 5 + 2) % 9) as f32 - 4.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 256, low.smem_bytes,
                &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 128 * 64 * 2]],
            )
            .expect("run Blackwell LoopReuseWait + v4 BF16 TMEM drain");
            for r in [0usize, 63, 127] {
                for c in [0usize, 31, 63] {
                    let want: f32 = (0..128).map(|kk| a[r * 128 + kk] * b[kk * 64 + c]).sum();
                    let want_bits = (want.to_bits().wrapping_add(0x7fff + ((want.to_bits() >> 16) & 1)) >> 16) as u16;
                    let idx = (r * 64 + c) * 2;
                    let got_bits = u16::from_le_bytes([run.buffers[2][idx], run.buffers[2][idx + 1]]);
                    assert_eq!(got_bits, want_bits, "LoopReuseWait v4 BF16 mismatch at ({r},{c})");
                }
            }
        }
    }

    #[test]
    fn tiled_w2_smem_overlay_bulk_wait_subrole_and_gapped_ts_e2e() {
        use rime_cute::TmaSwizzle;
        use rime_schedule::physical_layout::{
            PhysicalSmemLayout, SmemOverlaySlab, SmemRegion, SmemSlabMember, TmemColumnLayout,
            TmemSlicePlacement,
        };
        use rime_schedule::tile_graph::TileDimMap;

        // 1. Exact 232,448 B Blackwell 128Q×128K bwd SMEM overlay map + compact tail packing:
        //    Logical SMEM = 64K(Q×2) + 32K(dO) + 32K(K) + 32K(V) + 32K(dS) + 64K(4×16K dQ) +
        //    64K(dKV) + 1.5K(stats) = 329,216 B > 232,448 B (rejected without PhysicalSmemLayout!),
        //    while resolved physical SMEM with partial-overlap 64 KiB slab + compact tail fits
        //    <= 232,448 B exact!
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 128], &["q", "d"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![128, 128], &["q", "d"], MemorySpace::Gmem, true),
                // Persistent / ring views: Q×2 = 64 KiB, dO = 32 KiB, K = 32 KiB, V = 32 KiB
                TensorView::row_major(2, ScalarDType::Bf16, vec![128, 256], &["q", "d2"], MemorySpace::Smem, false), // 64 KiB
                TensorView::row_major(3, ScalarDType::Bf16, vec![128, 128], &["q", "d"], MemorySpace::Smem, false),  // 32 KiB
                TensorView::row_major(4, ScalarDType::Bf16, vec![128, 128], &["k", "d"], MemorySpace::Smem, false),  // 32 KiB
                TensorView::row_major(5, ScalarDType::Bf16, vec![128, 128], &["k", "d"], MemorySpace::Smem, false),  // 32 KiB
                // 64 KiB overlay slab members:
                //   dS: 2×16 KiB = 32 KiB at [0x0000..0x8000)
                //   dQ panels 0..3: 4×16 KiB at [0x0000..0x10000)
                //   terminal dKV staging: 64 KiB at [0x0000..0x10000)
                TensorView::row_major(6, ScalarDType::Bf16, vec![128, 128], &["q", "k"], MemorySpace::Smem, false),  // dS 32 KiB
                TensorView::row_major(7, ScalarDType::F32, vec![32, 128], &["q", "d"], MemorySpace::Smem, false),    // dQ0 16 KiB
                TensorView::row_major(8, ScalarDType::F32, vec![32, 128], &["q", "d"], MemorySpace::Smem, false),    // dQ1 16 KiB
                TensorView::row_major(9, ScalarDType::F32, vec![32, 128], &["q", "d"], MemorySpace::Smem, false),    // dQ2 16 KiB
                TensorView::row_major(10, ScalarDType::F32, vec![32, 128], &["q", "d"], MemorySpace::Smem, false),   // dQ3 16 KiB
                TensorView::row_major(11, ScalarDType::F32, vec![128, 128], &["k", "d"], MemorySpace::Smem, false),  // dKV 64 KiB
                // Stats: 3×128 F32 = 1,536 B
                TensorView::row_major(12, ScalarDType::F32, vec![384], &["st"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::GenericStore { dst: 2, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 3, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 4, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 5, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 12, space: MemorySpace::Smem, role: 0 },
                // Phase 1: dS [0..32K)
                ScheduleOp::GenericStore { dst: 6, space: MemorySpace::Smem, role: 0 },
                // Phase 2: 4 independent dQ panels [0..64K)
                ScheduleOp::GenericStore { dst: 7, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 8, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 9, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 10, space: MemorySpace::Smem, role: 0 },
                // Phase 3: terminal dKV [0..64K) -> output
                ScheduleOp::GenericStore { dst: 11, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 },
                ScheduleOp::AsyncCopy { src: 11, dst: 1, ring: None, slot: 0, bytes: 65_536, role: 0, multicast_mask: 0 },
            ];
            let sched = KernelSchedule::uniform_single_role(
                "w2_bwd_232k_overlay_map", KernelFamily::Attention, LaunchVariant::Backward,
                [1, 1, 1], 128, views, ops,
            );
            let no_overlay = TiledProgram::single_tile(sched.clone());
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&no_overlay, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::Verify(rime_schedule::verify::VerifyFailure::SmemExceedsTarget))
                ),
                "without PhysicalSmemLayout, 329 KiB logical SMEM must exceed 232,448 B"
            );
            let overlay_layout = PhysicalSmemLayout {
                slabs: vec![SmemOverlaySlab {
                    name: "bwd_64k_overlay".into(),
                    align_bytes: 128,
                    members: vec![
                        SmemSlabMember { region: SmemRegion::View(6), byte_offset: 0, extent: 32_768 },
                        SmemSlabMember { region: SmemRegion::View(7), byte_offset: 0, extent: 16_384 },
                        SmemSlabMember { region: SmemRegion::View(8), byte_offset: 16_384, extent: 16_384 },
                        SmemSlabMember { region: SmemRegion::View(9), byte_offset: 32_768, extent: 16_384 },
                        SmemSlabMember { region: SmemRegion::View(10), byte_offset: 49_152, extent: 16_384 },
                        SmemSlabMember { region: SmemRegion::View(11), byte_offset: 0, extent: 65_536 },
                    ],
                }],
                compact_tail_packing: true,
            };
            let with_overlay = TiledProgram::single_tile(sched).with_physical_layout(overlay_layout);
            let low = NvidiaPtxLowerer.lower_tiled(&with_overlay, &TargetSm::Sm103a).expect("exact 232,448 B overlay lowers");
            assert!(
                low.smem_bytes <= 232_448,
                "128Q×128K bwd SMEM overlay map must fit <= 232,448 B, got {} B",
                low.smem_bytes
            );
            assert_eq!(low.smem_bytes, 229_376 + 1_536, "64K slab + 160K persistent + 1,536B compact stats = 230,912 B");
        }

        // 2. Delayed dQ panel source-release across 2-lap loop wrap (`TmaTransfer { defer_wait: true }`
        //    + `TmaBulkWait { read_remaining: 1 / 0 }`), verifying BOTH executable numerical parity
        //    AND static `SmemOverlayConflict` rejection when an async bulk read is not retired!
        {
            let panel_bytes = 8u64 * 8 * 4; // 256 B per panel
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, false), // panel A input
                TensorView::row_major(1, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, false), // panel B input
                TensorView::row_major(2, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, false), // dS input (overwrites panel A!)
                TensorView::row_major(3, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, true),  // dQ_A ReduceAdd out
                TensorView::row_major(4, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, true),  // dQ_B ReduceAdd out
                TensorView::row_major(5, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, true),  // dS out
                TensorView::row_major(6, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Smem, false), // dQ_A smem [0..256)
                TensorView::row_major(7, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Smem, false), // dQ_B smem [256..512)
                TensorView::row_major(8, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Smem, false), // dS smem   [0..256) (overlays dQ_A!)
            ];
            let ops = vec![
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 6, ring: None, slot: 0, bytes: panel_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 3, ring: None, slot: 0, bytes: panel_bytes, role: 0, multicast_mask: 0 }, // deferred TMA ReduceAdd group 0
                ScheduleOp::AsyncCopy { src: 1, dst: 7, ring: None, slot: 0, bytes: panel_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 7, dst: 4, ring: None, slot: 0, bytes: panel_bytes, role: 0, multicast_mask: 0 }, // deferred TMA ReduceAdd group 1
                // Retire panel A (`wait_group.read 1`) while panel B remains in flight!
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 },
                // Safe to overwrite overlapping `dS` [0..256) now that panel A's bulk read retired!
                ScheduleOp::AsyncCopy { src: 2, dst: 8, ring: None, slot: 0, bytes: panel_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 8, dst: 5, ring: None, slot: 0, bytes: panel_bytes, role: 0, multicast_mask: 0 },
                // Retire panel B (`wait_group.read 0`) before loop wrap rewrites panel B on lap 1!
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 },
                ScheduleOp::LoopEnd { role: 0 },
            ];
            let atts = BTreeMap::from([
                (2, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::ReduceAdd, defer_wait: true }),
                (4, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::ReduceAdd, defer_wait: true }),
                (5, TileOpAttachment::TmaBulkWait { read_remaining: 1 }),
                (8, TileOpAttachment::TmaBulkWait { read_remaining: 0 }),
            ]);
            let layout = PhysicalSmemLayout {
                slabs: vec![SmemOverlaySlab {
                    name: "panel_slab".into(),
                    align_bytes: 128,
                    members: vec![
                        SmemSlabMember { region: SmemRegion::View(6), byte_offset: 0, extent: panel_bytes },
                        SmemSlabMember { region: SmemRegion::View(7), byte_offset: panel_bytes, extent: panel_bytes },
                        SmemSlabMember { region: SmemRegion::View(8), byte_offset: 0, extent: panel_bytes },
                    ],
                }],
                compact_tail_packing: true,
            };
            let prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "w2_delayed_panel_bulk_wait", KernelFamily::Attention, LaunchVariant::Backward,
                    [1, 1, 1], 32, views, ops,
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![8, 8], mappings: vec![] },
                    ViewTileMap { view_id: 1, global_shape: vec![8, 8], mappings: vec![] },
                    ViewTileMap { view_id: 2, global_shape: vec![8, 8], mappings: vec![] },
                    ViewTileMap { view_id: 3, global_shape: vec![8, 8], mappings: vec![] },
                    ViewTileMap { view_id: 4, global_shape: vec![8, 8], mappings: vec![] },
                    ViewTileMap { view_id: 5, global_shape: vec![8, 8], mappings: vec![] },
                ],
                op_attachments: atts,
                physical_layout: Some(layout),
            };
            // Negative witness A: missing `TmaBulkWait(1)` before overwriting overlapping `dS` MUST fail.
            let mut bad_mid = prog.clone();
            bad_mid.op_attachments.remove(&5);
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&bad_mid, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::SmemOverlayConflict { .. }))
                ),
                "overwriting overlapping dS while panel A TMA bulk read is unretired must fail"
            );
            // Negative witness B: missing `TmaBulkWait(0)` before loop wrap rewrites panel B MUST fail!
            let mut bad_wrap = prog.clone();
            bad_wrap.op_attachments.remove(&8);
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&bad_wrap, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::SmemOverlayConflict { .. }))
                ),
                "loop wrap overwriting panel B while panel B TMA bulk read is unretired must fail"
            );
            let lowered = NvidiaPtxLowerer.lower_tiled(&prog, &TargetSm::Sm103a).expect("delayed bulk wait lowers");
            let aud = audit_protocol(&lowered.kernel, &lowered.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(aud.defects.is_empty(), "delayed bulk wait protocol defects: {:?}", aud.defects);
            let stmts = lowered.kernel.body.stmts().unwrap();
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::BulkWait { pending: 1, read: true }, .. })));
            assert!(stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::BulkWait { pending: 0, read: true }, .. })));
            let a_in: Vec<f32> = (0..64).map(|i| (i as f32) + 1.0).collect();
            let b_in: Vec<f32> = (0..64).map(|i| (i as f32) * 0.5 - 3.0).collect();
            let ds_in: Vec<f32> = (0..64).map(|i| -(i as f32) * 2.0).collect();
            let mk_tma_out = |buf| ParamVal::Writable(Box::new(ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf, rows: 8, cols: 8, box_rows: 8, box_cols: 8, elem_bytes: 4 }),
                TmaSwizzle::None,
            )));
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts, Some("smem_sched"), [1; 3], [1; 3], 32, lowered.smem_bytes,
                &[
                    ("p_arg_0", ParamVal::Buf(0)), ("p_arg_1", ParamVal::Buf(1)), ("p_arg_2", ParamVal::Buf(2)),
                    ("tma_ret_0", mk_tma_out(3)), ("tma_ret_1", mk_tma_out(4)), ("p_ret_2", ParamVal::Buf(5)),
                ],
                vec![
                    to_f32_bytes(&a_in), to_f32_bytes(&b_in), to_f32_bytes(&ds_in),
                    vec![0u8; 256], vec![0u8; 256], vec![0u8; 256],
                ],
            ).expect("execute delayed panel bulk wait");
            let got_a = read_f32s(&run.buffers[3]);
            let got_b = read_f32s(&run.buffers[4]);
            let got_ds = read_f32s(&run.buffers[5]);
            for i in 0..64 {
                assert_eq!(got_a[i], a_in[i] * 2.0, "2-lap deferred TMA ReduceAdd panel A[{i}]");
                assert_eq!(got_b[i], b_in[i] * 2.0, "2-lap deferred TMA ReduceAdd panel B[{i}]");
                assert_eq!(got_ds[i], ds_in[i], "overlay dS[{i}] after panel A bulk wait");
            }
        }

        // 3. 512t (144/144/144/80) per-warp sub-role control WG + detached 32t MMA issuer +
        //    `TcgenCommit` multi-WG fan-out (+ 384t 232/232/40 acceptance + mismatched WG rejection).
        {
            let (m, n, k) = (128u64, 64u64, 64u64);
            let (ab, bb, cb) = (m * k * 2, k * n * 2, m * n * 4);
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![m, k], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![k, n], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![m, n], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![m, k], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![k, n], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![m, n], &["m", "n"], MemorySpace::Tmem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![m, n], &["m", "n"], MemorySpace::Smem, false),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 }, // ring full (TMA load -> detached 32t MMA)
                ScheduleOp::BarrierInit { barrier: 1, role: 0 }, // ring empty
                ScheduleOp::BarrierInit { barrier: 2, role: 0 }, // TcgenCommit -> WG0
                ScheduleOp::BarrierInit { barrier: 3, role: 0 }, // TcgenCommit -> WG1 (fan-out!)
                ScheduleOp::BarrierInit { barrier: 4, role: 0 }, // WG0 SMEM C ready -> Warp 2 TMA store
                ScheduleOp::BarrierInit { barrier: 5, role: 0 }, // WG0+WG1 TMEM reuse ack (expected=2) -> Warp 1
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                // Role 3 (WG3 Warp 0, 32t): TMA load A & B into ring 0
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 3 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 3, scope: Scope::Cta, slot: 0, tx_bytes: ab + bb, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: ab, role: 3, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: bb, role: 3, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 3 },
                // Role 4 (WG3 Warp 1, 32t DETACHED MMA ISSUER!): issue tcgen05.mma + fan-out TcgenCommit
                ScheduleOp::BarrierWait { barrier: 0, role: 4, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 4 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 64, k: 64, cta_group: 1, role: 4 },
                ScheduleOp::BarrierArrive { barrier: 2, role: 4, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false }, // TcgenCommit -> WG0
                ScheduleOp::BarrierArrive { barrier: 3, role: 4, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false }, // TcgenCommit -> WG1
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 4 },
                // Role 0 (WG0, 128t@144): wait bar 2, drain TMEM [0..64) -> SMEM 6, signal bar 4 & bar 5
                ScheduleOp::BarrierWait { barrier: 2, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 6, ring: None, slot: 0, bytes: cb, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 4, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierArrive { barrier: 5, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                // Role 1 (WG1, 128t@144): wait bar 3 (fan-out!), signal bar 5
                ScheduleOp::BarrierWait { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::BarrierArrive { barrier: 5, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                // Role 5 (WG3 Warp 2, 32t): wait bar 4, TMA store SMEM 6 -> GMEM 2
                ScheduleOp::BarrierWait { barrier: 4, role: 5, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 2, ring: None, slot: 0, bytes: cb, role: 5, multicast_mask: 0 },
                // Role 4 waits until BOTH WG0 and WG1 ack TMEM done
                ScheduleOp::BarrierWait { barrier: 5, role: 4, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
            ];
            let sched_512 = KernelSchedule {
                name: "w2_512t_subrole_detached_mma".into(),
                family: KernelFamily::Gemm,
                variant: LaunchVariant::Main,
                precision: PrecisionMode::FastDefault,
                grid: [1, 1, 1],
                block: [512, 1, 1],
                cluster: [1, 1, 1],
                cta_group: 1,
                roles: vec![
                    RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: Some(144) },
                    RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(144) },
                    RoleSpec { id: 2, kind: RoleKind::Consumer, threads: 128, reg_target: Some(144) },
                    RoleSpec { id: 3, kind: RoleKind::Producer, threads: 32, reg_target: Some(80) },
                    RoleSpec { id: 4, kind: RoleKind::Consumer, threads: 32, reg_target: Some(80) },
                    RoleSpec { id: 5, kind: RoleKind::Producer, threads: 32, reg_target: Some(80) },
                    RoleSpec { id: 6, kind: RoleKind::Producer, threads: 32, reg_target: Some(80) },
                ],
                views,
                barriers: vec![
                    BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                    BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                    BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                    BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                    BarrierSpec { id: 4, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                    BarrierSpec { id: 5, scope: Scope::Cta, expected_arrivals: 2, track_tx_bytes: false },
                ],
                rings: vec![RingSpec {
                    id: 0, space: MemorySpace::Smem, stages: 1,
                    bytes_per_stage: (ab + bb).next_multiple_of(128),
                    full_barrier: 0, empty_barrier: 1, producer_role: 3, consumer_role: 4,
                }],
                ops,
                requires_gradient_barrier: false,
            };
            let atts_512 = BTreeMap::from([
                (9, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false }),
                (10, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false }),
                (14, TileOpAttachment::ProductAccum { transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true }),
                (15, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 }),
                (16, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 }),
                (25, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false }),
            ]);
            let prog_512 = TiledProgram {
                schedule: sched_512.clone(),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![m, k], mappings: vec![] },
                    ViewTileMap { view_id: 1, global_shape: vec![k, n], mappings: vec![] },
                    ViewTileMap { view_id: 2, global_shape: vec![m, n], mappings: vec![] },
                ],
                op_attachments: atts_512.clone(),
                physical_layout: None,
            };
            // Negative check: mismatched sub-role reg_target inside WG3 (`80` vs `64`) must reject.
            let mut bad_sub = prog_512.clone();
            bad_sub.schedule.roles[4].reg_target = Some(64);
            assert!(NvidiaPtxLowerer.lower_tiled(&bad_sub, &TargetSm::Sm103a).is_err());

            // Negative check: non-issuer role 0 emitting `TcgenCommit` must reject.
            let mut bad_tc_role = prog_512.clone();
            if let ScheduleOp::BarrierArrive { role, .. } = &mut bad_tc_role.schedule.ops[15] {
                *role = 0;
            }
            assert!(NvidiaPtxLowerer.lower_tiled(&bad_tc_role, &TargetSm::Sm103a).is_err());

            // 384t (232/232/40) exact budget check (drop unused WG2 role 2, retune budgets).
            let mut prog_384 = prog_512.clone();
            prog_384.schedule.block = [384, 1, 1];
            prog_384.schedule.roles.remove(2);
            prog_384.schedule.roles[0].reg_target = Some(232);
            prog_384.schedule.roles[1].reg_target = Some(232);
            for r in &mut prog_384.schedule.roles[2..] {
                r.reg_target = Some(40);
            }
            let low_384 = NvidiaPtxLowerer.lower_tiled(&prog_384, &TargetSm::Sm103a).expect("384t 232/232/40 lowers");
            assert!(low_384.kernel.body.stmts().unwrap().iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: false, count: 40 }, .. })));
            assert!(low_384.kernel.body.stmts().unwrap().iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: true, count: 232 }, .. })));

            let low_512 = NvidiaPtxLowerer.lower_tiled(&prog_512, &TargetSm::Sm103a).expect("512t 144/144/144/80 lowers");
            let aud_512 = audit_protocol(&low_512.kernel, &low_512.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(aud_512.defects.is_empty(), "512t sub-role detached MMA defects: {:?}", aud_512.defects);
            let stmts_512 = low_512.kernel.body.stmts().unwrap();
            assert!(stmts_512.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: false, count: 80 }, .. })));
            assert!(stmts_512.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise: true, count: 144 }, .. })));
            assert_eq!(
                stmts_512.iter().filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Tcgen05Commit { .. }, .. })).count(),
                2,
                "detached 32t MMA issuer must emit 2 explicit TcgenCommit ops for multi-WG fan-out"
            );
            let a_in: Vec<f32> = (0..(m * k) as usize).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let b_in: Vec<f32> = (0..(k * n) as usize).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let ta = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: 128, cols: 64, box_rows: 128, box_cols: 64, elem_bytes: 2 }), TmaSwizzle::B128);
            let tb = ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 1, rows: 64, cols: 64, box_rows: 64, box_cols: 64, elem_bytes: 2 }), TmaSwizzle::B128);
            let tc = ParamVal::Writable(Box::new(ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 2, rows: 128, cols: 64, box_rows: 128, box_cols: 64, elem_bytes: 4 }), TmaSwizzle::None)));
            let run_512 = crate::codegen::machine::launch::try_run_ptx_stmts(
                stmts_512, Some("smem_sched"), [1; 3], [1; 3], 512, low_512.smem_bytes,
                &[("tma_arg_0", ta), ("tma_arg_1", tb), ("tma_ret_0", tc)],
                vec![bf16_bytes(&a_in), bf16_bytes(&b_in), vec![0u8; cb as usize]],
            ).expect("execute 512t detached 32t MMA + multi-WG fan-out");
            let got_512 = read_f32s(&run_512.buffers[2]);
            for r in [0usize, 63, 127] {
                for c in [0usize, 31, 63] {
                    let want: f32 = (0..64).map(|kk| a_in[r * 64 + kk] * b_in[kk * 64 + c]).sum();
                    assert_eq!(got_512[r * 64 + c], want, "512t detached 32t MMA ({r},{c})");
                }
            }
        }

        // 4. Two-WG gapped half-K TS-A (`P^T: 0, 8, 16, 24, 64, 72, 80, 88`) + packed BF16 LDTM
        //    + explicit TMEM slice reuse + paired 2-CTA TS-A K64 `[384..416)` with rank-1 completion!
        {
            // (4a) Two-WG gapped half-K TS-A: WG0 writes `[0..32)`, WG1 writes `[64..96)` (`STTM`),
            //      TS-form `tcgen05.mma` reads gapped `[0..32) U [64..96)` into `[128..256)` (`N=128`,
            //      192 live cols in 256-col TMEM), drains `[128..256)` to `C_g`, reuses `[128..256)`
            //      for a second turn, and drains packed BF16 `P^T` (`LDTM`) to verify exact mapping.
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["m", "k0"], MemorySpace::Gmem, false),  // P_lo
                TensorView::row_major(1, ScalarDType::Bf16, vec![128, 64], &["m", "k1"], MemorySpace::Gmem, false),  // P_hi
                TensorView::row_major(2, ScalarDType::Bf16, vec![128, 128], &["k", "n"], MemorySpace::Gmem, false),  // B
                TensorView::row_major(3, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Gmem, true),    // C out
                TensorView::row_major(4, ScalarDType::Bf16, vec![128, 128], &["m", "k"], MemorySpace::Gmem, true),   // P_roundtrip out
                TensorView::row_major(5, ScalarDType::Bf16, vec![128, 64], &["m", "k0"], MemorySpace::Smem, false),  // P_lo_s
                TensorView::row_major(6, ScalarDType::Bf16, vec![128, 64], &["m", "k1"], MemorySpace::Smem, false),  // P_hi_s
                TensorView::row_major(7, ScalarDType::Bf16, vec![128, 128], &["k", "n"], MemorySpace::Smem, false),  // B_s
                TensorView::row_major(8, ScalarDType::Bf16, vec![128, 64], &["m", "k0"], MemorySpace::Tmem, false),  // P_lo_t [0..32)
                TensorView::row_major(9, ScalarDType::Bf16, vec![128, 64], &["m", "k1"], MemorySpace::Tmem, false),  // P_hi_t [64..96)
                TensorView::row_major(10, ScalarDType::Bf16, vec![128, 128], &["m", "k"], MemorySpace::Tmem, false), // P_full_t gapped
                TensorView::row_major(11, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Tmem, false),  // C_t [128..256)
                TensorView::row_major(12, ScalarDType::Bf16, vec![128, 128], &["m", "k"], MemorySpace::Smem, false), // P_rt_s
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 }, // WG1 STTM done -> WG0
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
                // WG0 stages P_lo -> TMEM [0..32) and loads B
                ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 7, ring: None, slot: 0, bytes: 128 * 128 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 8, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 0, multicast_mask: 0 },
                // WG1 stages P_hi -> TMEM [64..96) (leaving [32..64) gap!) and arrives bar 0
                ScheduleOp::AsyncCopy { src: 1, dst: 6, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 1, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 9, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 1, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                // WG0 waits bar 0, runs gapped TS-A Product (`0,8,16,24,64,72,80,88`) -> TMEM [128..256),
                // drains to C_g, then reuses `[128..256)` for a second turn and drains again!
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 10, rhs: 7, acc: 11, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 11, dst: 3, ring: None, slot: 0, bytes: 128 * 128 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 10, rhs: 7, acc: 11, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 11, dst: 3, ring: None, slot: 0, bytes: 128 * 128 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 10, dst: 12, ring: None, slot: 0, bytes: 128 * 128 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 12, dst: 4, ring: None, slot: 0, bytes: 128 * 128 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
            ];
            let gapped_pt = TmemSlicePlacement {
                alloc_id: 0,
                physical_base: 0,
                logical_columns: 64,
                layout: TmemColumnLayout::GappedHalfK { half_cols: 32, stride: 64 },
            };
            let acc_128 = TmemSlicePlacement {
                alloc_id: 0,
                physical_base: 128,
                logical_columns: 128,
                layout: TmemColumnLayout::Contiguous,
            };
            let atts = BTreeMap::from([
                (4, TileOpAttachment::TmemSliceSpec {
                    src: None,
                    dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 0, logical_columns: 32, layout: TmemColumnLayout::Contiguous }),
                    product_flags: None,
                }),
                (6, TileOpAttachment::TmemSliceSpec {
                    src: None,
                    dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 64, logical_columns: 32, layout: TmemColumnLayout::Contiguous }),
                    product_flags: None,
                }),
                (9, TileOpAttachment::TmemSliceSpec { src: Some(gapped_pt), dst: Some(acc_128), product_flags: None }),
                (10, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore)),
                (11, TileOpAttachment::TmemSliceSpec { src: Some(gapped_pt), dst: Some(acc_128), product_flags: None }),
                (12, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore)),
                (13, TileOpAttachment::TmemSliceSpec { src: Some(gapped_pt), dst: None, product_flags: None }),
            ]);
            let sched_gap = KernelSchedule {
                name: "w2_two_wg_gapped_ts_a".into(),
                family: KernelFamily::Attention,
                variant: LaunchVariant::Backward,
                precision: PrecisionMode::FastDefault,
                grid: [1, 1, 1],
                block: [256, 1, 1],
                cluster: [1, 1, 1],
                cta_group: 1,
                roles: vec![
                    RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: None },
                    RoleSpec { id: 1, kind: RoleKind::Producer, threads: 128, reg_target: None },
                ],
                views,
                barriers: vec![BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false }],
                rings: Vec::new(),
                ops,
                requires_gradient_barrier: false,
            };
            let prog_gap = TiledProgram {
                schedule: sched_gap,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: atts,
                physical_layout: None,
            };
            let low_gap = NvidiaPtxLowerer.lower_tiled(&prog_gap, &TargetSm::Sm103a).expect("two-WG gapped TS-A lowers");
            let aud_gap = audit_protocol(&low_gap.kernel, &low_gap.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(aud_gap.defects.is_empty(), "two-WG gapped TS-A defects: {:?}", aud_gap.defects);
            let ptx_gap = &low_gap.ptx_text;
            for want_off in [0u32, 8, 16, 24, 64, 72, 80, 88] {
                assert!(
                    ptx_gap.contains(&format!("add.u32 %r_tca, %r_tmem, {want_off};")),
                    "gapped TS-A must address physical TMEM column {want_off}"
                );
            }
            let p_lo: Vec<f32> = (0..128 * 64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let p_hi: Vec<f32> = (0..128 * 64).map(|i| (((i * 3 + 1) % 9) as f32 - 4.0) * 0.25).collect();
            let b_mat: Vec<f32> = (0..128 * 128).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
            let run_gap = crate::codegen::machine::launch::try_run_ptx_stmts(
                low_gap.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 256,
                low_gap.smem_bytes,
                &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0", "p_ret_1"]),
                vec![
                    bf16_bytes(&p_lo), bf16_bytes(&p_hi), bf16_bytes(&b_mat),
                    vec![0u8; 128 * 128 * 4], vec![0u8; 128 * 128 * 2],
                ],
            ).expect("execute two-WG gapped TS-A");
            let got_c = read_f32s(&run_gap.buffers[3]);
            let got_p_rt: Vec<f32> = run_gap.buffers[4]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect();
            for r in [0usize, 31, 64, 127] {
                for c in [0usize, 15, 63, 127] {
                    let lo_sum: f32 = (0..64).map(|k| p_lo[r * 64 + k] * b_mat[k * 128 + c]).sum();
                    let hi_sum: f32 = (0..64).map(|k| p_hi[r * 64 + k] * b_mat[(64 + k) * 128 + c]).sum();
                    assert_eq!(got_c[r * 128 + c], lo_sum + hi_sum, "two-WG gapped TS-A ({r},{c})");
                }
                for k in [0usize, 1, 31, 63] {
                    assert_eq!(got_p_rt[r * 128 + k], p_lo[r * 64 + k], "gapped BF16 LDTM lo ({r},{k})");
                    assert_eq!(got_p_rt[r * 128 + 64 + k], p_hi[r * 64 + k], "gapped BF16 LDTM hi ({r},{k})");
                }
            }

            // (4b) Paired 2-CTA TS-A (`cta_group::2`, `M=256`, `N=256` `[0..256)` + `K=64` 32-col
            //      `[384..416)` = 288 live cols in 512-col TMEM with explicit `TcgenCommit` waking rank-1).
            let p_views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 128], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 256], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![64, 128], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Tmem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![128, 256], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let p_ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 512, cta_group: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 64 * 128 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 3, dst: 5, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 5, rhs: 4, acc: 6, m: 128, n: 256, k: 64, cta_group: 2, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 6, dst: 2, ring: None, slot: 0, bytes: 128 * 256 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 512, cta_group: 2, role: 0 },
            ];
            let mut p_sched = KernelSchedule::uniform_single_role(
                "w2_paired_2cta_ts_a_k64", KernelFamily::Attention, LaunchVariant::Backward,
                [2, 1, 1], 128, p_views, p_ops,
            );
            p_sched.cluster = [2, 1, 1];
            p_sched.cta_group = 2;
            p_sched.barriers.push(BarrierSpec { id: 0, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: false });
            let ds_384 = TmemSlicePlacement {
                alloc_id: 0, physical_base: 384, logical_columns: 32, layout: TmemColumnLayout::Contiguous,
            };
            let dq_0 = TmemSlicePlacement {
                alloc_id: 0, physical_base: 0, logical_columns: 256, layout: TmemColumnLayout::Contiguous,
            };
            let p_atts = BTreeMap::from([
                (4, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(ds_384), product_flags: None }),
                (5, TileOpAttachment::TmemSliceSpec { src: Some(ds_384), dst: Some(dq_0), product_flags: Some((false, false, false, true)) }),
                (6, TileOpAttachment::TcgenCommit { cta_group: 2, multicast_mask: 0 }),
                (8, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore)),
            ]);
            let p_prog = TiledProgram {
                schedule: p_sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![256, 64], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                    ViewTileMap { view_id: 1, global_shape: vec![64, 256], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![256, 256], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                ],
                op_attachments: p_atts,
                physical_layout: None,
            };
            let p_low = NvidiaPtxLowerer.lower_tiled(&p_prog, &TargetSm::Sm103a).expect("paired 2-CTA TS-A K64 lowers");
            let p_aud = audit_protocol(&p_low.kernel, &p_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(p_aud.defects.is_empty(), "paired 2-CTA TS-A K64 defects: {:?}", p_aud.defects);
            let p_a: Vec<f32> = (0..256 * 64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let p_b: Vec<f32> = (0..64 * 256).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
            let p_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                p_low.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 128,
                p_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&p_a), bf16_bytes(&p_b), vec![0u8; 256 * 256 * 4]],
            ).expect("execute paired 2-CTA TS-A K64 on rank 0 + rank 1");
            let p_got = read_f32s(&p_run.buffers[2]);
            for r in [0usize, 127, 128, 255] {
                for c in [0usize, 63, 128, 255] {
                    let want: f32 = (0..64).map(|k| p_a[r * 64 + k] * p_b[k * 256 + c]).sum();
                    assert_eq!(p_got[r * 256 + c], want, "paired 2-CTA TS-A K64 [384..416) ({r},{c})");
                }
            }

            // (4c) Negative TcgenCommit & wait-binding checks on paired 2-CTA witness:
            //      missing wait before drain, wait moved after drain, and multicast_mask=1 stranding rank 1.
            let mut no_wait = p_prog.clone();
            no_wait.schedule.ops.remove(7);
            no_wait.op_attachments = BTreeMap::from([
                (4, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(ds_384), product_flags: None }),
                (5, TileOpAttachment::TmemSliceSpec { src: Some(ds_384), dst: Some(dq_0), product_flags: Some((false, false, false, true)) }),
                (6, TileOpAttachment::TcgenCommit { cta_group: 2, multicast_mask: 0 }),
                (7, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore)),
            ]);
            let no_wait_res = NvidiaPtxLowerer.lower_tiled(&no_wait, &TargetSm::Sm103a);
            assert!(
                no_wait_res.is_err(),
                "removing BarrierWait after TcgenCommit before TMEM drain must fail, got {:?}",
                no_wait_res.err()
            );
            let mut late_wait = p_prog.clone();
            late_wait.schedule.ops.swap(7, 8);
            late_wait.op_attachments = BTreeMap::from([
                (4, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(ds_384), product_flags: None }),
                (5, TileOpAttachment::TmemSliceSpec { src: Some(ds_384), dst: Some(dq_0), product_flags: Some((false, false, false, true)) }),
                (6, TileOpAttachment::TcgenCommit { cta_group: 2, multicast_mask: 0 }),
                (7, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore)),
            ]);
            let late_wait_res = NvidiaPtxLowerer.lower_tiled(&late_wait, &TargetSm::Sm103a);
            assert!(
                matches!(
                    late_wait_res,
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::TmemLifetimeError { .. }))
                ),
                "moving BarrierWait after TMEM drain must fail with TmemLifetimeError, got {:?}",
                late_wait_res.err()
            );
            let mut bad_mask = p_prog.clone();
            bad_mask.op_attachments.insert(6, TileOpAttachment::TcgenCommit { cta_group: 2, multicast_mask: 1 });
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&bad_mask, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::SmemOverlayConflict { .. }))
                ),
                "cta_group=2 TcgenCommit with multicast_mask=1 stranding rank 1 must fail"
            );
            // 4-CTA paired cluster: literal mask=3 strands ranks 2/3 and double-credits 0/1 -> MUST fail;
            // dynamic pair-relative mask=0 delivers 1 credit to every rank -> MUST succeed!
            let mut cl4_bad = p_prog.clone();
            cl4_bad.schedule.grid = [4, 1, 1];
            cl4_bad.schedule.cluster = [4, 1, 1];
            cl4_bad.tile_maps[0].global_shape = vec![512, 64];
            cl4_bad.tile_maps[1].global_shape = vec![64, 512];
            cl4_bad.tile_maps[2].global_shape = vec![512, 256];
            cl4_bad.op_attachments.insert(6, TileOpAttachment::TcgenCommit { cta_group: 2, multicast_mask: 0b11 });
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&cl4_bad, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::SmemOverlayConflict { .. }))
                ),
                "4-CTA paired TcgenCommit with literal mask=0b11 stranding ranks 2/3 must fail"
            );
            let mut cl4_ok = cl4_bad.clone();
            cl4_ok.op_attachments.insert(6, TileOpAttachment::TcgenCommit { cta_group: 2, multicast_mask: 0 });
            NvidiaPtxLowerer
                .lower_tiled(&cl4_ok, &TargetSm::Sm103a)
                .expect("4-CTA paired TcgenCommit with dynamic mask=0 succeeds");

            // Misaligned B128 swizzled operand in SMEM overlay slab (`byte_offset: 16`) -> MUST fail!
            let mut bad_align = p_prog.clone();
            bad_align.physical_layout = Some(PhysicalSmemLayout {
                slabs: vec![SmemOverlaySlab {
                    name: "misaligned_b128".into(),
                    align_bytes: 128,
                    members: vec![SmemSlabMember { region: SmemRegion::View(4), byte_offset: 16, extent: 64 * 128 * 2 }],
                }],
                compact_tail_packing: false,
            });
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&bad_align, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::SmemOverlayConflict { .. }))
                ),
                "B128 swizzled operand placed at 16B-aligned overlay offset must fail alignment check"
            );

            // (4d) 256t partial-role paired 2-CTA TS-A witness (128t active WG + 128t second role):
            //      verifies role-scoped `%r_tcpeer` pair-ready mbarrier publishes rank 1's STTM &
            //      cp.async B to rank 0 with 0 audit_protocol defects AND exact rank 0+1 output!
            let mut part_prog = p_prog.clone();
            part_prog.schedule.name = "w2_256t_partial_paired_2cta".into();
            part_prog.schedule.block = [256, 1, 1];
            part_prog.schedule.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Producer, threads: 128, reg_target: None },
            ];
            let part_low = NvidiaPtxLowerer.lower_tiled(&part_prog, &TargetSm::Sm103a)
                .expect("256t partial-role paired 2-CTA TS-A lowers");
            let part_aud = audit_protocol(
                &part_low.kernel, &part_low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0,
            ).unwrap();
            assert!(part_aud.defects.is_empty(), "256t partial-role paired 2-CTA defects: {:?}", part_aud.defects);
            let part_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                part_low.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 256,
                part_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&p_a), bf16_bytes(&p_b), vec![0u8; 256 * 256 * 4]],
            ).expect("execute 256t partial-role paired 2-CTA on rank 0 + rank 1");
            let part_got = read_f32s(&part_run.buffers[2]);
            for r in [0usize, 127, 128, 255] {
                for c in [0usize, 63, 128, 255] {
                    let want: f32 = (0..64).map(|k| p_a[r * 64 + k] * p_b[k * 256 + c]).sum();
                    assert_eq!(part_got[r * 256 + c], want, "256t partial paired 2-CTA ({r},{c})");
                }
            }
        }

        // 5. Same-role SMEM stale-read rejection, unconditional deferred TMA check WITHOUT
        //    `physical_layout`, explicit+implicit TMEM physical column ownership & non-TMEM
        //    `TmemSliceSpec` rejection, packed BF16 col-major `[128,64]` LDTM byte-256 layout
        //    check, and rank-1 `ChunkDecay::RowScale` lowering.
        {
            // (5a) Same-role `write A -> write overlapping B -> drain stale A` must fail.
            let stale_prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "w2_same_role_stale_overlay", KernelFamily::Attention, LaunchVariant::Main,
                    [1; 3], 32,
                    vec![
                        TensorView::row_major(0, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, false),
                        TensorView::row_major(1, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, false),
                        TensorView::row_major(2, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, true),
                        TensorView::row_major(3, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Smem, false),
                        TensorView::row_major(4, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Smem, false),
                    ],
                    vec![
                        ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 3, dst: 2, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::new(),
                physical_layout: Some(PhysicalSmemLayout {
                    slabs: vec![SmemOverlaySlab {
                        name: "same_role_slab".into(),
                        align_bytes: 128,
                        members: vec![
                            SmemSlabMember { region: SmemRegion::View(3), byte_offset: 0, extent: 256 },
                            SmemSlabMember { region: SmemRegion::View(4), byte_offset: 0, extent: 256 },
                        ],
                    }],
                    compact_tail_packing: false,
                }),
            };
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&stale_prog, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::SmemOverlayConflict { .. }))
                ),
                "same-role write A -> write overlapping B -> read stale A must fail"
            );

            // (5b) Unconditional deferred TMA check WITHOUT `physical_layout`.
            let no_layout_tma = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "w2_deferred_tma_no_layout", KernelFamily::Attention, LaunchVariant::Backward,
                    [1; 3], 32,
                    vec![
                        TensorView::row_major(0, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, false),
                        TensorView::row_major(1, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, true),
                        TensorView::row_major(2, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Smem, false),
                    ],
                    vec![
                        ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                        ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 2, dst: 1, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                        ScheduleOp::LoopEnd { role: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![8, 8], mappings: vec![] },
                    ViewTileMap { view_id: 1, global_shape: vec![8, 8], mappings: vec![] },
                ],
                op_attachments: BTreeMap::from([(
                    2,
                    TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: true },
                )]),
                physical_layout: None,
            };
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&no_layout_tma, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::SmemOverlayConflict { .. }))
                ),
                "unretired deferred TMA bulk store must fail even without physical_layout"
            );

            // (5c) Explicit TMEM `[0,32)` + implicit B gets `[32,64)` without colliding; explicit
            //      overwrite of `[0,32)` invalidates stale implicit view; non-TMEM `TmemSliceSpec` fails.
            let tmem_mix = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "w2_tmem_explicit_plus_implicit", KernelFamily::Attention, LaunchVariant::Main,
                    [1; 3], 128,
                    vec![
                        TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Gmem, false),
                        TensorView::row_major(1, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Gmem, false),
                        TensorView::row_major(2, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Gmem, true),
                        TensorView::row_major(3, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Gmem, true),
                        TensorView::row_major(4, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Smem, false),
                        TensorView::row_major(5, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Smem, false),
                        TensorView::row_major(6, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Tmem, false),
                        TensorView::row_major(7, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Tmem, false),
                    ],
                    vec![
                        ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                        ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 4, dst: 6, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 }, // explicit [0..32)
                        ScheduleOp::AsyncCopy { src: 5, dst: 7, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 }, // implicit -> must pick [32..64)!
                        ScheduleOp::AsyncCopy { src: 6, dst: 4, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 7, dst: 5, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 4, dst: 2, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 5, dst: 3, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([(
                    3,
                    TileOpAttachment::TmemSliceSpec {
                        src: None,
                        dst: Some(TmemSlicePlacement {
                            alloc_id: 0, physical_base: 0, logical_columns: 32, layout: TmemColumnLayout::Contiguous,
                        }),
                        product_flags: None,
                    },
                )]),
                physical_layout: None,
            };
            let mix_low = NvidiaPtxLowerer.lower_tiled(&tmem_mix, &TargetSm::Sm103a)
                .expect("explicit [0..32) + implicit [32..64) TMEM lowers");
            let a_vals: Vec<f32> = (0..128 * 64).map(|i| ((i % 7) as f32) + 1.0).collect();
            let b_vals: Vec<f32> = (0..128 * 64).map(|i| -(((i % 5) as f32) + 2.0)).collect();
            let mix_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                mix_low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 128,
                mix_low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0", "p_ret_1"]),
                vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), vec![0u8; 16384], vec![0u8; 16384]],
            ).expect("execute explicit+implicit TMEM");
            assert_eq!(mix_run.buffers[2], bf16_bytes(&a_vals), "explicit TMEM [0..32) preserved");
            assert_eq!(mix_run.buffers[3], bf16_bytes(&b_vals), "implicit TMEM placed at [32..64) without clobbering A");

            let mut stale_tmem = tmem_mix.clone();
            stale_tmem.op_attachments = BTreeMap::from([(
                4,
                TileOpAttachment::TmemSliceSpec {
                    src: None,
                    dst: Some(TmemSlicePlacement {
                        alloc_id: 0, physical_base: 0, logical_columns: 32, layout: TmemColumnLayout::Contiguous,
                    }),
                    product_flags: None,
                },
            )]);
            assert!(
                matches!(
                    NvidiaPtxLowerer.lower_tiled(&stale_tmem, &TargetSm::Sm103a),
                    Err(ScheduleLowerError::OpContract(ScheduleContractError::UninitializedRead { .. }))
                ),
                "explicit overwrite of [0..32) must invalidate stale implicit TMEM view 6"
            );
            let mut bad_non_tmem = tmem_mix.clone();
            bad_non_tmem.op_attachments.insert(
                7,
                TileOpAttachment::TmemSliceSpec {
                    src: Some(TmemSlicePlacement {
                        alloc_id: 0, physical_base: 0, logical_columns: 32, layout: TmemColumnLayout::Contiguous,
                    }),
                    dst: None,
                    product_flags: None,
                },
            );
            assert!(
                NvidiaPtxLowerer.lower_tiled(&bad_non_tmem, &TargetSm::Sm103a).is_err(),
                "TmemSliceSpec on non-TMEM SMEM->GMEM copy must be rejected"
            );

            // (5d) Packed BF16 col-major `[128, 64]` (`major_to_minor = [1, 0]`) LDTM witness:
            //      logical `(row=0, col=1)` must land at byte 256 (`1 * 128 * 2`), NOT byte 2!
            let mut cm_smem = TensorView::row_major(3, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Smem, false);
            cm_smem.major_to_minor = vec![1, 0];
            let mut cm_gmem = TensorView::row_major(1, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Gmem, true);
            cm_gmem.major_to_minor = vec![1, 0];
            let cm_prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "w2_packed_bf16_col_major_ldtm", KernelFamily::Attention, LaunchVariant::Backward,
                    [1; 3], 128,
                    vec![
                        TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Gmem, false),
                        cm_gmem,
                        TensorView::row_major(2, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Smem, false),
                        cm_smem,
                        TensorView::row_major(4, ScalarDType::Bf16, vec![128, 64], &["r", "c"], MemorySpace::Tmem, false),
                    ],
                    vec![
                        ScheduleOp::TmemAlloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
                        ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 2, dst: 4, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 4, dst: 3, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::AsyncCopy { src: 3, dst: 1, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                        ScheduleOp::TmemDealloc { alloc_id: 0, columns: 32, cta_group: 1, role: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            };
            let cm_low = NvidiaPtxLowerer.lower_tiled(&cm_prog, &TargetSm::Sm103a)
                .expect("packed BF16 col-major LDTM lowers");
            let mut cm_in = vec![0.0f32; 128 * 64];
            cm_in[0] = 3.5;
            cm_in[1] = 7.25; // logical (0, 1) -> col-major byte offset 1 * 128 * 2 = 256!
            cm_in[5 * 64 + 3] = -4.5; // logical (5, 3) -> col-major byte offset (3 * 128 + 5) * 2 = 778!
            let cm_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                cm_low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 128,
                cm_low.smem_bytes, &buffer_params(["p_arg_0", "p_ret_0"]),
                vec![bf16_bytes(&cm_in), vec![0u8; 16384]],
            ).expect("execute packed BF16 col-major LDTM");
            let rd_bf16 = |byte_off: usize| {
                bf16_to_f32(u16::from_le_bytes([cm_run.buffers[1][byte_off], cm_run.buffers[1][byte_off + 1]]))
            };
            assert_eq!(rd_bf16(0), 3.5, "col-major (0,0) at byte 0");
            assert_eq!(rd_bf16(2), 0.0, "col-major byte 2 is (1,0), NOT (0,1)");
            assert_eq!(rd_bf16(256), 7.25, "col-major (0,1) must land at byte 256");
            assert_eq!(rd_bf16((3 * 128 + 5) * 2), -4.5, "col-major (5,3) must land at byte 778");

            // (5e) Rank-1 `ChunkDecay::RowScale` lowers cleanly without indexing `shape[1]`.
            let r1_prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "w2_rank1_row_scale", KernelFamily::Recurrence, LaunchVariant::Backward,
                    [1; 3], 64,
                    vec![
                        TensorView::row_major(0, ScalarDType::F32, vec![64], &["c"], MemorySpace::Gmem, false),
                        TensorView::row_major(1, ScalarDType::F32, vec![64], &["c"], MemorySpace::Gmem, true),
                        TensorView::row_major(2, ScalarDType::F32, vec![64], &["c"], MemorySpace::Smem, false),
                        TensorView::row_major(3, ScalarDType::F32, vec![64], &["c"], MemorySpace::Smem, false),
                    ],
                    vec![
                        ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                        ScheduleOp::Reduce { src: 2, dst: 3, axis: 0, role: 0 },
                        ScheduleOp::AsyncCopy { src: 3, dst: 1, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([(
                    1,
                    TileOpAttachment::Reduce(rime_schedule::tile_graph::ReduceKind::ChunkDecay {
                        g_view: None,
                        starts_view: None,
                        seq_bounds_from: None,
                        scale_bits: std::f32::consts::LN_2.to_bits(),
                        mode: rime_schedule::tile_graph::ChunkDecayMode::RowScale,
                        base2: false,
                    }),
                )]),
                physical_layout: None,
            };
            let r1_low = NvidiaPtxLowerer.lower_tiled(&r1_prog, &TargetSm::Sm103a)
                .expect("rank-1 ChunkDecay::RowScale lowers cleanly");
            let r1_in: Vec<f32> = (0..64).map(|i| (i as f32) + 1.0).collect();
            let r1_run = crate::codegen::machine::launch::try_run_ptx_stmts(
                r1_low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1; 3], [1; 3], 64,
                r1_low.smem_bytes, &buffer_params(["p_arg_0", "p_ret_0"]),
                vec![to_f32_bytes(&r1_in), vec![0u8; 256]],
            ).expect("execute rank-1 ChunkDecay::RowScale");
            let r1_got = read_f32s(&r1_run.buffers[1]);
            for i in 0..64 {
                assert!((r1_got[i] - r1_in[i] * std::f32::consts::LN_2).abs() < 1e-5, "rank-1 RowScale[{i}]");
            }
        }
    }

    #[test]
    fn dynamic_work_binding_gates_idle_ctas_and_preserves_cluster_uniformity() {
        use rime_schedule::dynamic_work::{DynamicWorkBinding, DynamicWorkHeader};
        use rime_schedule::tile_graph::TileDimMap;

        // A copy of 128 elements, a tile of 32 a CTA, four CTAs in clusters of `cluster_x`.
        let program = |cluster_x: u32| {
            let mut schedule = KernelSchedule::uniform_single_role(
                format!("sched_dynamic_work_cx{cluster_x}"),
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [4, 1, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![32], &["i"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![32], &["i"], MemorySpace::Gmem, true),
                ],
                vec![ScheduleOp::elementwise(vec![0], 1, 0)],
            );
            schedule.cluster = [cluster_x, 1, 1];
            let tiles = |view_id| ViewTileMap {
                view_id,
                global_shape: vec![128],
                mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 32 }],
            };
            TiledProgram {
                schedule,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![tiles(0), tiles(1)],
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            }
        };
        let x: Vec<f32> = (1..=128).map(|i| i as f32).collect();
        // One active tile: alone, only CTA 0 copies; in clusters of two, CTA 1 runs beside it (cluster 0
        // runs whole) while cluster 1 leaves whole, so no CTA of a pair waits at a cluster barrier or a
        // `cta_group::2` allocation for one that left. Three active tiles round up to both clusters.
        for (cluster_x, active, copied) in [(1u32, 1u32, 32usize), (2, 1, 64), (2, 3, 128), (1, 0, 0)] {
            let launch = TiledLaunch { dynamic_work: Some(DynamicWorkBinding::global_tiles()), uses_pdl: true };
            let lowered =
                lower_tiled_schedule_with(&program(cluster_x), TargetSm::Sm100a, launch).expect("dynamic work lowering");
            // Its CTAs wait for the grids before them before reading the header, and let their dependents launch
            // at the end: a programmatic edge's producer and consumer both.
            let roles = crate::codegen::abi::ptx_entry_pdl_roles(&lowered.ptx_text, &lowered.kernel.name);
            assert!(roles.producer && roles.consumer, "{roles:?}");
            // The header is the trailing argument: 4 KiB of bytes, 64-byte aligned. The CTAs the gate sends away
            // write none of the result, so it starts at zeros.
            assert_eq!(lowered.abi.arg_specs.len(), 2);
            assert_eq!(lowered.abi.starts.args[1], 64);
            assert_eq!(lowered.abi.zeroed_ret_indices, vec![0]);
            // A replay of all four tiles, then one of `active` on the same result: as the runtime does before every
            // launch (`Step::launch`), the results the ABI has start at zeros are zeroed, so the second leaves
            // none of the first's tiles behind.
            let mut result = vec![0xa5u8; 128 * 4];
            for (tiles, copied) in [(4, 128), (active, copied)] {
                for &ret in &lowered.abi.zeroed_ret_indices {
                    assert_eq!(ret, 0);
                    result.fill(0);
                }
                let mut header = DynamicWorkHeader::new();
                header.num_tiles_x = tiles;
                let out = crate::codegen::machine::launch::try_run_ptx_stmts(
                    lowered.kernel.body.stmts().expect("parse dynamic work kernel"),
                    None,
                    [4, 1, 1],
                    [cluster_x, 1, 1],
                    32,
                    lowered.smem_bytes,
                    &buffer_params(["p_arg_0", "p_ret_0", "p_dyn_hdr"]),
                    vec![to_f32_bytes(&x), result, header.to_le_bytes().to_vec()],
                )
                .expect("run dynamic work kernel");
                result = out.buffers[1].clone();
                for (i, &v) in read_f32s(&result).iter().enumerate() {
                    let want = if i < copied { x[i] } else { 0.0 };
                    assert_eq!(v, want, "cluster_x={cluster_x} tiles={tiles} element {i}");
                }
            }
        }
        // In place, the result keeps its operand's bytes where the gate leaves them, so it must be the operand's
        // buffer, and nothing zeroes it.
        let mut in_place = program(1);
        in_place.schedule.views[1].aliased_input = Some(0);
        let launch = TiledLaunch { dynamic_work: Some(DynamicWorkBinding::global_tiles()), uses_pdl: false };
        let lowered = lower_tiled_schedule_with(&in_place, TargetSm::Sm100a, launch).expect("in-place dynamic work");
        assert_eq!(lowered.abi.allowed_aliases, vec![AliasRule { arg_index: 0, ret_index: 0, required: true }]);
        assert!(lowered.abi.zeroed_ret_indices.is_empty());
        // An offset outside the header, or not a word's, lowers nothing; nor does a launch of dependents on a
        // target that has none.
        let invalid = DynamicWorkBinding { tile_limit_offset: 4095 };
        for (target, launch) in [
            (TargetSm::Sm100a, TiledLaunch { dynamic_work: Some(invalid), uses_pdl: false }),
            (TargetSm::Sm80, TiledLaunch { dynamic_work: None, uses_pdl: true }),
        ] {
            assert!(matches!(
                lower_tiled_schedule_with(&program(1), target, launch),
                Err(ScheduleLowerError::UnsupportedFeature(_))
            ));
        }
    }

    #[test]
    fn tiled_phase1_round2_correctness_witnesses() {
        use rime_schedule::ir::{BarrierSpec, KernelFamily, LaunchVariant, RingSpec, RoleKind, RoleSpec};
        use rime_schedule::physical_layout::{TmemColumnLayout, TmemSlicePlacement};
        use rime_schedule::tile_graph::{
            GridAxis, GridRemap, TileDimMap, TileIndexSource, TileOpAttachment, ViewTileMap,
            build_tiled_pipelined_gemm_program,
        };

        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let to_f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
        };
        let read_f32s = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        let round_bf16 = |v: f32| f32::from_bits(v.to_bits() & 0xffff_0000);

        // 1. Sm90a 256t role, BF16 64x64x64 -> Reg -> GMEM WITHOUT SubWg (n_split_across_groups:
        //    WG0 owns cols 0..32, WG1 owns cols 32..64). Must drain ALL 64 columns accurately.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),
                TensorView::row_major(5, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 4, m: 64, n: 64, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 4, dst: 5, ring: None, slot: 0, bytes: 64 * 64 * 4, role: 0, multicast_mask: 0 },
            ];
            let sched = KernelSchedule::uniform_single_role(
                "sm90_nsplit_64x64_reg", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 256, views, ops,
            );
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([(2, TileOpAttachment::ProductAccum {
                    transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true,
                })]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm90a).expect("lower Sm90a n_split_across_groups");
            let a: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.25)).collect();
            let b: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 11) as f32 - 5.0) * 0.25)).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 256,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 64 * 64 * 4]],
            ).expect("execute Sm90a n_split_across_groups");
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, 15, 33, 63] {
                for c in [0usize, 17, 31, 32, 47, 63] {
                    let want: f32 = (0..64).map(|k| a[r * 64 + k] * b[k * 64 + c]).sum();
                    assert!((got[r * 64 + c] - want).abs() < 1e-3, "n_split ({r},{c}): got {} want {want}", got[r * 64 + c]);
                }
            }
        }

        let sub_wg_defer = |wg: u8| TileOpAttachment::SubWg {
            wg,
            inner: Some(Box::new(TileOpAttachment::ProductAccum {
                transpose_lhs: false,
                transpose_rhs: false,
                accumulate_after_first: false,
                defer_wait: true,
            })),
        };

        // 2. Sm90a 256t role, SubWg(0) BF16 M=128 (128x64x64 -> Reg -> GMEM): WG0 alone issues and
        //    drains BOTH 64-row tiles [0..64) and [64..128) without bank aliasing.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Reg, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 128 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 4, m: 128, n: 64, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 4, dst: 5, ring: None, slot: 0, bytes: 128 * 64 * 4, role: 0, multicast_mask: 0 },
            ];
            let prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "sm90_subwg_m128", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 256, views, ops,
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([
                    (2, sub_wg_defer(0)),
                    (3, TileOpAttachment::SubWg { wg: 0, inner: None }),
                ]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm90a).expect("lower Sm90a SubWg M=128");
            let a: Vec<f32> = (0..128 * 64)
                .map(|i| {
                    let r = i / 64;
                    let k = i % 64;
                    round_bf16((((r + 1) * 3 + k) % 13) as f32 * 0.25 - 1.5)
                })
                .collect();
            let b: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 9) as f32 - 4.0) * 0.25)).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 256,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 128 * 64 * 4]],
            ).expect("execute Sm90a SubWg M=128");
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, 31, 63, 64, 95, 127] {
                for c in [0usize, 19, 63] {
                    let want: f32 = (0..64).map(|k| a[r * 64 + k] * b[k * 64 + c]).sum();
                    assert!((got[r * 64 + c] - want).abs() < 1e-3, "SubWg M=128 ({r},{c}): got {} want {want}", got[r * 64 + c]);
                }
            }
        }

        // 3. Sm90a multi-role: 128t producer role [0..128) BEFORE 256t SubWg consumer role [128..384)
        //    with SubWg(0) and SubWg(1) BarrierArrive + BarrierWait + Reg->GMEM drains (verifies
        //    role-local %r_wg_idx, subgroup barrier.sync 128, and WG-local election span.start + wg*128).
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),
                TensorView::row_major(5, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),
                TensorView::row_major(6, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(7, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 4, m: 64, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 5, m: 64, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::AsyncCopy { src: 4, dst: 6, ring: None, slot: 0, bytes: 64 * 64 * 4, role: 1, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 7, ring: None, slot: 0, bytes: 64 * 64 * 4, role: 1, multicast_mask: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "sm90_offset_subwg_role", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 384, views, ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 256, reg_target: None },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([
                    (6, sub_wg_defer(0)),
                    (7, TileOpAttachment::SubWg { wg: 1, inner: None }),
                    (8, TileOpAttachment::SubWg { wg: 0, inner: None }),
                    (9, sub_wg_defer(1)),
                    (10, TileOpAttachment::SubWg { wg: 0, inner: None }),
                    (11, TileOpAttachment::SubWg { wg: 1, inner: None }),
                ]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm90a).expect("lower offset SubWg consumer");
            let a: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 5) as f32 - 2.0) * 0.5)).collect();
            let b: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.25)).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 384,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0", "p_ret_1"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 64 * 64 * 4], vec![0u8; 64 * 64 * 4]],
            ).expect("execute offset SubWg consumer (no deadlock on WG1 arrival or role-local WG guard)");
            let got0 = read_f32s(&run.buffers[2]);
            let got1 = read_f32s(&run.buffers[3]);
            for r in [0usize, 33, 63] {
                for c in [0usize, 29, 63] {
                    let want: f32 = (0..64).map(|k| a[r * 64 + k] * b[k * 64 + c]).sum();
                    assert!((got0[r * 64 + c] - want).abs() < 1e-3, "WG0 ({r},{c})");
                    assert!((got1[r * 64 + c] - want).abs() < 1e-3, "WG1 ({r},{c})");
                }
            }
        }

        // 4. Sm103a 2-CTA plain Scope::Cluster BarrierArrive + BarrierWait (128t role): BOTH CTA 0
        //    and CTA 1 must receive arrivals and complete without hanging (tested for both
        //    restricted cluster release and ProxyFence(Cluster) release).
        for with_cluster_fence in [false, true] {
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![128], &["i"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![128], &["i"], MemorySpace::Smem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128], &["i"], MemorySpace::Gmem, true),
            ];
            let mut ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 128 * 4, role: 0, multicast_mask: 0 },
            ];
            if with_cluster_fence {
                ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cluster, role: 0 });
            }
            ops.extend([
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 128 * 4, role: 0, multicast_mask: 0 },
            ]);
            let mut sched = KernelSchedule::uniform_single_role(
                format!("sm103_plain_cluster_bar_{with_cluster_fence}"),
                KernelFamily::Reduction, LaunchVariant::Main, [2, 1, 1], 128, views, ops,
            );
            sched.cluster = [2, 1, 1];
            sched.barriers = vec![BarrierSpec { id: 0, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: false }];
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![256], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![256], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                ],
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a).expect("lower 2-CTA plain cluster barrier");
            let x: Vec<f32> = (0..256).map(|i| (i + 1) as f32).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 128,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_ret_0"]),
                vec![to_f32_bytes(&x), vec![0u8; 256 * 4]],
            ).expect("execute 2-CTA plain cluster barrier across rank 0 and rank 1");
            assert_eq!(read_f32s(&run.buffers[1]), x, "2-CTA cluster barrier fence={with_cluster_fence}");
        }

        // 5a. Sm103a Layout F wide ReleaseBeforeStore (BF16 M=64, N=192, K=64, stages=2, TMEM=true):
        //     lower + audit `build_tiled_pipelined_gemm_program` AND machine-execute the identical
        //     Layout F wide RBS (`n_cols=192 > 128`) drain path verifying all 64x192 elements with zero OOB.
        {
            let pipe_prog = build_tiled_pipelined_gemm_program(
                "sm103_layout_f_wide_rbs_64x192",
                (64, 192, 128),
                (64, 192, 64),
                ScalarDType::Bf16,
                2,
                true,
                false,
                GridRemap::Identity,
            ).expect("build BF16 64x192x128 pipelined TMEM program");
            let pipe_low = lower_tiled_schedule(&pipe_prog, TargetSm::Sm103a)
                .expect("lower pipelined Layout F wide RBS");
            let pipe_aud = audit_protocol(
                &pipe_low.kernel,
                &pipe_low.abi,
                NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
                0,
            ).unwrap();
            assert!(pipe_aud.defects.is_empty(), "pipelined Layout F wide RBS defects: {:?}", pipe_aud.defects);

            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 192], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 192], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![64, 192], &["m", "n"], MemorySpace::Tmem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![64, 192], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 64 * 192 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 4, m: 64, n: 192, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 4, dst: 5, ring: None, slot: 0, bytes: 64 * 192 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
            ];
            let prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "sm103_layout_f_wide_rbs_exec", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 128, views, ops,
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([(4, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore))]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a).expect("lower Layout F wide RBS exec");
            let a: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.25)).collect();
            let b: Vec<f32> = (0..64 * 192).map(|i| round_bf16(((i % 11) as f32 - 5.0) * 0.25)).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 128,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 64 * 192 * 4]],
            ).expect("execute Layout F wide RBS 64x192 without OOB");
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, 15, 32, 63] {
                for c in [0usize, 63, 127, 128, 191] {
                    let want: f32 = (0..64).map(|k| a[r * 64 + k] * b[k * 192 + c]).sum();
                    assert!((got[r * 192 + c] - want).abs() < 1e-3, "Layout F wide RBS ({r},{c})");
                }
            }
        }

        // 5b. Sm103a 64-row col-major TMEM drain (must stride by 64, not hardcoded 128).
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Tmem, false),
                TensorView {
                    id: 5, dtype: ScalarDType::F32, shape: vec![64, 64], major_to_minor: vec![1, 0],
                    dim_names: vec!["m".into(), "n".into()], space: MemorySpace::Gmem,
                    swizzle: rime_schedule::ir::SwizzleMode::None, is_output: true, aliased_input: None,
                },
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 64 * 64 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 4, m: 64, n: 64, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 4, dst: 5, ring: None, slot: 0, bytes: 64 * 64 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
            ];
            let sched = KernelSchedule::uniform_single_role(
                "sm103_col_major_m64_tmem", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 128, views, ops,
            );
            let prog = TiledProgram::single_tile(sched);
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a).expect("lower 64-row col-major TMEM drain");
            let a: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 5) as f32 - 2.0) * 0.25)).collect();
            let b: Vec<f32> = (0..64 * 64).map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.25)).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 128,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 64 * 64 * 4]],
            ).expect("execute 64-row col-major TMEM drain");
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, 17, 63] {
                for c in [0usize, 1, 31, 63] {
                    let want: f32 = (0..64).map(|k| a[r * 64 + k] * b[k * 64 + c]).sum();
                    assert!((got[c * 64 + r] - want).abs() < 1e-3, "col-major M=64 ({r},{c})");
                }
            }
        }

        // 5c. Sm103a paired 2-CTA wide ReleaseBeforeStore (cta_group=2, M=128/CTA, N=384, K=32):
        //     must apply split-B column reordering across all 4 segments even with ReleaseBeforeStore.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 32], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![32, 192], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 384], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![128, 32], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![32, 192], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 384], &["m", "n"], MemorySpace::Tmem, false),
            ];
            let ops = vec![
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 512, cta_group: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 128 * 32 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 32 * 192 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 384, k: 32, cta_group: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 128 * 384 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 512, cta_group: 2, role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "sm103_paired_wide_rbs_n384", KernelFamily::Gemm, LaunchVariant::Main, [2, 1, 1], 128, views, ops,
            );
            sched.cluster = [2, 1, 1];
            sched.cta_group = 2;
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![256, 32], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                    ViewTileMap { view_id: 1, global_shape: vec![32, 384], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: 192 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![256, 384], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                ],
                op_attachments: BTreeMap::from([(4, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore))]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a).expect("lower paired wide RBS N=384");
            let a: Vec<f32> = (0..256 * 32).map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.25)).collect();
            let b: Vec<f32> = (0..32 * 384).map(|i| round_bf16(((i % 11) as f32 - 5.0) * 0.25)).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 128,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_ret_0"]),
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 256 * 384 * 4]],
            ).expect("execute paired wide RBS N=384 across CTA 0 and CTA 1");
            let got = read_f32s(&run.buffers[2]);
            for r in [0usize, 127, 128, 255] {
                for c in [0usize, 63, 128, 191, 192, 319, 320, 383] {
                    let want: f32 = (0..32).map(|k| a[r * 32 + k] * b[k * 384 + c]).sum();
                    assert!((got[r * 384 + c] - want).abs() < 1e-3, "paired wide RBS N=384 ({r},{c})");
                }
            }

            // 5d. Same paired 2-CTA wide N=384 TMEM accumulator drained through `with_output_hook`
            //     adding a column bias side input `bias[col]` (`Store` + Hook): verifies both
            //     split-B physical-to-logical column remapping (TMEM col 128 -> logical col 192)
            //     and side-input column indexing across all 4 segments.
            {
                use crate::codegen::hooks::{Binary, Builder, Dtype, Index};
                let mut hook = Builder::new(1);
                let x = hook.lane(0).unwrap();
                let bias_val = hook.side(Dtype::F32, Index::COL).unwrap();
                let y = hook.binary(Binary::Add, x, bias_val).unwrap();
                hook.output(y, Dtype::F32).unwrap();
                let formula = hook.finish().unwrap().canonical();

                let mut hprog = prog.clone();
                hprog.op_attachments.insert(4, TileOpAttachment::Drain(DrainMode::Store));
                let bias_vid = hprog.schedule.views.len() as BufferId;
                hprog.schedule.views.push(TensorView::row_major(
                    bias_vid, ScalarDType::F32, vec![384], &["n"], MemorySpace::Gmem, false,
                ));
                let hprog = hprog.with_output_hook(2, &[bias_vid], formula).expect("attach N=384 col-bias hook");
                let hlow = lower_tiled_schedule(&hprog, TargetSm::Sm103a).expect("lower paired wide N=384 Hook");
                let bias: Vec<f32> = (0..384).map(|c| (c as f32 + 1.0) * 0.125).collect();
                let hrun = crate::codegen::machine::launch::try_run_ptx_stmts(
                    hlow.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 128,
                    hlow.smem_bytes, &buffer_params(["p_arg_0", "p_arg_1", "p_arg_2", "p_ret_0"]),
                    vec![bf16_bytes(&a), bf16_bytes(&b), to_f32_bytes(&bias), vec![0u8; 256 * 384 * 4]],
                ).expect("execute paired wide N=384 Hook across CTA 0 and CTA 1");
                let hgot = read_f32s(&hrun.buffers[3]);
                for r in [0usize, 127, 128, 255] {
                    for c in [0usize, 63, 128, 191, 192, 319, 320, 383] {
                        let dot: f32 = (0..32).map(|k| a[r * 32 + k] * b[k * 384 + c]).sum();
                        let want = dot + bias[c];
                        assert!(
                            (hgot[r * 384 + c] - want).abs() < 1e-3,
                            "paired wide Hook N=384 ({r},{c}): got {} want {want}",
                            hgot[r * 384 + c]
                        );
                    }
                }
            }
        }

        // 6. Sm103a TF32 X @ X where X is ONE single row-major 128x128 SMEM view (K-major LHS +
        //    MN-major RHS): must materialize a second B128_ATOM32B SMEM layout and execute on
        //    Blackwell `tcgen05.mma` (NOT silent fallback to ScalarFma) within 232,448 B SMEM.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![128, 128], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![128, 128], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 128 * 128 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 1, rhs: 1, acc: 2, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
            ];
            let sched = KernelSchedule::uniform_single_role(
                "sm103_tf32_self_product", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 128, views, ops,
            );
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([(1, TileOpAttachment::ProductAccum {
                    transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: false,
                })]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a).expect("lower TF32 X @ X");
            assert!(
                low.kernel.body.stmts().unwrap().iter().any(|s| matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::Tcgen05Mma { .. },
                        ..
                    }
                )),
                "TF32 X @ X must stay on Blackwell tcgen05.mma via second B128_ATOM32B SMEM layout"
            );
            assert!(
                low.smem_bytes <= 232_448,
                "TF32 X @ X two-layout SMEM ({} B) must fit Blackwell SMEM",
                low.smem_bytes
            );
            let x: Vec<f32> = (0..128 * 128).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 128,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_ret_0"]),
                vec![to_f32_bytes(&x), vec![0u8; 128 * 128 * 4]],
            ).expect("execute TF32 X @ X");
            let got = read_f32s(&run.buffers[1]);
            for r in [0usize, 37, 127] {
                for c in [0usize, 41, 127] {
                    let want: f32 = (0..128).map(|k| x[r * 128 + k] * x[k * 128 + c]).sum();
                    assert!((got[r * 128 + c] - want).abs() < 1e-2, "TF32 X@X ({r},{c}): got {} want {want}", got[r * 128 + c]);
                }
            }
        }

        // 7. Non-setmaxnreg multi-role LoopReuseWait (role 0 producer + role 1 consumer, 2 laps):
        //    hoisted wait must guard on w_role so role 1 does not deadlock waiting on its own barrier.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![64], &["i"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![64], &["i"], MemorySpace::Smem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![64], &["i"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 64 * 4, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 64 * 4, role: 1, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::LoopEnd { role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "sm103_multi_role_reuse_wait_no_setmaxnreg",
                KernelFamily::Reduction, LaunchVariant::Main, [1, 1, 1], 128, views, ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 64, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 64, reg_target: None },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![128], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![128], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 }] },
                ],
                op_attachments: BTreeMap::from([(8, TileOpAttachment::LoopReuseWait { loop_depth: 0, before_view: 1 })]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a).expect("lower non-setmaxnreg LoopReuseWait");
            let x: Vec<f32> = (0..128).map(|i| (i + 1) as f32).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 128,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_ret_0"]),
                vec![to_f32_bytes(&x), vec![0u8; 128 * 4]],
            ).expect("execute non-setmaxnreg multi-role LoopReuseWait without deadlock");
            assert_eq!(read_f32s(&run.buffers[1]), x);
        }

        // 8. Three consecutive identical TcgenCommit barriers (b1, b2, b3): path compression must
        //    resolve the 3-chain cleanly without panicking in assign_barrier_offsets.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Tmem, false),
                TensorView::row_major(6, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::BarrierInit { barrier: 2, role: 0 },
                ScheduleOp::BarrierInit { barrier: 3, role: 0 },
                ScheduleOp::BarrierInit { barrier: 4, role: 0 },
                ScheduleOp::BarrierInit { barrier: 5, role: 0 },
                ScheduleOp::BarrierInit { barrier: 6, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 1 },
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, for_producer: true, phase: 0, role: 0 },
                ScheduleOp::RingAcquire { ring: 1, slot: 0, for_producer: true, phase: 0, role: 0 },
                ScheduleOp::RingAcquire { ring: 2, slot: 0, for_producer: true, phase: 0, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 16384, masked_drain: false },
                ScheduleOp::BarrierArrive { barrier: 2, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 8192, masked_drain: false },
                ScheduleOp::BarrierArrive { barrier: 4, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 8192, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: Some(0), slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: Some(1), slot: 0, bytes: 8192, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(2), slot: 0, bytes: 8192, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingRelease { ring: 2, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::BarrierWait { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::BarrierWait { barrier: 4, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, for_producer: false, phase: 0, role: 1 },
                ScheduleOp::RingAcquire { ring: 1, slot: 0, for_producer: false, phase: 0, role: 1 },
                ScheduleOp::RingAcquire { ring: 2, slot: 0, for_producer: false, phase: 0, role: 1 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 5, m: 128, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::Product { lhs: 2, rhs: 4, acc: 5, m: 128, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::RingRelease { ring: 2, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 5, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::BarrierWait { barrier: 3, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::BarrierWait { barrier: 5, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::BarrierArrive { barrier: 6, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 6, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 6, ring: None, slot: 0, bytes: 32768, role: 1, multicast_mask: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 1 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "sm103_tcgen_commit_3chain", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 256, views, ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(256) },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 4, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 5, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 6, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            sched.rings = vec![
                RingSpec { id: 0, stages: 2, bytes_per_stage: 16384, space: MemorySpace::Smem, full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 1 },
                RingSpec { id: 1, stages: 2, bytes_per_stage: 8192, space: MemorySpace::Smem, full_barrier: 2, empty_barrier: 3, producer_role: 0, consumer_role: 1 },
                RingSpec { id: 2, stages: 2, bytes_per_stage: 8192, space: MemorySpace::Smem, full_barrier: 4, empty_barrier: 5, producer_role: 0, consumer_role: 1 },
            ];
            let tmem_sl = TmemSlicePlacement {
                alloc_id: 0, physical_base: 0, logical_columns: 64, layout: TmemColumnLayout::Contiguous,
            };
            let mut atts = BTreeMap::new();
            for op_i in [9usize, 10, 11, 12, 13, 14, 18, 19, 20, 21, 22, 23, 24, 25, 26, 29, 31, 33, 35, 36, 37] {
                atts.insert(op_i, TileOpAttachment::RingCycle { loop_depth: 0 });
            }
            for op_i in [15usize, 16, 17] {
                atts.insert(op_i, TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
            }
            atts.insert(27, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(tmem_sl), product_flags: Some((false, false, true, true)) });
            atts.insert(28, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(tmem_sl), product_flags: Some((false, false, true, true)) });
            for op_i in [30usize, 32, 34, 39] {
                atts.insert(op_i, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 });
            }
            atts.insert(41, TileOpAttachment::TmemSliceSpec { src: Some(tmem_sl), dst: None, product_flags: None });
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![128, 128], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 64 }] },
                    ViewTileMap { view_id: 1, global_shape: vec![128, 64], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 64 }] },
                ],
                op_attachments: atts,
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a)
                .expect("3 consecutive TcgenCommit barriers must coalesce cleanly without panic");
            let aud = audit_protocol(&low.kernel, &low.abi, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), 0).unwrap();
            assert!(aud.defects.is_empty(), "3-chain TcgenCommit defects: {:?}", aud.defects);
        }

        // 9. Disjoint named barrier IDs: two concurrent 256t roles using `SubWg(0)` `BarrierArrive`
        //    alongside CTA-wide TMEM exit cleanup in a `setmaxnreg` kernel must assign 3 distinct
        //    named barrier IDs (never colliding on `roles.len()+1`) and execute cleanly.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![64], &["i"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![64], &["i"], MemorySpace::Smem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![64], &["i"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::F32, vec![64], &["i"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::BarrierInit { barrier: 2, role: 0 },
                ScheduleOp::BarrierInit { barrier: 3, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierArrive { barrier: 3, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 256, role: 1, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 256, role: 2, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 2, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::BarrierWait { barrier: 2, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "sm103_disjoint_subwg_and_tmem_dealloc_bars",
                KernelFamily::Gemm,
                LaunchVariant::Main,
                [1, 1, 1],
                640,
                views,
                ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 256, reg_target: Some(104) },
                RoleSpec { id: 2, kind: RoleKind::Consumer, threads: 256, reg_target: Some(104) },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::from([
                    (10, TileOpAttachment::SubWg { wg: 0, inner: None }),
                    (13, TileOpAttachment::SubWg { wg: 0, inner: None }),
                ]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a)
                .expect("concurrent 256t SubWg arrives + TMEM exit cleanup must allocate disjoint barriers");
            let x: Vec<f32> = (0..64).map(|i| (i as f32) * 1.5 - 10.0).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [1, 1, 1], [1, 1, 1], 640,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_ret_0", "p_ret_1"]),
                vec![to_f32_bytes(&x), vec![0u8; 256], vec![0u8; 256]],
            ).expect("execute concurrent SubWg + TMEM dealloc without barrier collision deadlock");
            assert_eq!(read_f32s(&run.buffers[1]), x);
            assert_eq!(read_f32s(&run.buffers[2]), x);
        }

        // 10. Non-TMA `Scope::Cluster` ring (`deferred_tx_ring_barriers`) on `cluster_ctas == 2`:
        //     `BarrierInit` must NOT scale expected arrivals by `cluster_ctas` since
        //     `flush_deferred_ring_arrivals` emits a single CTA-local arrival.
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::F32, vec![64], &["i"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![64], &["i"], MemorySpace::Smem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![64], &["i"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, for_producer: true, phase: 0, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, tx_bytes: 256, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 256, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cluster, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, for_producer: false, phase: 0, role: 1 },
                ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 256, role: 1, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cluster, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cluster, slot: 0, phase: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "sm103_non_tma_cluster_ring_deferred_tx",
                KernelFamily::Gemm,
                LaunchVariant::Main,
                [2, 1, 1],
                256,
                views,
                ops,
            );
            sched.cluster = [2, 1, 1];
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: None },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: false },
            ];
            sched.rings = vec![RingSpec {
                id: 0,
                stages: 1,
                bytes_per_stage: 256,
                space: MemorySpace::Smem,
                full_barrier: 0,
                empty_barrier: 1,
                producer_role: 0,
                consumer_role: 1,
            }];
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![128], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 64 }] },
                    ViewTileMap { view_id: 2, global_shape: vec![128], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 64 }] },
                ],
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a)
                .expect("lower non-TMA Scope::Cluster deferred-tx ring on cluster_ctas=2");
            let x: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5 + 1.0).collect();
            let run = crate::codegen::machine::launch::try_run_ptx_stmts(
                low.kernel.body.stmts().unwrap(), Some("smem_sched"), [2, 1, 1], [2, 1, 1], 256,
                low.smem_bytes, &buffer_params(["p_arg_0", "p_ret_0"]),
                vec![to_f32_bytes(&x), vec![0u8; 128 * 4]],
            ).expect("execute non-TMA cluster deferred-tx ring without deadlock on CTA 0/1");
            assert_eq!(read_f32s(&run.buffers[1]), x);
        }

        // 11. CTA-global `allow_tmem_tma_overlap`: when two disjoint `setmaxnreg` roles each emit
        //     a multi-atom (`N=128` BF16 -> `buf_cnt >= 2`) `Tmem -> Gmem` TMA drain inside a
        //     `depth == 0` loop sharing `tmem_tma_stage`, neither segment may enable wave overlap
        //     (each segment must emit in-loop `BulkWait { pending: 0, read: true }` before its
        //     loop backedge, never deferring `wait_group.read 0` to `LoopEnd`).
        {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 16], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![16, 128], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![128, 16], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![16, 128], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Tmem, false),
                TensorView::row_major(5, ScalarDType::Bf16, vec![128, 128], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(6, ScalarDType::Bf16, vec![128, 128], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 128, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: 128 * 16 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: 16 * 128 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 4, m: 128, n: 128, k: 16, cta_group: 1, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::AsyncCopy { src: 4, dst: 5, ring: None, slot: 0, bytes: 128 * 128 * 2, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 4, dst: 6, ring: None, slot: 0, bytes: 128 * 128 * 2, role: 1, multicast_mask: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 128, cta_group: 1, role: 0 },
            ];
            let mut sched = KernelSchedule::uniform_single_role(
                "sm103_dual_role_tmem_tma_no_overlap",
                KernelFamily::Gemm,
                LaunchVariant::Main,
                [1, 1, 1],
                256,
                views,
                ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: Some(128) },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(128) },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            let prog = TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 5, global_shape: vec![256, 128], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 128 }] },
                    ViewTileMap { view_id: 6, global_shape: vec![256, 128], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 128 }] },
                ],
                op_attachments: BTreeMap::from([
                    (9, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false }),
                    (10, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false }),
                ]),
                physical_layout: None,
            };
            let low = lower_tiled_schedule(&prog, TargetSm::Sm103a)
                .expect("lower dual-role TMEM TMA drain in depth-0 loop");
            let stmts = low.kernel.body.stmts().unwrap();
            // Count in-loop `BulkWait { pending: 0, read: true }` (preceding `bra L_LP*` backedges).
            let mut in_loop = false;
            let mut in_loop_wait0 = 0usize;
            for s in stmts {
                match s {
                    crate::codegen::inst::PtxStmt::Label(l) if l.starts_with("L_LP_") && !l.contains("_E") => {
                        in_loop = true;
                    }
                    crate::codegen::inst::PtxStmt::Label(l) if l.starts_with("L_LPE_") => {
                        in_loop = false;
                    }
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::BulkWait { pending: 0, read: true },
                        ..
                    } if in_loop => {
                        in_loop_wait0 += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(
                in_loop_wait0, 2,
                "both disjoint roles sharing tmem_tma_stage must disable wave overlap and emit in-loop wait_group.read 0 (got {in_loop_wait0})"
            );
        }
    }
}
