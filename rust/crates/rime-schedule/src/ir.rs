//! Strictly backend-agnostic typed kernel schedule IR.
//!
//! Design invariants:
//! - One shared role-, address-space-, phase-, and scope-typed event vocabulary across GEMM,
//!   Attention, Recurrence, and Reduction — NOT one generic mainloop.
//! - Mechanically derives `operand_dims` and `output_dims` directly from typed `TensorView`s on
//!   every schedule so no kernel variant can omit buffer dimension provenance.
//! - Every `LaunchVariant` (`Main`, `Rewalk`, `ScaledRescue`, `Backward`, `Hooked`) is represented
//!   in this IR, and `verify::verify_schedule` decides whether a schedule is sound. Both the
//!   NVIDIA PTX backend (`rime_ptx::codegen::cute::schedule::NvidiaPtxLowerer`) and the Google
//!   Cloud TPU Mosaic MLIR backend (`rime_mosaic_tpu::MosaicTpuLowerer`) lower directly from this
//!   IR via [`ScheduleLowerer`].

pub type BufferId = u32;
pub type RoleId = u32;
pub type BarrierId = u32;
pub type RingId = u32;
pub type TmemAllocId = u32;

/// Architectural memory hierarchy space (portable across NVIDIA GPUs, TPU VMEM, and future targets).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    Gmem,
    Smem,
    Tmem,
    Vmem,
    Reg,
}

/// Element scalar dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarDType {
    Bf16,
    F16,
    F32,
    F64,
    F8E4M3,
    F8E5M2,
    F4E2M1,
    I32,
    U32,
    Bool,
}

impl ScalarDType {
    pub const fn bits(self) -> u32 {
        match self {
            Self::F4E2M1 => 4,
            Self::F8E4M3 | Self::F8E5M2 | Self::Bool => 8,
            Self::Bf16 | Self::F16 => 16,
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::F64 => 64,
        }
    }

    pub const fn checked_byte_size_of(self, elements: u64) -> Option<u64> {
        match elements.checked_mul(self.bits() as u64) {
            Some(total_bits) => Some(total_bits.div_ceil(8)),
            None => None,
        }
    }

    pub const fn byte_size_of(self, elements: u64) -> u64 {
        elements.saturating_mul(self.bits() as u64).div_ceil(8)
    }
}

/// Synchronization / memory ordering scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scope {
    Warp,
    Warpgroup,
    Cta,
    Cluster,
    Device,
}

/// Kernel family (each keeps its own specialized mainloop over the shared event vocabulary).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelFamily {
    Gemm,
    Attention,
    Recurrence,
    Reduction,
}

/// Explicit launch variant tag so NO variant bypasses static verification or spill certification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaunchVariant {
    Main,
    Rewalk,
    ScaledRescue,
    Backward,
    Hooked,
}

/// Strictly separated numerics mode (fast by default, opt-in accurate strictly isolated).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrecisionMode {
    FastDefault,
    Accurate,
}

/// Execution role inside a warp-specialized or uniform CTA/cluster kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoleKind {
    Uniform,
    Producer,
    Consumer,
    Epilogue,
    Collective,
}

/// Role specification inside a kernel schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleSpec {
    pub id: RoleId,
    pub kind: RoleKind,
    pub threads: u32,
    /// Optional target register ceiling per thread (checked against target legality; CUBIN authoritative).
    pub reg_target: Option<u32>,
}

/// Swizzle / tiling mode on a staged tensor view (owned once by `rime-cute`).
pub use rime_cute::SwizzleMode;

/// Typed tensor view owning shape, named dimensions, canonical major-to-minor axis order,
/// memory space, and swizzle mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorView {
    pub id: BufferId,
    pub dtype: ScalarDType,
    pub shape: Vec<u64>,
    pub dim_names: Vec<String>,
    /// Canonical major-to-minor layout order (e.g. `[0, 1]` = row-major, `[1, 0]` = col-major).
    pub major_to_minor: Vec<u32>,
    pub space: MemorySpace,
    pub swizzle: SwizzleMode,
    pub is_output: bool,
    /// Optional donated input buffer ID aliased to this output.
    pub aliased_input: Option<BufferId>,
}

impl TensorView {
    /// Builds a row-major, unswizzled, non-aliased [`TensorView`] with canonical `0..rank` axes.
    pub fn row_major(
        id: BufferId,
        dtype: ScalarDType,
        shape: Vec<u64>,
        dim_names: &[&str],
        space: MemorySpace,
        is_output: bool,
    ) -> Self {
        let major_to_minor = (0..shape.len() as u32).collect();
        Self {
            id,
            dtype,
            shape,
            dim_names: dim_names.iter().map(|s| (*s).into()).collect(),
            major_to_minor,
            space,
            swizzle: SwizzleMode::None,
            is_output,
            aliased_input: None,
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn checked_elements(&self) -> Option<u64> {
        let mut prod: Option<u64> = Some(1u64);
        let mut i = 0usize;
        while prod.is_some() && i < self.shape.len() {
            prod = match prod {
                Some(p) => p.checked_mul(self.shape[i]),
                None => None,
            };
            i += 1;
        }
        prod
    }

    pub fn elements(&self) -> u64 {
        let mut prod = 1u64;
        let mut i = 0usize;
        while i < self.shape.len() {
            prod = prod.saturating_mul(self.shape[i]);
            i += 1;
        }
        prod
    }

    pub fn checked_bytes(&self) -> Option<u64> {
        self.dtype.checked_byte_size_of(self.checked_elements()?)
    }

    pub fn bytes(&self) -> u64 {
        self.dtype.byte_size_of(self.elements())
    }

    /// XLA HLO minor-to-major axis order (exact reverse of canonical `major_to_minor`).
    pub fn xla_minor_to_major(&self) -> Vec<u32> {
        let mut rev = self.major_to_minor.clone();
        rev.reverse();
        rev
    }
}

/// Multi-stage producer/consumer ring descriptor (SMEM or VMEM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingSpec {
    pub id: RingId,
    pub space: MemorySpace,
    pub stages: u32,
    pub bytes_per_stage: u64,
    pub full_barrier: BarrierId,
    pub empty_barrier: BarrierId,
    pub producer_role: RoleId,
    pub consumer_role: RoleId,
}

/// Collective barrier descriptor (mbarrier / named barrier / DMA sync).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierSpec {
    pub id: BarrierId,
    pub scope: Scope,
    pub expected_arrivals: u32,
    pub track_tx_bytes: bool,
}

/// Remat / backward gradient synchronization kind (`kernel-templates.md:500`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GradientBarrierKind {
    GradientsFormed,
    TangentsFormed,
    CotangentArrived,
}

/// Backend-agnostic schedule operation in topological/program order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleOp {
    /// Initializes a barrier with its expected arrival count.
    BarrierInit {
        barrier: BarrierId,
        role: RoleId,
    },
    /// Arrives on a barrier (optionally carrying async transaction bytes).
    BarrierArrive {
        barrier: BarrierId,
        role: RoleId,
        scope: Scope,
        slot: u32,
        tx_bytes: u64,
        /// Whether this arrive drains a masked/tail participant cleanly.
        masked_drain: bool,
    },
    /// Waits on a barrier for a specific phase parity (`0` or `1`).
    BarrierWait {
        barrier: BarrierId,
        role: RoleId,
        scope: Scope,
        slot: u32,
        phase: u8,
    },
    /// Async copy (e.g. TMA / `cp.async` / DMA) into a staged ring slot or buffer.
    AsyncCopy {
        src: BufferId,
        dst: BufferId,
        ring: Option<RingId>,
        slot: u32,
        bytes: u64,
        role: RoleId,
        multicast_mask: u16,
    },
    /// Generic (non-async) write to shared/on-chip memory requiring a proxy fence before async reads.
    GenericStore {
        dst: BufferId,
        space: MemorySpace,
        role: RoleId,
    },
    /// Explicit async proxy fence (`fence.proxy.async.shared::cta` on Hopper/Blackwell).
    ProxyFence {
        space: MemorySpace,
        scope: Scope,
        role: RoleId,
    },
    /// Acquires a ring slot for producer fill or consumer read.
    RingAcquire {
        ring: RingId,
        slot: u32,
        phase: u8,
        for_producer: bool,
        role: RoleId,
    },
    /// Releases a ring slot back to the peer role.
    RingRelease {
        ring: RingId,
        slot: u32,
        for_producer: bool,
        role: RoleId,
    },
    /// Allocates tensor memory columns (`tcgen05.alloc` on Blackwell; invalid on non-TMEM targets).
    TmemAlloc {
        alloc_id: TmemAllocId,
        columns: u32,
        cta_group: u8,
        role: RoleId,
    },
    /// Peer CTA arrival/release before 2-CTA TMEM deallocation.
    ClusterPeerRelease {
        alloc_id: TmemAllocId,
        scope: Scope,
        role: RoleId,
    },
    /// Deallocates tensor memory columns (must match `TmemAlloc` columns & cta_group).
    TmemDealloc {
        alloc_id: TmemAllocId,
        columns: u32,
        cta_group: u8,
        role: RoleId,
    },
    /// Matrix product (`wgmma` / `tcgen05.mma` / `mma.sync` / MXU).
    Product {
        lhs: BufferId,
        rhs: BufferId,
        acc: BufferId,
        m: u32,
        n: u32,
        k: u32,
        cta_group: u8,
        role: RoleId,
    },
    /// Tile/row reduction.
    Reduce {
        src: BufferId,
        dst: BufferId,
        axis: u32,
        role: RoleId,
    },
    /// Ordered chunked recurrence / triangular solve step.
    ScanStep {
        state: BufferId,
        input: BufferId,
        output: BufferId,
        role: RoleId,
    },
    /// Elementwise compute (optionally flagged as accurate-only subnormal lift or fast-flushing).
    Elementwise {
        inputs: Vec<BufferId>,
        output: BufferId,
        role: RoleId,
        /// True for opt-in accurate-only subnormal lift (forbidden in `FastDefault`).
        accurate_subnormal_lift: bool,
        /// True for fast-flushing approximation (forbidden in `Accurate`).
        fast_flush_approx: bool,
    },
    /// Explicit gradient-formed / remat synchronization barrier.
    RematBarrier {
        kind: GradientBarrierKind,
        buffer: BufferId,
        role: RoleId,
    },
    /// Marks entry into a masked/predicated execution region (e.g. boundary/causal tile).
    MaskedStart {
        role: RoleId,
    },
    /// Marks exit from a masked/predicated execution region.
    MaskedEnd {
        role: RoleId,
    },
    /// Counted or dynamic loop markers.
    LoopStart {
        trip_count_hint: u64,
        role: RoleId,
    },
    LoopEnd {
        role: RoleId,
    },
}

impl ScheduleOp {
    /// Returns the executing `RoleId` that owns this schedule operation.
    #[inline]
    pub const fn role(&self) -> RoleId {
        match self {
            Self::BarrierInit { role, .. }
            | Self::BarrierArrive { role, .. }
            | Self::BarrierWait { role, .. }
            | Self::AsyncCopy { role, .. }
            | Self::GenericStore { role, .. }
            | Self::ProxyFence { role, .. }
            | Self::RingAcquire { role, .. }
            | Self::RingRelease { role, .. }
            | Self::TmemAlloc { role, .. }
            | Self::ClusterPeerRelease { role, .. }
            | Self::TmemDealloc { role, .. }
            | Self::Product { role, .. }
            | Self::Reduce { role, .. }
            | Self::ScanStep { role, .. }
            | Self::Elementwise { role, .. }
            | Self::RematBarrier { role, .. }
            | Self::MaskedStart { role }
            | Self::MaskedEnd { role }
            | Self::LoopStart { role, .. }
            | Self::LoopEnd { role } => *role,
        }
    }
}

/// Mechanically derived dimension provenance attached to every emitted launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedDims {
    pub operand_dims: Vec<Vec<String>>,
    pub output_dims: Vec<Vec<String>>,
}

/// Complete backend-agnostic typed kernel schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelSchedule {
    pub name: String,
    pub family: KernelFamily,
    pub variant: LaunchVariant,
    pub precision: PrecisionMode,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub cluster: [u32; 3],
    pub cta_group: u8,
    pub roles: Vec<RoleSpec>,
    pub views: Vec<TensorView>,
    pub barriers: Vec<BarrierSpec>,
    pub rings: Vec<RingSpec>,
    pub ops: Vec<ScheduleOp>,
    /// True if this schedule produces backward/remat gradients consumed by a subsequent stage.
    pub requires_gradient_barrier: bool,
}

impl KernelSchedule {
    /// Mechanically derives `operand_dims` and `output_dims` directly from typed `TensorView`s.
    /// Impossible for any kernel variant to omit or drift from its typed views.
    pub fn derive_dims(&self) -> DerivedDims {
        let mut operand_dims = Vec::new();
        let mut output_dims = Vec::new();
        let mut i = 0usize;
        while i < self.views.len() {
            let v = &self.views[i];
            if v.space == MemorySpace::Gmem {
                if v.is_output {
                    output_dims.push(v.dim_names.clone());
                } else {
                    operand_dims.push(v.dim_names.clone());
                }
            }
            i += 1;
        }
        DerivedDims {
            operand_dims,
            output_dims,
        }
    }

    /// Checked total static + ring SMEM bytes requested by this schedule (`None` on overflow).
    pub fn checked_total_smem_bytes(&self) -> Option<u64> {
        let mut total: Option<u64> = Some(0u64);
        let mut ri = 0usize;
        while total.is_some() && ri < self.rings.len() {
            if self.rings[ri].space == MemorySpace::Smem {
                let ring_bytes = self.rings[ri]
                    .bytes_per_stage
                    .checked_mul(self.rings[ri].stages as u64);
                total = match (total, ring_bytes) {
                    (Some(t), Some(rb)) => t.checked_add(rb),
                    _ => None,
                };
            }
            ri += 1;
        }
        let mut vi = 0usize;
        while total.is_some() && vi < self.views.len() {
            if self.views[vi].space == MemorySpace::Smem {
                let v_bytes = self.views[vi].checked_bytes();
                total = match (total, v_bytes) {
                    (Some(t), Some(vb)) => t.checked_add(vb),
                    _ => None,
                };
            }
            vi += 1;
        }
        total
    }

    /// Total static + ring SMEM bytes requested by this schedule.
    pub fn total_smem_bytes(&self) -> u64 {
        self.checked_total_smem_bytes().unwrap_or(u64::MAX)
    }

    /// Checked total static + ring VMEM bytes requested by this schedule (`None` on overflow).
    pub fn checked_total_vmem_bytes(&self) -> Option<u64> {
        let mut total: Option<u64> = Some(0u64);
        let mut ri = 0usize;
        while total.is_some() && ri < self.rings.len() {
            if self.rings[ri].space == MemorySpace::Vmem {
                let ring_bytes = self.rings[ri]
                    .bytes_per_stage
                    .checked_mul(self.rings[ri].stages as u64);
                total = match (total, ring_bytes) {
                    (Some(t), Some(rb)) => t.checked_add(rb),
                    _ => None,
                };
            }
            ri += 1;
        }
        let mut vi = 0usize;
        while total.is_some() && vi < self.views.len() {
            if self.views[vi].space == MemorySpace::Vmem {
                let v_bytes = self.views[vi].checked_bytes();
                total = match (total, v_bytes) {
                    (Some(t), Some(vb)) => t.checked_add(vb),
                    _ => None,
                };
            }
            vi += 1;
        }
        total
    }

    /// Total static + ring VMEM bytes requested by this schedule.
    pub fn total_vmem_bytes(&self) -> u64 {
        self.checked_total_vmem_bytes().unwrap_or(u64::MAX)
    }
}

/// Checked byte offsets for one ring-staged [`ScheduleOp::AsyncCopy`], derived once by
/// [`validate_schedule_op_contracts`] and consumed by every backend lowerer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingCopyPlan {
    pub src: BufferId,
    pub dst: BufferId,
    pub ring: RingId,
    pub slot: u32,
    pub src_byte_offset: u64,
    pub dst_slot_byte_offset: u64,
    pub bytes: u64,
}

/// Checked TMEM column slice owned by a specific live [`ScheduleOp::TmemAlloc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TmemSliceBinding {
    pub alloc_id: TmemAllocId,
    pub col_offset: u32,
    pub cols: u32,
}

/// Verified per-op ring copy offsets, consumer-acquire view bindings, and per-allocation TMEM
/// slices produced by [`validate_schedule_op_contracts`]. Shared across both NVIDIA (`rime-ptx`)
/// and TPU (`rime-mosaic-tpu`) lowerers so neither backend duplicates slot or lifetime tracking.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScheduleAccessPlan {
    pub ring_copies: std::collections::BTreeMap<usize, RingCopyPlan>,
    pub consumer_ring_bindings:
        std::collections::BTreeMap<usize, std::collections::BTreeMap<BufferId, u64>>,
    pub tmem_bindings: std::collections::BTreeMap<usize, TmemSliceBinding>,
}

#[derive(Default)]
struct RingSlotFill {
    cursor: u64,
    active_view: Option<BufferId>,
    closed_views: std::collections::BTreeSet<BufferId>,
    view_start: std::collections::BTreeMap<BufferId, u64>,
    view_written: std::collections::BTreeMap<BufferId, u64>,
    src_written: std::collections::BTreeMap<BufferId, u64>,
}

/// Validates operand/output shapes, exact copy extents, contiguous per-source/per-view ring slot
/// fills, consumer-scoped ring readiness, GMEM directionality, `aliased_input` roots, and
/// per-allocation TMEM lifetimes across every [`ScheduleOp`] in `schedule`.
pub fn validate_schedule_op_contracts(
    schedule: &KernelSchedule,
) -> Result<ScheduleAccessPlan, String> {
    let find_view = |id: BufferId| -> Result<&TensorView, String> {
        schedule
            .views
            .iter()
            .find(|v| v.id == id)
            .ok_or_else(|| format!("unknown buffer view {id}"))
    };
    let find_ring = |id: RingId| -> Result<&RingSpec, String> {
        schedule
            .rings
            .iter()
            .find(|r| r.id == id)
            .ok_or_else(|| format!("unknown ring {id}"))
    };
    for ring in &schedule.rings {
        if !matches!(ring.space, MemorySpace::Smem | MemorySpace::Vmem) {
            return Err(format!(
                "ring {} space {:?} must be Smem or Vmem",
                ring.id, ring.space
            ));
        }
        if ring.stages == 0 || ring.bytes_per_stage == 0 {
            return Err(format!(
                "ring {} requires positive stages and bytes_per_stage",
                ring.id
            ));
        }
    }

    let canonical_root = |mut id: BufferId| -> BufferId {
        for _ in 0..schedule.views.len() {
            if let Some(v) = schedule.views.iter().find(|v| v.id == id)
                && let Some(parent) = v.aliased_input
            {
                id = parent;
                continue;
            }
            break;
        }
        id
    };

    let mut plan = ScheduleAccessPlan::default();
    // Static initialization: only read-only GMEM inputs start initialized. Ring-staged views never
    // enter `initialized`; their readability is strictly scoped to consumer `RingAcquire..RingRelease`.
    let mut initialized: std::collections::BTreeSet<BufferId> = schedule
        .views
        .iter()
        .filter(|v| v.space == MemorySpace::Gmem && !v.is_output)
        .map(|v| v.id)
        .collect();
    let mut ring_fills: std::collections::BTreeMap<(RingId, u32), RingSlotFill> =
        std::collections::BTreeMap::new();
    let mut ready_slots: std::collections::BTreeMap<
        (RingId, u32),
        std::collections::BTreeMap<BufferId, u64>,
    > = std::collections::BTreeMap::new();
    let mut consumer_active: std::collections::BTreeMap<BufferId, (RingId, u32, u64)> =
        std::collections::BTreeMap::new();

    // Per-`alloc_id` TMEM liveness (`alloc_id -> (ncols, next_col)`) and view ownership so
    // deallocating one allocation invalidates ONLY the views bound to it.
    let mut live_tmem_allocs: std::collections::BTreeMap<TmemAllocId, (u32, u32)> =
        std::collections::BTreeMap::new();
    let mut live_tmem_order: Vec<TmemAllocId> = Vec::new();
    let mut tmem_view_owner: std::collections::BTreeMap<BufferId, TmemSliceBinding> =
        std::collections::BTreeMap::new();

    let check_readable = |init: &std::collections::BTreeSet<BufferId>,
                          active: &std::collections::BTreeMap<BufferId, (RingId, u32, u64)>,
                          view: &TensorView,
                          op_name: &str|
     -> Result<(), String> {
        if !init.contains(&view.id) && !active.contains_key(&view.id) {
            return Err(format!(
                "{op_name} reads uninitialized {:?} view {}",
                view.space, view.id
            ));
        }
        Ok(())
    };
    let check_writable = |view: &TensorView, op_name: &str| -> Result<(), String> {
        if view.space == MemorySpace::Gmem && !view.is_output {
            return Err(format!(
                "{op_name} writes to read-only GMEM input view {}",
                view.id
            ));
        }
        Ok(())
    };

    for (op_idx, op) in schedule.ops.iter().enumerate() {
        match op {
            ScheduleOp::RingAcquire {
                ring,
                slot,
                for_producer,
                ..
            } => {
                let r = find_ring(*ring)?;
                if *slot >= r.stages {
                    return Err(format!("RingAcquire slot {slot} >= ring {} stages {}", r.id, r.stages));
                }
                if *for_producer {
                    ready_slots.remove(&(*ring, *slot));
                    ring_fills.insert((*ring, *slot), RingSlotFill::default());
                } else if let Some(bound) = ready_slots.get(&(*ring, *slot)) {
                    for (&vid, &off) in bound {
                        consumer_active.insert(vid, (*ring, *slot, off));
                    }
                    plan.consumer_ring_bindings.insert(op_idx, bound.clone());
                }
            }
            ScheduleOp::RingRelease {
                ring,
                slot,
                for_producer,
                ..
            } => {
                let _ = find_ring(*ring)?;
                if *for_producer {
                    if let Some(fill) = ring_fills.remove(&(*ring, *slot)) {
                        for (&vid, &written) in &fill.view_written {
                            let expected = find_view(vid)?.bytes();
                            if written != expected {
                                return Err(format!(
                                    "ring {ring} slot {slot} released with partial view {vid}: {written} B != {expected} B"
                                ));
                            }
                        }
                        if !fill.view_start.is_empty() {
                            ready_slots.insert((*ring, *slot), fill.view_start);
                        }
                    }
                } else {
                    consumer_active.retain(|_, &mut (r, s, _)| !(r == *ring && s == *slot));
                }
            }
            ScheduleOp::TmemAlloc {
                alloc_id, columns, ..
            } => {
                if live_tmem_allocs.contains_key(alloc_id) {
                    return Err(format!("duplicate live TmemAlloc {alloc_id}"));
                }
                live_tmem_allocs.insert(*alloc_id, (*columns, 0));
                live_tmem_order.push(*alloc_id);
            }
            ScheduleOp::TmemDealloc { alloc_id, .. } => {
                live_tmem_allocs.remove(alloc_id);
                live_tmem_order.retain(|&id| id != *alloc_id);
                let mut dead_views = Vec::new();
                for (&vid, binding) in &tmem_view_owner {
                    if binding.alloc_id == *alloc_id {
                        dead_views.push(vid);
                    }
                }
                for vid in dead_views {
                    tmem_view_owner.remove(&vid);
                    initialized.remove(&vid);
                }
            }
            ScheduleOp::AsyncCopy {
                src,
                dst,
                ring,
                slot,
                bytes,
                ..
            } => {
                let sv = find_view(*src)?;
                let dv = find_view(*dst)?;
                check_readable(&initialized, &consumer_active, sv, "AsyncCopy src")?;
                check_writable(dv, "AsyncCopy dst")?;
                if *bytes == 0 || *bytes > sv.bytes() || *bytes > dv.bytes() {
                    return Err(format!(
                        "AsyncCopy bytes={bytes} out of bounds for src({})={} B / dst({})={} B",
                        sv.id,
                        sv.bytes(),
                        dv.id,
                        dv.bytes()
                    ));
                }
                if let Some(rid) = ring {
                    let r = find_ring(*rid)?;
                    if *slot >= r.stages {
                        return Err(format!("AsyncCopy slot {slot} >= ring {rid} stages {}", r.stages));
                    }
                    if dv.space != r.space {
                        return Err(format!(
                            "AsyncCopy ring {rid} ({:?}) cannot stage into {:?} view {}",
                            r.space, dv.space, dv.id
                        ));
                    }
                    let fill = ring_fills.entry((*rid, *slot)).or_default();
                    if let Some(prev) = fill.active_view
                        && prev != *dst
                    {
                        let prev_expected = find_view(prev)?.bytes();
                        let prev_written = fill.view_written.get(&prev).copied().unwrap_or(0);
                        if prev_written != prev_expected {
                            return Err(format!(
                                "ring {rid} slot {slot} switched from view {prev} ({prev_written}/{prev_expected} B) to {dst}"
                            ));
                        }
                        fill.closed_views.insert(prev);
                        fill.active_view = None;
                    }
                    if fill.closed_views.contains(dst) {
                        return Err(format!(
                            "ring {rid} slot {slot} interleaves non-contiguous copies into view {dst}"
                        ));
                    }
                    let src_off = fill.src_written.get(src).copied().unwrap_or(0);
                    let next_src = src_off.checked_add(*bytes).ok_or_else(|| {
                        format!("AsyncCopy src({}) byte cursor overflows u64", sv.id)
                    })?;
                    if next_src > sv.bytes() {
                        return Err(format!(
                            "AsyncCopy ring {rid} slot {slot} reads [{src_off}..{next_src}) past src({})={} B",
                            sv.id,
                            sv.bytes()
                        ));
                    }
                    let dst_written = fill.view_written.get(dst).copied().unwrap_or(0);
                    let next_dst = dst_written.checked_add(*bytes).ok_or_else(|| {
                        format!("AsyncCopy dst({}) byte cursor overflows u64", dv.id)
                    })?;
                    if next_dst > dv.bytes() {
                        return Err(format!(
                            "AsyncCopy ring {rid} slot {slot} writes {next_dst} B past dst({})={} B",
                            dv.id,
                            dv.bytes()
                        ));
                    }
                    let slot_off = fill.cursor;
                    let next_slot = slot_off.checked_add(*bytes).ok_or_else(|| {
                        format!("AsyncCopy ring {rid} slot {slot} cursor overflows u64")
                    })?;
                    if next_slot > r.bytes_per_stage {
                        return Err(format!(
                            "AsyncCopy ring {rid} slot {slot} total {next_slot} B exceeds bytes_per_stage={}",
                            r.bytes_per_stage
                        ));
                    }
                    fill.active_view = Some(*dst);
                    fill.view_start.entry(*dst).or_insert(slot_off);
                    fill.view_written.insert(*dst, next_dst);
                    fill.src_written.insert(*src, next_src);
                    fill.cursor = next_slot;
                    plan.ring_copies.insert(
                        op_idx,
                        RingCopyPlan {
                            src: *src,
                            dst: *dst,
                            ring: *rid,
                            slot: *slot,
                            src_byte_offset: src_off,
                            dst_slot_byte_offset: slot_off,
                            bytes: *bytes,
                        },
                    );
                } else {
                    if *bytes != dv.bytes() || (sv.space == MemorySpace::Tmem && *bytes != sv.bytes()) {
                        return Err(format!(
                            "non-ring AsyncCopy bytes={bytes} must match full dst({})={} B (src({})={} B)",
                            dv.id,
                            dv.bytes(),
                            sv.id,
                            sv.bytes()
                        ));
                    }
                    if sv.space == MemorySpace::Tmem {
                        let binding = tmem_view_owner.get(src).copied().ok_or_else(|| {
                            format!("TMEM drain src({}) has no live TmemAlloc binding", sv.id)
                        })?;
                        plan.tmem_bindings.insert(op_idx, binding);
                    }
                    consumer_active.remove(dst);
                    initialized.insert(*dst);
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dv = find_view(*dst)?;
                check_writable(dv, "GenericStore")?;
                consumer_active.remove(dst);
                initialized.insert(*dst);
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
                let lv = find_view(*lhs)?;
                let rv = find_view(*rhs)?;
                let av = find_view(*acc)?;
                check_writable(av, "Product acc")?;
                let acc_root = canonical_root(*acc);
                if acc_root == canonical_root(*lhs) || acc_root == canonical_root(*rhs) {
                    return Err(format!(
                        "Product accumulator view {acc} aliases an operand (direct or via aliased_input)"
                    ));
                }
                check_readable(&initialized, &consumer_active, lv, "Product lhs")?;
                check_readable(&initialized, &consumer_active, rv, "Product rhs")?;
                let (m64, n64, k64) = (u64::from(*m), u64::from(*n), u64::from(*k));
                if lv.shape != [m64, k64] || rv.shape != [k64, n64] || av.shape != [m64, n64] {
                    return Err(format!(
                        "Product MNK=({m},{n},{k}) disagrees with views lhs={:?} rhs={:?} acc={:?}",
                        lv.shape, rv.shape, av.shape
                    ));
                }
                if av.space == MemorySpace::Tmem {
                    let binding = if let Some(&existing) = tmem_view_owner.get(acc)
                        && live_tmem_allocs.contains_key(&existing.alloc_id)
                        && existing.cols == *n
                    {
                        existing
                    } else {
                        let &alloc_id = live_tmem_order.last().ok_or_else(|| {
                            "Product TMEM accumulator requires a live TmemAlloc".to_string()
                        })?;
                        let (ncols, next_col) = live_tmem_allocs
                            .get_mut(&alloc_id)
                            .ok_or_else(|| format!("missing live TmemAlloc {alloc_id}"))?;
                        let col_offset = *next_col;
                        if col_offset.saturating_add(*n) > *ncols {
                            return Err(format!(
                                "Product TMEM view {acc} needs cols [{col_offset}..{}) > TmemAlloc({alloc_id}) {ncols}",
                                col_offset.saturating_add(*n)
                            ));
                        }
                        *next_col = col_offset + *n;
                        let b = TmemSliceBinding {
                            alloc_id,
                            col_offset,
                            cols: *n,
                        };
                        tmem_view_owner.insert(*acc, b);
                        b
                    };
                    plan.tmem_bindings.insert(op_idx, binding);
                }
                consumer_active.remove(acc);
                initialized.insert(*acc);
            }
            ScheduleOp::Reduce {
                src, dst, axis, ..
            } => {
                let sv = find_view(*src)?;
                let dv = find_view(*dst)?;
                check_writable(dv, "Reduce dst")?;
                if canonical_root(*dst) == canonical_root(*src) {
                    return Err(format!(
                        "Reduce output view {dst} aliases input {src} (direct or via aliased_input)"
                    ));
                }
                check_readable(&initialized, &consumer_active, sv, "Reduce src")?;
                let ax = *axis as usize;
                if ax >= sv.shape.len() {
                    return Err(format!("Reduce axis {axis} out of range for rank {}", sv.shape.len()));
                }
                let expected = sv.elements() / sv.shape[ax].max(1);
                if dv.elements() != expected {
                    return Err(format!(
                        "Reduce dst({}) elements {} != expected {expected}",
                        dv.id,
                        dv.elements()
                    ));
                }
                consumer_active.remove(dst);
                initialized.insert(*dst);
            }
            ScheduleOp::ScanStep {
                state,
                input,
                output,
                ..
            } => {
                let stv = find_view(*state)?;
                let inv = find_view(*input)?;
                let outv = find_view(*output)?;
                check_writable(stv, "ScanStep state")?;
                check_writable(outv, "ScanStep output")?;
                check_readable(&initialized, &consumer_active, stv, "ScanStep state")?;
                check_readable(&initialized, &consumer_active, inv, "ScanStep input")?;
                if stv.elements() != inv.elements() || stv.elements() != outv.elements() {
                    return Err(format!(
                        "ScanStep element mismatch: state={} input={} output={}",
                        stv.elements(),
                        inv.elements(),
                        outv.elements()
                    ));
                }
                consumer_active.remove(output);
                initialized.insert(*state);
                initialized.insert(*output);
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                if inputs.is_empty() {
                    return Err("Elementwise op requires at least one input".into());
                }
                let ov = find_view(*output)?;
                check_writable(ov, "Elementwise output")?;
                for &inp in inputs {
                    let iv = find_view(inp)?;
                    check_readable(&initialized, &consumer_active, iv, "Elementwise input")?;
                    if iv.elements() != ov.elements() {
                        return Err(format!(
                            "Elementwise input({inp}) elements {} != output({output}) elements {}",
                            iv.elements(),
                            ov.elements()
                        ));
                    }
                }
                consumer_active.remove(output);
                initialized.insert(*output);
            }
            _ => {}
        }
    }
    Ok(plan)
}

/// Unified device-agnostic backend lowering contract implemented by both `rime-ptx` (NVIDIA PTX)
/// and `rime-mosaic-tpu` (Mosaic TPU MLIR) over the shared [`KernelSchedule`] IR.
pub trait ScheduleLowerer {
    type Target;
    type Artifact;
    type Error;

    fn lower(
        &self,
        schedule: &KernelSchedule,
        target: &Self::Target,
    ) -> Result<Self::Artifact, Self::Error>;
}

/// TPU hardware legality capabilities derived directly from `rime-facts` `TargetSpec` (`v5e`,
/// `v5p`, `v6e`, `tpu7x`) for `rime-mosaic-tpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpuCapabilities {
    pub target: rime_facts::TargetSm,
    pub vmem_bytes: u64,
    pub scoped_vmem_bytes: u64,
    pub mxu_rows: u32,
    pub mxu_cols: u32,
    pub vreg_sublanes: u32,
    pub vreg_lanes: u32,
    pub supports_f16: bool,
    pub supports_fp8: bool,
}

impl TpuCapabilities {
    /// Derives TPU hardware legality capabilities from `rime-facts` `TargetSpec` (single source of
    /// truth; rejects non-TPU targets).
    pub fn from_target_spec(
        target: rime_facts::TargetSm,
        spec: &rime_facts::catalog::TargetSpec,
    ) -> Result<Self, &'static str> {
        let arch = spec.architecture();
        let (mxu_dim, supports_fp8) = match target {
            rime_facts::TargetSm::TpuV5e | rime_facts::TargetSm::TpuV5p => (128u32, false),
            rime_facts::TargetSm::TpuV6e | rime_facts::TargetSm::Tpu7x => (256u32, true),
            _ => return Err("target is not a supported Mosaic TPU generation (v5e/v5p/v6e/tpu7x)"),
        };
        let vmem_bytes = arch
            .legality
            .vmem_bytes
            .filter(|&b| b > 0)
            .ok_or("TPU target spec missing positive vmem_bytes")? as u64;
        let scoped_vmem_bytes = arch
            .legality
            .scoped_vmem
            .or_else(|| spec.kernel_vmem())
            .filter(|&b| b > 0)
            .ok_or("TPU target spec missing positive scoped_vmem")? as u64;
        Ok(Self {
            target,
            vmem_bytes,
            scoped_vmem_bytes,
            mxu_rows: mxu_dim,
            mxu_cols: mxu_dim,
            vreg_sublanes: 8,
            vreg_lanes: 128,
            supports_f16: arch.legality.float16,
            supports_fp8,
        })
    }

    /// Projects TPU limits into [`TargetCapabilities`] so the Aeneas-verified
    /// [`crate::verify::verify_schedule`] certifies TPU schedules without duplicating protocol
    /// logic.
    pub const fn to_schedule_capabilities(self) -> TargetCapabilities {
        TargetCapabilities {
            max_smem_bytes: self.scoped_vmem_bytes,
            max_tmem_columns: 0,
            max_cluster_ctas: 1,
            max_threads_per_block: 1024,
            max_regs_per_thread: 255,
            max_sm_registers: 65_536,
            register_step: 1,
            supports_tma: false,
            supports_cta_group_2: false,
        }
    }
}

/// Hardware legality capabilities a schedule is verified against (derived from `rime-facts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetCapabilities {
    pub max_smem_bytes: u64,
    pub max_tmem_columns: u32,
    pub max_cluster_ctas: u32,
    pub max_threads_per_block: u32,
    pub max_regs_per_thread: u32,
    pub max_sm_registers: u64,
    pub register_step: u32,
    pub supports_tma: bool,
    pub supports_cta_group_2: bool,
}

impl TargetCapabilities {
    /// Derives hardware legality capabilities directly from `rime-facts` `TargetSpec`
    /// (single source of truth; portable cluster limit read directly from `IsaLegality`).
    pub fn from_target_spec(spec: &rime_facts::catalog::TargetSpec) -> Self {
        let arch = spec.architecture();
        let max_smem_bytes = spec.shared_budget().max(0) as u64;
        let max_tmem_columns = arch
            .legality
            .tmem_columns
            .unwrap_or(0)
            .clamp(0, u32::MAX as i64) as u32;
        let supports_tma = arch.legality.tma;
        let supports_cta_group_2 = max_tmem_columns > 0 && arch.legality.cluster >= 2;
        let max_cluster_ctas = arch
            .legality
            .portable_max_cluster_ctas
            .clamp(1, u32::MAX as i64) as u32;
        let max_regs_per_thread = arch
            .multiprocessor
            .map_or(255, |mp| mp.thread_registers.clamp(1, 255) as u32);
        let max_threads_per_block = arch
            .multiprocessor
            .map_or(1024, |mp| mp.block_threads.clamp(1, 1024) as u32);
        let max_sm_registers = arch
            .multiprocessor
            .map_or(65_536, |mp| mp.registers.max(0) as u64);
        let register_step = arch
            .multiprocessor
            .map_or(8, |mp| {
                mp.raises()
                    .map(|r| r.step.clamp(1, u32::MAX as i64) as u32)
                    .unwrap_or_else(|_| mp.register_step.clamp(1, u32::MAX as i64) as u32)
            });
        Self {
            max_smem_bytes,
            max_tmem_columns,
            max_cluster_ctas,
            max_threads_per_block,
            max_regs_per_thread,
            max_sm_registers,
            register_step,
            supports_tma,
            supports_cta_group_2,
        }
    }
}
