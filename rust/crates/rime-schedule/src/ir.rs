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

/// Validates operand/output shapes, exact copy extents, GMEM directionality, `aliased_input`
/// aliasing, TMEM allocation liveness, and full on-chip buffer initialization across every
/// [`ScheduleOp`] in `schedule`. Shared by both NVIDIA (`rime-ptx`) and TPU (`rime-mosaic-tpu`)
/// lowerers so neither backend relies on liveness-only checks.
pub fn validate_schedule_op_contracts(schedule: &KernelSchedule) -> Result<(), String> {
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
    // Canonical physical storage root resolving `aliased_input` chains so an output buffer
    // aliasing an operand via `aliased_input` is caught as a conflict.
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

    // Only read-only GMEM inputs start initialized; GMEM outputs and all on-chip views
    // (SMEM/VMEM/TMEM/Reg) must be fully written before being read.
    let mut initialized: std::collections::BTreeSet<BufferId> = schedule
        .views
        .iter()
        .filter(|v| v.space == MemorySpace::Gmem && !v.is_output)
        .map(|v| v.id)
        .collect();
    // Track per-(ring, slot) cumulative bytes written to each staged view so prefix copies never
    // falsely mark a larger view initialized.
    let mut ring_slot_written: std::collections::BTreeMap<(RingId, u32, BufferId), u64> =
        std::collections::BTreeMap::new();
    let mut ring_slot_total: std::collections::BTreeMap<(RingId, u32), u64> =
        std::collections::BTreeMap::new();
    let mut live_tmem_views: std::collections::BTreeSet<BufferId> =
        std::collections::BTreeSet::new();

    let check_readable = |init: &std::collections::BTreeSet<BufferId>,
                          view: &TensorView,
                          op_name: &str|
     -> Result<(), String> {
        if !init.contains(&view.id) {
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

    for op in &schedule.ops {
        match op {
            ScheduleOp::RingAcquire {
                ring,
                slot,
                for_producer,
                ..
            } => {
                if *for_producer {
                    ring_slot_total.insert((*ring, *slot), 0);
                    ring_slot_written.retain(|&(r, s, _), _| !(r == *ring && s == *slot));
                }
            }
            ScheduleOp::TmemDealloc { .. } => {
                // Any TMEM view written under the deallocated region is no longer initialized.
                for v in &live_tmem_views {
                    initialized.remove(v);
                }
                live_tmem_views.clear();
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
                check_readable(&initialized, sv, "AsyncCopy src")?;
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
                    let slot_sum = ring_slot_total.entry((*rid, *slot)).or_insert(0);
                    let next_sum = slot_sum.checked_add(*bytes).ok_or_else(|| {
                        format!("AsyncCopy ring {rid} slot {slot} byte total overflows u64")
                    })?;
                    if next_sum > r.bytes_per_stage {
                        return Err(format!(
                            "AsyncCopy ring {rid} slot {slot} total {next_sum} B exceeds bytes_per_stage={}",
                            r.bytes_per_stage
                        ));
                    }
                    *slot_sum = next_sum;
                    let view_sum = ring_slot_written.entry((*rid, *slot, *dst)).or_insert(0);
                    *view_sum = view_sum.saturating_add(*bytes);
                    if *view_sum >= dv.bytes() {
                        initialized.insert(*dst);
                    }
                } else {
                    // Non-ring full-tensor transfer must match the destination extent (and source
                    // extent for TMEM drains) so a partial prefix never silently leaves tail bytes
                    // uninitialized or drains past destination storage.
                    if *bytes != dv.bytes() || (sv.space == MemorySpace::Tmem && *bytes != sv.bytes()) {
                        return Err(format!(
                            "non-ring AsyncCopy bytes={bytes} must match full dst({})={} B (src({})={} B)",
                            dv.id,
                            dv.bytes(),
                            sv.id,
                            sv.bytes()
                        ));
                    }
                    initialized.insert(*dst);
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dv = find_view(*dst)?;
                check_writable(dv, "GenericStore")?;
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
                check_readable(&initialized, lv, "Product lhs")?;
                check_readable(&initialized, rv, "Product rhs")?;
                let (m64, n64, k64) = (u64::from(*m), u64::from(*n), u64::from(*k));
                if lv.shape != [m64, k64] || rv.shape != [k64, n64] || av.shape != [m64, n64] {
                    return Err(format!(
                        "Product MNK=({m},{n},{k}) disagrees with views lhs={:?} rhs={:?} acc={:?}",
                        lv.shape, rv.shape, av.shape
                    ));
                }
                if av.space == MemorySpace::Tmem {
                    live_tmem_views.insert(*acc);
                }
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
                check_readable(&initialized, sv, "Reduce src")?;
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
                check_readable(&initialized, stv, "ScanStep state")?;
                check_readable(&initialized, inv, "ScanStep input")?;
                if stv.elements() != inv.elements() || stv.elements() != outv.elements() {
                    return Err(format!(
                        "ScanStep element mismatch: state={} input={} output={}",
                        stv.elements(),
                        inv.elements(),
                        outv.elements()
                    ));
                }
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
                    check_readable(&initialized, iv, "Elementwise input")?;
                    if iv.elements() != ov.elements() {
                        return Err(format!(
                            "Elementwise input({inp}) elements {} != output({output}) elements {}",
                            iv.elements(),
                            ov.elements()
                        ));
                    }
                }
                initialized.insert(*output);
            }
            _ => {}
        }
    }
    Ok(())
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
