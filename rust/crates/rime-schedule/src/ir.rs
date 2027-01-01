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
    I8,
    I32,
    U32,
    Bool,
}

impl ScalarDType {
    pub const fn bits(self) -> u32 {
        match self {
            Self::F4E2M1 => 4,
            Self::F8E4M3 | Self::F8E5M2 | Self::I8 | Self::Bool => 8,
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
    /// An elementwise operation without a precision override.
    pub fn elementwise(inputs: Vec<BufferId>, output: BufferId, role: RoleId) -> Self {
        Self::Elementwise {
            inputs, output, role, accurate_subnormal_lift: false, fast_flush_approx: false,
        }
    }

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

    /// True iff SMEM view `view_id` is written exclusively via ring `AsyncCopy` ops (`ring: Some(_)`)
    /// so its storage lives inside `rings[i].bytes_per_stage * stages` instead of a static slot.
    fn is_ring_only_smem_view(&self, view_id: u32) -> bool {
        let mut ring_written = false;
        let mut oi = 0usize;
        while oi < self.ops.len() {
            match &self.ops[oi] {
                ScheduleOp::AsyncCopy { dst, ring, .. } if *dst == view_id => {
                    if ring.is_some() {
                        ring_written = true;
                    } else {
                        return false;
                    }
                }
                ScheduleOp::Product { acc, .. } if *acc == view_id => return false,
                ScheduleOp::Reduce { dst, .. } if *dst == view_id => return false,
                ScheduleOp::ScanStep { state, output, .. }
                    if *state == view_id || *output == view_id =>
                {
                    return false;
                }
                ScheduleOp::Elementwise { output, .. } if *output == view_id => return false,
                ScheduleOp::GenericStore { dst, .. } if *dst == view_id => return false,
                _ => {}
            }
            oi += 1;
        }
        ring_written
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
            if self.views[vi].space == MemorySpace::Smem
                && !self.is_ring_only_smem_view(self.views[vi].id)
            {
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
        let ring_sum = self
            .rings
            .iter()
            .filter(|r| r.space == MemorySpace::Vmem)
            .try_fold(0u64, |acc, r| {
                r.bytes_per_stage
                    .checked_mul(u64::from(r.stages))
                    .and_then(|rb| acc.checked_add(rb))
            })?;
        self.views
            .iter()
            .filter(|v| v.space == MemorySpace::Vmem)
            .try_fold(ring_sum, |acc, v| v.checked_bytes().and_then(|vb| acc.checked_add(vb)))
    }

    /// Total static + ring VMEM bytes requested by this schedule.
    pub fn total_vmem_bytes(&self) -> u64 {
        self.checked_total_vmem_bytes().unwrap_or(u64::MAX)
    }

    /// Validates loop/mask structural nesting across every op (including statically dead zero-trip
    /// loops) and returns a normalized schedule with dead zero-trip loop bodies pruned. Borrows
    /// `self` with zero cloning when no zero-trip loops are present.
    pub fn normalize_zero_trip_loops(
        &self,
    ) -> Result<std::borrow::Cow<'_, Self>, crate::verify::VerifyFailure> {
        let mut scope_stack: Vec<u8> = Vec::new();
        let mut has_zero_loop = false;
        for op in &self.ops {
            match op {
                ScheduleOp::LoopStart { trip_count_hint, .. } => {
                    if *trip_count_hint == 0 {
                        has_zero_loop = true;
                    }
                    scope_stack.push(1);
                }
                ScheduleOp::LoopEnd { .. } => {
                    if scope_stack.pop() != Some(1) {
                        return Err(crate::verify::VerifyFailure::UnbalancedLoop);
                    }
                }
                ScheduleOp::MaskedStart { .. } => scope_stack.push(2),
                ScheduleOp::MaskedEnd { .. } if scope_stack.pop() != Some(2) => {
                    return Err(crate::verify::VerifyFailure::UnbalancedMaskedRegion);
                }
                _ => {}
            }
        }
        if let Some(top) = scope_stack.last() {
            return Err(if *top == 1 {
                crate::verify::VerifyFailure::UnbalancedLoop
            } else {
                crate::verify::VerifyFailure::UnbalancedMaskedRegion
            });
        }
        if !has_zero_loop {
            return Ok(std::borrow::Cow::Borrowed(self));
        }
        let live_ops: Vec<ScheduleOp> = collect_live_op_indices(&self.ops)
            .into_iter()
            .map(|i| self.ops[i].clone())
            .collect();
        Ok(std::borrow::Cow::Owned(Self {
            name: self.name.clone(),
            family: self.family,
            variant: self.variant,
            precision: self.precision,
            grid: self.grid,
            block: self.block,
            cluster: self.cluster,
            cta_group: self.cta_group,
            roles: self.roles.clone(),
            views: self.views.clone(),
            barriers: self.barriers.clone(),
            rings: self.rings.clone(),
            ops: live_ops,
            requires_gradient_barrier: self.requires_gradient_barrier,
        }))
    }

    /// Constructs a canonical single-CTA-cluster uniform single-role schedule.
    pub fn uniform_single_role(
        name: impl Into<String>,
        family: KernelFamily,
        variant: LaunchVariant,
        grid: [u32; 3],
        block_threads: u32,
        views: Vec<TensorView>,
        ops: Vec<ScheduleOp>,
    ) -> Self {
        Self {
            name: name.into(),
            family,
            variant,
            precision: PrecisionMode::FastDefault,
            grid,
            block: [block_threads, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec {
                id: 0,
                kind: RoleKind::Uniform,
                threads: block_threads,
                reg_target: None,
            }],
            views,
            barriers: Vec::new(),
            rings: Vec::new(),
            ops,
            requires_gradient_barrier: false,
        }
    }
}

/// Returns original indices of surviving operations after pruning statically dead zero-trip loops.
pub(crate) fn collect_live_op_indices(ops: &[ScheduleOp]) -> Vec<usize> {
    let mut live = Vec::with_capacity(ops.len());
    let mut dead_depth = 0usize;
    for (idx, op) in ops.iter().enumerate() {
        if dead_depth > 0 {
            match op {
                ScheduleOp::LoopStart { .. } => dead_depth += 1,
                ScheduleOp::LoopEnd { .. } => dead_depth -= 1,
                _ => {}
            }
            continue;
        }
        if matches!(op, ScheduleOp::LoopStart { trip_count_hint: 0, .. }) {
            dead_depth = 1;
            continue;
        }
        live.push(idx);
    }
    live
}

/// Structured contract error returned by [`validate_schedule_op_contracts`], shared across all
/// backends so callers and tests inspect typed failure variants instead of matching error text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleContractError {
    UnknownView(BufferId),
    UnknownRing(RingId),
    InvalidRingSpec { ring: RingId, detail: String },
    UninitializedRead { op: &'static str, view: BufferId, space: MemorySpace },
    ReadOnlyWrite { op: &'static str, view: BufferId },
    CopyOutOfBounds { src: BufferId, dst: BufferId, bytes: u64 },
    CopyExtentMismatch { src: BufferId, dst: BufferId, bytes: u64, src_bytes: u64, dst_bytes: u64 },
    TmemDrainShapeMismatch { src: BufferId, dst: BufferId },
    RingSlotConflict { ring: RingId, slot: u32, detail: String },
    RingActiveViewCollision { view: BufferId, existing_ring: RingId, new_ring: RingId },
    AliasConflict { op: &'static str, output: BufferId, input: BufferId },
    ShapeMismatch { op: &'static str, detail: String },
    TmemLifetimeError { detail: String },
    SmemOverlayConflict { detail: String },
    InterRoleDataRace { view: BufferId, writer_role: RoleId, reader_role: RoleId },
    UnwrittenOutput { view: BufferId },
}

impl std::fmt::Display for ScheduleContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ScheduleContractError {}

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
    pub dst_view_slot_base: u64,
    pub dst_view_byte_offset: u64,
    pub bytes: u64,
}

/// Checked TMEM column slice owned by a specific live [`ScheduleOp::TmemAlloc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TmemSliceBinding {
    pub alloc_id: TmemAllocId,
    pub col_offset: u32,
    pub cols: u32,
    /// Optional gapped half-K physical column mapping `(half_cols, stride)` where
    /// `physical(c) = col_offset + stride * (c / half_cols) + (c % half_cols)`.
    pub gapped_half_k: Option<(u32, u32)>,
}

impl TmemSliceBinding {
    /// Physical column index inside `alloc_id` for logical column `c < self.cols`.
    #[inline]
    pub const fn physical_col(self, c: u32) -> u32 {
        match self.gapped_half_k {
            None => self.col_offset + c,
            Some((half_cols, stride)) => {
                self.col_offset + (c / half_cols) * stride + (c % half_cols)
            }
        }
    }

    /// Returns true if `self` and `other` share any physical TMEM column in the same allocation.
    pub fn overlaps_physical(self, other: Self) -> bool {
        if self.alloc_id != other.alloc_id {
            return false;
        }
        let mut a_cols: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for c in 0..self.cols {
            a_cols.insert(self.physical_col(c));
        }
        (0..other.cols).any(|c| a_cols.contains(&other.physical_col(c)))
    }
}

/// Verified per-op ring copy offsets, consumer-acquire view bindings, and per-allocation TMEM
/// slices produced by [`validate_schedule_op_contracts`]. Shared across both NVIDIA (`rime-ptx`)
/// and TPU (`rime-mosaic-tpu`) lowerers so neither backend duplicates slot or lifetime tracking.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScheduleAccessPlan {
    // A view held at a loop header, read from a slot and then rebound to its
    // ordinary storage in the body needs a one-time initial value in that storage.
    pub(crate) loop_inputs: std::collections::BTreeMap<usize, Vec<ScheduleOp>>,
    pub ring_copies: std::collections::BTreeMap<usize, RingCopyPlan>,
    pub consumer_ring_bindings:
        std::collections::BTreeMap<usize, std::collections::BTreeMap<BufferId, u64>>,
    pub tmem_bindings: std::collections::BTreeMap<usize, TmemSliceBinding>,
    /// Live TMEM slice binding for `ScheduleOp::Product::lhs` when `lhs` resides in
    /// `MemorySpace::Tmem` (Blackwell `tcgen05.mma` TS-form).
    pub tmem_lhs_bindings: std::collections::BTreeMap<usize, TmemSliceBinding>,
    /// Live TMEM slice binding for an auxiliary TMEM input on `ScheduleOp::Reduce` (e.g., `dp_view`
    /// in `SoftmaxBwdDsOnly` or `p_view` in `SoftmaxBwdFromProbs`).
    pub tmem_aux_bindings: std::collections::BTreeMap<usize, TmemSliceBinding>,
    /// Authoritative publication site (`op_idx` of either an early `BarrierWait` or
    /// `RingRelease(for_producer: true)`) where deferred full-ring barrier arrivals flush:
    /// `(barrier_id, slot, arrival_count, producer_role)`.
    pub ring_full_flushes: std::collections::BTreeMap<usize, (BarrierId, u32, u32, RoleId)>,
    /// Barriers signaled by `TileOpAttachment::TcgenCommit` (`tcgen05.commit` completions).
    pub tcgen_commit_barriers: std::collections::BTreeSet<BarrierId>,
    /// Resolved physical SMEM byte offsets for overlay slab members (when `PhysicalSmemLayout` is set).
    pub smem_slab_offsets: std::collections::BTreeMap<crate::physical_layout::SmemRegion, u64>,
    /// Resolved physical SMEM byte extents for overlay slab members (verified against aligned ring/view sizes).
    pub smem_slab_extents: std::collections::BTreeMap<crate::physical_layout::SmemRegion, u64>,
    /// Total aligned byte extent of the physical SMEM overlay slab pack region.
    pub smem_slab_total_bytes: u64,
    /// Total checked physical SMEM extent (slabs + non-slab views + non-slab rings) when
    /// `PhysicalSmemLayout` is present.
    pub physical_smem_bytes: Option<u64>,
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

pub(crate) fn merge_hb(
    dst: &mut std::collections::BTreeMap<RoleId, usize>,
    src: &std::collections::BTreeMap<RoleId, usize>,
) {
    for (&role, &epoch) in src {
        let e = dst.entry(role).or_insert(0);
        if epoch > *e {
            *e = epoch;
        }
    }
}

fn is_mutable_shared(v: &TensorView) -> bool {
    matches!(v.space, MemorySpace::Smem | MemorySpace::Vmem | MemorySpace::Tmem)
        || (v.space == MemorySpace::Gmem && v.is_output)
}

type ConsumerActiveMap = std::collections::BTreeMap<BufferId, (RingId, u32, u64, RoleId)>;

struct InterRoleHb {
    ring_reads: std::collections::BTreeMap<(BufferId, RingId, u32), usize>,
    role_hb: std::collections::BTreeMap<RoleId, std::collections::BTreeMap<RoleId, usize>>,
    bar_hb: std::collections::BTreeMap<(BarrierId, u32), std::collections::BTreeMap<RoleId, usize>>,
    ring_hb: std::collections::BTreeMap<(RingId, u32), std::collections::BTreeMap<RoleId, usize>>,
    last_write: std::collections::BTreeMap<BufferId, (RoleId, usize)>,
    reads: std::collections::BTreeMap<BufferId, std::collections::BTreeMap<RoleId, usize>>,
    tmem_last_write: std::collections::BTreeMap<(u32, u32), (RoleId, usize)>,
    tmem_reads: std::collections::BTreeMap<(u32, u32), std::collections::BTreeMap<RoleId, usize>>,
}

impl InterRoleHb {
    fn new(roles: &[RoleSpec]) -> Self {
        let role_hb = if roles.is_empty() {
            [(0, std::collections::BTreeMap::new())].into_iter().collect()
        } else {
            roles
                .iter()
                .map(|r| (r.id, std::collections::BTreeMap::new()))
                .collect()
        };
        Self {
            role_hb,
            ring_reads: std::collections::BTreeMap::new(),
            bar_hb: std::collections::BTreeMap::new(),
            ring_hb: std::collections::BTreeMap::new(),
            last_write: std::collections::BTreeMap::new(),
            reads: std::collections::BTreeMap::new(),
            tmem_last_write: std::collections::BTreeMap::new(),
            tmem_reads: std::collections::BTreeMap::new(),
        }
    }

    fn tick(&mut self, role: RoleId, epoch: usize) {
        self.role_hb.entry(role).or_default().insert(role, epoch);
    }

    fn sync_all(&mut self, epoch: usize) {
        let mut merged = std::collections::BTreeMap::new();
        for (&r, m) in &self.role_hb {
            merge_hb(&mut merged, m);
            let e = merged.entry(r).or_insert(0);
            if epoch > *e {
                *e = epoch;
            }
        }
        for m in self.role_hb.values_mut() {
            merge_hb(m, &merged);
        }
    }

    fn arrive_bar(&mut self, bar: BarrierId, slot: u32, role: RoleId) {
        let snap = self.role_hb.entry(role).or_default().clone();
        merge_hb(self.bar_hb.entry((bar, slot)).or_default(), &snap);
    }

    fn wait_bar(&mut self, bar: BarrierId, slot: u32, role: RoleId) {
        if let Some(snap) = self.bar_hb.get(&(bar, slot)).cloned() {
            merge_hb(self.role_hb.entry(role).or_default(), &snap);
        }
    }

    fn publish_ring(&mut self, ring: RingId, full_bar: BarrierId, slot: u32, role: RoleId) {
        let snap = self.role_hb.entry(role).or_default().clone();
        merge_hb(self.ring_hb.entry((ring, slot)).or_default(), &snap);
        merge_hb(self.bar_hb.entry((full_bar, slot)).or_default(), &snap);
    }

    fn acquire_ring(&mut self, ring: RingId, slot: u32, role: RoleId) {
        if let Some(snap) = self.ring_hb.get(&(ring, slot)).cloned() {
            merge_hb(self.role_hb.entry(role).or_default(), &snap);
        }
    }

    fn clear_view(&mut self, vid: BufferId) {
        self.last_write.remove(&vid);
        self.reads.remove(&vid);
    }

    fn clear_tmem_alloc(&mut self, alloc_id: u32) {
        self.tmem_last_write.retain(|&(a, _), _| a != alloc_id);
        self.tmem_reads.retain(|&(a, _), _| a != alloc_id);
    }

    fn check_tmem_read(
        &mut self,
        binding: TmemSliceBinding,
        view_id: BufferId,
        reader: RoleId,
        epoch: usize,
    ) -> Result<(), ScheduleContractError> {
        for c in 0..binding.cols {
            let key = (binding.alloc_id, binding.physical_col(c));
            if let Some(&(writer, w_epoch)) = self.tmem_last_write.get(&key)
                && writer != reader
                && self.role_hb.get(&reader).and_then(|m| m.get(&writer)).copied().unwrap_or(0) < w_epoch
            {
                return Err(ScheduleContractError::InterRoleDataRace {
                    view: view_id,
                    writer_role: writer,
                    reader_role: reader,
                });
            }
            self.tmem_reads.entry(key).or_default().insert(reader, epoch);
        }
        Ok(())
    }

    fn check_tmem_write(
        &mut self,
        binding: TmemSliceBinding,
        view_id: BufferId,
        writer: RoleId,
        epoch: usize,
    ) -> Result<(), ScheduleContractError> {
        for c in 0..binding.cols {
            let key = (binding.alloc_id, binding.physical_col(c));
            if let Some(&(prev_w, w_epoch)) = self.tmem_last_write.get(&key)
                && prev_w != writer
                && self.role_hb.get(&writer).and_then(|m| m.get(&prev_w)).copied().unwrap_or(0) < w_epoch
            {
                return Err(ScheduleContractError::InterRoleDataRace {
                    view: view_id,
                    writer_role: prev_w,
                    reader_role: writer,
                });
            }
            if let Some(rd_map) = self.tmem_reads.get(&key) {
                for (&rd_role, &rd_epoch) in rd_map {
                    if rd_role != writer
                        && self.role_hb.get(&writer).and_then(|m| m.get(&rd_role)).copied().unwrap_or(0) < rd_epoch
                    {
                        return Err(ScheduleContractError::InterRoleDataRace {
                            view: view_id,
                            writer_role: writer,
                            reader_role: rd_role,
                        });
                    }
                }
            }
        }
        for c in 0..binding.cols {
            let key = (binding.alloc_id, binding.physical_col(c));
            self.tmem_last_write.insert(key, (writer, epoch));
            self.tmem_reads.remove(&key);
        }
        Ok(())
    }

    fn check_read(
        &mut self,
        active: &ConsumerActiveMap,
        view: &TensorView,
        reader: RoleId,
        epoch: usize,
    ) -> Result<(), ScheduleContractError> {
        if let Some(&(ring, slot, _, owner)) = active.get(&view.id) {
            if owner != reader {
                return Err(ScheduleContractError::InterRoleDataRace {
                    view: view.id,
                    writer_role: owner,
                    reader_role: reader,
                });
            }
            self.ring_reads.insert((view.id, ring, slot), epoch);
            return Ok(());
        }
        if !is_mutable_shared(view) {
            return Ok(());
        }
        if let Some(&(writer, w_epoch)) = self.last_write.get(&view.id)
            && writer != reader
            && self.role_hb.get(&reader).and_then(|m| m.get(&writer)).copied().unwrap_or(0) < w_epoch
        {
            return Err(ScheduleContractError::InterRoleDataRace {
                view: view.id,
                writer_role: writer,
                reader_role: reader,
            });
        }
        self.reads.entry(view.id).or_default().insert(reader, epoch);
        Ok(())
    }

    fn check_write(
        &mut self,
        view: &TensorView,
        writer: RoleId,
        epoch: usize,
        active_owner: Option<RoleId>,
    ) -> Result<(), ScheduleContractError> {
        if let Some(owner) = active_owner {
            if owner != writer {
                return Err(ScheduleContractError::InterRoleDataRace {
                    view: view.id,
                    writer_role: owner,
                    reader_role: writer,
                });
            }
            return Ok(());
        }
        if !is_mutable_shared(view) {
            return Ok(());
        }
        if let Some(&(prev_w, w_epoch)) = self.last_write.get(&view.id)
            && prev_w != writer
            && self.role_hb.get(&writer).and_then(|m| m.get(&prev_w)).copied().unwrap_or(0) < w_epoch
        {
            return Err(ScheduleContractError::InterRoleDataRace {
                view: view.id,
                writer_role: prev_w,
                reader_role: writer,
            });
        }
        if let Some(rd_map) = self.reads.get(&view.id) {
            for (&rd_role, &rd_epoch) in rd_map {
                if rd_role != writer
                    && self.role_hb.get(&writer).and_then(|m| m.get(&rd_role)).copied().unwrap_or(0) < rd_epoch
                {
                    return Err(ScheduleContractError::InterRoleDataRace {
                        view: view.id,
                        writer_role: writer,
                        reader_role: rd_role,
                    });
                }
            }
        }
        self.last_write.insert(view.id, (writer, epoch));
        self.reads.remove(&view.id);
        Ok(())
    }
}

/// Validates operand/output shapes, exact copy extents, contiguous per-source/per-view ring slot
/// fills, consumer-scoped ring readiness, non-overlapping active consumer bindings, GMEM
/// directionality & output coverage, `aliased_input` roots, per-allocation TMEM lifetimes, and
/// inter-role happens-before ordering across every [`ScheduleOp`] in `schedule`.
pub fn validate_schedule_op_contracts(
    schedule: &KernelSchedule,
) -> Result<ScheduleAccessPlan, ScheduleContractError> {
    validate_schedule_op_contracts_with_attachments(schedule, &std::collections::BTreeMap::new())
}

/// Validates every [`ScheduleOp`] contract in `schedule` while honoring typed [`TileOpAttachment`]
/// semantics (`OnlineSoftmax` auxiliary `p_view`/`sum_view`/`acc_view` writes & reads, and `Hook`
/// broadcast/row/col side inputs).
pub fn validate_schedule_op_contracts_with_attachments(
    schedule: &KernelSchedule,
    attachments: &std::collections::BTreeMap<usize, crate::tile_graph::TileOpAttachment>,
) -> Result<ScheduleAccessPlan, ScheduleContractError> {
    validate_schedule_op_contracts_with_attachments_and_layout(schedule, attachments, None, None)
}

/// Extended contract validator resolving optional [`crate::physical_layout::PhysicalSmemLayout`]
/// alongside explicit [`crate::tile_graph::TileOpAttachment::TmemSliceSpec`] and `TcgenCommit`.
pub fn validate_schedule_op_contracts_with_attachments_and_layout(
    schedule: &KernelSchedule,
    attachments: &std::collections::BTreeMap<usize, crate::tile_graph::TileOpAttachment>,
    physical_layout: Option<&crate::physical_layout::PhysicalSmemLayout>,
    caps: Option<TargetCapabilities>,
) -> Result<ScheduleAccessPlan, ScheduleContractError> {
    let find_view = |id: BufferId| -> Result<&TensorView, ScheduleContractError> {
        schedule
            .views
            .iter()
            .find(|v| v.id == id)
            .ok_or(ScheduleContractError::UnknownView(id))
    };
    let find_ring = |id: RingId| -> Result<&RingSpec, ScheduleContractError> {
        schedule
            .rings
            .iter()
            .find(|r| r.id == id)
            .ok_or(ScheduleContractError::UnknownRing(id))
    };
    for ring in &schedule.rings {
        if !matches!(ring.space, MemorySpace::Smem | MemorySpace::Vmem | MemorySpace::Tmem) {
            return Err(ScheduleContractError::InvalidRingSpec {
                ring: ring.id,
                detail: format!("ring space {:?} must be Smem, Vmem, or Tmem", ring.space),
            });
        }
        if ring.stages == 0 || ring.bytes_per_stage == 0 {
            return Err(ScheduleContractError::InvalidRingSpec {
                ring: ring.id,
                detail: "ring requires positive stages and bytes_per_stage".into(),
            });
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
    let mut initialized: std::collections::BTreeSet<BufferId> = schedule
        .views
        .iter()
        .filter(|v| v.space == MemorySpace::Gmem && !v.is_output)
        .map(|v| v.id)
        .collect();
    let mut uncond_initialized = initialized.clone();
    let mut masked_depth: usize = 0;
    let mut zero_trip_depth: usize = 0;
    let mut loop_zero_stack: Vec<bool> = Vec::new();
    let mut reduce_add_views: std::collections::BTreeSet<BufferId> =
        std::collections::BTreeSet::new();
    for (&op_idx, att) in attachments {
        if matches!(
            att.unwrap_wrappers(),
            Some(
                crate::tile_graph::TileOpAttachment::Drain(crate::tile_graph::DrainMode::ReduceAdd)
                    | crate::tile_graph::TileOpAttachment::TmaTransfer {
                        drain: crate::tile_graph::DrainMode::ReduceAdd,
                        ..
                    }
            )
        ) && let Some(op) = schedule.ops.get(op_idx)
        {
            match *op {
                ScheduleOp::AsyncCopy { dst, .. }
                | ScheduleOp::GenericStore { dst, .. }
                | ScheduleOp::Reduce { dst, .. } => {
                    reduce_add_views.insert(dst);
                }
                ScheduleOp::Product { acc, .. } => {
                    reduce_add_views.insert(acc);
                }
                ScheduleOp::ScanStep { output, .. } | ScheduleOp::Elementwise { output, .. } => {
                    reduce_add_views.insert(output);
                }
                _ => {}
            }
        }
    }
    let mark_written = |id: BufferId,
                        masked: usize,
                        zero_trip: usize,
                        init: &mut std::collections::BTreeSet<BufferId>,
                        uncond: &mut std::collections::BTreeSet<BufferId>| {
        init.insert(id);
        if masked == 0 && zero_trip == 0 {
            uncond.insert(id);
        }
    };
    let mut ring_fills: std::collections::BTreeMap<(RingId, u32), RingSlotFill> =
        std::collections::BTreeMap::new();
    let mut ready_slots: std::collections::BTreeMap<
        (RingId, u32),
        std::collections::BTreeMap<BufferId, u64>,
    > = std::collections::BTreeMap::new();
    let mut consumer_active = ConsumerActiveMap::new();
    let mut live_tmem_allocs: std::collections::BTreeMap<TmemAllocId, (u32, u32)> =
        std::collections::BTreeMap::new();
    let mut live_tmem_order: Vec<TmemAllocId> = Vec::new();
    let mut tmem_view_owner: std::collections::BTreeMap<BufferId, TmemSliceBinding> =
        std::collections::BTreeMap::new();
    // Tracks per-allocation initialized physical TMEM columns (`alloc_id -> phys_col -> writer view`)
    // for BOTH explicit and implicit TMEM writes so implicit allocation respects explicit column
    // ranges and overwrites invalidate stale view bindings.
    let mut tmem_init_cols: std::collections::BTreeMap<
        TmemAllocId,
        std::collections::BTreeMap<u32, BufferId>,
    > = std::collections::BTreeMap::new();
    let alloc_free_tmem_cols = |alloc_id: TmemAllocId,
                                ncols: u32,
                                cols: u32,
                                init_cols: &std::collections::BTreeMap<TmemAllocId, std::collections::BTreeMap<u32, BufferId>>,
                                label: &str|
     -> Result<u32, ScheduleContractError> {
        let occupied = init_cols.get(&alloc_id);
        let mut run = 0u32;
        for c in 0..ncols {
            if occupied.is_some_and(|m| m.contains_key(&c)) {
                run = 0;
            } else {
                run += 1;
                if run == cols {
                    return Ok(c + 1 - cols);
                }
            }
        }
        Err(ScheduleContractError::TmemLifetimeError {
            detail: format!("{label} needs {cols} contiguous free TMEM cols in TmemAlloc({alloc_id}, {ncols})"),
        })
    };
    let commit_tmem_write = |init_cols: &mut std::collections::BTreeMap<TmemAllocId, std::collections::BTreeMap<u32, BufferId>>,
                             tmem_owner: &mut std::collections::BTreeMap<BufferId, TmemSliceBinding>,
                             init_set: &mut std::collections::BTreeSet<BufferId>,
                             uncond_set: &mut std::collections::BTreeSet<BufferId>,
                             live_allocs: &mut std::collections::BTreeMap<TmemAllocId, (u32, u32)>,
                             binding: TmemSliceBinding,
                             vid: BufferId| {
        let stale: Vec<BufferId> = tmem_owner
            .iter()
            .filter_map(|(&old_vid, &old_b)| {
                (old_vid != vid && old_b.overlaps_physical(binding)).then_some(old_vid)
            })
            .collect();
        for old_vid in stale {
            tmem_owner.remove(&old_vid);
            init_set.remove(&old_vid);
            uncond_set.remove(&old_vid);
        }
        let col_map = init_cols.entry(binding.alloc_id).or_default();
        let mut max_end = 0u32;
        for c in 0..binding.cols {
            let pc = binding.physical_col(c);
            col_map.insert(pc, vid);
            max_end = max_end.max(pc + 1);
        }
        if let Some((_, next_col)) = live_allocs.get_mut(&binding.alloc_id) {
            *next_col = (*next_col).max(max_end);
        }
        tmem_owner.insert(vid, binding);
    };
    let validate_explicit_tmem_placement = |live: &std::collections::BTreeMap<TmemAllocId, (u32, u32)>,
                                            pl: crate::physical_layout::TmemSlicePlacement,
                                            want_cols: u32,
                                            require_k16_aligned: bool,
                                            ctx: &str|
     -> Result<TmemSliceBinding, ScheduleContractError> {
        let &(ncols, _) = live.get(&pl.alloc_id).ok_or_else(|| {
            ScheduleContractError::TmemLifetimeError {
                detail: format!("{ctx}: TmemAlloc({}) is not live", pl.alloc_id),
            }
        })?;
        if pl.logical_columns != want_cols || want_cols == 0 {
            return Err(ScheduleContractError::TmemLifetimeError {
                detail: format!(
                    "{ctx}: explicit logical_columns={} != required {want_cols}",
                    pl.logical_columns
                ),
            });
        }
        if let crate::physical_layout::TmemColumnLayout::GappedHalfK { half_cols, stride } = pl.layout {
            if half_cols == 0 || stride < half_cols {
                return Err(ScheduleContractError::TmemLifetimeError {
                    detail: format!("{ctx}: invalid GappedHalfK({half_cols}, {stride})"),
                });
            }
            if require_k16_aligned && !half_cols.is_multiple_of(8) {
                return Err(ScheduleContractError::TmemLifetimeError {
                    detail: format!("{ctx}: GappedHalfK half_cols={half_cols} must be a multiple of 8 for K16 TS atoms"),
                });
            }
        }
        let span = pl.layout.physical_span(pl.logical_columns);
        if pl.physical_base.saturating_add(span) > ncols {
            return Err(ScheduleContractError::TmemLifetimeError {
                detail: format!(
                    "{ctx}: physical columns [{}..{}) exceed TmemAlloc({}) {ncols}",
                    pl.physical_base,
                    pl.physical_base.saturating_add(span),
                    pl.alloc_id
                ),
            });
        }
        Ok(TmemSliceBinding {
            alloc_id: pl.alloc_id,
            col_offset: pl.physical_base,
            cols: pl.logical_columns,
            gapped_half_k: pl.layout.gapped_params(),
        })
    };
    let mut ring_by_full_bar: std::collections::BTreeMap<BarrierId, RingId> =
        std::collections::BTreeMap::new();
    for ring in &schedule.rings {
        ring_by_full_bar.insert(ring.full_barrier, ring.id);
    }
    let mut pending_ring_full: std::collections::BTreeMap<(BarrierId, u32), (RingId, u32, RoleId)> =
        std::collections::BTreeMap::new();
    let mut flushed_ring_slots: std::collections::BTreeSet<(RingId, u32)> =
        std::collections::BTreeSet::new();
    struct LoopRingFrame {
        header: usize,
        held: ConsumerActiveMap,
        trips: u64,
        filled_slots: std::collections::BTreeSet<(RingId, u32)>,
        carried_consumed:
            std::collections::BTreeMap<(RingId, u32), std::collections::BTreeSet<BufferId>>,
    }
    let mut loop_ring_stack: Vec<LoopRingFrame> = Vec::new();
    let mut hb = InterRoleHb::new(&schedule.roles);

    let check_readable = |init: &std::collections::BTreeSet<BufferId>,
                          active: &ConsumerActiveMap,
                          view: &TensorView,
                          op_name: &'static str|
     -> Result<(), ScheduleContractError> {
        if !init.contains(&view.id) && !active.contains_key(&view.id) {
            return Err(ScheduleContractError::UninitializedRead {
                op: op_name,
                view: view.id,
                space: view.space,
            });
        }
        Ok(())
    };
    let check_writable = |view: &TensorView, op_name: &'static str| -> Result<(), ScheduleContractError> {
        if view.space == MemorySpace::Gmem && !view.is_output {
            return Err(ScheduleContractError::ReadOnlyWrite {
                op: op_name,
                view: view.id,
            });
        }
        Ok(())
    };

    for (op_idx, op) in schedule.ops.iter().enumerate() {
        let epoch = op_idx + 1;
        let role = op.role();
        hb.tick(role, epoch);
        match op {
            ScheduleOp::BarrierInit { .. } | ScheduleOp::RematBarrier { .. } => {
                hb.sync_all(epoch);
            }
            ScheduleOp::MaskedStart { .. } => {
                masked_depth += 1;
            }
            ScheduleOp::MaskedEnd { .. } => {
                masked_depth = masked_depth.saturating_sub(1);
            }
            ScheduleOp::LoopStart { trip_count_hint, .. } => {
                let is_zero = *trip_count_hint == 0;
                loop_zero_stack.push(is_zero);
                if is_zero {
                    zero_trip_depth += 1;
                }
                // An outer repeated loop owns the transition if it inherited
                // this same slot. A slot acquired in the body of that loop is
                // instead refreshed on each outer iteration.
                let held = if *trip_count_hint > 1 {
                    consumer_active.iter().filter_map(|(&id, &binding)| {
                        (!loop_ring_stack.iter().any(|frame| frame.held.get(&id) == Some(&binding)))
                            .then_some((id, binding))
                    }).collect()
                } else {
                    std::collections::BTreeMap::new()
                };
                loop_ring_stack.push(LoopRingFrame {
                    header: op_idx,
                    held,
                    trips: *trip_count_hint,
                    filled_slots: std::collections::BTreeSet::new(),
                    carried_consumed: std::collections::BTreeMap::new(),
                });
            }
            ScheduleOp::LoopEnd { .. } => {
                if loop_zero_stack.pop() == Some(true) {
                    zero_trip_depth = zero_trip_depth.saturating_sub(1);
                }
                if let Some(frame) = loop_ring_stack.pop()
                    && frame.trips >= 2
                {
                    for (id, binding @ (ring, slot, _, owner)) in frame.held {
                        if consumer_active.get(&id) != Some(&binding)
                            && hb.ring_reads.get(&(id, ring, slot)).is_some_and(|&at| at > frame.header + 1)
                        {
                            plan.loop_inputs.entry(frame.header).or_default().push(ScheduleOp::AsyncCopy {
                                src: id, dst: id, ring: None, slot: 0, bytes: find_view(id)?.bytes(),
                                role: owner, multicast_mask: 0,
                            });
                        }
                    }
                    for ((ring, slot), expected_views) in frame.carried_consumed {
                        let actual_views: std::collections::BTreeSet<BufferId> = ready_slots
                            .get(&(ring, slot))
                            .map(|m| m.keys().copied().collect())
                            .unwrap_or_default();
                        if actual_views != expected_views {
                            return Err(ScheduleContractError::RingSlotConflict {
                                ring,
                                slot,
                                detail: format!(
                                    "loop backedge refills ring slot with views {actual_views:?}, expected {expected_views:?}"
                                ),
                            });
                        }
                    }
                }
            }
            ScheduleOp::BarrierArrive { barrier, slot, .. } => {
                if matches!(
                    attachments.get(&op_idx).and_then(|a| a.unwrap_wrappers()),
                    Some(crate::tile_graph::TileOpAttachment::TcgenCommit { .. })
                ) {
                    plan.tcgen_commit_barriers.insert(*barrier);
                }
                if let Some(&rid) = ring_by_full_bar.get(barrier) {
                    let e = pending_ring_full.entry((*barrier, *slot)).or_insert((rid, 0, role));
                    e.1 += 1;
                    e.2 = role;
                } else {
                    hb.arrive_bar(*barrier, *slot, role);
                }
            }
            ScheduleOp::BarrierWait { barrier, slot, .. } => {
                if let Some((rid, count, prod_role)) = pending_ring_full.remove(&(*barrier, *slot)) {
                    plan.ring_full_flushes
                        .insert(op_idx, (*barrier, *slot, count, prod_role));
                    hb.publish_ring(rid, *barrier, *slot, prod_role);
                    flushed_ring_slots.insert((rid, *slot));
                }
                hb.wait_bar(*barrier, *slot, role);
            }
            ScheduleOp::RingAcquire { ring, slot, for_producer, .. } => {
                let r = find_ring(*ring)?;
                if *slot >= r.stages {
                    return Err(ScheduleContractError::RingSlotConflict {
                        ring: *ring,
                        slot: *slot,
                        detail: format!("slot >= ring stages {}", r.stages),
                    });
                }
                if *for_producer {
                    for frame in &mut loop_ring_stack {
                        frame.filled_slots.insert((*ring, *slot));
                    }
                    ready_slots.remove(&(*ring, *slot));
                    flushed_ring_slots.remove(&(*ring, *slot));
                    ring_fills.insert((*ring, *slot), RingSlotFill::default());
                } else {
                    hb.acquire_ring(*ring, *slot, role);
                    let bound_keys: std::collections::BTreeSet<BufferId> = ready_slots
                        .get(&(*ring, *slot))
                        .map(|b| b.keys().copied().collect())
                        .unwrap_or_default();
                    for frame in &mut loop_ring_stack {
                        if !frame.filled_slots.contains(&(*ring, *slot)) {
                            frame
                                .carried_consumed
                                .entry((*ring, *slot))
                                .or_default()
                                .extend(bound_keys.iter().copied());
                        }
                    }
                    if let Some(bound) = ready_slots.get(&(*ring, *slot)) {
                        for (&vid, &off) in bound {
                            if let Some(&(existing_ring, existing_slot, _, _)) = consumer_active.get(&vid)
                                && (existing_ring, existing_slot) != (*ring, *slot)
                            {
                                return Err(ScheduleContractError::RingActiveViewCollision {
                                    view: vid,
                                    existing_ring,
                                    new_ring: *ring,
                                });
                            }
                            consumer_active.insert(vid, (*ring, *slot, off, role));
                        }
                        plan.consumer_ring_bindings.insert(op_idx, bound.clone());
                    }
                }
            }
            ScheduleOp::RingRelease { ring, slot, for_producer, .. } => {
                let r_spec = find_ring(*ring)?;
                if *for_producer {
                    if let Some((rid, count, prod_role)) =
                        pending_ring_full.remove(&(r_spec.full_barrier, *slot))
                    {
                        plan.ring_full_flushes
                            .insert(op_idx, (r_spec.full_barrier, *slot, count, prod_role));
                        hb.publish_ring(rid, r_spec.full_barrier, *slot, prod_role);
                        flushed_ring_slots.insert((rid, *slot));
                    }
                    if let Some(fill) = ring_fills.remove(&(*ring, *slot)) {
                        for (&vid, &written) in &fill.view_written {
                            let expected = find_view(vid)?.bytes();
                            if written != expected {
                                return Err(ScheduleContractError::RingSlotConflict {
                                    ring: *ring,
                                    slot: *slot,
                                    detail: format!(
                                        "released with partial view {vid}: {written} B != {expected} B"
                                    ),
                                });
                            }
                        }
                        if !fill.view_start.is_empty() {
                            ready_slots.insert((*ring, *slot), fill.view_start);
                        }
                    }
                } else {
                    consumer_active.retain(|_, &mut (r, s, _, _)| !(r == *ring && s == *slot));
                }
            }
            ScheduleOp::TmemAlloc { alloc_id, columns, .. } => {
                if live_tmem_allocs.contains_key(alloc_id) {
                    return Err(ScheduleContractError::TmemLifetimeError {
                        detail: format!("duplicate live TmemAlloc {alloc_id}"),
                    });
                }
                live_tmem_allocs.insert(*alloc_id, (*columns, 0));
                live_tmem_order.push(*alloc_id);
                tmem_init_cols.insert(*alloc_id, std::collections::BTreeMap::new());
                hb.sync_all(epoch);
            }
            ScheduleOp::TmemDealloc { alloc_id, .. } => {
                live_tmem_allocs.remove(alloc_id);
                live_tmem_order.retain(|&id| id != *alloc_id);
                tmem_init_cols.remove(alloc_id);
                hb.clear_tmem_alloc(*alloc_id);
                let dead: Vec<BufferId> = tmem_view_owner
                    .iter()
                    .filter_map(|(&vid, b)| (b.alloc_id == *alloc_id).then_some(vid))
                    .collect();
                for vid in dead {
                    tmem_view_owner.remove(&vid);
                    initialized.remove(&vid);
                    hb.clear_view(vid);
                }
                hb.sync_all(epoch);
            }
            ScheduleOp::AsyncCopy { src, dst, ring, slot, bytes, .. } => {
                let sv = find_view(*src)?;
                let dv = find_view(*dst)?;
                let explicit_tmem = match attachments.get(&op_idx).and_then(|a| a.unwrap_wrappers()) {
                    Some(crate::tile_graph::TileOpAttachment::TmemSliceSpec { src: es, dst: ed, .. }) => (*es, *ed),
                    Some(crate::tile_graph::TileOpAttachment::AttentionCopy { kind, tmem_slice }) => match kind {
                        crate::tile_graph::AttentionCopyKind::SmemB128ToTmem => (None, *tmem_slice),
                        crate::tile_graph::AttentionCopyKind::TmemToSmemXor
                        | crate::tile_graph::AttentionCopyKind::TmemGappedToSmemB128
                        | crate::tile_graph::AttentionCopyKind::TmemToSmemB128Dq { .. }
                        | crate::tile_graph::AttentionCopyKind::TmemToGmemDkv { .. }
                        | crate::tile_graph::AttentionCopyKind::TmemPairToGmemDq => (*tmem_slice, None),
                        _ => (None, None),
                    },
                    _ => (None, None),
                };
                let dq_panel1_dst = match attachments.get(&op_idx).and_then(|a| a.unwrap_wrappers()) {
                    Some(crate::tile_graph::TileOpAttachment::AttentionCopy {
                        kind: crate::tile_graph::AttentionCopyKind::TmemToSmemB128Dq { panel1_dst },
                        ..
                    }) => Some(*panel1_dst),
                    _ => None,
                };
                if sv.space == MemorySpace::Tmem
                    && let Some(src_pl) = explicit_tmem.0
                {
                    let raw_cols = match sv.dtype {
                        ScalarDType::Bf16 | ScalarDType::F16 if sv.shape.len() == 2 && sv.shape[1].is_multiple_of(2) => {
                            sv.shape[1] / 2
                        }
                        ScalarDType::F32 | ScalarDType::I32 | ScalarDType::U32 if sv.shape.len() == 2 => sv.shape[1],
                        _ => return Err(ScheduleContractError::TmemDrainShapeMismatch { src: sv.id, dst: dv.id }),
                    };
                    let cols_u64 = if schedule.cta_group == 2 && sv.shape[0] == 64 && raw_cols.is_multiple_of(2) {
                        raw_cols / 2
                    } else {
                        raw_cols
                    };
                    let want_cols = u32::try_from(cols_u64).map_err(|_| {
                        ScheduleContractError::TmemLifetimeError {
                            detail: format!("TMEM drain src({}) columns exceed u32", sv.id),
                        }
                    })?;
                    let b = validate_explicit_tmem_placement(
                        &live_tmem_allocs, src_pl, want_cols, false, "AsyncCopy TMEM drain src",
                    )?;
                    let mut writers = std::collections::BTreeSet::new();
                    let col_map = tmem_init_cols.get(&b.alloc_id);
                    for c in 0..b.cols {
                        let pc = b.physical_col(c);
                        let Some(&wvid) = col_map.and_then(|m| m.get(&pc)) else {
                            return Err(ScheduleContractError::UninitializedRead {
                                op: "AsyncCopy TMEM slice src",
                                view: sv.id,
                                space: MemorySpace::Tmem,
                            });
                        };
                        writers.insert(wvid);
                    }
                    for wvid in writers {
                        hb.check_read(&consumer_active, find_view(wvid)?, role, epoch)?;
                    }
                    hb.check_tmem_read(b, sv.id, role, epoch)?;
                } else {
                    check_readable(&initialized, &consumer_active, sv, "AsyncCopy src")?;
                    hb.check_read(&consumer_active, sv, role, epoch)?;
                }
                check_writable(dv, "AsyncCopy dst")?;
                if sv.space == MemorySpace::Tmem {
                    let split_panel_ok = if let Some(p1_id) = dq_panel1_dst {
                        let p1v = find_view(p1_id)?;
                        check_writable(p1v, "AsyncCopy panel1_dst")?;
                        sv.shape.len() == 2
                            && dv.shape.len() == 2
                            && p1v.shape == dv.shape
                            && sv.shape[0] == dv.shape[0] * 2
                            && sv.shape[1] == dv.shape[1]
                    } else {
                        false
                    };
                    let shape_ok = split_panel_ok
                        || sv.shape == dv.shape
                        || (sv.shape.len() == 2
                            && dv.shape.len() == 3
                            && dv.shape[0] == 1
                            && dv.shape[1] == sv.shape[0]
                            && dv.shape[2] == sv.shape[1]);
                    if !shape_ok {
                        return Err(ScheduleContractError::TmemDrainShapeMismatch { src: sv.id, dst: dv.id });
                    }
                    if *bytes != dv.bytes() {
                        return Err(ScheduleContractError::CopyExtentMismatch {
                            src: sv.id, dst: dv.id, bytes: *bytes, src_bytes: sv.bytes(), dst_bytes: dv.bytes(),
                        });
                    }
                    if let Some(p1_id) = dq_panel1_dst {
                        let p1v = find_view(p1_id)?;
                        hb.check_write(p1v, role, epoch, None)?;
                        consumer_active.remove(&p1_id);
                        mark_written(p1_id, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                    }
                    let binding = if let Some(src_pl) = explicit_tmem.0 {
                        let raw_cols = match sv.dtype {
                            ScalarDType::Bf16 | ScalarDType::F16 if sv.shape[1].is_multiple_of(2) => sv.shape[1] / 2,
                            ScalarDType::F32 | ScalarDType::I32 | ScalarDType::U32 => sv.shape[1],
                            _ => return Err(ScheduleContractError::TmemDrainShapeMismatch { src: sv.id, dst: dv.id }),
                        };
                        let cols_u64 = if schedule.cta_group == 2 && sv.shape[0] == 64 && raw_cols.is_multiple_of(2) {
                            raw_cols / 2
                        } else {
                            raw_cols
                        };
                        validate_explicit_tmem_placement(
                            &live_tmem_allocs, src_pl, cols_u64 as u32, false, "AsyncCopy TMEM drain src",
                        )?
                    } else {
                        let b = tmem_view_owner.get(src).copied().ok_or_else(|| {
                            ScheduleContractError::TmemLifetimeError {
                                detail: format!("TMEM drain src({}) has no live TmemAlloc binding", sv.id),
                            }
                        })?;
                        hb.check_tmem_read(b, sv.id, role, epoch)?;
                        b
                    };
                    plan.tmem_bindings.insert(op_idx, binding);
                } else if dv.space == MemorySpace::Tmem {
                    if sv.shape != dv.shape || dv.shape.len() != 2 || dv.shape[0] != 128 {
                        return Err(ScheduleContractError::TmemDrainShapeMismatch { src: sv.id, dst: dv.id });
                    }
                    if *bytes != dv.bytes() {
                        return Err(ScheduleContractError::CopyExtentMismatch {
                            src: sv.id, dst: dv.id, bytes: *bytes, src_bytes: sv.bytes(), dst_bytes: dv.bytes(),
                        });
                    }
                    let cols_u64 = match dv.dtype {
                        ScalarDType::Bf16 | ScalarDType::F16 if dv.shape[1].is_multiple_of(2) => {
                            dv.shape[1] / 2
                        }
                        ScalarDType::F32 | ScalarDType::I32 | ScalarDType::U32 => dv.shape[1],
                        _ => {
                            return Err(ScheduleContractError::TmemDrainShapeMismatch { src: sv.id, dst: dv.id });
                        }
                    };
                    let cols = u32::try_from(cols_u64).map_err(|_| {
                        ScheduleContractError::TmemLifetimeError {
                            detail: format!("TMEM stage view {} columns exceed u32", dv.id),
                        }
                    })?;
                    let binding = if let Some(dst_pl) = explicit_tmem.1 {
                        validate_explicit_tmem_placement(
                            &live_tmem_allocs, dst_pl, cols, false, "AsyncCopy TMEM stage dst",
                        )?
                    } else if let Some(&existing) = tmem_view_owner.get(dst)
                        && live_tmem_allocs.contains_key(&existing.alloc_id)
                        && existing.cols == cols
                    {
                        existing
                    } else {
                        let &alloc_id = live_tmem_order.last().ok_or_else(|| {
                            ScheduleContractError::TmemLifetimeError {
                                detail: "AsyncCopy into TMEM requires a live TmemAlloc".into(),
                            }
                        })?;
                        let &(ncols, _) = live_tmem_allocs
                            .get(&alloc_id)
                            .ok_or_else(|| ScheduleContractError::TmemLifetimeError {
                                detail: format!("missing live TmemAlloc {alloc_id}"),
                            })?;
                        let col_offset = alloc_free_tmem_cols(
                            alloc_id, ncols, cols, &tmem_init_cols, &format!("AsyncCopy TMEM view {dst}"),
                        )?;
                        TmemSliceBinding { alloc_id, col_offset, cols, gapped_half_k: None }
                    };
                    hb.check_tmem_write(binding, *dst, role, epoch)?;
                    commit_tmem_write(
                        &mut tmem_init_cols, &mut tmem_view_owner, &mut initialized, &mut uncond_initialized,
                        &mut live_tmem_allocs, binding, *dst,
                    );
                    plan.tmem_bindings.insert(op_idx, binding);
                } else if *bytes == 0 || *bytes > sv.bytes() || *bytes > dv.bytes() {
                    return Err(ScheduleContractError::CopyOutOfBounds { src: sv.id, dst: dv.id, bytes: *bytes });
                }

                if let Some(rid) = ring {
                    let r = find_ring(*rid)?;
                    if flushed_ring_slots.contains(&(*rid, *slot)) {
                        return Err(ScheduleContractError::RingSlotConflict {
                            ring: *rid,
                            slot: *slot,
                            detail: "ring copy after full barrier already flushed".into(),
                        });
                    }
                    if *slot >= r.stages {
                        return Err(ScheduleContractError::RingSlotConflict {
                            ring: *rid, slot: *slot, detail: format!("slot >= ring stages {}", r.stages),
                        });
                    }
                    if dv.space != r.space {
                        return Err(ScheduleContractError::RingSlotConflict {
                            ring: *rid,
                            slot: *slot,
                            detail: format!("ring {:?} cannot stage into {:?} view {}", r.space, dv.space, dv.id),
                        });
                    }
                    let fill = ring_fills.entry((*rid, *slot)).or_default();
                    if let Some(prev) = fill.active_view
                        && prev != *dst
                    {
                        let prev_expected = find_view(prev)?.bytes();
                        let prev_written = fill.view_written.get(&prev).copied().unwrap_or(0);
                        if prev_written != prev_expected {
                            return Err(ScheduleContractError::RingSlotConflict {
                                ring: *rid,
                                slot: *slot,
                                detail: format!("switched from view {prev} ({prev_written}/{prev_expected} B) to {dst}"),
                            });
                        }
                        fill.closed_views.insert(prev);
                        fill.active_view = None;
                    }
                    if fill.closed_views.contains(dst) {
                        return Err(ScheduleContractError::RingSlotConflict {
                            ring: *rid, slot: *slot, detail: format!("interleaved non-contiguous copies into view {dst}"),
                        });
                    }
                    let src_off = if sv.space == MemorySpace::Tmem {
                        0u64
                    } else {
                        let cur_s = fill.src_written.get(src).copied().unwrap_or(0);
                        let next_s = cur_s.checked_add(*bytes).ok_or(
                            ScheduleContractError::CopyOutOfBounds { src: sv.id, dst: dv.id, bytes: *bytes },
                        )?;
                        if next_s > sv.bytes() {
                            return Err(ScheduleContractError::CopyOutOfBounds { src: sv.id, dst: dv.id, bytes: next_s });
                        }
                        fill.src_written.insert(*src, next_s);
                        cur_s
                    };
                    let dst_written = fill.view_written.get(dst).copied().unwrap_or(0);
                    let next_dst = dst_written.checked_add(*bytes).ok_or(
                        ScheduleContractError::CopyOutOfBounds { src: sv.id, dst: dv.id, bytes: *bytes },
                    )?;
                    if next_dst > dv.bytes() {
                        return Err(ScheduleContractError::CopyOutOfBounds { src: sv.id, dst: dv.id, bytes: next_dst });
                    }
                    let slot_off = fill.cursor;
                    let next_slot = slot_off.checked_add(*bytes).ok_or_else(|| {
                        ScheduleContractError::RingSlotConflict {
                            ring: *rid, slot: *slot, detail: "slot cursor overflow".into(),
                        }
                    })?;
                    if next_slot > r.bytes_per_stage {
                        return Err(ScheduleContractError::RingSlotConflict {
                            ring: *rid, slot: *slot, detail: format!("total {next_slot} B exceeds bytes_per_stage={}", r.bytes_per_stage),
                        });
                    }
                    fill.active_view = Some(*dst);
                    let view_slot_base = *fill.view_start.entry(*dst).or_insert(slot_off);
                    fill.view_written.insert(*dst, next_dst);
                    fill.cursor = next_slot;
                    plan.ring_copies.insert(op_idx, RingCopyPlan {
                        src: *src,
                        dst: *dst,
                        ring: *rid,
                        slot: *slot,
                        src_byte_offset: src_off,
                        dst_slot_byte_offset: slot_off,
                        dst_view_slot_base: view_slot_base,
                        dst_view_byte_offset: slot_off - view_slot_base,
                        bytes: *bytes,
                    });
                } else {
                    if *bytes != dv.bytes() {
                        return Err(ScheduleContractError::CopyExtentMismatch {
                            src: sv.id, dst: dv.id, bytes: *bytes, src_bytes: sv.bytes(), dst_bytes: dv.bytes(),
                        });
                    }
                    hb.check_write(dv, role, epoch, None)?;
                    consumer_active.remove(dst);
                    mark_written(*dst, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dv = find_view(*dst)?;
                check_writable(dv, "GenericStore")?;
                hb.check_write(dv, role, epoch, None)?;
                consumer_active.remove(dst);
                mark_written(*dst, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
            }
            ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group, .. } => {
                let lv = find_view(*lhs)?;
                let rv = find_view(*rhs)?;
                let av = find_view(*acc)?;
                check_writable(av, "Product acc")?;
                let acc_root = canonical_root(*acc);
                if acc_root == canonical_root(*lhs) {
                    return Err(ScheduleContractError::AliasConflict { op: "Product", output: *acc, input: *lhs });
                }
                if acc_root == canonical_root(*rhs) {
                    return Err(ScheduleContractError::AliasConflict { op: "Product", output: *acc, input: *rhs });
                }
                let explicit_tmem = match attachments.get(&op_idx).and_then(|a| a.unwrap_wrappers()) {
                    Some(crate::tile_graph::TileOpAttachment::TmemSliceSpec { src, dst, .. }) => (*src, *dst),
                    _ => (None, None),
                };
                if !(lv.space == MemorySpace::Tmem && explicit_tmem.0.is_some()) {
                    check_readable(&initialized, &consumer_active, lv, "Product lhs")?;
                    hb.check_read(&consumer_active, lv, role, epoch)?;
                }
                check_readable(&initialized, &consumer_active, rv, "Product rhs")?;
                hb.check_read(&consumer_active, rv, role, epoch)?;
                let (m64, n64, k64) = (u64::from(*m), u64::from(*n), u64::from(*k));
                let (tl, tr) = match attachments.get(&op_idx).and_then(|a| a.unwrap_wrappers()) {
                    Some(
                        crate::tile_graph::TileOpAttachment::Product {
                            transpose_lhs,
                            transpose_rhs,
                        }
                        | crate::tile_graph::TileOpAttachment::ProductAccum {
                            transpose_lhs,
                            transpose_rhs,
                            ..
                        },
                    ) => (*transpose_lhs, *transpose_rhs),
                    Some(crate::tile_graph::TileOpAttachment::TmemSliceSpec {
                        product_flags: Some((tl, tr, _, _)),
                        ..
                    }) => (*tl, *tr),
                    _ => (false, false),
                };
                let want_lhs = if tl { [k64, m64] } else { [m64, k64] };
                let want_rhs = if tr { [n64, k64] } else { [k64, n64] };
                let rhs_ok = rv.shape == want_rhs
                    || (*cta_group == 2
                        && n64.is_multiple_of(2)
                        && rv.shape == if tr { [n64 / 2, k64] } else { [k64, n64 / 2] });
                if lv.shape != want_lhs || !rhs_ok || av.shape != [m64, n64] {
                    return Err(ScheduleContractError::ShapeMismatch {
                        op: "Product",
                        detail: format!(
                            "MNK=({m},{n},{k}) cta_group={cta_group} tl={tl} tr={tr} vs lhs={:?} rhs={:?} acc={:?}",
                            lv.shape, rv.shape, av.shape
                        ),
                    });
                }
                let lhs_tmem_binding = if lv.space == MemorySpace::Tmem {
                    if tl {
                        return Err(ScheduleContractError::ShapeMismatch {
                            op: "Product",
                            detail: "TS Product with TMEM lhs requires non-transposed K-major lhs".into(),
                        });
                    }
                    let want_cols = match lv.dtype {
                        ScalarDType::Bf16 | ScalarDType::F16 if k.is_multiple_of(2) => *k / 2,
                        ScalarDType::F32 | ScalarDType::I32 | ScalarDType::U32 => *k,
                        _ => {
                            return Err(ScheduleContractError::ShapeMismatch {
                                op: "Product",
                                detail: format!("unsupported TMEM lhs dtype {:?} with k={k}", lv.dtype),
                            });
                        }
                    };
                    let b = if let Some(src_pl) = explicit_tmem.0 {
                        let b = validate_explicit_tmem_placement(
                            &live_tmem_allocs,
                            src_pl,
                            want_cols,
                            matches!(lv.dtype, ScalarDType::Bf16 | ScalarDType::F16),
                            "TS Product lhs",
                        )?;
                        let mut writers = std::collections::BTreeSet::new();
                        let col_map = tmem_init_cols.get(&b.alloc_id);
                        for c in 0..b.cols {
                            let pc = b.physical_col(c);
                            let Some(&wvid) = col_map.and_then(|m| m.get(&pc)) else {
                                return Err(ScheduleContractError::UninitializedRead {
                                    op: "TS Product lhs slice",
                                    view: lv.id,
                                    space: MemorySpace::Tmem,
                                });
                            };
                            writers.insert(wvid);
                        }
                        for wvid in writers {
                            hb.check_read(&consumer_active, find_view(wvid)?, role, epoch)?;
                        }
                        b
                    } else {
                        let b = tmem_view_owner.get(lhs).copied().ok_or_else(|| {
                            ScheduleContractError::TmemLifetimeError {
                                detail: format!("TS Product lhs({}) has no live TmemAlloc binding", lv.id),
                            }
                        })?;
                        if b.cols != want_cols {
                            return Err(ScheduleContractError::TmemLifetimeError {
                                detail: format!(
                                    "TS Product lhs({}) has {} TMEM cols, expected {want_cols}",
                                    lv.id, b.cols
                                ),
                            });
                        }
                        b
                    };
                    hb.check_tmem_read(b, lv.id, role, epoch)?;
                    plan.tmem_lhs_bindings.insert(op_idx, b);
                    Some(b)
                } else {
                    None
                };
                if av.space == MemorySpace::Tmem {
                    // Blackwell Layout B (`cta_group == 2, local_m == 64`) packs both halves of
                    // `N` into the upper and lower 64-row banks of `N / 2` physical TMEM columns.
                    let phys_cols = if *cta_group == 2 && *m == 64 && n.is_multiple_of(2) {
                        *n / 2
                    } else {
                        *n
                    };
                    let binding = if let Some(dst_pl) = explicit_tmem.1 {
                        if dst_pl.layout != crate::physical_layout::TmemColumnLayout::Contiguous {
                            return Err(ScheduleContractError::TmemLifetimeError {
                                detail: "Product TMEM accumulator requires Contiguous column layout".into(),
                            });
                        }
                        validate_explicit_tmem_placement(
                            &live_tmem_allocs, dst_pl, phys_cols, false, "Product TMEM acc",
                        )?
                    } else if let Some(&existing) = tmem_view_owner.get(acc)
                        && live_tmem_allocs.contains_key(&existing.alloc_id)
                        && existing.cols == phys_cols
                    {
                        existing
                    } else {
                        let &alloc_id = live_tmem_order.last().ok_or_else(|| {
                            ScheduleContractError::TmemLifetimeError {
                                detail: "Product TMEM accumulator requires a live TmemAlloc".into(),
                            }
                        })?;
                        let &(ncols, _) = live_tmem_allocs
                            .get(&alloc_id)
                            .ok_or_else(|| ScheduleContractError::TmemLifetimeError {
                                detail: format!("missing live TmemAlloc {alloc_id}"),
                            })?;
                        let col_offset = alloc_free_tmem_cols(
                            alloc_id, ncols, phys_cols, &tmem_init_cols, &format!("Product TMEM view {acc}"),
                        )?;
                        let b = TmemSliceBinding { alloc_id, col_offset, cols: phys_cols, gapped_half_k: None };
                        tmem_view_owner.insert(*acc, b);
                        b
                    };
                    if let Some(lb) = lhs_tmem_binding
                        && lb.overlaps_physical(binding)
                    {
                        return Err(ScheduleContractError::AliasConflict {
                            op: "Product",
                            output: *acc,
                            input: *lhs,
                        });
                    }
                    hb.check_tmem_write(binding, *acc, role, epoch)?;
                    commit_tmem_write(
                        &mut tmem_init_cols, &mut tmem_view_owner, &mut initialized, &mut uncond_initialized,
                        &mut live_tmem_allocs, binding, *acc,
                    );
                    plan.tmem_bindings.insert(op_idx, binding);
                }
                hb.check_write(av, role, epoch, None)?;
                consumer_active.remove(acc);
                mark_written(*acc, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
            }
            ScheduleOp::Reduce { src, dst, axis, .. } => {
                let sv = find_view(*src)?;
                let dv = find_view(*dst)?;
                check_writable(dv, "Reduce dst")?;
                if canonical_root(*dst) == canonical_root(*src) {
                    return Err(ScheduleContractError::AliasConflict { op: "Reduce", output: *dst, input: *src });
                }
                check_readable(&initialized, &consumer_active, sv, "Reduce src")?;
                hb.check_read(&consumer_active, sv, role, epoch)?;
                let ax = *axis as usize;
                if ax >= sv.shape.len() {
                    return Err(ScheduleContractError::ShapeMismatch {
                        op: "Reduce", detail: format!("axis {axis} out of range for rank {}", sv.shape.len()),
                    });
                }
                let red_att = match attachments.get(&op_idx).and_then(|a| a.unwrap_wrappers()) {
                    Some(crate::tile_graph::TileOpAttachment::Reduce(k)) => Some(*k),
                    _ => None,
                };
                let preserves_shape = matches!(
                    red_att,
                    Some(
                        crate::tile_graph::ReduceKind::SoftmaxBwdGrad { .. }
                            | crate::tile_graph::ReduceKind::SoftmaxBwdDsOnly { .. }
                            | crate::tile_graph::ReduceKind::SoftmaxBwdProbs { .. }
                            | crate::tile_graph::ReduceKind::SoftmaxBwdFromProbs { .. }
                            | crate::tile_graph::ReduceKind::SoftmaxBwdJoint { .. }
                            | crate::tile_graph::ReduceKind::FlashSoftmaxFinalize { .. }
                            | crate::tile_graph::ReduceKind::FlashSoftmaxSinkBwd { .. }
                            | crate::tile_graph::ReduceKind::RmsNorm { .. }
                            | crate::tile_graph::ReduceKind::RmsNormBwd { .. }
                            | crate::tile_graph::ReduceKind::ChunkDecay { .. }
                            | crate::tile_graph::ReduceKind::ChunkCumsum { .. }
                            | crate::tile_graph::ReduceKind::UnitLowerTriSolve
                            | crate::tile_graph::ReduceKind::RowDotSum { per_col: true, .. }
                            | crate::tile_graph::ReduceKind::TerminalGradAccum { .. }
                            | crate::tile_graph::ReduceKind::GatedRmsNorm { .. }
                            | crate::tile_graph::ReduceKind::QkNormRope { .. }
                    )
                );
                let custom_shape = matches!(
                    red_att,
                    Some(
                        crate::tile_graph::ReduceKind::PerKeyIntraScores { .. }
                            | crate::tile_graph::ReduceKind::PerKeyIntraGrad { .. }
                    )
                );
                if preserves_shape {
                    if dv.shape != sv.shape {
                        return Err(ScheduleContractError::ShapeMismatch {
                            op: "Reduce",
                            detail: format!("dst({}) shape {:?} != src shape {:?}", dv.id, dv.shape, sv.shape),
                        });
                    }
                } else if custom_shape {
                    // Exact [C, Dk] <-> [C, C] shape validated by `validate_tiled_program`.
                } else {
                    let expected = sv.elements() / sv.shape[ax].max(1);
                    if dv.elements() != expected {
                        return Err(ScheduleContractError::ShapeMismatch {
                            op: "Reduce", detail: format!("dst({}) elements {} != expected {expected}", dv.id, dv.elements()),
                        });
                    }
                }
                // Check additional read operands before writes so aliasing/HB ordering stays exact.
                match red_att {
                    Some(crate::tile_graph::ReduceKind::OnlineSoftmax {
                        p_view,
                        sum_view,
                        acc_view,
                        mask_view,
                        bias_view,
                        score_cfg,
                        ..
                    }) => {
                        for state in [*dst, sum_view].into_iter().chain(acc_view) {
                            if initialized.contains(&state) || consumer_active.contains_key(&state) {
                                hb.check_read(&consumer_active, find_view(state)?, role, epoch)?;
                            }
                        }
                        for r_id in mask_view
                            .into_iter()
                            .chain(bias_view)
                            .chain(score_cfg.q_seg_view)
                            .chain(score_cfg.kv_seg_view)
                            .chain(score_cfg.q_start_view)
                        {
                            let rv = find_view(r_id)?;
                            check_readable(&initialized, &consumer_active, rv, "OnlineSoftmax input")?;
                            hb.check_read(&consumer_active, rv, role, epoch)?;
                            for w_id in [*dst, p_view, sum_view].into_iter().chain(acc_view) {
                                if canonical_root(w_id) == canonical_root(r_id) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "OnlineSoftmax",
                                        output: w_id,
                                        input: r_id,
                                    });
                                }
                            }
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::SoftmaxBwdAccumD {
                        dp_view,
                        lse_view,
                        mask_view,
                        bias_view,
                        vis_view,
                        score_cfg,
                        ..
                    }) => {
                        for r_id in [dp_view, lse_view]
                            .into_iter()
                            .chain(mask_view)
                            .chain(bias_view)
                            .chain(score_cfg.q_seg_view)
                            .chain(score_cfg.kv_seg_view)
                            .chain(score_cfg.q_start_view)
                        {
                            if canonical_root(*dst) == canonical_root(r_id) {
                                return Err(ScheduleContractError::AliasConflict {
                                    op: "SoftmaxBwdAccumD",
                                    output: *dst,
                                    input: r_id,
                                });
                            }
                            let rv = find_view(r_id)?;
                            check_readable(&initialized, &consumer_active, rv, "SoftmaxBwdAccumD input")?;
                            hb.check_read(&consumer_active, rv, role, epoch)?;
                        }
                        if let Some(vv_id) = vis_view {
                            let vv = find_view(vv_id)?;
                            check_writable(vv, "SoftmaxBwdAccumD vis_view")?;
                            for other in [*dst, *src, dp_view, lse_view]
                                .into_iter()
                                .chain(mask_view)
                                .chain(bias_view)
                                .chain(score_cfg.q_seg_view)
                                .chain(score_cfg.kv_seg_view)
                                .chain(score_cfg.q_start_view)
                            {
                                if canonical_root(vv_id) == canonical_root(other) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "SoftmaxBwdAccumD",
                                        output: vv_id,
                                        input: other,
                                    });
                                }
                            }
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::SoftmaxBwdGrad {
                        dp_view,
                        lse_view,
                        d_view,
                        p_view,
                        mask_view,
                        bias_view,
                        vis_view,
                        d_out_view,
                        dbias_view,
                        score_cfg,
                        ..
                    }) => {
                        let pv = find_view(p_view)?;
                        check_writable(pv, "SoftmaxBwdGrad p_view")?;
                        if canonical_root(p_view) == canonical_root(*dst) {
                            return Err(ScheduleContractError::AliasConflict {
                                op: "SoftmaxBwdGrad",
                                output: p_view,
                                input: *dst,
                            });
                        }
                        for (w_opt, label) in [(d_out_view, "d_out_view"), (dbias_view, "dbias_view")] {
                            if let Some(wid) = w_opt {
                                let wv = find_view(wid)?;
                                check_writable(wv, label)?;
                                if canonical_root(wid) == canonical_root(*dst)
                                    || canonical_root(wid) == canonical_root(p_view)
                                {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "SoftmaxBwdGrad",
                                        output: wid,
                                        input: *dst,
                                    });
                                }
                            }
                        }
                        if let (Some(a), Some(b)) = (d_out_view, dbias_view)
                            && canonical_root(a) == canonical_root(b)
                        {
                            return Err(ScheduleContractError::AliasConflict {
                                op: "SoftmaxBwdGrad",
                                output: a,
                                input: b,
                            });
                        }
                        for r_id in [*src, dp_view, lse_view, d_view]
                            .into_iter()
                            .chain(mask_view)
                            .chain(bias_view)
                            .chain(vis_view)
                            .chain(score_cfg.q_seg_view)
                            .chain(score_cfg.kv_seg_view)
                            .chain(score_cfg.q_start_view)
                        {
                            for w_id in [*dst, p_view].into_iter().chain(d_out_view).chain(dbias_view) {
                                if canonical_root(w_id) == canonical_root(r_id) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "SoftmaxBwdGrad",
                                        output: w_id,
                                        input: r_id,
                                    });
                                }
                            }
                            if r_id != *src {
                                let rv = find_view(r_id)?;
                                check_readable(&initialized, &consumer_active, rv, "SoftmaxBwdGrad input")?;
                                hb.check_read(&consumer_active, rv, role, epoch)?;
                            }
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::FlashSoftmaxFinalize {
                        max_view,
                        sum_view,
                        lse_view,
                        sinks_view,
                        ..
                    }) => {
                        let lv = find_view(lse_view)?;
                        check_writable(lv, "FlashSoftmaxFinalize lse_view")?;
                        if canonical_root(lse_view) == canonical_root(*dst) {
                            return Err(ScheduleContractError::AliasConflict {
                                op: "FlashSoftmaxFinalize",
                                output: lse_view,
                                input: *dst,
                            });
                        }
                        for r_id in [max_view, sum_view].into_iter().chain(sinks_view) {
                            for w_id in [*dst, lse_view] {
                                if canonical_root(w_id) == canonical_root(r_id) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "FlashSoftmaxFinalize",
                                        output: w_id,
                                        input: r_id,
                                    });
                                }
                            }
                            let rv = find_view(r_id)?;
                            check_readable(&initialized, &consumer_active, rv, "FlashSoftmaxFinalize input")?;
                            hb.check_read(&consumer_active, rv, role, epoch)?;
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::FlashSoftmaxSinkBwd {
                        lse_view,
                        vis_view,
                        sinks_view,
                        dsinks_view,
                        ..
                    }) => {
                        if let Some(dsv) = dsinks_view {
                            let wv = find_view(dsv)?;
                            check_writable(wv, "FlashSoftmaxSinkBwd dsinks_view")?;
                            if canonical_root(dsv) == canonical_root(*dst) {
                                return Err(ScheduleContractError::AliasConflict {
                                    op: "FlashSoftmaxSinkBwd",
                                    output: dsv,
                                    input: *dst,
                                });
                            }
                        }
                        for r_id in [lse_view, vis_view].into_iter().chain(sinks_view) {
                            for w_id in std::iter::once(*dst).chain(dsinks_view) {
                                if canonical_root(w_id) == canonical_root(r_id) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "FlashSoftmaxSinkBwd",
                                        output: w_id,
                                        input: r_id,
                                    });
                                }
                            }
                            let rv = find_view(r_id)?;
                            check_readable(&initialized, &consumer_active, rv, "FlashSoftmaxSinkBwd input")?;
                            hb.check_read(&consumer_active, rv, role, epoch)?;
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::RmsNorm {
                        weight_view,
                        inv_view,
                        ..
                    }) => {
                        if let Some(w_id) = weight_view {
                            if canonical_root(*dst) == canonical_root(w_id) {
                                return Err(ScheduleContractError::AliasConflict {
                                    op: "RmsNorm",
                                    output: *dst,
                                    input: w_id,
                                });
                            }
                            let wv = find_view(w_id)?;
                            check_readable(&initialized, &consumer_active, wv, "RmsNorm weight")?;
                            hb.check_read(&consumer_active, wv, role, epoch)?;
                        }
                        if let Some(i_id) = inv_view {
                            let iv = find_view(i_id)?;
                            check_writable(iv, "RmsNorm inv_view")?;
                            if canonical_root(i_id) == canonical_root(*dst)
                                || canonical_root(i_id) == canonical_root(*src)
                                || weight_view.is_some_and(|w| canonical_root(i_id) == canonical_root(w))
                            {
                                return Err(ScheduleContractError::AliasConflict {
                                    op: "RmsNorm",
                                    output: i_id,
                                    input: *src,
                                });
                            }
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::RmsNormBwd {
                        x_view,
                        inv_view,
                        weight_view,
                        dw_view,
                    }) => {
                        for r_id in [x_view, inv_view].into_iter().chain(weight_view) {
                            if canonical_root(*dst) == canonical_root(r_id) {
                                return Err(ScheduleContractError::AliasConflict {
                                    op: "RmsNormBwd",
                                    output: *dst,
                                    input: r_id,
                                });
                            }
                            let rv = find_view(r_id)?;
                            check_readable(&initialized, &consumer_active, rv, "RmsNormBwd input")?;
                            hb.check_read(&consumer_active, rv, role, epoch)?;
                        }
                        if let Some(dw_id) = dw_view {
                            let dwv = find_view(dw_id)?;
                            check_writable(dwv, "RmsNormBwd dw_view")?;
                            for other in [*dst, *src, x_view, inv_view].into_iter().chain(weight_view) {
                                if canonical_root(dw_id) == canonical_root(other) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "RmsNormBwd",
                                        output: dw_id,
                                        input: other,
                                    });
                                }
                            }
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::ChunkDecay { g_view, starts_view, .. }) => {
                        for r_id in g_view.into_iter().chain(starts_view) {
                            if canonical_root(*dst) == canonical_root(r_id) {
                                return Err(ScheduleContractError::AliasConflict {
                                    op: "ChunkDecay",
                                    output: *dst,
                                    input: r_id,
                                });
                            }
                            let rv = find_view(r_id)?;
                            check_readable(&initialized, &consumer_active, rv, "ChunkDecay aux")?;
                            hb.check_read(&consumer_active, rv, role, epoch)?;
                        }
                    }
                    Some(
                        k @ (crate::tile_graph::ReduceKind::SoftmaxBwdDsOnly { .. }
                        | crate::tile_graph::ReduceKind::SoftmaxBwdProbs { .. }
                        | crate::tile_graph::ReduceKind::SoftmaxBwdFromProbs { .. }
                        | crate::tile_graph::ReduceKind::SoftmaxBwdJoint { .. }
                        | crate::tile_graph::ReduceKind::ChunkCumsum { .. }
                        | crate::tile_graph::ReduceKind::PerKeyIntraScores { .. }
                        | crate::tile_graph::ReduceKind::PerKeyIntraGrad { .. }
                        | crate::tile_graph::ReduceKind::RowDotSum { .. }
                        | crate::tile_graph::ReduceKind::TerminalGradAccum { .. }
                        | crate::tile_graph::ReduceKind::GatedRmsNorm { .. }
                        | crate::tile_graph::ReduceKind::QkNormRope { .. }),
                    ) => {
                        if let crate::tile_graph::ReduceKind::RowDotSum { add_to_dst: true, .. } = k
                        {
                            check_readable(&initialized, &consumer_active, dv, "RowDotSum dst")?;
                            hb.check_read(&consumer_active, dv, role, epoch)?;
                        }
                        k.visit_auxiliary_views(|vid, is_read| {
                            if is_read {
                                if canonical_root(*dst) == canonical_root(vid) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "Reduce",
                                        output: *dst,
                                        input: vid,
                                    });
                                }
                                let rv = find_view(vid)?;
                                check_readable(&initialized, &consumer_active, rv, "Reduce aux read")?;
                                hb.check_read(&consumer_active, rv, role, epoch)?;
                            } else {
                                let wv = find_view(vid)?;
                                check_writable(wv, "Reduce aux write")?;
                                if canonical_root(vid) == canonical_root(*src) {
                                    return Err(ScheduleContractError::AliasConflict {
                                        op: "Reduce",
                                        output: vid,
                                        input: *src,
                                    });
                                }
                            }
                            Ok(())
                        })?;
                    }
                    _ => {}
                }
                if sv.space == MemorySpace::Tmem
                    && let Some(&sb) = tmem_view_owner.get(src)
                {
                    hb.check_tmem_read(sb, sv.id, role, epoch)?;
                    plan.tmem_lhs_bindings.insert(op_idx, sb);
                }
                if let Some(aux_tmem_r) = match red_att {
                    Some(
                        crate::tile_graph::ReduceKind::SoftmaxBwdDsOnly { dp_view, .. }
                        | crate::tile_graph::ReduceKind::SoftmaxBwdJoint { dp_view, .. },
                    ) => Some(dp_view),
                    Some(crate::tile_graph::ReduceKind::SoftmaxBwdFromProbs { p_view, .. }) => Some(p_view),
                    _ => None,
                } && let Some(&ab) = tmem_view_owner.get(&aux_tmem_r)
                {
                    hb.check_tmem_read(ab, aux_tmem_r, role, epoch)?;
                    plan.tmem_aux_bindings.insert(op_idx, ab);
                }
                if let Some(crate::tile_graph::ReduceKind::SoftmaxBwdJoint {
                    p_view,
                    p_tmem_slice,
                    ..
                }) = red_att
                {
                    let pv = find_view(p_view)?;
                    check_writable(pv, "SoftmaxBwdJoint p_view")?;
                    if pv.space == MemorySpace::Tmem
                        && let Some(p_pl) = p_tmem_slice
                    {
                        let p_want = match pv.dtype {
                            ScalarDType::Bf16 | ScalarDType::F16 if pv.shape.last().is_some_and(|c| c.is_multiple_of(2)) => {
                                (*pv.shape.last().unwrap() / 2) as u32
                            }
                            _ => *pv.shape.last().unwrap_or(&0) as u32,
                        };
                        let pb = validate_explicit_tmem_placement(
                            &live_tmem_allocs,
                            p_pl,
                            p_want,
                            matches!(pv.dtype, ScalarDType::Bf16 | ScalarDType::F16),
                            "Reduce SoftmaxBwdJoint p_view",
                        )?;
                        hb.check_tmem_write(pb, p_view, role, epoch)?;
                        commit_tmem_write(
                            &mut tmem_init_cols, &mut tmem_view_owner, &mut initialized, &mut uncond_initialized,
                            &mut live_tmem_allocs, pb, p_view,
                        );
                    }
                    hb.check_write(pv, role, epoch, None)?;
                    consumer_active.remove(&p_view);
                    mark_written(p_view, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                }
                if dv.space == MemorySpace::Tmem {
                    let explicit_dst = match red_att {
                        Some(
                            crate::tile_graph::ReduceKind::SoftmaxBwdDsOnly { dst_tmem_slice, .. }
                            | crate::tile_graph::ReduceKind::SoftmaxBwdProbs { dst_tmem_slice, .. }
                            | crate::tile_graph::ReduceKind::SoftmaxBwdFromProbs { dst_tmem_slice, .. }
                            | crate::tile_graph::ReduceKind::SoftmaxBwdJoint { ds_tmem_slice: dst_tmem_slice, .. },
                        ) => dst_tmem_slice,
                        _ => None,
                    };
                    let want_cols = match dv.dtype {
                        ScalarDType::Bf16 | ScalarDType::F16 if dv.shape.last().is_some_and(|c| c.is_multiple_of(2)) => {
                            (*dv.shape.last().unwrap() / 2) as u32
                        }
                        _ => *dv.shape.last().unwrap_or(&0) as u32,
                    };
                    if let Some(dst_pl) = explicit_dst {
                        let b = validate_explicit_tmem_placement(
                            &live_tmem_allocs,
                            dst_pl,
                            want_cols,
                            matches!(dv.dtype, ScalarDType::Bf16 | ScalarDType::F16),
                            "Reduce TMEM dst",
                        )?;
                        hb.check_tmem_write(b, *dst, role, epoch)?;
                        commit_tmem_write(
                            &mut tmem_init_cols, &mut tmem_view_owner, &mut initialized, &mut uncond_initialized,
                            &mut live_tmem_allocs, b, *dst,
                        );
                        plan.tmem_bindings.insert(op_idx, b);
                    }
                }
                hb.check_write(dv, role, epoch, None)?;
                consumer_active.remove(dst);
                mark_written(*dst, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                if let Some(crate::tile_graph::ReduceKind::SoftmaxBwdFromProbs { smem_trans_view: Some(stv), .. }) = red_att {
                    let wv = find_view(stv)?;
                    hb.check_write(wv, role, epoch, None)?;
                    consumer_active.remove(&stv);
                    mark_written(stv, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                }
                if let Some(crate::tile_graph::ReduceKind::SoftmaxBwdJoint { ds_dq_view: Some(ddv), .. }) = red_att {
                    let wv = find_view(ddv)?;
                    hb.check_write(wv, role, epoch, None)?;
                    consumer_active.remove(&ddv);
                    mark_written(ddv, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                }
                match red_att {
                    Some(crate::tile_graph::ReduceKind::OnlineSoftmax {
                        p_view,
                        sum_view,
                        acc_view,
                        ..
                    }) => {
                        let pv = find_view(p_view)?;
                        let lv = find_view(sum_view)?;
                        check_writable(pv, "OnlineSoftmax p_view")?;
                        check_writable(lv, "OnlineSoftmax sum_view")?;
                        if canonical_root(p_view) == canonical_root(*src) {
                            return Err(ScheduleContractError::AliasConflict {
                                op: "OnlineSoftmax",
                                output: p_view,
                                input: *src,
                            });
                        }
                        if canonical_root(sum_view) == canonical_root(*src) {
                            return Err(ScheduleContractError::AliasConflict {
                                op: "OnlineSoftmax",
                                output: sum_view,
                                input: *src,
                            });
                        }
                        hb.check_write(pv, role, epoch, None)?;
                        hb.check_write(lv, role, epoch, None)?;
                        consumer_active.remove(&p_view);
                        consumer_active.remove(&sum_view);
                        mark_written(p_view, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                        mark_written(sum_view, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                        if let Some(av_id) = acc_view {
                            let av = find_view(av_id)?;
                            check_writable(av, "OnlineSoftmax acc_view")?;
                            if canonical_root(av_id) == canonical_root(*src) {
                                return Err(ScheduleContractError::AliasConflict {
                                    op: "OnlineSoftmax",
                                    output: av_id,
                                    input: *src,
                                });
                            }
                            hb.check_write(av, role, epoch, None)?;
                            consumer_active.remove(&av_id);
                            mark_written(av_id, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::SoftmaxBwdAccumD {
                        vis_view: Some(vv_id),
                        ..
                    }) => {
                        let vv = find_view(vv_id)?;
                        hb.check_write(vv, role, epoch, None)?;
                        consumer_active.remove(&vv_id);
                        mark_written(vv_id, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                    }
                    Some(crate::tile_graph::ReduceKind::SoftmaxBwdGrad {
                        p_view,
                        d_out_view,
                        dbias_view,
                        ..
                    }) => {
                        let pv = find_view(p_view)?;
                        hb.check_write(pv, role, epoch, None)?;
                        consumer_active.remove(&p_view);
                        mark_written(p_view, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                        for wid in d_out_view.into_iter().chain(dbias_view) {
                            let wv = find_view(wid)?;
                            hb.check_write(wv, role, epoch, None)?;
                            consumer_active.remove(&wid);
                            mark_written(wid, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                        }
                    }
                    Some(crate::tile_graph::ReduceKind::FlashSoftmaxFinalize { lse_view, .. }) => {
                        let lv = find_view(lse_view)?;
                        hb.check_write(lv, role, epoch, None)?;
                        consumer_active.remove(&lse_view);
                        mark_written(lse_view, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                    }
                    Some(crate::tile_graph::ReduceKind::FlashSoftmaxSinkBwd {
                        dsinks_view: Some(dsv),
                        ..
                    }) => {
                        let wv = find_view(dsv)?;
                        hb.check_write(wv, role, epoch, None)?;
                        consumer_active.remove(&dsv);
                        mark_written(dsv, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                    }
                    Some(crate::tile_graph::ReduceKind::RmsNorm {
                        inv_view: Some(i_id),
                        ..
                    })
                    | Some(crate::tile_graph::ReduceKind::RmsNormBwd {
                        dw_view: Some(i_id),
                        ..
                    })
                    | Some(crate::tile_graph::ReduceKind::GatedRmsNorm {
                        inv_view: Some(i_id),
                        ..
                    })
                    | Some(crate::tile_graph::ReduceKind::PerKeyIntraGrad {
                        dk_view: i_id,
                        ..
                    }) => {
                        let iv = find_view(i_id)?;
                        hb.check_write(iv, role, epoch, None)?;
                        consumer_active.remove(&i_id);
                        mark_written(i_id, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                    }
                    _ => {}
                }
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                let stv = find_view(*state)?;
                let inv = find_view(*input)?;
                let outv = find_view(*output)?;
                check_writable(stv, "ScanStep state")?;
                check_writable(outv, "ScanStep output")?;
                check_readable(&initialized, &consumer_active, stv, "ScanStep state")?;
                check_readable(&initialized, &consumer_active, inv, "ScanStep input")?;
                hb.check_read(&consumer_active, stv, role, epoch)?;
                hb.check_read(&consumer_active, inv, role, epoch)?;
                if stv.elements() != inv.elements() || stv.elements() != outv.elements() {
                    return Err(ScheduleContractError::ShapeMismatch {
                        op: "ScanStep",
                        detail: format!("state={} input={} output={}", stv.elements(), inv.elements(), outv.elements()),
                    });
                }
                let state_ring_owner = consumer_active.get(state).map(|&(_, _, _, r)| r);
                hb.check_write(stv, role, epoch, state_ring_owner)?;
                hb.check_write(outv, role, epoch, None)?;
                if state_ring_owner.is_none() {
                    mark_written(*state, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                }
                consumer_active.remove(output);
                mark_written(*output, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                if inputs.is_empty() {
                    return Err(ScheduleContractError::ShapeMismatch {
                        op: "Elementwise", detail: "requires at least one input".into(),
                    });
                }
                let ov = find_view(*output)?;
                check_writable(ov, "Elementwise output")?;
                let op_att = attachments.get(&op_idx).and_then(|a| a.unwrap_wrappers());
                let is_hook = matches!(
                    op_att,
                    Some(crate::tile_graph::TileOpAttachment::Hook { .. })
                );
                let is_zero_masked_rows = matches!(
                    op_att,
                    Some(crate::tile_graph::TileOpAttachment::ZeroMaskedRows)
                );
                if is_zero_masked_rows
                    && let Err(detail) = crate::tile_graph::validate_zero_masked_rows_views(inputs, *output, &schedule.views)
                {
                    return Err(ScheduleContractError::ShapeMismatch {
                        op: "Elementwise",
                        detail: detail.into(),
                    });
                }
                let extra_row_outs: Vec<BufferId> = match op_att {
                    Some(crate::tile_graph::TileOpAttachment::RowProgram { outputs, .. })
                    | Some(crate::tile_graph::TileOpAttachment::RowPersistentReduce { outputs, .. }) => {
                        outputs.iter().map(|&(oid, _)| oid).collect()
                    }
                    Some(crate::tile_graph::TileOpAttachment::RowReduceProgram { outputs, .. }) => {
                        outputs.clone()
                    }
                    _ => Vec::new(),
                };
                let is_ragged_gemm = matches!(
                    op_att,
                    Some(crate::tile_graph::TileOpAttachment::RaggedGroupedGemm { .. })
                );
                let is_row_prog = !extra_row_outs.is_empty() || is_ragged_gemm;
                for (i, &inp) in inputs.iter().enumerate() {
                    let iv = find_view(inp)?;
                    check_readable(&initialized, &consumer_active, iv, "Elementwise input")?;
                    hb.check_read(&consumer_active, iv, role, epoch)?;
                    if is_hook && i == 0 && iv.space == MemorySpace::Tmem {
                        let binding = tmem_view_owner.get(&inp).copied().ok_or_else(|| {
                            ScheduleContractError::TmemLifetimeError {
                                detail: format!(
                                    "Elementwise Hook input({}) has no live TmemAlloc binding",
                                    iv.id
                                ),
                            }
                        })?;
                        plan.tmem_bindings.insert(op_idx, binding);
                    }
                    if !is_row_prog && ((!is_hook && !is_zero_masked_rows) || i == 0) && iv.elements() != ov.elements() {
                        return Err(ScheduleContractError::ShapeMismatch {
                            op: "Elementwise",
                            detail: format!("input({inp}) elements {} != output({output}) elements {}", iv.elements(), ov.elements()),
                        });
                    }
                }
                hb.check_write(ov, role, epoch, None)?;
                consumer_active.remove(output);
                mark_written(*output, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                for oid in extra_row_outs {
                    if oid != *output {
                        let ev = find_view(oid)?;
                        check_writable(ev, "RowProgram output")?;
                        hb.check_write(ev, role, epoch, None)?;
                        consumer_active.remove(&oid);
                        mark_written(oid, masked_depth, zero_trip_depth, &mut initialized, &mut uncond_initialized);
                    }
                }
            }
            _ => {}
        }
    }

    for v in &schedule.views {
        if v.space == MemorySpace::Gmem && v.is_output {
            let written = if v.aliased_input.is_none() && !reduce_add_views.contains(&v.id) {
                uncond_initialized.contains(&v.id)
            } else {
                initialized.contains(&v.id)
            };
            if !written {
                return Err(ScheduleContractError::UnwrittenOutput { view: v.id });
            }
        }
    }
    if physical_layout.is_some()
        || crate::physical_layout::schedule_needs_async_lifetime_check(attachments)
    {
        let default_phys = crate::physical_layout::PhysicalSmemLayout::default();
        let phys = physical_layout.unwrap_or(&default_phys);
        let resolved = crate::physical_layout::verify_and_resolve_physical_smem_layout(
            schedule, attachments, &plan, phys, caps,
        )?;
        if physical_layout.is_some() {
            plan.smem_slab_offsets = resolved.smem_slab_offsets;
            plan.smem_slab_extents = resolved.smem_slab_extents;
            plan.smem_slab_total_bytes = resolved.smem_slab_total_bytes;
            plan.physical_smem_bytes = Some(resolved.physical_smem_bytes);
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
        let max_regs_per_thread = arch.multiprocessor.map_or(255, |mp| {
            let base = mp.thread_registers.clamp(1, 255);
            mp.raises()
                .map(|r| r.highest.max(base).clamp(1, u32::MAX as i64) as u32)
                .unwrap_or(base as u32)
        });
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
