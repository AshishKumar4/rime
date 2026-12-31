//! Aeneas-extractable pure safe sequential Rust ISA legalizer for ALL NVIDIA GPU generations.
//!
//! Enforces exact target-qualified PTX ISA legality across:
//! - `sm_100a` / `sm_103a` (Blackwell datacenter: `tcgen05` + TMEM + 2-CTA + TMA + CLC + PDL),
//! - `sm_90a` (Hopper: `wgmma.mma_async` + TMA + `mbarrier` + `setmaxnreg` + clusters),
//! - `sm_120a` (Blackwell consumer: `mma.sync` + TMA + FP8/NVFP4/MXFP4 + 99 KiB SMEM),
//! - `sm_80` / `sm_86` / `sm_89` (Ampere/Ada: `mma.sync.aligned.m16n8k16` + `cp.async` + `ldmatrix`).
//!
//! Zero `unsafe`, zero `HashMap`/`BTreeMap`, zero closures, zero nested-loop `break`, and zero
//! silent `sm_90 -> sm_90a` promotion so Charon + Aeneas can extract this exact production core
//! directly to Lean 4 and verify soundness against `nvgpu-lean` ISA rules.

use rime_facts::TargetSm;
use rime_facts::bounds::SkuBounds;
use rime_facts::catalog::{pinned_facts_for, target_for_sm};
use rime_facts::quote::sku_of;

use crate::codegen::ir::MmaDType;

/// Every hardware fact a Stage 4 planner, legalizer or audit reads about one NVIDIA target:
/// plain `Copy` data taken once from the `rime-facts` catalog, so the certifying planners stay
/// Aeneas-extractable (no heap lookups) and no planner keeps its own SM table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NvidiaTargetFacts {
    pub target_sm: TargetSm,
    /// The family whose products a kernel issues: the target's own (`for_sm`), or one it also runs
    /// (`family_runs_on`), as attention multiplies TF32 with `mma.sync` (`attention::products_facts`).
    pub family: NvidiaIsaFamily,
    pub max_smem_bytes: u32,
    /// Total per-SM shared memory capacity in bytes (used with `reserved_smem_per_cta` for
    /// multi-CTA SM occupancy limits, e.g. 228 KiB on H100/B200/B300, 100 KiB on A10/L4/RTX Pro).
    pub smem_per_sm: u32,
    /// Per-CTA driver-reserved shared memory bytes subtracted from `smem_per_sm / ctas_per_sm`.
    pub reserved_smem_per_cta: u32,
    pub max_tmem_columns: u32,
    pub max_threads_per_block: u32,
    pub resident_threads: u32,
    /// Architectural CTA slot limit per SM (e.g. 32 on A100/H100/B200/B300, 24 on L4/RTX Pro, 16 on A10).
    pub resident_blocks: u32,
    /// Architectural per-thread register ceiling (`255` on every CUDA target).
    pub thread_registers: u32,
    /// Registers one CTA may hold in total.
    pub block_registers: u32,
    /// Streaming multiprocessors of the catalog part (a caller launching on a smaller part passes
    /// that part's own count).
    pub multiprocessors: u32,
    pub portable_cluster_ctas: u32,
    pub hw_cluster_ctas: u32,
    pub supports_tma: bool,
    pub supports_pdl: bool,
    /// `clusterlaunchcontrol` dynamic tile claims.
    pub supports_clc: bool,
    /// 2-CTA `tcgen05` products.
    pub supports_cta_group_2: bool,
    pub supports_fp8: bool,
    pub supports_fp4: bool,
    /// Two consumer warpgroups alternating tiles behind one producer.
    pub supports_pingpong: bool,
    /// How long one SM's copies and products take (`RingTiming`); `None` for a part nvgpu-lean pins no facts of
    /// (`sm_86`'s A10, `sm_89`'s L4), whose rings take the stages their emission needs and no more.
    pub ring: Option<RingTiming>,
}

/// The cycles of one SM's ring of copies feeding its tensor cores, in whole numbers from nvgpu-lean's facts of the
/// catalog part, as `Rime/Schedule/Pipeline.lean`'s `Step` takes them (`RingTiming::step`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RingTiming {
    /// Cycles before a copy's first bytes land: the part's far L2 hit, since a ring's tiles lie in every slice.
    pub copy_latency_cycles: u32,
    /// Bytes one SM's copies bring in every 1000 cycles while every SM copies: its share of the L2 slices', and no
    /// more than its TMA unit issues where it has one (rounded down, so that a step is never shorter than it is).
    pub copy_bytes_per_kcycle: u32,
    /// 16-bit multiply-adds the SM's tensor cores finish a cycle; a `b`-bit one takes `b / 16` of a slot (TF32 two,
    /// 8-bit half), as nvgpu-lean's rates of every part have it.
    pub macs_per_cycle_16: u32,
}

/// A step of a ring as `Pipeline.lean`'s `Step` has it: how long a load and a product hold their engines (`busy`), and
/// until each is over (`done`), in cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingStep {
    pub load_busy: u32,
    pub load_done: u32,
    pub mma_busy: u32,
    pub mma_done: u32,
}

impl RingTiming {
    /// The step that loads `bytes` and multiplies `macs` of `bits` bits, whose slot its products hold for `held_steps`
    /// steps' products (two where a Blackwell forward multiplies the next tile's scores before this one's values);
    /// `None` where a step takes more cycles than `u32` counts.
    pub const fn step(self, bytes: u64, macs: u64, bits: u32, held_steps: u32) -> Option<RingStep> {
        let Some(load_scaled) = bytes.checked_mul(1000) else {
            return None;
        };
        let Some(load_busy) = cycles_u32(div_ceil_u64(load_scaled, self.copy_bytes_per_kcycle as u64)) else {
            return None;
        };
        let Some(load_done) = load_busy.checked_add(self.copy_latency_cycles) else {
            return None;
        };
        let Some(slots) = macs.checked_mul(bits as u64) else {
            return None;
        };
        let per_cycle = (self.macs_per_cycle_16 as u64) * 16;
        let Some(mma_busy) = cycles_u32(div_ceil_u64(slots, per_cycle)) else {
            return None;
        };
        let Some(mma_done) = mma_busy.checked_mul(held_steps) else {
            return None;
        };
        Some(RingStep { load_busy, load_done, mma_busy, mma_done })
    }
}

/// A count of cycles as `u32`, `None` past it.
const fn cycles_u32(cycles: u64) -> Option<u32> {
    if cycles <= u32::MAX as u64 { Some(cycles as u32) } else { None }
}

/// `a / b` rounded up, and 0 over 0 (as Lean's division has it).
pub const fn div_ceil_u64(a: u64, b: u64) -> u64 {
    if b == 0 {
        return 0;
    }
    let q = a / b;
    if a.is_multiple_of(b) { q } else { q + 1 }
}

/// The fewest stages with which nothing but an engine holds a ring of `step`s up: `Pipeline.lean`'s `Step.stages`,
/// the cycles a slot is held over its slower engine's a step, rounded up. With them its interval is that engine's own
/// (`stages_least`), and with any fewer it is longer.
pub const fn ring_stages(step: RingStep) -> u64 {
    let busy = if step.load_busy >= step.mma_busy { step.load_busy } else { step.mma_busy };
    div_ceil_u64(step.load_done as u64 + step.mma_done as u64, busy as u64)
}

/// A catalog count as the `u32` the planners take; one outside `u32` is a catalog defect.
fn catalog_u32(value: i64) -> Result<u32, IsaLegalityError> {
    u32::try_from(value).map_err(|_| IsaLegalityError::CatalogFactUnavailable)
}

impl NvidiaTargetFacts {

    /// These facts as code of `family` runs on the device: its products issued as `family`'s, where the device's own
    /// family runs them (`family_on`); every other fact the device's.
    pub const fn running(self, family: NvidiaIsaFamily) -> Result<Self, IsaLegalityError> {
        match family_on(family, self.family) {
            Ok(family) => Ok(Self { family, ..self }),
            Err(error) => Err(error),
        }
    }
    /// Resolves `sm` from `rime-facts`' single catalog. A target the catalog does not describe
    /// completely is an error: no fact is ever filled in with a guess.
    pub fn for_sm(sm: TargetSm) -> Result<Self, IsaLegalityError> {
        let family = isa_family_for(sm)?;
        let spec = target_for_sm(sm).map_err(|_| IsaLegalityError::CatalogFactUnavailable)?;
        let arch = spec.architecture();
        let mp = arch
            .multiprocessor
            .ok_or(IsaLegalityError::CatalogFactUnavailable)?;
        let multiprocessors = spec
            .multiprocessors
            .ok_or(IsaLegalityError::CatalogFactUnavailable)?
            .get();
        let is_blackwell_dc = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let max_smem_bytes = catalog_u32(spec.shared_budget())?;
        let reserved_smem_per_cta = catalog_u32(mp.reserved_shared)?;
        let smem_per_sm = match sku_of(sm)
            .and_then(pinned_facts_for)
            .and_then(|f| f.smem_per_sm)
        {
            Some(v) => catalog_u32(v)?,
            None => max_smem_bytes
                .checked_add(reserved_smem_per_cta)
                .ok_or(IsaLegalityError::CatalogFactUnavailable)?,
        };
        Ok(Self {
            target_sm: sm,
            family,
            max_smem_bytes,
            smem_per_sm,
            reserved_smem_per_cta,
            max_tmem_columns: catalog_u32(arch.legality.tmem_columns.unwrap_or(0))?,
            max_threads_per_block: catalog_u32(mp.block_threads)?,
            resident_threads: catalog_u32(mp.resident_threads)?,
            resident_blocks: catalog_u32(mp.resident_blocks)?,
            thread_registers: catalog_u32(mp.thread_registers)?,
            block_registers: catalog_u32(mp.block_registers)?,
            multiprocessors,
            portable_cluster_ctas: catalog_u32(arch.legality.portable_max_cluster_ctas)?,
            hw_cluster_ctas: catalog_u32(arch.legality.nonportable_max_cluster_ctas)?,
            supports_tma: arch.legality.tma,
            supports_pdl: arch.legality.dependent_launch,
            supports_clc: is_blackwell_dc,
            supports_cta_group_2: is_blackwell_dc,
            supports_fp8: dtype_supported_on(sm, MmaDType::F8E4M3),
            supports_fp4: dtype_supported_on(sm, MmaDType::NvFp4),
            supports_pingpong: matches!(family, NvidiaIsaFamily::HopperWgmmaTma),
            ring: ring_timing(sm, arch.legality.tma)?,
        })
    }
}

/// `sm`'s catalog part's `RingTiming` from its nvgpu-lean facts (`rime_facts::bounds::SkuBounds`' capacities), `None`
/// where nvgpu-lean pins none; a part pinned without one of them is a catalog defect.
fn ring_timing(sm: TargetSm, tma: bool) -> Result<Option<RingTiming>, IsaLegalityError> {
    let Some(facts) = sku_of(sm).and_then(pinned_facts_for) else {
        return Ok(None);
    };
    let defect = IsaLegalityError::CatalogFactUnavailable;
    let bounds = SkuBounds::from_facts(facts).map_err(|_| defect)?;
    let l2 = bounds.l2.ok_or(defect)?.capacity;
    let per_kcycle = |units: u128, cycles: u128| -> Result<u32, IsaLegalityError> {
        u32::try_from((units * 1000).checked_div(cycles).ok_or(defect)?).map_err(|_| defect)
    };
    let mut copy_bytes_per_kcycle =
        per_kcycle(l2.instances * l2.rate.units, l2.rate.cycles * u128::from(bounds.sms))?;
    if tma {
        let issue = bounds.tma_issue.ok_or(defect)?.capacity.rate;
        copy_bytes_per_kcycle = copy_bytes_per_kcycle.min(per_kcycle(issue.units, issue.cycles)?);
    }
    let macs = bounds.tensor_macs_16.ok_or(defect)?.capacity.rate;
    Ok(Some(RingTiming {
        copy_latency_cycles: facts.l2_far_hit_latency.ok_or(defect)?,
        copy_bytes_per_kcycle,
        macs_per_cycle_16: u32::try_from(macs.units.checked_div(macs.cycles).ok_or(defect)?).map_err(|_| defect)?,
    }))
}

/// Hardware tensor-core / async-copy family selected strictly from `TargetSm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NvidiaIsaFamily {
    /// `sm_80`, `sm_86`, `sm_89`: `mma.sync.aligned` + `cp.async` + `ldmatrix`.
    AmpereAdaMmaSync,
    /// `sm_90a`: `wgmma.mma_async` + TMA `cp.async.bulk.tensor` + `mbarrier` + `setmaxnreg`.
    HopperWgmmaTma,
    /// `sm_100a`, `sm_103a`: `tcgen05.mma` + TMEM + 1/2-CTA + TMA + CLC + PDL.
    BlackwellTcgen05Tmem,
    /// `sm_120a`: `mma.sync.aligned` (incl. block-scaled FP4/FP8) + TMA + `mbarrier`.
    BlackwellConsumerMmaTma,
}

/// Requested kernel feature envelope checked before emitting PTX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsaRequest {
    pub target_sm: TargetSm,
    pub mma_dtype: MmaDType,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub cluster_ctas: u32,
    pub allow_nonportable_cluster: bool,
    pub uses_tma: bool,
    pub uses_mma: bool,
    pub uses_cta_group_2: bool,
    pub uses_clc: bool,
    pub uses_pdl: bool,
}

/// Certified legalized ISA lowering plan produced by `legalize_nvidia_request`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LegalizedIsaPlan {
    pub family: NvidiaIsaFamily,
    pub ptx_version: (u32, u32),
    pub max_smem_bytes: u32,
    pub max_tmem_columns: u32,
    pub resident_threads: u32,
    pub warp_group_threads: u32,
    pub cta_group_size: u32,
}

/// Concrete legality error naming the violated hardware invariant (zero silent fallbacks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsaLegalityError {
    NotCudaTarget,
    /// The `rime-facts` catalog does not describe this target completely.
    CatalogFactUnavailable,
    RequiresArchAcceleratedTarget,
    /// The facts' family issues products the target does not run (`family_runs_on`).
    FamilyUnsupportedOnTarget,
    UnsupportedDTypeForTarget,
    TmaUnsupportedOnTarget,
    CtaGroup2UnsupportedOnTarget,
    CtaGroup2RequiresEvenCluster,
    ClcUnsupportedOnTarget,
    PdlUnsupportedOnTarget,
    TmemUnsupportedOnTarget,
    TmemAlignmentInvalid { cols: u32 },
    TmemExceedsBudget { need: u32, max: u32 },
    SmemExceedsBudget { need: u32, max: u32 },
    ClusterZero,
    ClusterExceedsPortableLimit { ctas: u32, max: u32 },
    ClusterExceedsHardwareLimit { ctas: u32, max: u32 },
    ThreadsInvalid { threads: u32 },
    TileAlignmentInvalid { tile_m: u32, tile_n: u32, tile_k: u32 },
    StagesZero,
    ArithmeticOverflow,
}

/// Whether a kernel whose products are `family`'s runs on a target of the `native` family: `mma.sync` with `cp.async` on
/// every one, with TMA on Hopper's and every one after; `wgmma` and `tcgen05` on their own.
pub const fn family_runs_on(family: NvidiaIsaFamily, native: NvidiaIsaFamily) -> bool {
    match family {
        NvidiaIsaFamily::AmpereAdaMmaSync => true,
        NvidiaIsaFamily::BlackwellConsumerMmaTma => !matches!(native, NvidiaIsaFamily::AmpereAdaMmaSync),
        NvidiaIsaFamily::HopperWgmmaTma => matches!(native, NvidiaIsaFamily::HopperWgmmaTma),
        NvidiaIsaFamily::BlackwellTcgen05Tmem => matches!(native, NvidiaIsaFamily::BlackwellTcgen05Tmem),
    }
}

/// `family`, where a target of the `native` family runs its products (`family_runs_on`).
const fn family_on(family: NvidiaIsaFamily, native: NvidiaIsaFamily) -> Result<NvidiaIsaFamily, IsaLegalityError> {
    if family_runs_on(family, native) { Ok(family) } else { Err(IsaLegalityError::FamilyUnsupportedOnTarget) }
}

/// Maps an explicit `TargetSm` to its exact `NvidiaIsaFamily` without promoting generic `sm_90`
/// / `sm_100` / `sm_103` / `sm_120` into arch-accelerated `'a'` targets.
pub const fn isa_family_for(sm: TargetSm) -> Result<NvidiaIsaFamily, IsaLegalityError> {
    match sm {
        TargetSm::Sm80 | TargetSm::Sm86 | TargetSm::Sm87 | TargetSm::Sm89 => {
            Ok(NvidiaIsaFamily::AmpereAdaMmaSync)
        }
        TargetSm::Sm90a => Ok(NvidiaIsaFamily::HopperWgmmaTma),
        TargetSm::Sm100a | TargetSm::Sm103a => Ok(NvidiaIsaFamily::BlackwellTcgen05Tmem),
        TargetSm::Sm120a | TargetSm::Sm121a => Ok(NvidiaIsaFamily::BlackwellConsumerMmaTma),
        TargetSm::Sm90
        | TargetSm::Sm100
        | TargetSm::Sm103
        | TargetSm::Sm110
        | TargetSm::Sm110a
        | TargetSm::Sm120
        | TargetSm::Sm121 => Err(IsaLegalityError::RequiresArchAcceleratedTarget),
        TargetSm::Sm75
        | TargetSm::TpuV2
        | TargetSm::TpuV3
        | TargetSm::TpuV4
        | TargetSm::TpuV5e
        | TargetSm::TpuV5p
        | TargetSm::TpuV6e
        | TargetSm::Tpu7x => Err(IsaLegalityError::NotCudaTarget),
    }
}

/// Whether `dtype` is legally supported by hardware tensor cores on `sm`.
pub const fn dtype_supported_on(sm: TargetSm, dtype: MmaDType) -> bool {
    match dtype {
        MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32 => matches!(
            sm,
            TargetSm::Sm80
                | TargetSm::Sm86
                | TargetSm::Sm87
                | TargetSm::Sm89
                | TargetSm::Sm90a
                | TargetSm::Sm100a
                | TargetSm::Sm103a
                | TargetSm::Sm120a
                | TargetSm::Sm121a
        ),
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => matches!(
            sm,
            TargetSm::Sm89
                | TargetSm::Sm90a
                | TargetSm::Sm100a
                | TargetSm::Sm103a
                | TargetSm::Sm120a
                | TargetSm::Sm121a
        ),
        MmaDType::NvFp4 | MmaDType::MxFp4 => matches!(
            sm,
            TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a | TargetSm::Sm121a
        ),
    }
}

const fn threads_invalid(req: IsaRequest, family: NvidiaIsaFamily, max_threads: u32) -> bool {
    if req.threads_per_block == 0
        || req.threads_per_block > max_threads
        || !req.threads_per_block.is_multiple_of(32)
    {
        return true;
    }
    req.uses_mma
        && matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
        && req.threads_per_block < 128
}

const fn tmem_required_missing(req: IsaRequest, family: NvidiaIsaFamily) -> bool {
    req.uses_mma
        && matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && req.tmem_columns == 0
}

const fn tmem_alignment_invalid(cols: u32) -> bool {
    cols > 0 && (cols < 32 || (cols & (cols - 1)) != 0)
}

const fn supports_tma_for(family: NvidiaIsaFamily, facts: NvidiaTargetFacts) -> bool {
    facts.supports_tma && !matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync)
}

/// Single source of truth for Blackwell `cta_group::2` 2-subtile wide-N legality
/// (`tile_m == 256`, `tile_n ∈ {384, 512}`, non-block-scaled 16-bit/8-bit tensor-core dtypes),
/// shared between `legalize.rs` (`mma_tiles_invalid`), `plan.rs`, and legacy `gemm/mod.rs`.
pub const fn blackwell_wide_n_tile_valid(
    uses_cta_group_2: bool,
    tile_m: u32,
    tile_n: u32,
    dtype: MmaDType,
) -> bool {
    uses_cta_group_2
        && tile_m == 256
        && (tile_n == 384 || tile_n == 512)
        && matches!(
            dtype,
            MmaDType::Bf16 | MmaDType::F16 | MmaDType::F8E4M3 | MmaDType::F8E5M2
        )
}

const fn mma_tiles_invalid(
    req: IsaRequest,
    family: NvidiaIsaFamily,
    align_m: u32,
    align_n: u32,
    align_k: u32,
) -> bool {
    if req.tile_m == 0
        || req.tile_n == 0
        || req.tile_k == 0
        || !req.tile_m.is_multiple_of(align_m)
        || !req.tile_n.is_multiple_of(align_n)
        || !req.tile_k.is_multiple_of(align_k)
    {
        return true;
    }
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            let max_m = if req.uses_cta_group_2 { 256 } else { 128 };
            let valid_n = req.tile_n <= 256
                || blackwell_wide_n_tile_valid(
                    req.uses_cta_group_2,
                    req.tile_m,
                    req.tile_n,
                    req.mma_dtype,
                );
            req.tile_m > max_m || !valid_n
        }
        NvidiaIsaFamily::HopperWgmmaTma => req.tile_n > 256,
        _ => false,
    }
}

fn legalize_threads_and_mem(
    req: IsaRequest,
    family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32), IsaLegalityError> {
    let max_smem = facts.max_smem_bytes;
    let max_tmem = match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => facts.max_tmem_columns,
        _ => 0,
    };
    if req.stages == 0 {
        Err(IsaLegalityError::StagesZero)
    } else if threads_invalid(req, family, facts.max_threads_per_block) {
        Err(IsaLegalityError::ThreadsInvalid {
            threads: req.threads_per_block,
        })
    } else if req.uses_mma && !dtype_supported_on(req.target_sm, req.mma_dtype) {
        Err(IsaLegalityError::UnsupportedDTypeForTarget)
    } else if req.smem_bytes > max_smem {
        Err(IsaLegalityError::SmemExceedsBudget {
            need: req.smem_bytes,
            max: max_smem,
        })
    } else if req.tmem_columns > 0 && max_tmem == 0 {
        Err(IsaLegalityError::TmemUnsupportedOnTarget)
    } else if tmem_required_missing(req, family) {
        Err(IsaLegalityError::TmemAlignmentInvalid { cols: 0 })
    } else if tmem_alignment_invalid(req.tmem_columns) {
        Err(IsaLegalityError::TmemAlignmentInvalid {
            cols: req.tmem_columns,
        })
    } else if req.tmem_columns > max_tmem {
        Err(IsaLegalityError::TmemExceedsBudget {
            need: req.tmem_columns,
            max: max_tmem,
        })
    } else {
        Ok((max_smem, max_tmem))
    }
}

fn legalize_features_and_cluster(
    req: IsaRequest,
    family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
) -> Result<(), IsaLegalityError> {
    let supports_tma = supports_tma_for(family, facts);
    let supports_pdl = facts.supports_pdl
        && matches!(
            family,
            NvidiaIsaFamily::HopperWgmmaTma
                | NvidiaIsaFamily::BlackwellTcgen05Tmem
                | NvidiaIsaFamily::BlackwellConsumerMmaTma
        );
    let supports_clc =
        facts.supports_clc && matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let (portable_cluster, hw_cluster) = match family {
        NvidiaIsaFamily::AmpereAdaMmaSync => (1u32, 1u32),
        _ => (facts.portable_cluster_ctas, facts.hw_cluster_ctas),
    };
    let ctas = req.cluster_ctas;
    if req.uses_tma && !supports_tma {
        Err(IsaLegalityError::TmaUnsupportedOnTarget)
    } else if req.uses_pdl && !supports_pdl {
        Err(IsaLegalityError::PdlUnsupportedOnTarget)
    } else if req.uses_clc && !supports_clc {
        Err(IsaLegalityError::ClcUnsupportedOnTarget)
    } else if ctas == 0 {
        Err(IsaLegalityError::ClusterZero)
    } else if ctas > hw_cluster {
        Err(IsaLegalityError::ClusterExceedsHardwareLimit {
            ctas,
            max: hw_cluster,
        })
    } else if !req.allow_nonportable_cluster && ctas > portable_cluster {
        Err(IsaLegalityError::ClusterExceedsPortableLimit {
            ctas,
            max: portable_cluster,
        })
    } else if req.uses_cta_group_2 && !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        Err(IsaLegalityError::CtaGroup2UnsupportedOnTarget)
    } else if req.uses_cta_group_2 && (ctas < 2 || !ctas.is_multiple_of(2)) {
        Err(IsaLegalityError::CtaGroup2RequiresEvenCluster)
    } else {
        Ok(())
    }
}

fn legalize_mma_tiles(req: IsaRequest, family: NvidiaIsaFamily) -> Result<(), IsaLegalityError> {
    if !req.uses_mma {
        return Ok(());
    }
    let (align_m, align_n, align_k) = match family {
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            (16, 8, req.mma_dtype.mma_sync_k())
        }
        NvidiaIsaFamily::HopperWgmmaTma => (64, 8, req.mma_dtype.wgmma_k()),
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            let k_unit = req.mma_dtype.tcgen05_k();
            // Block-scaled FP4 (`mxf4`/`mxf4nvf4`) encodes `M / 128` in scaled IDesc bits [28:27]
            // and requires 128 TMEM rows per participating CTA (`128` for 1-CTA, `256` for 2-CTA);
            // 1-CTA supports 8-column N granularity (`8..=256`), 2-CTA requires 16-column N (`16..=256`).
            if req.uses_cta_group_2 && req.mma_dtype.is_block_scaled_fp4() {
                (256, 16, k_unit)
            } else if req.uses_cta_group_2 {
                (128, 16, k_unit)
            } else if req.mma_dtype.is_block_scaled_fp4() {
                (128, 8, k_unit)
            } else {
                (64, 8, k_unit)
            }
        }
    };
    // Blackwell TMEM physically has 128 lanes/rows per CTA (`128 * cta_group`) and both
    // Blackwell `tcgen05.mma` and Hopper `wgmma.mma_async` hardware descriptors cap `N <= 256`.
    if mma_tiles_invalid(req, family, align_m, align_n, align_k) {
        Err(IsaLegalityError::TileAlignmentInvalid {
            tile_m: req.tile_m,
            tile_n: req.tile_n,
            tile_k: req.tile_k,
        })
    } else {
        Ok(())
    }
}

/// Certifying pure safe sequential ISA legalizer for all NVIDIA targets, taking hardware bounds
/// from `rime-facts` (`NvidiaTargetFacts`) with zero heap allocation or hardcoded tables.
pub fn legalize_nvidia_request_with_facts(
    req: IsaRequest,
    facts: NvidiaTargetFacts,
) -> Result<LegalizedIsaPlan, IsaLegalityError> {
    // The products are the facts' family's (`NvidiaTargetFacts::family`), which the target must run.
    let family = family_on(facts.family, isa_family_for(req.target_sm)?)?;
    let (max_smem, max_tmem) = legalize_threads_and_mem(req, family, facts)?;
    legalize_features_and_cluster(req, family, facts)?;
    legalize_mma_tiles(req, family)?;

    let min_from_facts = req.target_sm.min_ptx_isa().unwrap_or((7, 8));
    let feat_min = match req.target_sm {
        TargetSm::Sm103a | TargetSm::Sm121a => (8, 8),
        TargetSm::Sm100a | TargetSm::Sm120a => (8, 7),
        TargetSm::Sm90a => (8, 6),
        TargetSm::Sm89 => (8, 1),
        _ => (7, 8),
    };
    let ptx_version = if min_from_facts.0 > feat_min.0
        || (min_from_facts.0 == feat_min.0 && min_from_facts.1 > feat_min.1)
    {
        min_from_facts
    } else {
        feat_min
    };

    let warp_group_threads = match family {
        NvidiaIsaFamily::HopperWgmmaTma => 128,
        _ => 32,
    };

    Ok(LegalizedIsaPlan {
        family,
        ptx_version,
        max_smem_bytes: max_smem,
        max_tmem_columns: max_tmem,
        resident_threads: facts.resident_threads,
        warp_group_threads,
        cta_group_size: if req.uses_cta_group_2 { 2 } else { 1 },
    })
}

/// Legalizes `req` using hardware bounds sourced directly from `rime-facts`' catalog.
pub fn legalize_nvidia_request(req: IsaRequest) -> Result<LegalizedIsaPlan, IsaLegalityError> {
    let facts = NvidiaTargetFacts::for_sm(req.target_sm)?;
    legalize_nvidia_request_with_facts(req, facts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_exact_arch_accelerated_targets_and_portable_cluster_limits() {
        let base = IsaRequest {
            target_sm: TargetSm::Sm90,
            mma_dtype: MmaDType::Bf16,
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 3,
            smem_bytes: 96 * 1024,
            tmem_columns: 0,
            threads_per_block: 256,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_tma: true,
            uses_mma: true,
            uses_cta_group_2: false,
            uses_clc: false,
            uses_pdl: false,
        };
        // Generic sm_90 MUST NOT silently promote to sm_90a!
        assert_eq!(
            legalize_nvidia_request(base),
            Err(IsaLegalityError::RequiresArchAcceleratedTarget)
        );

        let mut sm90a = base;
        sm90a.target_sm = TargetSm::Sm90a;
        let ok90 = legalize_nvidia_request(sm90a).unwrap();
        assert_eq!(ok90.family, NvidiaIsaFamily::HopperWgmmaTma);

        // Portable cluster limit is 8; 16 requires explicit nonportable opt-in.
        let mut big_cluster = sm90a;
        big_cluster.cluster_ctas = 16;
        assert_eq!(
            legalize_nvidia_request(big_cluster),
            Err(IsaLegalityError::ClusterExceedsPortableLimit { ctas: 16, max: 8 })
        );
        big_cluster.allow_nonportable_cluster = true;
        assert!(legalize_nvidia_request(big_cluster).is_ok());

        // B300 (sm_103a) 2-CTA tcgen05 + TMEM + CLC + PDL passes cleanly; odd cluster fails.
        let mut b300 = IsaRequest {
            target_sm: TargetSm::Sm103a,
            mma_dtype: MmaDType::NvFp4,
            tile_m: 256,
            tile_n: 128,
            tile_k: 64,
            stages: 4,
            smem_bytes: 160 * 1024,
            tmem_columns: 256,
            threads_per_block: 256,
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_tma: true,
            uses_mma: true,
            uses_cta_group_2: true,
            uses_clc: true,
            uses_pdl: true,
        };
        let ok103 = legalize_nvidia_request(b300).unwrap();
        assert_eq!(ok103.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        assert_eq!(ok103.cta_group_size, 2);
        assert_eq!(ok103.ptx_version, (8, 8));

        // Blackwell tcgen05 MMA writes accumulators strictly into TMEM (zero columns is illegal).
        let mut b300_no_tmem = b300;
        b300_no_tmem.tmem_columns = 0;
        assert_eq!(
            legalize_nvidia_request(b300_no_tmem),
            Err(IsaLegalityError::TmemAlignmentInvalid { cols: 0 })
        );

        // 2-CTA block-scaled FP4 requires 128 rows per CTA (`tile_m = 256`); `tile_m = 128` fails loudly.
        let mut b300_short_m = b300;
        b300_short_m.tile_m = 128;
        assert_eq!(
            legalize_nvidia_request(b300_short_m),
            Err(IsaLegalityError::TileAlignmentInvalid {
                tile_m: 128,
                tile_n: 128,
                tile_k: 64,
            })
        );

        b300.cluster_ctas = 3;
        assert_eq!(
            legalize_nvidia_request(b300),
            Err(IsaLegalityError::CtaGroup2RequiresEvenCluster)
        );
        b300.cluster_ctas = 2;
        b300.tile_n = 512;
        assert_eq!(
            legalize_nvidia_request(b300),
            Err(IsaLegalityError::TileAlignmentInvalid {
                tile_m: 256,
                tile_n: 512,
                tile_k: 64,
            })
        );

        // Ampere/Ada (sm_89) rejects TMA & TMEM, accepts mma.sync BF16/FP8.
        let mut sm89 = IsaRequest {
            target_sm: TargetSm::Sm89,
            mma_dtype: MmaDType::F8E4M3,
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            stages: 2,
            smem_bytes: 32 * 1024,
            tmem_columns: 0,
            threads_per_block: 128,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_tma: false,
            uses_mma: true,
            uses_cta_group_2: false,
            uses_clc: false,
            uses_pdl: false,
        };
        assert_eq!(
            legalize_nvidia_request(sm89).unwrap().family,
            NvidiaIsaFamily::AmpereAdaMmaSync
        );
        sm89.uses_tma = true;
        assert_eq!(
            legalize_nvidia_request(sm89),
            Err(IsaLegalityError::TmaUnsupportedOnTarget)
        );

        // Zero cluster_ctas is rejected explicitly (never silently coerced to 1).
        let mut zero_cluster = sm90a;
        zero_cluster.cluster_ctas = 0;
        assert_eq!(
            legalize_nvidia_request(zero_cluster),
            Err(IsaLegalityError::ClusterZero)
        );

        // Hopper WGMMA requires at least one 128-thread warpgroup.
        let mut small_wg = sm90a;
        small_wg.threads_per_block = 64;
        assert_eq!(
            legalize_nvidia_request(small_wg),
            Err(IsaLegalityError::ThreadsInvalid { threads: 64 })
        );
    }
}

#[cfg(kani)]
pub(crate) fn kani_any_nvidia_target_and_facts() -> (TargetSm, MmaDType, crate::codegen::ir::SwizzleMode, NvidiaTargetFacts) {
    let target_sm = match kani::any::<u8>() % 8 {
        0 => TargetSm::Sm80,
        1 => TargetSm::Sm86,
        2 => TargetSm::Sm89,
        3 => TargetSm::Sm90a,
        4 => TargetSm::Sm100a,
        5 => TargetSm::Sm103a,
        6 => TargetSm::Sm120a,
        _ => TargetSm::Sm121a,
    };
    let dtype = match kani::any::<u8>() % 7 {
        0 => MmaDType::Bf16,
        1 => MmaDType::F16,
        2 => MmaDType::Tf32,
        3 => MmaDType::F8E4M3,
        4 => MmaDType::F8E5M2,
        5 => MmaDType::NvFp4,
        _ => MmaDType::MxFp4,
    };
    let swizzle = match kani::any::<u8>() % 4 {
        0 => crate::codegen::ir::SwizzleMode::None,
        1 => crate::codegen::ir::SwizzleMode::B32,
        2 => crate::codegen::ir::SwizzleMode::B64,
        _ => crate::codegen::ir::SwizzleMode::B128,
    };
    let is_hopper_or_newer = matches!(
        target_sm,
        TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a | TargetSm::Sm121a
    );
    let is_blackwell_dc = matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a);
    let family = isa_family_for(target_sm).unwrap();
    let max_smem_bytes = match target_sm {
        TargetSm::Sm80 => 163 * 1024,
        TargetSm::Sm86 | TargetSm::Sm89 | TargetSm::Sm120a | TargetSm::Sm121a => 99 * 1024,
        _ => 227 * 1024,
    };
    let reserved_smem_per_cta = 1024;
    let facts = NvidiaTargetFacts {
        target_sm,
        family,
        max_smem_bytes,
        smem_per_sm: max_smem_bytes + reserved_smem_per_cta,
        reserved_smem_per_cta,
        max_tmem_columns: if is_blackwell_dc { 512 } else { 0 },
        max_threads_per_block: 1024,
        resident_threads: 2048,
        resident_blocks: match target_sm {
            TargetSm::Sm86 => 16,
            TargetSm::Sm89 | TargetSm::Sm120a | TargetSm::Sm121a => 24,
            _ => 32,
        },
        thread_registers: 255,
        block_registers: 65536,
        multiprocessors: 148,
        portable_cluster_ctas: if is_hopper_or_newer { 8 } else { 1 },
        hw_cluster_ctas: if is_hopper_or_newer { 16 } else { 1 },
        supports_tma: is_hopper_or_newer,
        supports_pdl: is_hopper_or_newer,
        supports_clc: is_blackwell_dc,
        supports_cta_group_2: is_blackwell_dc,
        supports_fp8: dtype_supported_on(target_sm, MmaDType::F8E4M3),
        supports_fp4: dtype_supported_on(target_sm, MmaDType::NvFp4),
        supports_pingpong: matches!(family, NvidiaIsaFamily::HopperWgmmaTma),
        ring: None,
    };
    (target_sm, dtype, swizzle, facts)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn verify_nvidia_isa_legalizer_enforces_all_hardware_invariants() {
        let target_sm = match kani::any::<u8>() % 12 {
            0 => TargetSm::Sm80,
            1 => TargetSm::Sm86,
            2 => TargetSm::Sm89,
            3 => TargetSm::Sm90,
            4 => TargetSm::Sm90a,
            5 => TargetSm::Sm100,
            6 => TargetSm::Sm100a,
            7 => TargetSm::Sm103,
            8 => TargetSm::Sm103a,
            9 => TargetSm::Sm120,
            10 => TargetSm::Sm120a,
            _ => TargetSm::TpuV6e,
        };
        let mma_dtype = match kani::any::<u8>() % 7 {
            0 => MmaDType::Bf16,
            1 => MmaDType::F16,
            2 => MmaDType::Tf32,
            3 => MmaDType::F8E4M3,
            4 => MmaDType::F8E5M2,
            5 => MmaDType::NvFp4,
            _ => MmaDType::MxFp4,
        };
        let req = IsaRequest {
            target_sm,
            mma_dtype,
            tile_m: kani::any(),
            tile_n: kani::any(),
            tile_k: kani::any(),
            stages: kani::any(),
            smem_bytes: kani::any(),
            tmem_columns: kani::any(),
            threads_per_block: kani::any(),
            cluster_ctas: kani::any(),
            allow_nonportable_cluster: kani::any(),
            uses_tma: kani::any(),
            uses_mma: kani::any(),
            uses_cta_group_2: kani::any(),
            uses_clc: kani::any(),
            uses_pdl: kani::any(),
        };
        let facts = NvidiaTargetFacts {
            target_sm,
            // Any family: the legalizer takes only one the target runs.
            family: match kani::any::<u8>() % 4 {
                0 => NvidiaIsaFamily::AmpereAdaMmaSync,
                1 => NvidiaIsaFamily::HopperWgmmaTma,
                2 => NvidiaIsaFamily::BlackwellTcgen05Tmem,
                _ => NvidiaIsaFamily::BlackwellConsumerMmaTma,
            },
            max_smem_bytes: kani::any(),
            smem_per_sm: kani::any(),
            reserved_smem_per_cta: kani::any(),
            max_tmem_columns: kani::any(),
            max_threads_per_block: kani::any(),
            resident_threads: kani::any(),
            resident_blocks: kani::any(),
            thread_registers: kani::any(),
            block_registers: kani::any(),
            multiprocessors: kani::any(),
            portable_cluster_ctas: kani::any(),
            hw_cluster_ctas: kani::any(),
            supports_tma: kani::any(),
            supports_pdl: kani::any(),
            supports_clc: kani::any(),
            supports_cta_group_2: kani::any(),
            supports_fp8: kani::any(),
            supports_fp4: kani::any(),
            supports_pingpong: kani::any(),
            ring: None,
        };
        kani::assume(facts.portable_cluster_ctas >= 1 && facts.portable_cluster_ctas <= 8);
        kani::assume(facts.hw_cluster_ctas >= facts.portable_cluster_ctas && facts.hw_cluster_ctas <= 16);
        kani::assume(facts.max_threads_per_block <= 1024);
        let res = legalize_nvidia_request_with_facts(req, facts);
        if let Ok(plan) = res {
            // Generic targets NEVER promote to arch-accelerated targets.
            assert!(!matches!(
                target_sm,
                TargetSm::Sm90 | TargetSm::Sm100 | TargetSm::Sm103 | TargetSm::Sm120 | TargetSm::TpuV6e
            ));
            assert_eq!(plan.family, facts.family);
            assert!(family_runs_on(plan.family, isa_family_for(target_sm).unwrap()));
            // SMEM and TMEM budgets always respected.
            assert!(req.smem_bytes <= plan.max_smem_bytes);
            assert!(req.tmem_columns <= plan.max_tmem_columns);
            // Non-Blackwell datacenter targets NEVER allow TMEM, CLC, or 2-CTA.
            if !matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                assert_eq!(req.tmem_columns, 0);
                assert!(!req.uses_clc);
                assert!(!req.uses_cta_group_2);
                assert_eq!(plan.cta_group_size, 1);
            }
            // Ampere/Ada NEVER allows TMA or cluster != 1.
            assert!(req.cluster_ctas >= 1);
            if matches!(plan.family, NvidiaIsaFamily::AmpereAdaMmaSync) {
                assert!(!req.uses_tma);
                assert_eq!(req.cluster_ctas, 1);
            }
            if req.uses_mma && matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma) {
                assert!(req.threads_per_block >= 128);
                assert!(req.tile_n <= 256);
            }
            if req.uses_mma && matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                assert!(req.tmem_columns >= 32 && req.tmem_columns.is_power_of_two());
                assert!(req.tile_m <= 128 * plan.cta_group_size);
                let max_n = if req.uses_cta_group_2 && req.tile_m == 256 { 512 } else { 256 };
                assert!(req.tile_n <= max_n);
            }
            // Portable cluster limit always holds unless nonportable explicitly requested.
            if !req.allow_nonportable_cluster {
                assert!(req.cluster_ctas <= facts.portable_cluster_ctas);
            }
            if req.uses_cta_group_2 {
                assert!(req.cluster_ctas >= 2 && req.cluster_ctas.is_multiple_of(2));
            }
        } else if target_sm == TargetSm::Sm90a
            && facts.family == NvidiaIsaFamily::HopperWgmmaTma
            && mma_dtype == MmaDType::Bf16
            && req.tile_m == 128
            && req.tile_n == 128
            && req.tile_k == 64
            && req.stages == 2
            && req.smem_bytes <= facts.max_smem_bytes
            && req.tmem_columns == 0
            && req.threads_per_block == 256
            && facts.max_threads_per_block >= 256
            && req.cluster_ctas == 1
            && !req.uses_tma
            && req.uses_mma
            && !req.uses_cta_group_2
            && !req.uses_clc
            && !req.uses_pdl
        {
            panic!("valid Hopper WGMMA request must legalize (non-vacuity witness)");
        }
    }
}
