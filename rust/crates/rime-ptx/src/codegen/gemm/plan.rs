//! Pure safe hardware-derived GEMM & MoE grouped-GEMM planner (`#![forbid(unsafe_code)]`).
//!
//! Zero `String`, zero `Vec`, zero floats, zero panics: every tile, stage count, SMEM budget,
//! Blackwell TMEM double-buffering turn count, Hopper cooperative/ping-pong warpgroup schedule,
//! 2-CTA cluster multicast rule, planar-snake L2 swizzle band, and `tgmm` split-K count is derived
//! mechanically from `GemmHardwareFacts` (`rime-facts`) and proved unbounded in Lean 4
//! (`Rime/Ptx/Gemm.lean`).

use rime_facts::TargetSm;
use rime_facts::catalog::target_by_generation;

use crate::codegen::ir::{MmaDType, SwizzleMode, checked_align_up};
use crate::codegen::legalize::{
    IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts, dtype_supported_on, isa_family_for,
};

/// Maximum ring stages auto-derived by the GEMM planner.
pub const GEMM_MAX_STAGES: u32 = 6;
/// Maximum planar-snake L2 band width (`grid_block_n`).
pub const GEMM_MAX_BAND: u32 = 16;
/// Maximum split-K slices auto-derived for weight-gradient `tgmm`.
pub const GEMM_MAX_SPLITS: u32 = 8;

/// GEMM execution family: dense `A @ B^T`, ragged grouped `gmm`, or grouped weight gradient `tgmm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmKernelKind {
    Dense,
    GroupedGmm,
    GroupedTgmm,
}

/// Token-gather routing mode controlling cluster multicast and L2 band policies.
///
/// - `GatheredRows`: each CTA's rows are gathered via an index table -> disables 2-CTA cluster
///   multicast (avoiding wasted lockstep when A blocks cannot be shared).
/// - `GatheredSteps`: `tgmm` contraction rows are gathered -> keeps cluster multicast (cotangent
///   shared across peers) and sets `grid_block_n = 1` (walk each column tile down all rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmGatherMode {
    None,
    GatheredRows,
    GatheredSteps,
}

/// GEMM output storage format (including fused post-GEMM quantizing epilogues).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmOutputDType {
    F32,
    Bf16,
    F16,
    F8E4M3,
    MxFp8,
    NvFp4,
}

impl GemmOutputDType {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F8E4M3 => "f8e4m3",
            Self::MxFp8 => "mxfp8",
            Self::NvFp4 => "nvfp4",
        }
    }

    pub const fn is_block_quant(self) -> bool {
        matches!(self, Self::MxFp8 | Self::NvFp4)
    }

    pub const fn element_bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::F8E4M3 | Self::MxFp8 | Self::NvFp4 => 1,
        }
    }
}

/// Fused elementwise / activation epilogue applied to FP32 accumulators before store/quantize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmEpilogue {
    Plain,
    Bias,
    ResidualAdd,
    BiasResidualAdd,
    Silu,
    Gelu,
    ReluSq,
    /// Fused `silu(gate) * up` over adjacent column halves `[M, 2N] -> [M, N]`.
    SwigluPacked,
}

impl GemmEpilogue {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Bias => "bias",
            Self::ResidualAdd => "res",
            Self::BiasResidualAdd => "bias_res",
            Self::Silu => "silu",
            Self::Gelu => "gelu",
            Self::ReluSq => "relusq",
            Self::SwigluPacked => "swiglu",
        }
    }

    pub const fn has_bias(self) -> bool {
        matches!(self, Self::Bias | Self::BiasResidualAdd)
    }

    pub const fn has_residual(self) -> bool {
        matches!(self, Self::ResidualAdd | Self::BiasResidualAdd)
    }
}

/// Input quantization / scaling protocol for the GEMM mainloop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmScaleMode {
    None,
    /// Blockwise FP8 (`1×128` row scales × `1×128` or `128×128` col scales) promoted per K=128 step.
    StepScales1x128,
    /// OCP MXFP8 (`1×32` E8M0 block scales loaded per stage).
    BlockScaledMxFp8,
    /// Blackwell NVFP4 (`1×16` E4M3 block scales loaded into TMEM / MMA scale operands).
    BlockScaledNvFp4,
}

impl GemmScaleMode {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::None => "unscaled",
            Self::StepScales1x128 => "step128",
            Self::BlockScaledMxFp8 => "mxfp8",
            Self::BlockScaledNvFp4 => "nvfp4",
        }
    }
}

/// Rejections returned by the certifying GEMM hardware planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmPlanError {
    InvalidDimensions,
    ZeroGroups,
    UnsupportedDTypeOnTarget,
    PdlUnsupportedOnTarget,
    ClcUnsupportedOnTarget,
    Fp8OutputUnsupportedOnTarget,
    Fp4OutputUnsupportedOnTarget,
    SwigluRequiresEvenN,
    SwigluIncompatibleWithAccumulateOrTgmm,
    BlockQuantOutputAlignment,
    AccumulateIncompatibleWithQuantOutput,
    StepScalesRequiresFp8K128,
    BlockScaledRequiresMatchingDTypeAndTarget,
    TmemBudgetExceeded,
    SmemBudgetExceeded,
    TileUnsupportedOnFamily,
    Legalize(IsaLegalityError),
}

/// Pure hardware capability record for GEMM planning (derived from `rime_facts::TargetSm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmHardwareFacts {
    pub target_sm: TargetSm,
    pub family: NvidiaIsaFamily,
    pub max_smem_bytes: u32,
    pub max_tmem_columns: u32,
    pub max_threads_per_block: u32,
    pub multiprocessors: u32,
    pub supports_tma: bool,
    pub supports_pdl: bool,
    pub supports_clc: bool,
    pub supports_cta_group_2: bool,
    pub supports_fp8: bool,
    pub supports_fp4: bool,
    pub supports_pingpong: bool,
}

impl GemmHardwareFacts {
    /// Derives exact GEMM planning facts from `rime_facts::TargetSm`.
    pub fn for_sm(sm: TargetSm) -> Result<Self, IsaLegalityError> {
        let family = isa_family_for(sm)?;
        let gen_name = match sm {
            TargetSm::Sm80 => "sm80",
            TargetSm::Sm86 | TargetSm::Sm87 => "sm86",
            TargetSm::Sm89 => "sm89",
            TargetSm::Sm90a => "sm90",
            TargetSm::Sm100a => "sm100",
            TargetSm::Sm103a => "sm103",
            TargetSm::Sm120a | TargetSm::Sm121a => "sm120",
            _ => return Err(IsaLegalityError::NotCudaTarget),
        };
        let spec = target_by_generation(gen_name).map_err(|_| IsaLegalityError::NotCudaTarget)?;
        let nf = NvidiaTargetFacts::from_target_spec(&spec);
        let multiprocessors = spec.multiprocessors.map_or(108, |n| n.get()).clamp(1, 4096);
        let is_blackwell_dc = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
        Ok(Self {
            target_sm: sm,
            family,
            max_smem_bytes: nf.max_smem_bytes,
            max_tmem_columns: nf.max_tmem_columns,
            max_threads_per_block: nf.max_threads_per_block,
            multiprocessors,
            supports_tma: nf.supports_tma,
            supports_pdl: nf.supports_pdl,
            supports_clc: nf.supports_clc && is_blackwell_dc,
            supports_cta_group_2: is_blackwell_dc,
            supports_fp8: dtype_supported_on(sm, MmaDType::F8E4M3),
            supports_fp4: dtype_supported_on(sm, MmaDType::NvFp4),
            supports_pingpong: is_hopper,
        })
    }
}

/// Complete Stage 4 GEMM / MoE grouped-GEMM planning request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmPlanRequest {
    pub kind: GemmKernelKind,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    pub epilogue: GemmEpilogue,
    pub scale_mode: GemmScaleMode,
    pub gather_mode: GemmGatherMode,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub groups: u32,
    pub accumulate: bool,
    pub tiled_scales: bool,
    pub persistent: bool,
    pub uses_pdl: bool,
    pub uses_clc: bool,
    pub accurate: bool,
    /// Optional explicit tile overrides (`0` = hardware-derived).
    pub requested_tile_m: u32,
    pub requested_tile_n: u32,
    pub requested_tile_k: u32,
    pub requested_stages: u32,
}

/// Certified hardware launch plan for dense or grouped Stage 4 GEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmLaunchPlan {
    pub family: NvidiaIsaFamily,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub cluster_ctas: u32,
    pub uses_cta_group_2: bool,
    pub warpgroups: u32,
    pub threads_per_block: u32,
    pub stage_stride_bytes: u32,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub tmem_turns: u32,
    pub grid_block_n: u32,
    pub pingpong: bool,
    pub persistent: bool,
    pub uses_clc: bool,
    pub uses_tma: bool,
    pub splits: u32,
    pub swizzle: SwizzleMode,
    pub active_ctas: u32,
}

/// Rounds `cols` (`1..=512`) up to the smallest valid Blackwell TMEM allocation power of two
/// (`32`, `64`, `128`, `256`, or `512`).
pub fn next_tmem_pow2(cols: u32) -> Result<u32, GemmPlanError> {
    if cols == 0 || cols > 512 {
        return Err(GemmPlanError::TmemBudgetExceeded);
    }
    if cols <= 32 {
        Ok(32)
    } else if cols <= 64 {
        Ok(64)
    } else if cols <= 128 {
        Ok(128)
    } else if cols <= 256 {
        Ok(256)
    } else {
        Ok(512)
    }
}

/// Derives Blackwell `tcgen05` double-buffered TMEM turns `(turns, alloc_tmem_columns)`:
/// - Reserves `+8` scale-factor columns when `needs_tmem_scales` (block-scaled FP4 or MXFP8).
/// - Allocates `turns = 2` (overlapping epilogue drain with next tile's MMA) whenever
///   `2 * single_turn_cols <= max_tmem_cols` and `<= 512`; otherwise `turns = 1`.
pub fn derive_blackwell_tmem_turns(
    tile_n: u32,
    needs_tmem_scales: bool,
    max_tmem_cols: u32,
) -> Result<(u32, u32), GemmPlanError> {
    if tile_n == 0 || tile_n > 256 || !tile_n.is_multiple_of(8) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let raw = if needs_tmem_scales {
        tile_n + if tile_n > 128 { 12 } else { 8 }
    } else {
        tile_n
    };
    let single = next_tmem_pow2(raw)?;
    if single > max_tmem_cols {
        return Err(GemmPlanError::TmemBudgetExceeded);
    }
    if single <= 256 {
        let doubled = single * 2;
        if doubled <= max_tmem_cols && doubled <= 512 {
            return Ok((2, doubled));
        }
    }
    Ok((1, single))
}

/// Derives L2 planar-snake column band width (`grid_block_n` in `[1, min(16, max(1, tiles_n))]`).
///
/// Forces `band = 1` for `GatheredSteps` (`tgmm` with gathered contraction rows) so each column
/// tile walks down all row tiles without thrashing shared cotangent loads; otherwise selects a
/// power-of-two band balancing A/B reuse over `active_ctas`.
pub fn derive_planar_snake_band(
    tiles_m: u32,
    tiles_n: u32,
    active_ctas: u32,
    gather_mode: GemmGatherMode,
) -> u32 {
    if tiles_n <= 1 || tiles_m <= 1 || matches!(gather_mode, GemmGatherMode::GatheredSteps) {
        return 1;
    }
    let desired = if active_ctas >= 256 {
        16
    } else if active_ctas >= 64 {
        8
    } else if active_ctas >= 16 {
        4
    } else if active_ctas >= 4 {
        2
    } else {
        1
    };
    if desired > tiles_n {
        if tiles_n >= 8 {
            8
        } else if tiles_n >= 4 {
            4
        } else if tiles_n >= 2 {
            2
        } else {
            1
        }
    } else {
        desired
    }
}

/// Derives split-K slice count (`splits ∈ [1, 8]`) for grouped weight-gradient `tgmm` when
/// `(groups * tiles_m * tiles_n)` underfills the SM wave.
pub fn derive_tgmm_splits(
    groups: u32,
    tiles_m: u32,
    tiles_n: u32,
    k_tiles: u32,
    active_ctas: u32,
) -> u32 {
    if groups == 0 || tiles_m == 0 || tiles_n == 0 || k_tiles < 4 || active_ctas == 0 {
        return 1;
    }
    let gm = (groups as u64) * (tiles_m as u64);
    let out_tiles = match gm.checked_mul(tiles_n as u64) {
        Some(v) => v,
        None => return 1,
    };
    let wave = active_ctas as u64;
    if out_tiles >= wave {
        return 1;
    }
    let max_by_k = k_tiles / 2;
    let cand8 = out_tiles.checked_mul(8);
    if max_by_k >= 8 && matches!(cand8, Some(v) if v <= wave * 2) {
        return 8;
    }
    let cand4 = out_tiles.checked_mul(4);
    if max_by_k >= 4 && matches!(cand4, Some(v) if v <= wave * 2) {
        return 4;
    }
    if max_by_k >= 2 {
        return 2;
    }
    1
}

/// Computes exact per-stage byte stride and maximal (or requested) pipeline stage count fitting
/// within `max_smem_bytes` (including optional `StepScales1x128` scale buffers and mbarrier/TMEM/CLC
/// trailer aligned to 1024 bytes).
#[allow(clippy::too_many_arguments)]
pub fn derive_gemm_stage_budget(
    dtype: MmaDType,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    cta_group: u32,
    has_step_scales: bool,
    max_smem_bytes: u32,
    requested_stages: u32,
) -> Result<(u32, u32, u32), GemmPlanError> {
    if cta_group == 0 || cta_group > 2 || tile_m == 0 || tile_n == 0 || tile_k == 0 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !tile_m.is_multiple_of(cta_group) || !tile_n.is_multiple_of(cta_group) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let local_m = tile_m / cta_group;
    let local_n = tile_n / cta_group;
    let a_elems = match local_m.checked_mul(tile_k) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let b_elems = match local_n.checked_mul(tile_k) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let a_bytes = match dtype.checked_tile_bytes(a_elems) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let b_bytes = match dtype.checked_tile_bytes(b_elems) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let scale_bytes = if has_step_scales {
        let sum_mn = match local_m.checked_add(local_n) {
            Some(v) => v,
            None => return Err(GemmPlanError::SmemBudgetExceeded),
        };
        match sum_mn.checked_mul(4) {
            Some(v) => v,
            None => return Err(GemmPlanError::SmemBudgetExceeded),
        }
    } else {
        0
    };
    let ab_bytes = match a_bytes.checked_add(b_bytes) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let raw_stage = match ab_bytes.checked_add(scale_bytes) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let stage_stride = match checked_align_up(raw_stage, 1024) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    if stage_stride == 0 {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    // Trailer holds up to `2 * GEMM_MAX_STAGES` mbarriers (96 B), TMEM addr (4 B), and CLC
    // response buffer (16 B) — always <= 1024 B.
    let trailer: u32 = 1024;
    if requested_stages > 0 {
        if requested_stages > GEMM_MAX_STAGES {
            return Err(GemmPlanError::SmemBudgetExceeded);
        }
        let staged = match stage_stride.checked_mul(requested_stages) {
            Some(v) => v,
            None => return Err(GemmPlanError::SmemBudgetExceeded),
        };
        let total = match staged.checked_add(trailer) {
            Some(v) => v,
            None => return Err(GemmPlanError::SmemBudgetExceeded),
        };
        if total > max_smem_bytes {
            return Err(GemmPlanError::SmemBudgetExceeded);
        }
        return Ok((requested_stages, stage_stride, total));
    }
    if max_smem_bytes <= trailer {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let avail = max_smem_bytes - trailer;
    let max_fit = avail / stage_stride;
    if max_fit < 2 {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let stages = if max_fit > GEMM_MAX_STAGES {
        GEMM_MAX_STAGES
    } else {
        max_fit
    };
    let total = stage_stride * stages + trailer;
    Ok((stages, stage_stride, total))
}

fn check_gemm_dims_groups(req: GemmPlanRequest) -> Result<(), GemmPlanError> {
    if req.m == 0 {
        return Err(GemmPlanError::InvalidDimensions);
    }
    if req.n == 0 {
        return Err(GemmPlanError::InvalidDimensions);
    }
    if req.k == 0 {
        return Err(GemmPlanError::InvalidDimensions);
    }
    if req.dtype.is_block_scaled_fp4() && !req.k.is_multiple_of(2) {
        return Err(GemmPlanError::InvalidDimensions);
    }
    if req.groups == 0 {
        return Err(GemmPlanError::ZeroGroups);
    }
    if matches!(req.kind, GemmKernelKind::Dense) {
        if req.groups != 1 {
            return Err(GemmPlanError::InvalidDimensions);
        }
        if !matches!(req.gather_mode, GemmGatherMode::None) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    } else if matches!(req.kind, GemmKernelKind::GroupedGmm) {
        if matches!(req.gather_mode, GemmGatherMode::GatheredSteps) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    } else if matches!(req.gather_mode, GemmGatherMode::GatheredRows) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok(())
}

fn check_gemm_pdl(uses_pdl: bool, supports_pdl: bool) -> Result<(), GemmPlanError> {
    if uses_pdl && !supports_pdl {
        return Err(GemmPlanError::PdlUnsupportedOnTarget);
    }
    Ok(())
}

fn check_gemm_clc(uses_clc: bool, supports_clc: bool) -> Result<(), GemmPlanError> {
    if uses_clc && !supports_clc {
        return Err(GemmPlanError::ClcUnsupportedOnTarget);
    }
    Ok(())
}

fn check_gemm_target_caps(
    req: GemmPlanRequest,
    facts: GemmHardwareFacts,
) -> Result<(), GemmPlanError> {
    if !dtype_supported_on(facts.target_sm, req.dtype) {
        return Err(GemmPlanError::UnsupportedDTypeOnTarget);
    }
    check_gemm_pdl(req.uses_pdl, facts.supports_pdl)?;
    check_gemm_clc(req.uses_clc, facts.supports_clc)?;
    Ok(())
}

fn check_gemm_output_caps(
    out: GemmOutputDType,
    supports_fp8: bool,
    supports_fp4: bool,
) -> Result<(), GemmPlanError> {
    match out {
        GemmOutputDType::F8E4M3 | GemmOutputDType::MxFp8 => {
            if !supports_fp8 {
                return Err(GemmPlanError::Fp8OutputUnsupportedOnTarget);
            }
        }
        GemmOutputDType::NvFp4 => {
            if !supports_fp4 {
                return Err(GemmPlanError::Fp4OutputUnsupportedOnTarget);
            }
        }
        GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16 => {}
    }
    Ok(())
}

fn check_gemm_epilogue_and_acc(req: GemmPlanRequest) -> Result<(), GemmPlanError> {
    if matches!(req.epilogue, GemmEpilogue::SwigluPacked) {
        if !req.n.is_multiple_of(2) {
            return Err(GemmPlanError::SwigluRequiresEvenN);
        }
        if req.accumulate {
            return Err(GemmPlanError::SwigluIncompatibleWithAccumulateOrTgmm);
        }
        if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
            return Err(GemmPlanError::SwigluIncompatibleWithAccumulateOrTgmm);
        }
    }
    if req.accumulate && req.output_dtype.is_block_quant() {
        return Err(GemmPlanError::AccumulateIncompatibleWithQuantOutput);
    }
    Ok(())
}

fn check_gemm_block_quant_align(
    m: u32,
    out_cols: u32,
    out: GemmOutputDType,
    tiled_scales: bool,
) -> Result<(), GemmPlanError> {
    match out {
        GemmOutputDType::MxFp8 => {
            if !out_cols.is_multiple_of(32) {
                return Err(GemmPlanError::BlockQuantOutputAlignment);
            }
            if tiled_scales {
                if !m.is_multiple_of(128) {
                    return Err(GemmPlanError::BlockQuantOutputAlignment);
                }
                if !out_cols.is_multiple_of(128) {
                    return Err(GemmPlanError::BlockQuantOutputAlignment);
                }
            }
        }
        GemmOutputDType::NvFp4 => {
            if !out_cols.is_multiple_of(16) {
                return Err(GemmPlanError::BlockQuantOutputAlignment);
            }
            if tiled_scales {
                if !m.is_multiple_of(128) {
                    return Err(GemmPlanError::BlockQuantOutputAlignment);
                }
                if !out_cols.is_multiple_of(64) {
                    return Err(GemmPlanError::BlockQuantOutputAlignment);
                }
            }
        }
        GemmOutputDType::F32
        | GemmOutputDType::Bf16
        | GemmOutputDType::F16
        | GemmOutputDType::F8E4M3 => {}
    }
    Ok(())
}

fn check_gemm_scale_mode(
    req: GemmPlanRequest,
    family: NvidiaIsaFamily,
) -> Result<(), GemmPlanError> {
    match req.scale_mode {
        GemmScaleMode::None => Ok(()),
        GemmScaleMode::StepScales1x128 => {
            if !matches!(req.dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2) {
                return Err(GemmPlanError::StepScalesRequiresFp8K128);
            }
            if !req.k.is_multiple_of(128) {
                return Err(GemmPlanError::StepScalesRequiresFp8K128);
            }
            Ok(())
        }
        GemmScaleMode::BlockScaledMxFp8 => {
            if !matches!(
                family,
                NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::BlackwellConsumerMmaTma
            ) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            if !matches!(req.dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            if !req.k.is_multiple_of(32) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            Ok(())
        }
        GemmScaleMode::BlockScaledNvFp4 => {
            if !matches!(
                family,
                NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::BlackwellConsumerMmaTma
            ) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            if !req.dtype.is_block_scaled_fp4() {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            if !req.k.is_multiple_of(64) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            Ok(())
        }
    }
}

fn check_gemm_grouped_caps(req: GemmPlanRequest) -> Result<(), GemmPlanError> {
    if matches!(req.kind, GemmKernelKind::Dense) {
        return Ok(());
    }
    if req.dtype.is_block_scaled_fp4() {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !matches!(req.scale_mode, GemmScaleMode::None) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if req.output_dtype.is_block_quant() {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if req.uses_clc {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !req.persistent {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if req.requested_stages > 0 && req.requested_stages != 2 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if matches!(req.kind, GemmKernelKind::GroupedTgmm)
        && !matches!(req.epilogue, GemmEpilogue::Plain)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok(())
}

/// True iff row byte stride of `(dtype, k)` satisfies NVIDIA TMA's 16-byte global-stride requirement.
fn gemm_row_stride_tma_aligned(dtype: MmaDType, k: u32) -> bool {
    if dtype.is_block_scaled_fp4() && !k.is_multiple_of(32) {
        return false;
    }
    match dtype.checked_tile_bytes(k) {
        Some(bytes) => bytes >= 16 && bytes.is_multiple_of(16),
        None => false,
    }
}

/// Minimum `tile_n` needed so each output block-quantization segment is a whole multiple of its
/// hardware block width (`32` for MXFP8, `16` for NVFP4), accounting for 2-CTA splits, warp-grid
/// splits, and SwiGLU halving (`0` when `output_dtype` is not block-quantized).
fn bq_min_tile_n(
    epilogue: GemmEpilogue,
    output_dtype: GemmOutputDType,
    is_mma_sync: bool,
    is_2cta: bool,
) -> u32 {
    if !output_dtype.is_block_quant() {
        return 0;
    }
    let blk: u32 = if matches!(output_dtype, GemmOutputDType::NvFp4) {
        16
    } else {
        32
    };
    let is_swiglu = matches!(epilogue, GemmEpilogue::SwigluPacked);
    if is_mma_sync {
        if is_swiglu { blk * 4 } else { blk * 2 }
    } else if is_2cta {
        if is_swiglu { blk * 4 } else { blk }
    } else if is_swiglu {
        blk * 2
    } else {
        blk
    }
}

/// Validates hardware capability, epilogue, output quantization, and scale-mode invariants for
/// any Stage 4 GEMM request.
pub fn validate_gemm_epilogue_and_scales(
    req: GemmPlanRequest,
    facts: GemmHardwareFacts,
) -> Result<(), GemmPlanError> {
    check_gemm_dims_groups(req)?;
    check_gemm_grouped_caps(req)?;
    check_gemm_target_caps(req, facts)?;
    check_gemm_output_caps(req.output_dtype, facts.supports_fp8, facts.supports_fp4)?;
    check_gemm_epilogue_and_acc(req)?;
    let out_cols = if matches!(req.epilogue, GemmEpilogue::SwigluPacked) {
        req.n / 2
    } else {
        req.n
    };
    check_gemm_block_quant_align(req.m, out_cols, req.output_dtype, req.tiled_scales)?;
    check_gemm_scale_mode(req, facts.family)?;
    Ok(())
}

/// Derives the widest legal TMA swizzle mode matching `k_row_bytes` on TMA families (`None` on Ampere/Ada).
pub fn derive_gemm_swizzle(family: NvidiaIsaFamily, dtype: MmaDType, tile_k: u32) -> SwizzleMode {
    if matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync) {
        return SwizzleMode::None;
    }
    let k_row_bytes = match dtype.checked_tile_bytes(tile_k) {
        Some(v) => v,
        None => return SwizzleMode::None,
    };
    if matches!(family, NvidiaIsaFamily::BlackwellConsumerMmaTma) && dtype.is_block_scaled_fp4() {
        return SwizzleMode::None;
    }
    if k_row_bytes >= 128 && k_row_bytes.is_multiple_of(128) {
        SwizzleMode::B128
    } else if k_row_bytes >= 64 && k_row_bytes.is_multiple_of(64) {
        SwizzleMode::B64
    } else if k_row_bytes >= 32 && k_row_bytes.is_multiple_of(32) {
        SwizzleMode::B32
    } else {
        SwizzleMode::None
    }
}

fn derive_gemm_tile_k(
    req: GemmPlanRequest,
    family: NvidiaIsaFamily,
) -> Result<u32, GemmPlanError> {
    let is_grouped = !matches!(req.kind, GemmKernelKind::Dense);
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let is_fp8 = matches!(req.dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2);
    if is_grouped {
        let grouped_k = if is_fp8 { 64 } else { 32 };
        if req.requested_tile_k > 0 && req.requested_tile_k != grouped_k {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        return Ok(grouped_k);
    }
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let tile_k = if req.requested_tile_k > 0 {
        req.requested_tile_k
    } else if has_step_scales {
        128
    } else if is_fp4 {
        if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && req.k >= 128 {
            128
        } else {
            64
        }
    } else if is_fp8 {
        if req.k >= 128 { 128 } else { 64 }
    } else if req.k >= 64 {
        64
    } else {
        32
    };
    if tile_k == 0 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if has_step_scales && tile_k != 128 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if (matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8)
        || matches!(req.dtype, MmaDType::MxFp4))
        && tile_k > 128
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let k_unit = match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => req.dtype.tcgen05_k(),
        NvidiaIsaFamily::HopperWgmmaTma => req.dtype.wgmma_k(),
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            req.dtype.mma_sync_k()
        }
    };
    if !tile_k.is_multiple_of(k_unit) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok(tile_k)
}

fn blackwell_can_pair(req: GemmPlanRequest, facts: GemmHardwareFacts, tile_n: u32) -> bool {
    if !facts.supports_cta_group_2 {
        return false;
    }
    if matches!(req.gather_mode, GemmGatherMode::GatheredRows) {
        return false;
    }
    if req.uses_clc {
        return false;
    }
    if !matches!(req.scale_mode, GemmScaleMode::None) {
        return false;
    }
    if req.dtype.is_block_scaled_fp4() {
        return false;
    }
    if tile_n < 16 || !tile_n.is_multiple_of(16) {
        return false;
    }
    let min_2cta_tn = bq_min_tile_n(req.epilogue, req.output_dtype, false, true);
    if min_2cta_tn > 0 && !tile_n.is_multiple_of(min_2cta_tn) {
        return false;
    }
    req.m >= 256
}

fn blackwell_select_raw_tile(
    req: GemmPlanRequest,
    facts: GemmHardwareFacts,
) -> (u32, u32, u32) {
    let needs_m128 = req.dtype.is_block_scaled_fp4()
        || matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let is_scaled = !matches!(req.scale_mode, GemmScaleMode::None);
    let gathered_rows = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let min_1cta_tn = bq_min_tile_n(req.epilogue, req.output_dtype, false, false);
    let min_2cta_tn = bq_min_tile_n(req.epilogue, req.output_dtype, false, true);
    let min_def_tn = if req.requested_tile_m == 256 {
        min_2cta_tn
    } else {
        min_1cta_tn
    };
    let tn_def = if req.n >= 128 {
        128
    } else if min_def_tn > 64 {
        min_def_tn
    } else {
        64
    };
    let tn = if req.requested_tile_n > 0 {
        req.requested_tile_n
    } else {
        tn_def
    };
    if req.requested_tile_m > 0 {
        let cg_req = if req.requested_tile_m == 256
            && !gathered_rows
            && !req.uses_clc
            && !needs_m128
            && !is_scaled
            && tn >= 16
            && tn.is_multiple_of(16)
            && (min_2cta_tn == 0 || tn.is_multiple_of(min_2cta_tn))
        {
            2
        } else {
            1
        };
        return (req.requested_tile_m, tn, cg_req);
    }
    if blackwell_can_pair(req, facts, tn) {
        (256, tn, 2)
    } else if req.m >= 128 || needs_m128 {
        (128, tn, 1)
    } else if req.requested_tile_n > 0 {
        (64, tn, 1)
    } else if min_1cta_tn > 64 {
        (64, min_1cta_tn, 1)
    } else {
        (64, 64, 1)
    }
}

fn derive_blackwell_dc_tile(
    req: GemmPlanRequest,
    facts: GemmHardwareFacts,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    let needs_m128 = req.dtype.is_block_scaled_fp4()
        || matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    // Only `StepScales1x128` holds `tile_n` live FP32 accumulators in registers; block-scaled
    // MXFP8/NVFP4 accumulate in TMEM and stage up to 8 B-scale columns (`tile_n <= 256`).
    let max_tn = if matches!(
        req.scale_mode,
        GemmScaleMode::StepScales1x128
    ) {
        128
    } else {
        256
    };
    let (tm, tn, cg) = blackwell_select_raw_tile(req, facts);
    let local_m = tm / cg;
    let valid_lm = local_m == 128 || (local_m == 64 && cg == 1 && !needs_m128);
    let n_align = if cg == 2 { 16 } else { 8 };
    if !valid_lm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if tn == 0 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if tn > max_tn {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !tn.is_multiple_of(n_align) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok((tm, tn, cg, cg, 1, false))
}

fn hopper_select_raw_tile(req: GemmPlanRequest) -> (u32, u32) {
    let tm = if req.requested_tile_m > 0 {
        req.requested_tile_m
    } else if req.m >= 128 {
        128
    } else {
        64
    };
    let tn = if req.requested_tile_n > 0 {
        req.requested_tile_n
    } else if req.m >= 128 && req.n >= 128 {
        128
    } else {
        64
    };
    (tm, tn)
}

fn hopper_uses_pingpong(req: GemmPlanRequest, facts: GemmHardwareFacts, cwg: u32) -> bool {
    if !facts.supports_pingpong {
        return false;
    }
    if !(req.persistent || req.uses_clc) {
        return false;
    }
    if cwg != 2 {
        return false;
    }
    !matches!(req.kind, GemmKernelKind::GroupedTgmm)
}

fn hopper_cluster_ctas(_req: GemmPlanRequest, _cwg: u32, _pp: bool) -> u32 {
    // Stage 4 Hopper WGMMA emits single-CTA TMA loads (no cluster multicast), so cluster_ctas = 1
    // guarantees launchable geometry (`grid % cluster == 0`) for every odd/even tile count.
    1
}

fn derive_hopper_tile(
    req: GemmPlanRequest,
    facts: GemmHardwareFacts,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    let (tm, tn) = hopper_select_raw_tile(req);
    if tm == 0 || tm > 128 || !tm.is_multiple_of(64) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let n_align = if matches!(req.epilogue, GemmEpilogue::SwigluPacked) {
        16
    } else {
        8
    };
    if tn == 0 || tn > 256 || !tn.is_multiple_of(n_align) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let cwg = tm / 64;
    let pp = hopper_uses_pingpong(req, facts, cwg);
    let eff_tm = if pp { 64 } else { tm };
    let cluster = hopper_cluster_ctas(req, cwg, pp);
    Ok((eff_tm, tn, 1, cluster, cwg, pp))
}

fn derive_mma_sync_tile(
    req: GemmPlanRequest,
    facts: GemmHardwareFacts,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let base_n_align: u32 = if matches!(req.epilogue, GemmEpilogue::SwigluPacked) {
        32
    } else {
        16
    };
    let bq_tn = bq_min_tile_n(req.epilogue, req.output_dtype, true, false);
    let n_align = if bq_tn > base_n_align {
        bq_tn
    } else {
        base_n_align
    };
    let max_area: u64 = if has_step_scales { 64 * 64 } else { 192 * 128 };
    let tn_pref = if n_align >= 128 {
        n_align
    } else if has_step_scales || is_fp4 {
        if n_align > 64 { n_align } else { 64 }
    } else if req.m >= 128 && req.n >= 128 && facts.max_smem_bytes >= 98_304 {
        128
    } else if n_align > 64 {
        n_align
    } else {
        64
    };
    let (tm, tn) = if req.requested_tile_m > 0 && req.requested_tile_n > 0 {
        (req.requested_tile_m, req.requested_tile_n)
    } else if req.requested_tile_m > 0 {
        let tm = req.requested_tile_m;
        if tm < 32 || !tm.is_multiple_of(32) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        let max_tn_raw = (max_area / (tm as u64)) as u32;
        let max_tn_fit = (max_tn_raw / n_align) * n_align;
        let tn = if tn_pref <= max_tn_fit {
            tn_pref
        } else {
            max_tn_fit
        };
        (tm, tn)
    } else {
        let tn = if req.requested_tile_n > 0 {
            req.requested_tile_n
        } else {
            tn_pref
        };
        if tn < n_align || !tn.is_multiple_of(n_align) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        let tm_pref = if has_step_scales {
            if tn > 64 { 32 } else { 64 }
        } else if is_fp4
            || (req.m >= 128 && req.n >= 128 && facts.max_smem_bytes >= 98_304)
        {
            128
        } else {
            64
        };
        let max_tm_raw = (max_area / (tn as u64)) as u32;
        let max_tm_fit = (max_tm_raw / 32) * 32;
        let tm = if tm_pref <= max_tm_fit {
            tm_pref
        } else {
            max_tm_fit
        };
        (tm, tn)
    };
    if tm < 32 || !tm.is_multiple_of(32) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if tn < n_align || !tn.is_multiple_of(n_align) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if (tm as u64) * (tn as u64) > max_area {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok((tm, tn, 1, 1, 1, false))
}

fn derive_gemm_family_tile(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: GemmHardwareFacts,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    if !matches!(req.kind, GemmKernelKind::Dense) {
        if (req.requested_tile_m > 0 && req.requested_tile_m != 64)
            || (req.requested_tile_n > 0 && req.requested_tile_n != 64)
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        return Ok((64, 64, 1, 1, 1, false));
    }
    match exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => derive_blackwell_dc_tile(req, facts),
        NvidiaIsaFamily::HopperWgmmaTma => derive_hopper_tile(req, facts),
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            derive_mma_sync_tile(req, facts)
        }
    }
}

fn check_gemm_block_quant_tile(
    family: NvidiaIsaFamily,
    epilogue: GemmEpilogue,
    output_dtype: GemmOutputDType,
    tile_n: u32,
    cta_group: u32,
) -> Result<(), GemmPlanError> {
    if !output_dtype.is_block_quant() {
        return Ok(());
    }
    let is_swiglu = matches!(epilogue, GemmEpilogue::SwigluPacked);
    let blk: u32 = if matches!(output_dtype, GemmOutputDType::NvFp4) {
        16
    } else {
        32
    };
    let seg_out_n = match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            if is_swiglu {
                (tile_n / cta_group) / 2
            } else {
                tile_n
            }
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            if is_swiglu {
                tile_n / 2
            } else {
                tile_n
            }
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            if is_swiglu {
                tile_n / 4
            } else {
                tile_n / 2
            }
        }
    };
    if seg_out_n == 0 || !seg_out_n.is_multiple_of(blk) {
        return Err(GemmPlanError::BlockQuantOutputAlignment);
    }
    Ok(())
}

/// Derives the exact TMA 2D outer-box row extents `(tma_box_m, tma_box_n)` expected by the
/// emitted dense GEMM kernel for `plan` and `epilogue` (accounting for 2-CTA splits and
/// concatenated-halves `SwigluPacked` B-segment loads).
pub const fn derive_gemm_tma_box_mn(plan: GemmLaunchPlan, epilogue: GemmEpilogue) -> (u32, u32) {
    if !plan.uses_tma {
        return (0, 0);
    }
    let cta_div = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let box_m = plan.tile_m / cta_div;
    let local_n = plan.tile_n / cta_div;
    let box_n = if matches!(epilogue, GemmEpilogue::SwigluPacked) {
        match plan.family {
            NvidiaIsaFamily::BlackwellConsumerMmaTma => plan.tile_n / 4,
            _ => local_n / 2,
        }
    } else {
        local_n
    };
    (box_m, box_n)
}

fn derive_gemm_active_ctas(
    effective_persistent: bool,
    multiprocessors: u32,
    cluster_ctas: u32,
    tiles_m: u32,
    tiles_n: u32,
) -> u32 {
    let base_sms = if multiprocessors == 0 {
        1
    } else {
        multiprocessors
    };
    if effective_persistent {
        let aligned = (base_sms / cluster_ctas) * cluster_ctas;
        if aligned == 0 { cluster_ctas } else { aligned }
    } else {
        let total_u64 = (tiles_m as u64) * (tiles_n as u64) * (cluster_ctas as u64);
        if total_u64 > (u32::MAX as u64) {
            u32::MAX
        } else {
            total_u64 as u32
        }
    }
}

/// Derives a complete, hardware-certified `GemmLaunchPlan` from `req` and `facts`.
///
/// Preserves every measured hardware policy:
/// - Blackwell `sm_100a`/`sm_103a`: `cta_group::2` (`256×128`) when `M >= 256` and rows are not
///   gathered (`!GatheredRows`), falling back to `cta_group::1` (`128×128` / `64×64`); double-buffered
///   TMEM (`turns = 2`) when `2 * single_cols <= 512`.
/// - Hopper `sm_90a`: warp-specialized `setmaxnreg` with 2 consumer warpgroups (`128×128`, ping-pong
///   when persistent and unsplit) when `M >= 128`, else 1 consumer warpgroup (`64×64`).
/// - Blackwell Consumer `sm_120a` & Ampere/Ada `sm_80`/`86`/`89`: `2×2` warp-grid `mma.sync`
///   (`128×128` or `64×64`) respecting 99 KiB / target SMEM.
/// - Planar-snake L2 band (`grid_block_n`) forced to `1` on `GatheredSteps`.
/// - Split-K (`splits`) derived for `GroupedTgmm` when output tiles underfill the SM wave.
pub fn derive_gemm_plan(
    req: GemmPlanRequest,
    facts: GemmHardwareFacts,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    validate_gemm_epilogue_and_scales(req, facts)?;

    let is_grouped = !matches!(req.kind, GemmKernelKind::Dense);
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let needs_tmem_scales =
        is_fp4 || matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let effective_persistent = req.persistent || req.uses_clc;
    let uses_tma =
        !is_grouped && facts.supports_tma && gemm_row_stride_tma_aligned(req.dtype, req.k);
    if req.uses_clc && !uses_tma {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let keep_dc_tcgen05 =
        !is_grouped && is_fp4 && matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let exec_family = if !is_grouped && !uses_tma && !keep_dc_tcgen05 {
        NvidiaIsaFamily::AmpereAdaMmaSync
    } else {
        facts.family
    };

    let tile_k = derive_gemm_tile_k(req, exec_family)?;
    let (tile_m, tile_n, cta_group, cluster_ctas, warpgroups, pingpong) =
        derive_gemm_family_tile(req, exec_family, facts)?;
    if !is_grouped {
        check_gemm_block_quant_tile(
            exec_family,
            req.epilogue,
            req.output_dtype,
            tile_n,
            cta_group,
        )?;
    }

    let threads_per_block = if is_grouped {
        128
    } else {
        match exec_family {
            NvidiaIsaFamily::HopperWgmmaTma => (1 + warpgroups) * 128,
            _ => 128,
        }
    };
    if threads_per_block > facts.max_threads_per_block {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if threads_per_block > 1024 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }

    let (tmem_turns, tmem_columns) =
        if !is_grouped && matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
            derive_blackwell_tmem_turns(tile_n, needs_tmem_scales, facts.max_tmem_columns)?
        } else {
            (1, 0)
        };

    let req_stages = if is_grouped { 2 } else { req.requested_stages };
    let (stages, stage_stride_bytes, smem_bytes) = derive_gemm_stage_budget(
        req.dtype,
        tile_m,
        tile_n,
        tile_k,
        cta_group,
        has_step_scales,
        facts.max_smem_bytes,
        req_stages,
    )?;

    let (out_m, out_n, red_k) = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        (req.n, req.k, req.m)
    } else {
        (req.m, req.n, req.k)
    };
    let tiles_m = (out_m - 1) / tile_m + 1;
    let tiles_n = (out_n - 1) / tile_n + 1;
    let k_tiles = (red_k - 1) / tile_k + 1;
    let active_ctas = derive_gemm_active_ctas(
        effective_persistent,
        facts.multiprocessors,
        cluster_ctas,
        tiles_m,
        tiles_n,
    );
    let grid_block_n = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        1
    } else {
        derive_planar_snake_band(tiles_m, tiles_n, active_ctas, req.gather_mode)
    };
    let splits = if matches!(req.kind, GemmKernelKind::GroupedTgmm) && !has_step_scales {
        derive_tgmm_splits(req.groups, tiles_m, tiles_n, k_tiles, active_ctas)
    } else {
        1
    };
    let swizzle = if !uses_tma {
        SwizzleMode::None
    } else {
        derive_gemm_swizzle(exec_family, req.dtype, tile_k)
    };

    Ok(GemmLaunchPlan {
        family: facts.family,
        tile_m,
        tile_n,
        tile_k,
        stages,
        cluster_ctas,
        uses_cta_group_2: cta_group == 2,
        warpgroups,
        threads_per_block,
        stage_stride_bytes,
        smem_bytes,
        tmem_columns,
        tmem_turns,
        grid_block_n,
        pingpong,
        persistent: effective_persistent,
        uses_clc: req.uses_clc,
        uses_tma,
        splits,
        swizzle,
        active_ctas,
    })
}
