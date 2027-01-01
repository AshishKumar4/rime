//! Pure safe hardware-derived GEMM & MoE grouped-GEMM planner (`#![forbid(unsafe_code)]`).
//!
//! Zero `String`, zero `Vec`, zero floats, zero panics: every tile, stage count, SMEM budget,
//! Blackwell TMEM double-buffering turn count, Hopper cooperative/ping-pong warpgroup schedule,
//! 2-CTA cluster multicast rule, planar-snake L2 swizzle band, and `tgmm` split-K count is derived
//! mechanically from `NvidiaTargetFacts` (`rime-facts`) and proved unbounded in Lean 4
//! (`Rime/Ptx/Gemm.lean`).

use crate::codegen::abi::{CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z};
use crate::codegen::ir::{MmaDType, SwizzleMode, checked_align_up};
use crate::codegen::legalize::{
    IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts, dtype_supported_on,
};
use rime_facts::work::{finished_parts, split_parts, split_parts_at_most};
use rime_schedule::plan::snake_band;

/// Maximum ring stages bounded by the 32-bit phase mask (`%r_fpar_mask`).
pub const GEMM_MAX_STAGES: u32 = 32;

/// Trailer bytes reserved past `stages` ring slots for mbarriers, TMEM address, CLC buffer, and
/// cached gathered-row indices (1024 B up to 8 stages, 2048 B for 9..=32; worst-case 32-stage
/// layout uses `40*32 + 80 + 512 = 1872 B <= 2048 B` while leaving `< 2048 B` unused on `2048 B`
/// minimum TMA stages).
pub const fn gemm_stage_trailer_bytes(stages: u32) -> u32 {
    if stages <= 8 {
        1024
    } else {
        2048
    }
}

/// GEMM execution family: dense `A @ B^T`, ragged grouped `gmm`, grouped weight gradient `tgmm`,
/// skinny-M / decode split-K GEMV (`SplitKGemv` + `SplitKGemvMerge`), or vocab-tiled fused
/// linear cross-entropy (`LinearCe` + `LinearCeMerge`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmKernelKind {
    Dense,
    GroupedGmm,
    GroupedTgmm,
    SplitKGemv,
    SplitKGemvMerge,
    LinearCe,
    LinearCeMerge,
}

/// Token-gather routing mode controlling cluster multicast and L2 band policies.
///
/// - `GatheredRows`: A's rows are gathered via an index table (a product's rows; a `tgmm`'s `dY`, its tokens) ->
///   disables 2-CTA cluster multicast (avoiding wasted lockstep when A blocks cannot be shared).
/// - `GatheredSteps`: `tgmm` contraction rows of `X` are gathered -> keeps cluster multicast (cotangent
///   shared across peers) and sets `grid_block_n = 1` (walk each column tile down all rows).
/// - `GatheredBoth`: a `tgmm`'s `dY` and `X` each gathered by a table of their own, as both above.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmGatherMode {
    None,
    GatheredRows,
    GatheredSteps,
    GatheredBoth,
}

/// GEMM output storage format (including fused post-GEMM quantizing epilogues).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmOutputDType {
    F32,
    Bf16,
    F16,
    F8E4M3,
    MxFp8,
    NvFp4,
}

impl GemmKernelKind {
    pub const fn is_dense(self) -> bool {
        matches!(self, Self::Dense)
    }

    pub const fn is_gemv(self) -> bool {
        matches!(self, Self::SplitKGemv | Self::SplitKGemvMerge)
    }

    pub const fn is_gemv_merge(self) -> bool {
        matches!(self, Self::SplitKGemvMerge)
    }

    pub const fn is_tgmm(self) -> bool {
        matches!(self, Self::GroupedTgmm)
    }

    /// Kernels that walk tiles of several groups.
    pub const fn is_grouped(self) -> bool {
        matches!(self, Self::GroupedGmm | Self::GroupedTgmm)
    }

    pub const fn is_linear_ce(self) -> bool {
        matches!(self, Self::LinearCe)
    }

    pub const fn is_linear_ce_merge(self) -> bool {
        matches!(self, Self::LinearCeMerge)
    }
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// Fused `gelu(gate) * up` over adjacent column halves `[M, 2N] -> [M, N]`.
    GegluPacked,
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
            Self::GegluPacked => "geglu",
        }
    }

    pub const fn is_gated_packed(self) -> bool {
        matches!(self, Self::SwigluPacked | Self::GegluPacked)
    }

    pub const fn has_bias(self) -> bool {
        matches!(self, Self::Bias | Self::BiasResidualAdd)
    }

    pub const fn has_residual(self) -> bool {
        matches!(self, Self::ResidualAdd | Self::BiasResidualAdd)
    }
}

/// Input quantization / scaling protocol for the GEMM mainloop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmScaleMode {
    None,
    /// Blockwise FP8 (`1×128` row scales × `1×128` or `128×128` col scales) promoted per K=128 step.
    StepScales1x128,
    /// OCP MXFP8 (`1×32` E8M0 block scales loaded per stage).
    BlockScaledMxFp8,
    /// Blackwell NVFP4 (`1×16` E4M3 block scales loaded into TMEM / MMA scale operands).
    BlockScaledNvFp4,
    /// Weight-only OCP MXFP8 (`Bf16`/`F16` activations × K-major `[G, N, K]` E4M3 codes +
    /// untiled `[G, N, K/32]` E8M0 scales) for skinny `BLOCK_M=16` valid-route MoE decode.
    WeightOnlyMxFp8,
    /// Weight-only OCP NVFP4 (`Bf16`/`F16` activations × K-major `[G, N, K/2]` packed E2M1 codes +
    /// untiled `[G, N, K/16]` E4M3FN scales) for skinny `BLOCK_M=16` valid-route MoE decode.
    WeightOnlyNvFp4,
}

impl GemmScaleMode {
    /// Whether each 128 steps of K have a scale of their own.
    pub const fn is_per_step(self) -> bool {
        matches!(self, Self::StepScales1x128)
    }

    /// Whether blocks of both operands have scales.
    pub const fn is_block_scaled(self) -> bool {
        matches!(self, Self::BlockScaledMxFp8 | Self::BlockScaledNvFp4)
    }

    pub const fn is_weight_only(self) -> bool {
        matches!(self, Self::WeightOnlyMxFp8 | Self::WeightOnlyNvFp4)
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::None => "unscaled",
            Self::StepScales1x128 => "step128",
            Self::BlockScaledMxFp8 => "mxfp8",
            Self::BlockScaledNvFp4 => "nvfp4",
            Self::WeightOnlyMxFp8 => "mxfp8_w",
            Self::WeightOnlyNvFp4 => "nvfp4_w",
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
    /// An element program the kernel does not take at its sites (`gemm::hooked::Hooks::admitted`): its lanes,
    /// outputs or reads unlike the product's, a group or FP8 conversion the kernel or target lacks, or a side's
    /// runs no ABI divisor states.
    ProgramUnfit,
    Legalize(IsaLegalityError),
}

/// Complete Stage 4 GEMM / MoE grouped-GEMM planning request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// Parts of K that different blocks sum: `0` for as many as take the least time, `1` for none, which fixes the order
    /// of every sum.
    pub requested_splits: u32,
}

/// Certified hardware launch plan for dense or grouped Stage 4 GEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// Whether TMA loads A, and B where it lies K-minor as A does, but where one of the two is read through a program
    /// on a family whose staged rows lie as TMA's (`read_rows`). What it cannot load is staged (`gemm::staging`).
    pub uses_tma: bool,
    /// Whether TMA loads B.
    pub b_uses_tma: bool,
    pub splits: u32,
    pub swizzle: SwizzleMode,
    pub active_ctas: u32,
}

impl GemmLaunchPlan {
    /// Whether TMA loads rows along K, each whole pieces of 16 bytes: A's, or B's where it lies K-minor (not `b_kn`),
    /// as it may beside an A read through a program (`read_rows`).
    pub const fn loads_k_rows_by_tma(self, b_kn: bool) -> bool {
        self.uses_tma || (self.b_uses_tma && !b_kn)
    }

    /// The family whose instructions the kernel is of: the device's own, but that SM120 runs Ampere's `cp.async` kernel
    /// where TMA loads nothing. Both multiply by `mma.sync`.
    pub const fn exec_family(self) -> NvidiaIsaFamily {
        match self.family {
            NvidiaIsaFamily::BlackwellConsumerMmaTma if !self.uses_tma => NvidiaIsaFamily::AmpereAdaMmaSync,
            family => family,
        }
    }

    /// Number of `cta_group::2` N-tile pairs sharing A via peer-sliced TMA multicast (`2` for
    /// 4-CTA `2x2` Blackwell clusters, `1` otherwise).
    pub const fn blackwell_a_mcast_peers(self) -> u32 {
        blackwell_a_mcast_peers_of(self.family, if self.uses_cta_group_2 { 2 } else { 1 }, self.cluster_ctas)
    }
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

/// Single-turn Blackwell TMEM column count for `tile_n` accumulator columns plus `scale_cols`
/// shared scale-factor columns (`next_tmem_pow2(tile_n + scale_cols)`, always `>= 32`).
pub fn single_turn_tmem_cols(tile_n: u32, scale_cols: u32) -> Result<u32, GemmPlanError> {
    if tile_n == 0 || tile_n > 512 || !tile_n.is_multiple_of(8) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let raw = match tile_n.checked_add(scale_cols) {
        Some(v) => v,
        None => return Err(GemmPlanError::TmemBudgetExceeded),
    };
    next_tmem_pow2(raw)
}

/// Derives Blackwell `tcgen05` double-buffered TMEM turns `(turns, alloc_tmem_columns)` with
/// explicit `scale_cols` reserved once beside the accumulator turns (`turns * tile_n + scale_cols <= alloc`).
#[allow(clippy::question_mark)]
pub fn derive_blackwell_tmem_turns_with_scales(
    tile_n: u32,
    scale_cols: u32,
    max_tmem_cols: u32,
) -> Result<(u32, u32), GemmPlanError> {
    let single = single_turn_tmem_cols(tile_n, scale_cols)?;
    if single > max_tmem_cols {
        return Err(GemmPlanError::TmemBudgetExceeded);
    }
    if let Some(two_acc) = tile_n.checked_mul(2)
        && let Some(raw_double) = two_acc.checked_add(scale_cols)
        && raw_double <= 512
        && let Ok(doubled) = next_tmem_pow2(raw_double)
        && doubled <= max_tmem_cols
    {
        return Ok((2, doubled));
    }
    Ok((1, single))
}

/// Derives Blackwell `tcgen05` double-buffered TMEM turns `(turns, alloc_tmem_columns)`:
/// - Reserves `+8` (`+12` when `tile_n > 128`) scale-factor columns when `needs_tmem_scales`.
/// - Allocates `turns = 2` (overlapping epilogue drain with next tile's MMA) whenever
///   `2 * single_turn_cols <= max_tmem_cols` and `<= 512`; otherwise `turns = 1`.
pub fn derive_blackwell_tmem_turns(
    tile_n: u32,
    needs_tmem_scales: bool,
    max_tmem_cols: u32,
) -> Result<(u32, u32), GemmPlanError> {
    let scale_cols = if needs_tmem_scales {
        if tile_n > 128 { 12 } else { 8 }
    } else {
        0
    };
    derive_blackwell_tmem_turns_with_scales(tile_n, scale_cols, max_tmem_cols)
}

/// Tile columns a kernel walks together before the next ones, for blocks that run at once to share what they load.
/// Where a `tgmm`'s steps are gathered, each column goes down all rows, as its cotangent is shared.
pub fn derive_planar_snake_band(
    tile: (u32, u32),
    tiles: (u32, u32),
    programs: u32,
    gather_mode: GemmGatherMode,
) -> u32 {
    let ((tile_m, tile_n), (tiles_m, tiles_n)) = (tile, tiles);
    if matches!(gather_mode, GemmGatherMode::GatheredSteps | GemmGatherMode::GatheredBoth) {
        1
    } else {
        snake_band(programs, tile_m, tile_n, tiles_n, tiles_m, false, 1)
    }
}

/// How many steps' loads as many bytes as a tile's output are, in FP32.
/// Output-store steps per tile relative to one K-step (`output_bytes / stage_bytes`, rounded up).
pub(crate) const fn output_steps(dtype: MmaDType, tile_m: u32, tile_n: u32, tile_k: u32) -> u32 {
    let loaded_bits = (tile_m as u128 + tile_n as u128) * tile_k as u128 * dtype.element_bits() as u128;
    let written_bits = tile_m as u128 * tile_n as u128 * 32;
    if loaded_bits == 0 || written_bits == 0 {
        return 0;
    }
    let steps = (written_bits - 1) / loaded_bits + 1;
    if steps < u32::MAX as u128 { steps as u32 } else { u32::MAX }
}

/// Bytes of a stage holding its operands' placed tiles of `dtype` (`[tile_m / cta_group, tile_k]` and
/// `[tile_n / cta_group, tile_k]`), its `StepScales1x128` scales and `extra_stage_bytes` beside them; a tile of no
/// rows or steps, or a CTA group other than one or two, is refused.
pub fn placed_stage_bytes(
    dtype: MmaDType,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    cta_group: u32,
    has_step_scales: bool,
    extra_stage_bytes: u32,
) -> Result<u32, GemmPlanError> {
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
    let with_step = match ab_bytes.checked_add(scale_bytes) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    match with_step.checked_add(extra_stage_bytes) {
        Some(v) => Ok(v),
        None => Err(GemmPlanError::SmemBudgetExceeded),
    }
}

/// Stages of `raw_stage` bytes each, their stride aligned to 1024 bytes, and the shared memory of a block with its
/// derived trailer (`gemm_stage_trailer_bytes`): any requested count up to `max_stages` (at most `GEMM_MAX_STAGES`)
/// that fits `max_smem_bytes`, else as many auto-derived stages up to `max_stages` as fit within `max_smem_bytes`
/// (two at least).
#[allow(clippy::implicit_saturating_sub)]
pub fn gemm_stage_budget_bounded(
    raw_stage: u32,
    max_smem_bytes: u32,
    requested_stages: u32,
    max_stages: u32,
) -> Result<(u32, u32, u32), GemmPlanError> {
    let stage_stride = match checked_align_up(raw_stage, 1024) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    if stage_stride == 0 {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let cap = if max_stages > GEMM_MAX_STAGES { GEMM_MAX_STAGES } else { max_stages };
    if requested_stages > 0 {
        if requested_stages > cap {
            return Err(GemmPlanError::SmemBudgetExceeded);
        }
        let trailer = gemm_stage_trailer_bytes(requested_stages);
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
    // Closed-form fit across the two trailer tiers:
    // stages <= 8 -> 1024B trailer; 9..=32 -> 2048B trailer.
    let fit1 = if max_smem_bytes > 1024 {
        let n = (max_smem_bytes - 1024) / stage_stride;
        let c = if cap < 8 { cap } else { 8 };
        if n > c { c } else { n }
    } else {
        0
    };
    let fit2 = if cap > 8 && max_smem_bytes > 2048 {
        let n = (max_smem_bytes - 2048) / stage_stride;
        if n > cap { cap } else { n }
    } else {
        0
    };
    let stages = if fit2 > 8 { fit2 } else { fit1 };
    if stages < 2 {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let trailer = gemm_stage_trailer_bytes(stages);
    let total = stage_stride * stages + trailer;
    Ok((stages, stage_stride, total))
}

/// Stages of `raw_stage` bytes each, up to `GEMM_MAX_STAGES` (32).
pub fn gemm_stage_budget_of(
    raw_stage: u32,
    max_smem_bytes: u32,
    requested_stages: u32,
) -> Result<(u32, u32, u32), GemmPlanError> {
    gemm_stage_budget_bounded(raw_stage, max_smem_bytes, requested_stages, GEMM_MAX_STAGES)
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
    if req.dtype.is_block_scaled_fp4() {
        let red_k = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
            req.m
        } else {
            req.k
        };
        if !red_k.is_multiple_of(2) {
            return Err(GemmPlanError::InvalidDimensions);
        }
    }
    if req.groups == 0 {
        return Err(GemmPlanError::ZeroGroups);
    }
    if matches!(
        req.kind,
        GemmKernelKind::Dense | GemmKernelKind::LinearCe | GemmKernelKind::LinearCeMerge
    ) {
        if req.groups != 1 {
            return Err(GemmPlanError::InvalidDimensions);
        }
        if !matches!(req.gather_mode, GemmGatherMode::None) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    } else if matches!(
        req.kind,
        GemmKernelKind::GroupedGmm | GemmKernelKind::SplitKGemv | GemmKernelKind::SplitKGemvMerge
    ) && matches!(req.gather_mode, GemmGatherMode::GatheredSteps | GemmGatherMode::GatheredBoth)
    {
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
    facts: NvidiaTargetFacts,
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
    if req.epilogue.is_gated_packed() {
        if !req.n.is_multiple_of(2) {
            return Err(GemmPlanError::SwigluRequiresEvenN);
        }
        if req.accumulate {
            return Err(GemmPlanError::SwigluIncompatibleWithAccumulateOrTgmm);
        }
        if matches!(
            req.kind,
            GemmKernelKind::GroupedTgmm | GemmKernelKind::LinearCe | GemmKernelKind::LinearCeMerge
        ) {
            return Err(GemmPlanError::SwigluIncompatibleWithAccumulateOrTgmm);
        }
    }
    if req.accumulate && req.output_dtype.is_block_quant() {
        return Err(GemmPlanError::AccumulateIncompatibleWithQuantOutput);
    }
    if matches!(req.kind, GemmKernelKind::LinearCe | GemmKernelKind::LinearCeMerge)
        && (req.accumulate
            || req.uses_clc
            || !matches!(req.output_dtype, GemmOutputDType::F32)
            || !matches!(req.epilogue, GemmEpilogue::Plain | GemmEpilogue::Bias)
            || !matches!(req.scale_mode, GemmScaleMode::None)
            || !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32))
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if matches!(req.kind, GemmKernelKind::LinearCeMerge)
        && !matches!(req.epilogue, GemmEpilogue::Plain)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if matches!(req.kind, GemmKernelKind::SplitKGemv | GemmKernelKind::SplitKGemvMerge)
        && (!matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32)
            || matches!(req.scale_mode, GemmScaleMode::StepScales1x128)
            || req.output_dtype.is_block_quant()
            || req.uses_clc)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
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
    if matches!(req.kind, GemmKernelKind::SplitKGemvMerge) {
        if !matches!(req.scale_mode, GemmScaleMode::None) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        return Ok(());
    }
    if matches!(req.kind, GemmKernelKind::SplitKGemv) {
        return match req.scale_mode {
            GemmScaleMode::None => Ok(()),
            GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8 => {
                if !req.k.is_multiple_of(32) {
                    return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
                }
                Ok(())
            }
            GemmScaleMode::BlockScaledNvFp4 | GemmScaleMode::WeightOnlyNvFp4 => {
                if !req.k.is_multiple_of(16) {
                    return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
                }
                Ok(())
            }
            GemmScaleMode::StepScales1x128 => Err(GemmPlanError::StepScalesRequiresFp8K128),
        };
    }
    match req.scale_mode {
        GemmScaleMode::None => Ok(()),
        GemmScaleMode::StepScales1x128 => {
            if !matches!(req.dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2) {
                return Err(GemmPlanError::StepScalesRequiresFp8K128);
            }
            // The steps run along the contraction: a kernel gradient's rows, every other kind's depth.
            let depth = if matches!(req.kind, GemmKernelKind::GroupedTgmm) { req.m } else { req.k };
            if !depth.is_multiple_of(128) {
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
            let red_k = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
                req.m
            } else {
                req.k
            };
            if !red_k.is_multiple_of(32) {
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
            let red_k = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
                req.m
            } else {
                req.k
            };
            if !red_k.is_multiple_of(64) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            Ok(())
        }
        GemmScaleMode::WeightOnlyMxFp8 | GemmScaleMode::WeightOnlyNvFp4 => {
            if !matches!(req.kind, GemmKernelKind::GroupedGmm) {
                return Err(GemmPlanError::TileUnsupportedOnFamily);
            }
            if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            if !req.k.is_multiple_of(32) {
                return Err(GemmPlanError::BlockScaledRequiresMatchingDTypeAndTarget);
            }
            Ok(())
        }
    }
}

pub(crate) fn check_gemm_grouped_caps(req: GemmPlanRequest) -> Result<(), GemmPlanError> {
    if !matches!(req.kind, GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm) {
        return Ok(());
    }
    if req.output_dtype.is_block_quant() {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !req.persistent || req.uses_clc {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        if !matches!(req.epilogue, GemmEpilogue::Plain) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        if matches!(req.scale_mode, GemmScaleMode::None) {
            if req.dtype.is_block_scaled_fp4() { return Err(GemmPlanError::TileUnsupportedOnFamily); }
        } else if !matches!(req.gather_mode, GemmGatherMode::None) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    }
    Ok(())
}

/// True iff row byte stride of `(dtype, k)` satisfies NVIDIA TMA's 16-byte global-stride requirement.
pub fn gemm_row_stride_tma_aligned(dtype: MmaDType, k: u32) -> bool {
    if dtype.is_block_scaled_fp4() && !k.is_multiple_of(32) {
        return false;
    }
    match dtype.checked_tile_bytes(k) {
        Some(bytes) => bytes >= 16 && bytes.is_multiple_of(16),
        None => false,
    }
}

/// Whether a table gathers a kernel gradient's operand, `X` where `x` and else `dY`: its tokens' rows of `dY`
/// (`GatheredRows`), its steps' of `X` (`GatheredSteps`), or both (`GatheredBoth`).
pub const fn tgmm_gathered(mode: GemmGatherMode, x: bool) -> bool {
    match mode {
        GemmGatherMode::None => false,
        GemmGatherMode::GatheredRows => !x,
        GemmGatherMode::GatheredSteps => x,
        GemmGatherMode::GatheredBoth => true,
    }
}

/// Which of a kernel gradient's operands a table gathers, `[dY, X]` (`tgmm_gathered`).
pub const fn tgmm_gathers(mode: GemmGatherMode) -> [bool; 2] {
    [tgmm_gathered(mode, false), tgmm_gathered(mode, true)]
}

/// Whether a kernel gradient's operands lie MN-major in its stages, each `[tile_k, columns]` rows in atoms of its own
/// columns (`grouped::TgmmLoads::MnMajor`): any but block-scaled codes, which lie transposed (K-major).
pub const fn tgmm_mn_rows(req: GemmPlanRequest) -> bool {
    matches!(req.kind, GemmKernelKind::GroupedTgmm)
        && !matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4)
}

/// Whether TMA loads a kernel gradient's operand of `columns` columns a row (`dY`'s `N`, `X`'s `K`) as it lies into
/// its MN-major atoms (`tgmm_mn_rows`): no table gathers its rows (`gathered`, `tgmm_gathered`), the family's tensor
/// cores read its type MN-major, and its rows lie whole 16-byte pieces apart (`gemm_n_minor_swizzle`). The staging
/// threads copy any other operand as it lies into the same atoms.
pub fn tgmm_operand_lies(req: GemmPlanRequest, family: NvidiaIsaFamily, gathered: bool, columns: u32) -> bool {
    if gathered {
        if !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
            return false;
        }
        return tgmm_mn_rows(req)
            && gemm_row_stride_tma_aligned(req.dtype, columns)
            && mn_major_reads_dtype(family, req.dtype);
    }
    tgmm_mn_rows(req) && gemm_n_minor_swizzle(family, req.dtype, columns, SwizzleMode::B128).is_some()
}

/// Whether Blackwell `GroupedGmm` (`GatheredRows`) loads A via hardware `TMA gather4`
/// (`box_dim = [atom_elems, 1]`, eliminating `L_ROLE_AUX` + `fence.proxy.async` and unlocking
/// `.cta_group::2` direct TMA arrival).
///
/// Enabled whenever `gather4` fits in `<= 2` TMA atoms per K-step (`row_bytes <= 2 * atom_bytes`,
/// where overlapped 4-quartet issue hides SMEM index latency and beats software B128 `cp.async`
/// staging on B300) or when `B128` parallel staging is ineligible. Above 2 atoms per quartet
/// (e.g. `tile_k >= 192` BF16), parallel B128 `cp.async.cg` staging avoids serializing 3-4x as
/// many single-lane `UTMALDG.GATHER4` instructions per quartet.
pub fn blackwell_gmm_a_gather4(req: GemmPlanRequest, plan: GemmLaunchPlan) -> bool {
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let local_m = plan.tile_m / cta_div;
    let row_bytes = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
    let atom_bytes = crate::codegen::tma::tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let b128_copy_eligible = matches!(plan.swizzle, SwizzleMode::B128)
        && row_bytes > 0
        && row_bytes.is_multiple_of(128)
        && local_m.is_multiple_of(8);
    let num_atoms = row_bytes.checked_div(atom_bytes.max(1)).unwrap_or(0);
    matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && req.kind == GemmKernelKind::GroupedGmm
        && matches!(req.gather_mode, GemmGatherMode::GatheredRows)
        && plan.uses_tma
        && plan.b_uses_tma
        && local_m.is_multiple_of(4)
        && atom_bytes >= 32
        && (num_atoms <= 2 || !b128_copy_eligible)
}

/// Whether a 2-CTA Blackwell `tcgen05` Dense or `GroupedGmm` ring uses direct
/// `.cta_group::2.shared::cluster.global` TMA arrival onto the leader's `full_bars`
/// (eliminating the per-K-step peer `pfull_bars` relay; shared by `ring.rs` and `cost.rs`).
pub fn blackwell_direct_2cta_tma(req: GemmPlanRequest, plan: GemmLaunchPlan) -> bool {
    let is_gmm = matches!(req.kind, GemmKernelKind::GroupedGmm);
    let is_bs = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4);
    let a_copied = is_gmm
        && matches!(req.gather_mode, GemmGatherMode::GatheredRows)
        && !blackwell_gmm_a_gather4(req, plan);
    plan.uses_cta_group_2
        && matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
        && plan.uses_tma
        && plan.b_uses_tma
        && !is_bs
        && !a_copied
}

/// Whether a Blackwell `tcgen05` Dense block-scaled kernel with pre-tiled 512 B input scale panels
/// (`input_tiled_scales`) streams its scale panels directly from `L_ROLE_TMA` via 1D `cp.async.bulk`
/// onto local `full_bars`, eliminating `L_ROLE_AUX` and both `fence.proxy.async` per K-step.
pub fn blackwell_dense_tma_block_scales(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    input_tiled_scales: bool,
    b_parts: u8,
    residual_slices: u8,
) -> bool {
    let is_bs = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let blk_size = if matches!(req.dtype, MmaDType::NvFp4) { 16 } else { 32 };
    let cta_group = if plan.uses_cta_group_2 { 2 } else { 1 };
    let local_m = plan.tile_m / cta_group;
    is_bs
        && matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.kind, GemmKernelKind::Dense)
        && input_tiled_scales
        && !req.epilogue.is_gated_packed()
        && residual_slices <= 1
        && b_parts == 1
        && matches!(req.gather_mode, GemmGatherMode::None)
        && plan.uses_tma
        && plan.b_uses_tma
        && plan.blackwell_a_mcast_peers() <= 1
        && local_m == 128
        && plan.tile_n.is_multiple_of(128)
        && plan.tile_k.is_multiple_of(4 * blk_size)
        && req.m > 0
        && req.n > 0
        && req.k > 0
}

/// Whether a kernel gradient's rows lie MN-major in its stages on Blackwell (`tgmm_mn_rows`, of a type `tcgen05` reads so,
/// `mn_major_reads_dtype` or `SwizzleMode::None` 16B-atom TF32), by TMA or copied, whatever table gathers them.
pub fn blackwell_tgmm_rows_mn(req: GemmPlanRequest) -> bool {
    tgmm_mn_rows(req)
        && (mn_major_reads_dtype(NvidiaIsaFamily::BlackwellTcgen05Tmem, req.dtype)
            || matches!(req.dtype, MmaDType::Tf32))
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
    let is_swiglu = epilogue.is_gated_packed();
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
    facts: NvidiaTargetFacts,
) -> Result<(), GemmPlanError> {
    check_gemm_dims_groups(req)?;
    check_gemm_grouped_caps(req)?;
    check_gemm_target_caps(req, facts)?;
    check_gemm_output_caps(req.output_dtype, facts.supports_fp8, facts.supports_fp4)?;
    check_gemm_epilogue_and_acc(req)?;
    let out_cols = if req.epilogue.is_gated_packed() {
        req.n / 2
    } else {
        req.n
    };
    check_gemm_block_quant_align(req.m, out_cols, req.output_dtype, req.tiled_scales)?;
    check_gemm_scale_mode(req, facts.family)?;
    Ok(())
}

fn swizzle_rank(s: SwizzleMode) -> u32 {
    match s {
        SwizzleMode::None => 0,
        SwizzleMode::B32 => 1,
        SwizzleMode::B64 => 2,
        SwizzleMode::B128 => 3,
    }
}

fn min_swizzle_mode(a: SwizzleMode, b: SwizzleMode) -> SwizzleMode {
    if swizzle_rank(a) <= swizzle_rank(b) { a } else { b }
}

/// Derives the `Tcgen05Rings64` 2D stream swizzle for a 64-row Blackwell `tcgen05` operand whose
/// `extent` splits across two lane groups (`half = extent / 2`), each reading whole swizzle tiles
/// (e.g. 192 BF16 columns -> 96-column halves = 192 B -> `SwizzleMode::B64`, not `B128`).
pub fn derive_tcgen05_halves_swizzle(dtype: MmaDType, extent: u32) -> SwizzleMode {
    let half = extent / 2;
    let half_bytes = match dtype.checked_tile_bytes(half) {
        Some(v) => v,
        None => return SwizzleMode::None,
    };
    if half_bytes >= 128 && half_bytes.is_multiple_of(128) {
        SwizzleMode::B128
    } else if half_bytes >= 64 && half_bytes.is_multiple_of(64) {
        SwizzleMode::B64
    } else if half_bytes >= 32 && half_bytes.is_multiple_of(32) {
        SwizzleMode::B32
    } else {
        SwizzleMode::None
    }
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

/// Tile-aware GEMM TMA swizzle derivation honoring `Tcgen05Rings64` `halves_swizzle` for 64-row
/// Blackwell `tcgen05` products (`local_m == 64` caps swizzle so both `tile_k` and `tile_n`
/// halves divide whole swizzle units).
pub fn derive_gemm_swizzle_for_tile(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    local_m: u32,
    tile_n: u32,
    tile_k: u32,
) -> SwizzleMode {
    let base = derive_gemm_swizzle(family, dtype, tile_k);
    if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && local_m == 64 {
        let hk = derive_tcgen05_halves_swizzle(dtype, tile_k);
        let hn = derive_tcgen05_halves_swizzle(dtype, tile_n);
        min_swizzle_mode(base, min_swizzle_mode(hk, hn))
    } else {
        base
    }
}

/// Returns true iff `(family, dtype, tile_k, swizzle)` satisfies the TMA / tensor-core SMEM
/// core-matrix descriptor contract (`tma::check_tma_swizzle_row`): on Hopper WGMMA and Blackwell
/// DC `tcgen05`, `SwizzleMode::None` uses 16-byte core-matrix rows (`SBO = 128B`), so
/// `k_row_bytes > 16` requires an explicit swizzle (`B32`/`B64`/`B128`).
pub fn gemm_tma_swizzle_legal(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    tile_k: u32,
    swizzle: SwizzleMode,
) -> bool {
    if !matches!(
        family,
        NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem
    ) {
        return true;
    }
    if !matches!(swizzle, SwizzleMode::None) {
        return true;
    }
    match dtype.checked_tile_bytes(tile_k) {
        Some(b) => b <= 16,
        None => false,
    }
}

/// Whether `family`'s tensor cores read `dtype` from a stage MN-major (N-minor for B): `wgmma` only BF16 and F16, and
/// `tcgen05` nothing of 4 bits, and TF32 only swizzled in pieces of 32 bytes (PTX ISA 9.7.18.10.1), while all stages have
/// pieces of 16.
pub const fn mn_major_reads_dtype(family: NvidiaIsaFamily, dtype: MmaDType) -> bool {
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            matches!(dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::F8E4M3 | MmaDType::F8E5M2)
        }
        NvidiaIsaFamily::HopperWgmmaTma => matches!(dtype, MmaDType::Bf16 | MmaDType::F16),
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => false,
    }
}

/// How B lies in a stage where the tensor cores read it N-minor, `box_n` columns wide, beside an A of `swizzle`.
/// `None` where they cannot, and it has to lie K-minor (`mn_major_reads_dtype`); neither reads rows that are not whole
/// pieces of 16 bytes.
pub fn gemm_n_minor_swizzle(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    box_n: u32,
    swizzle: SwizzleMode,
) -> Option<SwizzleMode> {
    if !mn_major_reads_dtype(family, dtype) || !gemm_row_stride_tma_aligned(dtype, box_n) {
        return None;
    }
    Some(min_swizzle_mode(swizzle, derive_gemm_swizzle(family, dtype, box_n)))
}

fn derive_gemm_tile_k(
    req: GemmPlanRequest,
    family: NvidiaIsaFamily,
) -> Result<u32, GemmPlanError> {
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let is_fp8 = matches!(req.dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2);
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let red_k = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        req.m
    } else {
        req.k
    };
    let tile_k = if req.requested_tile_k > 0 {
        req.requested_tile_k
    } else if has_step_scales {
        128
    } else if is_fp4 {
        if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
            && matches!(
                req.kind,
                GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
            )
            && red_k >= 256
        {
            256
        } else if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && red_k >= 128 {
            128
        } else {
            64
        }
    } else if is_fp8 {
        if red_k >= 128
            && (!matches!(req.kind, GemmKernelKind::GroupedTgmm)
                || matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8))
        {
            128
        } else {
            64
        }
    } else if matches!(
        req.kind,
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
    ) && matches!(
        family,
        NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
    ) && matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16)
    {
        if red_k >= 64 {
            64
        } else if red_k > 16 {
            32
        } else {
            16
        }
    } else if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        if matches!(
            family,
            NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
        ) && red_k >= 64
        {
            64
        } else {
            32
        }
    } else if red_k >= 64 {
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
    if !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && (matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8)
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

fn is_block_scaled_dense_pairable(req: GemmPlanRequest) -> bool {
    if !matches!(
        req.kind,
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
    ) {
        return false;
    }
    if matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    ) {
        return true;
    }
    req.dtype.is_block_scaled_fp4()
}

fn is_odd_64_dense_m(req: GemmPlanRequest) -> bool {
    if !matches!(req.kind, GemmKernelKind::Dense) {
        return false;
    }
    if !matches!(req.scale_mode, GemmScaleMode::None) {
        return false;
    }
    if req.dtype.is_block_scaled_fp4() {
        return false;
    }
    if req.m < 256 {
        return false;
    }
    if req.m >= 512 {
        return false;
    }
    if !req.m.is_multiple_of(64) {
        return false;
    }
    !req.m.is_multiple_of(128)
}

fn is_dense_odd_half_n(req: GemmPlanRequest, eff_n: u32, min_1cta_tn: u32) -> bool {
    if !matches!(req.kind, GemmKernelKind::Dense) {
        return false;
    }
    if !matches!(req.scale_mode, GemmScaleMode::None) {
        return false;
    }
    if req.dtype.is_block_scaled_fp4() {
        return false;
    }
    if req.epilogue.is_gated_packed() || min_1cta_tn != 0 {
        return false;
    }
    if eff_n <= 128 {
        return false;
    }
    if eff_n > 512 {
        return false;
    }
    if eff_n.is_multiple_of(128) || !eff_n.is_multiple_of(2) {
        return false;
    }
    (eff_n / 2).is_multiple_of(16)
}

fn is_unscaled_plain(req: GemmPlanRequest, min_1cta_tn: u32) -> bool {
    if !matches!(
        req.kind,
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
    ) {
        return false;
    }
    if !matches!(req.scale_mode, GemmScaleMode::None) {
        return false;
    }
    if req.epilogue.is_gated_packed() {
        return false;
    }
    if req.output_dtype.is_block_quant() {
        return false;
    }
    min_1cta_tn == 0
}

fn is_dense_2cta_256n(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    eff_m: u32,
    eff_n: u32,
    min_1cta_tn: u32,
) -> bool {
    let is_dense = matches!(req.kind, GemmKernelKind::Dense);
    if !is_dense && !is_block_scaled_dense_pairable(req) {
        return false;
    }
    if !facts.supports_cta_group_2
        || blackwell_max_active_clusters(facts.multiprocessors, 2) == 0
    {
        return false;
    }
    let is_step = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    if is_step {
        return false;
    }
    if req.epilogue.is_gated_packed() {
        return false;
    }
    if min_1cta_tn != 0 {
        return false;
    }
    if eff_m < 256 {
        return false;
    }
    if eff_n < 256 {
        return false;
    }
    if is_block_scaled_dense_pairable(req) {
        return true;
    }
    if eff_n < 512 {
        return false;
    }
    if is_odd_64_dense_m(req) {
        return false;
    }
    let tm = ((eff_m - 1) / 256 + 1) as u64;
    let tn = ((eff_n - 1) / 256 + 1) as u64;
    let clusters = (facts.multiprocessors / 2) as u64;
    if clusters == 0 {
        return false;
    }
    tm * tn >= clusters
}

fn blackwell_scale_and_m_pairable(req: GemmPlanRequest, tile_n: u32) -> bool {
    if matches!(req.scale_mode, GemmScaleMode::StepScales1x128) && tile_n > 128 {
        return false;
    }
    let needs_bs_pair = !matches!(
        req.scale_mode,
        GemmScaleMode::None | GemmScaleMode::StepScales1x128
    ) || req.dtype.is_block_scaled_fp4();
    if needs_bs_pair && !is_block_scaled_dense_pairable(req) {
        return false;
    }
    !(req.requested_tile_m == 0 && is_odd_64_dense_m(req))
}

fn blackwell_can_pair(req: GemmPlanRequest, facts: NvidiaTargetFacts, tile_n: u32) -> bool {
    if !matches!(
        req.kind,
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
    ) {
        return false;
    }
    if !facts.supports_cta_group_2
        || blackwell_max_active_clusters(facts.multiprocessors, 2) == 0
    {
        return false;
    }
    let clc_blocked = req.uses_clc && !matches!(req.kind, GemmKernelKind::Dense);
    if clc_blocked || !blackwell_scale_and_m_pairable(req, tile_n) {
        return false;
    }
    if tile_n < 32 || !tile_n.is_multiple_of(16) {
        return false;
    }
    let min_2cta_tn = bq_min_tile_n(req.epilogue, req.output_dtype, false, true);
    if min_2cta_tn > 0 && !tile_n.is_multiple_of(min_2cta_tn) {
        return false;
    }
    if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        req.n >= 129
    } else if matches!(req.kind, GemmKernelKind::GroupedGmm) {
        req.groups > 0 && (req.m / req.groups) >= 129
    } else {
        req.m >= 129
    }
}

fn blackwell_select_raw_tile(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> (u32, u32, u32) {
    let needs_m128 = req.dtype.is_block_scaled_fp4()
        || matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let bs_pairable = is_block_scaled_dense_pairable(req);
    let is_step_scaled = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let min_1cta_tn = bq_min_tile_n(req.epilogue, req.output_dtype, false, false);
    let min_2cta_tn = bq_min_tile_n(req.epilogue, req.output_dtype, false, true);
    let min_def_tn = if req.requested_tile_m == 256 {
        min_2cta_tn
    } else {
        min_1cta_tn
    };
    let tn_def = if bs_pairable && req.requested_tile_m == 256 && req.n >= 256 {
        256
    } else if req.n >= 128 {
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
        let clc_ok = !req.uses_clc || matches!(req.kind, GemmKernelKind::Dense);
        let cg_req = if matches!(
            req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
        )
            && req.requested_tile_m == 256
            && clc_ok
            && (!is_step_scaled || tn <= 128)
            && (!needs_m128 || bs_pairable)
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
    let eff_m = hopper_tile_rows(req);
    let eff_n = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        req.k
    } else {
        req.n
    };
    let plain_unscaled = is_unscaled_plain(req, min_1cta_tn);
    // A kernel gradient whose unscaled rows lie MN-major in its stages (`tgmm_mn_rows`, of a type the tensor cores read
    // so), by TMA or copied, whatever table gathers them, multiplies one CTA's tiles of 128 by up to 256 columns, which
    // outrun a pair's 256 by 128; when `eff_n` slightly exceeds 256 (e.g. 260) and 256-wide tiles leave most SMs
    // idle, a 64-column B128 tile avoids doubling computed columns to 512 and increases pipeline depth and SM wave
    // coverage without multiplying A-replay once 256-wide tiles already saturate the device.
    let rows_lie = matches!(req.scale_mode, GemmScaleMode::None) && blackwell_tgmm_rows_mn(req);
    let rows_lie_tn = if eff_n >= 256 && !matches!(req.dtype, MmaDType::Tf32) {
        let pad256 = eff_n.div_ceil(256).saturating_mul(256);
        let pad64 = eff_n.div_ceil(64).saturating_mul(64);
        let tiles256 = eff_m.div_ceil(128).saturating_mul(eff_n.div_ceil(256));
        if pad64.saturating_mul(5) <= pad256.saturating_mul(4)
            && tiles256.saturating_mul(2) < facts.multiprocessors
        {
            64
        } else {
            256
        }
    } else if eff_n >= 128 {
        128
    } else {
        64
    };
    let grp_wide_n = matches!(req.kind, GemmKernelKind::GroupedGmm)
        && plain_unscaled
        && eff_m >= 128
        && eff_n >= 256
        && ((eff_m.div_ceil(128) as u64).saturating_mul(eff_n.div_ceil(256) as u64)
            >= (facts.multiprocessors as u64));
    let eff_tn = if req.requested_tile_n > 0 {
        req.requested_tile_n
    } else if rows_lie && eff_n >= 128 {
        rows_lie_tn
    } else if is_dense_2cta_256n(req, facts, eff_m, eff_n, min_1cta_tn) || grp_wide_n {
        256
    } else if is_dense_odd_half_n(req, eff_n, min_1cta_tn) {
        eff_n / 2
    } else if eff_n >= 128 {
        128
    } else if plain_unscaled && eff_n <= 16 {
        16
    } else if plain_unscaled && eff_n <= 32 {
        32
    } else if min_1cta_tn > 64 {
        min_1cta_tn
    } else {
        64
    };
    let active_g = if req.m < req.groups { req.m } else { req.groups };
    let sparse_gmm_n128 = matches!(req.kind, GemmKernelKind::GroupedGmm)
        && plain_unscaled
        && req.groups > 1
        && eff_n >= 128
        && ((active_g as u64).saturating_mul((eff_n / 128) as u64) >= (facts.multiprocessors as u64));
    if !rows_lie && blackwell_can_pair(req, facts, eff_tn) {
        (256, eff_tn, 2)
    } else if is_odd_64_dense_m(req) || (rows_lie && eff_m < 128) {
        (64, eff_tn, 1)
    } else if eff_m >= 128 || needs_m128 || (plain_unscaled && (eff_tn < 64 || req.k < 64)) {
        (128, eff_tn, 1)
    } else if req.requested_tile_n > 0 {
        (64, eff_tn, 1)
    } else if min_1cta_tn > 64 {
        (64, min_1cta_tn, 1)
    } else if sparse_gmm_n128 {
        (64, 128, 1)
    } else {
        (64, 64, 1)
    }
}

/// Whether a Blackwell `tcgen05` tile uses Layout B (`cta_group::2`, `tile_m == 128`, `local_m == 64`):
/// warps `0..1` own local rows `0..63`, columns `0..N/2`, and warps `2..3` own local rows `0..63`,
/// columns `N/2..N`, occupying `N / 2` physical TMEM columns per turn (PTX 8.8 §9.7.16.10.5.2).
/// Maximum concurrent clusters of size `cluster_ctas` on `sms` Blackwell SMs:
/// uses measured GPC-aligned residency for 148-SM B200/B300 (`NV/Arch/B200.lean`: 74 pairs,
/// 33 four-CTA clusters, 15 eight-CTA clusters) and exact geometric `sms / cluster_ctas` on
/// unmeasured SM counts.
pub const fn blackwell_max_active_clusters(sms: u32, cluster_ctas: u32) -> u32 {
    if cluster_ctas == 0 || sms < cluster_ctas {
        return 0;
    }
    if sms == 148 {
        return match cluster_ctas {
            4 => 33,
            8 => 15,
            _ => sms / cluster_ctas,
        };
    }
    sms / cluster_ctas
}

pub const fn blackwell_a_mcast_peers_of(
    exec_family: NvidiaIsaFamily,
    cta_group: u32,
    cluster_ctas: u32,
) -> u32 {
    if matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && cta_group == 2
        && cluster_ctas == 4
    {
        2
    } else {
        1
    }
}

pub const fn blackwell_is_layout_b(
    exec_family: NvidiaIsaFamily,
    tile_m: u32,
    cta_group: u32,
) -> bool {
    matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && cta_group == 2
        && tile_m == 128
}

fn blackwell_dc_max_tile_n(req: GemmPlanRequest, facts: NvidiaTargetFacts) -> u32 {
    if matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
        128
    } else if blackwell_dense_wide_n_eligible(req, facts, 1)
        && (req.requested_tile_n == 384 || req.requested_tile_n == 512)
        && (req.requested_tile_m == 0 || req.requested_tile_m == 256)
    {
        512
    } else {
        256
    }
}

fn blackwell_dc_tile_n_valid(
    tm: u32,
    tn: u32,
    raw_cg: u32,
    max_tn: u32,
    dtype: MmaDType,
) -> bool {
    if tn == 0 || tn > max_tn {
        return false;
    }
    tn <= 256 || crate::codegen::legalize::blackwell_wide_n_tile_valid(raw_cg == 2, tm, tn, dtype)
}

fn derive_blackwell_dc_tile_cluster(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    requested_cluster: u32,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    let needs_m128 = req.dtype.is_block_scaled_fp4()
        || matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    // Only `StepScales1x128` holds `tile_n` live FP32 accumulators in registers; block-scaled
    // MXFP8/NVFP4 accumulate in TMEM and stage up to 8 B-scale columns (`tile_n <= 256`).
    let max_tn = blackwell_dc_max_tile_n(req, facts);
    let (tm, tn, raw_cg) = blackwell_select_raw_tile(req, facts);
    if !blackwell_dc_tile_n_valid(tm, tn, raw_cg, max_tn, req.dtype) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let min_2cta_tn = bq_min_tile_n(req.epilogue, req.output_dtype, false, true);
    let layout_b_ok = tm == 128
        && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
        && !needs_m128
        && !matches!(req.scale_mode, GemmScaleMode::StepScales1x128)
        && (!req.uses_clc || req.kind.is_dense())
        && tn >= 16
        && tn.is_multiple_of(16)
        && (min_2cta_tn == 0 || tn.is_multiple_of(min_2cta_tn));
    let (cg, cluster_ctas) = if requested_cluster == 4 {
        let mcast_4_ok = req.kind.is_dense()
            && req.persistent
            && !req.uses_clc
            && !needs_m128
            && !matches!(req.scale_mode, GemmScaleMode::StepScales1x128)
            && (raw_cg == 2 || layout_b_ok)
            && req.m >= tm
            && req.n.div_ceil(tn) >= 2
            && facts.portable_cluster_ctas >= 4
            && blackwell_max_active_clusters(facts.multiprocessors, 4) >= 1;
        if mcast_4_ok {
            (2, 4)
        } else {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    } else if requested_cluster == 2 {
        if raw_cg == 2 || layout_b_ok {
            (2, 2)
        } else {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    } else if requested_cluster == 1 {
        if raw_cg == 1 {
            (1, 1)
        } else {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    } else if requested_cluster > 2 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    } else {
        (raw_cg, raw_cg)
    };
    if cluster_ctas > 1
        && blackwell_max_active_clusters(facts.multiprocessors, cluster_ctas) == 0
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let local_m = tm / cg;
    let valid_lm = local_m == 128 || (local_m == 64 && !needs_m128);
    let n_align = if cg == 2 { 16 } else { 8 };
    if !valid_lm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !tn.is_multiple_of(n_align) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok((tm, tn, cg, cluster_ctas, 1, false))
}

/// The rows a Hopper tile holds at most: a kernel gradient's output rows (`N`), a grouped product's rows of one group,
/// as many as the call's rows share out among its groups, any other product's rows.
pub(crate) fn hopper_tile_rows(req: GemmPlanRequest) -> u32 {
    match req.kind {
        GemmKernelKind::GroupedTgmm => req.n,
        GemmKernelKind::GroupedGmm => {
            if req.groups > 1 {
                req.m.div_ceil(req.groups)
            } else {
                req.m
            }
        }
        _ => req.m,
    }
}

fn hopper_select_raw_tile(req: GemmPlanRequest, facts: NvidiaTargetFacts) -> (u32, u32) {
    let eff_m = hopper_tile_rows(req);
    let eff_n = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        req.k
    } else {
        req.n
    };
    let tm = if req.requested_tile_m > 0 {
        req.requested_tile_m
    } else if eff_m >= 128 {
        128
    } else {
        64
    };
    let tgmm_wide_n = matches!(req.kind, GemmKernelKind::GroupedTgmm)
        && !req.scale_mode.is_per_step()
        && !req.output_dtype.is_block_quant()
        && eff_m >= 128
        && eff_n >= 256
        && {
            let sms = facts.multiprocessors as u64;
            let tiles_256 = (eff_m.div_ceil(128) as u64)
                .saturating_mul(eff_n.div_ceil(256) as u64)
                .saturating_mul(req.groups as u64);
            let tiles_128 = (eff_m.div_ceil(128) as u64)
                .saturating_mul(eff_n.div_ceil(128) as u64)
                .saturating_mul(req.groups as u64);
            tiles_256 >= sms || tiles_128 > sms
        };
    let hopper_plain_unscaled = is_unscaled_plain(req, 0);
    let tn = if req.requested_tile_n > 0 {
        req.requested_tile_n
    } else if tgmm_wide_n {
        256
    } else if eff_n >= 128 {
        128
    } else if hopper_plain_unscaled && eff_n <= 16 {
        16
    } else if hopper_plain_unscaled && eff_n <= 32 {
        32
    } else {
        64
    };
    (tm, tn)
}

/// Whether a CTA's two consumer warpgroups take turns on tiles of their own, 64 rows each (ping-pong), rather than
/// split one tile's 128 rows between them: a persistent dense product's own plan on a family that ping-pongs. A tile
/// whose 128 rows are asked for (`requested_tile_m`, as CM02 asks for each candidate it prices) is that tile, both
/// warpgroups multiplying it at once and reading its columns of B once for both, not two tiles of half its rows.
fn hopper_uses_pingpong(req: GemmPlanRequest, facts: NvidiaTargetFacts, cwg: u32) -> bool {
    if !facts.supports_pingpong {
        return false;
    }
    if !(req.persistent || req.uses_clc) {
        return false;
    }
    if cwg != 2 {
        return false;
    }
    if req.requested_tile_m == 128 {
        return false;
    }
    matches!(req.kind, GemmKernelKind::Dense)
}

pub(crate) fn hopper_cluster_ctas(req: GemmPlanRequest, facts: NvidiaTargetFacts, tm: u32) -> u32 {
    if tm == 256
        && matches!(req.kind, GemmKernelKind::Dense)
        && (req.persistent || req.uses_clc)
        && !req.uses_clc
        && facts.multiprocessors >= 2
    {
        2
    } else {
        1
    }
}

/// Whether `plan` uses Hopper's persistent 2×1 cluster B-multicast schedule (splitting `tile_m`
/// across 2 CTAs and hardware-multicasting B). Non-persistent legacy `codegen_emit_gemm_ptx`
/// launches with `cluster_ctas > 1` keep CTAs independent with distinct N tiles.
pub(crate) const fn hopper_mcast_2x1(plan: &GemmLaunchPlan) -> bool {
    matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma)
        && plan.persistent
        && plan.cluster_ctas > 1
}

fn derive_hopper_tile(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    let (tm, tn) = hopper_select_raw_tile(req, facts);
    let cluster = hopper_cluster_ctas(req, facts, tm);
    let local_tm = tm / cluster;
    if local_tm == 0 || local_tm > 128 || !local_tm.is_multiple_of(64) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let n_align = if req.epilogue.is_gated_packed() {
        16
    } else {
        8
    };
    if tn == 0 || tn > 256 || !tn.is_multiple_of(n_align) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let cwg = local_tm / 64;
    let pp = if cluster > 1 {
        false
    } else {
        hopper_uses_pingpong(req, facts, cwg)
    };
    let eff_tm = if pp { 64 } else { tm };
    Ok((eff_tm, tn, 1, cluster, cwg, pp))
}

/// Warp grid `(warps_m, warps_n)` for `AmpereAdaMmaSync` / `BlackwellConsumerMmaTma`:
/// - `warpgroups >= 2` (8 warps, 256 threads): `(2, 4)` when `tile_n > tile_m` and divisible,
///   else `(4, 2)` when divisible (halving per-thread accumulator registers and doubling warp occupancy).
/// - `warpgroups == 1` (4 warps, 128 threads): `(2, 2)`.
pub const fn mma_sync_warp_grid(tile_m: u32, tile_n: u32, warpgroups: u32) -> (u32, u32) {
    if warpgroups >= 2 {
        let ok_2x4 =
            tile_m >= 32 && tile_m.is_multiple_of(32) && tile_n >= 32 && tile_n.is_multiple_of(32);
        let ok_4x2 =
            tile_m >= 64 && tile_m.is_multiple_of(64) && tile_n >= 16 && tile_n.is_multiple_of(16);
        if tile_n > tile_m && ok_2x4 {
            (2, 4)
        } else if ok_4x2 {
            (4, 2)
        } else if ok_2x4 {
            (2, 4)
        } else {
            (2, 2)
        }
    } else {
        (2, 2)
    }
}

/// Number of warpgroups (`2` = 8 warps / 256 threads, or `1` = 4 warps / 128 threads) for
/// `AmpereAdaMmaSync` / `BlackwellConsumerMmaTma` tiles (`(tm, tn)`).
const fn mma_sync_warpgroups(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    tm: u32,
    tn: u32,
) -> u32 {
    if !req.kind.is_dense()
        || !matches!(exec_family, NvidiaIsaFamily::AmpereAdaMmaSync)
        || matches!(req.scale_mode, GemmScaleMode::StepScales1x128)
        || req.dtype.is_block_scaled_fp4()
        || (tm as u64).saturating_mul(tn as u64) < 64 * 64
    {
        return 1;
    }
    let (wm, wn) = mma_sync_warp_grid(tm, tn, 2);
    if wm.saturating_mul(wn) != 8 {
        return 1;
    }
    let warp_n = tn / wn;
    let is_gated = req.epilogue.is_gated_packed();
    let n_align_warp = if is_gated { 16 } else { 8 };
    if warp_n == 0 || !warp_n.is_multiple_of(n_align_warp) {
        return 1;
    }
    if req.output_dtype.is_block_quant() {
        let blk = if matches!(req.output_dtype, GemmOutputDType::NvFp4) { 16 } else { 32 };
        let seg = if is_gated { warp_n / 2 } else { warp_n };
        if seg == 0 || !seg.is_multiple_of(blk) {
            return 1;
        }
    }
    2
}

fn derive_mma_sync_tile(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let base_n_align: u32 = if req.epilogue.is_gated_packed() {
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
    let dense_ampere_wg2 = req.kind.is_dense()
        && matches!(exec_family, NvidiaIsaFamily::AmpereAdaMmaSync)
        && !has_step_scales
        && !is_fp4;
    let max_area: u64 = if has_step_scales {
        64 * 64
    } else if dense_ampere_wg2 {
        128 * 256
    } else if matches!(exec_family, NvidiaIsaFamily::BlackwellConsumerMmaTma) {
        192 * 128
    } else {
        128 * 128
    };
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
    let wg = mma_sync_warpgroups(req, exec_family, tm, tn);
    let wg_area: u64 = if has_step_scales {
        64 * 64
    } else if wg >= 2 {
        128 * 256
    } else if matches!(exec_family, NvidiaIsaFamily::BlackwellConsumerMmaTma) {
        192 * 128
    } else {
        128 * 128
    };
    if (tm as u64).saturating_mul(tn as u64) > wg_area {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok((tm, tn, 1, 1, wg, false))
}

fn derive_gemm_family_tile(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    derive_gemm_family_tile_cluster(req, exec_family, facts, 0)
}

fn derive_gemm_family_tile_cluster(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    requested_cluster: u32,
) -> Result<(u32, u32, u32, u32, u32, bool), GemmPlanError> {
    if matches!(req.kind, GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm)
        && matches!(
            exec_family,
            NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma
        )
    {
        if requested_cluster > 1 {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        return derive_mma_sync_tile(req, exec_family, facts);
    }
    match exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            derive_blackwell_dc_tile_cluster(req, facts, requested_cluster)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            let tile = derive_hopper_tile(req, facts)?;
            if requested_cluster > 0 && tile.3 != requested_cluster {
                return Err(GemmPlanError::TileUnsupportedOnFamily);
            }
            Ok(tile)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            if requested_cluster > 1 {
                return Err(GemmPlanError::TileUnsupportedOnFamily);
            }
            derive_mma_sync_tile(req, exec_family, facts)
        }
    }
}

fn check_gemm_block_quant_tile(
    req: GemmPlanRequest,
    family: NvidiaIsaFamily,
    tile_m: u32,
    tile_n: u32,
    cta_group: u32,
    warpgroups: u32,
) -> Result<(), GemmPlanError> {
    if !req.kind.is_dense() || !req.output_dtype.is_block_quant() {
        return Ok(());
    }
    let is_swiglu = req.epilogue.is_gated_packed();
    let blk: u32 = if matches!(req.output_dtype, GemmOutputDType::NvFp4) {
        16
    } else {
        32
    };
    let seg_out_n = match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            if is_swiglu {
                (tile_n / cta_group) / 2
            } else if blackwell_is_layout_b(family, tile_m, cta_group) {
                tile_n / 2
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
            let (_, wn) = mma_sync_warp_grid(tile_m, tile_n, warpgroups);
            let warp_n = tile_n / wn;
            if is_swiglu {
                warp_n / 2
            } else {
                warp_n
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
    if !plan.uses_tma && !plan.b_uses_tma {
        return (0, 0);
    }
    derive_gemm_box_mn(plan, epilogue)
}

/// Rows of A and of B that lie together in a stage, whoever loads them: a CTA's part of a pair's tile, and one half
/// of a gated B.
/// Rows of A each CTA in a cluster holds (`tile_m / cluster_ctas` on Hopper 2×1 B-multicast,
/// else `tile_m / cta_group`).
#[allow(clippy::manual_checked_ops)]
pub const fn gemm_local_m(
    exec_family: NvidiaIsaFamily,
    tile_m: u32,
    cta_group: u32,
    cluster_ctas: u32,
) -> u32 {
    let div = if matches!(exec_family, NvidiaIsaFamily::HopperWgmmaTma) && cluster_ctas >= 2 {
        cluster_ctas
    } else {
        cta_group
    };
    if div == 0 { tile_m } else { tile_m / div }
}

/// Single source of truth for B's 2D TMA box rows (`N` extent per TMA copy), shared between
/// Stage 4 (`derive_gemm_box_mn`) and legacy `emit_gemm_ptx`.
pub const fn gemm_b_box_n(
    family: NvidiaIsaFamily,
    cta_group: u32,
    tile_m: u32,
    tile_n: u32,
    epilogue: GemmEpilogue,
) -> u32 {
    let local_n = tile_n / cta_group;
    if epilogue.is_gated_packed() {
        match family {
            NvidiaIsaFamily::BlackwellConsumerMmaTma => tile_n / 4,
            _ => local_n / 2,
        }
    } else if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && cta_group == 2
        && tile_m == 256
        && tile_n > 256
    {
        if tile_n == 384 { 64 } else { 128 }
    } else {
        local_n
    }
}

pub const fn derive_gemm_box_mn(plan: GemmLaunchPlan, epilogue: GemmEpilogue) -> (u32, u32) {
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let box_m = if hopper_mcast_2x1(&plan) {
        plan.tile_m / plan.cluster_ctas
    } else {
        plan.tile_m / cta_group
    };
    let box_n = gemm_b_box_n(plan.family, cta_group, plan.tile_m, plan.tile_n, epilogue);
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
        let aligned = blackwell_max_active_clusters(base_sms, cluster_ctas) * cluster_ctas;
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

/// Whether a vector's block may take `block_k` steps of 16 columns: at most 256, in whole runs of 16, or of the 32 that
/// share an MX FP8 scale. No other width is written.
fn gemv_takes_tile(req: GemmPlanRequest, block_k: u32) -> bool {
    if block_k > 256 {
        return false;
    }
    let mx = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8);
    let run = if mx { 32 } else { 16 };
    (req.requested_tile_n == 0 || req.requested_tile_n == 16)
        && block_k >= 16
        && block_k.is_multiple_of(run)
}

/// Blocks a vector product starts: one for each split of each tile, and one for each 128 columns of a row to merge them.
fn gemv_active_ctas(req: GemmPlanRequest, out_n: u32, tiles: u64, splits: u32) -> u32 {
    let blocks = if req.kind.is_gemv_merge() {
        (req.m as u64) * (((out_n - 1) / 128 + 1) as u64)
    } else {
        tiles.saturating_mul(splits as u64)
    };
    if blocks > (u32::MAX as u64) {
        u32::MAX
    } else {
        blocks as u32
    }
}

/// Threads of a vector product's block: two warps.
pub const GEMV_THREADS: u32 = 64;

/// Rows a vector product's block multiplies, so each of its matrix's loads feeds them all: 16 or 32 (one or two m16
/// fragments of `mma.sync`, those asked for), where the matrix is one dense one of the rows' own type (bf16 or f16),
/// its depth whole 16-byte words and its steps whole 64-element runs (each lane's 8-element words of a run in the
/// fragments' order); else, or where one is asked for, 1, a row a block on the FMA lanes: each row's own expert's
/// matrix, f32 rows, or a matrix made from stored codes.
pub fn gemv_rows(req: GemmPlanRequest, block_k: u32) -> u32 {
    let one_matrix = !matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let own_type = matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16);
    let unscaled = matches!(req.scale_mode, GemmScaleMode::None);
    let whole_words = req.k.is_multiple_of(8) && block_k.is_multiple_of(64);
    if req.requested_tile_m == 1 || req.groups != 1 || !(one_matrix && own_type && unscaled && whole_words) {
        1
    } else if req.requested_tile_m > 0 {
        req.requested_tile_m
    } else if req.m > 16 {
        32
    } else {
        16
    }
}

/// Whether a vector product's block multiplies `rows` rows: 1, 16 or 32, and those asked for where any are.
pub const fn gemv_rows_hold(req: GemmPlanRequest, rows: u32) -> bool {
    if rows != 1 && rows != 16 && rows != 32 {
        false
    } else {
        req.requested_tile_m == 0 || req.requested_tile_m == rows
    }
}

/// Columns of a vector product's block: 16 on the FMA lanes; on the tensor cores four m16n8 fragments a warp, or two
/// of a gated pair's gates beside their two of its ups.
pub const fn gemv_tile_n(rows: u32, paired: bool) -> u32 {
    if rows == 1 {
        16
    } else if paired {
        32
    } else {
        64
    }
}

/// Registers a vector product's thread holds: its step's loads (the matrix's 16-byte words for each of its columns, and
/// on the tensor cores the rows' fragments), its sums, its rows' 64-bit addresses, and 40 for bounds, steps and the
/// epilogue.
pub const fn gemv_registers(rows: u32, block_k: u32, scale: GemmScaleMode) -> u32 {
    if rows == 1 {
        // Four matrix rows (two gates plus two ups when paired). Quantized loads keep
        // four words of codes or decoded pairs, two addresses, scale, block sum and final sum per row,
        // with four words of X unpacked into eight FP32 values across the rows.
        match scale {
            GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8
            | GemmScaleMode::BlockScaledNvFp4 | GemmScaleMode::WeightOnlyNvFp4 => 4 * (4 + 4 + 3) + 4 + 8 + 40,
            GemmScaleMode::None | GemmScaleMode::StepScales1x128 => 4 * (4 + 2 + 1) + 4 + 40,
        }
    } else {
        // Four fragments of W a warp, 8 words each a 64-element run and an address each; two rows of each m16
        // fragment's X, 8 words each a run and an address each; four sums of each fragment of each m16 fragment.
        let runs = block_k / 64;
        let fragments = rows / 16;
        32 * runs + 8 + 16 * fragments * runs + 4 * fragments + 16 * fragments + 40
    }
}

/// Blocks of `threads` threads of `registers` registers each (both above 0) that a multiprocessor holds at once: as many
/// as its threads allow, and its registers, at least one.
pub fn gemv_resident(facts: NvidiaTargetFacts, threads: u32, registers: u32) -> u32 {
    let by_threads = facts.resident_threads / threads;
    let by_registers = facts.block_registers / threads.saturating_mul(registers);
    let resident = if by_threads < by_registers { by_threads } else { by_registers };
    if resident == 0 { 1 } else { resident }
}

/// A few rows times a matrix: blocks without shared memory, split along K where that is faster.
fn plan_splitk_gemv(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    let paired = req.epilogue.is_gated_packed();
    let out_n = if paired { req.n / 2 } else { req.n };
    // A gated pair's halves, and the tensor cores' lanes, take 64-element runs.
    let tensor = gemv_rows(req, 64) > 1;
    let block_k = if req.requested_tile_k > 0 {
        req.requested_tile_k
    } else if paired || tensor {
        64
    } else {
        128
    };
    if !gemv_takes_tile(req, block_k) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let threads_per_block: u32 = if req.kind.is_gemv_merge() { 128 } else { GEMV_THREADS };
    if threads_per_block > facts.max_threads_per_block {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    // A merge brings together the parts of the vector product it follows, so it plans that product's blocks.
    let rows = gemv_rows(req, block_k);
    if !gemv_rows_hold(req, rows) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let tile_n = gemv_tile_n(rows, paired);
    let n_tiles = (out_n - 1) / tile_n + 1;
    let row_tiles = (req.m - 1) / rows + 1;
    let k_steps = (req.k - 1) / block_k + 1;
    let tiles = (row_tiles as u64) * (n_tiles as u64);
    // As many blocks run at once as the multiprocessors hold. What one writes for the merge is less than a step loads.
    let resident = gemv_resident(facts, GEMV_THREADS, gemv_registers(rows, block_k, req.scale_mode));
    let splits = if req.requested_splits > 0 {
        req.requested_splits
    } else {
        split_parts(tiles, k_steps, 1, PARTS_MERGED_AT_ONCE, facts.multiprocessors.saturating_mul(resident))
    };
    if !launches_gemv(req, n_tiles, splits) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let active_ctas = gemv_active_ctas(req, out_n, tiles, splits);
    Ok(GemmLaunchPlan {
        family: facts.family,
        tile_m: rows,
        tile_n,
        tile_k: block_k,
        stages: 1,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        warpgroups: 1,
        threads_per_block,
        stage_stride_bytes: 0,
        smem_bytes: 0,
        tmem_columns: 0,
        tmem_turns: 1,
        grid_block_n: 1,
        pingpong: false,
        persistent: false,
        uses_clc: false,
        uses_tma: false,
        b_uses_tma: false,
        splits,
        swizzle: SwizzleMode::None,
        active_ctas,
    })
}

/// Exact SMEM scratch needed by `mma.sync` `LinearCe` to merge its two warp-N half summaries
/// (`2` halves × `20` bytes/row = `tile_m * 40` B, 1024B-aligned); `0` for all other kernels.
fn linear_ce_summary_scratch_bytes(
    kind: GemmKernelKind,
    exec_family: NvidiaIsaFamily,
    tile_m: u32,
) -> Result<u32, GemmPlanError> {
    if matches!(kind, GemmKernelKind::LinearCe)
        && matches!(
            exec_family,
            NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma
        )
    {
        let raw = match tile_m.checked_mul(40) {
            Some(v) => v,
            None => return Err(GemmPlanError::SmemBudgetExceeded),
        };
        match checked_align_up(raw, 1024) {
            Some(v) => Ok(v),
            None => Err(GemmPlanError::SmemBudgetExceeded),
        }
    } else {
        Ok(0)
    }
}

/// Parts a merge kernel loads at once. They come together, so it takes as many parts about as long as a step takes, which
/// waits for a load as well.
pub const PARTS_MERGED_AT_ONCE: u32 = 8;

/// Whether CUDA launches `x` by `y` by `z` blocks.
const fn can_launch(x: u64, y: u32, z: u32) -> bool {
    x <= CUDA_MAX_GRID_X as u64 && y <= CUDA_MAX_GRID_Y && z <= CUDA_MAX_GRID_Z
}

/// Whether a GEMV of `n_tiles` in `splits` parts can be launched, a block for each row, tile and part. A merge has parts
/// to bring together.
const fn launches_gemv(req: GemmPlanRequest, n_tiles: u32, splits: u32) -> bool {
    if splits == 1 && req.kind.is_gemv_merge() {
        false
    } else {
        can_launch(n_tiles as u64, req.m, splits)
    }
}

/// Whether a kernel can number `splits` parts of each of `tiles` tiles: along one axis of a launch, and all in 32 bits.
fn numbers_splits(tiles: u64, splits: u32) -> bool {
    splits <= CUDA_MAX_GRID_Z && tiles.saturating_mul(splits as u64) <= u32::MAX as u64
}

/// Whether parts of K may be summed by different blocks, which add to an FP32 output that a launch of its own has
/// zeroed, or the caller has filled.
fn gemm_splits_k(req: GemmPlanRequest, _exec_family: NvidiaIsaFamily) -> bool {
    if !matches!(req.output_dtype, GemmOutputDType::F32) || req.scale_mode.is_per_step() {
        return false;
    }
    req.kind.is_tgmm()
        || (req.kind.is_dense()
            && matches!(req.epilogue, GemmEpilogue::Plain)
            && !req.accumulate
            && !req.uses_clc)
}

/// Splits of K, those asked for or those that take the least time, and the blocks that are at work with them.
#[allow(clippy::too_many_arguments)]
fn derive_plan_splits_and_ctas(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    cluster_ctas: u32,
    persistent: bool,
    tiles_m: u32,
    tiles_n: u32,
    k_tiles: u32,
    output_steps: u32,
    stage_split_cap: bool,
) -> Result<(u32, u32), GemmPlanError> {
    let outputs = (tiles_m as u64 * tiles_n as u64).saturating_mul(req.groups as u64);
    let may_split = gemm_splits_k(req, exec_family);
    let splits = if req.requested_splits > 0 {
        req.requested_splits
    } else if may_split {
        // Each group has its own share of the rows a `tgmm` sums over.
        let steps = if req.groups > 1 { (k_tiles - 1) / req.groups + 1 } else { k_tiles };
        let wave = blackwell_max_active_clusters(facts.multiprocessors, cluster_ctas);
        let cap_splits = stage_split_cap && req.requested_stages > 1;
        if cap_splits {
            let cap = if steps >= req.requested_stages {
                (steps - 1) / (req.requested_stages - 1)
            } else {
                1
            };
            split_parts_at_most(outputs, steps, output_steps, 0, wave, cap)
        } else {
            split_parts(outputs, steps, output_steps, 0, wave)
        }
    } else {
        1
    };
    let runs = splits == 1 || (may_split && numbers_splits(outputs, splits));
    if !runs {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let split_m = tiles_m.saturating_mul(splits);
    let active_ctas = derive_gemm_active_ctas(
        persistent,
        facts.multiprocessors,
        cluster_ctas,
        split_m,
        tiles_n,
    );
    Ok((splits, active_ctas))
}

/// Whether shortening the product's walk frees enough waves to cover
/// FP32 sums and their finish where only load steps are known. See
/// `derive_plan_splits_and_ctas` for the per-tile model.
pub(crate) fn finished_splits(req: GemmPlanRequest, plan: GemmLaunchPlan, facts: NvidiaTargetFacts) -> bool {
    let tiles_n = req.n.div_ceil(plan.tile_n * plan.blackwell_a_mcast_peers());
    let outputs = u64::from(req.m.div_ceil(plan.tile_m)) * u64::from(tiles_n);
    let steps = req.k.div_ceil(plan.tile_k);
    let output_steps = output_steps(req.dtype, plan.tile_m, plan.tile_n, plan.tile_k);
    finished_parts(outputs, steps, output_steps, blackwell_max_active_clusters(facts.multiprocessors, plan.cluster_ctas)) > 1
}

/// Whether a grouped `mma.sync` GEMM's copies run in a warpgroup of their own beside the one that multiplies: its
/// `cp.async` ring then streams a CTA's tiles one after another, never draining between them (row 19773).
pub const fn copies_beside(req: GemmPlanRequest, exec_family: NvidiaIsaFamily) -> bool {
    matches!(exec_family, NvidiaIsaFamily::AmpereAdaMmaSync)
        && matches!(req.kind, GemmKernelKind::GroupedGmm)
        && !req.scale_mode.is_weight_only()
}

/// Whether a Blackwell `tcgen05` kernel uses the 256-thread 3-role warp-specialized
/// `RingPipeline` (`warps 0..3` epilogue, `warp 4` TMA, `warp 5` MMA + `tcgen05.cp`,
/// `warps 6..7` gathered-A / coalesced-transpose / block-scale stager or idle).
pub const fn uses_blackwell_warp_spec(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    uses_tma: bool,
) -> bool {
    (matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(
            req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
        ))
        || (matches!(exec_family, NvidiaIsaFamily::BlackwellConsumerMmaTma)
            && uses_tma
            && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm))
}

/// Number of `tcgen05.cp.32x128b.warpx4` scale subtile slots staged per K-step on Blackwell
/// warp-specialized block-scaled kernels (`ceil(tile_k / 64)` for NVFP4, `ceil(tile_k / 128)` for MXFP8/MxFp4).
pub const fn block_scale_sf_slots(req: GemmPlanRequest, tile_k: u32) -> u32 {
    if matches!(req.scale_mode, GemmScaleMode::BlockScaledNvFp4)
        && matches!(req.dtype, MmaDType::NvFp4)
    {
        let slots = tile_k.div_ceil(64);
        if slots == 0 { 1 } else if slots > 128 { 128 } else { slots }
    } else if matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    ) {
        let slots = tile_k.div_ceil(128);
        if slots == 0 { 1 } else if slots > 128 { 128 } else { slots }
    } else {
        0
    }
}

/// Extra SMEM bytes per stage needed by warps 6..7 to stage 512 B `[32, 16]` scale blocks for
/// `tcgen05.cp.32x128b.warpx4` on Blackwell warp-specialized block-scaled kernels.
/// Number of 128-column B-scale chunks for `tile_n` (`ceil(tile_n / 128)` clamped to `1..=4`).
pub const fn block_scale_sfb_chunks(tile_n: u32) -> u32 {
    let raw = tile_n.div_ceil(128);
    if raw < 1 {
        1
    } else if raw > 4 {
        4
    } else {
        raw
    }
}

pub const fn block_scale_smem_bytes_per_stage(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    uses_tma: bool,
    tile_n: u32,
    tile_k: u32,
) -> u32 {
    if !uses_blackwell_warp_spec(req, exec_family, uses_tma) {
        return 0;
    }
    let slots = block_scale_sf_slots(req, tile_k);
    if slots == 0 {
        return 0;
    }
    let sfb_chunks = block_scale_sfb_chunks(tile_n);
    slots * (1 + sfb_chunks) * 512
}

/// Exact TMEM scale-factor columns needed per turn on Blackwell `tcgen05` block-scaled kernels
/// (enough for ALL `k_subtiles` simultaneously on NVFP4, eliminating per-subtile stalls).
pub const fn block_scale_tmem_cols(req: GemmPlanRequest, tile_n: u32, tile_k: u32) -> u32 {
    let needs = req.dtype.is_block_scaled_fp4()
        || matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    if !needs {
        return 0;
    }
    let sfb_chunks = block_scale_sfb_chunks(tile_n);
    let slots = block_scale_sf_slots(req, tile_k);
    let eff_slots = if slots == 0 { 1 } else { slots };
    eff_slots * (4 + 4 * sfb_chunks)
}

/// How an operand that TMA cannot load lies in global memory, which a stage's raw slot keeps (`gemm::staging`):
/// as elements of a type, or packed in 32-bit words, `words` of them for each `group` of its depths
/// (`gemm::hooked::Packing`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RawOperand {
    Elements(MmaDType),
    Packed { group: u32, words: u32 },
}

impl RawOperand {
    /// Bytes of a row's `inner` depths as they lie: its elements', or its whole groups' words, the one group a
    /// tile's depths lie in where they are fewer than a group's.
    pub fn row_bytes(self, inner: u32) -> Option<u32> {
        match self {
            RawOperand::Elements(dtype) => dtype.checked_tile_bytes(inner),
            RawOperand::Packed { group, words } => {
                if group == 0 {
                    return None;
                }
                if inner == 0 {
                    return None;
                }
                // The words a step of `inner` depths reads from wherever it starts: its own whole groups' where it
                // holds whole groups, one group's where it lies within one, else as many groups' as its depths reach
                // from a start as late as a group's last depth, `ceil((group - 1 + inner) / group)`.
                let (past_whole, past_one) = (inner % group, group % inner);
                if past_whole == 0 {
                    return packed_bytes(inner / group, words);
                }
                if past_one == 0 {
                    return packed_bytes(1, words);
                }
                match (group - 1).checked_mul(2) {
                    Some(slack) => match inner.checked_add(slack) {
                        Some(reach) => packed_bytes(reach / group, words),
                        None => None,
                    },
                    None => None,
                }
            }
        }
    }
}

/// Bytes of `groups` groups of `words` words each, or None past `u32`.
const fn packed_bytes(groups: u32, words: u32) -> Option<u32> {
    match groups.checked_mul(words) {
        Some(w) => w.checked_mul(4),
        None => None,
    }
}

/// Bytes a stage keeps for `rows` rows of `inner` depths that TMA cannot load, as they lie in global memory
/// (`gemm::staging`): each may start anywhere in its first 16 bytes, and four more say where.
pub fn raw_operand_bytes(raw: RawOperand, rows: u32, inner: u32) -> Result<u32, GemmPlanError> {
    let row_bytes = match raw.row_bytes(inner) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let kept = match checked_align_up(row_bytes, 16) {
        Some(v) => match v.checked_add(20) {
            Some(v) => v,
            None => return Err(GemmPlanError::SmemBudgetExceeded),
        },
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    match rows.checked_mul(kept) {
        Some(v) => Ok(v),
        None => Err(GemmPlanError::SmemBudgetExceeded),
    }
}

/// Bytes of a tile of `rows` rows of `inner` depths copied as it lies, rows back to back from the step's first
/// depth (an `mma.sync` stage's operand, `staging::emit_copy_rows`): its placed tile's where it lies as the
/// product's elements.
pub fn copy_bytes(raw: RawOperand, rows: u32, inner: u32) -> Result<u32, GemmPlanError> {
    let row_bytes = match raw.row_bytes(inner) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let bytes = match rows.checked_mul(row_bytes) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    match checked_align_up(bytes, 16) {
        Some(v) => Ok(v),
        None => Err(GemmPlanError::SmemBudgetExceeded),
    }
}

/// How a GEMM's operands lie in global memory, where threads read each through an element program
/// (`gemm::hooked::Read`) rather than as the product's own type: such an operand is staged, never loaded by TMA,
/// and so is a B that lies K-minor beside it (`GemmLaunchPlan::uses_tma`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmReads {
    pub a: Option<RawOperand>,
    pub b: Option<RawOperand>,
}

impl GemmReads {
    /// Both operands read as they lie, in the product's own type.
    pub const NONE: Self = Self { a: None, b: None };
}

/// Which operands TMA may load, by how far apart their rows start, whether B lies N-minor, and the types A's and
/// B's rows lie in global memory as, which a raw slot keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GemmRows {
    a_tma: bool,
    b_tma: bool,
    b_n_minor: bool,
    a_raw: RawOperand,
    b_raw: RawOperand,
}


/// Bytes a stage keeps beside its operands for a B that TMA cannot load.
#[allow(clippy::question_mark)]
fn raw_b_bytes(
    req: GemmPlanRequest,
    rows: GemmRows,
    local_n: u32,
    tile_k: u32,
) -> Result<u32, GemmPlanError> {
    if rows.b_tma {
        return Ok(0);
    }
    if !rows.b_n_minor {
        return raw_operand_bytes(rows.b_raw, local_n, tile_k);
    }
    if !req.epilogue.is_gated_packed() {
        return raw_operand_bytes(rows.b_raw, tile_k, local_n);
    }
    let half = raw_operand_bytes(rows.b_raw, tile_k, local_n / 2)?;
    match half.checked_mul(2) {
        Some(v) => Ok(v),
        None => Err(GemmPlanError::SmemBudgetExceeded),
    }
}

/// Bytes a stage keeps beside its operands for those TMA cannot load.
#[allow(clippy::question_mark)]
fn raw_stage_bytes(
    req: GemmPlanRequest,
    rows: GemmRows,
    local_m: u32,
    local_n: u32,
    tile_k: u32,
) -> Result<u32, GemmPlanError> {
    let b = raw_b_bytes(req, rows, local_n, tile_k)?;
    if rows.a_tma {
        return Ok(b);
    }
    let a = raw_operand_bytes(rows.a_raw, local_m, tile_k)?;
    match a.checked_add(b) {
        Some(v) => Ok(v),
        None => Err(GemmPlanError::SmemBudgetExceeded),
    }
}

/// Single-operand MN-major swizzle legality for non-block-scaled TGMM (pure helper without
/// closures so Aeneas extracts cleanly).
fn tgmm_mn_atom_swizzle(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    columns: u32,
) -> Option<SwizzleMode> {
    // PTX ISA §9.7.18.10.1 requires 128-byte swizzling with 32-byte atomicity (`B128_ATOM32B`)
    // for transposed (MN-major) TF32 in `tcgen05` (each atom = 128 B = 32 TF32 elements).
    // Narrower or non-32-aligned tiles cleanly fall back to `TgmmLoads::Transposed`.
    if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && matches!(dtype, MmaDType::Tf32) {
        return if columns >= 32 && columns.is_multiple_of(32) {
            Some(SwizzleMode::B128)
        } else {
            None
        };
    }
    match gemm_n_minor_swizzle(family, dtype, columns, SwizzleMode::B128) {
        Some(swizzle) if gemm_tma_swizzle_legal(family, dtype, columns, swizzle) => Some(swizzle),
        _ => None,
    }
}

/// Shared single source of truth for whether a non-block-scaled TGMM tile admits MN-major swizzled
/// atoms on `(a_cols, b_cols) = (tile_m / cta_group, tile_n / cta_group)`.
#[allow(clippy::manual_map)]
pub(crate) fn tgmm_mn_atom_swizzles(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    a_cols: u32,
    b_cols: u32,
) -> Option<(SwizzleMode, SwizzleMode)> {
    match tgmm_mn_atom_swizzle(family, dtype, a_cols) {
        Some(a) => match tgmm_mn_atom_swizzle(family, dtype, b_cols) {
            Some(b) => Some((a, b)),
            None => None,
        },
        None => None,
    }
}

/// How the operands of a tile lie in a stage: their swizzle, which of them TMA loads, and the bytes kept beside them for
/// the others. All of it depends on the tile's steps.
#[allow(clippy::question_mark)]
fn gemm_lay_rows(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    rows: GemmRows,
    tile: (u32, u32, u32, u32, u32),
) -> Result<(SwizzleMode, GemmRows, u32), GemmPlanError> {
    let (tile_m, tile_n, tile_k, cta_group, cluster_ctas) = tile;
    let local_m = gemm_local_m(exec_family, tile_m, cta_group, cluster_ctas);
    let local_n = tile_n / cta_group;
    let swizzle = gemm_stage_swizzle(req, exec_family, rows, local_m, tile_n, tile_k);
    let loaded = gemm_loaded_rows(req, exec_family, rows, tile_m / cta_group, local_n, tile_k, swizzle);
    let raw_bytes = gemm_raw_bytes(req, exec_family, loaded, local_m, local_n, tile_k)?;
    Ok((swizzle, loaded, raw_bytes))
}

/// The steps of a tile: what the request asks for, or as many as let two stages fit, together with the rows kept
/// beside them.
#[allow(clippy::question_mark)]
fn gemm_tile_k(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
    tile: (u32, u32, u32, u32),
) -> Result<u32, GemmPlanError> {
    let (tile_m, tile_n, cta_group, cluster_ctas) = tile;
    let tile_k = derive_gemm_tile_k(req, exec_family)?;
    let tile = (tile_m, tile_n, tile_k, cta_group, cluster_ctas);
    let (_, loaded, raw_bytes) = gemm_lay_rows(req, exec_family, rows, tile)?;
    if req.requested_tile_k > 0 || raw_bytes == 0 {
        return Ok(tile_k);
    }
    let probe = GemmPlanRequest { requested_stages: 0, ..req };
    match gemm_stages(probe, exec_family, facts, tile, 1, false, loaded, raw_bytes, 1, 0) {
        Ok(_) => Ok(tile_k),
        Err(_) => Ok(tile_k / 2),
    }
}

/// The family whose instructions multiply. Tensor cores multiply what is in shared memory, whoever loaded it. Only
/// `mma.sync` has a kernel of its own for operands that TMA does not load, which claims no tiles from others.
fn gemm_exec_family(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
) -> Result<NvidiaIsaFamily, GemmPlanError> {
    if is_tensor_core_family(facts.family) || rows.a_tma {
        Ok(facts.family)
    } else if req.uses_clc {
        Err(GemmPlanError::TileUnsupportedOnFamily)
    } else {
        Ok(NvidiaIsaFamily::AmpereAdaMmaSync)
    }
}

/// How operands lie in a stage. Those that threads put there lie as TMA would have put them, so they have its swizzle.
fn gemm_stage_swizzle(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    rows: GemmRows,
    local_m: u32,
    tile_n: u32,
    tile_k: u32,
) -> SwizzleMode {
    // A kernel gradient's MN-major operands lie each in its own columns' swizzle (`tgmm_operand_lies`), no stage's.
    if tgmm_mn_rows(req) {
        return SwizzleMode::None;
    }
    if rows.a_tma || stages_rows(req, exec_family) {
        derive_gemm_swizzle_for_tile(exec_family, req.dtype, local_m, tile_n, tile_k)
    } else {
        SwizzleMode::None
    }
}

/// Splits of K, blocks at work, tile columns walked together, and whether a Blackwell CTA can take
/// more than one TMEM turn.
fn gemm_grid(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile: (u32, u32, u32, u32, u32),
    persistent: bool,
    stage_split_cap: bool,
) -> Result<(u32, u32, u32, bool), GemmPlanError> {
    let (tile_m, tile_n, tile_k, cta_group, cluster_ctas) = tile;
    let is_tgmm = req.kind.is_tgmm();
    let (out_m, out_n, red_k) =
        if is_tgmm { (req.n, req.k, req.m) } else { (req.m, req.n, req.k) };
    let bw_a_peers = blackwell_a_mcast_peers_of(exec_family, cta_group, cluster_ctas);
    let tiles_m = (out_m - 1) / tile_m + 1;
    let tiles_n = ((out_n - 1) / tile_n + 1).div_ceil(bw_a_peers);
    let k_tiles = (red_k - 1) / tile_k + 1;
    let (splits, active_ctas) = derive_plan_splits_and_ctas(
        req,
        exec_family,
        facts,
        cluster_ctas,
        persistent,
        tiles_m,
        tiles_n,
        k_tiles,
        output_steps(req.dtype, tile_m, tile_n, tile_k),
        stage_split_cap,
    )?;
    // Blocks take a tile each, or as many as are at work share all tiles.
    let launches = if persistent && !req.uses_clc {
        can_launch(active_ctas as u64, 1, 1)
    } else {
        can_launch(tiles_n as u64 * cluster_ctas as u64, tiles_m, splits)
    };
    if !launches {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let band = if is_tgmm || req.kind.is_linear_ce() {
        1
    } else {
        let programs = blackwell_max_active_clusters(facts.multiprocessors, cluster_ctas);
        derive_planar_snake_band(
            (tile_m, tile_n * bw_a_peers),
            (tiles_m, tiles_n),
            programs,
            req.gather_mode,
        )
    };
    // Per-step scaling overlaps turns across K-steps, grouped/CLC kernels walk tiles dynamically,
    // and persistent dense kernels take turns only when total output tiles exceed launched clusters.
    let takes_turns = req.scale_mode.is_per_step()
        || req.kind.is_grouped()
        || req.uses_clc
        || (persistent
            && (tiles_m as u64)
                .saturating_mul(tiles_n as u64)
                .saturating_mul(splits as u64)
                > (active_ctas / cluster_ctas) as u64);
    Ok((splits, active_ctas, band, takes_turns))
}

/// Bytes a stage keeps for operands staged by threads: none where TMA loads them, and grouped `tgmm` and
/// `mma.sync` kernels put them in place at once.
fn gemm_raw_bytes(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    loaded: GemmRows,
    local_m: u32,
    local_n: u32,
    tile_k: u32,
) -> Result<u32, GemmPlanError> {
    if stages_rows(req, exec_family) {
        raw_stage_bytes(req, loaded, local_m, local_n, tile_k)
    } else {
        // An `mma.sync` stage's operands are their copies as they lie (`gemm_stages`), no raw slot beside them.
        Ok(0)
    }
}

/// Whether what TMA cannot load is staged as TMA would have put it, so that tensor cores read it as the rest.
pub(crate) const fn stages_rows(req: GemmPlanRequest, exec_family: NvidiaIsaFamily) -> bool {
    is_tensor_core_family(exec_family) && !req.kind.is_tgmm()
}

/// Families that multiply what lies in shared memory, whoever put it there.
const fn is_tensor_core_family(family: NvidiaIsaFamily) -> bool {
    matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma)
}

const fn tgmm_gather4_ok(exec_family: NvidiaIsaFamily, swz: SwizzleMode, tile_k: u32) -> bool {
    matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && !matches!(swz, SwizzleMode::None)
        && tile_k.is_multiple_of(4)
}

fn gemm_n_minor_box_n(exec_family: NvidiaIsaFamily, epilogue: GemmEpilogue, local_n: u32) -> u32 {
    if epilogue.is_gated_packed() {
        local_n / 2
    } else if matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && local_n == 192 {
        64
    } else if matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && local_n == 256 {
        128
    } else {
        local_n
    }
}

/// The operands of `rows` that TMA loads into a tile with `swizzle`. A TMA box is a row wide: where no swizzle fits
/// one, the row lies in pieces of 16 bytes, which only threads write.
fn gemm_loaded_rows(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    rows: GemmRows,
    tgmm_a_cols: u32,
    local_n: u32,
    tile_k: u32,
    swizzle: SwizzleMode,
) -> GemmRows {
    // Non-block-scaled TGMM uses TMA only when `(tile_m / cta_group, tile_n / cta_group)` admits
    // MN-major swizzled atoms (`tgmm_mn_atom_swizzles`) and supported reads; otherwise it falls
    // back to scalar `Transposed` staging with zero TMA descriptors.
    if tgmm_mn_rows(req) {
        let reads = GemmReads { a: Some(rows.a_raw), b: Some(rows.b_raw) };
        let atom_swz = if tgmm_mn_reads_supported(reads) {
            tgmm_mn_atom_swizzles(exec_family, req.dtype, tgmm_a_cols, local_n)
        } else {
            None
        };
        return match atom_swz {
            Some((a_swz, b_swz)) => {
                let gathers = tgmm_gathers(req.gather_mode);
                let g_a = gathers[0];
                let g_b = gathers[1];
                // XLA `StreamExecutor TmaDescriptor` does not encode `TmaSwizzle::B128Atom32B`
                // (`stage4_bridge.rs:966`), so Blackwell TF32 MN-major stages via 16B `cp.async.cg`.
                let tf32_atom32b = matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                    && matches!(req.dtype, MmaDType::Tf32);
                GemmRows {
                    a_tma: rows.a_tma
                        && !tf32_atom32b
                        && !matches!(a_swz, SwizzleMode::None)
                        && (!g_a || tgmm_gather4_ok(exec_family, a_swz, tile_k)),
                    b_tma: rows.b_tma
                        && !tf32_atom32b
                        && !matches!(b_swz, SwizzleMode::None)
                        && (!g_b || tgmm_gather4_ok(exec_family, b_swz, tile_k)),
                    ..rows
                }
            }
            None => GemmRows { a_tma: false, b_tma: false, ..rows },
        };
    }
    let box_fits = gemm_tma_swizzle_legal(exec_family, req.dtype, tile_k, swizzle);
    let b_tma = if !rows.b_tma {
        false
    } else if rows.b_n_minor {
        let box_n = gemm_n_minor_box_n(exec_family, req.epilogue, local_n);
        match gemm_n_minor_swizzle(exec_family, req.dtype, box_n, swizzle) {
            Some(b) => gemm_tma_swizzle_legal(exec_family, req.dtype, box_n, b),
            None => false,
        }
    } else {
        box_fits
    };
    // Gathered rows are copied straight to their place beside a B that TMA loads, and fetched beside one that is.
    let gathered = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let a_tma = rows.a_tma && box_fits && (b_tma || !gathered);
    GemmRows { a_tma, b_tma, ..rows }
}

/// Threads of a block: a warpgroup that loads and `warpgroups` that multiply on Hopper, warps of one task each on
/// Blackwell.
fn gemm_threads(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    warpgroups: u32,
    uses_tma: bool,
) -> Result<u32, GemmPlanError> {
    let threads = if matches!(exec_family, NvidiaIsaFamily::HopperWgmmaTma) {
        (1 + warpgroups) * 128
    } else if uses_blackwell_warp_spec(req, exec_family, uses_tma) || copies_beside(req, exec_family) {
        256
    } else {
        warpgroups * 128
    };
    if threads > facts.max_threads_per_block || threads > 1024 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok(threads)
}

/// Accumulators a block takes turns with, and the TMEM columns of all of them with their scales.
#[allow(clippy::question_mark, clippy::too_many_arguments)]
fn gemm_tmem(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    cta_group: u32,
    takes_turns: bool,
) -> Result<(u32, u32), GemmPlanError> {
    if !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        return Ok((1, 0));
    }
    let scale_columns = block_scale_tmem_cols(req, tile_n, tile_k);
    let acc_cols = if blackwell_is_layout_b(exec_family, tile_m, cta_group) {
        tile_n / 2
    } else {
        tile_n
    };
    // A block that runs at most one tile, all steps of it scaled alike, has nothing to take turns with.
    if takes_turns {
        derive_blackwell_tmem_turns_with_scales(acc_cols, scale_columns, facts.max_tmem_columns)
    } else {
        let single = single_turn_tmem_cols(acc_cols, scale_columns)?;
        if single > facts.max_tmem_columns {
            return Err(GemmPlanError::TmemBudgetExceeded);
        }
        Ok((1, single))
    }
}

const fn is_packed_raw(raw: RawOperand) -> bool {
    matches!(raw, RawOperand::Packed { .. })
}

const fn gemm_uses_mbarrier(exec_family: NvidiaIsaFamily, loaded: GemmRows) -> bool {
    matches!(
        exec_family,
        NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
    ) || (matches!(exec_family, NvidiaIsaFamily::BlackwellConsumerMmaTma)
        && loaded.a_tma
        && loaded.b_tma)
}

/// Whether the CTA's staged operand ring streams across persistent tiles instead of resetting to slot 0 per tile.
const fn ring_streams_across_tiles(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    persistent: bool,
    uses_mbarrier: bool,
) -> bool {
    persistent && (uses_mbarrier || copies_beside(req, exec_family))
}

/// Maximum stages a ring that resets at stage 0 per tile can ever occupy when a packed read
/// prologue pins `K = Fixed(req.k)` in `FormalKernelAbi`: `max(1, ceil(ceil(req.k / tile_k) / div))`
/// (with `div = splits` on Dense Split-K, else `1`) when `tile_k > 0`, the ring does NOT stream
/// across tiles (`!streams_across_tiles`, i.e. neither a persistent mbarrier ring nor a persistent
/// Ampere `copies_beside` streaming `WsRing`), the kernel is not `GroupedTgmm`, and either operand
/// is `RawOperand::Packed`, else `0` (unbounded). Applies to both auto and explicit stage requests
/// so planning rejects unreachable stage counts instead of failing `live-buffers` at emission.
fn pinned_ring_k_cap(
    req: GemmPlanRequest,
    streams_across_tiles: bool,
    loaded: GemmRows,
    tile_k: u32,
    splits: u32,
) -> u32 {
    if tile_k == 0 || streams_across_tiles {
        return 0;
    }
    let k_pinned = is_packed_raw(loaded.a_raw) || is_packed_raw(loaded.b_raw);
    if !k_pinned || req.kind.is_tgmm() {
        return 0;
    }
    let q = req.k / tile_k;
    let r = req.k % tile_k;
    let kt = if r > 0 { q + 1 } else { q };
    let div = if matches!(req.kind, GemmKernelKind::Dense) && splits > 1 {
        splits
    } else {
        1
    };
    let sq = kt / div;
    let sr = kt % div;
    let steps = if sr > 0 { sq + 1 } else { sq };
    if steps == 0 { 1 } else { steps }
}

/// Remaining SMEM beyond a `min_stages`-stage ring (`min_stages * align_up(raw_stage, 1024) + 1024`)
/// available for epilogue reservation on `max_smem_bytes` (`0` when `min_stages` would already fill SMEM).
#[allow(clippy::implicit_saturating_sub)]
const fn epilogue_min_ring_avail(max_smem_bytes: u32, raw_stage: u32, min_stages: u32) -> u32 {
    match checked_align_up(raw_stage, 1024) {
        Some(stride) if stride > 0 => {
            let min_ring = match stride.checked_mul(min_stages) {
                Some(v) => match v.checked_add(1024) {
                    Some(t) => t,
                    None => max_smem_bytes,
                },
                None => max_smem_bytes,
            };
            if max_smem_bytes > min_ring {
                max_smem_bytes - min_ring
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// The ring of a block: its stages (up to `max_stages`), bytes from one to the next, and shared
/// memory with its trailer (`gemm_stage_budget_bounded`), each stage `ring_stage_bytes`.
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn gemm_ring(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    cta_group: u32,
    cluster_ctas: u32,
    warpgroups: u32,
    persistent: bool,
    loaded: GemmRows,
    extra: u32,
    splits: u32,
    requested_stages: u32,
    max_stages: u32,
) -> Result<(u32, u32, u32), GemmPlanError> {
    let raw_stage =
        ring_stage_bytes(req, exec_family, tile_m, tile_n, tile_k, cta_group, cluster_ctas, loaded, extra)?;
    // On Hopper/Blackwell dense/grouped kernels without an explicit stage request, derive the
    // epilogue SMEM reserve from the eligible epilogue helper itself (zero when the shape/dtype
    // cannot use it) whenever >= 4 mainloop stages still fit.
    let budget = if requested_stages == 0
        && ((matches!(exec_family, NvidiaIsaFamily::HopperWgmmaTma)
            && matches!(
                req.kind,
                GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
            ))
            || (matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                && matches!(
                    req.kind,
                    GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
                )))
    {
        let avail = epilogue_min_ring_avail(facts.max_smem_bytes, raw_stage, 4);
        let ep_bytes = if matches!(exec_family, NvidiaIsaFamily::HopperWgmmaTma) {
            if avail == 0 {
                0
            } else {
                let (atom, _, bytes) = hopper_epilogue_tma_box(
                    req,
                    exec_family,
                    warpgroups,
                    tile_n,
                    avail,
                    loaded.a_tma || loaded.b_tma,
                    persistent,
                );
                if atom > 0 { bytes } else { 0 }
            }
        } else {
            let ep4 = if avail == 0 {
                0
            } else {
                let raw_both = matches!(loaded.a_raw, RawOperand::Elements(_))
                    && matches!(loaded.b_raw, RawOperand::Elements(_));
                let tiled_ep = blackwell_tiled_epilogue_smem_override(
                    req,
                    exec_family,
                    (tile_m, tile_n, cta_group, splits),
                    (loaded.a_tma, loaded.b_tma, raw_both),
                    avail,
                );
                if tiled_ep > 0 {
                    tiled_ep
                } else {
                    blackwell_epilogue_and_prefix_smem(
                        req, exec_family, tile_m, tile_n, cta_group, splits, loaded.a_tma, loaded.b_tma, avail,
                    )
                }
            };
            if ep4 > 0 {
                ep4
            } else {
                // Wide 56 KiB stages (`256x192x128`) fit 4 stages with only 2 KiB left, starving
                // the TMA epilogue; fall back to a 3-stage ring reservation so TMA stays enabled.
                let avail3 = epilogue_min_ring_avail(facts.max_smem_bytes, raw_stage, 3);
                if avail3 == 0 {
                    0
                } else {
                    blackwell_epilogue_and_prefix_smem(
                        req, exec_family, tile_m, tile_n, cta_group, splits, loaded.a_tma, loaded.b_tma, avail3,
                    )
                }
            }
        };
        if ep_bytes > 0 && facts.max_smem_bytes > ep_bytes + 1024 {
            facts.max_smem_bytes - ep_bytes
        } else {
            facts.max_smem_bytes
        }
    } else if requested_stages == 0
        && matches!(exec_family, NvidiaIsaFamily::AmpereAdaMmaSync)
        && !loaded.a_tma
        && warpgroups >= 2
        && (tile_m as u64).saturating_mul(tile_n as u64) <= 128 * 128
    {
        // With 8 warps (256 threads) and <= 64 FP32 accumulators/thread, 2 CTAs fit in the
        // 65,536-register file; cap SMEM at half the SM budget whenever >= 3 stages still fit
        // (deriving 5 stages = 80 KiB on A100 and 3 stages = 48 KiB on A10 for 2 CTAs/SM).
        let half = facts.smem_per_sm / 2;
        match checked_align_up(raw_stage, 1024) {
            Some(stride) if stride > 0 => {
                let min3 = match stride.checked_mul(3) {
                    Some(v) => v.saturating_add(1024),
                    None => u32::MAX,
                };
                if min3 <= half && half <= facts.max_smem_bytes {
                    half
                } else {
                    facts.max_smem_bytes
                }
            }
            _ => facts.max_smem_bytes,
        }
    } else {
        facts.max_smem_bytes
    };
    gemm_stage_budget_bounded(raw_stage, budget, requested_stages, max_stages)
}

/// Bytes of a stage, `extra` beside its operands: an unscaled `mma.sync` stage holds its operands' copies as they lie
/// (`copy_bytes`), whose fragments are made from them (`staging::emit_read_fragment` for one read through its program),
/// whatever the product's elements; every other stage its operands' placed tiles (`placed_stage_bytes`).
#[allow(clippy::too_many_arguments)]
fn ring_stage_bytes(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    cta_group: u32,
    cluster_ctas: u32,
    loaded: GemmRows,
    extra: u32,
) -> Result<u32, GemmPlanError> {
    if stages_rows(req, exec_family)
        || !matches!(req.scale_mode, GemmScaleMode::None)
        || cta_group != 1
        || cluster_ctas != 1
    {
        return placed_stage_bytes(
            req.dtype,
            gemm_local_m(exec_family, tile_m, cta_group, cluster_ctas),
            tile_n / cta_group,
            tile_k,
            1,
            req.scale_mode.is_per_step(),
            extra,
        );
    }
    let a = copy_bytes(loaded.a_raw, tile_m, tile_k)?;
    let b = copy_bytes(loaded.b_raw, tile_n, tile_k)?;
    let copies = match a.checked_add(b) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    match copies.checked_add(extra) {
        Some(v) => Ok(v),
        None => Err(GemmPlanError::SmemBudgetExceeded),
    }
}

/// Maximum stage cap for single-CTA unscaled dense/grouped Blackwell `tcgen05` tiles that fit
/// 2 resident CTAs/SM in both TMEM (`2 * tmem_columns <= max_tmem_columns`) and SMEM
/// (`smem_bytes + reserved <= smem_per_sm / 2`):
/// - Single-step (`K <= tile_k`) `128×<=128` (and grouped `64×<=128`) tiles cap at 2 stages;
/// - Shallow-K (`2..=8` K-tiles) multi-wave (`total_tiles >= 2 * sms`) `{64,128}×<=128` tiles
///   cap at `min(k_tiles, 4)` stages so high-wave skinny-K products double occupancy to 2 CTAs/SM
///   (`2 * sms` active CTAs) and hide cold-DRAM tile switches.
pub(crate) const fn blackwell_shallow_2cta_target_stages(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile: (u32, u32, u32, u32),
) -> u32 {
    let (tile_m, tile_n, tile_k, cluster_ctas) = tile;
    if !matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
        || !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !matches!(req.scale_mode, GemmScaleMode::None)
        || req.dtype.is_block_scaled_fp4()
        || cluster_ctas != 1
        || req.m == 0
        || req.n == 0
        || req.k == 0
        || tile_m == 0
        || tile_k == 0
        || tile_n == 0
        || tile_n > 128
    {
        return 0;
    }
    let k_tiles = (req.k - 1) / tile_k + 1;
    if k_tiles == 1
        && (tile_m == 128 || (matches!(req.kind, GemmKernelKind::GroupedGmm) && tile_m == 64))
    {
        return 2;
    }
    if (tile_m == 64 || tile_m == 128) && k_tiles >= 2 && k_tiles <= 8 {
        let tiles_m = if matches!(req.kind, GemmKernelKind::GroupedGmm) {
            balanced_grouped_m_tiles(req.m, req.groups, tile_m)
        } else {
            ((req.m - 1) / tile_m + 1) as u64
        };
        let tiles_n = ((req.n - 1) / tile_n + 1) as u64;
        let total_tiles = tiles_m.saturating_mul(tiles_n);
        if total_tiles >= (facts.multiprocessors as u64).saturating_mul(2) {
            return if k_tiles < 4 { k_tiles } else { 4 };
        }
    }
    0
}

/// Whether a shallow-K single-CTA unscaled dense/grouped Blackwell `tcgen05` tile fits 2 resident
/// CTAs/SM in both TMEM (`2 * tmem_columns <= max_tmem_columns`) and SMEM
/// (`smem_bytes + reserved <= smem_per_sm / 2`). Shared across stage capping (`gemm_stages`),
/// epilogue slack (`blackwell_epilogue_slack_smem`), and 2-CTA/SM persistent grid sizing.
pub(crate) const fn blackwell_shallow_2cta_fits(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile: (u32, u32, u32, u32),
    tmem_columns: u32,
    smem_bytes: u32,
) -> bool {
    blackwell_shallow_2cta_target_stages(req, exec_family, facts, tile) > 0
        && tmem_columns > 0
        && tmem_columns.saturating_mul(2) <= facts.max_tmem_columns
        && smem_bytes > 0
        && (smem_bytes as u64).saturating_add(facts.reserved_smem_per_cta as u64)
            <= (facts.smem_per_sm / 2) as u64
}

/// Resident CTA occupancy tier (`>= 1` CTAs/SM, capped by `max_res`) derived from target
/// SMEM/TMEM budgets for a Blackwell `tcgen05` CTA. Shared across epilogue SMEM slack
/// (`blackwell_epilogue_slack_smem`) and `build_ws_tcgen05_kernel` (`setmaxnreg` / `.minnctapersm`).
pub(crate) const fn blackwell_tcgen05_cta_occupancy_tier(
    facts: NvidiaTargetFacts,
    tmem_columns: u32,
    smem_bytes: u32,
    max_res: u32,
) -> u32 {
    if max_res <= 1 || tmem_columns == 0 || smem_bytes == 0 {
        return 1;
    }
    let by_tmem = match facts.max_tmem_columns.checked_div(tmem_columns) {
        Some(v) => v,
        None => 1,
    };
    let cta_smem = smem_bytes.saturating_add(facts.reserved_smem_per_cta);
    let by_smem = match facts.smem_per_sm.checked_div(cta_smem) {
        Some(v) => v,
        None => 1,
    };
    let by_hw = if by_tmem < by_smem { by_tmem } else { by_smem };
    let tier = if by_hw < max_res { by_hw } else { max_res };
    if tier == 0 { 1 } else { tier }
}

/// Reservation-aware and TMEM-aware epilogue SMEM slack for Blackwell `tcgen05` CTAs:
/// persistent 1-CTA/SM launches claim the full remaining SMEM instead of reserving space for
/// unlaunched CTAs, while 2-CTA/SM eligible launches preserve the exact `smem_per_sm / tier` cap.
#[allow(clippy::too_many_arguments)]
const fn blackwell_epilogue_slack_smem(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile: (u32, u32, u32, u32),
    persistent: bool,
    has_staged_reads: bool,
    tmem_columns: u32,
    base_smem: u32,
) -> u32 {
    if base_smem == 0 || base_smem >= facts.max_smem_bytes {
        return 0;
    }
    let by_tmem = match facts.max_tmem_columns.checked_div(tmem_columns) {
        Some(v) => v,
        None => 1,
    };
    let max_res = if persistent && !req.uses_clc && !has_staged_reads {
        if blackwell_shallow_2cta_fits(req, exec_family, facts, tile, tmem_columns, base_smem) {
            2
        } else {
            1
        }
    } else {
        by_tmem
    };
    let res_tier = blackwell_tcgen05_cta_occupancy_tier(facts, tmem_columns, base_smem, max_res);
    let cap = if res_tier <= 1 {
        facts.max_smem_bytes
    } else {
        let per_cta = (facts.smem_per_sm / res_tier).saturating_sub(facts.reserved_smem_per_cta);
        if per_cta < facts.max_smem_bytes { per_cta } else { facts.max_smem_bytes }
    };
    cap.saturating_sub(base_smem)
}

/// Largest shallow-K 2-CTA/SM stage count fitting half-SMEM (reserving epilogue slack on
/// multi-step/grouped tiles), or `0` when the tile does not qualify or cannot fit 2 CTAs/SM.
#[allow(clippy::too_many_arguments)]
fn blackwell_shallow_2cta_stage_cap(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile: (u32, u32, u32, u32, u32),
    loaded: GemmRows,
    extra_bytes: u32,
    tmem_columns: u32,
    k_tiles: u32,
) -> u32 {
    let (tile_m, tile_n, tile_k, cta_group, cluster_ctas) = tile;
    let target_2cta = blackwell_shallow_2cta_target_stages(
        req,
        exec_family,
        facts,
        (tile_m, tile_n, tile_k, cluster_ctas),
    );
    if target_2cta == 0 {
        return 0;
    }
    let raw = match ring_stage_bytes(
        req,
        exec_family,
        tile_m,
        tile_n,
        tile_k,
        cta_group,
        cluster_ctas,
        loaded,
        extra_bytes,
    ) {
        Ok(v) => v,
        Err(_) => return 0,
    };
    let stride = match checked_align_up(raw, 1024) {
        Some(v) => v,
        None => return 0,
    };
    let min_s = if k_tiles >= 3 { 3u32 } else { 2u32 };
    let ep_reserve = if k_tiles == 1 && !req.kind.is_grouped() {
        0u32
    } else {
        tile_m.saturating_mul(64)
    };
    let mut s = target_2cta;
    while s >= min_s {
        let total = stride
            .saturating_mul(s)
            .saturating_add(gemm_stage_trailer_bytes(s))
            .saturating_add(ep_reserve);
        if blackwell_shallow_2cta_fits(
            req,
            exec_family,
            facts,
            (tile_m, tile_n, tile_k, cluster_ctas),
            tmem_columns,
            total,
        ) {
            return s;
        }
        s -= 1;
    }
    0
}

/// Stages, bytes from one to the next, and shared memory of a block, with `raw_bytes` in each stage beside the operands.
#[allow(clippy::question_mark, clippy::too_many_arguments)]
fn gemm_stages(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile: (u32, u32, u32, u32, u32),
    warpgroups: u32,
    persistent: bool,
    loaded: GemmRows,
    raw_bytes: u32,
    splits: u32,
    tmem_columns: u32,
) -> Result<(u32, u32, u32), GemmPlanError> {
    let (tile_m, tile_n, tile_k, cta_group, cluster_ctas) = tile;
    let uses_tma = loaded.a_tma;
    let scale_bytes = block_scale_smem_bytes_per_stage(req, exec_family, uses_tma, tile_n, tile_k);
    let extra_bytes = match scale_bytes.checked_add(raw_bytes) {
        Some(v) => v,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    if tile_k == 0 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let uses_mbarrier = gemm_uses_mbarrier(exec_family, loaded);
    let streams_across_tiles =
        ring_streams_across_tiles(req, exec_family, persistent, uses_mbarrier);
    let base_max_stages = if uses_mbarrier {
        GEMM_MAX_STAGES
    } else {
        crate::codegen::prefetch::CP_ASYNC_PENDING + 1
    };
    let k_cap = pinned_ring_k_cap(req, streams_across_tiles, loaded, tile_k, splits);
    // Shallow-K single-CTA Blackwell dense/grouped products cap stages to fit 2 CTAs/SM in half-SMEM.
    let shallow_k_cap = if req.requested_stages == 0 && !req.kind.is_tgmm() && req.k > 0 {
        let k_tiles = (req.k - 1) / tile_k + 1;
        blackwell_shallow_2cta_stage_cap(
            req,
            exec_family,
            facts,
            tile,
            loaded,
            extra_bytes,
            tmem_columns,
            k_tiles,
        )
    } else {
        0u32
    };
    let mut max_stages = if k_cap > 0 && k_cap < base_max_stages {
        k_cap
    } else {
        base_max_stages
    };
    if shallow_k_cap > 0 && shallow_k_cap < max_stages {
        max_stages = shallow_k_cap;
    }
    // A `tgmm` whose threads all multiply each step also wait for each step's loads, its issuer among them, so a second
    // stage would sit idle; Blackwell's and Hopper's roles run its ring ahead. Likewise, a packed read prologue whose
    // ABI fixes K to a single K-tile on a per-tile-resetting ring only ever occupies 1 stage.
    let requested_stages = if req.requested_stages == 0
        && (k_cap == 1
            || (req.kind.is_tgmm()
                && !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma)))
    {
        1
    } else {
        req.requested_stages
    };
    let (stages, stage_bytes, smem_bytes) = gemm_ring(
        req,
        exec_family,
        facts,
        tile_m,
        tile_n,
        tile_k,
        cta_group,
        cluster_ctas,
        warpgroups,
        persistent,
        loaded,
        extra_bytes,
        splits,
        requested_stages,
        max_stages,
    )?;
    let summary_bytes = linear_ce_summary_scratch_bytes(req.kind, exec_family, tile_m)?;
    if summary_bytes > facts.max_smem_bytes {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    Ok((stages, stage_bytes, if summary_bytes > smem_bytes { summary_bytes } else { smem_bytes }))
}

/// Plans the kernel that merges the cross-entropy rows of the others' blocks. It keeps nothing in shared memory.
fn plan_linear_ce_merge(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    let (tile_m, tile_n, _, _, _, _) = derive_gemm_family_tile(req, facts.family, facts)?;
    let tile_k = derive_gemm_tile_k(req, facts.family)?;
    let threads_per_block: u32 = 128;
    if threads_per_block > facts.max_threads_per_block {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let active_ctas = (req.m - 1) / 128 + 1;
    Ok(GemmLaunchPlan {
        family: facts.family,
        tile_m,
        tile_n,
        tile_k,
        stages: 1,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        warpgroups: 1,
        threads_per_block,
        stage_stride_bytes: 0,
        smem_bytes: 0,
        tmem_columns: 0,
        tmem_turns: 1,
        grid_block_n: 1,
        pingpong: false,
        persistent: false,
        uses_clc: false,
        uses_tma: false,
        b_uses_tma: false,
        splits: 1,
        swizzle: SwizzleMode::None,
        active_ctas,
    })
}

/// Tries one Hopper epilogue swizzle atom width (`atom` bytes, 64 rows per consumer warpgroup)
/// inside `slack_smem`: returns `(atom, bufs, smem_bytes)` with `bufs = 2` if double-buffered fits
/// and `allow_double` is true (for TMA store), `1` if single-buffered fits, or `(0, 0, 0)` otherwise.
fn hopper_ep_try_atom(
    out_tile_bytes: u64,
    warpgroups: u32,
    slack_smem: u32,
    atom: u32,
    allow_double: bool,
    persistent: bool,
) -> (u32, u32, u32) {
    if atom == 0 || atom > 128 || warpgroups == 0 || warpgroups > 2 || out_tile_bytes == 0 {
        return (0, 0, 0);
    }
    if !out_tile_bytes.is_multiple_of(atom as u64) {
        return (0, 0, 0);
    }
    let one = warpgroups * 64 * atom;
    if one > slack_smem {
        return (0, 0, 0);
    }
    if allow_double {
        let two = one * 2;
        if two <= slack_smem {
            if persistent {
                return (atom, 2, two);
            }
            if out_tile_bytes > (atom as u64) {
                return (atom, 2, two);
            }
        }
    }
    (atom, 1, one)
}

/// Derives the Hopper epilogue SMEM staging geometry `(atom_bytes, bufs, smem_bytes)` that fits in
/// `slack_smem` without reducing mainloop stages or resident CTA occupancy (`(0, 0, 0)` when SMEM
/// staging is not used): double-buffered TMA store for dense TMA GEMM, and single-buffered
/// `stmatrix -> SMEM -> st.global.v4.b32` coalesced staging for grouped `gmm` (`Bf16`/`F16`/`F32`).
pub fn hopper_epilogue_tma_box(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    warpgroups: u32,
    tile_n: u32,
    slack_smem: u32,
    uses_tma: bool,
    persistent: bool,
) -> (u32, u32, u32) {
    if !matches!(exec_family, NvidiaIsaFamily::HopperWgmmaTma)
        || req.output_dtype.is_block_quant()
        || warpgroups == 0
        || warpgroups > 2
    {
        return (0, 0, 0);
    }
    let is_dense = matches!(req.kind, GemmKernelKind::Dense);
    let is_gmm = matches!(req.kind, GemmKernelKind::GroupedGmm);
    let is_tgmm = matches!(req.kind, GemmKernelKind::GroupedTgmm);
    if !is_dense && !is_gmm && !is_tgmm {
        return (0, 0, 0);
    }
    if is_dense && (!uses_tma || req.accumulate) {
        return (0, 0, 0);
    }
    if (is_gmm || is_tgmm) && matches!(req.output_dtype, GemmOutputDType::F8E4M3) {
        return (0, 0, 0);
    }
    let out_elem = req.output_dtype.element_bytes();
    let out_n = if is_tgmm {
        req.k
    } else if req.epilogue.is_gated_packed() {
        req.n / 2
    } else {
        req.n
    };
    let out_row_bytes = (out_n as u64) * (out_elem as u64);
    if out_row_bytes < 16 || !out_row_bytes.is_multiple_of(16) {
        return (0, 0, 0);
    }
    let out_tile_n = if !is_tgmm && req.epilogue.is_gated_packed() {
        tile_n / 2
    } else {
        tile_n
    };
    let out_tile_bytes = (out_tile_n as u64) * (out_elem as u64);
    if out_tile_bytes == 0 {
        return (0, 0, 0);
    }
    let r128 = hopper_ep_try_atom(out_tile_bytes, warpgroups, slack_smem, 128, is_dense, persistent);
    if r128.0 > 0 {
        return r128;
    }
    let r64 = hopper_ep_try_atom(out_tile_bytes, warpgroups, slack_smem, 64, is_dense, persistent);
    if r64.0 > 0 {
        return r64;
    }
    let r32 = hopper_ep_try_atom(out_tile_bytes, warpgroups, slack_smem, 32, is_dense, persistent);
    if r32.0 > 0 {
        return r32;
    }
    // Grouped `gmm`/`tgmm` coalesced 16B stores require at least 32-byte atoms (`>= 2` 16B chunks per row);
    // each WGMMA group spans 8 columns (`8 * out_elem` bytes), so F32 also requires `atom >= 32`.
    if is_gmm || is_tgmm || out_elem > 2 {
        return (0, 0, 0);
    }
    hopper_ep_try_atom(out_tile_bytes, warpgroups, slack_smem, 16, is_dense, persistent)
}

/// Single owner predicate for whether a Blackwell `tcgen05` dense GEMM may use the double-buffered
/// 2D `TmaStore` / `TmaReduceAdd` epilogue (shared by `plan.rs` SMEM budgeting, `persistent.rs`
/// ABI/emission, and `cost.rs` epilogue pricing).
pub const fn blackwell_dense_tma_epilogue_allowed(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    a_tma: bool,
    b_tma: bool,
    splits: u32,
) -> bool {
    matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.kind, GemmKernelKind::Dense)
        && (a_tma || b_tma)
        && !req.accumulate
        && !req.output_dtype.is_block_quant()
        && !matches!(req.scale_mode, GemmScaleMode::StepScales1x128)
        && (splits <= 1 || matches!(req.output_dtype, GemmOutputDType::F32))
}

/// SMEM bytes reserved for the O(log G) expert tile-prefix table on Blackwell `GroupedGmm`:
/// derives `align_up((groups + 1) * 4, 128)` directly from `req.groups` and remaining `avail_smem`
/// (no static expert-count ceiling), returning `0` when unused or exceeding remaining SMEM.
pub const fn blackwell_gmm_prefix_smem_bytes(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    avail_smem: u32,
) -> u32 {
    if !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !matches!(req.kind, GemmKernelKind::GroupedGmm)
        || req.groups <= 1
    {
        return 0;
    }
    let Some(entries) = req.groups.checked_add(1) else {
        return 0;
    };
    let Some(raw) = entries.checked_mul(4) else {
        return 0;
    };
    let Some(aligned) = checked_align_up(raw, 128) else {
        return 0;
    };
    if aligned <= avail_smem { aligned } else { 0 }
}

/// Shared `TiledProgram` 64-row 3-buffer `B128` TMA store epilogue reservation (`3 * 64 * 128 B = 24 KiB`)
/// for eligible 2-CTA plain Blackwell dense tiles (`256×192 st=7`, `256×384 st=5`).
fn blackwell_tiled_epilogue_smem_override(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    tile: (u32, u32, u32, u32),
    loaded: (bool, bool, bool),
    avail: u32,
) -> u32 {
    let (tile_m, tile_n, cta_group, splits) = tile;
    let (a_tma, b_tma, raw_elements_both) = loaded;
    if !blackwell_dense_tma_epilogue_allowed(req, exec_family, a_tma, b_tma, splits) {
        return 0;
    }
    if cta_group != 2 || tile_m != 256 || !raw_elements_both || splits > 1 {
        return 0;
    }
    if req.accumulate || req.accurate || req.uses_pdl || req.uses_clc {
        return 0;
    }
    if !matches!(req.epilogue, GemmEpilogue::Plain) || !matches!(req.scale_mode, GemmScaleMode::None) {
        return 0;
    }
    if !matches!(
        req.dtype,
        MmaDType::Bf16 | MmaDType::F16 | MmaDType::F8E4M3 | MmaDType::F8E5M2
    ) || !matches!(
        req.output_dtype,
        GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32
    ) {
        return 0;
    }
    if tile_n >= 128 && tile_n.is_multiple_of(64) && avail >= 24_576 {
        24_576
    } else {
        0
    }
}

/// Combined Blackwell `tcgen05` epilogue box + GMM prefix-sum SMEM reservation inside `slack`.
#[allow(clippy::too_many_arguments)]
fn blackwell_epilogue_and_prefix_smem(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    tile_m: u32,
    tile_n: u32,
    cta_group: u32,
    splits: u32,
    a_tma: bool,
    b_tma: bool,
    slack: u32,
) -> u32 {
    let allow_double =
        blackwell_dense_tma_epilogue_allowed(req, exec_family, a_tma, b_tma, splits);
    let (_, _, bw_ep) = blackwell_epilogue_smem_box(
        req,
        exec_family,
        tile_m,
        tile_n,
        cta_group,
        splits,
        slack,
        allow_double,
    );
    let bw_pfx = blackwell_gmm_prefix_smem_bytes(req, exec_family, slack.saturating_sub(bw_ep));
    bw_ep + bw_pfx
}

/// Single owner predicate for whether a planned Blackwell `tcgen05` `GroupedGmm` uses the
/// cooperative O(log G) SMEM expert prefix-sum / binary-search schedule (shared by `grouped.rs`
/// ABI binding and `ring.rs` PTX emission).
pub fn blackwell_gmm_uses_prefix(req: GemmPlanRequest, plan: GemmLaunchPlan) -> bool {
    if !matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !matches!(req.kind, GemmKernelKind::GroupedGmm)
        || req.scale_mode.is_weight_only()
        || !plan.tile_m.is_power_of_two()
    {
        return false;
    }
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let base_smem = plan
        .stage_stride_bytes
        .saturating_mul(plan.stages)
        .saturating_add(gemm_stage_trailer_bytes(plan.stages));
    let ep_slack = plan.smem_bytes.saturating_sub(base_smem);
    let (_, _, ep_need) = blackwell_epilogue_smem_box(
        req,
        plan.exec_family(),
        plan.tile_m,
        plan.tile_n,
        cta_group,
        plan.splits,
        ep_slack,
        false,
    );
    blackwell_gmm_prefix_smem_bytes(req, plan.exec_family(), ep_slack.saturating_sub(ep_need)) > 0
}

/// Tries one Blackwell `tcgen05` epilogue SMEM row width (`rb ∈ {32, 64, 128}` B/row) inside
/// `avail_smem`: returns `(rb, bufs, smem_bytes)` with `bufs = 2` when `want_double` and multiple
/// row-width sub-chunks fit in `avail_smem`, `1` when single-buffered fits, or `(0, 0, 0)` otherwise.
fn blackwell_ep_try_row(
    out_row_bytes: u64,
    seg_bytes: u64,
    local_m: u32,
    avail_smem: u32,
    rb: u32,
    want_double: bool,
) -> (u32, u32, u32) {
    if rb == 0
        || rb > 128
        || local_m == 0
        || local_m > 128
        || out_row_bytes < (rb as u64)
        || seg_bytes < (rb as u64)
        || !seg_bytes.is_multiple_of(rb as u64)
    {
        return (0, 0, 0);
    }
    let one = local_m * rb;
    if one > avail_smem {
        return (0, 0, 0);
    }
    if want_double && seg_bytes > (rb as u64) {
        let two = one * 2;
        if two <= avail_smem {
            return (rb, 2, two);
        }
    }
    (rb, 1, one)
}

/// Derives the Blackwell `tcgen05` SMEM epilogue staging geometry `(row_bytes, bufs, smem_bytes)`
/// inside `avail_smem` (`row_bytes ∈ {128, 64, 32}`, `bufs ∈ {1, 2}`, zero bank conflicts):
/// double-buffered `bufs = 2` for dense 2D `TmaStore` / `TmaReduceAdd` (`allow_double = true`),
/// and single-buffered `bufs = 1` warp-local coalesced SMEM staging for `GroupedGmm`, `GroupedTgmm`,
/// and non-TMA `Dense` (`F32`/`Bf16`/`F16`/`F8E4M3`). Returns `(0, 0, 0)` when unused.
#[allow(clippy::too_many_arguments)]
pub fn blackwell_epilogue_smem_box(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    tile_m: u32,
    tile_n: u32,
    cta_group: u32,
    splits: u32,
    avail_smem: u32,
    allow_double: bool,
) -> (u32, u32, u32) {
    if !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !matches!(
            req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
        )
        || !matches!(
            req.output_dtype,
            GemmOutputDType::F32
                | GemmOutputDType::Bf16
                | GemmOutputDType::F16
                | GemmOutputDType::F8E4M3
        )
        || (splits > 1 && !matches!(req.output_dtype, GemmOutputDType::F32))
        || cta_group == 0
    {
        return (0, 0, 0);
    }
    let local_m = tile_m / cta_group;
    if local_m != 64 && local_m != 128 {
        return (0, 0, 0);
    }
    let layout_b = blackwell_is_layout_b(exec_family, tile_m, cta_group);
    let ep_rows = if layout_b { 128 } else { local_m };
    let is_tgmm = req.kind.is_tgmm();
    let is_gated = !is_tgmm && req.epilogue.is_gated_packed();
    let out_elem = req.output_dtype.element_bytes();
    let out_n = if is_tgmm {
        req.k
    } else if is_gated {
        req.n / 2
    } else {
        req.n
    };
    let out_row_bytes = (out_n as u64) * (out_elem as u64);
    if out_row_bytes < 32 || !out_row_bytes.is_multiple_of(16) {
        return (0, 0, 0);
    }
    let seg_n = if is_gated {
        (tile_n / cta_group) / 2
    } else if layout_b {
        tile_n / 2
    } else {
        tile_n
    };
    let seg_bytes = (seg_n as u64) * (out_elem as u64);
    if seg_bytes < 32 || !seg_bytes.is_multiple_of(32) {
        return (0, 0, 0);
    }
    let want_double = allow_double && !matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    if matches!(
        req.output_dtype,
        GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
    ) && !is_gated
    {
        let r128 = blackwell_ep_try_row(out_row_bytes, seg_bytes, ep_rows, avail_smem, 128, want_double);
        if r128.0 > 0
            && (matches!(req.output_dtype, GemmOutputDType::F32)
                || req.accumulate
                || (want_double && (r128.1 == 2 || seg_bytes == 128)))
        {
            return r128;
        }
    }
    if matches!(
        req.output_dtype,
        GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
    ) {
        let r64 = blackwell_ep_try_row(out_row_bytes, seg_bytes, ep_rows, avail_smem, 64, want_double);
        if r64.0 > 0 {
            return r64;
        }
    }
    blackwell_ep_try_row(out_row_bytes, seg_bytes, ep_rows, avail_smem, 32, want_double)
}

/// Free SMEM per CTA within the same resident-CTA occupancy tier as `base_smem` on `max_smem_bytes`.
#[allow(clippy::manual_checked_ops)]
pub fn hopper_epilogue_slack_smem(
    facts: NvidiaTargetFacts,
    base_smem: u32,
    threads_per_block: u32,
    tmem_columns: u32,
) -> u32 {
    if base_smem == 0 || base_smem >= facts.max_smem_bytes {
        return 0;
    }
    let smem_ctas = facts.max_smem_bytes / base_smem;
    let thr_ctas = if threads_per_block > 0 {
        facts.resident_threads / threads_per_block
    } else {
        smem_ctas
    };
    let tmem_ctas = if tmem_columns > 0 && facts.max_tmem_columns > 0 {
        facts.max_tmem_columns / tmem_columns
    } else {
        smem_ctas
    };
    let cap = if thr_ctas < tmem_ctas { thr_ctas } else { tmem_ctas };
    let resident = if cap < smem_ctas { cap } else { smem_ctas };
    let per_cta = if resident <= 1 {
        facts.max_smem_bytes
    } else {
        facts.max_smem_bytes / resident
    };
    #[allow(clippy::implicit_saturating_sub)]
    if per_cta > base_smem {
        per_cta - base_smem
    } else {
        0
    }
}

/// Plans a GEMM whose operands lie as `rows` says.
/// Whether a non-TMA 8-warp dense `AmpereAdaMmaSync` tile fits two concurrent CTAs per SM
/// (SMEM `<= smem_per_sm / 2` and `<= 128 * 128` output area -> `<= 64` FP32 acc regs/thread,
/// fitting `<= 128` regs/thread at 256 threads/CTA). Shared by `plan_gemm_rows` (2x persistent
/// grid) and `build_stage4_mma_sync` (`.minnctapersm 2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ampere_2cta_per_sm(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile_m: u32,
    tile_n: u32,
    warpgroups: u32,
    uses_tma: bool,
    stage_smem_bytes: u32,
) -> bool {
    req.kind.is_dense()
        && matches!(exec_family, NvidiaIsaFamily::AmpereAdaMmaSync)
        && !uses_tma
        && warpgroups >= 2
        && (tile_m as u64).saturating_mul(tile_n as u64) <= 128 * 128
        && (stage_smem_bytes as u64).saturating_add(facts.reserved_smem_per_cta as u64)
            <= (facts.smem_per_sm / 2) as u64
}

#[allow(clippy::too_many_arguments)]
fn gemm_try_double_ctas(
    req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    tile: (u32, u32, u32, u32, u32),
    warpgroups: u32,
    persistent: bool,
    a_tma: bool,
    stage_smem: u32,
    smem_bytes: u32,
    splits: u32,
    cur: (u32, u32, u32),
) -> Result<(u32, u32, u32), GemmPlanError> {
    let (tile_m, tile_n, tile_k, cta_group, cluster_ctas) = tile;
    let (_, tmem_turns, tmem_columns) = cur;
    if !persistent || req.uses_clc {
        return Ok(cur);
    }
    let amp = ampere_2cta_per_sm(
        req,
        exec_family,
        facts,
        tile_m,
        tile_n,
        warpgroups,
        a_tma,
        stage_smem,
    );
    let bw = !amp
        && blackwell_shallow_2cta_fits(
            req,
            exec_family,
            facts,
            (tile_m, tile_n, tile_k, cluster_ctas),
            tmem_columns,
            smem_bytes,
        );
    if !amp && !bw {
        return Ok(cur);
    }
    let double_ctas = derive_gemm_active_ctas(
        true,
        facts.multiprocessors.saturating_mul(2),
        cluster_ctas,
        1,
        1,
    );
    if !can_launch(double_ctas as u64, 1, 1) {
        return Ok(cur);
    }
    // Doubling persistent CTAs on shallow-K Dense can drop tiles/CTA to <= 1; collapse TMEM to a
    // single turn so Turn 1 never becomes unreachable dead storage.
    if bw && tmem_turns > 1 && !req.kind.is_grouped() && !req.scale_mode.is_per_step() {
        let tiles_m = (req.m - 1) / tile_m + 1;
        let tiles_n = (req.n - 1) / tile_n + 1;
        let total = (tiles_m as u64)
            .saturating_mul(tiles_n as u64)
            .saturating_mul(splits as u64);
        if total <= (double_ctas / cluster_ctas) as u64 {
            let (turns1, cols1) =
                gemm_tmem(req, exec_family, facts, tile_m, tile_n, tile_k, cta_group, false)?;
            return Ok((double_ctas, turns1, cols1));
        }
    }
    Ok((double_ctas, tmem_turns, tmem_columns))
}

fn plan_gemm_rows_cluster(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
    requested_cluster: u32,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    match plan_gemm_rows_cluster_once(req, facts, rows, requested_cluster) {
        Ok(plan) => Ok(plan),
        Err(GemmPlanError::SmemBudgetExceeded)
            if requested_cluster == 0
                && req.requested_tile_m == 128
                && matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
                && facts.portable_cluster_ctas >= 2 =>
        {
            plan_gemm_rows_cluster_once(req, facts, rows, 2)
        }
        Err(err) => Err(err),
    }
}

fn tile_requires_both_tma(
    exec_family: NvidiaIsaFamily,
    cta_group: u32,
    cluster_ctas: u32,
    tile_n: u32,
) -> bool {
    blackwell_a_mcast_peers_of(exec_family, cta_group, cluster_ctas) > 1
        || (matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && tile_n > 256)
}

fn plan_gemm_rows_cluster_once(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
    requested_cluster: u32,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    if is_was_a_request(req, facts, rows, requested_cluster) {
        return plan_block_scaled_was_a_gmm(req, facts, rows, requested_cluster);
    }
    if is_swapped_ab_request(req, facts, rows, requested_cluster) {
        return plan_blackwell_dense_swapped_ab(req, facts, rows, requested_cluster);
    }
    let persistent = !req.kind.is_linear_ce() && (req.persistent || req.uses_clc);
    let exec_family = gemm_exec_family(req, facts, rows)?;
    let (tile_m, tile_n, cta_group, cluster_ctas, warpgroups, pingpong) =
        derive_gemm_family_tile_cluster(req, exec_family, facts, requested_cluster)?;
    let tile_k = gemm_tile_k(req, exec_family, facts, rows, (tile_m, tile_n, cta_group, cluster_ctas))?;
    check_gemm_block_quant_tile(req, exec_family, tile_m, tile_n, cta_group, warpgroups)?;
    let tile = (tile_m, tile_n, tile_k, cta_group, cluster_ctas);
    let (swizzle, loaded, raw_bytes) = gemm_lay_rows(req, exec_family, rows, tile)?;
    if matches!(exec_family, NvidiaIsaFamily::HopperWgmmaTma) && cluster_ctas > 1 && !loaded.b_tma {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if tile_requires_both_tma(exec_family, cta_group, cluster_ctas, tile_n)
        && (!loaded.a_tma || !loaded.b_tma)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let threads_per_block = gemm_threads(req, exec_family, facts, warpgroups, loaded.a_tma)?;
    if tile_k == 0 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let uses_mbarrier = gemm_uses_mbarrier(exec_family, loaded);
    let streams = ring_streams_across_tiles(req, exec_family, persistent, uses_mbarrier);
    let packed = is_packed_raw(loaded.a_raw) || is_packed_raw(loaded.b_raw);
    let stage_split_cap = !streams && packed && req.kind.is_dense();
    let (splits, active_ctas, grid_block_n, takes_turns) = gemm_grid(
        req,
        exec_family,
        facts,
        tile,
        persistent,
        stage_split_cap,
    )?;
    let (tmem_turns, tmem_columns) =
        gemm_tmem(req, exec_family, facts, tile_m, tile_n, tile_k, cta_group, takes_turns)?;
    let (stages, stage_stride_bytes, base_smem) = gemm_stages(
        req,
        exec_family,
        facts,
        tile,
        warpgroups,
        persistent,
        loaded,
        raw_bytes,
        splits,
        tmem_columns,
    )?;
    let ep_slack = if matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        blackwell_epilogue_slack_smem(
            req,
            exec_family,
            facts,
            (tile_m, tile_n, tile_k, cluster_ctas),
            persistent,
            raw_bytes > 0,
            tmem_columns,
            base_smem,
        )
    } else {
        hopper_epilogue_slack_smem(facts, base_smem, threads_per_block, tmem_columns)
    };
    let (_, _, hop_ep) = hopper_epilogue_tma_box(
        req,
        exec_family,
        warpgroups,
        tile_n,
        ep_slack,
        loaded.a_tma || loaded.b_tma,
        persistent,
    );
    let bw_total = blackwell_epilogue_and_prefix_smem(
        req, exec_family, tile_m, tile_n, cta_group, splits, loaded.a_tma, loaded.b_tma, ep_slack,
    );
    let ep_smem = if hop_ep > 0 { hop_ep } else { bw_total };
    let smem_bytes = base_smem + ep_smem;
    let (active_ctas, tmem_turns, tmem_columns) = gemm_try_double_ctas(
        req,
        exec_family,
        facts,
        tile,
        warpgroups,
        persistent,
        loaded.a_tma,
        stages.saturating_mul(stage_stride_bytes),
        smem_bytes,
        splits,
        (active_ctas, tmem_turns, tmem_columns),
    )?;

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
        persistent,
        uses_clc: req.uses_clc,
        uses_tma: loaded.a_tma,
        b_uses_tma: loaded.b_tma,
        splits,
        swizzle,
        active_ctas,
    })
}

/// Derives a skinny `BLOCK_M=16` valid-route W8A16 MXFP8 `GroupedGmm` launch plan across all
/// `sm_80..sm_120a` GPUs (`1×4` warp grid `mma.sync.aligned.m16n8k16`, zero 128-row padding waste).
/// A weight-only MXFP8 gmm's tile `(tile_m, tile_n, tile_k)`: 16 rows; 64 columns where gated pairs take them, 32 where
/// the product has no more, else 64; 64 steps where K holds them, else 32; each the request's where it asks, and refused
/// where that is another.
/// A weight-only product's weight codes: their bits, and the depths each block scale covers (`mxfp8_w`'s E4M3 codes, 32
/// a scale; `nvfp4_w`'s E2M1, 16).
pub const fn weight_only_codes(scale_mode: GemmScaleMode) -> (u32, u32) {
    match scale_mode {
        GemmScaleMode::WeightOnlyNvFp4 => (4, 16),
        _ => (8, 32),
    }
}

/// Warp grid `(warps_m, warps_n)` and threads per CTA for a weight-only grouped GEMM tile.
pub const fn weight_only_warps(tile_m: u32, tile_n: u32) -> (u32, u32, u32) {
    let warps_m = if tile_m == 64 { 2 } else { 1 };
    let warps_n = if tile_n == 128 && warps_m == 1 { 8 } else { 4 };
    (warps_m, warps_n, warps_m * warps_n * 32)
}

/// Exact SMEM geometry `(a_bytes, w_smem_row_bytes, w_codes_bytes, scale_slot_stride, w_scales_bytes)`
/// for a weight-only grouped GEMM stage (`plan_weight_only_gmm` and `build_gmm_weight_only` share one owner).
pub const fn weight_only_stage_layout(
    scale_mode: GemmScaleMode,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
) -> (u32, u32, u32, u32, u32) {
    let is_nvfp4 = matches!(scale_mode, GemmScaleMode::WeightOnlyNvFp4);
    let (code_bits, block) = weight_only_codes(scale_mode);
    let a_bytes = tile_m * tile_k * 2;
    let w_row_tile_bytes = tile_k * code_bits / 8;
    let w_smem_row_bytes = if is_nvfp4 && w_row_tile_bytes == 32 { 48 } else { w_row_tile_bytes };
    let w_codes_bytes = tile_n * w_smem_row_bytes;
    let k_grps = tile_k / block;
    let scale_slot_stride = if is_nvfp4 && k_grps == 4 {
        16
    } else if !is_nvfp4 && k_grps == 2 {
        8
    } else {
        k_grps
    };
    let w_scales_bytes = tile_n * scale_slot_stride;
    (a_bytes, w_smem_row_bytes, w_codes_bytes, scale_slot_stride, w_scales_bytes)
}

const fn weight_only_tile_m_ok(tile_m: u32, is_gated: bool, tcgen05: bool) -> bool {
    if tile_m == 16 || tile_m == 32 {
        true
    } else if tcgen05 {
        tile_m == 64 || tile_m == 128
    } else {
        tile_m == 64 && !is_gated
    }
}

const fn weight_only_tile_n_ok(tile_n: u32, is_gated: bool) -> bool {
    if tile_n == 64 || tile_n == 128 {
        true
    } else {
        tile_n == 32 && !is_gated
    }
}

/// Number of double-buffered TMEM turns used by Blackwell `tcgen05` weight-only grouped GEMM.
pub const WEIGHT_ONLY_TMEM_TURNS: u32 = 2;

/// Whether a weight-only grouped GEMM uses Blackwell's transposed `tcgen05` `W`-as-`A` mainloop
/// (`weight_only::build_tcgen05_weight_only`): `BlackwellTcgen05Tmem` with `tile_n >= 64` (since
/// `tcgen05.mma.cta_group::1` requires `M_mma = tile_n ∈ {64, 128}`).
pub const fn weight_only_uses_tcgen05(family: NvidiaIsaFamily, tile_n: u32) -> bool {
    matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && tile_n >= 64
}

/// Single owner predicate for whether a planned GEMM runs `weight_only::build_tcgen05_weight_only`.
pub const fn is_weight_only_tcgen05(req: GemmPlanRequest, plan: GemmLaunchPlan) -> bool {
    req.scale_mode.is_weight_only() && weight_only_uses_tcgen05(plan.exec_family(), plan.tile_n)
}

/// Eligibility predicate for Blackwell (`sm_100a`/`sm_103a`) transposed `W`-as-`A` native
/// block-scaled (`BlockScaledNvFp4` / `BlockScaledMxFp8`) grouped GEMM (`tile_n = 128`,
/// `tile_m ∈ {16, 32, 64}` -> zero 128-row token padding waste and native FP4/FP8 tensor cores).
pub const fn block_scaled_was_a_eligible(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    b_kn: bool,
    b_parts: u8,
) -> bool {
    matches!(req.kind, GemmKernelKind::GroupedGmm)
        && matches!(
            req.scale_mode,
            GemmScaleMode::BlockScaledNvFp4 | GemmScaleMode::BlockScaledMxFp8
        )
        && matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && facts.supports_tma
        && !b_kn
        && b_parts != 0
        && b_parts <= 2
        && !req.uses_clc
        && !req.epilogue.is_gated_packed()
        && !req.output_dtype.is_block_quant()
}

const fn is_was_a_request(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
    requested_cluster: u32,
) -> bool {
    block_scaled_was_a_eligible(req, facts, rows.b_n_minor, 1)
        && rows.b_tma
        && requested_cluster <= 2
        && matches!(req.requested_tile_m, 8 | 16 | 32 | 64)
}

/// Single owner predicate for whether a planned GEMM runs `weight_only::build_tcgen05_block_scaled_was_a`.
pub const fn is_block_scaled_tcgen05_was_a(req: GemmPlanRequest, plan: GemmLaunchPlan) -> bool {
    matches!(req.kind, GemmKernelKind::GroupedGmm)
        && matches!(
            req.scale_mode,
            GemmScaleMode::BlockScaledNvFp4 | GemmScaleMode::BlockScaledMxFp8
        )
        && matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && ((plan.cluster_ctas == 1
            && !plan.uses_cta_group_2
            && plan.tile_n == 128
            && matches!(plan.tile_m, 8 | 16 | 32 | 64))
            || (plan.cluster_ctas == 2
                && plan.uses_cta_group_2
                && plan.tile_n == 256
                && matches!(plan.tile_m, 16 | 32 | 64)))
}

/// Epilogue SMEM element width (`2` B for direct BF16/F16 transpose, `4` B for F32/hooked/scaled)
/// shared by `plan_block_scaled_was_a_gmm`, `cost::gemm_tile`, `grouped::plan_grouped_gmm_called`,
/// and `weight_only::build_tcgen05_block_scaled_was_a`.
pub const fn block_scaled_was_a_ep_elem_bytes(req: GemmPlanRequest, elem_ops: bool) -> u32 {
    if !elem_ops
        && !req.accumulate
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && matches!(req.output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16)
    {
        2
    } else {
        4
    }
}

const fn blackwell_plain_dense_tma_base(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    b_parts: u8,
) -> bool {
    matches!(req.kind, GemmKernelKind::Dense)
        && matches!(req.scale_mode, GemmScaleMode::None)
        && matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && facts.supports_tma
        && matches!(
            req.output_dtype,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32
        )
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && b_parts == 1
}

/// Eligibility predicate for Blackwell (`sm_100a`/`sm_103a`) dense swapped-A/B execution
/// (`C^T[N, M] = B[N, K] @ A[M, K]^T`, `M_mma = tile_n = 128 * cta_group`, `N_mma = tile_m`):
/// eliminates `M < 64` (1-CTA) and `M < 128` (2-CTA) padding waste while preserving full-rate
/// `M_mma ∈ {128, 256}` `tcgen05.mma` utilization and `B128` 2D TMA store / coalesced stores.
pub const fn blackwell_dense_swapped_ab_eligible(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    b_parts: u8,
) -> bool {
    blackwell_plain_dense_tma_base(req, facts, b_parts)
        && matches!(
            req.dtype,
            MmaDType::Bf16 | MmaDType::F16 | MmaDType::F8E4M3 | MmaDType::F8E5M2 | MmaDType::Tf32
        )
        && !req.accumulate
        && !req.uses_clc
}

/// Single owner predicate for whether a planned dense Blackwell `tcgen05` kernel executes swapped
/// `C^T[N, M] = B[N, K] @ A[M, K]^T`. Uniquely identified by `tile_n == 128 * cg` and
/// `tile_m < 64 * cg` (`tile_m ∈ {8, 16, 32}` for 1-CTA; `{16, 32, 64}` for 2-CTA), strictly
/// disjoint from unswapped `tcgen05` (`tile_m >= 64 * cg`).
pub const fn is_blackwell_dense_swapped_ab(req: GemmPlanRequest, plan: GemmLaunchPlan) -> bool {
    let cg = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.kind, GemmKernelKind::Dense)
        && matches!(req.scale_mode, GemmScaleMode::None)
        && plan.uses_tma
        && plan.b_uses_tma
        && plan.tile_n == 128 * cg
        && plan.tile_m < 64 * cg
        && matches!(plan.tile_m, 8 | 16 | 32 | 64)
}

/// Single owner for the per-turn TMEM column stride of Blackwell dense swapped-A/B (`tile_m`
/// columns per turn so `2 * tile_m` fits tightly inside `next_tmem_pow2(2 * tile_m)` for `LiveBuffers`).
pub(crate) const fn blackwell_swapped_ab_tmem_turn_stride(tile_m: u32) -> u32 {
    tile_m
}

/// Derives the `B128`-swizzled transpose epilogue SMEM box `(chunk_m, bufs, smem_bytes)` for
/// Blackwell dense swapped-A/B (`128` output columns per CTA × `chunk_m` output rows per pass).
/// Double-buffering is only enabled when `allow_double` holds and more than one chunk/tile can
/// issue (`persistent || tile_m > chunk_m`), avoiding dead second-buffer SMEM on single-chunk
/// non-persistent launches.
pub const fn blackwell_swapped_ab_epilogue_box(
    out_dtype: GemmOutputDType,
    tile_m: u32,
    avail_smem: u32,
    allow_double: bool,
    persistent: bool,
) -> (u32, u32, u32) {
    let (chunk_m, row_bytes) = match out_dtype {
        GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
            let cm = if tile_m >= 32 { 32 } else { tile_m };
            (cm, 256u32)
        }
        GemmOutputDType::F32 => {
            let cm = if tile_m >= 16 { 16 } else { tile_m };
            (cm, 512u32)
        }
        _ => return (0, 0, 0),
    };
    if chunk_m == 0 || !chunk_m.is_multiple_of(8) {
        return (0, 0, 0);
    }
    let one = chunk_m * row_bytes;
    if one > avail_smem {
        return (0, 0, 0);
    }
    if allow_double && (persistent || tile_m > chunk_m) && one * 2 <= avail_smem {
        (chunk_m, 2, one * 2)
    } else {
        (chunk_m, 1, one)
    }
}

/// Whether a dense Blackwell `tcgen05` `cta_group::2` request may run 2-subtile wide-N tiling
/// (`tile_m == 256`, `tile_n ∈ {384, 512}`, `tmem_turns == 1`), sharing one `A[128, tile_k]` SMEM
/// tile across two `tcgen05.mma.cta_group::2` N-subtiles (`256 + 128` or `256 + 256`).
pub const fn blackwell_dense_wide_n_eligible(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    b_parts: u8,
) -> bool {
    blackwell_plain_dense_tma_base(req, facts, b_parts)
        && facts.supports_cta_group_2
        && matches!(
            req.dtype,
            MmaDType::Bf16 | MmaDType::F16 | MmaDType::F8E4M3 | MmaDType::F8E5M2
        )
}

/// Single owner predicate for whether a planned dense Blackwell `tcgen05` `cta_group::2` kernel
/// executes 2-subtile wide-N (`tile_m == 256`, `tile_n ∈ {384, 512}`).
pub const fn is_blackwell_wide_n_2subtile(req: GemmPlanRequest, plan: GemmLaunchPlan) -> bool {
    matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.kind, GemmKernelKind::Dense)
        && matches!(req.scale_mode, GemmScaleMode::None)
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && crate::codegen::legalize::blackwell_wide_n_tile_valid(
            plan.uses_cta_group_2,
            plan.tile_m,
            plan.tile_n,
            req.dtype,
        )
        && plan.uses_tma
        && plan.b_uses_tma
}

const fn swapped_ab_cta_group(req: GemmPlanRequest, requested_cluster: u32) -> u32 {
    if requested_cluster == 2
        || requested_cluster == 4
        || (requested_cluster == 0
            && req.requested_tile_n == 256
            && matches!(req.requested_tile_m, 16 | 32))
    {
        2
    } else {
        1
    }
}

const fn is_swapped_ab_request(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
    requested_cluster: u32,
) -> bool {
    if !blackwell_dense_swapped_ab_eligible(req, facts, 1)
        || !rows.a_tma
        || !rows.b_tma
        || !matches!(rows.a_raw, RawOperand::Elements(_))
        || !matches!(rows.b_raw, RawOperand::Elements(_))
    {
        return false;
    }
    if requested_cluster == 4 {
        facts.supports_cta_group_2
            && facts.portable_cluster_ctas >= 4
            && req.persistent
            && req.n > 256
            && blackwell_max_active_clusters(facts.multiprocessors, 4) > 0
            && matches!(req.requested_tile_m, 32 | 64)
            && matches!(req.requested_tile_n, 0 | 256)
    } else if swapped_ab_cta_group(req, requested_cluster) == 2 {
        facts.supports_cta_group_2
            && blackwell_max_active_clusters(facts.multiprocessors, 2) > 0
            && matches!(req.requested_tile_m, 16 | 32 | 64)
            && matches!(req.requested_tile_n, 0 | 256)
    } else {
        requested_cluster <= 1
            && matches!(req.requested_tile_m, 8 | 16 | 32)
            && matches!(req.requested_tile_n, 0 | 128)
    }
}

fn swapped_ab_check_b_n_minor(
    b_n_minor: bool,
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    n: u32,
    local_n: u32,
) -> Result<(), GemmPlanError> {
    if !b_n_minor {
        return Ok(());
    }
    if !gemm_row_stride_tma_aligned(dtype, n) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    match gemm_n_minor_swizzle(family, dtype, local_n, SwizzleMode::B128) {
        Some(swz) if gemm_tma_swizzle_legal(family, dtype, local_n, swz) => Ok(()),
        _ => Err(GemmPlanError::TileUnsupportedOnFamily),
    }
}

fn swapped_ab_tmem(
    takes_turns: bool,
    tile_m: u32,
    max_tmem_columns: u32,
) -> Result<(u32, u32), GemmPlanError> {
    let turn_cols = blackwell_swapped_ab_tmem_turn_stride(tile_m);
    let (tmem_turns, tmem_columns) = if takes_turns {
        derive_blackwell_tmem_turns(turn_cols, false, max_tmem_columns)?
    } else {
        (1, next_tmem_pow2(turn_cols)?)
    };
    if tmem_columns > max_tmem_columns {
        return Err(GemmPlanError::TmemBudgetExceeded);
    }
    Ok((tmem_turns, tmem_columns))
}

#[allow(clippy::implicit_saturating_sub)]
fn swapped_ab_ring_budget(
    req: GemmPlanRequest,
    raw_stage: u32,
    max_smem_bytes: u32,
    allow_double: bool,
) -> u32 {
    if req.requested_stages != 0 {
        return max_smem_bytes;
    }
    let avail = epilogue_min_ring_avail(max_smem_bytes, raw_stage, 4);
    let (_, _, ep_res) = blackwell_swapped_ab_epilogue_box(
        req.output_dtype,
        req.requested_tile_m,
        avail,
        allow_double,
        req.persistent,
    );
    if ep_res > 0 && max_smem_bytes > ep_res + 1024 {
        max_smem_bytes - ep_res
    } else {
        max_smem_bytes
    }
}

#[allow(clippy::question_mark, clippy::implicit_saturating_sub)]
fn plan_blackwell_dense_swapped_ab(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
    requested_cluster: u32,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    let cg = swapped_ab_cta_group(req, requested_cluster);
    let cluster_ctas = if requested_cluster == 4 && cg == 2 { 4 } else { cg };
    let tile_m = req.requested_tile_m;
    let tile_n = 128 * cg;
    let local_m = tile_m / cg;
    let local_n = 128u32;
    let tile_k = derive_gemm_tile_k(req, facts.family)?;
    if 256 > facts.max_threads_per_block {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !gemm_row_stride_tma_aligned(req.dtype, req.k) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    swapped_ab_check_b_n_minor(rows.b_n_minor, facts.family, req.dtype, req.n, local_n)?;
    let swizzle = derive_gemm_swizzle(facts.family, req.dtype, tile_k);
    if matches!(swizzle, SwizzleMode::None)
        || !gemm_tma_swizzle_legal(facts.family, req.dtype, tile_k, swizzle)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let persistent = req.persistent;
    let tile = (tile_m, tile_n, tile_k, cg, cluster_ctas);
    let (splits, active_ctas, grid_block_n, takes_turns) =
        gemm_grid(req, facts.family, facts, tile, persistent, false)?;
    let (tmem_turns, tmem_columns) = swapped_ab_tmem(takes_turns, tile_m, facts.max_tmem_columns)?;
    let raw_stage = placed_stage_bytes(req.dtype, local_m, local_n, tile_k, 1, false, 0)?;
    let allow_double = blackwell_dense_tma_epilogue_allowed(req, facts.family, true, true, splits);
    let budget = swapped_ab_ring_budget(req, raw_stage, facts.max_smem_bytes, allow_double);
    let (stages, stage_stride_bytes, base_smem) =
        gemm_stage_budget_bounded(raw_stage, budget, req.requested_stages, GEMM_MAX_STAGES)?;
    let ep_slack = if facts.max_smem_bytes > base_smem {
        facts.max_smem_bytes - base_smem
    } else {
        0
    };
    let (_, _, ep_smem) = blackwell_swapped_ab_epilogue_box(
        req.output_dtype,
        tile_m,
        ep_slack,
        allow_double,
        persistent,
    );
    if ep_smem == 0 {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    Ok(GemmLaunchPlan {
        family: facts.family,
        tile_m,
        tile_n,
        tile_k,
        stages,
        cluster_ctas,
        uses_cta_group_2: cg == 2,
        warpgroups: 1,
        threads_per_block: 256,
        stage_stride_bytes,
        smem_bytes: base_smem + ep_smem,
        tmem_columns,
        tmem_turns,
        grid_block_n,
        pingpong: false,
        persistent,
        uses_clc: false,
        uses_tma: true,
        b_uses_tma: true,
        splits,
        swizzle,
        active_ctas,
    })
}

/// Number of 512 B `128x4` scale-factor panels per operand per K-stage for Blackwell transposed
/// `W`-as-`A` block-scaled grouped GEMM (`NVFP4`: `tile_k / 64`, `MXFP8`/`MXFP4`: `tile_k / 128`).
pub const fn block_scaled_was_a_sf_slots(dtype: MmaDType, tile_k: u32) -> u32 {
    if matches!(dtype, MmaDType::NvFp4) {
        tile_k / 64
    } else {
        tile_k / 128
    }
}

/// Exact `rime-cute` `SmemStorage` stage byte geometry for Blackwell transposed `W`-as-`A`
/// native block-scaled grouped GEMM: `(w_off, x_off, sfa_off, sfb_off, stage_stride, sf_slots)`.
/// `local_m` is `tile_m / cta_group` (each CTA holds 128 rows of `W` and `local_m` rows of `X`).
pub const fn block_scaled_was_a_stage_layout(
    dtype: MmaDType,
    local_m: u32,
    tile_k: u32,
) -> Result<(u32, u32, u32, u32, u32, u32), GemmPlanError> {
    let Some(k_row_bytes) = dtype.checked_tile_bytes(tile_k) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let sf_slots = block_scaled_was_a_sf_slots(dtype, tile_k);
    if sf_slots == 0
        || local_m == 0
        || (k_row_bytes != 64 && k_row_bytes != 128 && k_row_bytes != 256)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let Ok(mut stage) = rime_cute::SmemStorage::new(128) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(w_off) = stage.tile(128, k_row_bytes, 1) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(x_off) = stage.tile(local_m, k_row_bytes, 1) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(sfa_off) = stage.tile(sf_slots, 512, 1) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(sfb_off) = stage.tile(sf_slots, 512, 1) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(stage_stride) = checked_align_up(stage.bytes(), 1024) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    Ok((w_off, x_off, sfa_off, sfb_off, stage_stride, sf_slots))
}

/// Exact Blackwell TMEM columns for double-buffered transposed `W`-as-`A` block-scaled grouped GEMM:
/// `next_tmem_pow2(2 * tile_m + 8 * sf_slots)`.
pub fn block_scaled_was_a_tmem_cols(
    dtype: MmaDType,
    tile_m: u32,
    tile_k: u32,
) -> Result<u32, GemmPlanError> {
    let sf_slots = block_scaled_was_a_sf_slots(dtype, tile_k);
    let Some(acc) = tile_m.checked_mul(WEIGHT_ONLY_TMEM_TURNS) else {
        return Err(GemmPlanError::TmemBudgetExceeded);
    };
    let Some(raw) = acc.checked_add(sf_slots.saturating_mul(8)) else {
        return Err(GemmPlanError::TmemBudgetExceeded);
    };
    next_tmem_pow2(raw)
}

/// Balanced expected M-row tile count across `groups` ragged groups (`rem` groups of `base + 1`
/// rows and `active_g - rem` groups of `base` rows). Shared by the planner and CM02 cost model.
pub const fn balanced_grouped_m_tiles(m: u32, groups: u32, tile_m: u32) -> u64 {
    if tile_m == 0 || m == 0 {
        return 0;
    }
    if groups <= 1 {
        return ((m - 1) / tile_m + 1) as u64;
    }
    let active_g = if m < groups { m } else { groups };
    let base = m / active_g;
    let rem = m % active_g;
    let t_base = if base == 0 {
        0u64
    } else {
        ((base - 1) / tile_m + 1) as u64
    };
    let t_plus = (base / tile_m + 1) as u64;
    ((active_g - rem) as u64)
        .saturating_mul(t_base)
        .saturating_add((rem as u64).saturating_mul(t_plus))
}

/// Reservation-, TMEM-, register-, and thread-aware resident CTA occupancy for Blackwell
/// transposed `W`-as-`A` block-scaled grouped GEMM (256 threads/CTA, >=96 regs/thread budget).
pub const fn block_scaled_was_a_occupancy(
    facts: NvidiaTargetFacts,
    smem_bytes: u32,
    tmem_columns: u32,
) -> u32 {
    if smem_bytes == 0 || tmem_columns == 0 {
        return 1;
    }
    let cta_smem = smem_bytes.saturating_add(facts.reserved_smem_per_cta);
    let by_smem = facts.smem_per_sm / cta_smem;
    let by_tmem = facts.max_tmem_columns / tmem_columns;
    let by_thr = facts.resident_threads / 256;
    let by_regs = facts.block_registers / (256 * 96);
    let by_blks = facts.resident_blocks;
    let mut occ = by_smem;
    if by_tmem < occ { occ = by_tmem; }
    if by_thr < occ { occ = by_thr; }
    if by_regs < occ { occ = by_regs; }
    if by_blks < occ { occ = by_blks; }
    if occ >= 1 { occ } else { 1 }
}

type WasATrailer = (u32, u32, u32, u32, u32, u32);

/// Shared `rime-cute` `SmemStorage` trailer layout `(ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes)`
/// for Blackwell `tcgen05` `W`-as-`A` and weight-only grouped GEMM kernels.
const fn grouped_tcgen05_trailer_layout(
    tile_m: u32,
    ep_cols: u32,
    ep_rows: u32,
    ep_elem_bytes: u32,
    stages: u32,
    bars_per_stage: u32,
    groups: u32,
) -> Result<(u32, u32, u32, u32, u32), GemmPlanError> {
    if stages == 0 || groups == 0 || ep_rows == 0 || !tile_m.is_multiple_of(ep_rows) {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let Some(mbar_stage) = stages.checked_mul(bars_per_stage) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(mbar_bars) = mbar_stage.checked_add(WEIGHT_ONLY_TMEM_TURNS * 2) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(mbar_raw) = mbar_bars.checked_mul(8) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(mbar_bytes) = mbar_raw.checked_add(16) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(prefix_len) = groups.checked_add(1) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(mut tail) = rime_cute::SmemStorage::new(128) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(ep_rel) = tail.tile(ep_rows, ep_cols, ep_elem_bytes) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(mbar_rel) = tail.tile(1, mbar_bytes, 1) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(prefix_rel) = tail.tile(prefix_len, 1, 4) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(gath_rel) = tail.tile(tile_m, 1, 4) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(trailer_bytes) = checked_align_up(tail.bytes(), 1024) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    Ok((ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes))
}

/// Exact trailer layout `(ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes)` for Blackwell
/// transposed `W`-as-`A` block-scaled grouped GEMM (`cta_group ∈ {1, 2}` reserves `peer_full_bars`
/// when `cta_group == 2`, and `ep_elem_bytes ∈ {2, 4}` sizes the epilogue transpose buffer).
pub const fn block_scaled_was_a_trailer_layout_for_ep(
    tile_m: u32,
    ep_rows: u32,
    ep_elem_bytes: u32,
    stages: u32,
    groups: u32,
    cta_group: u32,
) -> Result<(u32, u32, u32, u32, u32), GemmPlanError> {
    if ep_elem_bytes != 2 && ep_elem_bytes != 4 {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let bars_per_stage = 2u32 + ((cta_group == 2) as u32);
    grouped_tcgen05_trailer_layout(
        tile_m, 128, ep_rows, ep_elem_bytes, stages, bars_per_stage, groups,
    )
}

const fn block_scaled_was_a_min_base(
    tile_m: u32,
    stages: u32,
    stage_stride: u32,
    groups: u32,
    cta_group: u32,
    ep_elem_bytes: u32,
    max_smem_bytes: u32,
) -> Result<(WasATrailer, u32, u32), GemmPlanError> {
    let Some(ring) = stage_stride.checked_mul(stages) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let min_ep = if tile_m > 8 { 8 } else { tile_m };
    let Ok((ep_rel0, mbar_rel0, prefix_rel0, gath_rel0, tr0)) =
        block_scaled_was_a_trailer_layout_for_ep(tile_m, min_ep, ep_elem_bytes, stages, groups, cta_group)
    else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(base0) = ring.checked_add(tr0) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    if base0 > max_smem_bytes {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    Ok(((min_ep, ep_rel0, mbar_rel0, prefix_rel0, gath_rel0, tr0), ring, base0))
}

/// Resolved `(ep_rows, ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes)` for Blackwell
/// transposed `W`-as-`A` block-scaled grouped GEMM: starts at `min_ep = min(tile_m, 8)` to
/// maximize deep-stage fit and residency, then expands `ep_rows` to the largest divisor of
/// `tile_m` preserving residency.
#[allow(clippy::too_many_arguments)]
pub const fn block_scaled_was_a_resolved_layout(
    tile_m: u32,
    stages: u32,
    stage_stride: u32,
    groups: u32,
    tmem_columns: u32,
    cta_group: u32,
    ep_elem_bytes: u32,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32, u32, u32, u32), GemmPlanError> {
    let Ok((mut best, ring, base0)) = block_scaled_was_a_min_base(
        tile_m,
        stages,
        stage_stride,
        groups,
        cta_group,
        ep_elem_bytes,
        facts.max_smem_bytes,
    ) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let min_ep = best.0;
    let target_occ = block_scaled_was_a_occupancy(facts, base0, tmem_columns);
    let mut ep = tile_m;
    while ep > min_ep {
        if tile_m.is_multiple_of(ep)
            && let Ok((er, mr, pr, gr, tr)) = block_scaled_was_a_trailer_layout_for_ep(
                tile_m,
                ep,
                ep_elem_bytes,
                stages,
                groups,
                cta_group,
            )
            && let Some(tot) = ring.checked_add(tr)
            && tot <= facts.max_smem_bytes
            && block_scaled_was_a_occupancy(facts, tot, tmem_columns) >= target_occ
        {
            best = (ep, er, mr, pr, gr, tr);
            break;
        }
        ep /= 2;
    }
    Ok(best)
}

#[allow(clippy::too_many_arguments)]
const fn block_scaled_was_a_try_stages(
    tile_m: u32,
    stages: u32,
    stage_stride: u32,
    groups: u32,
    tmem_columns: u32,
    cta_group: u32,
    ep_elem_bytes: u32,
    cap: u32,
    facts: NvidiaTargetFacts,
) -> Option<u32> {
    let Ok((_, _, _, _, _, tr)) = block_scaled_was_a_resolved_layout(
        tile_m, stages, stage_stride, groups, tmem_columns, cta_group, ep_elem_bytes, facts,
    ) else {
        return None;
    };
    let Some(ring) = stage_stride.checked_mul(stages) else {
        return None;
    };
    let Some(tot) = ring.checked_add(tr) else {
        return None;
    };
    if tot <= cap && tot <= facts.max_smem_bytes {
        Some(tot)
    } else {
        None
    }
}

fn block_scaled_was_a_scan_stages(
    geom: (u32, u32, u32, u32, u32, u32),
    stage_bounds: (u32, u32),
    cap: u32,
    facts: NvidiaTargetFacts,
) -> Option<(u32, u32)> {
    let (tile_m, stage_stride_bytes, groups, tmem_columns, cta_group, ep_elem_bytes) = geom;
    let (min_s, max_s) = stage_bounds;
    let mut chosen = None;
    let mut s = max_s;
    while s >= min_s {
        if let Some(smem) = block_scaled_was_a_try_stages(
            tile_m, s, stage_stride_bytes, groups, tmem_columns, cta_group, ep_elem_bytes, cap, facts,
        ) {
            chosen = Some((s, smem));
            break;
        }
        s -= 1;
    }
    chosen
}

#[allow(clippy::too_many_arguments)]
fn block_scaled_was_a_pick_stages(
    tile_m: u32,
    stage_stride_bytes: u32,
    groups: u32,
    tmem_columns: u32,
    cta_group: u32,
    ep_elem_bytes: u32,
    k_row_bytes: u32,
    auto_bounds: (u32, u32),
    single_wave: bool,
    facts: NvidiaTargetFacts,
) -> Option<(u32, u32)> {
    let (max_auto, max_occ) = auto_bounds;
    let geom = (tile_m, stage_stride_bytes, groups, tmem_columns, cta_group, ep_elem_bytes);
    if single_wave {
        return block_scaled_was_a_scan_stages(geom, (1, max_auto), facts.max_smem_bytes, facts);
    }
    let mut chosen = None;
    let mut occ = max_occ;
    while occ >= 2 && chosen.is_none() {
        let cap = weight_only_cta_smem_cap(facts, occ);
        // Keep deep 256 B/row rings (`tile_k=512` FP4 / `tile_k=256` MXFP8) at 4-5 stages
        // unless >=3 stages also fit at multi-CTA occupancy.
        let min_s = if (occ >= 3 || k_row_bytes >= 256) && max_auto >= 3 {
            3u32
        } else {
            2u32
        };
        if cap > 0 {
            chosen = block_scaled_was_a_scan_stages(geom, (min_s, max_auto), cap, facts);
        }
        occ -= 1;
    }
    if chosen.is_some() {
        chosen
    } else {
        block_scaled_was_a_scan_stages(geom, (1, max_auto), facts.max_smem_bytes, facts)
    }
}

const fn block_scaled_was_a_cta_tile(
    tile_m: u32,
    req_n: u32,
    requested_cluster: u32,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32), GemmPlanError> {
    if requested_cluster == 2 || req_n == 256 {
        if requested_cluster == 1
            || (req_n > 0 && req_n != 256)
            || !matches!(tile_m, 16 | 32 | 64)
            || !facts.supports_cta_group_2
            || blackwell_max_active_clusters(facts.multiprocessors, 2) == 0
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        Ok((2, 256))
    } else if requested_cluster == 1 || req_n == 128 || tile_m == 8 || req_n == 0 {
        if req_n > 0 && req_n != 128 {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        Ok((1, 128))
    } else {
        Err(GemmPlanError::TileUnsupportedOnFamily)
    }
}

const fn block_scaled_was_a_tile_k(
    req_k: u32,
    k: u32,
    is_fp4: bool,
) -> Result<u32, GemmPlanError> {
    let tile_k = if req_k > 0 {
        req_k
    } else if k > 128 {
        256
    } else {
        128
    };
    let legal_k = if is_fp4 {
        matches!(tile_k, 128 | 256 | 512)
    } else {
        matches!(tile_k, 128 | 256)
    };
    if legal_k {
        Ok(tile_k)
    } else {
        Err(GemmPlanError::TileUnsupportedOnFamily)
    }
}

#[allow(clippy::too_many_arguments)]
fn block_scaled_was_a_select_stages(
    tile_m: u32, requested_stages: u32, stage_stride_bytes: u32, groups: u32,
    tmem_columns: u32, cta_group: u32, ep_elem_bytes: u32, k_row_bytes: u32,
    auto_bounds: (u32, u32), single_wave: bool, facts: NvidiaTargetFacts,
) -> Result<(u32, u32), GemmPlanError> {
    if requested_stages > 0 {
        let Some(smem) = block_scaled_was_a_try_stages(
            tile_m, requested_stages, stage_stride_bytes, groups, tmem_columns,
            cta_group, ep_elem_bytes, facts.max_smem_bytes, facts,
        ) else {
            return Err(GemmPlanError::SmemBudgetExceeded);
        };
        Ok((requested_stages, smem))
    } else {
        let Some(pair) = block_scaled_was_a_pick_stages(
            tile_m, stage_stride_bytes, groups, tmem_columns, cta_group,
            ep_elem_bytes, k_row_bytes, auto_bounds, single_wave, facts,
        ) else {
            return Err(GemmPlanError::SmemBudgetExceeded);
        };
        Ok(pair)
    }
}

fn block_scaled_was_a_active_ctas(
    facts: NvidiaTargetFacts,
    total_tiles: u64,
    cta_group: u32,
    occ: u32,
) -> u32 {
    if cta_group == 2 {
        let pair_cap = ((facts.multiprocessors as u64).saturating_mul(occ as u64) / 2).max(1);
        let active_pairs = total_tiles.min(pair_cap).max(1);
        active_pairs.saturating_mul(2).min(u32::MAX as u64) as u32
    } else {
        let sm_cap = (facts.multiprocessors as u64).saturating_mul(occ as u64).max(1);
        total_tiles.min(sm_cap).max(1).min(u32::MAX as u64) as u32
    }
}

const fn block_scaled_was_a_swizzle(is_fp4: bool, tile_k: u32) -> SwizzleMode {
    if is_fp4 && tile_k == 128 { SwizzleMode::B64 } else { SwizzleMode::B128 }
}

pub(crate) fn plan_block_scaled_was_a_gmm_with_ep(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    a_tma: bool,
    requested_cluster: u32,
    ep_elem_bytes: u32,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    let tile_m = req.requested_tile_m;
    let legal_m = matches!(tile_m, 8 | 16 | 32 | 64);
    if !legal_m || req.requested_splits > 1 || 256 > facts.max_threads_per_block {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if req.requested_stages > GEMM_MAX_STAGES {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let (cta_group, tile_n) =
        block_scaled_was_a_cta_tile(tile_m, req.requested_tile_n, requested_cluster, facts)?;
    let local_m = tile_m / cta_group;
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let tile_k = block_scaled_was_a_tile_k(req.requested_tile_k, req.k, is_fp4)?;
    let k_row_bytes = match req.dtype.checked_tile_bytes(tile_k) {
        Some(b) => b,
        None => return Err(GemmPlanError::SmemBudgetExceeded),
    };
    let (_, _, _, _, stage_stride_bytes, _) =
        block_scaled_was_a_stage_layout(req.dtype, local_m, tile_k)?;
    let tmem_columns = block_scaled_was_a_tmem_cols(req.dtype, tile_m, tile_k)?;
    if tmem_columns > facts.max_tmem_columns {
        return Err(GemmPlanError::TmemBudgetExceeded);
    }
    let n_tiles = req.n.div_ceil(tile_n);
    let est_m_tiles = balanced_grouped_m_tiles(req.m, req.groups, tile_m);
    let total_tiles = est_m_tiles.saturating_mul(n_tiles as u64);
    let total_ctas = total_tiles.saturating_mul(cta_group as u64);
    let single_wave = total_ctas <= facts.multiprocessors as u64;
    let k_steps = req.k.div_ceil(tile_k).max(1);
    let max_fit_stages = (facts.max_smem_bytes / stage_stride_bytes).max(1);
    let capped_stages = k_steps.min(max_fit_stages).min(GEMM_MAX_STAGES);
    let max_auto = if capped_stages < 2 { 2 } else { capped_stages };
    let max_occ = block_scaled_was_a_occupancy(facts, 1, tmem_columns);
    let (stages, smem_bytes) = block_scaled_was_a_select_stages(
        tile_m,
        req.requested_stages,
        stage_stride_bytes,
        req.groups,
        tmem_columns,
        cta_group,
        ep_elem_bytes,
        k_row_bytes,
        (max_auto, max_occ),
        single_wave,
        facts,
    )?;
    let occ = block_scaled_was_a_occupancy(facts, smem_bytes, tmem_columns);
    let active_ctas = block_scaled_was_a_active_ctas(facts, total_tiles, cta_group, occ);
    let swizzle = block_scaled_was_a_swizzle(is_fp4, tile_k);
    let uses_tma = matches!(req.gather_mode, GemmGatherMode::None) && a_tma;
    Ok(GemmLaunchPlan {
        family: facts.family,
        tile_m,
        tile_n,
        tile_k,
        stages,
        cluster_ctas: cta_group,
        uses_cta_group_2: cta_group == 2,
        warpgroups: 1,
        threads_per_block: 256,
        stage_stride_bytes,
        smem_bytes,
        tmem_columns,
        tmem_turns: WEIGHT_ONLY_TMEM_TURNS,
        grid_block_n: 1,
        pingpong: false,
        persistent: true,
        uses_clc: false,
        uses_tma,
        b_uses_tma: true,
        splits: 1,
        swizzle,
        active_ctas,
    })
}

fn plan_block_scaled_was_a_gmm(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    rows: GemmRows,
    requested_cluster: u32,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    plan_block_scaled_was_a_gmm_with_ep(
        req,
        facts,
        rows.a_tma,
        requested_cluster,
        block_scaled_was_a_ep_elem_bytes(req, false),
    )
}

/// Derives `rime-cute` `SmemStorage` stage byte geometry for Blackwell `tcgen05` weight-only
/// grouped GEMM: `(w_off, x_off, stage_stride_bytes, atom_bytes)`.
pub const fn weight_only_tcgen05_stage_layout(
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
) -> Result<(u32, u32, u32, u32), GemmPlanError> {
    let Ok(mut stage) = rime_cute::SmemStorage::new(128) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(w_off) = stage.tile(tile_n, tile_k, 2) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Ok(x_off) = stage.tile(tile_m, tile_k, 2) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(stage_stride) = checked_align_up(stage.bytes(), 1024) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let atom_bytes = if tile_k >= 64 { 128 } else { 64 };
    Ok((w_off, x_off, stage_stride, atom_bytes))
}

/// Minimum epilogue row count staged per pass in Blackwell `tcgen05` weight-only `ep_smem`:
/// `16` rows (`<= 8 KiB`) when `tile_m > 16`, freeing SMEM so `tile_k=128` and async packed-W
/// rings fit at 2 CTAs/SM while `weight_only_tcgen05_resolved_layout` expands `ep_rows` back up
/// to the largest divisor of `tile_m` that preserves residency, stage count, and packed ring depth.
pub const fn weight_only_tcgen05_min_ep_rows(tile_m: u32) -> u32 {
    if tile_m > 16 { 16 } else { tile_m }
}

/// Complete Blackwell `tcgen05` weight-only trailer + async packed-W SMEM layout shared by
/// `plan_weight_only_gmm` and `weight_only::WeightOnlyCuteLayout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightOnlyTcgen05Layout {
    pub ep_rows: u32,
    pub ep_rel: u32,
    pub mbar_rel: u32,
    pub prefix_rel: u32,
    pub gath_rel: u32,
    pub trailer_bytes: u32,
    pub packed_stages: u32,
    pub packed_slot_bytes: u32,
    pub packed_ring_bytes: u32,
}

/// Asynchronous multi-stage `cp.async` packed-W + scale SMEM ring sizing for Blackwell `tcgen05`
/// NVFP4 weight-only GEMMs (`tile_n == 128`, `tile_k ∈ {64, 128}`, `K % 64 == 0`):
/// derives exact slot width (`tile_n * (tile_k / 2 + tile_k / 16)`) and maximum depth from actual
/// `K` steps, `CP_ASYNC_PENDING + 1`, and remaining SMEM inside the same resident-CTA tier as
/// `base_smem`.
pub const fn weight_only_tcgen05_packed_ring(
    scale_mode: GemmScaleMode,
    req_k: u32,
    tile_n: u32,
    tile_k: u32,
    base_smem: u32,
    facts: NvidiaTargetFacts,
) -> (u32, u32, u32) {
    if !matches!(scale_mode, GemmScaleMode::WeightOnlyNvFp4)
        || tile_n != 128
        || (tile_k != 128 && tile_k != 64)
        || !req_k.is_multiple_of(64)
    {
        return (0, 0, 0);
    }
    let slot_bytes: u32 = tile_n * (tile_k / 2 + tile_k / 16);
    let cap2 = weight_only_cta_smem_cap(facts, 2);
    let tier_cap = if cap2 > 0 && base_smem <= cap2 { cap2 } else { facts.max_smem_bytes };
    if base_smem >= tier_cap {
        return (0, 0, 0);
    }
    let slack = tier_cap - base_smem;
    let smem_slots = slack / slot_bytes;
    let k_steps = req_k.div_ceil(tile_k);
    let hw_cap = crate::codegen::prefetch::CP_ASYNC_PENDING + 1;
    let by_k = if k_steps < hw_cap { k_steps } else { hw_cap };
    let mut p_stages: u32 = if smem_slots < by_k { smem_slots } else { by_k };
    while p_stages >= 2 {
        let Some(raw) = slot_bytes.checked_mul(p_stages) else {
            p_stages -= 1;
            continue;
        };
        let Some(aligned) = checked_align_up(raw, 1024) else {
            p_stages -= 1;
            continue;
        };
        if let Some(total) = base_smem.checked_add(aligned)
            && total <= tier_cap
        {
            return (p_stages, slot_bytes, aligned);
        }
        p_stages -= 1;
    }
    (0, 0, 0)
}

/// Derives exact `rime-cute` `SmemStorage` trailer byte geometry for an explicit `ep_rows`
/// staging height (`(ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes)`).
pub const fn weight_only_tcgen05_trailer_layout_for_ep(
    tile_m: u32,
    tile_n: u32,
    ep_rows: u32,
    stages: u32,
    groups: u32,
) -> Result<(u32, u32, u32, u32, u32), GemmPlanError> {
    grouped_tcgen05_trailer_layout(tile_m, tile_n, ep_rows, 4, stages, 2, groups)
}

/// Minimum-trailer (`ep_rows = min(tile_m, 16)`) layout used during K-depth and stage-count fitting.
pub const fn weight_only_tcgen05_trailer_layout(
    tile_m: u32,
    tile_n: u32,
    stages: u32,
    groups: u32,
) -> Result<(u32, u32, u32, u32, u32), GemmPlanError> {
    weight_only_tcgen05_trailer_layout_for_ep(
        tile_m,
        tile_n,
        weight_only_tcgen05_min_ep_rows(tile_m),
        stages,
        groups,
    )
}

/// Selects the largest power-of-two `ep_rows` dividing `tile_m` (`>= min(tile_m, 16)`) that
/// preserves the resident-CTA SMEM tier (`2` CTAs/SM when achievable), mainloop `stages`, and
/// maximum async `cp.async` packed-W ring depth (`packed_stages`).
pub const fn weight_only_tcgen05_resolved_layout(
    req: GemmPlanRequest,
    tile: (u32, u32, u32),
    stages: u32,
    stage_stride: u32,
    facts: NvidiaTargetFacts,
) -> Result<WeightOnlyTcgen05Layout, GemmPlanError> {
    let (tile_m, tile_n, tile_k) = tile;
    let min_ep = weight_only_tcgen05_min_ep_rows(tile_m);
    let Ok((min_ep_rel, min_mbar, min_pref, min_gath, min_trailer)) =
        weight_only_tcgen05_trailer_layout_for_ep(tile_m, tile_n, min_ep, stages, req.groups)
    else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(ring) = stage_stride.checked_mul(stages) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(min_base) = ring.checked_add(min_trailer) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    if min_base > facts.max_smem_bytes {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let cap2 = weight_only_cta_smem_cap(facts, 2);
    let tier_cap = if cap2 > 0 && min_base <= cap2 { cap2 } else { facts.max_smem_bytes };
    let (min_p, min_slot, min_packed) = weight_only_tcgen05_packed_ring(
        req.scale_mode,
        req.k,
        tile_n,
        tile_k,
        min_base,
        facts,
    );
    let mut ep = tile_m;
    while ep > min_ep {
        if tile_m.is_multiple_of(ep)
            && let Ok((ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes)) =
                weight_only_tcgen05_trailer_layout_for_ep(tile_m, tile_n, ep, stages, req.groups)
            && let Some(base) = ring.checked_add(trailer_bytes)
            && base <= tier_cap
        {
            let (ep_p, ep_slot, ep_packed) = weight_only_tcgen05_packed_ring(
                req.scale_mode,
                req.k,
                tile_n,
                tile_k,
                base,
                facts,
            );
            if (min_p < 2 || ep_p >= 2)
                && let Some(total) = base.checked_add(ep_packed)
                && total <= tier_cap
            {
                return Ok(WeightOnlyTcgen05Layout {
                    ep_rows: ep,
                    ep_rel,
                    mbar_rel,
                    prefix_rel,
                    gath_rel,
                    trailer_bytes,
                    packed_stages: ep_p,
                    packed_slot_bytes: ep_slot,
                    packed_ring_bytes: ep_packed,
                });
            }
        }
        ep /= 2;
    }
    Ok(WeightOnlyTcgen05Layout {
        ep_rows: min_ep,
        ep_rel: min_ep_rel,
        mbar_rel: min_mbar,
        prefix_rel: min_pref,
        gath_rel: min_gath,
        trailer_bytes: min_trailer,
        packed_stages: min_p,
        packed_slot_bytes: min_slot,
        packed_ring_bytes: min_packed,
    })
}

/// Single-owner query for `(ep_rows, packed_stages)` of a planned Blackwell `tcgen05` weight-only
/// launch (used by `grouped.rs` ABI/symbol naming to stay exact with `WeightOnlyCuteLayout`).
pub const fn weight_only_tcgen05_plan_ep_and_packed(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
) -> (u32, u32) {
    if !is_weight_only_tcgen05(req, plan) {
        return (plan.tile_m, 0);
    }
    match weight_only_tcgen05_resolved_layout(
        req,
        (plan.tile_m, plan.tile_n, plan.tile_k),
        plan.stages,
        plan.stage_stride_bytes,
        facts,
    ) {
        Ok(layout) => (layout.ep_rows, layout.packed_stages),
        Err(_) => (plan.tile_m, 0),
    }
}

const fn weight_only_tile_k_ok(tile_k: u32, tcgen05: bool) -> bool {
    tile_k == 32 || tile_k == 64 || (tcgen05 && tile_k == 128)
}

/// Reservation-aware dynamic SMEM ceiling per CTA when `c` CTAs reside on one SM.
const fn weight_only_cta_smem_cap(facts: NvidiaTargetFacts, c: u32) -> u32 {
    if c == 0 {
        return 0;
    }
    let per_cta = facts.smem_per_sm / c;
    if per_cta <= facts.reserved_smem_per_cta {
        return 0;
    }
    let usable = per_cta - facts.reserved_smem_per_cta;
    if usable < facts.max_smem_bytes { usable } else { facts.max_smem_bytes }
}

/// Whether Blackwell `tcgen05` weight-only `(tile_m, tile_n, tile_k)` fits within `cap` bytes
/// and `max_tmem_columns` for `requested_stages` (when `> 0`) or at least `min_s` automatic stages.
#[allow(clippy::too_many_arguments)]
fn weight_only_tcgen05_k_fits(
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    groups: u32,
    cap: u32,
    max_tmem_columns: u32,
    requested_stages: u32,
    min_s: u32,
) -> bool {
    let Ok((_, _, stride, _)) = weight_only_tcgen05_stage_layout(tile_m, tile_n, tile_k) else {
        return false;
    };
    let smem_ok = if requested_stages > 0 {
        weight_only_tcgen05_smem_for(tile_m, tile_n, stride, requested_stages, groups, cap).is_ok()
    } else {
        weight_only_tcgen05_smem_for(tile_m, tile_n, stride, min_s, groups, cap).is_ok()
    };
    if !smem_ok {
        return false;
    }
    let Some(raw_cols) = tile_m.checked_mul(WEIGHT_ONLY_TMEM_TURNS) else {
        return false;
    };
    let Ok(tmem_cols) = next_tmem_pow2(raw_cols) else {
        return false;
    };
    tmem_cols <= max_tmem_columns
}

/// Widest fitting `tile_k` (`128`/`64`/`32`, or pinned `req.requested_tile_k`) for one Blackwell
/// `tcgen05` weight-only `(tile_m, tile_n)`, favoring reservation-aware 2-CTA occupancy and
/// honoring any explicit `requested_stages` pin, returning `0` when no legal `tile_k` fits.
#[allow(clippy::too_many_arguments)]
fn weight_only_tcgen05_pick_k_in_cap(
    tile_m: u32,
    tile_n: u32,
    req: GemmPlanRequest,
    cap: u32,
    max_tmem: u32,
    req_s: u32,
    min_s: u32,
    try_32: bool,
) -> u32 {
    if cap == 0 {
        return 0;
    }
    if req.k >= 128
        && weight_only_tcgen05_k_fits(tile_m, tile_n, 128, req.groups, cap, max_tmem, req_s, min_s)
    {
        return 128;
    }
    if req.k >= 64
        && weight_only_tcgen05_k_fits(tile_m, tile_n, 64, req.groups, cap, max_tmem, req_s, min_s)
    {
        return 64;
    }
    if try_32
        && weight_only_tcgen05_k_fits(tile_m, tile_n, 32, req.groups, cap, max_tmem, req_s, min_s)
    {
        return 32;
    }
    0
}

const fn weight_only_tcgen05_max_auto_stages(
    req_k: u32,
    tile_k: u32,
    stage_stride: u32,
    cap: u32,
) -> u32 {
    if stage_stride == 0 || tile_k == 0 {
        return 0;
    }
    let hw_cap = crate::codegen::prefetch::CP_ASYNC_PENDING + 1;
    let by_smem = cap / stage_stride;
    let k_steps = req_k.div_ceil(tile_k);
    let by_k = if k_steps < 2 { 2 } else { k_steps };
    let cap_k = if by_k < hw_cap { by_k } else { hw_cap };
    if by_smem < cap_k { by_smem } else { cap_k }
}

const fn weight_only_tcgen05_fit_with_packed_ring(
    req: GemmPlanRequest,
    tile: (u32, u32, u32),
    stage_stride: u32,
    cap: u32,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32), GemmPlanError> {
    let (tile_m, tile_n, tile_k) = tile;
    let mut s: u32 = weight_only_tcgen05_max_auto_stages(req.k, tile_k, stage_stride, cap);
    while s >= 2 {
        if let Ok(smem) = weight_only_tcgen05_smem_for(tile_m, tile_n, stage_stride, s, req.groups, cap) {
            let (p_stages, _, packed_bytes) =
                weight_only_tcgen05_packed_ring(req.scale_mode, req.k, tile_n, tile_k, smem, facts);
            if p_stages >= 2
                && let Some(total) = smem.checked_add(packed_bytes)
                && total <= cap
            {
                return Ok((s, smem));
            }
        }
        s -= 1;
    }
    Err(GemmPlanError::SmemBudgetExceeded)
}

fn weight_only_tcgen05_k_fits_with_packed_ring(
    req: GemmPlanRequest,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    cap: u32,
    facts: NvidiaTargetFacts,
) -> bool {
    let Ok((_, _, stride, _)) = weight_only_tcgen05_stage_layout(tile_m, tile_n, tile_k) else {
        return false;
    };
    let Some(raw_cols) = tile_m.checked_mul(WEIGHT_ONLY_TMEM_TURNS) else {
        return false;
    };
    let Ok(tmem_cols) = next_tmem_pow2(raw_cols) else {
        return false;
    };
    tmem_cols <= facts.max_tmem_columns
        && weight_only_tcgen05_fit_with_packed_ring(req, (tile_m, tile_n, tile_k), stride, cap, facts).is_ok()
}

fn weight_only_tcgen05_pick_k(
    tile_m: u32,
    tile_n: u32,
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> u32 {
    let cap2 = weight_only_cta_smem_cap(facts, 2);
    let max_cap = facts.max_smem_bytes;
    let tmem = facts.max_tmem_columns;
    let req_s = req.requested_stages;
    if req.requested_tile_k > 0 {
        if weight_only_tcgen05_k_fits(
            tile_m, tile_n, req.requested_tile_k, req.groups, max_cap, tmem, req_s, 1,
        ) {
            return req.requested_tile_k;
        }
        return 0;
    }
    let prefer_packed = req_s == 0
        && cap2 > 0
        && tile_n == 128
        && matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4)
        && req.k.is_multiple_of(64);
    if prefer_packed {
        if req.k >= 128 && weight_only_tcgen05_k_fits_with_packed_ring(req, tile_m, tile_n, 128, cap2, facts) {
            return 128;
        }
        if req.k >= 64 && weight_only_tcgen05_k_fits_with_packed_ring(req, tile_m, tile_n, 64, cap2, facts) {
            return 64;
        }
    }
    let k1 = weight_only_tcgen05_pick_k_in_cap(tile_m, tile_n, req, cap2, tmem, req_s, 2, false);
    if k1 > 0 {
        return k1;
    }
    let k2 = weight_only_tcgen05_pick_k_in_cap(tile_m, tile_n, req, max_cap, tmem, req_s, 2, true);
    if k2 > 0 {
        return k2;
    }
    if req_s == 0 {
        let k3 = weight_only_tcgen05_pick_k_in_cap(tile_m, tile_n, req, max_cap, tmem, 0, 1, false);
        if k3 > 0 {
            return k3;
        }
    }
    if weight_only_tcgen05_k_fits(tile_m, tile_n, 32, req.groups, max_cap, tmem, req_s, 1) {
        32
    } else {
        0
    }
}

/// Widest fitting `(tile_m, tile_k)` at fixed `tile_n` for Blackwell `tcgen05` weight-only,
/// honoring pinned `requested_tile_m` / `requested_tile_k` / `requested_stages`.
fn weight_only_tcgen05_pick_for_n(
    pref_m: u32,
    tile_n: u32,
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> (u32, u32) {
    if req.requested_tile_m > 0 {
        let tk = weight_only_tcgen05_pick_k(req.requested_tile_m, tile_n, req, facts);
        return if tk > 0 { (req.requested_tile_m, tk) } else { (0, 0) };
    }
    if pref_m >= 128 {
        let tk = weight_only_tcgen05_pick_k(128, tile_n, req, facts);
        if tk > 0 {
            return (128, tk);
        }
    }
    if pref_m >= 64 {
        let tk = weight_only_tcgen05_pick_k(64, tile_n, req, facts);
        if tk > 0 {
            return (64, tk);
        }
    }
    if pref_m >= 32 {
        let tk = weight_only_tcgen05_pick_k(32, tile_n, req, facts);
        if tk > 0 {
            return (32, tk);
        }
    }
    let tk = weight_only_tcgen05_pick_k(16, tile_n, req, facts);
    if tk > 0 { (16, tk) } else { (0, 0) }
}

fn weight_only_tile(req: GemmPlanRequest, facts: NvidiaTargetFacts) -> Result<(u32, u32, u32), GemmPlanError> {
    let is_gated = req.epilogue.is_gated_packed();
    let active_g = (if req.m < req.groups { req.m } else { req.groups }) as u64;
    let wide_n_ok = req.n >= 128
        && facts.max_smem_bytes >= 65_536
        && active_g.saturating_mul((req.n / 128) as u64)
            >= (facts.multiprocessors as u64).saturating_mul(2);
    let is_blackwell_tc = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let pref_n: u32 = if req.requested_tile_n > 0 {
        req.requested_tile_n
    } else if is_gated {
        if wide_n_ok { 128 } else { 64 }
    } else if wide_n_ok {
        128
    } else if is_blackwell_tc || req.n > 32 {
        64
    } else {
        32
    };
    if !weight_only_tile_n_ok(pref_n, is_gated) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let tcgen05 = weight_only_uses_tcgen05(facts.family, pref_n);
    let pref_m: u32 = if req.requested_tile_m > 0 {
        req.requested_tile_m
    } else if (req.m > req.groups.saturating_mul(48) && (tcgen05 || !is_gated) && facts.max_smem_bytes >= 65_536)
        || (tcgen05
            && matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4)
            && req.m >= req.groups.saturating_mul(32)
            && req.k >= 64
            && weight_only_cta_smem_cap(facts, 2) > 0
            && weight_only_tcgen05_k_fits(
                64,
                pref_n,
                64,
                req.groups,
                weight_only_cta_smem_cap(facts, 2),
                facts.max_tmem_columns,
                req.requested_stages,
                2,
            ))
    {
        64
    } else if req.m > req.groups.saturating_mul(16) {
        32
    } else {
        16
    };
    if !weight_only_tile_m_ok(pref_m, is_gated, tcgen05) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let pref_k: u32 = if req.requested_tile_k > 0 {
        req.requested_tile_k
    } else if tcgen05 {
        let k = weight_only_tcgen05_pick_k(pref_m, pref_n, req, facts);
        if k > 0 { k } else { 32 }
    } else if req.k >= 64 {
        64
    } else {
        32
    };
    if !weight_only_tile_k_ok(pref_k, tcgen05) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let (tile_m, tile_n, tile_k) = if tcgen05 {
        let (fm, fk) = weight_only_tcgen05_pick_for_n(pref_m, pref_n, req, facts);
        if fm > 0 {
            (fm, pref_n, fk)
        } else if req.requested_tile_n == 0 && pref_n > 64 {
            let (fm2, fk2) = weight_only_tcgen05_pick_for_n(pref_m, 64, req, facts);
            if fm2 > 0 {
                (fm2, 64, fk2)
            } else {
                (pref_m, pref_n, pref_k)
            }
        } else {
            (pref_m, pref_n, pref_k)
        }
    } else {
        (pref_m, pref_n, pref_k)
    };
    if !weight_only_tile_n_ok(tile_n, is_gated)
        || !weight_only_tile_m_ok(tile_m, is_gated, tcgen05)
        || !weight_only_tile_k_ok(tile_k, tcgen05)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    Ok((tile_m, tile_n, tile_k))
}

/// Thread count for Blackwell `tcgen05` weight-only grouped GEMM (`tile_n == 64`):
/// Warps `0..3` (128) epilogue, Warp `4` (32) X loader, Warp `5` (32, lane 0) MMA,
/// Warps `6..9` (128 = 4 warps) software-pipelined W loader + decoder.
pub const WEIGHT_ONLY_TCGEN05_THREADS: u32 = 320;

/// Thread count for wide (`tile_n >= 128 && tile_k >= 64`) Blackwell `tcgen05` weight-only grouped
/// GEMM: Warps `0..3` (128) epilogue, Warp `4` (32) X loader, Warp `5` (32, lane 0) MMA,
/// Warps `6..13` (256 = 8 warps) software-pipelined W loader + decoder (16 W-warps/SM at 2 CTAs/SM).
pub const WEIGHT_ONLY_TCGEN05_WIDE_THREADS: u32 = 448;

pub const fn weight_only_tcgen05_threads(tile_n: u32, tile_k: u32) -> u32 {
    if tile_n >= 128 && tile_k >= 64 { WEIGHT_ONLY_TCGEN05_WIDE_THREADS } else { WEIGHT_ONLY_TCGEN05_THREADS }
}

/// Resident CTAs per SM for weight-only grouped GEMM.
pub const fn weight_only_ctas_per_sm(
    max_smem_bytes: u32,
    smem_bytes: u32,
    threads_per_block: u32,
) -> u32 {
    if smem_bytes == 0 || max_smem_bytes < smem_bytes {
        return 1;
    }
    let max_ctas = if threads_per_block >= 320 {
        2
    } else if threads_per_block >= 256 {
        3
    } else {
        4
    };
    let by_smem = max_smem_bytes / smem_bytes;
    if by_smem > max_ctas { max_ctas } else if by_smem == 0 { 1 } else { by_smem }
}

/// Reservation-aware resident CTAs per SM for weight-only grouped GEMM (single owner for
/// planning and `minnctapersm` emission).
pub const fn weight_only_cta_occupancy(
    facts: NvidiaTargetFacts,
    smem_bytes: u32,
    threads_per_block: u32,
) -> u32 {
    weight_only_ctas_per_sm(
        facts.smem_per_sm,
        smem_bytes.saturating_add(facts.reserved_smem_per_cta),
        threads_per_block,
    )
}

/// Exact dynamic SMEM bytes for `stages` of Blackwell `tcgen05` weight-only grouped GEMM,
/// returning `Ok(smem)` iff `stages * stage_stride + trailer(stages, groups) <= cap`.
const fn weight_only_tcgen05_smem_for(
    tile_m: u32,
    tile_n: u32,
    stage_stride: u32,
    stages: u32,
    groups: u32,
    cap: u32,
) -> Result<u32, GemmPlanError> {
    if stage_stride == 0 || stages == 0 {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    let Ok((_, _, _, _, trailer_bytes)) =
        weight_only_tcgen05_trailer_layout(tile_m, tile_n, stages, groups)
    else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(ring) = stage_stride.checked_mul(stages) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    let Some(smem_bytes) = ring.checked_add(trailer_bytes) else {
        return Err(GemmPlanError::SmemBudgetExceeded);
    };
    if smem_bytes > cap {
        return Err(GemmPlanError::SmemBudgetExceeded);
    }
    Ok(smem_bytes)
}

/// Largest stage count in `min_s..=max_s` whose exact SMEM fits within `cap`.
const fn weight_only_tcgen05_fit_in_cap(
    tile_m: u32,
    tile_n: u32,
    stage_stride: u32,
    groups: u32,
    cap: u32,
    min_s: u32,
    max_s: u32,
) -> Result<(u32, u32), GemmPlanError> {
    let mut s = max_s;
    while s >= min_s && s >= 1 {
        if let Ok(smem) = weight_only_tcgen05_smem_for(tile_m, tile_n, stage_stride, s, groups, cap) {
            return Ok((s, smem));
        }
        s -= 1;
    }
    Err(GemmPlanError::SmemBudgetExceeded)
}

/// Chooses Blackwell `tcgen05` weight-only pipeline stages (derived from actual SMEM, `K` steps,
/// and `CP_ASYNC_PENDING + 1`, or any SMEM-fitting `requested_stages` explicitly) using exact
/// `weight_only_tcgen05_trailer_layout` sizing, reservation-aware SMEM occupancy ceilings, and
/// async packed-W prefetch retention for NVFP4.
const fn weight_only_tcgen05_stages(
    req: GemmPlanRequest,
    tile: (u32, u32, u32),
    stage_stride: u32,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32), GemmPlanError> {
    let (tile_m, tile_n, tile_k) = tile;
    if req.requested_stages > 0 {
        let Ok(smem_bytes) = weight_only_tcgen05_smem_for(
            tile_m,
            tile_n,
            stage_stride,
            req.requested_stages,
            req.groups,
            facts.max_smem_bytes,
        ) else {
            return Err(GemmPlanError::SmemBudgetExceeded);
        };
        return Ok((req.requested_stages, smem_bytes));
    }
    let cap2 = weight_only_cta_smem_cap(facts, 2);
    if cap2 > 0 {
        if let Ok(pair) = weight_only_tcgen05_fit_with_packed_ring(req, tile, stage_stride, cap2, facts) {
            return Ok(pair);
        }
        let max_s2 = weight_only_tcgen05_max_auto_stages(req.k, tile_k, stage_stride, cap2);
        if let Ok(pair) = weight_only_tcgen05_fit_in_cap(tile_m, tile_n, stage_stride, req.groups, cap2, 2, max_s2) {
            return Ok(pair);
        }
    }
    let max_s1 = weight_only_tcgen05_max_auto_stages(req.k, tile_k, stage_stride, facts.max_smem_bytes);
    weight_only_tcgen05_fit_in_cap(tile_m, tile_n, stage_stride, req.groups, facts.max_smem_bytes, 1, max_s1)
}

fn plan_weight_only_gmm(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    let (tile_m, tile_n, tile_k) = weight_only_tile(req, facts)?;
    let use_tcgen05 = weight_only_uses_tcgen05(facts.family, tile_n);
    let threads_per_block = if use_tcgen05 {
        weight_only_tcgen05_threads(tile_n, tile_k)
    } else {
        weight_only_warps(tile_m, tile_n).2
    };
    if threads_per_block > facts.max_threads_per_block {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let (stages, stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns, swizzle) = if use_tcgen05 {
        let (_, _, stage_stride, _) =
            weight_only_tcgen05_stage_layout(tile_m, tile_n, tile_k)?;
        let (stages, _) = weight_only_tcgen05_stages(
            req,
            (tile_m, tile_n, tile_k),
            stage_stride,
            facts,
        )?;
        let layout = weight_only_tcgen05_resolved_layout(
            req,
            (tile_m, tile_n, tile_k),
            stages,
            stage_stride,
            facts,
        )?;
        let smem_bytes = stage_stride
            .saturating_mul(stages)
            .saturating_add(layout.trailer_bytes)
            .saturating_add(layout.packed_ring_bytes);
        let tmem_cols = next_tmem_pow2(tile_m * WEIGHT_ONLY_TMEM_TURNS)?;
        if tmem_cols > facts.max_tmem_columns {
            return Err(GemmPlanError::TmemBudgetExceeded);
        }
        let swz = if tile_k >= 64 { SwizzleMode::B128 } else { SwizzleMode::B64 };
        (stages, stage_stride, smem_bytes, tmem_cols, WEIGHT_ONLY_TMEM_TURNS, swz)
    } else {
        let (a_bytes, _, w_codes_bytes, _, w_scales_bytes) =
            weight_only_stage_layout(req.scale_mode, tile_m, tile_n, tile_k);
        let raw_stage = a_bytes + w_codes_bytes + w_scales_bytes;
        let max_stages = crate::codegen::prefetch::CP_ASYNC_PENDING + 1;
        let smem_cap = if req.requested_stages > 0 {
            facts.max_smem_bytes
        } else {
            let cap4 = match checked_align_up(raw_stage, 1024) {
                Some(s) => match s.checked_mul(4) {
                    Some(b) => match b.checked_add(1024) {
                        Some(v) => v,
                        None => facts.max_smem_bytes,
                    },
                    None => facts.max_smem_bytes,
                },
                None => facts.max_smem_bytes,
            };
            if cap4 < facts.max_smem_bytes { cap4 } else { facts.max_smem_bytes }
        };
        let (stages, stage_stride_bytes, smem_bytes) =
            gemm_stage_budget_bounded(raw_stage, smem_cap, req.requested_stages, max_stages)?;
        (stages, stage_stride_bytes, smem_bytes, 0, 1, SwizzleMode::None)
    };
    let sms = if facts.multiprocessors == 0 { 1 } else { facts.multiprocessors };
    let ctas_per_sm = weight_only_cta_occupancy(facts, smem_bytes, threads_per_block);
    let active_g = if req.m < req.groups { req.m } else { req.groups };
    let max_m_tiles_raw = active_g.saturating_add(req.m / tile_m);
    let max_m_tiles = if max_m_tiles_raw == 0 { 1 } else { max_m_tiles_raw };
    let n_tiles_raw = req.n.div_ceil(tile_n);
    let n_tiles = if n_tiles_raw == 0 { 1 } else { n_tiles_raw };
    let max_tiles = max_m_tiles.saturating_mul(n_tiles);
    let want_ctas = sms.saturating_mul(ctas_per_sm);
    let active_ctas = if want_ctas < max_tiles { want_ctas } else { max_tiles };
    Ok(GemmLaunchPlan {
        family: facts.family,
        tile_m,
        tile_n,
        tile_k,
        stages,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        warpgroups: 1,
        threads_per_block,
        stage_stride_bytes,
        smem_bytes,
        tmem_columns,
        tmem_turns,
        grid_block_n: 1,
        pingpong: false,
        persistent: true,
        uses_clc: false,
        uses_tma: false,
        b_uses_tma: false,
        splits: 1,
        swizzle,
        active_ctas,
    })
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
/// - Split-K (`splits`) for `GroupedTgmm` and for plain dense products on Blackwell, where it is faster.
pub fn derive_gemm_plan(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    derive_gemm_plan_for_b(req, facts, false, GemmReads::NONE)
}

/// Whether TMA loads A's rows as they lie. They are of K, whole pieces of 16 bytes apart, but a `tgmm` multiplies over
/// M: with block scales it reads both operands transposed, rows of M, and without them its `dY` MN-major, rows of N
/// (`tgmm_operand_lies`).
fn gemm_a_rows_tma_aligned(req: GemmPlanRequest, family: NvidiaIsaFamily) -> bool {
    if !req.kind.is_tgmm() {
        gemm_row_stride_tma_aligned(req.dtype, req.k)
    } else if req.scale_mode.is_block_scaled() {
        gemm_row_stride_tma_aligned(req.dtype, req.m)
    } else {
        tgmm_operand_lies(req, family, tgmm_gathered(req.gather_mode, false), req.n)
    }
}

/// As [`derive_gemm_plan`], where B lies N-minor in global memory if `b_n_minor`: `B[K, N]`, and the operands
/// `reads` names are read through element programs from the types they lie as.
pub fn derive_gemm_plan_for_b(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    b_n_minor: bool,
    reads: GemmReads,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    derive_gemm_plan_for_b_cluster(req, facts, b_n_minor, reads, 0)
}

/// As [`derive_gemm_plan_for_b`], with an optional cluster-size override (`0` = hardware default,
/// `2` = Blackwell `cta_group::2` including `M=128` Layout B).
pub fn derive_gemm_plan_for_b_cluster(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    b_n_minor: bool,
    reads: GemmReads,
    requested_cluster: u32,
) -> Result<GemmLaunchPlan, GemmPlanError> {
    validate_gemm_epilogue_and_scales(req, facts)?;

    if req.kind.is_gemv() {
        if requested_cluster > 1 {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        return plan_splitk_gemv(req, facts);
    }
    let splits_run = req.requested_splits <= 1 || req.kind.is_dense() || req.kind.is_tgmm();
    if !splits_run {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if req.scale_mode.is_weight_only() {
        if requested_cluster > 1 {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        return plan_weight_only_gmm(req, facts);
    }
    if req.kind.is_linear_ce_merge() {
        if requested_cluster > 1 {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        return plan_linear_ce_merge(req, facts);
    }

    let tensor_cores = is_tensor_core_family(facts.family);
    // The `mma.sync` kernel stages both operands itself where B lies N-minor.
    let a_tma =
        facts.supports_tma && (tensor_cores || !b_n_minor) && gemm_a_rows_tma_aligned(req, facts.family);
    let b_n_minor = b_n_minor && tensor_cores;
    // A kernel gradient's `X` loads by TMA as `dY` does, as it lies, each where its own rows do.
    let b_tma = if b_n_minor {
        facts.supports_tma && gemm_row_stride_tma_aligned(req.dtype, req.n)
    } else if tgmm_mn_rows(req) {
        facts.supports_tma && tgmm_operand_lies(req, facts.family, tgmm_gathered(req.gather_mode, true), req.k)
    } else {
        a_tma
    };
    let rows = GemmRows {
        a_tma,
        b_tma,
        b_n_minor,
        a_raw: RawOperand::Elements(req.dtype),
        b_raw: RawOperand::Elements(req.dtype),
    };
    let apart = stages_apart(req, facts.family, reads);
    plan_gemm_rows_cluster(req, facts, read_rows(rows, reads, apart), requested_cluster)
}

/// Whether an optional operand read is element-typed (no sub-byte packed words), which `emit_tgmm_mn_rows_copy`
/// stages MN-major.
pub(crate) const fn raw_is_elements(raw: Option<RawOperand>) -> bool {
    match raw {
        None | Some(RawOperand::Elements(_)) => true,
        Some(RawOperand::Packed { .. }) => false,
    }
}

/// Whether `reads` contains only element-typed operand hooks supported by MN-major `grouped_tgmm` staging.
pub(crate) const fn tgmm_mn_reads_supported(reads: GemmReads) -> bool {
    raw_is_elements(reads.a) && raw_is_elements(reads.b)
}

/// Whether an operand read through a program stages apart from the other operand (`read_rows`'s `apart`):
/// tensor-core row staging (`stages_rows`) or MN-major `grouped_tgmm` with element-typed reads.
fn stages_apart(req: GemmPlanRequest, family: NvidiaIsaFamily, reads: GemmReads) -> bool {
    stages_rows(req, family) || (tgmm_mn_rows(req) && tgmm_mn_reads_supported(reads))
}

/// `rows` where `reads` names operands read through programs: each lies in its raw slot as its own type and is
/// staged, never loaded by TMA. Where staged rows lie as TMA would have put them (`apart`, `stages_rows`), TMA still
/// loads the other operand, which the kernels stage apart (`GemmLaunchPlan::b_uses_tma`); elsewhere a kernel loads
/// both K-minor operands by TMA or neither (`GemmLaunchPlan::uses_tma`), so a B lying K-minor beside such an A, or
/// an A beside such a B, is staged too.
fn read_rows(rows: GemmRows, reads: GemmReads, apart: bool) -> GemmRows {
    let alone = apart || rows.b_n_minor;
    let beside = !alone;
    let staged_a = reads.a.is_some() || (beside && reads.b.is_some());
    let staged_b = reads.b.is_some() || (beside && reads.a.is_some());
    GemmRows {
        a_tma: rows.a_tma && !staged_a,
        b_tma: rows.b_tma && !staged_b,
        b_n_minor: rows.b_n_minor,
        a_raw: reads.a.unwrap_or(rows.a_raw),
        b_raw: reads.b.unwrap_or(rows.b_raw),
    }
}

/// Shared MN-major SMEM swizzle derivation for 3D Batched GEMM planning and emission.
pub(super) fn batched_mn_swizzles(
    exec_family: NvidiaIsaFamily,
    dtype: MmaDType,
    tile_m: u32,
    tile_n: u32,
    swizzle: SwizzleMode,
    (a_m_minor, b_n_minor): (bool, bool),
) -> (Option<SwizzleMode>, Option<SwizzleMode>) {
    let a_km_swz = a_m_minor
        .then(|| gemm_n_minor_swizzle(exec_family, dtype, tile_m, swizzle))
        .flatten();
    let b_kn_swz = b_n_minor
        .then(|| gemm_n_minor_swizzle(exec_family, dtype, tile_n, swizzle))
        .flatten();
    (a_km_swz, b_kn_swz)
}

/// Split-K policy for [`derive_batched_gemm_plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchedSplitPolicy {
    /// Never split `K` (`SYRK`, deterministic single-launch `BatchedGemm`).
    None,
    /// Single-launch FP32 atomic Split-K (`red.global.add.f32`, F32 output only).
    Atomic,
    /// Two-launch ordered partial-plane `SplitPair` (`F32`/`Bf16`/`F16`, zero atomics,
    /// zero memset, bit-exact deterministic).
    OrderedPair,
}

/// Derives a complete single-CTA `GemmLaunchPlan` and MN-major SMEM swizzles `(a_km_swz, b_kn_swz)`
/// for 3D Batched GEMM (`a_m_minor` = `A[B, K, M]`, `b_n_minor` = `B[B, K, N]`), checking each
/// operand's physical contiguous stride (`M` / `N` vs `K`), sizing coupled TMA or raw staging slots
/// together through [`gemm_stages`], and computing the actual `[tiles_n, tiles_m, batch * splits]`
/// grid under `split_policy`.
pub(super) fn derive_batched_gemm_plan(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    (batch, b_batch): (u32, u32),
    (a_m_minor, b_n_minor): (bool, bool),
    split_policy: BatchedSplitPolicy,
) -> Result<(GemmLaunchPlan, Option<SwizzleMode>, Option<SwizzleMode>), GemmPlanError> {
    if batch == 0 || b_batch == 0 {
        return Err(GemmPlanError::InvalidDimensions);
    }
    validate_gemm_epilogue_and_scales(req, facts)?;
    let tensor_cores = is_tensor_core_family(facts.family);
    let a_stride_ok = gemm_row_stride_tma_aligned(req.dtype, if a_m_minor { req.m } else { req.k });
    let b_stride_ok = gemm_row_stride_tma_aligned(req.dtype, if b_n_minor { req.n } else { req.k });
    let can_tma_dims = facts.supports_tma
        && a_stride_ok
        && b_stride_ok
        && (tensor_cores || (!a_m_minor && !b_n_minor));
    let exec_family = if tensor_cores || can_tma_dims {
        facts.family
    } else if req.uses_clc {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    } else {
        NvidiaIsaFamily::AmpereAdaMmaSync
    };
    let (tile_m, tile_n, cta_group, cluster_ctas, warpgroups, pingpong) =
        derive_gemm_family_tile(req, exec_family, facts)?;
    if cta_group != 1 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    struct BatchedTileLayout {
        swizzle: SwizzleMode,
        a_km_swz: Option<SwizzleMode>,
        b_kn_swz: Option<SwizzleMode>,
        loaded: GemmRows,
        raw_bytes: u32,
    }
    let elem_raw = RawOperand::Elements(req.dtype);
    let lay = |tile_k: u32| -> Result<BatchedTileLayout, GemmPlanError> {
        let swizzle = if can_tma_dims || stages_rows(req, exec_family) {
            derive_gemm_swizzle_for_tile(exec_family, req.dtype, tile_m, tile_n, tile_k)
        } else {
            SwizzleMode::None
        };
        let (a_km_swz, b_kn_swz) =
            batched_mn_swizzles(exec_family, req.dtype, tile_m, tile_n, swizzle, (a_m_minor, b_n_minor));
        let k_box_fits = gemm_tma_swizzle_legal(exec_family, req.dtype, tile_k, swizzle);
        let a_tma_tile = can_tma_dims
            && if a_m_minor {
                a_km_swz.is_some_and(|s| gemm_tma_swizzle_legal(exec_family, req.dtype, tile_m, s))
            } else {
                k_box_fits
            };
        let b_tma_tile = can_tma_dims
            && if b_n_minor {
                b_kn_swz.is_some_and(|s| gemm_tma_swizzle_legal(exec_family, req.dtype, tile_n, s))
            } else {
                k_box_fits
            };
        // Specialized batched kernels load both operands by TMA or stage both through `Staging`.
        let uses_tma = a_tma_tile && b_tma_tile;
        let raw_bytes = if !uses_tma && stages_rows(req, exec_family) {
            let (ar, ac) = if a_m_minor { (tile_k, tile_m) } else { (tile_m, tile_k) };
            let (br, bc) = if b_n_minor { (tile_k, tile_n) } else { (tile_n, tile_k) };
            raw_operand_bytes(elem_raw, ar, ac)?
                .checked_add(raw_operand_bytes(elem_raw, br, bc)?)
                .ok_or(GemmPlanError::SmemBudgetExceeded)?
        } else {
            0
        };
        let loaded = GemmRows {
            a_tma: uses_tma,
            b_tma: uses_tma,
            b_n_minor: b_n_minor && tensor_cores,
            a_raw: elem_raw,
            b_raw: elem_raw,
        };
        Ok(BatchedTileLayout { swizzle, a_km_swz, b_kn_swz, loaded, raw_bytes })
    };
    let k_min = match exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => req.dtype.tcgen05_k(),
        NvidiaIsaFamily::HopperWgmmaTma => req.dtype.wgmma_k(),
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            req.dtype.mma_sync_k()
        }
    };
    let mut tile_k = derive_gemm_tile_k(req, exec_family)?;
    let BatchedTileLayout { swizzle, a_km_swz, b_kn_swz, loaded, raw_bytes } = loop {
        let lay_res = lay(tile_k)?;
        let tile = (tile_m, tile_n, tile_k, cta_group, cluster_ctas);
        let probe = GemmPlanRequest { requested_stages: 0, ..req };
        if gemm_stages(
            probe,
            exec_family,
            facts,
            tile,
            warpgroups,
            false,
            lay_res.loaded,
            lay_res.raw_bytes,
            1,
            0,
        )
        .is_ok()
            || req.requested_tile_k > 0
            || tile_k < 2 * k_min
        {
            break lay_res;
        }
        tile_k /= 2;
    };
    let tile = (tile_m, tile_n, tile_k, cta_group, cluster_ctas);
    let tiles_m = req.m.div_ceil(tile_m);
    let tiles_n = req.n.div_ceil(tile_n);
    let k_tiles = req.k.div_ceil(tile_k);
    let out_tiles = u64::from(batch)
        .saturating_mul(u64::from(tiles_m))
        .saturating_mul(u64::from(tiles_n));
    let out_plane_bytes = u64::from(batch)
        .saturating_mul(u64::from(req.m))
        .saturating_mul(u64::from(req.n))
        .saturating_mul(4);
    let in_elem_bytes = u64::from(req.dtype.checked_tile_bytes(1).unwrap_or(2));
    let operand_bytes = u64::from(batch)
        .saturating_mul(u64::from(req.m))
        .saturating_add(u64::from(b_batch).saturating_mul(u64::from(req.n)))
        .saturating_mul(u64::from(req.k))
        .saturating_mul(in_elem_bytes);
    let split_out_ok = match split_policy {
        BatchedSplitPolicy::None => false,
        BatchedSplitPolicy::Atomic => matches!(req.output_dtype, GemmOutputDType::F32),
        BatchedSplitPolicy::OrderedPair => matches!(
            req.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        ),
    };
    // Derive Split-K directly from `rime-facts`'s `split_parts_at_most` (comparing split span +
    // output write/finish cost against unsplit `k_tiles`, zero hardcoded K-tile/scratch caps),
    // capped by CUDA grid.z, >= 2 K-tiles per split, and partial-plane traffic <= 1x operand traffic.
    let max_by_bw = operand_bytes / out_plane_bytes.max(1);
    let splits = if split_out_ok
        && matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32)
        && loaded.a_tma
        && loaded.b_tma
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && !req.accumulate
        && !req.accurate
        && out_tiles < u64::from(facts.multiprocessors) / 2
        && k_tiles >= 2
        && max_by_bw >= 2
    {
        let max_by_grid = u64::from(CUDA_MAX_GRID_Z / batch.max(1)).max(1);
        let max_by_k = u64::from(k_tiles / 2).max(1);
        let cap = (max_by_grid.min(max_by_k).min(max_by_bw) as u32).max(1);
        let out_steps = output_steps(req.dtype, tile_m, tile_n, tile_k);
        let joined = match split_policy {
            BatchedSplitPolicy::OrderedPair => PARTS_MERGED_AT_ONCE,
            BatchedSplitPolicy::Atomic | BatchedSplitPolicy::None => 0,
        };
        let wave = blackwell_max_active_clusters(facts.multiprocessors, cluster_ctas).max(1);
        split_parts_at_most(out_tiles, k_tiles, out_steps, joined, wave, cap)
    } else {
        1
    };
    if !can_launch(tiles_n as u64, tiles_m, batch.saturating_mul(splits)) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let active_ctas = derive_gemm_active_ctas(
        false,
        facts.multiprocessors,
        cluster_ctas,
        tiles_m.saturating_mul(batch).saturating_mul(splits),
        tiles_n,
    );
    let threads_per_block = gemm_threads(req, exec_family, facts, warpgroups, loaded.a_tma)?;
    let (tmem_turns, tmem_columns) =
        gemm_tmem(req, exec_family, facts, tile_m, tile_n, tile_k, cta_group, false)?;
    let (max_stages, stage_stride_bytes, mut base_smem) = gemm_stages(
        req,
        exec_family,
        facts,
        tile,
        warpgroups,
        false,
        loaded,
        raw_bytes,
        splits,
        tmem_columns,
    )?;
    let useful_stages = k_tiles.div_ceil(splits).max(2);
    let stages = if req.requested_stages == 0 && useful_stages < max_stages {
        // Non-persistent `BatchedGemm` / `SYRK` resets to stage 0 per tile, so ring slots beyond
        // `max(2, ceil(k_tiles / splits))` waste SMEM and lower concurrent CTA occupancy.
        base_smem = stage_stride_bytes
            .saturating_mul(useful_stages)
            .saturating_add(gemm_stage_trailer_bytes(useful_stages));
        useful_stages
    } else {
        max_stages
    };
    Ok((
        GemmLaunchPlan {
            family: facts.family,
            tile_m,
            tile_n,
            tile_k,
            stages,
            cluster_ctas,
            uses_cta_group_2: false,
            warpgroups,
            threads_per_block,
            stage_stride_bytes,
            smem_bytes: base_smem,
            tmem_columns,
            tmem_turns,
            grid_block_n: 1,
            pingpong,
            persistent: false,
            uses_clc: false,
            uses_tma: loaded.a_tma,
            b_uses_tma: loaded.b_tma,
            splits,
            swizzle,
            active_ctas,
        },
        a_km_swz,
        b_kn_swz,
    ))
}
