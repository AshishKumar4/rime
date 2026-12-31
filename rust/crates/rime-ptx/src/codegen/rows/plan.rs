//! Aeneas-extractable pure-safe hardware planning and spec certification for the Stage 4 `rows`
//! kernel family (`#![forbid(unsafe_code)]`, zero heap, zero closures, zero `f64`).
//!
//! Derives warp counts (`ROW_SHARE = 40` ungated sizing), single-load SMEM staging budgets,
//! persistent backward partial-row CTA counts, Sinkhorn register checkpoint intervals, and ISA
//! legality directly from `NvidiaTargetFacts` (sourced from `rime-facts`). Zero static width caps.

use rime_facts::TargetSm;

use crate::codegen::ir::{align_up, checked_align_up};
use crate::codegen::legalize::{IsaLegalityError, NvidiaTargetFacts};
use crate::codegen::reduction::ReductionIoDType;

/// Maximum per-thread elements for 2-warp ungated row walks (`ROW_SHARE = 40`:
/// 2 warps × 32 lanes × 40 = 2560 elements, switching to 8 warps above 2560).
pub const ROW_UNGATED_TWO_WARP_MAX_COLS: u32 = 2560;
/// Reserved per-thread scalar control registers for SMEM-backed Sinkhorn kernels.
pub const ROW_CONTROL_REGISTERS: u32 = 48;
/// Working matrices held per thread in SMEM during Sinkhorn backward beside kept checkpoint states.
pub const SINKHORN_WORKING_MATRICES: u32 = 5;
/// Maximum ABI divisor representable in `DimConstraint::DivArgDim` (`u16::MAX`).
pub const MAX_ABI_STREAM_DIVISOR: u32 = u16::MAX as u32;

/// Single-load row caching tier derived from hardware SMEM budget and row width hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowCacheTier {
    /// Multi-pass row staged in shared memory so GMEM is read once per row.
    SmemStaged { stage_bytes: u32 },
    /// Arbitrary width streaming path (128-bit vectorized bulk + scalar tail, zero width cap).
    Streaming,
}

/// Certified launch & memory plan for one `rows` family kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowLaunchPlan {
    pub threads_per_block: u32,
    pub warps_per_block: u32,
    /// Vectorized 128-bit load element count (`8` for BF16/FP16, `4` for FP32).
    pub vec_elems: u32,
    /// Cross-warp reduction scratch bytes (`align_up(warps * 8, 128)`).
    pub reduce_scratch_bytes: u32,
    /// Dynamic shared-memory row staging bytes (`0` when `Streaming`, else 128B-aligned).
    pub stage_smem_bytes: u32,
    /// Total dynamic shared memory requested (`reduce_scratch_bytes + stage_smem_bytes`).
    pub total_smem_bytes: u32,
    /// Occupancy-safe `.minnctapersm` directive (`1` or `2`, never forcing register spills).
    pub min_cta_per_sm: u32,
    pub cache_tier: RowCacheTier,
}

/// Pure stack-only validation error for all Stage 4 `rows` kernels (Aeneas-clean).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSpecError {
    InvalidThreadsPerBlock,
    ThreadsNotWarpMultiple,
    ThreadsExceedHardwareLimit,
    SmemBudgetInsufficient,
    PdlUnsupportedOnTarget,
    Fp8UnsupportedOnTarget,
    Fp4UnsupportedOnTarget,
    WeightRequiresNorm,
    BiasRequiresLayerNorm,
    GateRequiresRmsNorm,
    InjectedRequiresAddOrStream,
    ZeroPeriod,
    ZeroRows,
    InvalidStreamCount,
    InvalidSinkhornDim,
    InvalidSinkhornIters,
    SinkhornRegistersExceeded,
    InvalidTopK,
    InvalidRouteCount,
    InvalidBlockQuantConfig,
    InvalidChainConfig,
    MixedPackedSwiglu,
    Legalize(IsaLegalityError),
}

/// Norm algorithm variant in the unified Stage 4 `rows` norm family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowNormKind {
    RmsNorm,
    LayerNorm,
}

impl RowNormKind {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::RmsNorm => "rmsnorm",
            Self::LayerNorm => "layernorm",
        }
    }
}

/// Residual seam fusion mode on `RowNormSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualMode {
    /// Plain norm (`y = norm(x)`).
    None,
    /// Pre-norm residual seam (`stream = round(x + branch)`, `y = norm(stream)`).
    Add,
    /// Grouped mHC injected residual seam (`stream = round(x + round(inject * branch))`, `y = norm(stream)`).
    Injected,
}

impl ResidualMode {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::None => "nores",
            Self::Add => "stream",
            Self::Injected => "inject",
        }
    }
}

/// Gated RMSNorm form covering all 4 production variants (`gate_after` / `gate_first`, `rounded`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateForm {
    None,
    GateAfter,
    GateAfterRounded,
    GateFirst,
    GateFirstRounded,
}

impl GateForm {
    pub const fn is_gated(self) -> bool {
        !matches!(self, Self::None)
    }

    pub const fn is_gate_first(self) -> bool {
        matches!(self, Self::GateFirst | Self::GateFirstRounded)
    }

    pub const fn is_rounded(self) -> bool {
        matches!(self, Self::GateAfterRounded | Self::GateFirstRounded)
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::None => "nogate",
            Self::GateAfter => "ga",
            Self::GateAfterRounded => "gar",
            Self::GateFirst => "gf",
            Self::GateFirstRounded => "gfr",
        }
    }
}

/// Activation applied to the gate in gated RMSNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateActivation {
    Silu,
    Sigmoid,
}

impl GateActivation {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Silu => "silu",
            Self::Sigmoid => "sig",
        }
    }

    /// The activation an attribute or a keyword names: `silu` or `sigmoid`.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "silu" => Ok(Self::Silu),
            "sigmoid" => Ok(Self::Sigmoid),
            other => Err(format!("unknown gate activation {other:?} (expected 'silu' or 'sigmoid')")),
        }
    }
}

/// Optional fused epilogue on forward row norm output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowNormEpilogue {
    Plain,
    RowQuantizeFp8E4M3,
    /// Emits `inv_rms` (`f32[R]`, plus `stream` when `residual != None`) without materializing
    /// the normalized activation matrix; backward consumes `inv_rms` and `d_inv_rms` directly.
    StatsOnly,
}

impl RowNormEpilogue {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::RowQuantizeFp8E4M3 => "fp8q",
            Self::StatsOnly => "stats",
        }
    }
}

/// Complete specification for a unified Stage 4 forward or backward row norm kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowNormSpec {
    pub target_sm: TargetSm,
    pub kind: RowNormKind,
    pub io_dtype: ReductionIoDType,
    pub residual: ResidualMode,
    pub gate_form: GateForm,
    pub gate_activation: GateActivation,
    pub epilogue: RowNormEpilogue,
    pub has_weight: bool,
    pub has_bias: bool,
    /// `true` adds `+1.0` to stored weight (Gemma/Qwen offset RMSNorm).
    pub weight_offset: bool,
    /// `true` rounds normalized activations to `io_dtype` before multiplying by weight.
    pub after_cast: bool,
    /// `true` rounds inverse RMS to `io_dtype` before multiplying by `x`.
    pub inverse_rounded: bool,
    /// `true` associates `(inv * weight) * x` instead of `(x * inv) * weight`.
    pub weight_first: bool,
    /// Weight row period (`1` for shared `[D]` weight, `> 1` for periodic `[period, D]` QK/stream weight).
    pub weight_period: u32,
    /// For `ResidualMode::Injected`, how many consecutive stream rows share one branch row (`>= 1`).
    pub inject_group_size: u32,
    /// For backward only: whether `ds` (residual stream cotangent) is added into `dx` in one pass.
    pub has_stream_cotangent: bool,
    /// `true` emits IEEE-exact divisions/sqrts (`Accurate`); `false` uses fast hardware approximates.
    pub accurate: bool,
    pub uses_pdl: bool,
    /// `0` auto-derives optimal warp count from `ROW_SHARE=40` and hardware facts; nonzero pins threads.
    pub threads_per_block: u32,
    /// Expected row width used strictly for sizing warps and SMEM staging (never a hard runtime cap).
    pub row_width_hint: u32,
}

/// SwiGLU layout (separate `gate`/`up` or zero-copy in-place packed `[..., 2, H]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwigluLayout {
    Apart,
    Packed,
}

/// Complete specification for a Stage 4 SwiGLU forward or backward kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub up_dtype: ReductionIoDType,
    pub layout: SwigluLayout,
    pub backward: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

impl SwigluSpec {
    /// Whether `gate` (`io_dtype`) and `up` (`up_dtype`) have distinct storage dtypes.
    pub const fn is_mixed(self) -> bool {
        !matches!(
            (self.io_dtype, self.up_dtype),
            (ReductionIoDType::F32, ReductionIoDType::F32)
                | (ReductionIoDType::Bf16, ReductionIoDType::Bf16)
                | (ReductionIoDType::F16, ReductionIoDType::F16)
        )
    }

    /// Output (and backward `dy`) storage dtype: `F32` when `gate` and `up` dtypes differ
    /// (matching JAX promotion across `f32`/`bf16`/`f16`), otherwise `io_dtype`.
    pub const fn out_dtype(self) -> ReductionIoDType {
        if self.is_mixed() {
            ReductionIoDType::F32
        } else {
            self.io_dtype
        }
    }
}

/// Complete specification for LoopRes+/mHC collapsed-stream RMSNorm (forward or backward).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MhcCollapsedNormSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub streams: u32,
    pub has_weight: bool,
    pub weight_offset: bool,
    pub after_cast: bool,
    pub backward: bool,
    pub has_read_cotangent: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

/// Stream mixing formula for multi-stream hyper-connections / cross-pass memory blend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamMixKind {
    /// `out_i = (1 - rate_i) * sum_j M_ij * lane_j + rate_i * branch` (cross-pass memory blend).
    MemoryBlend,
    /// `out_i = sum_j M_ij * lane_j + rate_i * branch` (mHC hyper-connection residual write).
    MhcResidualMix,
}

/// Complete specification for fused multi-stream mixing / memory blend (forward or backward).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MhcStreamMixSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub branch_dtype: ReductionIoDType,
    pub kind: StreamMixKind,
    pub streams: u32,
    pub backward: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

/// Complete specification for fused register-resident softmax + Sinkhorn kernel (forward or backward).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SinkhornSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub dim: u32,
    pub iters: u32,
    pub backward: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

/// LoopRes+ depth-read formula (`anchored` vs `mixture`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MixedSourcesKind {
    Anchored,
    Mixture,
}

/// Complete specification for fused LoopRes+ multi-source depth read kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MixedSourcesSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub kind: MixedSourcesKind,
    pub sources: u32,
    pub scaled: bool,
    pub has_known: bool,
    pub has_valid: bool,
    pub shifted: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

/// Block-scaled quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockQuantFormat {
    /// OCP MXFP8: 32-element blocks, E8M0 scale byte, E4M3FN code bytes.
    MxFp8,
    /// Blackwell NVFP4: 16-element blocks, E4M3FN scale byte, packed 2×E2M1 code bytes.
    NvFp4,
}

/// SMEM bytes required by single-read dual-orientation `[32×32]` MXFP8 quantization
/// (`32 × 33 × 4 = 4,224` B padded f32 tile for bank-conflict-free transpose, 128B-aligned = `4,352` B).
pub const BLOCK_QUANT_DUAL_SMEM_BYTES: u32 = 4352;
/// SMEM workspace for `O(V)` 3-pass 11/11/10-bit SMEM radix-select Top-K
/// (`2048 × 4` histogram + `128` warp prefix + `32` broadcast state + `2048 × 4` SMEM Pass-2
/// candidate keys = `16,544` B, 128B-aligned = `16,640` B).
pub const TOPK_RADIX_WORKSPACE_BYTES: u32 = 16640;
/// Minimum per-thread register budget for the 3-pass SMEM radix-select Top-K kernel (`scan.rs`).
pub const TOPK_RADIX_REGISTERS: u32 = 64;

/// Complete specification for warp-native block-scaled quantization (row-major, transposed,
/// dual-orientation single-read MXFP8, 3D `[B, R, D]` batching, `live` row masking, in-register
/// pre-rounding, Blackwell 128×4 tiled scales, dynamic NVFP4 tensor scale, and fused gated SwiGLU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockQuantizeSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub format: BlockQuantFormat,
    pub transpose: bool,
    pub tiled_scales: bool,
    /// MXFP8 single-read dual-orientation: reads each `[32×32]` tile once into padded SMEM and
    /// emits `(codes_row, scales_row, codes_col, scales_col)`.
    pub dual_orientation: bool,
    /// With `dual_orientation`, stores the transposed (column) scales in Blackwell 128×4 tiles.
    pub tiled_scales_col: bool,
    /// Accepts rank-3 `[B, R, D]` inputs (e.g. expert banks `[E, K, N]`) with `grid.z` stride.
    pub batched: bool,
    /// Accepts `S32 [1]` device buffer `p_live`; rows `r >= max(0, live[0])` read as `0.0`.
    pub has_live: bool,
    /// Optional in-register pre-rounding dtype (e.g. FP32 master -> BF16 before quantization).
    pub rounded_to: Option<ReductionIoDType>,
    /// With `NvFp4`, reads `F32 [1]` device buffer `p_tensor_scale_buf` instead of host scalar.
    pub dynamic_tensor_scale: bool,
    /// Reads `[rows, 2 * width]` gate+up in place, applies SwiGLU, and quantizes (MXFP8 row-major).
    pub fused_gated_swiglu: bool,
    /// With `fused_gated_swiglu`, also writes unquantized activation `[rows, width]` in `io_dtype`.
    pub keep_activation: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

/// Complete specification for fused MoE Softmax + Top-K router kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RouterSpec {
    pub target_sm: TargetSm,
    pub top_k: u32,
    pub renormalize: bool,
    pub emit_counts: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

/// Operation kind for zero-atomic routed gather kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatherRowKind {
    /// `out[t, d] = (init[t, d] +) sum_k rows[table[t, k], d] * weights[t, k]`.
    GatherSum,
    /// `out[t, k] = sum_d rows[table[t, k], d] * against[t, d]`.
    GatherDot,
}

/// Complete specification for zero-atomic routed gather-combine / gather-dot kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GatherRowSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub out_dtype: ReductionIoDType,
    pub kind: GatherRowKind,
    pub routes: u32,
    pub has_weights: bool,
    pub has_initial: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

/// Pure Aeneas-extractable warp selector implementing Dew's measured `ROW_SHARE = 40` policy
/// while strictly enforcing hardware thread/warp bounds.
pub const fn derive_row_warps(
    width_hint: u32,
    gated: bool,
    requested_threads: u32,
    facts: NvidiaTargetFacts,
) -> Result<u32, RowSpecError> {
    if requested_threads > 0 {
        if !requested_threads.is_multiple_of(32) {
            Err(RowSpecError::ThreadsNotWarpMultiple)
        } else if requested_threads > facts.max_threads_per_block || requested_threads > 1024 {
            Err(RowSpecError::ThreadsExceedHardwareLimit)
        } else {
            Ok(requested_threads / 32)
        }
    } else {
        let desired_warps = if gated {
            if width_hint > 0 && width_hint <= 128 {
                1u32
            } else {
                4u32
            }
        } else if width_hint > 0 && width_hint <= 128 {
            1u32
        } else if width_hint > 0 && width_hint <= ROW_UNGATED_TWO_WARP_MAX_COLS {
            // Measured optimum: 2 warps (64 threads) up to 2560 cols (`ROW_SHARE = 40`).
            2u32
        } else {
            // Measured optimum: 8 warps (256 threads) for 4096+ wide rows.
            8u32
        };
        let max_warps = facts.max_threads_per_block / 32;
        if max_warps == 0 {
            Err(RowSpecError::ThreadsExceedHardwareLimit)
        } else if desired_warps <= max_warps {
            Ok(desired_warps)
        } else {
            Ok(max_warps)
        }
    }
}

/// Usable dynamic SMEM per CTA when `c` CTAs reside on one SM, accounting for per-CTA reserved
/// shared memory (`min(max_smem_bytes, smem_per_sm / c - reserved_smem_per_cta)`), or `None` if
/// `c` CTAs cannot fit even with zero dynamic shared memory.
pub(crate) const fn cta_smem_cap(facts: NvidiaTargetFacts, c: u32) -> Option<u32> {
    if c == 0 {
        return None;
    }
    let per_cta_sm = facts.smem_per_sm / c;
    if per_cta_sm < facts.reserved_smem_per_cta {
        return None;
    }
    let sm_usable = per_cta_sm - facts.reserved_smem_per_cta;
    if sm_usable < facts.max_smem_bytes {
        Some(sm_usable)
    } else {
        Some(facts.max_smem_bytes)
    }
}

/// Pure Aeneas-extractable launch & SMEM staging planner for all `rows` kernels.
///
/// Guarantees:
/// - `threads_per_block ∈ [32, min(1024, facts.max_threads_per_block)]` and warp-aligned
/// - `vec_elems == 16 / elem_bytes` (`8` for BF16/FP16, `4` for FP32)
/// - `reduce_scratch_bytes`, `stage_smem_bytes`, and `total_smem_bytes` are 128B-aligned
/// - `total_smem_bytes <= facts.max_smem_bytes` (never exceeds hardware SMEM budget; falls back
///   seamlessly to `RowCacheTier::Streaming` for arbitrarily wide rows — zero static width cap!)
pub const fn derive_row_launch_plan(
    io_dtype: ReductionIoDType,
    width_hint: u32,
    staged_rows_count: u32,
    gated: bool,
    requested_threads: u32,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    let warps = match derive_row_warps(width_hint, gated, requested_threads, facts) {
        Ok(w) => w,
        Err(e) => return Err(e),
    };
    let threads = warps * 32;
    let elem_bytes = io_dtype.element_bytes();
    let vec_elems = 16 / elem_bytes;
    let reduce_scratch = align_up(warps * 8, 128);
    if reduce_scratch > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    let avail_stage = facts.max_smem_bytes - reduce_scratch;
    let (stage_smem_bytes, cache_tier) = if width_hint == 0 || staged_rows_count == 0 {
        (0u32, RowCacheTier::Streaming)
    } else {
        let single_row_bytes = (width_hint as u64) * (elem_bytes as u64);
        match single_row_bytes.checked_mul(staged_rows_count as u64) {
            Some(row_bytes_u64) if row_bytes_u64 <= (avail_stage as u64) => {
                match checked_align_up(row_bytes_u64 as u32, 128) {
                    Some(aligned) if aligned <= avail_stage => {
                        (aligned, RowCacheTier::SmemStaged { stage_bytes: aligned })
                    }
                    _ => (0u32, RowCacheTier::Streaming),
                }
            }
            _ => (0u32, RowCacheTier::Streaming),
        }
    };
    let total_smem_bytes = reduce_scratch + stage_smem_bytes;
    let fits_two = match cta_smem_cap(facts, 2) {
        Some(cap) => {
            total_smem_bytes <= cap
                && facts.resident_blocks >= 2
                && threads <= 512
                && threads * 2 <= facts.resident_threads
        }
        None => false,
    };
    let min_cta_per_sm = if fits_two { 2u32 } else { 1u32 };
    Ok(RowLaunchPlan {
        threads_per_block: threads,
        warps_per_block: warps,
        vec_elems,
        reduce_scratch_bytes: reduce_scratch,
        stage_smem_bytes,
        total_smem_bytes,
        min_cta_per_sm,
        cache_tier,
    })
}

/// Pure Aeneas-extractable persistent CTA count for backward weight-gradient partial reduction
/// (`min(ceil(rows / period), max(1, sm_count * max(2, 32 / warps) / period)) * period`, targeting
/// 32 warps/SM across narrow 1-warp and wide multi-warp rows).
pub const fn derive_persistent_ctas(
    rows: u32,
    warps: u32,
    period: u32,
    facts: NvidiaTargetFacts,
) -> Result<u32, RowSpecError> {
    if rows == 0 {
        Err(RowSpecError::ZeroRows)
    } else if period == 0 {
        Err(RowSpecError::ZeroPeriod)
    } else if warps == 0 || warps > 32 {
        Err(RowSpecError::InvalidThreadsPerBlock)
    } else {
        let per_sm = {
            let by_warps = 32 / warps;
            if by_warps > 2 { by_warps } else { 2 }
        };
        let total_slots = (facts.multiprocessors as u64) * (per_sm as u64);
        let cap_groups_u64 = total_slots / (period as u64);
        let cap_groups = if cap_groups_u64 == 0 {
            1u64
        } else {
            cap_groups_u64
        };
        let row_groups = ((rows as u64) - 1) / (period as u64) + 1;
        let groups = if row_groups < cap_groups {
            row_groups
        } else {
            cap_groups
        };
        match groups.checked_mul(period as u64) {
            Some(ctas) if ctas > 0 && ctas <= u32::MAX as u64 => Ok(ctas as u32),
            _ => Err(RowSpecError::ZeroRows),
        }
    }
}

/// Certified launch, residency, and checkpoint plan for Sinkhorn forward/backward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SinkhornPlan {
    pub threads_per_block: u32,
    pub warps_per_block: u32,
    /// `true` when per-thread working matrices fit in `per_thread_regs - ROW_CONTROL_REGISTERS`
    /// and live in registers (0 SMEM for working state; SMEM used only for backward checkpoints).
    pub working_in_regs: bool,
    /// Number of checkpoint matrices kept per thread in SMEM (`0` on forward / `iters == 1` / tight SMEM).
    pub kept_checkpoints: u32,
    /// Rounds between saved checkpoints (`1` on forward or full checkpointing).
    pub checkpoint_every: u32,
    /// Total f32 workspace elements per thread in SMEM (`0` when forward is register-resident;
    /// `kept*hh` when backward working state is in registers; `hh` / `5*hh + 2*h + kept*hh` in SMEM).
    pub per_thread_floats: u32,
    /// Exact 128B-aligned dynamic SMEM bytes (`threads_per_block * per_thread_floats * 4 <= max_smem_bytes`).
    pub smem_bytes: u32,
    /// Occupancy-safe `.minnctapersm` (`1` or `2`).
    pub min_cta_per_sm: u32,
}

const fn sat_mul_u64(a: u64, b: u64) -> u64 {
    match a.checked_mul(b) {
        Some(v) => v,
        None => u64::MAX,
    }
}

const fn sat_add_u64(a: u64, b: u64) -> u64 {
    match a.checked_add(b) {
        Some(v) => v,
        None => u64::MAX,
    }
}

/// Exact O(1) count of forward Sinkhorn rounds replayed during backward checkpoint recomputation.
///
/// Equals `sum_{t=0..iters-1} (if kept == 0 { t } else { t % stride.max(1) })`, shared between
/// `sinkhorn_ckpt_budget` occupancy selection and `codegen::cost` row pricing.
pub const fn sinkhorn_replay_rounds(iters: u32, kept: u32, stride: u32) -> u64 {
    if iters <= 1 {
        return 0;
    }
    let rounds = (iters - 1) as u64;
    if kept == 0 {
        return rounds * (rounds - 1) / 2;
    }
    let s = if stride == 0 { 1u64 } else { stride as u64 };
    let q = rounds / s;
    let r = rounds % s;
    let full = q * (s * (s - 1) / 2);
    let tail = if r > 0 { r * (r - 1) / 2 } else { 0 };
    full + tail
}

/// Derives `(kept_checkpoints, checkpoint_every)` covering `rounds >= 1` backward rounds inside
/// `avail` checkpoint SMEM bytes (`per_ckpt_smem > 0`).
const fn sinkhorn_checkpoint_schedule(rounds: u32, avail: u32, per_ckpt_smem: u32) -> (u32, u32) {
    let max_kept = avail / per_ckpt_smem;
    let used_kept = if max_kept < rounds { max_kept } else { rounds };
    let Some(q) = (rounds - 1).checked_div(used_kept) else {
        return (0u32, rounds);
    };
    let stride = q + 1;
    let actual_kept = (rounds - 1) / stride + 1;
    (actual_kept, stride)
}

const fn sinkhorn_work(iters: u32, avail: u32, per_ckpt_smem: u32) -> u64 {
    if iters <= 1 {
        return sat_mul_u64(11u64, iters as u64);
    }
    let (kept, stride) = sinkhorn_checkpoint_schedule(iters - 1, avail, per_ckpt_smem);
    let replay = sinkhorn_replay_rounds(iters, kept, stride);
    sat_add_u64(sat_mul_u64(11u64, iters as u64), sat_mul_u64(4u64, replay))
}

/// Pure Aeneas-extractable occupancy-aware SMEM checkpoint budget for Sinkhorn backward.
///
/// Evaluates target CTA residencies `c` bounded by hardware CTA slots (`resident_blocks`),
/// thread slots (`resident_threads / threads`), and register slots (`block_registers / (threads * live_regs)`),
/// capping each candidate by `cta_smem_cap(facts, c)` (`min(max_smem_bytes, smem_per_sm / c - reserved)`)
/// and picking the budget `avail <= facts.max_smem_bytes - base_smem` that minimizes `work / c`.
const fn sinkhorn_ckpt_budget(
    iters: u32,
    threads: u32,
    live_regs: u32,
    base_smem: u32,
    per_ckpt_smem: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    if base_smem > facts.max_smem_bytes {
        return 0;
    }
    let full_avail = facts.max_smem_bytes - base_smem;
    if per_ckpt_smem == 0 || iters <= 1 || threads == 0 {
        return full_avail;
    }
    let max_by_threads = facts.resident_threads / threads;
    let max_by_regs = match threads.checked_mul(live_regs) {
        Some(cta_regs) if cta_regs > 0 => facts.block_registers / cta_regs,
        _ => max_by_threads,
    };
    let by_tr = if max_by_threads < max_by_regs {
        max_by_threads
    } else {
        max_by_regs
    };
    let max_ctas = if by_tr < facts.resident_blocks {
        by_tr
    } else {
        facts.resident_blocks
    };
    if max_ctas <= 1 {
        return full_avail;
    }

    let mut best_c = 1u64;
    let mut best_work = sinkhorn_work(iters, full_avail, per_ckpt_smem);
    let mut best_avail = full_avail;

    let mut c = 2u32;
    while c <= max_ctas {
        let Some(cta_smem) = cta_smem_cap(facts, c) else {
            break;
        };
        if cta_smem < base_smem {
            break;
        }
        let avail = cta_smem - base_smem;
        let work = sinkhorn_work(iters, avail, per_ckpt_smem);
        let c64 = c as u64;
        if sat_mul_u64(work, best_c) <= sat_mul_u64(best_work, c64) {
            best_c = c64;
            best_work = work;
            best_avail = avail;
        }
        if c == max_ctas {
            break;
        }
        c += 1;
    }
    best_avail
}

/// Pure Aeneas-extractable register/SMEM workspace and checkpoint planner for Sinkhorn forward/backward.
///
/// Derives residency from `per_thread_regs - ROW_CONTROL_REGISTERS`: keeps working state in registers
/// whenever `hh` (forward) or `5*hh + 2*h` (backward) fits, placing in SMEM only what exceeds the
/// register budget plus backward checkpoints, while certifying 128B-aligned SMEM `<= max_smem_bytes`
/// and complete checkpoint coverage across all `iters - 1` backward rounds.
pub const fn derive_sinkhorn_plan(
    dim: u32,
    iters: u32,
    backward: bool,
    warps: u32,
    facts: NvidiaTargetFacts,
) -> Result<SinkhornPlan, RowSpecError> {
    if dim == 0 {
        return Err(RowSpecError::InvalidSinkhornDim);
    }
    if iters == 0 {
        return Err(RowSpecError::InvalidSinkhornIters);
    }
    if warps == 0 || warps > 32 {
        return Err(RowSpecError::InvalidThreadsPerBlock);
    }
    let threads = warps * 32;
    if threads > facts.max_threads_per_block || threads > 1024 {
        return Err(RowSpecError::ThreadsExceedHardwareLimit);
    }
    let by_block = facts.block_registers / threads;
    let per_thread_regs = if facts.thread_registers < by_block {
        facts.thread_registers
    } else {
        by_block
    };
    if per_thread_regs < ROW_CONTROL_REGISTERS {
        return Err(RowSpecError::SinkhornRegistersExceeded);
    }
    let avail_work_regs = per_thread_regs - ROW_CONTROL_REGISTERS;
    let hh = match dim.checked_mul(dim) {
        Some(v) => v,
        None => return Err(RowSpecError::SmemBudgetInsufficient),
    };
    let work_floats = if backward {
        let work = match SINKHORN_WORKING_MATRICES.checked_mul(hh) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let lines = match dim.checked_mul(2) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        match work.checked_add(lines) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        }
    } else {
        hh
    };
    let working_in_regs = work_floats <= avail_work_regs;
    let live_regs = if working_in_regs {
        work_floats + ROW_CONTROL_REGISTERS
    } else {
        ROW_CONTROL_REGISTERS
    };
    let base_floats = if working_in_regs { 0u32 } else { work_floats };
    let thread_floats = match threads.checked_mul(base_floats) {
        Some(v) => v,
        None => return Err(RowSpecError::SmemBudgetInsufficient),
    };
    let base_smem = match thread_floats.checked_mul(4) {
        Some(v) => v,
        None => return Err(RowSpecError::SmemBudgetInsufficient),
    };
    if base_smem > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    let (kept_checkpoints, checkpoint_every) = if !backward || iters == 1 {
        (0u32, 1u32)
    } else {
        let rounds = iters - 1;
        let ckpt_floats = match threads.checked_mul(hh) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let per_ckpt_smem = match ckpt_floats.checked_mul(4) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let avail_ckpt_smem = sinkhorn_ckpt_budget(
            iters,
            threads,
            live_regs,
            base_smem,
            per_ckpt_smem,
            facts,
        );
        sinkhorn_checkpoint_schedule(rounds, avail_ckpt_smem, per_ckpt_smem)
    };
    let per_thread_floats = base_floats + kept_checkpoints * hh;
    let smem_bytes = threads * per_thread_floats * 4;
    let fits_two = match cta_smem_cap(facts, 2) {
        Some(cap) => {
            smem_bytes <= cap
                && facts.resident_blocks >= 2
                && threads <= 512
                && threads * 2 <= facts.resident_threads
                && live_regs <= facts.block_registers / (threads * 2)
        }
        None => false,
    };
    let min_cta_per_sm = if fits_two { 2u32 } else { 1u32 };
    Ok(SinkhornPlan {
        threads_per_block: threads,
        warps_per_block: warps,
        working_in_regs,
        kept_checkpoints,
        checkpoint_every,
        per_thread_floats,
        smem_bytes,
        min_cta_per_sm,
    })
}

const fn norm_stage_rows_count(gate_form: GateForm, io_dtype: ReductionIoDType) -> u32 {
    if gate_form.is_gate_first() && !matches!(io_dtype, ReductionIoDType::F32) {
        2
    } else {
        1
    }
}

const fn norm_epilogue_staged_rows(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<u32, RowSpecError> {
    // Gate-first stages unrounded FP32 (`2 * io_elem_bytes` for BF16/FP16) so staged and
    // streaming passes agree bit-for-bit; stats-only skips Pass 2 (0 staged rows); other norms
    // stage 1 IO-dtype row.
    match spec.epilogue {
        RowNormEpilogue::Plain => Ok(norm_stage_rows_count(spec.gate_form, spec.io_dtype)),
        RowNormEpilogue::RowQuantizeFp8E4M3 => {
            if facts.supports_fp8 {
                Ok(norm_stage_rows_count(spec.gate_form, spec.io_dtype))
            } else {
                Err(RowSpecError::Fp8UnsupportedOnTarget)
            }
        }
        RowNormEpilogue::StatsOnly => {
            if matches!(spec.kind, RowNormKind::RmsNorm)
                && !spec.has_weight
                && !spec.has_bias
                && !spec.gate_form.is_gated()
            {
                Ok(0)
            } else {
                Err(RowSpecError::InvalidBlockQuantConfig)
            }
        }
    }
}

/// Certifies `RowNormSpec` against `facts` and derives its exact launch & SMEM plan (Aeneas-clean).
pub const fn validate_row_norm_spec(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if spec.weight_period == 0 {
        Err(RowSpecError::ZeroPeriod)
    } else if spec.has_bias && !matches!(spec.kind, RowNormKind::LayerNorm) {
        Err(RowSpecError::BiasRequiresLayerNorm)
    } else if spec.gate_form.is_gated() && !matches!(spec.kind, RowNormKind::RmsNorm) {
        Err(RowSpecError::GateRequiresRmsNorm)
    } else if matches!(spec.residual, ResidualMode::Injected) && spec.inject_group_size == 0 {
        Err(RowSpecError::InjectedRequiresAddOrStream)
    } else {
        let staged_rows = match norm_epilogue_staged_rows(spec, facts) {
            Ok(rows) => rows,
            Err(err) => return Err(err),
        };
        derive_row_launch_plan(
            spec.io_dtype,
            spec.row_width_hint,
            staged_rows,
            spec.gate_form.is_gated(),
            spec.threads_per_block,
            facts,
        )
    }
}

/// Certifies `SwigluSpec` against `facts` and derives its exact launch plan (Aeneas-clean).
pub const fn validate_swiglu_spec(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if matches!(spec.layout, SwigluLayout::Packed) && spec.is_mixed() {
        Err(RowSpecError::MixedPackedSwiglu)
    } else {
        let requested = if spec.threads_per_block == 0 {
            128
        } else {
            spec.threads_per_block
        };
        derive_row_launch_plan(spec.out_dtype(), spec.row_width_hint, 0, false, requested, facts)
    }
}

/// Certifies `MhcCollapsedNormSpec` against `facts` and derives its launch plan (Aeneas-clean).
/// Stream capacity is bounded by checked SMEM and the ABI divisor budget (`u16::MAX`).
pub const fn validate_mhc_collapsed_spec(
    spec: MhcCollapsedNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if spec.streams == 0 || spec.streams > MAX_ABI_STREAM_DIVISOR {
        Err(RowSpecError::InvalidStreamCount)
    } else {
        let plan = match derive_row_launch_plan(
            spec.io_dtype,
            spec.row_width_hint,
            1,
            false,
            spec.threads_per_block,
            facts,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let raw_pre = match spec.streams.checked_mul(4) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let pre_bytes = match checked_align_up(raw_pre, 128) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let min_total = match plan.reduce_scratch_bytes.checked_add(pre_bytes) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        if min_total > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        let with_stage = match plan.total_smem_bytes.checked_add(pre_bytes) {
            Some(v) if v <= facts.max_smem_bytes => Some(v),
            _ => None,
        };
        let (stage_smem_bytes, total_smem_bytes, cache_tier) = match with_stage {
            Some(total) => (
                pre_bytes + plan.stage_smem_bytes,
                total,
                plan.cache_tier,
            ),
            None => (pre_bytes, min_total, RowCacheTier::Streaming),
        };
        let fits_two = total_smem_bytes <= facts.max_smem_bytes / 2
            && plan.threads_per_block <= 512
            && plan.threads_per_block * 2 <= facts.resident_threads;
        Ok(RowLaunchPlan {
            stage_smem_bytes,
            total_smem_bytes,
            min_cta_per_sm: if fits_two { 2 } else { 1 },
            cache_tier,
            ..plan
        })
    }
}

/// Certifies `MhcStreamMixSpec` against `facts` and derives its launch plan (Aeneas-clean).
/// Stream capacity is bounded by checked SMEM for `[S, S]` + `[S]` and the ABI divisor budget.
pub const fn validate_mhc_stream_mix_spec(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if spec.streams == 0 || spec.streams > MAX_ABI_STREAM_DIVISOR {
        Err(RowSpecError::InvalidStreamCount)
    } else {
        let requested = if spec.threads_per_block == 0 {
            128
        } else {
            spec.threads_per_block
        };
        let plan = match derive_row_launch_plan(
            spec.io_dtype,
            spec.row_width_hint,
            0,
            false,
            requested,
            facts,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let ss = match spec.streams.checked_mul(spec.streams) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let floats = match ss.checked_add(spec.streams) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let raw_bytes = match floats.checked_mul(4) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let mix_smem = match checked_align_up(raw_bytes, 128) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let total = match plan.reduce_scratch_bytes.checked_add(mix_smem) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        if total > facts.max_smem_bytes {
            Err(RowSpecError::SmemBudgetInsufficient)
        } else {
            let fits_two = total <= facts.max_smem_bytes / 2
                && plan.threads_per_block <= 512
                && plan.threads_per_block * 2 <= facts.resident_threads;
            Ok(RowLaunchPlan {
                stage_smem_bytes: mix_smem,
                total_smem_bytes: total,
                min_cta_per_sm: if fits_two { 2 } else { 1 },
                ..plan
            })
        }
    }
}

/// Certifies `SinkhornSpec` against `facts` and derives its complete SMEM workspace and checkpoint plan.
pub const fn validate_sinkhorn_spec(
    spec: SinkhornSpec,
    facts: NvidiaTargetFacts,
) -> Result<SinkhornPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if spec.dim == 0 {
        Err(RowSpecError::InvalidSinkhornDim)
    } else if spec.iters == 0 {
        Err(RowSpecError::InvalidSinkhornIters)
    } else if spec.threads_per_block > 0 {
        let warps = match derive_row_warps(0, false, spec.threads_per_block, facts) {
            Ok(w) => w,
            Err(e) => return Err(e),
        };
        derive_sinkhorn_plan(spec.dim, spec.iters, spec.backward, warps, facts)
    } else {
        // Auto-select highest warp count in {4, 2, 1} whose SMEM workspace fits `facts.max_smem_bytes`.
        match derive_sinkhorn_plan(spec.dim, spec.iters, spec.backward, 4, facts) {
            Ok(p) => Ok(p),
            Err(_) => match derive_sinkhorn_plan(spec.dim, spec.iters, spec.backward, 2, facts) {
                Ok(p) => Ok(p),
                Err(_) => derive_sinkhorn_plan(spec.dim, spec.iters, spec.backward, 1, facts),
            },
        }
    }
}

/// Certifies `MixedSourcesSpec` against `facts` and derives its launch plan (Aeneas-clean).
/// Source capacity is bounded by checked SMEM (`2 * sources * 4`) and the ABI divisor budget.
pub const fn validate_mixed_sources_spec(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if spec.sources == 0 || spec.sources > MAX_ABI_STREAM_DIVISOR {
        Err(RowSpecError::InvalidStreamCount)
    } else {
        // Reserve 2 * sources * 4 bytes (squares + dots) in addition to warp scratch via base plan.
        let plan = match derive_row_launch_plan(
            spec.io_dtype,
            0,
            0,
            false,
            spec.threads_per_block,
            facts,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let raw_extra = match spec.sources.checked_mul(8) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let extra = match checked_align_up(raw_extra, 128) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let total = match plan.reduce_scratch_bytes.checked_add(extra) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        if total > facts.max_smem_bytes {
            Err(RowSpecError::SmemBudgetInsufficient)
        } else {
            let fits_two = total <= facts.max_smem_bytes / 2
                && plan.threads_per_block <= 512
                && plan.threads_per_block * 2 <= facts.resident_threads;
            Ok(RowLaunchPlan {
                stage_smem_bytes: extra,
                total_smem_bytes: total,
                min_cta_per_sm: if fits_two { 2 } else { 1 },
                ..plan
            })
        }
    }
}

const fn check_block_quant_hw(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<(), RowSpecError> {
    let bad_pdl = spec.uses_pdl && !facts.supports_pdl;
    if bad_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    match spec.format {
        BlockQuantFormat::MxFp8 => {
            if !facts.supports_fp8 {
                return Err(RowSpecError::Fp8UnsupportedOnTarget);
            }
        }
        BlockQuantFormat::NvFp4 => {
            if !facts.supports_fp4 {
                return Err(RowSpecError::Fp4UnsupportedOnTarget);
            }
        }
    }
    Ok(())
}

const fn check_block_quant_config(spec: BlockQuantizeSpec) -> Result<(), RowSpecError> {
    let is_mx = matches!(spec.format, BlockQuantFormat::MxFp8);
    let is_fp4 = matches!(spec.format, BlockQuantFormat::NvFp4);
    let bad_keep = spec.keep_activation && !spec.fused_gated_swiglu;
    if bad_keep {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let bad_swiglu = spec.fused_gated_swiglu && (spec.transpose || spec.dual_orientation || !is_mx);
    if bad_swiglu {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let bad_dual = spec.dual_orientation && (spec.transpose || !is_mx);
    if bad_dual {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let bad_tcol = spec.tiled_scales_col && !spec.dual_orientation;
    if bad_tcol {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let bad_dyn = spec.dynamic_tensor_scale && !is_fp4;
    if bad_dyn {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    Ok(())
}

const fn validate_block_quant_threads(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<u32, RowSpecError> {
    if spec.dual_orientation {
        let bad_threads = spec.threads_per_block != 0 && spec.threads_per_block != 128;
        if bad_threads {
            return Err(RowSpecError::InvalidThreadsPerBlock);
        }
        if BLOCK_QUANT_DUAL_SMEM_BYTES > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        if 128 > facts.max_threads_per_block {
            return Err(RowSpecError::ThreadsExceedHardwareLimit);
        }
        return Ok(128);
    }
    let requested = if spec.threads_per_block == 0 {
        128
    } else {
        spec.threads_per_block
    };
    let warps = match derive_row_warps(0, false, requested, facts) {
        Ok(w) => w,
        Err(e) => return Err(e),
    };
    Ok(warps * 32)
}

/// Certifies `BlockQuantizeSpec` against `facts` and derives `threads_per_block` (Aeneas-clean).
pub const fn validate_block_quant_spec(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<u32, RowSpecError> {
    if let Err(e) = check_block_quant_hw(spec, facts) {
        return Err(e);
    }
    if let Err(e) = check_block_quant_config(spec) {
        return Err(e);
    }
    validate_block_quant_threads(spec, facts)
}

/// Shared checked SMEM workspace planner for Top-K selection kernels (`RouterSpec` and
/// `TopKMaskSpec`), deriving capacity strictly from `facts.max_smem_bytes` (zero artificial
/// `K = 64` ceiling).
const fn validate_topk_workspace_plan(
    top_k: u32,
    needs_chosen_table: bool,
    uses_pdl: bool,
    requested_threads: u32,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if top_k == 0 {
        Err(RowSpecError::InvalidTopK)
    } else {
        let requested = if requested_threads == 0 {
            128
        } else {
            requested_threads
        };
        let plan = match derive_row_launch_plan(
            ReductionIoDType::F32,
            0,
            0,
            false,
            requested,
            facts,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let warp_bytes = match plan.warps_per_block.checked_mul(8) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let aux_bytes = if needs_chosen_table {
            // 8-byte `(prev_key, prev_idx)` frontier + `top_k * 4` chosen values for router softmax.
            let cval_bytes = match top_k.checked_mul(4) {
                Some(v) => v,
                None => return Err(RowSpecError::SmemBudgetInsufficient),
            };
            match cval_bytes.checked_add(8) {
                Some(v) => v,
                None => return Err(RowSpecError::SmemBudgetInsufficient),
            }
        } else {
            // Single 8-byte `(frontier_key, frontier_idx)` cell for O(V*K) selection + O(V) mask.
            8
        };
        let raw_extra = match warp_bytes.checked_add(aux_bytes) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let extra = match checked_align_up(raw_extra, 128) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let total = match plan.reduce_scratch_bytes.checked_add(extra) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        if total > facts.max_smem_bytes {
            Err(RowSpecError::SmemBudgetInsufficient)
        } else {
            let fits_two = total <= facts.max_smem_bytes / 2
                && plan.threads_per_block <= 512
                && plan.threads_per_block * 2 <= facts.resident_threads;
            Ok(RowLaunchPlan {
                stage_smem_bytes: extra,
                total_smem_bytes: total,
                min_cta_per_sm: if fits_two { 2 } else { 1 },
                ..plan
            })
        }
    }
}

/// Certifies `RouterSpec` against `facts` and derives its launch plan (Aeneas-clean).
pub const fn validate_router_spec(
    spec: RouterSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    validate_topk_workspace_plan(spec.top_k, true, spec.uses_pdl, spec.threads_per_block, facts)
}

/// Certifies `GatherRowSpec` against `facts` and derives its SMEM-bounded launch plan (Aeneas-clean).
/// Route capacity is derived directly from `facts.max_smem_bytes` (zero artificial 32-route cap).
pub const fn validate_gather_row_spec(
    spec: GatherRowSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if spec.routes == 0 {
        Err(RowSpecError::InvalidRouteCount)
    } else if matches!(spec.kind, GatherRowKind::GatherDot) && (spec.has_weights || spec.has_initial)
    {
        Err(RowSpecError::InvalidBlockQuantConfig)
    } else {
        let requested = if spec.threads_per_block == 0 {
            128
        } else {
            spec.threads_per_block
        };
        let plan = match derive_row_launch_plan(
            spec.io_dtype,
            spec.row_width_hint,
            0,
            false,
            requested,
            facts,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let raw_tbl = match spec.routes.checked_mul(4) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let tbl_aligned = match checked_align_up(raw_tbl, 16) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let wgt_bytes = if spec.has_weights { raw_tbl } else { 0u32 };
        let raw_extra = match tbl_aligned.checked_add(wgt_bytes) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let extra = match checked_align_up(raw_extra, 128) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        let total = match plan.reduce_scratch_bytes.checked_add(extra) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        if total > facts.max_smem_bytes {
            Err(RowSpecError::SmemBudgetInsufficient)
        } else {
            let fits_two = total <= facts.max_smem_bytes / 2
                && plan.threads_per_block <= 512
                && plan.threads_per_block * 2 <= facts.resident_threads;
            Ok(RowLaunchPlan {
                stage_smem_bytes: extra,
                total_smem_bytes: total,
                min_cta_per_sm: if fits_two { 2 } else { 1 },
                ..plan
            })
        }
    }
}

/// Maximum kernel parameter count representable in `FormalKernelAbi` (`u8::MAX`, `abi.rs:278`).
pub const ROW_CHAIN_MAX_ABI_PARAMS: u32 = 255;

/// Optional fused row-level reduction stage inside a composable `RowChainSpec` kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowChainReduce {
    /// Pure single-pass streaming pointwise chain (zero reduction / zero SMEM).
    None,
    /// Fused sum reduction broadcast (`val = sum(x)`; post-ops may center/divide via `PreSubRed`/`PreDivRed`).
    Sum,
    /// Fused max reduction broadcast (`val = max(x)`; post-ops may center/divide via `PreSubRed`/`PreDivRed`).
    Max,
    /// Fused mean reduction broadcast (`val = mean(x)`; post-ops may center/divide via `PreSubRed`/`PreDivRed`).
    Mean,
    /// Fused RMSNorm (`y = x * rsqrt(mean(x^2) + eps) * w`).
    RmsNorm { has_weight: bool, weight_offset: bool },
    /// Fused LayerNorm (`y = (x - mean) * rsqrt(var + eps) * w + b`).
    LayerNorm { has_weight: bool, has_bias: bool },
    /// Fused numerically-stable row Softmax (`y = exp(x - max) / sum(exp(x - max))`).
    Softmax,
}

impl RowChainReduce {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::None => "pw",
            Self::Sum => "sum",
            Self::Max => "max",
            Self::Mean => "mean",
            Self::RmsNorm { .. } => "rms",
            Self::LayerNorm { .. } => "ln",
            Self::Softmax => "softmax",
        }
    }
}

/// Complete specification for a generic composable fused pointwise + row-reduction chain kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowChainSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub out_dtype: ReductionIoDType,
    pub reduce: RowChainReduce,
    pub num_sides: u32,
    pub num_aux_outs: u32,
    pub eps_bits: u32,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

/// Complete specification for high-occupancy Top-K logit/mask selection (`top_k_mask`):
/// uses `O(V)` 3-pass SMEM radix-select when `!emit_indices && !emit_values`, and exact descending
/// `O(V * K)` frontier selection when sorted `indices`/`values` are requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TopKMaskSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub top_k: u32,
    pub emit_indices: bool,
    pub emit_values: bool,
    /// Optional `U8 [R, V]` eligibility mask (`0` = forbidden, nonzero = allowed).
    pub has_keep: bool,
    /// When `true`, writes `U8 [R, V]` (`1` selected, `0` masked) instead of `-inf`-masked logits.
    pub mask_output: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

/// Associative operator for high-occupancy 2-level hierarchical chunked prefix scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefixScanOp {
    /// Scalar additive prefix sum (`x + y`, identity `0.0`).
    Add,
    /// Scalar multiplicative prefix product (`x * y`, identity `1.0`).
    Mul,
    /// Numerically stable log-sum-exp prefix scan (`log(exp(x) + exp(y))`, identity `-inf`).
    LogSumExp,
    /// Linear-recurrence affine scan `(a, b) ∘ (a', b') = (a * a', a' * b + b')`, identity `(1, 0)`.
    Affine,
}

impl PrefixScanOp {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Mul => "mul",
            Self::LogSumExp => "lse",
            Self::Affine => "affine",
        }
    }
}

/// Complete specification for a hierarchical chunked prefix scan (`triton_scan` replacement).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkedPrefixScanSpec {
    pub target_sm: TargetSm,
    pub op: PrefixScanOp,
    pub exclusive: bool,
    pub reverse: bool,
    pub emit_chunk_totals: bool,
    pub has_carry_in: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

/// Certifies `RowChainSpec` against `facts` and derives its launch & SMEM staging plan (Aeneas-clean).
/// Side-input and auxiliary-output capacity is derived strictly from `FormalKernelAbi`'s 255-param limit
/// (zero artificial 8-side or 4-aux ceiling).
pub const fn validate_row_chain_spec(
    spec: RowChainSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if matches!(
        spec.reduce,
        RowChainReduce::RmsNorm { has_weight: false, weight_offset: true }
    ) {
        Err(RowSpecError::InvalidChainConfig)
    } else {
        let extra_norm_params: u32 = match spec.reduce {
            RowChainReduce::RmsNorm { has_weight: true, .. }
            | RowChainReduce::LayerNorm { has_weight: true, has_bias: false }
            | RowChainReduce::LayerNorm { has_weight: false, has_bias: true } => 1,
            RowChainReduce::LayerNorm { has_weight: true, has_bias: true } => 2,
            _ => 0,
        };
        // `p_x`, `p_out`, `p_rows`, `p_cols` (4) + optional `p_w`/`p_b` + `num_sides` + `num_aux_outs`.
        let base_params = 4u32 + extra_norm_params;
        let with_sides = match base_params.checked_add(spec.num_sides) {
            Some(v) => v,
            None => return Err(RowSpecError::InvalidChainConfig),
        };
        let total_params = match with_sides.checked_add(spec.num_aux_outs) {
            Some(v) => v,
            None => return Err(RowSpecError::InvalidChainConfig),
        };
        if total_params > ROW_CHAIN_MAX_ABI_PARAMS {
            Err(RowSpecError::InvalidChainConfig)
        } else if matches!(spec.reduce, RowChainReduce::None) {
            let requested = if spec.threads_per_block == 0 {
                128
            } else {
                spec.threads_per_block
            };
            derive_row_launch_plan(spec.io_dtype, spec.row_width_hint, 0, false, requested, facts)
        } else {
            // Stage post-prologue FP32 values (`2 * io_elem_bytes` for BF16/FP16, `1` for F32) when
            // row fits SMEM; automatically switches to streaming with zero static width cap otherwise.
            let staged_rows = if matches!(spec.io_dtype, ReductionIoDType::F32) {
                1
            } else {
                2
            };
            derive_row_launch_plan(
                spec.io_dtype,
                spec.row_width_hint,
                staged_rows,
                false,
                spec.threads_per_block,
                facts,
            )
        }
    }
}

/// Certifies SMEM workspace for `O(V)` 3-pass 11/11/10-bit SMEM radix-select Top-K (Aeneas-clean).
const fn validate_topk_radix_plan(
    top_k: u32,
    uses_pdl: bool,
    requested_threads: u32,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else if top_k == 0 {
        Err(RowSpecError::InvalidTopK)
    } else {
        let requested = if requested_threads == 0 {
            256
        } else {
            requested_threads
        };
        let plan = match derive_row_launch_plan(
            ReductionIoDType::F32,
            0,
            0,
            false,
            requested,
            facts,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        if facts.block_registers / plan.threads_per_block < TOPK_RADIX_REGISTERS {
            return Err(RowSpecError::ThreadsExceedHardwareLimit);
        }
        let extra = TOPK_RADIX_WORKSPACE_BYTES;
        let total = match plan.reduce_scratch_bytes.checked_add(extra) {
            Some(v) => v,
            None => return Err(RowSpecError::SmemBudgetInsufficient),
        };
        if total > facts.max_smem_bytes {
            Err(RowSpecError::SmemBudgetInsufficient)
        } else {
            let fits_two = total <= facts.max_smem_bytes / 2
                && plan.threads_per_block <= 512
                && plan.threads_per_block * 2 <= facts.resident_threads
                && TOPK_RADIX_REGISTERS <= facts.block_registers / (plan.threads_per_block * 2);
            Ok(RowLaunchPlan {
                stage_smem_bytes: extra,
                total_smem_bytes: total,
                min_cta_per_sm: if fits_two { 2 } else { 1 },
                ..plan
            })
        }
    }
}

/// Certifies `TopKMaskSpec` against `facts` and derives its launch & SMEM workspace plan (Aeneas-clean).
/// Uses `O(V)` 3-pass SMEM radix workspace (`TOPK_RADIX_WORKSPACE_BYTES = 16640` B) when neither
/// sorted indices nor values are requested, and the shared frontier workspace otherwise.
pub const fn validate_top_k_mask_spec(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if !spec.emit_indices && !spec.emit_values {
        validate_topk_radix_plan(spec.top_k, spec.uses_pdl, spec.threads_per_block, facts)
    } else {
        validate_topk_workspace_plan(spec.top_k, false, spec.uses_pdl, spec.threads_per_block, facts)
    }
}

/// Default thread count per CTA for `rime.chunked_prefix_scan` when `threads_per_block == 0`.
pub const DEFAULT_SCAN_THREADS: u32 = 256;

/// Certifies `ChunkedPrefixScanSpec` against `facts` and derives its launch & SMEM plan (Aeneas-clean).
pub const fn validate_chunked_prefix_scan_spec(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        Err(RowSpecError::PdlUnsupportedOnTarget)
    } else {
        let requested = if spec.threads_per_block == 0 {
            DEFAULT_SCAN_THREADS
        } else {
            spec.threads_per_block
        };
        let plan = match derive_row_launch_plan(
            ReductionIoDType::F32,
            0,
            0,
            false,
            requested,
            facts,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        // Per-warp prefix scratch (8B/warp for affine `(a, b)` tuples, 4B/warp for scalar ops).
        let extra = align_up(plan.warps_per_block * 8, 128);
        let total = plan.reduce_scratch_bytes + extra;
        if total > facts.max_smem_bytes {
            Err(RowSpecError::SmemBudgetInsufficient)
        } else {
            let fits_two = total <= facts.max_smem_bytes / 2
                && plan.threads_per_block <= 512
                && plan.threads_per_block * 2 <= facts.resident_threads;
            Ok(RowLaunchPlan {
                stage_smem_bytes: extra,
                total_smem_bytes: total,
                min_cta_per_sm: if fits_two { 2 } else { 1 },
                ..plan
            })
        }
    }
}
