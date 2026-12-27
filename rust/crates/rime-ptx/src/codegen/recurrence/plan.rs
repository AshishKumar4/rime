//! Pure safe hardware-derived Recurrence (GDN/KDA/SSD/GLA) & Causal Depthwise Conv1D planner
//! (`#![forbid(unsafe_code)]`).
//!
//! Zero `String`, zero `Vec`, zero floats, zero panics: derives chunk size, value-block tiling,
//! conv1d workspace budgets, exact SMEM/TMEM layouts, CUDA grid bounds, per-operand TMA swizzle
//! legality, and per-family legality from `NvidiaTargetFacts` (`rime-facts`), shared as the
//! single source of truth with `RecurrenceCodegenSpec::to_isa_request`, `step.rs`, and `conv1d.rs`,
//! and verified unboundedly in Lean 4 (`Rime/Ptx/Recurrence.lean`).

use crate::codegen::gemm::plan::derive_gemm_swizzle;
use crate::codegen::ir::{MmaDType, SwizzleMode, checked_align_up};
use crate::codegen::legalize::{
    IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts, dtype_supported_on,
};
use crate::codegen::recurrence::{DecayKind, RecurrenceStage};

/// Maximum recurrence chunk size (`C <= 128`).
pub const MAX_RECURRENCE_CHUNK: u32 = 128;
/// Maximum CUDA grid extent along `x` (`2^31 - 1`).
pub const CUDA_MAX_GRID_X: u32 = 2_147_483_647;
/// Maximum CUDA grid extent along `y` or `z` (`2^16 - 1`).
pub const CUDA_MAX_GRID_YZ: u32 = 65_535;

/// Recurrence kernel family covering chunkwise training, single-step decode, backward, and conv1d.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecurrenceKernelKind {
    ChunkIntra,
    ChunkState,
    ChunkOutput,
    RecurrentStep,
    RecurrentStepPool,
    RecurrentStepStaged,
    RecurrentBackward,
    ChunkBwdDqDh,
    ChunkBwdWyKey,
    DepthwiseConv1dFwd,
    DepthwiseConv1dBwd,
}

impl RecurrenceKernelKind {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::ChunkIntra => "chunk_intra",
            Self::ChunkState => "chunk_state",
            Self::ChunkOutput => "chunk_out",
            Self::RecurrentStep => "step",
            Self::RecurrentStepPool => "step_pool",
            Self::RecurrentStepStaged => "step_staged",
            Self::RecurrentBackward => "bwd",
            Self::ChunkBwdDqDh => "chunk_bwd_dq_dh",
            Self::ChunkBwdWyKey => "chunk_bwd_wy_key",
            Self::DepthwiseConv1dFwd => "conv1d_fwd",
            Self::DepthwiseConv1dBwd => "conv1d_bwd",
        }
    }
}

/// Rejections returned by the certifying Stage 4 recurrence planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecurrencePlanError {
    InvalidDimensions,
    InvalidChunkSize,
    InvalidConvWidth,
    UnsupportedDTypeOnTarget,
    PdlUnsupportedOnTarget,
    SmemBudgetExceeded,
    TmemBudgetExceeded,
    TileUnsupportedOnFamily,
    Legalize(IsaLegalityError),
}

/// Complete Stage 4 recurrence / conv1d planning request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrencePlanRequest {
    pub kind: RecurrenceKernelKind,
    pub dtype: MmaDType,
    pub decay: DecayKind,
    pub delta_rule: bool,
    pub batch: u32,
    pub seq_len: u32,
    pub num_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_width: u32,
    pub has_skip: bool,
    pub has_state_in: bool,
    pub has_state_out: bool,
    pub has_silu: bool,
    pub has_bias: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub requested_chunk_size: u32,
    pub requested_value_block: u32,
}

/// Certified hardware launch plan for Stage 4 recurrence & depthwise conv1d kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrenceLaunchPlan {
    pub family: NvidiaIsaFamily,
    pub chunk_size: u32,
    pub key_dim: u32,
    pub value_block: u32,
    pub conv_width: u32,
    pub stages: u32,
    pub threads_per_block: u32,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    /// TMA swizzle for the K/Q operand (`tmap_k`).
    pub swizzle: SwizzleMode,
    /// TMA swizzle for the V/H operand (`tmap_v`), independently legal for `value_block`.
    pub v_swizzle: SwizzleMode,
    /// Legal TMA outer box height (`<= 256`, exact divisor of K/Q outer rows) for `tmap_k`.
    pub k_outer_box: u32,
    /// Legal TMA outer box height (`<= 256`, exact divisor of V/H outer rows) for `tmap_v`.
    pub v_outer_box: u32,
}

/// Tile configuration shared between `derive_recurrence_plan` and `RecurrenceCodegenSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkedRecurrenceConfig {
    pub family: NvidiaIsaFamily,
    pub stage: RecurrenceStage,
    pub decay: DecayKind,
    pub dtype: MmaDType,
    pub chunk_size: u32,
    pub key_dim: u32,
    pub value_block: u32,
    pub stages: u32,
}

/// Derived chunked recurrence hardware resources (shared single source of truth).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkedRecurrenceResources {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub direct_pkd_gram: bool,
}

/// Validates causal depthwise conv1d request (`kernel_width >= 1`, `channels > 0`, PDL, thread cap).
///
/// No artificial kernel-width cutoff: `W <= 16` emits a single-pass unrolled register-shift
/// kernel while `W > 16` emits a constant-register streaming loop (zero SMEM, zero atomics).
pub fn validate_conv1d_spec(
    kernel_width: u32,
    channels: u32,
    uses_pdl: bool,
    facts: NvidiaTargetFacts,
) -> Result<u32, RecurrencePlanError> {
    if kernel_width == 0 {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    if kernel_width.checked_mul(4).is_none() {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    if channels == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if uses_pdl && !facts.supports_pdl {
        return Err(RecurrencePlanError::PdlUnsupportedOnTarget);
    }
    let threads = if channels <= 128 { 128 } else { 256 };
    if threads > facts.max_threads_per_block {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    Ok(threads)
}

/// Computes exact SMEM bytes staged by `RecurrentStep` / `RecurrentBackward` (`128B` warp-reduce
/// scratch + `q`/`k`/(optional `g`) + (for bwd: `dO`/`v`/(optional `u`)), aligned up to `128B`).
pub fn compute_step_smem(
    is_bwd: bool,
    decay: DecayKind,
    delta_rule: bool,
    key_dim: u32,
    value_dim: u32,
    max_smem_bytes: u32,
) -> Result<u32, RecurrencePlanError> {
    let k_mult: u32 = if matches!(decay, DecayKind::PerKeyDim) { 12 } else { 8 };
    let v_mult: u32 = if !is_bwd {
        0
    } else if delta_rule {
        12
    } else {
        8
    };
    let k_bytes = match key_dim.checked_mul(k_mult) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let v_bytes = match value_dim.checked_mul(v_mult) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let sum1 = match 128u32.checked_add(k_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let raw = match sum1.checked_add(v_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let aligned = match checked_align_up(raw, 128) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    if aligned > max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    Ok(aligned)
}

/// Derives the widest legal TMA outer box extent (`1 <= box <= 256`, exact divisor of
/// `outer_rows`) so wide outer dimensions (e.g. `ChunkOutput` `key_dim = 384`) tile cleanly into
/// hardware-legal 3D TMA subtiles (`0` iff `outer_rows == 0` or `> 256` and not a multiple of 8).
pub fn tma_outer_box_dim(outer_rows: u32) -> u32 {
    if outer_rows == 0 {
        0
    } else if outer_rows <= 256 {
        outer_rows
    } else if outer_rows.is_multiple_of(256) {
        256
    } else if outer_rows.is_multiple_of(128) {
        128
    } else if outer_rows.is_multiple_of(64) {
        64
    } else if outer_rows.is_multiple_of(32) {
        32
    } else if outer_rows.is_multiple_of(16) {
        16
    } else if outer_rows.is_multiple_of(8) {
        8
    } else {
        0
    }
}

/// Pure Aeneas-verifiable predicate matching `tma::check_tma_swizzle_row` identically:
/// row bytes must be a positive multiple of 16; on Hopper/Blackwell DC (`wgmma`/`tcgen05`),
/// `SwizzleMode::None` is legal only for a single 16-byte core-matrix row (`row_bytes == 16`);
/// swizzled modes (`B32`/`B64`/`B128`) require `row_bytes >= swz && row_bytes % swz == 0`.
pub fn tma_row_swizzle_ok(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    inner_elems: u32,
    swizzle: SwizzleMode,
) -> bool {
    let row_bytes = match dtype.checked_tile_bytes(inner_elems) {
        Some(v) => v,
        None => return false,
    };
    if row_bytes < 16 || !row_bytes.is_multiple_of(16) {
        return false;
    }
    match swizzle {
        SwizzleMode::None => {
            if matches!(
                family,
                NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
            ) {
                row_bytes == 16
            } else {
                true
            }
        }
        SwizzleMode::B32 => row_bytes >= 32 && row_bytes.is_multiple_of(32),
        SwizzleMode::B64 => row_bytes >= 64 && row_bytes.is_multiple_of(64),
        SwizzleMode::B128 => row_bytes >= 128 && row_bytes.is_multiple_of(128),
    }
}

/// Derives the widest hardware-legal TMA swizzle mode for the K/Q operand row (`key_dim`).
pub fn derive_chunked_swizzle(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    key_dim: u32,
) -> SwizzleMode {
    derive_gemm_swizzle(family, dtype, key_dim)
}

/// Derives the hardware-legal TMA swizzle mode for the V/H operand row (`value_block`):
/// preserves `k_swizzle` when also legal for `value_block`, otherwise derives `value_block`'s own
/// widest legal swizzle so asymmetric `(Dk, Dv)` pairs (e.g. `Dk=128, Dv=32` or `Dk=128, Dv=8`)
/// produce legal TMA descriptors on both `tmap_k` and `tmap_v`.
pub fn derive_chunked_v_swizzle(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    value_block: u32,
    k_swizzle: SwizzleMode,
) -> SwizzleMode {
    if matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync) {
        return SwizzleMode::None;
    }
    if tma_row_swizzle_ok(family, dtype, value_block, k_swizzle) {
        k_swizzle
    } else {
        derive_gemm_swizzle(family, dtype, value_block)
    }
}

/// Validates chunked recurrence `(stage, dtype, decay, chunk_size, key_dim, value_block, stages)`
/// legality per NVIDIA ISA family (shared single source of truth with `RecurrenceCodegenSpec`).
pub fn validate_chunked_recurrence_tiles(
    cfg: ChunkedRecurrenceConfig,
) -> Result<(u32, u32, u32), RecurrencePlanError> {
    if cfg.stages == 0 || cfg.stages > 8 {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    if cfg.chunk_size == 0 || cfg.key_dim == 0 || cfg.value_block == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if cfg.dtype.is_block_scaled_fp4() && matches!(cfg.decay, DecayKind::PerKeyDim) {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let (tile_m, tile_n, tile_k) = match cfg.stage {
        RecurrenceStage::IntraChunkSolve => (cfg.chunk_size, cfg.chunk_size, cfg.key_dim),
        RecurrenceStage::InterChunkState => (cfg.key_dim, cfg.value_block, cfg.chunk_size),
        RecurrenceStage::ChunkOutput => (cfg.chunk_size, cfg.value_block, cfg.key_dim),
    };
    family_tiles(cfg, tile_m, tile_n, tile_k)
}

/// Whether a stage's tile of `tile_m` key rows is products of `unit` rows its MMA takes: a chunk's state holds any
/// number of them, and every other stage's tile is one product of 64 rows.
fn rows_fit(stage: RecurrenceStage, tile_m: u32, unit: u32) -> bool {
    match stage {
        RecurrenceStage::InterChunkState => tile_m.is_multiple_of(unit),
        RecurrenceStage::IntraChunkSolve | RecurrenceStage::ChunkOutput => tile_m == 64,
    }
}

/// A stage's tile `tile_m × tile_n × tile_k`, where `cfg`'s family's MMA takes it in `cfg`'s dtype.
fn family_tiles(
    cfg: ChunkedRecurrenceConfig,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
) -> Result<(u32, u32, u32), RecurrencePlanError> {
    match cfg.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            if cfg.dtype.is_block_scaled_fp4() {
                if !matches!(cfg.stage, RecurrenceStage::IntraChunkSolve) || tile_m != 128 {
                    return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
                }
            } else if matches!(cfg.dtype, MmaDType::Tf32)
                && !matches!(cfg.stage, RecurrenceStage::IntraChunkSolve)
            {
                return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
            }
            let tc_k = cfg.dtype.tcgen05_k();
            if tile_m != 64 && tile_m != 128 {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            if tile_n == 0 || tile_n > 256 || !tile_n.is_multiple_of(8) {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            if tile_k == 0 || !tile_k.is_multiple_of(tc_k) {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            Ok((tile_m, tile_n, tile_k))
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            if !matches!(cfg.stage, RecurrenceStage::IntraChunkSolve)
                && !matches!(cfg.dtype, MmaDType::Bf16 | MmaDType::F16)
            {
                return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
            }
            let wk = cfg.dtype.wgmma_k();
            let max_n: u32 = if matches!(cfg.stage, RecurrenceStage::InterChunkState) {
                128
            } else {
                256
            };
            // A chunk's state holds its key rows as m64 products, a consumer warpgroup's each.
            if !rows_fit(cfg.stage, tile_m, 64)
                || tile_n == 0
                || tile_n > max_n
                || !tile_n.is_multiple_of(8)
            {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            if tile_k == 0 || !tile_k.is_multiple_of(wk) {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            Ok((tile_m, tile_n, tile_k))
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            if !matches!(cfg.dtype, MmaDType::Bf16 | MmaDType::F16) {
                return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
            }
            let mk = cfg.dtype.mma_sync_k();
            // A chunk's state holds its key rows as m16 products, a warp's each.
            if !rows_fit(cfg.stage, tile_m, 16)
                || tile_n == 0
                || tile_n > 128
                || !tile_n.is_multiple_of(8)
            {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            if tile_k == 0 || !tile_k.is_multiple_of(mk) {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            Ok((tile_m, tile_n, tile_k))
        }
    }
}

/// The threads of a stage's CTA. A chunk's state is one product per row tile of its keys (`tile_m`): a consumer
/// warpgroup's m64 on Hopper beside its producer warpgroup, a warp's m16 under `mma.sync`. Every other stage's tile is
/// one product, which `mma.sync` takes as four warps; Blackwell's tensor memory takes any tile with one warpgroup.
fn chunked_threads(family: NvidiaIsaFamily, stage: RecurrenceStage, tile_m: u32) -> Option<u32> {
    let state = matches!(stage, RecurrenceStage::InterChunkState);
    match family {
        NvidiaIsaFamily::HopperWgmmaTma => {
            let consumers = if state { tile_m / 64 } else { 1 };
            (consumers + 1).checked_mul(128)
        }
        NvidiaIsaFamily::BlackwellTcgen05Tmem => Some(128),
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            if state {
                (tile_m / 16).checked_mul(32)
            } else {
                Some(128)
            }
        }
    }
}

pub(super) fn round_tmem_cols(raw: u32) -> Result<u32, RecurrencePlanError> {
    if raw > 512 {
        return Err(RecurrencePlanError::TmemBudgetExceeded);
    }
    if raw <= 32 {
        Ok(32)
    } else if raw <= 64 {
        Ok(64)
    } else if raw <= 128 {
        Ok(128)
    } else if raw <= 256 {
        Ok(256)
    } else {
        Ok(512)
    }
}

fn compute_chunked_smem(cfg: ChunkedRecurrenceConfig) -> Result<u32, RecurrencePlanError> {
    let ck_elems = match cfg.chunk_size.checked_mul(cfg.key_dim) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let ck_bytes = match cfg.dtype.checked_tile_bytes(ck_elems) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let cv_elems = match cfg.chunk_size.checked_mul(cfg.value_block) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let cv_bytes = match cfg.dtype.checked_tile_bytes(cv_elems) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let kv_elems = match cfg.key_dim.checked_mul(cfg.value_block) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let kv_bytes = match cfg.dtype.checked_tile_bytes(kv_elems) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };

    let tri_bytes: u32 = match cfg.stage {
        RecurrenceStage::IntraChunkSolve => {
            let cc = match cfg.chunk_size.checked_mul(cfg.chunk_size) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            let cc4 = match cc.checked_mul(4) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            let tri_mat = match checked_align_up(cc4, 1024) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            let c4 = match cfg.chunk_size.checked_mul(4) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            let g_vec = match checked_align_up(c4, 128) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            let aux_vecs = match g_vec.checked_mul(2) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            let tri_sum = match tri_mat.checked_add(aux_vecs) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            match checked_align_up(tri_sum, 1024) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            }
        }
        RecurrenceStage::InterChunkState | RecurrenceStage::ChunkOutput => 0,
    };

    let stage_bytes: u32 = match cfg.stage {
        RecurrenceStage::IntraChunkSolve => match checked_align_up(ck_bytes, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        },
        RecurrenceStage::InterChunkState => {
            let s = match ck_bytes.checked_add(cv_bytes) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            match checked_align_up(s, 1024) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            }
        }
        RecurrenceStage::ChunkOutput => {
            let s = match ck_bytes.checked_add(kv_bytes) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            match checked_align_up(s, 1024) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            }
        }
    };

    let t16 = match cfg.stages.checked_mul(16) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let t128 = match t16.checked_add(128) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let trailer_bytes = match checked_align_up(t128, 1024) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let staged = match stage_bytes.checked_mul(cfg.stages) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let with_tri = match staged.checked_add(tri_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    match with_tri.checked_add(trailer_bytes) {
        Some(v) => Ok(v),
        None => Err(RecurrencePlanError::SmemBudgetExceeded),
    }
}

/// Single source of truth for chunked recurrence SMEM, TMEM, tile legality, and thread count,
/// called identically by both `derive_recurrence_plan` and `RecurrenceCodegenSpec::to_isa_request`.
pub fn derive_chunked_recurrence_resources(
    cfg: ChunkedRecurrenceConfig,
) -> Result<ChunkedRecurrenceResources, RecurrencePlanError> {
    let (tile_m, tile_n, tile_k) = validate_chunked_recurrence_tiles(cfg)?;
    let threads_per_block = chunked_threads(cfg.family, cfg.stage, tile_m)
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let smem_bytes = compute_chunked_smem(cfg)?;
    let direct_pkd_gram = matches!(cfg.stage, RecurrenceStage::IntraChunkSolve)
        && matches!(cfg.decay, DecayKind::PerKeyDim);
    let is_blackwell_dc = matches!(cfg.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let tmem_columns: u32 = if is_blackwell_dc && !direct_pkd_gram {
        let base: u32 = match cfg.stage {
            RecurrenceStage::IntraChunkSolve => cfg.chunk_size,
            RecurrenceStage::InterChunkState => match cfg.value_block.checked_mul(2) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::TmemBudgetExceeded),
            },
            RecurrenceStage::ChunkOutput => cfg.value_block,
        };
        let raw: u32 = if cfg.dtype.is_block_scaled_fp4() {
            match base.checked_add(8) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::TmemBudgetExceeded),
            }
        } else {
            base
        };
        round_tmem_cols(raw)?
    } else {
        0
    };
    Ok(ChunkedRecurrenceResources {
        tile_m,
        tile_n,
        tile_k,
        smem_bytes,
        tmem_columns,
        threads_per_block,
        direct_pkd_gram,
    })
}

fn try_chunked_candidate(
    facts: NvidiaTargetFacts,
    cfg: ChunkedRecurrenceConfig,
) -> Result<(ChunkedRecurrenceResources, SwizzleMode, SwizzleMode), RecurrencePlanError> {
    let k_swz = derive_chunked_swizzle(facts.family, cfg.dtype, cfg.key_dim);
    let v_swz = derive_chunked_v_swizzle(facts.family, cfg.dtype, cfg.value_block, k_swz);
    if facts.supports_tma {
        let v_outer = match cfg.stage {
            RecurrenceStage::ChunkOutput => cfg.key_dim,
            RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => cfg.chunk_size,
        };
        if tma_outer_box_dim(cfg.chunk_size) == 0 || tma_outer_box_dim(v_outer) == 0 {
            return Err(RecurrencePlanError::TileUnsupportedOnFamily);
        }
        if !tma_row_swizzle_ok(facts.family, cfg.dtype, cfg.key_dim, k_swz) {
            return Err(RecurrencePlanError::TileUnsupportedOnFamily);
        }
        if !tma_row_swizzle_ok(facts.family, cfg.dtype, cfg.value_block, v_swz) {
            return Err(RecurrencePlanError::TileUnsupportedOnFamily);
        }
    }
    let res = derive_chunked_recurrence_resources(cfg)?;
    if res.smem_bytes > facts.max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    if res.tmem_columns > facts.max_tmem_columns {
        return Err(RecurrencePlanError::TmemBudgetExceeded);
    }
    if res.threads_per_block > facts.max_threads_per_block {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    Ok((res, k_swz, v_swz))
}

fn try_vb_divisor(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    base_cfg: ChunkedRecurrenceConfig,
    vb: u32,
) -> Result<(u32, ChunkedRecurrenceResources, SwizzleMode, SwizzleMode), RecurrencePlanError> {
    if !req.value_dim.is_multiple_of(vb) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let cfg = ChunkedRecurrenceConfig {
        value_block: vb,
        ..base_cfg
    };
    let (res, k_swz, v_swz) = try_chunked_candidate(facts, cfg)?;
    Ok((vb, res, k_swz, v_swz))
}

fn pick_chunked_vb(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    stage: RecurrenceStage,
    chunk_size: u32,
    stages: u32,
) -> Result<(u32, ChunkedRecurrenceResources, SwizzleMode, SwizzleMode), RecurrencePlanError> {
    let base_cfg = ChunkedRecurrenceConfig {
        family: facts.family,
        stage,
        decay: req.decay,
        dtype: req.dtype,
        chunk_size,
        key_dim: req.key_dim,
        value_block: 128,
        stages,
    };
    if req.requested_value_block > 0 {
        return try_vb_divisor(req, facts, base_cfg, req.requested_value_block);
    }
    if req.value_dim <= 256 {
        let r_full = try_vb_divisor(req, facts, base_cfg, req.value_dim);
        if let Ok(found) = r_full {
            return Ok(found);
        }
    }
    let r128 = try_vb_divisor(req, facts, base_cfg, 128);
    if let Ok(found) = r128 {
        return Ok(found);
    }
    if let Ok(found) = try_vb_divisor(req, facts, base_cfg, 64) {
        return Ok(found);
    }
    if let Ok(found) = try_vb_divisor(req, facts, base_cfg, 32) {
        return Ok(found);
    }
    if let Ok(found) = try_vb_divisor(req, facts, base_cfg, 16) {
        return Ok(found);
    }
    match try_vb_divisor(req, facts, base_cfg, 8) {
        Ok(found) => Ok(found),
        Err(last_err) => match r128 {
            Ok(_) => Err(last_err),
            Err(first_err) => Err(first_err),
        },
    }
}

/// A chunk size `c`'s value block, resources and swizzles; a sequence's last chunk a tail of the tokens `c`
/// leaves, which the kernels mask.
fn try_chunk_size(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    stage: RecurrenceStage,
    stages: u32,
    c: u32,
) -> Result<(u32, u32, ChunkedRecurrenceResources, SwizzleMode, SwizzleMode), RecurrencePlanError> {
    let (vb, res, k_swz, v_swz) = pick_chunked_vb(req, facts, stage, c, stages)?;
    Ok((c, vb, res, k_swz, v_swz))
}

fn pick_chunked_for_stages(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    stage: RecurrenceStage,
    stages: u32,
) -> Result<(u32, u32, ChunkedRecurrenceResources, SwizzleMode, SwizzleMode), RecurrencePlanError> {
    if req.requested_chunk_size > 0 {
        return try_chunk_size(req, facts, stage, stages, req.requested_chunk_size);
    }
    // Prefer `C = 64` first so forward (`ChunkIntra`/`ChunkState`/`ChunkOutput`) and backward
    // (`ChunkBwdDqDh`/`ChunkBwdWyKey`) auto-select one coherent training chunk size across all SMs;
    // explicit `requested_chunk_size = 128` remains supported on Blackwell DC / Hopper forward.
    let r64 = try_chunk_size(req, facts, stage, stages, 64);
    if let Ok(found) = r64 {
        return Ok(found);
    }
    if let Ok(found) = try_chunk_size(req, facts, stage, stages, 128) {
        return Ok(found);
    }
    if let Ok(found) = try_chunk_size(req, facts, stage, stages, 32) {
        return Ok(found);
    }
    match try_chunk_size(req, facts, stage, stages, 16) {
        Ok(found) => Ok(found),
        Err(last_err) => match r64 {
            Ok(_) => Err(last_err),
            Err(first_err) => Err(first_err),
        },
    }
}

fn check_conv1d_caps(req: RecurrencePlanRequest) -> Result<(), RecurrencePlanError> {
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32) {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if req.delta_rule || !matches!(req.decay, DecayKind::None) || req.has_skip {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if req.requested_chunk_size > 1 {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    if req.requested_value_block > 0 && req.requested_value_block != req.value_dim {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if req.conv_width == 1 && (req.has_state_in || req.has_state_out) {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    if req.seq_len.checked_add(req.conv_width).is_none() {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    Ok(())
}

fn plan_conv1d(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<RecurrenceLaunchPlan, RecurrencePlanError> {
    check_conv1d_caps(req)?;
    let threads = validate_conv1d_spec(req.conv_width, req.value_dim, req.uses_pdl, facts)?;
    let c_blocks = (req.value_dim - 1) / threads + 1;
    if matches!(req.kind, RecurrenceKernelKind::DepthwiseConv1dFwd) {
        if req.batch > CUDA_MAX_GRID_X || c_blocks > CUDA_MAX_GRID_YZ {
            return Err(RecurrencePlanError::InvalidDimensions);
        }
    } else if c_blocks > CUDA_MAX_GRID_X {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    Ok(RecurrenceLaunchPlan {
        family: facts.family,
        chunk_size: 1,
        key_dim: 1,
        value_block: req.value_dim,
        conv_width: req.conv_width,
        stages: 1,
        threads_per_block: threads,
        smem_bytes: 0,
        tmem_columns: 0,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    })
}

fn step_or_bwd_state_ok(
    is_bwd: bool,
    is_pool: bool,
    has_state_in: bool,
    has_state_out: bool,
) -> bool {
    if is_bwd {
        has_state_in
    } else if is_pool {
        has_state_in && has_state_out
    } else {
        true
    }
}

fn plan_step_or_bwd(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<RecurrenceLaunchPlan, RecurrencePlanError> {
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32) {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if req.num_heads == 0 || req.key_dim == 0 || req.value_dim == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if req.conv_width > 0 {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    if req.has_silu || req.has_bias {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if req.requested_chunk_size > 1 {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    if req.requested_value_block > 0 && req.requested_value_block != req.value_dim {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let is_bwd = matches!(req.kind, RecurrenceKernelKind::RecurrentBackward);
    let is_pool = matches!(req.kind, RecurrenceKernelKind::RecurrentStepPool);
    if !is_bwd && req.seq_len != 1 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    // `RecurrentBackward` always consumes `p_h_states` and produces `p_dh` (`dH_0`).
    // `RecurrentStepPool` always binds a state pool (`has_state_in` & `has_state_out`).
    if !step_or_bwd_state_ok(is_bwd, is_pool, req.has_state_in, req.has_state_out) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let bh = (req.batch as u64) * (req.num_heads as u64);
    if bh > (CUDA_MAX_GRID_X as u64) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let state_elems = match req.key_dim.checked_mul(req.value_dim) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::InvalidDimensions),
    };
    if state_elems.checked_mul(4).is_none() {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let threads: u32 = 128;
    if threads > facts.max_threads_per_block {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let smem_bytes = compute_step_smem(
        is_bwd,
        req.decay,
        req.delta_rule,
        req.key_dim,
        req.value_dim,
        facts.max_smem_bytes,
    )?;
    Ok(RecurrenceLaunchPlan {
        family: facts.family,
        chunk_size: 1,
        key_dim: req.key_dim,
        value_block: req.value_dim,
        conv_width: 0,
        stages: 1,
        threads_per_block: threads,
        smem_bytes,
        tmem_columns: 0,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    })
}

fn plan_chunked(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    stage: RecurrenceStage,
) -> Result<RecurrenceLaunchPlan, RecurrencePlanError> {
    if req.num_heads == 0 || req.key_dim == 0 || req.value_dim == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if req.conv_width > 0 {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    // Chunked schedules (`RecurrenceCodegenSpec`) do not carry external initial/final state or
    // separate `accurate` mode; reject unsupported options explicitly rather than silently dropping them.
    if req.has_silu
        || req.has_bias
        || req.has_skip
        || req.has_state_in
        || req.has_state_out
        || req.accurate
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let bh = (req.batch as u64) * (req.num_heads as u64);
    if bh > (CUDA_MAX_GRID_YZ as u64) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let (stages, chunk_size, value_block, res, swizzle, v_swizzle) =
        match pick_chunked_for_stages(req, facts, stage, 2) {
            Ok((c, vb, r, ks, vs)) => (2u32, c, vb, r, ks, vs),
            Err(first_err) => match pick_chunked_for_stages(req, facts, stage, 1) {
                Ok((c, vb, r, ks, vs)) => (1u32, c, vb, r, ks, vs),
                Err(_) => return Err(first_err),
            },
        };
    let k_outer_box = tma_outer_box_dim(chunk_size);
    let v_outer = match stage {
        RecurrenceStage::ChunkOutput => req.key_dim,
        RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => chunk_size,
    };
    let v_outer_box = tma_outer_box_dim(v_outer);
    Ok(RecurrenceLaunchPlan {
        family: facts.family,
        chunk_size,
        key_dim: req.key_dim,
        value_block,
        conv_width: 0,
        stages,
        threads_per_block: res.threads_per_block,
        smem_bytes: res.smem_bytes,
        tmem_columns: res.tmem_columns,
        swizzle,
        v_swizzle,
        k_outer_box,
        v_outer_box,
    })
}

fn compute_chunk_bwd_g_bytes(
    decay: DecayKind,
    chunk_size: u32,
    key_dim: u32,
) -> Result<u32, RecurrencePlanError> {
    match decay {
        DecayKind::None => Ok(0),
        DecayKind::PerHead => {
            let g4 = match chunk_size.checked_mul(4) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            match checked_align_up(g4, 1024) {
                Some(v) => Ok(v),
                None => Err(RecurrencePlanError::SmemBudgetExceeded),
            }
        }
        DecayKind::PerKeyDim => {
            let cdk = match chunk_size.checked_mul(key_dim) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            let cdk4 = match cdk.checked_mul(4) {
                Some(v) => v,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            };
            match checked_align_up(cdk4, 1024) {
                Some(v) => Ok(v),
                None => Err(RecurrencePlanError::SmemBudgetExceeded),
            }
        }
    }
}

/// Shared checked SMEM byte layout for chunked GDN/KDA/SSD backward (`ChunkBwdDqDh` and
/// `ChunkBwdWyKey`), used identically by both `derive_recurrence_plan` (verified in Lean 4)
/// and `chunk_bwd.rs` PTX emission so proved totals and emitted offsets can never drift.
/// The operands of a `ChunkBwdDqDh` chunk lie together from `g_off` to `s_off`; its second stage holds the same
/// block again after `total_bytes`. Equal successive offsets denote an empty prefetched tile. A single-stage
/// walk can load `dO` over the retired decay and `W` over the consumed half-precision state. A keywise decay
/// always uses the retired Gram tile for `W` in stripes. Other decays replace `Q` by the Gram matrix.
/// When `dh_f32_off == dh_16_off`, the carry remains in the updating products' lane fragments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkBwdSmemLayout {
    pub total_bytes: u32,
    pub g_off: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub do_off: u32,
    pub w_off: u32,
    pub s_off: u32,
    pub dh_f32_off: u32,
    pub dh_16_off: u32,
    pub ds_off: u32,
    pub dq_off: u32,
    pub dk_off: u32,
    pub dw_off: u32,
    pub sa_off: u32,
    pub sb_off: u32,
}

/// Derives checked SMEM offsets and total bytes for chunked GDN/KDA/SSD backward
/// (`ChunkBwdDqDh` when `!is_wy_key`, or `ChunkBwdWyKey` with `vq = value_block` held-sum).
pub fn derive_chunk_bwd_smem_layout(
    is_wy_key: bool,
    decay: DecayKind,
    delta_rule: bool,
    chunk_size: u32,
    key_dim: u32,
    value_block: u32,
) -> Result<ChunkBwdSmemLayout, RecurrencePlanError> {
    backward_tiles(is_wy_key, decay, delta_rule, chunk_size, key_dim, value_block, false, 0)
}

/// Count the registers still available beside the largest live row and product
/// fragments. The shared carry body uses 96–116 registers on SM86 through SM120
/// (ptxas, 128 × 128 packed bf16), rounded to the warp's 256-register quantum.
/// A tcgen05 tile has 64 row owners. A warpgroup tile has 128 participant lanes.
/// A slot transfer can overlap a second fragment of the same size with the
/// carry, so charge two fp32 registers per owned element. The warp-issued
/// head-decayed Gram product loads four A and two B registers alongside
/// the carried state, one more warp allocation quantum.
fn carry_register_bytes(facts: NvidiaTargetFacts, decay: DecayKind, layout: ChunkBwdSmemLayout) -> u32 {
    let bytes = layout.dh_16_off - layout.dh_f32_off;
    let owners = if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) { 64 } else { 128 };
    let fixed = match (facts.family, decay) {
        (NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma, DecayKind::PerHead) => 128,
        _ => 120,
    };
    let registers = fixed + bytes / (2 * owners);
    if registers <= facts.thread_registers && registers <= facts.block_registers / 128 { bytes } else { 0 }
}

/// Keep all loads in flight when they fit. Only a walk whose inputs and carry exceed the
/// device budget reuses a retired tile. The next stage prefetches the same inputs as the first.
pub(super) fn resident_backward_tiles(
    req: RecurrencePlanRequest, facts: NvidiaTargetFacts, is_wy_key: bool, chunk: u32, vb: u32,
) -> Result<ChunkBwdSmemLayout, RecurrencePlanError> {
    let full = derive_chunk_bwd_smem_layout(is_wy_key, req.decay, req.delta_rule, chunk, req.key_dim, vb)?;
    // A fragment fitting the register file can remain in its tensor-core
    // lanes even when all operands are resident. Input reuse is independent.
    let registers = carry_register_bytes(facts, req.decay, full);
    let reuse = full.total_bytes > facts.max_smem_bytes;
    backward_tiles(is_wy_key, req.decay, req.delta_rule, chunk, req.key_dim, vb, reuse, registers)
}

fn prefetched_bytes(reuse: bool, need: u32, retired: u32) -> u32 {
    if reuse && need <= retired { 0 } else { need }
}

#[allow(clippy::too_many_arguments)]
fn backward_tiles(
    is_wy_key: bool,
    decay: DecayKind,
    delta_rule: bool,
    chunk_size: u32,
    key_dim: u32,
    value_block: u32,
    reuse: bool,
    register_bytes: u32,
) -> Result<ChunkBwdSmemLayout, RecurrencePlanError> {
    let dk_pad = match checked_align_up(key_dim, 64) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let g_bytes = compute_chunk_bwd_g_bytes(decay, chunk_size, key_dim)?;
    let s1 = match 1024u32.checked_add(g_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    if !is_wy_key {
        let qk_raw = match chunk_size.checked_mul(dk_pad) {
            Some(v) => match v.checked_mul(2) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let qk_b = match checked_align_up(qk_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let do_raw = match chunk_size.checked_mul(value_block) {
            Some(v) => match v.checked_mul(2) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let do_b = match checked_align_up(do_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let cc_raw = match chunk_size.checked_mul(chunk_size) {
            Some(v) => match v.checked_mul(2) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let cc_b = match checked_align_up(cc_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let dh_elems = match dk_pad.checked_mul(value_block) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let dh4_raw = match dh_elems.checked_mul(4) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let dh4_b = match checked_align_up(dh4_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let dh2_raw = match dh_elems.checked_mul(2) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let dh2_b = match checked_align_up(dh2_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s2 = match s1.checked_add(qk_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s3 = match s2.checked_add(qk_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let do_input = prefetched_bytes(reuse, do_b, g_bytes);
        let s4 = match s3.checked_add(do_input) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let separate = if delta_rule { qk_b } else { 0 };
        let w_b = match decay {
            DecayKind::PerKeyDim => 0,
            DecayKind::None | DecayKind::PerHead => separate,
        };
        let w_input = prefetched_bytes(reuse, w_b, dh2_b);
        let s5 = match s4.checked_add(w_input) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s_b: u32 = match decay {
            DecayKind::PerKeyDim => cc_b,
            DecayKind::None | DecayKind::PerHead => 0,
        };
        let s6 = match s5.checked_add(s_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let carry_bytes = prefetched_bytes(true, dh4_b, register_bytes);
        let s7 = match s6.checked_add(carry_bytes) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let total = match s7.checked_add(dh2_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        Ok(ChunkBwdSmemLayout {
            total_bytes: total,
            g_off: 1024,
            q_off: s1,
            k_off: s2,
            do_off: s3,
            w_off: s4,
            s_off: s5,
            dh_f32_off: s6,
            dh_16_off: s7,
            ds_off: 0,
            dq_off: 0,
            dk_off: 0,
            dw_off: 0,
            sa_off: 0,
            sb_off: 0,
        })
    } else {
        let cc4_raw = match chunk_size.checked_mul(chunk_size) {
            Some(v) => match v.checked_mul(4) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let ds_b = match checked_align_up(cc4_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let cdk4_raw = match chunk_size.checked_mul(key_dim) {
            Some(v) => match v.checked_mul(4) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let grad_b = match checked_align_up(cdk4_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let dw_b: u32 = if delta_rule { grad_b } else { 0 };
        let stage_a_cols = if value_block > key_dim { value_block } else { key_dim };
        let stage_a_raw = match chunk_size.checked_mul(stage_a_cols) {
            Some(v) => match v.checked_mul(2) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let stage_a_b = match checked_align_up(stage_a_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let stage_b_rows = if chunk_size > key_dim { chunk_size } else { key_dim };
        let sb_v = match stage_b_rows.checked_mul(value_block) {
            Some(v) => match v.checked_mul(2) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let sb_k = match chunk_size.checked_mul(key_dim) {
            Some(v) => match v.checked_mul(2) {
                Some(b) => b,
                None => return Err(RecurrencePlanError::SmemBudgetExceeded),
            },
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let stage_b_raw = if sb_v > sb_k { sb_v } else { sb_k };
        let stage_b_b = match checked_align_up(stage_b_raw, 1024) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s2 = match s1.checked_add(ds_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s3 = match s2.checked_add(grad_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s4 = match s3.checked_add(grad_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s5 = match s4.checked_add(dw_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let s6 = match s5.checked_add(stage_a_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        let total = match s6.checked_add(stage_b_b) {
            Some(v) => v,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        };
        Ok(ChunkBwdSmemLayout {
            total_bytes: total,
            g_off: 1024,
            q_off: 0,
            k_off: 0,
            do_off: 0,
            w_off: 0,
            s_off: 0,
            dh_f32_off: 0,
            dh_16_off: 0,
            ds_off: s1,
            dq_off: s2,
            dk_off: s3,
            dw_off: s4,
            sa_off: s5,
            sb_off: s6,
        })
    }
}

/// SMEM bytes of `stages` stages: the layout holds one, and each other repeats its operands.
fn chunk_bwd_smem_bytes(layout: ChunkBwdSmemLayout, stages: u32) -> Result<u32, RecurrencePlanError> {
    if stages <= 1 {
        return Ok(layout.total_bytes);
    }
    let stage = match layout.s_off.checked_sub(layout.g_off) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    match layout.total_bytes.checked_add(stage) {
        Some(v) => Ok(v),
        None => Err(RecurrencePlanError::SmemBudgetExceeded),
    }
}

/// Tensor-memory columns: one slice of a product at a time and, for `ChunkBwdDqDh`, the Gram matrix beside it
/// where a tensor core computes that.
fn chunk_bwd_tmem_cols(
    is_wy_key: bool,
    decay: DecayKind,
    chunk_size: u32,
    vb: u32,
) -> Result<u32, RecurrencePlanError> {
    if is_wy_key {
        return Ok(chunk_size);
    }
    let slice: u32 = if vb < 64 { vb } else { 64 };
    match decay {
        DecayKind::PerKeyDim => Ok(slice),
        DecayKind::None | DecayKind::PerHead => match slice.checked_add(chunk_size) {
            Some(v) => Ok(v),
            None => Err(RecurrencePlanError::TmemBudgetExceeded),
        },
    }
}

#[allow(clippy::manual_range_contains)] fn try_chunk_bwd_vb(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    is_wy_key: bool,
    chunk_size: u32,
    vb: u32,
    stages: u32,
) -> Result<(u32, u32, u32), RecurrencePlanError> {
    if vb < 16 || vb > 128 || !vb.is_multiple_of(16) || !req.value_dim.is_multiple_of(vb) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let layout = resident_backward_tiles(req, facts, is_wy_key, chunk_size, vb)?;
    let smem_bytes = chunk_bwd_smem_bytes(layout, stages)?;
    if smem_bytes > facts.max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    let tmem_columns: u32 = if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        let raw_cols = chunk_bwd_tmem_cols(is_wy_key, req.decay, chunk_size, vb)?;
        let rounded = round_tmem_cols(raw_cols)?;
        if rounded > facts.max_tmem_columns {
            return Err(RecurrencePlanError::TmemBudgetExceeded);
        }
        rounded
    } else {
        0
    };
    Ok((vb, smem_bytes, tmem_columns))
}

fn pick_chunk_bwd_vb(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    is_wy_key: bool,
    chunk_size: u32,
) -> Result<(u32, u32, u32), RecurrencePlanError> {
    if req.requested_value_block > 0 {
        return try_chunk_bwd_vb(req, facts, is_wy_key, chunk_size, req.requested_value_block, 1);
    }
    if let Ok(found) = try_chunk_bwd_vb(req, facts, is_wy_key, chunk_size, 128, 1) {
        return Ok(found);
    }
    if let Ok(found) = try_chunk_bwd_vb(req, facts, is_wy_key, chunk_size, req.value_dim, 1) {
        return Ok(found);
    }
    if let Ok(found) = try_chunk_bwd_vb(req, facts, is_wy_key, chunk_size, 64, 1) {
        return Ok(found);
    }
    if let Ok(found) = try_chunk_bwd_vb(req, facts, is_wy_key, chunk_size, 32, 1) {
        return Ok(found);
    }
    try_chunk_bwd_vb(req, facts, is_wy_key, chunk_size, 16, 1)
}

/// The widest value block that fits, for every CTA of a head repeats the work on its keys. `ChunkBwdDqDh` copies
/// the next chunk's operands while it works on one if a second stage fits beside it. The chunks of `ChunkBwdWyKey`
/// are launched apart.
#[allow(clippy::collapsible_if)] // The proofs' extraction takes no `let` chains.
fn pick_chunk_bwd_stages(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    is_wy_key: bool,
    chunk_size: u32,
) -> Result<(u32, u32, u32, u32), RecurrencePlanError> {
    let (vb, smem, tmem) = pick_chunk_bwd_vb(req, facts, is_wy_key, chunk_size)?;
    if !is_wy_key {
        if let Ok((vb, smem, tmem)) = try_chunk_bwd_vb(req, facts, is_wy_key, chunk_size, vb, 2) {
            return Ok((2, vb, smem, tmem));
        }
    }
    Ok((1, vb, smem, tmem))
}

#[allow(clippy::manual_range_contains)]
fn plan_chunk_bwd(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    is_wy_key: bool,
) -> Result<RecurrenceLaunchPlan, RecurrencePlanError> {
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if req.num_heads == 0 || req.key_dim == 0 || req.value_dim == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if req.conv_width > 0 {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    if req.has_silu || req.has_bias || req.has_skip || req.has_state_in {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if is_wy_key && req.has_state_out {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if req.key_dim < 16 || req.key_dim > 256 || !req.key_dim.is_multiple_of(16) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let chunk_size: u32 = if req.requested_chunk_size > 0 {
        req.requested_chunk_size
    } else {
        64
    };
    // The trained geometry: chunks of 64 tokens, a sequence's last a tail of the rest, which the kernels mask.
    if chunk_size != 64 {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let num_chunks = req.seq_len.div_ceil(chunk_size);
    let bh = (req.batch as u64) * (req.num_heads as u64);
    if is_wy_key {
        if num_chunks > CUDA_MAX_GRID_X || bh > (CUDA_MAX_GRID_YZ as u64) {
            return Err(RecurrencePlanError::InvalidDimensions);
        }
    } else if bh > (CUDA_MAX_GRID_X as u64) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let threads: u32 = 128;
    if threads > facts.max_threads_per_block {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let (stages, value_block, smem_bytes, tmem_columns) =
        pick_chunk_bwd_stages(req, facts, is_wy_key, chunk_size)?;
    if !is_wy_key && (req.value_dim / value_block) > CUDA_MAX_GRID_YZ {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    Ok(RecurrenceLaunchPlan {
        family: facts.family,
        chunk_size,
        key_dim: req.key_dim,
        value_block,
        conv_width: 0,
        stages,
        threads_per_block: threads,
        smem_bytes,
        tmem_columns,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    })
}

/// Exact SMEM byte layout for single-launch multi-token SMEM-resident `RecurrentStepStaged`
/// (`19341`): holds reduction scratch, Q/K/G/V/out vectors, optional causal conv history
/// (`[K-1, 2*Dk + Dv]`), and persistent recurrent state (`[Dk, Dv]`) in SMEM across all `S` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedStepSmemLayout {
    pub q_off: u32,
    pub k_off: u32,
    pub g_off: u32,
    pub v_off: u32,
    pub out_off: u32,
    pub held_v_off: u32,
    pub held_q_off: u32,
    pub held_k_off: u32,
    pub state_off: u32,
    pub total_bytes: u32,
}

/// Derives the exact SMEM byte layout for `RecurrentStepStaged`.
pub fn derive_staged_step_smem_layout(
    decay: DecayKind,
    key_dim: u32,
    value_dim: u32,
    conv_width: u32,
    state_elem_bytes: u32,
    hist_elem_bytes: u32,
) -> Result<StagedStepSmemLayout, RecurrencePlanError> {
    if key_dim == 0 || value_dim == 0 || (state_elem_bytes != 2 && state_elem_bytes != 4) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if conv_width == 1 || (conv_width >= 2 && hist_elem_bytes != 2 && hist_elem_bytes != 4) {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    let dk4 = match key_dim.checked_mul(4) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let dv4 = match value_dim.checked_mul(4) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let q_off: u32 = 128;
    let k_off = match q_off.checked_add(dk4) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let g_off = match k_off.checked_add(dk4) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let g_bytes = if matches!(decay, DecayKind::PerKeyDim) { dk4 } else { 0 };
    let v_off = match g_off.checked_add(g_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let out_off = match v_off.checked_add(dv4) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let after_vec = match out_off.checked_add(dv4) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let held_v_off = match checked_align_up(after_vec, 16) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let hist_len = if conv_width >= 2 { conv_width - 1 } else { 0 };
    let hv_bytes = match hist_len.checked_mul(value_dim) {
        Some(v) => match v.checked_mul(hist_elem_bytes) {
            Some(b) => b,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        },
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let hqk_bytes = match hist_len.checked_mul(key_dim) {
        Some(v) => match v.checked_mul(hist_elem_bytes) {
            Some(b) => b,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        },
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let held_q_off = match held_v_off.checked_add(hv_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let held_k_off = match held_q_off.checked_add(hqk_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let after_held = match held_k_off.checked_add(hqk_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let state_off = match checked_align_up(after_held, 16) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let state_bytes = match key_dim.checked_mul(value_dim) {
        Some(v) => match v.checked_mul(state_elem_bytes) {
            Some(b) => b,
            None => return Err(RecurrencePlanError::SmemBudgetExceeded),
        },
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let raw_total = match state_off.checked_add(state_bytes) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    let total_bytes = match checked_align_up(raw_total, 1024) {
        Some(v) => v,
        None => return Err(RecurrencePlanError::SmemBudgetExceeded),
    };
    Ok(StagedStepSmemLayout {
        q_off,
        k_off,
        g_off,
        v_off,
        out_off,
        held_v_off,
        held_q_off,
        held_k_off,
        state_off,
        total_bytes,
    })
}

/// Plans `RecurrentStepStaged` with exact `state_elem_bytes` (`2` for BF16, `4` for F32) and
/// `hist_elem_bytes` (`2` for BF16/F16, `4` for F32).
pub fn derive_staged_step_plan(
    req: RecurrencePlanRequest,
    state_elem_bytes: u32,
    hist_elem_bytes: u32,
    facts: NvidiaTargetFacts,
) -> Result<(RecurrenceLaunchPlan, StagedStepSmemLayout), RecurrencePlanError> {
    if req.batch == 0 || req.seq_len == 0 || req.num_heads == 0 || req.key_dim == 0 || req.value_dim == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32) {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if req.uses_pdl && !facts.supports_pdl {
        return Err(RecurrencePlanError::PdlUnsupportedOnTarget);
    }
    if req.conv_width == 1 || (req.conv_width == 0 && (req.has_silu || req.has_bias)) {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    let bh = (req.batch as u64) * (req.num_heads as u64);
    if bh > (CUDA_MAX_GRID_X as u64) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let threads: u32 = 128;
    if threads > facts.max_threads_per_block {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let layout = derive_staged_step_smem_layout(
        req.decay,
        req.key_dim,
        req.value_dim,
        req.conv_width,
        state_elem_bytes,
        hist_elem_bytes,
    )?;
    if layout.total_bytes > facts.max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    Ok((
        RecurrenceLaunchPlan {
            family: facts.family,
            chunk_size: 1,
            key_dim: req.key_dim,
            value_block: req.value_dim,
            conv_width: req.conv_width,
            stages: 1,
            threads_per_block: threads,
            smem_bytes: layout.total_bytes,
            tmem_columns: 0,
            swizzle: SwizzleMode::None,
            v_swizzle: SwizzleMode::None,
            k_outer_box: 1,
            v_outer_box: 1,
        },
        layout,
    ))
}

/// Derives a complete, hardware-certified `RecurrenceLaunchPlan` from `req` and `facts`.
pub fn derive_recurrence_plan(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<RecurrenceLaunchPlan, RecurrencePlanError> {
    if req.batch == 0 || req.seq_len == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if !dtype_supported_on(facts.target_sm, req.dtype) {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if req.uses_pdl && !facts.supports_pdl {
        return Err(RecurrencePlanError::PdlUnsupportedOnTarget);
    }
    match req.kind {
        RecurrenceKernelKind::DepthwiseConv1dFwd | RecurrenceKernelKind::DepthwiseConv1dBwd => {
            plan_conv1d(req, facts)
        }
        RecurrenceKernelKind::RecurrentStep
        | RecurrenceKernelKind::RecurrentStepPool
        | RecurrenceKernelKind::RecurrentBackward => plan_step_or_bwd(req, facts),
        RecurrenceKernelKind::RecurrentStepStaged => {
            let (plan, _) = derive_staged_step_plan(req, 4, 2, facts)?;
            Ok(plan)
        }
        RecurrenceKernelKind::ChunkBwdDqDh => plan_chunk_bwd(req, facts, false),
        RecurrenceKernelKind::ChunkBwdWyKey => plan_chunk_bwd(req, facts, true),
        RecurrenceKernelKind::ChunkIntra => plan_chunked(req, facts, RecurrenceStage::IntraChunkSolve),
        RecurrenceKernelKind::ChunkState => plan_chunked(req, facts, RecurrenceStage::InterChunkState),
        RecurrenceKernelKind::ChunkOutput => plan_chunked(req, facts, RecurrenceStage::ChunkOutput),
    }
}
