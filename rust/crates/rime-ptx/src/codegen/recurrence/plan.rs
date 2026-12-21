//! Pure safe hardware-derived Recurrence (GDN/KDA/SSD/GLA) & Causal Depthwise Conv1D planner
//! (`#![forbid(unsafe_code)]`).
//!
//! Zero `String`, zero `Vec`, zero floats, zero panics: derives chunk size, value-block tiling,
//! conv1d workspace budgets, exact SMEM/TMEM layouts, CUDA grid bounds, per-operand TMA swizzle
//! legality, and per-family legality from `RecurrenceHardwareFacts` (`rime-facts`), shared as the
//! single source of truth with `RecurrenceCodegenSpec::to_isa_request`, `step.rs`, and `conv1d.rs`,
//! and verified unboundedly in Lean 4 (`Rime/Ptx/Recurrence.lean`).

use rime_facts::TargetSm;
use rime_facts::catalog::target_by_generation;

use crate::codegen::gemm::plan::derive_gemm_swizzle;
use crate::codegen::ir::{MmaDType, SwizzleMode, checked_align_up};
use crate::codegen::legalize::{
    IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts, dtype_supported_on, isa_family_for,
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
    RecurrentBackward,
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
            Self::RecurrentBackward => "bwd",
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

/// Pure hardware capability record for recurrence planning (derived from `rime_facts::TargetSm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrenceHardwareFacts {
    pub target_sm: TargetSm,
    pub family: NvidiaIsaFamily,
    pub max_smem_bytes: u32,
    pub max_tmem_columns: u32,
    pub max_threads_per_block: u32,
    pub multiprocessors: u32,
    pub supports_tma: bool,
    pub supports_pdl: bool,
}

impl RecurrenceHardwareFacts {
    /// Derives exact recurrence planning facts from `rime_facts::TargetSm`.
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
        Ok(Self {
            target_sm: sm,
            family,
            max_smem_bytes: nf.max_smem_bytes,
            max_tmem_columns: nf.max_tmem_columns,
            max_threads_per_block: nf.max_threads_per_block,
            multiprocessors,
            supports_tma: nf.supports_tma,
            supports_pdl: nf.supports_pdl,
        })
    }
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
    facts: RecurrenceHardwareFacts,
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
    match cfg.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            if cfg.dtype.is_block_scaled_fp4()
                && (!matches!(cfg.stage, RecurrenceStage::IntraChunkSolve) || tile_m != 128)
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
            if tile_m != 64 || tile_n == 0 || tile_n > max_n || !tile_n.is_multiple_of(8) {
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
            if tile_m != 64 || tile_n == 0 || tile_n > 128 || !tile_n.is_multiple_of(8) {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            if tile_k == 0 || !tile_k.is_multiple_of(mk) {
                return Err(RecurrencePlanError::TileUnsupportedOnFamily);
            }
            Ok((tile_m, tile_n, tile_k))
        }
    }
}

fn round_tmem_cols(raw: u32) -> Result<u32, RecurrencePlanError> {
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
    let smem_bytes = compute_chunked_smem(cfg)?;
    let direct_pkd_gram = matches!(cfg.stage, RecurrenceStage::IntraChunkSolve)
        && matches!(cfg.decay, DecayKind::PerKeyDim);
    let is_blackwell_dc = matches!(cfg.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(cfg.family, NvidiaIsaFamily::HopperWgmmaTma);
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
    let threads_per_block: u32 = if is_hopper { 256 } else { 128 };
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
    facts: RecurrenceHardwareFacts,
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
    facts: RecurrenceHardwareFacts,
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
    facts: RecurrenceHardwareFacts,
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

fn try_chunk_divisor(
    req: RecurrencePlanRequest,
    facts: RecurrenceHardwareFacts,
    stage: RecurrenceStage,
    stages: u32,
    c: u32,
) -> Result<(u32, u32, ChunkedRecurrenceResources, SwizzleMode, SwizzleMode), RecurrencePlanError> {
    if !req.seq_len.is_multiple_of(c) {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let (vb, res, k_swz, v_swz) = pick_chunked_vb(req, facts, stage, c, stages)?;
    Ok((c, vb, res, k_swz, v_swz))
}

fn pick_chunked_for_stages(
    req: RecurrencePlanRequest,
    facts: RecurrenceHardwareFacts,
    stage: RecurrenceStage,
    stages: u32,
) -> Result<(u32, u32, ChunkedRecurrenceResources, SwizzleMode, SwizzleMode), RecurrencePlanError> {
    if req.requested_chunk_size > 0 {
        if req.requested_chunk_size != 16
            && req.requested_chunk_size != 32
            && req.requested_chunk_size != 64
            && req.requested_chunk_size != 128
        {
            return Err(RecurrencePlanError::InvalidChunkSize);
        }
        return try_chunk_divisor(req, facts, stage, stages, req.requested_chunk_size);
    }
    // Auto-select the widest legal chunk divisor of `req.seq_len` (callers pad real tails explicitly).
    if let Ok(found) = try_chunk_divisor(req, facts, stage, stages, 128) {
        return Ok(found);
    }
    let r64 = try_chunk_divisor(req, facts, stage, stages, 64);
    if let Ok(found) = r64 {
        return Ok(found);
    }
    if let Ok(found) = try_chunk_divisor(req, facts, stage, stages, 32) {
        return Ok(found);
    }
    match try_chunk_divisor(req, facts, stage, stages, 16) {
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
    facts: RecurrenceHardwareFacts,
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

fn plan_step_or_bwd(
    req: RecurrencePlanRequest,
    facts: RecurrenceHardwareFacts,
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
    if !is_bwd && req.seq_len != 1 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    // `RecurrentBackward` always consumes `p_h_states` and produces `p_dh` (`dH_0`).
    if is_bwd && !req.has_state_in {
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
    facts: RecurrenceHardwareFacts,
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

/// Derives a complete, hardware-certified `RecurrenceLaunchPlan` from `req` and `facts`.
pub fn derive_recurrence_plan(
    req: RecurrencePlanRequest,
    facts: RecurrenceHardwareFacts,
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
        RecurrenceKernelKind::RecurrentStep | RecurrenceKernelKind::RecurrentBackward => {
            plan_step_or_bwd(req, facts)
        }
        RecurrenceKernelKind::ChunkIntra => plan_chunked(req, facts, RecurrenceStage::IntraChunkSolve),
        RecurrenceKernelKind::ChunkState => plan_chunked(req, facts, RecurrenceStage::InterChunkState),
        RecurrenceKernelKind::ChunkOutput => plan_chunked(req, facts, RecurrenceStage::ChunkOutput),
    }
}
