//! Pure safe hardware-derived FlashAttention / FlashDecoding / QSA planner (`#![forbid(unsafe_code)]`).
//!
//! Zero `String`, zero `Vec`, zero floats, zero panics: derives GQA ratios, GQA query-head packing,
//! FlashDecoding split-KV wave counts, paged-KV alignment, arbitrary hardware-bounded `head_dim`/
//! `value_dim` (including absorbed MLA `576/512`), CUDA grid legality, and exact SMEM/TMEM budgets
//! directly from `NvidiaTargetFacts` (`rime-facts`), serving as the single source of truth
//! shared with `attention/mod.rs` and certified unboundedly in Lean 4 (`Rime/Ptx/Attention.lean`).

use crate::codegen::attention::AttentionMask;
use crate::codegen::gemm::plan::{PARTS_MERGED_AT_ONCE, derive_gemm_swizzle};
use crate::codegen::ir::{MmaDType, SwizzleMode, checked_align_up, hopper_setmaxnreg_budgets};
use crate::codegen::prefetch::CP_ASYNC_PENDING;
use crate::codegen::legalize::{
    IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts, dtype_supported_on, div_ceil_u64, ring_stages,
};
use rime_facts::work::split_parts;

/// CUDA maximum `grid.y` / `grid.z` launch extent (`65,535`).
pub const CUDA_MAX_GRID_YZ: u32 = 65_535;
/// CUDA maximum `grid.x` launch extent (`2^31 - 1`).
pub const CUDA_MAX_GRID_X: u32 = 2_147_483_647;

/// Attention schedule family covering training prefill, serving decode (split-KV, merge, and
/// fused single-launch direct decode), and QSA/sink/packed-doc variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionScheduleKind {
    PrefillForward,
    PrefillBackward,
    DecodeSplitKv,
    DecodeMerge,
    DecodeDirect,
    QsaForward,
    QsaBackward,
}

impl AttentionScheduleKind {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::PrefillForward => "prefill_fwd",
            Self::PrefillBackward => "prefill_bwd",
            Self::DecodeSplitKv => "decode_split",
            Self::DecodeMerge => "decode_merge",
            Self::DecodeDirect => "decode_direct",
            Self::QsaForward => "qsa_fwd",
            Self::QsaBackward => "qsa_bwd",
        }
    }
}

/// Rejections returned by the certifying Stage 4 attention planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionPlanError {
    InvalidDimensions,
    InvalidGqaRatio,
    InvalidPageAlignment,
    InvalidWindowSize,
    InvalidSplitCount,
    UnsupportedDTypeOnTarget,
    PdlUnsupportedOnTarget,
    SmemBudgetExceeded,
    TmemBudgetExceeded,
    TileUnsupportedOnFamily,
    Legalize(IsaLegalityError),
}

/// Complete Stage 4 attention / decode / QSA planning request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionPlanRequest {
    pub kind: AttentionScheduleKind,
    pub dtype: MmaDType,
    pub batch: u32,
    pub seq_q: u32,
    pub seq_kv: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub value_dim: u32,
    /// `0` = contiguous KV cache; `> 0` = paged KV block size (tokens/page).
    pub page_size: u32,
    pub mask: AttentionMask,
    pub softcap: bool,
    pub has_sinks: bool,
    pub has_doc_ids: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    /// Backward: whether the bias's gradient reads probabilities other than those `dV` takes
    /// (`AttentionSurface::keeps_probabilities`), which may take a tile of their own (`owns_probability_tile`).
    pub keeps_probabilities: bool,
    /// The bytes each key lands in its stage beside the stage's tiles before the loader takes them into the queries'
    /// type: a cache of codes' keys and values with their scales (`AttentionSurface` `Codes`), else 0.
    pub staged_key_bytes: u32,
    /// The values are the leading columns of the keys (`AttentionSurface::values_in_key`), which a forward may read from
    /// the keys' own tile (`values_share_keys`).
    pub values_in_key: bool,
    /// Backward: what the call makes, which its tiles and tensor memory hold (`BackwardMakes`); a forward's
    /// `GRADIENTS_MADE`, unread.
    pub makes: BackwardMakes,
    /// Backward and delta calls: the output's gradient arrives in fp32 beside 16-bit operands
    /// (`AttentionSurface::split_grads`), its tiles fp32 words (`grad_dtype`); any other call's `false`.
    pub split_grads: bool,
    /// Optional explicit overrides (`0` = hardware-derived).
    pub requested_block_q: u32,
    pub requested_block_kv: u32,
    pub requested_stages: u32,
    pub requested_splits: u32,
}

/// What a backward call makes, which its tiles and tensor memory hold: the keys' and values' gradients (`key_grads`,
/// `AttentionSurface::dq_only` false), the queries' (`query_grads`, `AttentionSurface::delta` false), or a delta call's
/// `D` alone, by the walk's products or from the output (`delta_of_output`, `AttentionSurface::delta_products` false),
/// whose kernel is the output's own (`output_delta_resources`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BackwardMakes {
    pub key_grads: bool,
    pub query_grads: bool,
    pub bias_grads: bool,
    pub delta_of_output: bool,
    /// Whether the walk of the queries adds its part of each query tile's gradient into it: a call of one pass, not a
    /// delta call (`bwd::walk_adds_dq`).
    pub adds_query_grads: bool,
    /// Backward: whether the walk of the queries stages fp32 logits' gradients and row origins for deterministic
    /// query-shared band bias gradients (`AttentionSurface::orders_band_grads`).
    pub ordered_band: bool,
}

/// What a backward of every gradient makes, and what a forward's request names.
pub const GRADIENTS_MADE: BackwardMakes = BackwardMakes {
    key_grads: true,
    query_grads: true,
    bias_grads: false,
    delta_of_output: false,
    adds_query_grads: true,
    ordered_band: false,
};

/// Whether a backward call makes at least one gradient (`dK`/`dV`, `dQ`, or bias gradients), as opposed to a delta
/// call (`D` alone).
pub const fn makes_gradients(makes: BackwardMakes) -> bool {
    makes.key_grads || makes.query_grads || makes.bias_grads
}

/// Whether a call is a backward's delta of the output alone (`BackwardMakes::delta_of_output`), which runs a kernel of
/// its own without a ring, on a forward's grid of its queries' tiles, heads and batch rows.
pub const fn delta_of_output(is_bwd: bool, makes: BackwardMakes) -> bool {
    is_bwd && !makes_gradients(makes) && makes.delta_of_output
}

/// Whether a backward call is the query-stationary pass (`AttentionDirection::BackwardDq`), which holds a tile of
/// queries and walks the keys on its ring (`PrefillTileConfig::walks_keys`): makes `dQ` alone without global `dQ`
/// reductions (`!key_grads && query_grads && !adds_query_grads && !delta_of_output`).
pub const fn backward_walks_keys(is_bwd: bool, makes: BackwardMakes) -> bool {
    is_bwd && !makes.key_grads && makes.query_grads && !makes.adds_query_grads && !makes.delta_of_output
}

/// Whether a call's passes of 16-bit elements, the gate's, the query prologue's and the rotations' pullback's loads and
/// stores, take `dtype`: the 16-bit types.
pub const fn passes_take(dtype: MmaDType) -> bool {
    dtype.element_bits() == 16
}

/// Whether a delta call's loads and stores take `dtype`: the 16-bit types, and fp32 (as TF32), whose output gradient
/// and output it reads as fp32 words.
pub const fn deltas_take(dtype: MmaDType) -> bool {
    dtype.element_bits() >= 16
}

/// Whether a backward of `dtype` makes what `makes` asks as its emission takes it: a delta call (no gradients),
/// of either form, of the types a delta takes (`deltas_take`).
pub const fn makes_take(is_bwd: bool, makes: BackwardMakes, dtype: MmaDType) -> bool {
    !is_bwd || makes_gradients(makes) || deltas_take(dtype)
}

/// Certified hardware launch plan for Stage 4 attention / decode / QSA kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionLaunchPlan {
    pub family: NvidiaIsaFamily,
    pub block_q: u32,
    pub block_kv: u32,
    pub head_dim: u32,
    pub value_dim: u32,
    pub gqa_ratio: u32,
    pub gqa_packed_q: bool,
    /// Number of GQA query heads processed together per KV-stream pass (`1` for prefill/QSA/MHA,
    /// up to `64` on tensor-core GQA decode, up to `16` on vectorized `LDG.E.128` GQA decode).
    pub gqa_group_tile: u32,
    /// True iff the kernel executes hardware tensor-core MMA (`tcgen05` / `wgmma` / `mma.sync`).
    pub uses_tensor_core: bool,
    pub stages: u32,
    pub cluster_ctas: u32,
    pub uses_cta_group_2: bool,
    pub threads_per_block: u32,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub kv_splits: u32,
    pub page_size: u32,
    pub swizzle: SwizzleMode,
}

/// Tile configuration passed to the shared prefill SMEM/TMEM/thread resource derivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillTileConfig {
    pub family: NvidiaIsaFamily,
    pub is_bwd: bool,
    pub dtype: MmaDType,
    pub block_q: u32,
    pub block_kv: u32,
    pub head_dim: u32,
    /// The width of a value head and the output's.
    pub value_dim: u32,
    pub stages: u32,
    pub cta_div: u32,
    /// Whether every CTA walks a single tile of keys (`walks_one_key_tile`).
    pub one_tile: bool,
    /// Backward: whether the CTA holds a tile of queries and their output gradient and walks the tiles of keys and values
    /// on its ring (the pass of the queries' gradient, `AttentionDirection::BackwardDq`), staging `dS` alone; else it
    /// holds a tile of keys and values and walks the tiles of queries.
    pub walks_keys: bool,
    /// Backward: whether the CTA makes the gradients of its keys and values, beside the queries'.
    pub key_grads: bool,
    /// Backward: whether the CTA makes the queries' gradient. A delta call (`D` alone) makes no gradient.
    pub query_grads: bool,
    /// Backward: whether the walk of the queries adds its part of each query tile's gradient into it, which a Blackwell
    /// walk holds in tensor memory (`backward_columns`).
    pub adds_query_grads: bool,
    /// Backward: whether the bias's gradient reads probabilities other than those `dV` takes (`owns_probability_tile`):
    /// a call with the bias's gradient and a fill or a dropout.
    pub keeps_probabilities: bool,
    /// Forward: the bytes each key lands in its stage beside the stage's tiles (`AttentionPlanRequest::staged_key_bytes`).
    pub staged_key_bytes: u32,
    /// The values are the leading columns of the keys (`AttentionPlanRequest::values_in_key`).
    pub values_in_key: bool,
    /// Backward: the output gradient's tiles are fp32 words (`AttentionPlanRequest::split_grads`, `grad_dtype`).
    pub split_grads: bool,
    /// Backward: stages fp32 logits' gradients and row origins for deterministic query-shared band bias gradients.
    pub ordered_band: bool,
}

/// The type of the output gradient's tiles in a call of `dtype`: fp32 words, as TF32's, where it arrives in fp32
/// (`AttentionPlanRequest::split_grads`), else the call's own.
pub const fn grad_dtype(dtype: MmaDType, split_grads: bool) -> MmaDType {
    if split_grads { MmaDType::Tf32 } else { dtype }
}

/// Whether `family`'s products take an fp32 output gradient's halves from tiles of their own, in the call's type and
/// laid out as its 16-bit gradient's (`wgmma`'s and `tcgen05`'s, which read shared memory alone); `mma.sync`'s take
/// them from its fp32 words in registers.
pub const fn halves_tiled(family: NvidiaIsaFamily) -> bool {
    matches!(family, NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem)
}

/// A delta call's tiles of its output gradient, `elems` of it (`output_delta_resources`): its halves' where the products
/// read an fp32 gradient's from tiles of their own (`halves_tiled`), else its words' (`grad_dtype`).
fn delta_grad_bytes(family: NvidiaIsaFamily, dtype: MmaDType, split_grads: bool, elems: u32) -> Result<u32, AttentionPlanError> {
    if split_grads && halves_tiled(family) {
        halves_bytes(family, dtype, split_grads, elems)
    } else {
        checked_aligned_tile_bytes(grad_dtype(dtype, split_grads), elems)
    }
}

/// Shared memory for a deterministic backward of a query-shared band bias (`AttentionSurface::orders_band_grads`):
/// the step's fp32 logits' gradients (`local_q * block_kv`) and row origins (`local_q`), aligned to 1024 B.
pub(crate) fn band_scratch_bytes(
    ordered_band: bool,
    walks_keys: bool,
    local_q: u32,
    block_kv: u32,
) -> Result<u32, AttentionPlanError> {
    if !ordered_band || walks_keys {
        return Ok(0);
    }
    let cols = match block_kv.checked_add(1) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let elems = match local_q.checked_mul(cols) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    checked_aligned_tile_bytes(MmaDType::Tf32, elems)
}

/// Shared memory of Hopper backward's dedicated fp32 `dQ` TMA reduction buffer (`4 * local_q * head_dim`, aligned to
/// 1024 B): allocated for non-wide 16-bit query-walks with `head_dim <= value_dim` and no `split_grads` / `ordered_band`,
/// letting `dQ` stage and fire `cp.reduce.async.bulk.tensor.add` overlapped with `dV`+`dK` and `S_{t+1}`+`dP_{t+1}`
/// without draining WGMMA to reuse stage `t`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hopper_dq_buf_bytes(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    walks_keys: bool,
    adds_query_grads: bool,
    split_grads: bool,
    ordered_band: bool,
    local_q: u32,
    head_dim: u32,
    value_dim: u32,
) -> Result<u32, AttentionPlanError> {
    let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    if !is_hopper
        || walks_keys
        || !adds_query_grads
        || split_grads
        || ordered_band
        || wide_heads(dtype, head_dim, value_dim)
        || head_dim > value_dim
    {
        return Ok(0);
    }
    let elems = match local_q.checked_mul(head_dim) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    checked_aligned_tile_bytes(MmaDType::Tf32, elems)
}

/// Adds backward's optional trailing scratch (`band_scratch_bytes` + `hopper_dq_buf_bytes`) onto `base`.
fn add_bwd_tail_smem(
    base: u32,
    cfg: PrefillTileConfig,
    local_q: u32,
) -> Result<u32, AttentionPlanError> {
    let band = band_scratch_bytes(cfg.ordered_band, cfg.walks_keys, local_q, cfg.block_kv)?;
    let with_band = match base.checked_add(band) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let dq_buf = hopper_dq_buf_bytes(
        cfg.family,
        cfg.dtype,
        cfg.walks_keys,
        cfg.adds_query_grads,
        cfg.split_grads,
        cfg.ordered_band,
        local_q,
        cfg.head_dim,
        cfg.value_dim,
    )?;
    match with_band.checked_add(dq_buf) {
        Some(v) => Ok(v),
        None => Err(AttentionPlanError::SmemBudgetExceeded),
    }
}

/// The shared memory of an fp32 output gradient's halves (`halves_tiled`), `elems` of them in `dtype`'s tiles: none
/// where the call's gradient is of its own type or its family's products take them from registers.
fn halves_bytes(family: NvidiaIsaFamily, dtype: MmaDType, split_grads: bool, elems: u32) -> Result<u32, AttentionPlanError> {
    if !(split_grads && halves_tiled(family)) {
        return Ok(0);
    }
    let tile = checked_aligned_tile_bytes(dtype, elems)?;
    match tile.checked_mul(2) {
        Some(v) => Ok(v),
        None => Err(AttentionPlanError::SmemBudgetExceeded),
    }
}

/// Exact prefill hardware resources shared by both `plan.rs` and `attention/mod.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillResources {
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub pv_k: u32,
}

/// Validates and derives exact GQA ratio `num_q_heads / num_kv_heads >= 1`, bounding
/// `num_q_heads <= 65535` so CUDA `grid.z` and formal ABI `u16` multipliers never overflow.
pub fn derive_attention_gqa_ratio(
    num_q_heads: u32,
    num_kv_heads: u32,
) -> Result<u32, AttentionPlanError> {
    if num_q_heads == 0
        || num_q_heads > CUDA_MAX_GRID_YZ
        || num_kv_heads == 0
        || !num_q_heads.is_multiple_of(num_kv_heads)
    {
        return Err(AttentionPlanError::InvalidGqaRatio);
    }
    Ok(num_q_heads / num_kv_heads)
}

/// Validates paged-KV alignment (`page_size == 0`, or `page_size % block_kv == 0`, or
/// `block_kv % page_size == 0`), matching `attention_mosaic_derivation._pages_hold`.
pub fn validate_paged_kv_alignment(page_size: u32, block_kv: u32) -> Result<(), AttentionPlanError> {
    if page_size == 0 {
        return Ok(());
    }
    if block_kv == 0 {
        return Err(AttentionPlanError::InvalidPageAlignment);
    }
    if page_size.is_multiple_of(block_kv) || block_kv.is_multiple_of(page_size) {
        Ok(())
    } else {
        Err(AttentionPlanError::InvalidPageAlignment)
    }
}

/// Splits of the keys and values a decode kernel gives its queries, unless some are asked for. Two of its blocks run on
/// a multiprocessor at once.
pub fn derive_decode_kv_splits(
    batch: u32,
    num_kv_heads: u32,
    seq_kv: u32,
    block_kv: u32,
    multiprocessors: u32,
    requested_splits: u32,
) -> Result<u32, AttentionPlanError> {
    if batch == 0 || num_kv_heads == 0 || seq_kv == 0 || block_kv == 0 {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let kv_tiles = (seq_kv - 1) / block_kv + 1;
    if requested_splits > 0 {
        return Ok(requested_splits);
    }
    let blocks = batch as u64 * num_kv_heads as u64;
    // What a split writes for the merge is less than a step loads.
    Ok(split_parts(blocks, kv_tiles, 1, PARTS_MERGED_AT_ONCE, multiprocessors.saturating_mul(2)))
}

/// Whether the values fit where they come from: the keys' leading columns (`values_in_key`), no wider than the keys, or
/// an operand of their own.
const fn values_fit_keys(values_in_key: bool, head_dim: u32, value_dim: u32) -> bool {
    !values_in_key || value_dim <= head_dim
}

/// Whether a request of `kind` in `dtype` takes its output gradient: in the call's type, or in fp32 beside 16-bit
/// operands (`split_grads`, `AttentionPlanRequest::split_grads`) where it is a prefill backward's, whose products take
/// its halves from registers (`mma.sync`'s) or tiles of their own (`halves_tiled`).
const fn takes_split_grads(split_grads: bool, kind: AttentionScheduleKind, dtype: MmaDType) -> bool {
    !split_grads || (matches!(kind, AttentionScheduleKind::PrefillBackward) && passes_take(dtype))
}

fn check_attention_request(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<u32, AttentionPlanError> {
    if req.batch == 0
        || req.seq_q == 0
        || req.seq_kv == 0
        || req.head_dim == 0
        || req.value_dim == 0
    {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    if !values_fit_keys(req.values_in_key, req.head_dim, req.value_dim) {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    if matches!(req.mask, AttentionMask::SlidingWindow { window_size: 0 }) {
        return Err(AttentionPlanError::InvalidWindowSize);
    }
    let gqa_ratio = derive_attention_gqa_ratio(req.num_q_heads, req.num_kv_heads)?;
    if !dtype_supported_on(facts.target_sm, req.dtype) || req.dtype.is_block_scaled_fp4() {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    if !takes_split_grads(req.split_grads, req.kind, req.dtype) {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    if req.uses_pdl && !facts.supports_pdl {
        return Err(AttentionPlanError::PdlUnsupportedOnTarget);
    }
    Ok(gqa_ratio)
}

/// The fewest stages a kernel's emission overlaps its loads with: a second, so that a load runs beside the products of
/// the stage before, and on a `tcgen05` forward a third, since the first product of the next tile runs beside the
/// second of this one and holds its stage too. A ring takes more where its part's latencies do (`deepen_prefill`, `deepen_qsa`).
const fn overlapped_stages(family: NvidiaIsaFamily, is_bwd: bool) -> u32 {
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            if is_bwd {
                2
            } else {
                3
            }
        }
        NvidiaIsaFamily::HopperWgmmaTma if is_bwd => 3,
        _ => 2,
    }
}

fn check_decode_caps(req: AttentionPlanRequest) -> Result<(), AttentionPlanError> {
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32) {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    // The planner derives how deep the ring is (`pick_prefill_staged`).
    if req.has_doc_ids || req.requested_stages > 0 {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    // A split call's sinks join at its merge, which folds them after the parts.
    let sinks_of_split = matches!(req.kind, AttentionScheduleKind::DecodeSplitKv) && req.has_sinks;
    if sinks_of_split {
        return Err(AttentionPlanError::InvalidSplitCount);
    }
    if matches!(req.kind, AttentionScheduleKind::DecodeDirect) && req.requested_splits > 1 {
        return Err(AttentionPlanError::InvalidSplitCount);
    }
    if req.requested_block_q > 0 && req.requested_block_q != req.seq_q {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if req.seq_q > CUDA_MAX_GRID_YZ {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let bh = (req.batch as u64) * (req.num_q_heads as u64);
    if bh > CUDA_MAX_GRID_X as u64 {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    Ok(())
}

/// Derives maximal KV-once GQA query-head packing group `g_blk ∈ [1, min(gqa_ratio, 16)]` and
/// aligned SMEM budget `align_up(128 + g_blk * (head_dim + value_dim) * 4, 128) <= max_smem_bytes`.
pub fn derive_decode_gqa_group_tile(
    gqa_ratio: u32,
    head_dim: u32,
    value_dim: u32,
    max_smem_bytes: u32,
) -> Result<(u32, u32), AttentionPlanError> {
    if gqa_ratio == 0 || head_dim == 0 || value_dim == 0 {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let d_sum = match head_dim.checked_add(value_dim) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let per_head = match d_sum.checked_mul(4) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    if max_smem_bytes < 256 {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    let max_aligned = (max_smem_bytes / 128) * 128;
    let avail = max_aligned - 128;
    let max_fit = avail / per_head;
    if max_fit == 0 {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    let cap16 = if gqa_ratio > 16 { 16 } else { gqa_ratio };
    let g_blk = if max_fit < cap16 { max_fit } else { cap16 };
    let group_bytes = match g_blk.checked_mul(per_head) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let raw_smem = match 128u32.checked_add(group_bytes) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let smem_bytes = match checked_align_up(raw_smem, 128) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    if smem_bytes > max_smem_bytes {
        Err(AttentionPlanError::SmemBudgetExceeded)
    } else {
        Ok((g_blk, smem_bytes))
    }
}

fn compute_scalar_scratch_smem(
    dqk_mult: u32,
    head_dim: u32,
    value_dim: u32,
    max_smem_bytes: u32,
) -> Result<u32, AttentionPlanError> {
    let dqk_bytes = match head_dim.checked_mul(dqk_mult) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let dv_bytes = match value_dim.checked_mul(4) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let s1 = match 128u32.checked_add(dqk_bytes) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let raw_smem = match s1.checked_add(dv_bytes) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let smem_bytes = match checked_align_up(raw_smem, 128) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    if smem_bytes > max_smem_bytes {
        Err(AttentionPlanError::SmemBudgetExceeded)
    } else {
        Ok(smem_bytes)
    }
}

fn decode_default_block_kv(page_size: u32, prefer_64: bool) -> u32 {
    if page_size > 0 {
        if page_size <= 64 {
            page_size
        } else if prefer_64 && page_size.is_multiple_of(64) {
            64
        } else if page_size.is_multiple_of(32) {
            32
        } else if page_size.is_multiple_of(16) {
            16
        } else if page_size.is_multiple_of(8) {
            8
        } else if page_size.is_multiple_of(4) {
            4
        } else if page_size.is_multiple_of(2) {
            2
        } else {
            1
        }
    } else if prefer_64 {
        64
    } else {
        32
    }
}

/// The splits of a decode kernel, and the shared memory of its blocks: `tile_bytes`, or for a merge the FP32 weight of
/// each split.
fn decode_splits(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    block_kv: u32,
    tile_bytes: u32,
) -> Result<(u32, u32), AttentionPlanError> {
    let found = if matches!(req.kind, AttentionScheduleKind::DecodeDirect) {
        Ok(1)
    } else {
        derive_decode_kv_splits(
            req.batch,
            req.num_kv_heads,
            req.seq_kv,
            block_kv,
            facts.multiprocessors,
            req.requested_splits,
        )
    };
    let splits = found?;
    // They lie along one axis of a launch.
    if splits > CUDA_MAX_GRID_YZ {
        return Err(AttentionPlanError::InvalidSplitCount);
    }
    // The kernels multiply the FP32 bytes of a row in all its splits in 32 bits.
    if (splits as u64 * 4).saturating_mul(req.value_dim as u64) > u32::MAX as u64 {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    let bytes = if matches!(req.kind, AttentionScheduleKind::DecodeMerge) {
        decode_merge_smem_bytes(splits)
    } else {
        Some(tile_bytes)
    };
    match bytes {
        Some(bytes) => {
            if bytes > facts.max_smem_bytes {
                return Err(AttentionPlanError::SmemBudgetExceeded);
            }
            Ok((splits, bytes))
        }
        None => Err(AttentionPlanError::SmemBudgetExceeded),
    }
}

fn plan_attention_decode(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    gqa_ratio: u32,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    check_decode_caps(req)?;
    let is_merge = matches!(req.kind, AttentionScheduleKind::DecodeMerge);
    // Tensor cores decode on the prefill forward (`plan_decode_forward`); this is the vector kernel's plan.
    let block_kv = if req.requested_block_kv > 0 { req.requested_block_kv } else { decode_default_block_kv(req.page_size, false) };
    let threads_per_block: u32 = 128;
    if threads_per_block > facts.max_threads_per_block {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    validate_paged_kv_alignment(req.page_size, block_kv)?;
    let (gqa_group_tile, tile_bytes) = if is_merge {
        (1, 0)
    } else {
        derive_decode_gqa_group_tile(gqa_ratio, req.head_dim, req.value_dim, facts.max_smem_bytes)?
    };
    let (kv_splits, smem_bytes) = decode_splits(req, facts, block_kv, tile_bytes)?;
    Ok(AttentionLaunchPlan {
        family: facts.family,
        block_q: req.seq_q,
        block_kv,
        head_dim: req.head_dim,
        value_dim: req.value_dim,
        gqa_ratio,
        gqa_packed_q: gqa_ratio > 1,
        gqa_group_tile,
        uses_tensor_core: false,
        stages: 1,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block,
        smem_bytes,
        tmem_columns: 0,
        kv_splits,
        page_size: req.page_size,
        swizzle: SwizzleMode::None,
    })
}

/// Whether a decode call (`DecodeDirect`, `DecodeSplitKv` or the `DecodeMerge` after one) runs on the prefill forward
/// over a cache (`plan_decode_forward`): where tensor cores take its type and heads (`tensor_cores_take_decode`) and a
/// tile of the forward fits the target (`decode_tile_fits`, of the keys asked for where `requested_block_kv` asks). The
/// vector kernels (`plan_attention_decode`), which take the keys asked for alike, take the rest: fp32, and heads whose
/// queries leave no tile of keys room beside them (MLA's on 99 KiB of shared memory).
pub fn decode_runs_on_forward(req: AttentionPlanRequest, facts: NvidiaTargetFacts, gqa_ratio: u32) -> bool {
    // Of the heads as wide as the forward's tiles (`tiled_request`), none where they tile on no tensor core.
    match tiled_request(req) {
        Ok(tiled) => {
            tensor_cores_take_decode(facts.family, tiled.dtype, tiled.head_dim, tiled.value_dim)
                && decode_tile_fits(tiled, facts, gqa_ratio)
        }
        Err(_) => false,
    }
}

/// Whether some tile of the forward a decode runs on fits the target: `pick_decode_key_tile`'s (of the keys asked for
/// where the call asks), of the rows and packed heads `plan_decode_forward` takes.
fn decode_tile_fits(req: AttentionPlanRequest, facts: NvidiaTargetFacts, gqa_ratio: u32) -> bool {
    let rows = decode_tile_rows(req, facts.family, gqa_ratio);
    let packed = decode_packed_heads(gqa_ratio, rows);
    match pick_decode_key_tile(decode_tile_request(req, rows, packed), req.page_size, facts) {
        Ok((_, _, _, _)) => true,
        Err(_) => false,
    }
}

/// The request of a decode's tile on the forward, `rows` rows packing `packed` query heads: a cache's queries sit at the
/// ends of their rows' keys, so that no window walks one tile (`output_over_scores`), and the tile's resources are those
/// of a walk over every key.
const fn decode_tile_request(req: AttentionPlanRequest, rows: u32, packed: u32) -> AttentionPlanRequest {
    AttentionPlanRequest {
        kind: AttentionScheduleKind::PrefillForward,
        seq_q: req.seq_q.saturating_mul(packed),
        mask: AttentionMask::Full,
        page_size: 0,
        requested_block_q: rows,
        requested_splits: 1,
        ..req
    }
}

/// Whether tensor cores of `family` take a decode's type and the forward's tiles its heads, MLA's 576 and 512 among them (a
/// part of the values a CTA, `value_parts`): 16-bit types, and fp32 as TF32 where `mma.sync` multiplies it (the family
/// `attention::products_family` gives).
pub fn tensor_cores_take_decode(family: NvidiaIsaFamily, dtype: MmaDType, head_dim: u32, value_dim: u32) -> bool {
    match dtype {
        MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32 => {
            match validate_prefill_tiles(family, false, dtype, 64, 16, head_dim, value_dim, false) {
                Ok(()) => true,
                Err(_) => false,
            }
        }
        _ => false,
    }
}

/// The shared memory of a merge of `splits` parts (`decode::plan_decode_merge_with_facts`): a weight a part, then the
/// carried values', in 16-byte units.
pub fn decode_merge_smem_bytes(splits: u32) -> Option<u32> {
    match splits.checked_add(1) {
        Some(weights) => match weights.checked_mul(4) {
            Some(bytes) => checked_align_up(bytes, 16),
            None => None,
        },
        None => None,
    }
}

/// Whether a Hopper forward's tile of `block_q` rows holds its part of the values (`value_part`) in its consumer
/// warpgroups' registers: one warpgroup's 64 rows any part, at 255 registers a thread beside the loader, and two
/// warpgroups' a part of at most 128 columns, at 232 each (an output of 256 columns spilled 552 bytes a thread there,
/// none at one warpgroup).
pub const fn hopper_rows_hold_values(block_q: u32, value_dim: u32) -> bool {
    block_q <= 64 || value_part(false, value_dim) <= 128
}

/// The rows of a forward tile that decodes `seq_q` queries of each of a group's `gqa_ratio` heads on `family`: one
/// warpgroup's, Blackwell's product of 128 and 64 elsewhere, or two warpgroups of Hopper where the packed queries need
/// them.
const fn decode_rows(family: NvidiaIsaFamily, gqa_ratio: u32, seq_q: u32, value_dim: u32) -> u32 {
    if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
            && hopper_rows_hold_values(128, value_dim)
            && gqa_ratio as u64 * seq_q as u64 > 64
    {
        128
    } else {
        64
    }
}

/// The rows of a decode's forward tile: those asked for (`requested_block_q`, which the tile picker takes or refuses), else
/// the family's for these heads (`decode_rows`).
const fn decode_tile_rows(req: AttentionPlanRequest, family: NvidiaIsaFamily, gqa_ratio: u32) -> u32 {
    if req.requested_block_q > 0 {
        req.requested_block_q
    } else {
        decode_rows(family, gqa_ratio, req.seq_q, req.value_dim)
    }
}

/// The query heads of a group (`gqa_ratio`) that a tile of `rows` rows, a power of two, packs: the most that divide both,
/// the largest power of two that divides the group up to `rows`.
pub const fn decode_packed_heads(gqa_ratio: u32, rows: u32) -> u32 {
    let mut packed = rows;
    while packed > 1 && !gqa_ratio.is_multiple_of(packed) {
        packed /= 2;
    }
    packed
}

/// Whether tiles of `block_kv` keys line up with pages of `page_size` keys (0: rows) so that a tensor map's box places a
/// page or a tile: the pages hold whole tiles, or tiles whole pages of at least 8 keys.
pub const fn decode_pages_line_up(page_size: u32, block_kv: u32) -> bool {
    page_size == 0
        || page_size.is_multiple_of(block_kv)
        || block_kv.is_multiple_of(page_size) && page_size.is_multiple_of(8)
}

/// The tile of a decode on the forward (`plan_decode_forward`), `tile_req` asking for its rows: the one asked
/// for; else, over pages of 8 keys or more, the largest that the pages line up with that the planner takes; else the
/// planner's own, whose keys gather a row at a time.
fn pick_decode_key_tile(
    tile_req: AttentionPlanRequest,
    page_size: u32,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32, PrefillResources), AttentionPlanError> {
    if tile_req.requested_block_kv > 0 {
        return pick_prefill(tile_req, facts, false);
    }
    // From 128 keys down to 16, until one is found.
    let mut found = Err(AttentionPlanError::InvalidPageAlignment);
    let mut block_kv = if page_size >= 8 && page_size.is_multiple_of(8) { 128 } else { 0 };
    while block_kv >= 16 {
        if decode_pages_line_up(page_size, block_kv) {
            found = pick_prefill(AttentionPlanRequest { requested_block_kv: block_kv, ..tile_req }, facts, false);
        }
        block_kv = match found {
            Ok(_) => 0,
            Err(_) => block_kv / 2,
        };
    }
    match found {
        Ok(tile) => Ok(tile),
        Err(_) => pick_prefill(tile_req, facts, false),
    }
}

/// The plan of a decode call (`DecodeDirect` or `DecodeSplitKv`) on the prefill forward over a cache
/// (`AttentionSurface::cache`, where `decode_runs_on_forward`): a tile packs a key head's query heads, `gqa_group_tile`
/// of them (`decode_packed_heads`), over `block_q / gqa_group_tile` queries, so that its keys stream once for all of
/// them; its tile of keys is `pick_decode_key_tile`'s; and a split call takes the parts of its keys that fill the
/// multiprocessors (`split_parts`) unless some are asked for. Its grid, `(query tiles * groups, B, Hkv * splits)` packed
/// and `(query tiles, B, Hq * splits)` otherwise, is within CUDA's. `seq_kv` is the keys a batch row's walk can reach;
/// documents come as the forward's spans, not ids.
fn plan_decode_forward(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    gqa_ratio: u32,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    let direct = matches!(req.kind, AttentionScheduleKind::DecodeDirect);
    let parts_of_direct = direct && req.requested_splits > 1;
    // A split call's sinks join at its merge, which folds them after the parts.
    let sinks_of_split = !direct && req.has_sinks;
    if req.has_doc_ids || parts_of_direct {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if sinks_of_split {
        return Err(AttentionPlanError::InvalidSplitCount);
    }
    let rows = decode_tile_rows(req, facts.family, gqa_ratio);
    let packed = decode_packed_heads(gqa_ratio, rows);
    let (stages, block_q, block_kv, res) = pick_decode_key_tile(decode_tile_request(req, rows, packed), req.page_size, facts)?;
    // The grid of one split: its tiles of queries (`block_q / packed` queries each, and groups of a key head's heads,
    // packed), batch rows and heads.
    let q_tiles = (req.seq_q as u64 * packed as u64 - 1) / block_q as u64 + 1;
    let groups = if packed > 1 { gqa_ratio / packed } else { 1 };
    let grid_x = q_tiles.saturating_mul(groups as u64);
    let heads = if packed > 1 { req.num_kv_heads } else { req.num_q_heads };
    if grid_x > CUDA_MAX_GRID_X as u64 || req.batch > CUDA_MAX_GRID_YZ || heads > CUDA_MAX_GRID_YZ {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    // Each part of the value head (`value_parts`) is a CTA of its own beside the heads of every split, unless the CTA
    // takes them all (`forward_part_ctas`).
    let parts = value_parts(false, req.value_dim);
    let kv_splits = if direct {
        1
    } else if req.requested_splits > 0 {
        req.requested_splits
    } else {
        let part_ctas = forward_part_ctas(facts.family, req.dtype, req.values_in_key, req.staged_key_bytes, block_q, block_kv, req.value_dim);
        let ctas = grid_x.saturating_mul(req.batch as u64).saturating_mul(heads as u64).saturating_mul(part_ctas as u64);
        let tiles = (req.seq_kv - 1) / block_kv + 1;
        split_parts(ctas, tiles, 1, PARTS_MERGED_AT_ONCE, facts.multiprocessors.saturating_mul(2))
    };
    if (heads as u64).saturating_mul(kv_splits as u64).saturating_mul(parts as u64) > CUDA_MAX_GRID_YZ as u64 {
        return Err(AttentionPlanError::InvalidSplitCount);
    }
    Ok(AttentionLaunchPlan {
        family: facts.family,
        block_q,
        block_kv,
        head_dim: req.head_dim,
        value_dim: req.value_dim,
        gqa_ratio,
        gqa_packed_q: packed > 1,
        gqa_group_tile: packed,
        uses_tensor_core: true,
        stages,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block: res.threads_per_block,
        smem_bytes: res.smem_bytes,
        tmem_columns: res.tmem_columns,
        kv_splits,
        page_size: req.page_size,
        swizzle: derive_gemm_swizzle(facts.family, req.dtype, req.head_dim),
    })
}

/// The merge of a split on the prefill forward (`plan_decode_forward`): of its `splits` parts alone, whatever tiles the
/// split took. It walks no keys (a tile of one), and its grid is the queries and the rows' heads.
fn plan_decode_merge(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    gqa_ratio: u32,
    splits: u32,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    if req.has_doc_ids {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if req.seq_q > CUDA_MAX_GRID_YZ || (req.batch as u64) * (req.num_q_heads as u64) > CUDA_MAX_GRID_X as u64 {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    // The kernel multiplies the FP32 bytes of a row in all its splits in 32 bits.
    if (splits as u64 * 4).saturating_mul(req.value_dim as u64) > u32::MAX as u64 {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    let smem_bytes = match decode_merge_smem_bytes(splits) {
        Some(bytes) => bytes,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    if smem_bytes > facts.max_smem_bytes {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    let threads_per_block: u32 = 128;
    if threads_per_block > facts.max_threads_per_block {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    Ok(AttentionLaunchPlan {
        family: facts.family,
        block_q: req.seq_q,
        block_kv: 1,
        head_dim: req.head_dim,
        value_dim: req.value_dim,
        gqa_ratio,
        gqa_packed_q: gqa_ratio > 1,
        gqa_group_tile: 1,
        uses_tensor_core: false,
        stages: 1,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block,
        smem_bytes,
        tmem_columns: 0,
        kv_splits: splits,
        page_size: req.page_size,
        swizzle: SwizzleMode::None,
    })
}

fn check_qsa_caps(req: AttentionPlanRequest) -> Result<(), AttentionPlanError> {
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::Tf32) {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    if req.page_size > 0 {
        return Err(AttentionPlanError::InvalidPageAlignment);
    }
    if req.requested_splits > 1 {
        return Err(AttentionPlanError::InvalidSplitCount);
    }
    // `overlapped_stages` decides how deep the ring is.
    if req.requested_stages > 0 {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if req.requested_block_q > 1 && req.requested_block_q != 64 && req.requested_block_q != 128 {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if req.requested_block_kv > 1
        && req.requested_block_kv != 16
        && req.requested_block_kv != 32
        && req.requested_block_kv != 64
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if req.seq_q > CUDA_MAX_GRID_X || req.batch > CUDA_MAX_GRID_YZ {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    Ok(())
}

fn qsa_tc_valid_block_q(is_blackwell_dc: bool, is_bwd: bool, block_q: u32) -> bool {
    match block_q {
        64 => true,
        128 => is_blackwell_dc && !is_bwd,
        _ => false,
    }
}

fn qsa_tc_valid_block_kv(family: NvidiaIsaFamily, is_bwd: bool, block_kv: u32) -> bool {
    match block_kv {
        64 => true,
        16 | 32 => {
            !is_bwd
                || !matches!(
                    family,
                    NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
                )
        }
        _ => false,
    }
}

fn qsa_tc_doc_bytes(has_doc_ids: bool, block_q: u32, block_kv: u32, stages: u32) -> Option<u32> {
    if !has_doc_ids {
        return Some(0);
    }
    // A ring of any depth: its stages' ids are counted in checked arithmetic.
    let ids = match block_kv.checked_mul(stages) {
        Some(keys) => block_q.checked_add(keys),
        None => None,
    };
    match ids {
        Some(ids) => match ids.checked_mul(4) {
            Some(bytes) => checked_align_up(bytes, 1024),
            None => None,
        },
        None => None,
    }
}

#[allow(clippy::question_mark)]
fn qsa_tc_smem_bytes(
    req: AttentionPlanRequest,
    is_blackwell_dc: bool,
    is_bwd: bool,
    block_q: u32,
    block_kv: u32,
    stages: u32,
) -> Option<u32> {
    let doc_bytes = match qsa_tc_doc_bytes(req.has_doc_ids, block_q, block_kv, stages) {
        Some(v) => v,
        None => return None,
    };
    let q_bytes = match checked_aligned_tile_bytes(req.dtype, block_q * req.head_dim) {
        Ok(v) => v,
        Err(_) => return None,
    };
    let kv_elems = match (block_kv * req.head_dim * 2).checked_mul(stages) {
        Some(v) => v,
        None => return None,
    };
    let kv_bytes = match checked_aligned_tile_bytes(req.dtype, kv_elems) {
        Ok(v) => v,
        Err(_) => return None,
    };
    if is_bwd {
        let p_ds_bytes = match checked_aligned_tile_bytes(req.dtype, block_q * block_kv * 2) {
            Ok(v) => v,
            Err(_) => return None,
        };
        let row_meta = match checked_align_up(block_q * 8, 1024) {
            Some(v) => v,
            None => return None,
        };
        let s1 = match 1024u32.checked_add(doc_bytes) {
            Some(v) => v,
            None => return None,
        };
        let s2 = match s1.checked_add(q_bytes) {
            Some(v) => v,
            None => return None,
        };
        let s3 = match s2.checked_add(q_bytes) {
            Some(v) => v,
            None => return None,
        };
        let s4 = match s3.checked_add(kv_bytes) {
            Some(v) => v,
            None => return None,
        };
        let s5 = match s4.checked_add(p_ds_bytes) {
            Some(v) => v,
            None => return None,
        };
        s5.checked_add(row_meta)
    } else {
        let p_bytes = if is_blackwell_dc {
            match checked_aligned_tile_bytes(req.dtype, block_q * block_kv) {
                Ok(v) => v,
                Err(_) => return None,
            }
        } else {
            0
        };
        let s1 = match 1024u32.checked_add(doc_bytes) {
            Some(v) => v,
            None => return None,
        };
        let s2 = match s1.checked_add(q_bytes) {
            Some(v) => v,
            None => return None,
        };
        let s3 = match s2.checked_add(kv_bytes) {
            Some(v) => v,
            None => return None,
        };
        s3.checked_add(p_bytes)
    }
}

fn qsa_requests_scalar(req: AttentionPlanRequest) -> bool {
    matches!(
        (req.requested_block_q, req.requested_block_kv),
        (1, _) | (_, 1)
    )
}

fn qsa_requests_explicit_tc(req: AttentionPlanRequest) -> bool {
    matches!(
        (req.requested_block_q, req.requested_block_kv),
        (64.., _) | (_, 16..)
    )
}

fn qsa_allows_auto_tc(req: AttentionPlanRequest) -> bool {
    matches!(
        (req.requested_block_q, req.requested_block_kv, req.seq_q),
        (0, 0, 16..)
    )
}

fn plan_attention_qsa_scalar(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    gqa_ratio: u32,
    is_bwd: bool,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    let dqk_mult = if is_bwd { 8u32 } else { 4u32 };
    let smem_bytes =
        compute_scalar_scratch_smem(dqk_mult, req.head_dim, req.value_dim, facts.max_smem_bytes)?;
    Ok(AttentionLaunchPlan {
        family: facts.family,
        block_q: 1,
        block_kv: 1,
        head_dim: req.head_dim,
        value_dim: req.value_dim,
        gqa_ratio,
        gqa_packed_q: false,
        gqa_group_tile: 1,
        uses_tensor_core: false,
        stages: 1,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block: 128,
        smem_bytes,
        tmem_columns: 0,
        kv_splits: 1,
        page_size: 0,
        swizzle: SwizzleMode::None,
    })
}

/// Computes exact SMEM and TMEM resources for tensor-core QSA forward / Q-stationary backward
/// (`head_dim == value_dim`, `Bf16`/`F16`, direct 4D `[B, S, H, D]` core-matrix staging with
/// CTA-level disjoint-doc interval skip, learned per-head sinks, and hoisted softcap).
#[allow(clippy::question_mark, clippy::manual_range_contains)]
fn try_qsa_tensor_core(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    block_q: u32,
    block_kv: u32,
    stages: u32,
) -> Option<(u32, u32)> {
    let is_blackwell_dc = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    if req.head_dim != req.value_dim
        || !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16)
        || req.head_dim < 16
        || !req.head_dim.is_multiple_of(16)
    {
        return None;
    }
    // A whole row of the output's or `dQ`'s accumulators is at most `wgmma`'s widest product, beside a tile of scores
    // (whose registers the backward's `dK` and `dV` take in columns as many); `tcgen05` holds them in its columns.
    if req.head_dim > 256 {
        return None;
    }
    if !qsa_tc_valid_block_q(is_blackwell_dc, is_bwd, block_q) {
        return None;
    }
    if !qsa_tc_valid_block_kv(facts.family, is_bwd, block_kv) {
        return None;
    }
    let smem_bytes = match qsa_tc_smem_bytes(req, is_blackwell_dc, is_bwd, block_q, block_kv, stages) {
        Some(v) => v,
        None => return None,
    };
    if smem_bytes > facts.max_smem_bytes {
        return None;
    }
    let tmem_columns = if is_blackwell_dc {
        let needed = if is_bwd {
            // Q-stationary: pin `dQ` in `[0, D)` and sequentially reuse `[D, D + max(bkv, D))`
            // for `S` -> `dP` -> `dV` -> `dK`.
            let scratch = if block_kv >= req.head_dim {
                block_kv
            } else {
                req.head_dim
            };
            req.head_dim + scratch
        } else {
            block_kv + req.head_dim
        };
        if needed > 512 {
            return None;
        }
        let cols = if needed <= 32 {
            32
        } else if needed <= 64 {
            64
        } else if needed <= 128 {
            128
        } else if needed <= 256 {
            256
        } else {
            512
        };
        if cols > facts.max_tmem_columns {
            return None;
        }
        cols
    } else {
        0
    };
    Some((smem_bytes, tmem_columns))
}

fn pick_qsa_tc_for_bq(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    bq: u32,
    stages: u32,
) -> Option<(u32, u32, u32, u32)> {
    if req.requested_block_kv > 0 {
        if let Some((sm, tm)) =
            try_qsa_tensor_core(req, facts, is_bwd, bq, req.requested_block_kv, stages)
        {
            return Some((bq, req.requested_block_kv, sm, tm));
        }
        return None;
    }
    if let Some((sm, tm)) = try_qsa_tensor_core(req, facts, is_bwd, bq, 64, stages) {
        return Some((bq, 64, sm, tm));
    }
    if let Some((sm, tm)) = try_qsa_tensor_core(req, facts, is_bwd, bq, 32, stages) {
        return Some((bq, 32, sm, tm));
    }
    if let Some((sm, tm)) = try_qsa_tensor_core(req, facts, is_bwd, bq, 16, stages) {
        return Some((bq, 16, sm, tm));
    }
    None
}

fn pick_qsa_tc_tile(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    stages: u32,
) -> Option<(u32, u32, u32, u32)> {
    if req.requested_block_q > 0 {
        return pick_qsa_tc_for_bq(req, facts, is_bwd, req.requested_block_q, stages);
    }
    let is_blackwell_dc = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    if !is_blackwell_dc || is_bwd || (req.seq_q < 128 && req.requested_block_kv == 0) {
        return pick_qsa_tc_for_bq(req, facts, is_bwd, 64, stages);
    }
    if let Some(found) = pick_qsa_tc_for_bq(req, facts, is_bwd, 128, stages) {
        return Some(found);
    }
    pick_qsa_tc_for_bq(req, facts, is_bwd, 64, stages)
}

/// The tensor-core tile of a QSA kernel, as `(stages, block_q, block_kv, smem, tmem)`: with one stage only
/// where no tile leaves room for the ring, and else as deep as its part's latencies take where that fits (`deepen_qsa`).
fn pick_qsa_tc(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
) -> Option<(u32, u32, u32, u32, u32)> {
    let full = overlapped_stages(facts.family, is_bwd);
    if let Some((bq, bkv, smem, tmem)) = pick_qsa_tc_tile(req, facts, is_bwd, full) {
        return Some(deepen_qsa(req, facts, is_bwd, full, bq, bkv, smem, tmem));
    }
    if full > 2
        && let Some((bq, bkv, smem, tmem)) = pick_qsa_tc_tile(req, facts, is_bwd, 2)
    {
        return Some(deepen_qsa(req, facts, is_bwd, 2, bq, bkv, smem, tmem));
    }
    if let Some((bq, bkv, smem, tmem)) = pick_qsa_tc_tile(req, facts, is_bwd, 1) {
        return Some((1, bq, bkv, smem, tmem));
    }
    None
}

/// The stages a QSA ring of tiles of `block_q` queries and `block_kv` keys takes on `facts`' part
/// (`legalize::ring_stages`): its step loads a tile of keys and of values, a head wide each, with their documents' ids, and
/// makes the forward's two products of them or the backward's five. 0, which deepens nothing, where the part has no timing
/// or a step outgrows its counts.
fn qsa_ring_stages(req: AttentionPlanRequest, facts: NvidiaTargetFacts, is_bwd: bool, block_q: u32, block_kv: u32) -> u64 {
    let Some(ring) = facts.ring else {
        return 0;
    };
    let (bytes, macs) = qsa_step_work(req, is_bwd, block_q, block_kv);
    // Its copies are `cp.async`: no deeper than their groups wait (`deepen_prefill`'s bounds), nor than its walk refills.
    let walk = walk_tiles(false, req.seq_q, req.seq_kv, block_q, block_kv);
    let refilled = at_most(walk.saturating_sub(1), CP_ASYNC_PENDING as u64 + 1);
    match ring.step(bytes, macs, req.dtype.element_bits(), 1) {
        Some(step) => at_most(ring_stages(step), refilled),
        None => 0,
    }
}

/// What a step of a QSA ring does, as `(bytes loaded, multiply-adds)` (`qsa_ring_stages`); a count past `u64` stays at its
/// largest, which no step of a ring takes (`RingTiming::step`).
const fn qsa_step_work(req: AttentionPlanRequest, is_bwd: bool, block_q: u32, block_kv: u32) -> (u64, u64) {
    let tile = (block_kv as u64).saturating_mul(req.head_dim as u64);
    let ids = (block_kv as u64).saturating_mul(qsa_id_bits(req.has_doc_ids));
    let bits = tile.saturating_mul(2).saturating_mul(req.dtype.element_bits() as u64).saturating_add(ids);
    (div_ceil_u64(bits, 8), (block_q as u64).saturating_mul(tile).saturating_mul(qsa_products(is_bwd)))
}

/// The bits of a key's document id a QSA stage holds beside its keys.
const fn qsa_id_bits(has_doc_ids: bool) -> u64 {
    if has_doc_ids { 32 } else { 0 }
}

/// The products a QSA step makes of its tiles: the forward's scores and values, the backward's five.
const fn qsa_products(is_bwd: bool) -> u64 {
    if is_bwd { 5 } else { 2 }
}

/// The QSA tile found with `stages` stages, with one more at a time while its ring takes more (`qsa_ring_stages`) and they
/// fit: `deepen_prefill`'s, of a QSA kernel.
#[allow(clippy::too_many_arguments)]
fn deepen_qsa(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    stages: u32,
    block_q: u32,
    block_kv: u32,
    smem: u32,
    tmem: u32,
) -> (u32, u32, u32, u32, u32) {
    let want = qsa_ring_stages(req, facts, is_bwd, block_q, block_kv);
    let mut stages = stages;
    let mut smem = smem;
    let mut tmem = tmem;
    let mut fits = true;
    while fits && (stages as u64) < want {
        match stages.checked_add(1) {
            None => fits = false,
            Some(next) => match try_qsa_tensor_core(req, facts, is_bwd, block_q, block_kv, next) {
                Some((deeper_smem, deeper_tmem)) => {
                    stages = next;
                    smem = deeper_smem;
                    tmem = deeper_tmem;
                }
                None => fits = false,
            },
        }
    }
    (stages, block_q, block_kv, smem, tmem)
}

fn plan_attention_qsa(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    gqa_ratio: u32,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    check_qsa_caps(req)?;
    let threads_per_block: u32 = 128;
    if threads_per_block > facts.max_threads_per_block {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    let is_bwd = matches!(req.kind, AttentionScheduleKind::QsaBackward);
    let force_scalar = qsa_requests_scalar(req);
    let explicit_tc = qsa_requests_explicit_tc(req);
    if force_scalar {
        if explicit_tc {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        return plan_attention_qsa_scalar(req, facts, gqa_ratio, is_bwd);
    }
    if explicit_tc {
        let Some((stages, bq, bkv, smem_bytes, tmem_columns)) = pick_qsa_tc(req, facts, is_bwd) else {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        };
        return Ok(AttentionLaunchPlan {
            family: facts.family,
            block_q: bq,
            block_kv: bkv,
            head_dim: req.head_dim,
            value_dim: req.value_dim,
            gqa_ratio,
            gqa_packed_q: false,
            gqa_group_tile: 1,
            uses_tensor_core: true,
            stages,
            cluster_ctas: 1,
            uses_cta_group_2: false,
            threads_per_block,
            smem_bytes,
            tmem_columns,
            kv_splits: 1,
            page_size: 0,
            swizzle: SwizzleMode::None,
        });
    }
    if !qsa_allows_auto_tc(req) {
        return plan_attention_qsa_scalar(req, facts, gqa_ratio, is_bwd);
    }
    if let Some((stages, bq, bkv, smem_bytes, tmem_columns)) = pick_qsa_tc(req, facts, is_bwd) {
        return Ok(AttentionLaunchPlan {
            family: facts.family,
            block_q: bq,
            block_kv: bkv,
            head_dim: req.head_dim,
            value_dim: req.value_dim,
            gqa_ratio,
            gqa_packed_q: false,
            gqa_group_tile: 1,
            uses_tensor_core: true,
            stages,
            cluster_ctas: 1,
            uses_cta_group_2: false,
            threads_per_block,
            smem_bytes,
            tmem_columns,
            kv_splits: 1,
            page_size: 0,
            swizzle: SwizzleMode::None,
        });
    }
    plan_attention_qsa_scalar(req, facts, gqa_ratio, is_bwd)
}

/// The resources of a delta call from the output (`BackwardMakes::delta_of_output`): a CTA of 128 threads a tile of
/// `block_q` queries, `D` from the backward's own `dP` product over the tile's `dO` and the rows of `O` in `V`'s place
/// (`bwd::build_attention_delta_kernel`), `min(block_kv, block_q)` of them: the header and the two tiles, each aligned
/// to 1024 bytes; on Blackwell, `dP`'s columns of tensor memory.
pub fn output_delta_resources(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    block_q: u32,
    block_kv: u32,
    value_dim: u32,
    split_grads: bool,
) -> Result<PrefillResources, AttentionPlanError> {
    let rows = if block_kv < block_q { block_kv } else { block_q };
    let do_elems = match block_q.checked_mul(value_dim) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let do_bytes = delta_grad_bytes(family, dtype, split_grads, do_elems)?;
    let o_elems = match rows.checked_mul(value_dim) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let o_bytes = checked_aligned_tile_bytes(dtype, o_elems)?;
    let tiles = match do_bytes.checked_add(o_bytes) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let smem_bytes = match tiles.checked_add(1024) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let tmem_columns = if !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        0
    } else if rows <= 32 {
        32
    } else if rows <= 64 {
        64
    } else if rows <= 128 {
        128
    } else if rows <= 256 {
        256
    } else {
        512
    };
    Ok(PrefillResources { smem_bytes, tmem_columns, threads_per_block: 128, pv_k: rows })
}

fn checked_aligned_tile_bytes(dtype: MmaDType, elems: u32) -> Result<u32, AttentionPlanError> {
    let raw = match dtype.checked_tile_bytes(elems) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    match checked_align_up(raw, 1024) {
        Some(v) => Ok(v),
        None => Err(AttentionPlanError::SmemBudgetExceeded),
    }
}

pub(crate) fn prefill_pv_k(
    is_blackwell_dc: bool,
    is_bwd: bool,
    dtype: MmaDType,
    block_kv: u32,
) -> Result<u32, AttentionPlanError> {
    if is_blackwell_dc && !is_bwd {
        match checked_align_up(block_kv, dtype.tcgen05_k()) {
            Some(v) => Ok(v),
            None => Err(AttentionPlanError::SmemBudgetExceeded),
        }
    } else {
        Ok(block_kv)
    }
}

/// The parts a forward's value head splits into, each a CTA's that multiplies the whole scores by its own columns: the
/// fewest whose columns a product's `N` holds, 256 on every family's tensor cores (and 128 registers a thread of an
/// `mma.sync` output). A backward takes its value head whole.
pub const fn value_parts(is_bwd: bool, value_dim: u32) -> u32 {
    if is_bwd || value_dim <= 256 {
        1
    } else if value_dim.is_multiple_of(256) {
        value_dim / 256
    } else {
        value_dim / 256 + 1
    }
}

/// The columns of each part of a forward's value head (`value_parts`): the whole head where one part holds it, else the
/// parts' even share rounded up to whole 16 columns, the last part's first column moved back so that it ends with the
/// head (`AttentionCodegenSpec::value_part_start`): at most 256 either way.
pub const fn value_part(is_bwd: bool, value_dim: u32) -> u32 {
    let parts = value_parts(is_bwd, value_dim);
    if parts == 1 {
        return value_dim;
    }
    let share = if value_dim.is_multiple_of(parts) { value_dim / parts } else { value_dim / parts + 1 };
    if share.is_multiple_of(16) { share } else { (share / 16 + 1) * 16 }
}

/// The `N` of a forward's `P · V` over a part of `part` value columns (`value_part`), of a `pair` of CTAs or of one: a
/// pair's CTAs each hold half of `V`'s columns (`cta_group::2` splits `B` along `N` between them), each half whole
/// 32-byte swizzle atoms, the narrowest MN-major rows `tcgen05` reads past 16 bytes, so 64 bytes of columns at a time;
/// the columns past the part's load as zeros (past the tensor) or as the keys' (values in the keys), and go to no store.
/// `None` past `u32`.
pub const fn pair_value_cols(dtype: MmaDType, part: u32, pair: bool) -> Option<u32> {
    if !pair {
        return Some(part);
    }
    checked_align_up(part, 512 / dtype.element_bits())
}

/// Whether a forward reads its values from the tile of its keys, whose leading columns they are (`values_in_key`): the
/// CTA's tile holds every key (`cta_div` 1) with no rows past them that the products read (`pv_k` the tile's keys), no
/// cache of codes converts the values by scales of their own (`staged_key_bytes` 0), and each part of the values
/// (`value_part`) starts on a 128-byte atom of the keys' layout: a part's row (`part_bytes`) and the value head's
/// (`value_bytes`, which the last part ends with) whole atoms.
#[allow(clippy::too_many_arguments)]
pub const fn values_share_keys(
    is_bwd: bool,
    values_in_key: bool,
    staged_key_bytes: u32,
    cta_div: u32,
    block_kv: u32,
    pv_k: u32,
    part_bytes: u32,
    value_bytes: u32,
) -> bool {
    !is_bwd
        && values_in_key
        && staged_key_bytes == 0
        && cta_div == 1
        && pv_k == block_kv
        && part_bytes.is_multiple_of(128)
        && value_bytes.is_multiple_of(128)
}

/// Whether a Hopper forward of `stages` stages takes its values on a ring of their own beside its keys': where they have
/// a tile of their own (`local_dv` columns, none where it reads them from the keys' tile) that no cache of codes converts
/// with the keys (`staged_key_bytes` 0), and two stages. A stage's keys are then free once scored and its values once
/// multiplied, so that a tile's scores multiply while the tile before multiplies its values (FlashAttention 3's overlap
/// within a warpgroup) with two stages; from three on, a stage of keys and values together overlaps them already, and
/// barriers of the values' own only add waits (emulated H100, heads of 128 in tiles of 128 by 64 at three stages:
/// 52.9k cycles without them, 60.0k with).
pub const fn hopper_values_ring(family: NvidiaIsaFamily, local_dv: u32, staged_key_bytes: u32, stages: u32) -> bool {
    match family {
        NvidiaIsaFamily::HopperWgmmaTma => local_dv > 0 && staged_key_bytes == 0 && stages == 2,
        _ => false,
    }
}

/// The bytes of a prefill forward's barriers for each of its `stages` stages: the keys' full and empty ones, and the
/// values' where they have a ring of their own (`hopper_values_ring`).
pub const fn ring_barrier_bytes(family: NvidiaIsaFamily, local_dv: u32, staged_key_bytes: u32, stages: u32) -> u32 {
    if hopper_values_ring(family, local_dv, staged_key_bytes, stages) { 32 } else { 16 }
}

/// The words of each thread's fragment of a Hopper forward's probabilities, `P`: `wgmma`'s A operand, four for each step of
/// `wgmma_k` keys (and one step where the tile has fewer keys).
pub const fn hopper_probability_words(dtype: MmaDType, block_kv: u32) -> u32 {
    let steps = block_kv / dtype.wgmma_k();
    if steps == 0 { 4 } else { steps * 4 }
}

/// The consumer warpgroups of a Hopper forward whose CTA multiplies by every part of its value head (`value_parts`), so
/// that no part's CTA scores its queries again: for each 64 rows of queries, one that scores them and multiplies by the
/// first part, handing their probabilities to one for each other part through shared memory (`probability_slot_bytes`).
/// Where the parts read their values from the keys' tile (`shares`, `values_share_keys`), the CTA's threads are within a
/// CTA's 1024 (eight warpgroups with the loader's), and each consumer's registers beside the loader's
/// (`hopper_setmaxnreg_budgets`) hold the first part's output, the scores and their probabilities as the kernel lays
/// them out; `None` where the CTA takes one part, the others CTAs of their own.
pub const fn hopper_value_warpgroups(
    hopper_forward: bool,
    shares: bool,
    dtype: MmaDType,
    block_q: u32,
    block_kv: u32,
    value_dim: u32,
) -> Option<u32> {
    let parts = value_parts(false, value_dim);
    let rows = block_q / 64;
    if !hopper_forward || !shares || parts == 1 || rows == 0 || !block_q.is_multiple_of(64) || parts > 7 || rows > 7 / parts {
        return None;
    }
    let warpgroups = rows * parts;
    let (_, registers) = hopper_setmaxnreg_budgets(1 + warpgroups, 1);
    // A thread's fragments: of the output's part, two columns a register; of the scores, four registers each 8 keys.
    let half_part = value_part(false, value_dim) / 2;
    let outputs = if half_part < 4 { 4 } else { half_part };
    let tile_groups = block_kv / 8;
    let score_groups = if tile_groups < 2 { 2 } else { tile_groups };
    let words = hopper_probability_words(dtype, block_kv);
    if outputs > registers {
        return None;
    }
    let free = registers - outputs;
    if score_groups > free / 4 {
        return None;
    }
    if words > free - score_groups * 4 {
        return None;
    }
    Some(warpgroups)
}

/// The shared memory where the warpgroup that scores 64 rows of a Hopper forward's queries hands them to those of the
/// other parts of its values (`hopper_value_warpgroups`): each thread's fragment of the probabilities, `P`
/// (`hopper_probability_words`), and two fp32 words of its rows (their rescale, then their totals), for each of the 128,
/// and the slot's two barriers.
pub const fn probability_slot_bytes(dtype: MmaDType, block_kv: u32) -> Option<u32> {
    match hopper_probability_words(dtype, block_kv).checked_mul(512) {
        Some(fragments) => fragments.checked_add(1024 + 16),
        None => None,
    }
}

/// The CTAs of a one-CTA forward's grid for each tile of a head's queries: one for each part of its value head
/// (`value_parts`), but one for all of them where a Hopper CTA takes every part (`hopper_value_warpgroups`).
pub const fn forward_part_ctas(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    values_in_key: bool,
    staged_key_bytes: u32,
    block_q: u32,
    block_kv: u32,
    value_dim: u32,
) -> u32 {
    let parts = value_parts(false, value_dim);
    let hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let shares = match (dtype.checked_tile_bytes(value_part(false, value_dim)), dtype.checked_tile_bytes(value_dim)) {
        (Some(part_bytes), Some(value_bytes)) => {
            values_share_keys(false, values_in_key, staged_key_bytes, 1, block_kv, block_kv, part_bytes, value_bytes)
        }
        _ => false,
    };
    match hopper_value_warpgroups(hopper, shares, dtype, block_q, block_kv, value_dim) {
        Some(_) => 1,
        None => parts,
    }
}

/// The shared memory of a prefill CTA whose ring takes `ring_bytes`, beside which a Hopper forward that takes every part
/// of its values (`value_warpgroups`, `hopper_value_warpgroups`) has a slot of probabilities for each 64 of its `local_q`
/// rows (`probability_slot_bytes`).
const fn with_probability_slots(
    ring_bytes: u32,
    value_warpgroups: Option<u32>,
    dtype: MmaDType,
    local_q: u32,
    block_kv: u32,
) -> Result<u32, AttentionPlanError> {
    let slot = match value_warpgroups {
        Some(_) => probability_slot_bytes(dtype, block_kv),
        None => return Ok(ring_bytes),
    };
    let slots = match slot {
        Some(slot) => (local_q / 64).checked_mul(slot),
        None => None,
    };
    match slots {
        Some(slots) => match ring_bytes.checked_add(slots) {
            Some(bytes) => Ok(bytes),
            None => Err(AttentionPlanError::SmemBudgetExceeded),
        },
        None => Err(AttentionPlanError::SmemBudgetExceeded),
    }
}

/// Softmax warpgroups of a Blackwell forward: one for each 128 rows of queries a CTA holds (at most 256), all sharing its
/// ring of keys and values.
pub const fn blackwell_prefill_consumers(local_q: u32) -> u32 {
    if local_q > 128 { 2 } else { 1 }
}

/// Tiles of keys whose scores each softmax warpgroup of a Blackwell forward holds in tensor memory at once: two where they
/// fit beside its output, so that the next tile's scores multiply while the softmax of this one runs, and the ring has a
/// stage beyond both to keep two loads on their way; one otherwise.
pub const fn blackwell_prefill_lookahead(
    consumers: u32,
    block_kv: u32,
    head_dim: u32,
    stages: u32,
    max_tmem_columns: u32,
) -> u32 {
    if stages < 3 {
        return 1;
    }
    let two = match block_kv.checked_mul(2) {
        Some(v) => v,
        None => return 1,
    };
    let each = match two.checked_add(head_dim) {
        Some(v) => v,
        None => return 1,
    };
    let need = match each.checked_mul(consumers) {
        Some(v) => v,
        None => return 1,
    };
    if need <= max_tmem_columns { 2 } else { 1 }
}

/// Whether every CTA of a prefill forward walks a single tile of keys: a window of one key, with blocks of queries that
/// start on multiples of `block_q` and so lie within one tile of `block_kv` keys wherever they start.
pub const fn walks_one_key_tile(is_bwd: bool, mask: AttentionMask, block_q: u32, block_kv: u32) -> bool {
    let window_size = match mask {
        AttentionMask::SlidingWindow { window_size } => window_size,
        AttentionMask::Full | AttentionMask::Causal => 0,
    };
    !is_bwd && window_size == 1 && block_kv.is_multiple_of(block_q)
}

/// Backward: whether a CTA holds a third tile of probabilities beside `P` and `dS`: on Blackwell, where the bias's gradient
/// reads probabilities other than `dV`'s (`keeps`) and `P` holds those of the `dV` that the CTA makes. A tile of keys that
/// two CTAs share leaves `dV` to the other, whose `P` is its own.
pub const fn owns_probability_tile(
    family: NvidiaIsaFamily,
    block_kv: u32,
    head_dim: u32,
    value_dim: u32,
    key_grads: bool,
    keeps: bool,
) -> bool {
    let blackwell = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    keeps && key_grads && blackwell && !splits_key_tile(block_kv, head_dim, value_dim, key_grads)
}

/// Blackwell backward: whether each tile of keys takes two CTAs, where the gradients of its keys and values and its
/// scratch (`max(block_kv, head_dim)` columns) pass the 512 columns of tensor memory.
pub const fn splits_key_tile(block_kv: u32, head_dim: u32, value_dim: u32, key_grads: bool) -> bool {
    let tail = if block_kv >= head_dim { block_kv } else { head_dim };
    key_grads && head_dim as u64 + value_dim as u64 + tail as u64 > 512
}

/// The tensor-memory columns of a Blackwell backward CTA, and whether each tile of keys takes two CTAs. A CTA holds `dK`
/// (`head_dim` columns), `dV` (`value_dim`) and a tail that holds in turn the scores and `dP` (`block_kv` each) and `dQ`
/// (`head_dim`); one of the queries' gradient alone (`key_grads` false) holds the tail, and a delta call's (no gradient)
/// the probabilities, exact over the scores, beside `dP`. Where its 512 columns hold not all three, one CTA of a tile
/// accumulates `dV` from the probabilities alone and the other `dK` and `dQ`, either's gradient at the start and the tail
/// past the wider.
pub const fn backward_columns(
    block_kv: u32,
    head_dim: u32,
    value_dim: u32,
    key_grads: bool,
    query_grads: bool,
    adds_query_grads: bool,
) -> Option<(u32, bool)> {
    let tail = if block_kv >= head_dim { block_kv } else { head_dim };
    if !key_grads {
        if query_grads {
            return Some((tail, false));
        }
        return match block_kv.checked_mul(2) {
            Some(v) => Some((v, false)),
            None => None,
        };
    }
    // The scores and `dP` take the tail in turn with `dQ` where the walk adds into it (`adds_query_grads`), else alone.
    let held = if adds_query_grads { tail } else { block_kv };
    if !splits_key_tile(block_kv, head_dim, value_dim, key_grads) {
        // At most 512 columns, so no sum overflows.
        return Some((head_dim + value_dim + held, false));
    }
    let wider = if head_dim >= value_dim { head_dim } else { value_dim };
    match wider.checked_add(held) {
        Some(v) => Some((v, true)),
        None => None,
    }
}

/// Tensor-memory columns of a Blackwell backward's walk of the keys (`AttentionDirection::BackwardDq`): `dQ`'s `head_dim`
/// columns, which hold it across the walk, then the scores' `block_kv` and `dP`'s beside them.
pub const fn walk_columns(block_kv: u32, head_dim: u32) -> Option<u32> {
    match block_kv.checked_mul(2) {
        Some(two) => head_dim.checked_add(two),
        None => None,
    }
}

/// Tensor-memory columns of a prefill CTA (`p_cols` those `P` packs into): backward, `backward_columns`, and a walk of the
/// keys' `walk_columns` beside them (`walks_keys`); forward, each
/// softmax warpgroup's scores and output (`value_dim` wide). Where a CTA walks one tile of keys, a warpgroup's output lies
/// over its scores past `P`, which nothing reads once `P` is written.
#[allow(clippy::too_many_arguments)] fn derive_prefill_tmem(
    family: NvidiaIsaFamily,
    is_bwd: bool,
    walks_keys: bool,
    one_tile: bool,
    local_q: u32,
    block_kv: u32,
    head_dim: u32,
    value_dim: u32,
    key_grads: bool,
    query_grads: bool,
    adds_query_grads: bool,
    p_cols: u32,
    stages: u32,
    max_tmem_columns: u32,
) -> Result<u32, AttentionPlanError> {
    if !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        return Ok(0);
    }
    let needed = if is_bwd {
        let columns = match backward_columns(block_kv, head_dim, value_dim, key_grads, query_grads, adds_query_grads) {
            Some((columns, _)) => columns,
            None => return Err(AttentionPlanError::TmemBudgetExceeded),
        };
        // A walk of the keys holds `dQ` across it beside the scores and `dP` (`walk_columns`).
        let walk = match walk_columns(block_kv, head_dim) {
            Some(v) => v,
            None => return Err(AttentionPlanError::TmemBudgetExceeded),
        };
        let floor = if walks_keys { walk } else { 0 };
        if floor > columns { floor } else { columns }
    } else if one_tile {
        let consumers = blackwell_prefill_consumers(local_q);
        let past_p = match p_cols.checked_add(value_dim) {
            Some(v) => v,
            None => return Err(AttentionPlanError::TmemBudgetExceeded),
        };
        let each = if block_kv >= past_p { block_kv } else { past_p };
        match each.checked_mul(consumers) {
            Some(v) => v,
            None => return Err(AttentionPlanError::TmemBudgetExceeded),
        }
    } else {
        // Each softmax warpgroup holds the scores of `lookahead` tiles (`P` over them) and its output.
        let consumers = blackwell_prefill_consumers(local_q);
        let lookahead = blackwell_prefill_lookahead(consumers, block_kv, value_dim, stages, 512);
        let scores = match block_kv.checked_mul(lookahead) {
            Some(v) => v,
            None => return Err(AttentionPlanError::TmemBudgetExceeded),
        };
        let each = match scores.checked_add(value_dim) {
            Some(v) => v,
            None => return Err(AttentionPlanError::TmemBudgetExceeded),
        };
        match each.checked_mul(consumers) {
            Some(v) => v,
            None => return Err(AttentionPlanError::TmemBudgetExceeded),
        }
    };
    if needed > 512 {
        return Err(AttentionPlanError::TmemBudgetExceeded);
    }
    let cols = if needed <= 32 {
        32
    } else if needed <= 64 {
        64
    } else if needed <= 128 {
        128
    } else if needed <= 256 {
        256
    } else {
        512
    };
    if cols > max_tmem_columns {
        Err(AttentionPlanError::TmemBudgetExceeded)
    } else {
        Ok(cols)
    }
}

/// Whether a Blackwell CTA holds `rows` rows of queries: a warpgroup holds 64 or 128 of them, a pair of CTAs 128 each, and
/// a forward CTA of its own has one or two warpgroups of 128 share keys and values.
const fn blackwell_rows_hold(rows: u32, is_bwd: bool, uses_cta_group_2: bool) -> bool {
    if rows == 128 {
        true
    } else if uses_cta_group_2 {
        false
    } else if rows == 64 {
        true
    } else {
        rows == 256 && !is_bwd
    }
}

/// Whether a backward's heads in `dtype` are wider than its warps' gradients take whole, which column groups then take
/// (`derive_prefill_resources`, `warpgroups_hold`): past 128 columns, or 32 of TF32, whose products take twice the steps
/// of `K` (8 columns a step) and so twice the operand loads beside the same accumulators (heads 128 wide spill, and TF32
/// heads 64 wide in 64 rows: 255 registers and a stack under ptxas for sm_100a).
pub const fn wide_heads(dtype: MmaDType, head_dim: u32, value_dim: u32) -> bool {
    let widest = match dtype {
        MmaDType::Tf32 => 32,
        _ => 128,
    };
    head_dim > widest || value_dim > widest
}

/// Whether warpgroups hold `rows` of queries: 64 each, and a Hopper forward has one or two that share keys and values;
/// a backward with `mma.sync` also holds 32, its warps in two column groups, or four where its heads are wide
/// (`wide_heads`, `derive_prefill_resources`), and only 32 there: 64 rows' accumulators of such heads, two column groups' half
/// of the tile's gradients a thread, leave its surfaces too few of a thread's 255 registers. Hopper's warpgroups, whose
/// products take 64 rows, split wide heads across two consumer warpgroups (`hopper_bwd_consumers`) under `setmaxnreg`.
const fn warpgroups_hold(is_hopper: bool, is_bwd: bool, wide: bool, rows: u32) -> bool {
    if rows == 64 {
        is_hopper || !(is_bwd && wide)
    } else if rows == 128 {
        is_hopper && !is_bwd
    } else {
        rows == 32 && is_bwd && !is_hopper
    }
}

/// Whether the tensor cores of a family other than Blackwell's take attention's operands of `dtype`: 16-bit types, and
/// TF32 with `mma.sync` (`m16n8k8`), but not with `wgmma`, which transposes only 16-bit operands, where Hopper's `P · V`
/// reads the values MN-major.
const fn warp_mma_takes(is_hopper: bool, dtype: MmaDType) -> bool {
    match dtype {
        MmaDType::Bf16 | MmaDType::F16 => true,
        MmaDType::Tf32 => !is_hopper,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 | MmaDType::NvFp4 | MmaDType::MxFp4 => false,
    }
}

/// Consumer warpgroups of a Hopper backward CTA (`1` or `2`), beside its dedicated TMA producer warpgroup:
/// two for wide heads (splitting head columns in half so `D=256` runs in a single pass under `setmaxnreg 232`) or
/// for `block_kv == 128` query-walks (splitting keys 64 per warpgroup with zero cross-WG sync), and one otherwise.
pub const fn hopper_bwd_consumers(walks_keys: bool, wide: bool, block_kv: u32) -> u32 {
    if wide || (!walks_keys && block_kv == 128) { 2 } else { 1 }
}

/// Whether a non-Blackwell backward key tile `block_kv` is legal for `local_q` query rows:
/// Hopper supports `64` (1 WG, or 2 col-split WGs for wide heads) and `128` (2 KV-split WGs when `!wide`);
/// `mma.sync` stays square (`block_kv == local_q`).
const fn backward_kv_ok(is_hopper: bool, wide: bool, local_q: u32, block_kv: u32) -> bool {
    if is_hopper {
        if block_kv == 64 {
            true
        } else if block_kv == 128 {
            !wide
        } else {
            false
        }
    } else {
        block_kv == local_q
    }
}

/// Validates tensor-core FlashAttention prefill tile shapes and dtype legality for `family`.
/// Shared by both the certifying planner (`plan.rs`) and `AttentionCodegenSpec::to_isa_request`.
#[allow(clippy::too_many_arguments)] pub fn validate_prefill_tiles(
    family: NvidiaIsaFamily,
    is_bwd: bool,
    dtype: MmaDType,
    local_q: u32,
    block_kv: u32,
    head_dim: u32,
    value_dim: u32,
    uses_cta_group_2: bool,
) -> Result<(), AttentionPlanError> {
    let is_blackwell_dc = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    if is_blackwell_dc {
        // `kind::tf32` reads MN-major operands, as `P · V` the values, only swizzled 128 bytes in atoms of 32, which no stage
        // here takes: TF32 multiplies on `mma.sync` (`attention::products_family`).
        if dtype.is_block_scaled_fp4() || matches!(dtype, MmaDType::Tf32) {
            return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
        }
        if !blackwell_rows_hold(local_q, is_bwd, uses_cta_group_2) {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        let tc_k = dtype.tcgen05_k();
        // A forward's query and key heads are the `K` of its scores, as wide as shared memory holds their tiles; a
        // backward's at most 256, its value head the `K` of `dO · V^T` too.
        if is_bwd {
            if block_kv != 64 && block_kv != 128 || head_dim > 256 || !value_dim.is_multiple_of(tc_k) {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
        } else {
            if block_kv < 16 || !block_kv.is_multiple_of(16) {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
            if block_kv > 256 {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
        }
        if head_dim < 16 || !head_dim.is_multiple_of(16) || !head_dim.is_multiple_of(tc_k) {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        // A part of the value head (`value_part`, the whole backward) is the `N` of `P · V`.
        if value_dim < 16 || !value_dim.is_multiple_of(16) {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        if value_part(is_bwd, value_dim) > 256 {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        Ok(())
    } else {
        if !warp_mma_takes(is_hopper, dtype) {
            return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
        }
        let wide = wide_heads(dtype, head_dim, value_dim);
        if uses_cta_group_2 || !warpgroups_hold(is_hopper, is_bwd, wide, local_q) {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        let max_kv = if is_hopper { 256 } else { 128 };
        if is_bwd {
            if !backward_kv_ok(is_hopper, wide, local_q, block_kv) || head_dim > 256 {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
        } else {
            if block_kv < 16 || !block_kv.is_multiple_of(16) {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
            if block_kv > max_kv {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
        }
        if head_dim < 16 || !head_dim.is_multiple_of(16) {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        // A part of the value head (`value_part`, the whole backward) is the `N` of `P · V`.
        if value_dim < 16 || !value_dim.is_multiple_of(16) {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        if value_part(is_bwd, value_dim) > 256 {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        Ok(())
    }
}

/// The sets of key and value tiles a forward keeps: one a stage, but one for all where the threads that multiply a stage
/// take a cache of codes (`staged` bytes a key) into the tiles right before (`mma.sync`), which then serve every stage;
/// a loader of its own (Hopper's, Blackwell's) takes one stage's while the products read another's.
pub(crate) fn key_tile_sets(family: NvidiaIsaFamily, stages: u32, staged: u32) -> u32 {
    let converts_in_step = match family {
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => true,
        NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem => false,
    };
    if converts_in_step && staged > 0 { 1 } else { stages }
}

/// The staging areas of a cache of codes (`staged` bytes a key) a forward keeps: a stage each where the threads that
/// multiply a stage take it into the tiles (`mma.sync`, `key_tile_sets`); two for a loader of its own (Hopper's,
/// Blackwell's), whose stages alternate between them (`codes::CodeStage::emit_area`).
pub(crate) fn code_areas(family: NvidiaIsaFamily, stages: u32) -> u32 {
    match family {
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => stages,
        NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem => 2,
    }
}

fn compute_prefill_smem_for_cfg(
    cfg: PrefillTileConfig,
    local_q: u32,
    local_kv: u32,
    local_dv: u32,
    pv_k: u32,
) -> Result<u32, AttentionPlanError> {
    let q_elems = match local_q.checked_mul(cfg.head_dim) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let q_bytes = checked_aligned_tile_bytes(cfg.dtype, q_elems)?;
    if cfg.is_bwd {
        let k_elems = match cfg.block_kv.checked_mul(cfg.head_dim) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let k_aligned = checked_aligned_tile_bytes(cfg.dtype, k_elems)?;
        let v_elems = match cfg.block_kv.checked_mul(cfg.value_dim) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let v_aligned = checked_aligned_tile_bytes(cfg.dtype, v_elems)?;
        let p_elems = match local_q.checked_mul(pv_k) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let p_bytes = checked_aligned_tile_bytes(cfg.dtype, p_elems)?;
        let kv2 = match k_aligned.checked_add(v_aligned) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // Each stage holds a query tile and its output gradient, a value head wide.
        let do_elems = match local_q.checked_mul(cfg.value_dim) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let do_bytes = checked_aligned_tile_bytes(grad_dtype(cfg.dtype, cfg.split_grads), do_elems)?;
        let q_stage = match q_bytes.checked_add(do_bytes) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // The tiles the CTA holds, and those each stage of its ring holds: the keys and values, and a query tile and its
        // output gradient, or the other way round where it walks the keys (`walks_keys`).
        let held = if cfg.walks_keys { q_stage } else { kv2 };
        let staged = if cfg.walks_keys { kv2 } else { q_stage };
        let q_total = match staged.checked_mul(cfg.stages) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // `P` and `dS`, which a delta call stages neither of (its threads keep `P`, `query_grads` false), and of which
        // a walk of the keys stages `dS` alone (it makes no `dV`).
        let p_tiles = if cfg.walks_keys {
            1
        } else if cfg.query_grads {
            2
        } else {
            0
        };
        let p2 = match p_bytes.checked_mul(p_tiles) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // The header: the barriers, a ring's 16 bytes a stage, the spans' reach and the skipped tiles' words.
        let bwd_bars = match cfg.stages.checked_mul(16) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let bwd_hdr_raw = match bwd_bars.checked_add(288) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let bwd_hdr = match checked_align_up(bwd_hdr_raw, 1024) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let s1 = match bwd_hdr.checked_add(held) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let s2 = match s1.checked_add(q_total) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let s3 = match s2.checked_add(p2) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // An fp32 output gradient (`split_grads`) converts in-place into its two 16-bit halves (`dhi`, `dlo`) inside
        // its own `do_bytes` slot (`emit_halves_tiles_bar`), requiring zero extra SMEM (unblocking `D=256` gated bwd).
        // A walk of the keys writes `dQ` through an fp32 tile over the tiles it held and its ring, past the header: its
        // rows of `head_dim` words and 8 more (`bwd::query_grads_pitch`). Its CTA makes no `dV`, whose probabilities a
        // third tile would hold (`owns_probability_tile` of no key gradients).
        let words = match cfg.head_dim.checked_mul(4) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let pitch = match words.checked_add(32) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let dq_tile = match local_q.checked_mul(pitch) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let dq_reach = match bwd_hdr.checked_add(dq_tile) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let dq_floor = if cfg.walks_keys { dq_reach } else { 0 };
        let s3 = if dq_floor > s3 { dq_floor } else { s3 };
        let owns = owns_probability_tile(
            cfg.family,
            cfg.block_kv,
            cfg.head_dim,
            cfg.value_dim,
            cfg.key_grads,
            cfg.keeps_probabilities,
        );
        let s3 = if owns {
            match s3.checked_add(p_bytes) {
                Some(v) => v,
                None => return Err(AttentionPlanError::SmemBudgetExceeded),
            }
        } else {
            s3
        };
        add_bwd_tail_smem(s3, cfg, local_q)
    } else {
        let k_elems = match local_kv.checked_mul(cfg.head_dim) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let k_bytes = match cfg.dtype.checked_tile_bytes(k_elems) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let v_elems = match pv_k.checked_mul(local_dv) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let v_bytes = match cfg.dtype.checked_tile_bytes(v_elems) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let kv_raw = match k_bytes.checked_add(v_bytes) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let kv_stage = match checked_align_up(kv_raw, 1024) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // `P` stays in registers on Hopper and earlier, and in tensor memory over the scores on Blackwell.
        let kv_tiles = match kv_stage.checked_mul(key_tile_sets(cfg.family, cfg.stages, cfg.staged_key_bytes)) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // A cache of codes lands its stages' keys in `code_areas` areas past every stage's tiles (`codes::CodeStage`).
        let staged_raw = match local_kv.checked_mul(cfg.staged_key_bytes) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let staged_stage = match checked_align_up(staged_raw, 1024) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let staged = match staged_stage.checked_mul(code_areas(cfg.family, cfg.stages)) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let kv_total = match kv_tiles.checked_add(staged) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let qkv_bytes = match kv_total.checked_add(q_bytes) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        // A stage's barriers (`ring_barrier_bytes`) and its keys' word where the walk skips tiles.
        let per_stage = match ring_barrier_bytes(cfg.family, local_dv, cfg.staged_key_bytes, cfg.stages).checked_add(4) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let trailer_bars = match cfg.stages.checked_mul(per_stage) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let trailer_raw = match trailer_bars.checked_add(256) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        let trailer = match checked_align_up(trailer_raw, 1024) {
            Some(v) => v,
            None => return Err(AttentionPlanError::SmemBudgetExceeded),
        };
        match qkv_bytes.checked_add(trailer) {
            Some(v) => Ok(v),
            None => Err(AttentionPlanError::SmemBudgetExceeded),
        }
    }
}

/// Single source of truth for FlashAttention prefill SMEM, TMEM, thread count, and PV-K padding,
/// called by both `plan.rs` and `AttentionCodegenSpec::to_isa_request` in `attention/mod.rs`.
pub fn derive_prefill_resources(
    cfg: PrefillTileConfig,
) -> Result<PrefillResources, AttentionPlanError> {
    if cfg.cta_div != 1 && cfg.cta_div != 2 {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if !cfg.block_q.is_multiple_of(cfg.cta_div)
        || !cfg.block_kv.is_multiple_of(cfg.cta_div)
        || !cfg.head_dim.is_multiple_of(cfg.cta_div)
        || !cfg.value_dim.is_multiple_of(cfg.cta_div)
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    let local_q = cfg.block_q / cfg.cta_div;
    let local_kv = cfg.block_kv / cfg.cta_div;
    // A forward's CTA multiplies by one part of the values (`value_parts`), whose tile it reads from the keys' where they
    // hold it (`values_share_keys`); a pair's, each CTA's share whole swizzle atoms (`pair_value_cols`).
    let part = match pair_value_cols(cfg.dtype, value_part(cfg.is_bwd, cfg.value_dim), cfg.cta_div > 1) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let is_blackwell_dc = matches!(cfg.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(cfg.family, NvidiaIsaFamily::HopperWgmmaTma);
    let pv_k = prefill_pv_k(is_blackwell_dc, cfg.is_bwd, cfg.dtype, cfg.block_kv)?;
    let part_bytes = match cfg.dtype.checked_tile_bytes(part) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let value_bytes = match cfg.dtype.checked_tile_bytes(cfg.value_dim) {
        Some(v) => v,
        None => return Err(AttentionPlanError::SmemBudgetExceeded),
    };
    let shares =
        values_share_keys(cfg.is_bwd, cfg.values_in_key, cfg.staged_key_bytes, cfg.cta_div, cfg.block_kv, pv_k, part_bytes, value_bytes);
    let local_dv = if shares { 0 } else { part / cfg.cta_div };
    let ring_bytes = compute_prefill_smem_for_cfg(cfg, local_q, local_kv, local_dv, pv_k)?;
    // A Hopper forward that takes every part of its values in its CTA hands each 64 rows' probabilities through a slot.
    let value_warpgroups = hopper_value_warpgroups(is_hopper && !cfg.is_bwd, shares, cfg.dtype, local_q, cfg.block_kv, cfg.value_dim);
    let smem_bytes = with_probability_slots(ring_bytes, value_warpgroups, cfg.dtype, local_q, cfg.block_kv)?;
    // `P` packs `32 / bits` elements a column.
    let p_cols = match pv_k.checked_mul(cfg.dtype.element_bits()) {
        Some(v) => v / 32,
        None => return Err(AttentionPlanError::TmemBudgetExceeded),
    };
    let tmem_columns = derive_prefill_tmem(
        cfg.family,
        cfg.is_bwd,
        cfg.walks_keys,
        cfg.one_tile,
        local_q,
        cfg.block_kv,
        cfg.head_dim,
        part,
        cfg.key_grads,
        cfg.query_grads,
        cfg.adds_query_grads,
        p_cols,
        cfg.stages,
        512,
    )?;
    // A Hopper forward has a warpgroup that loads beside one for every 64 rows of queries, or where it takes every part of
    // its values, one for every 64 rows and part (`hopper_value_warpgroups`); a Blackwell forward a warp
    // that loads and one that multiplies beside a softmax warpgroup for every 128. Beside two, those two warps fill a
    // warpgroup that hands its registers to the softmax: ten warps would cap every thread at 168.
    // A backward on Hopper or with `mma.sync` has a warp for every 16 rows of queries in each of its column groups, which
    // take parts of each gradient's columns: two for a tile of 32 rows, and where its heads are wide (`wide_heads`) two for
    // 64 rows and four for 32, whose accumulators then take at most 64 of a thread's registers.
    let wide = wide_heads(cfg.dtype, cfg.head_dim, cfg.value_dim);
    let threads_per_block = if cfg.is_bwd {
        if is_hopper {
            128 * (1 + hopper_bwd_consumers(cfg.walks_keys, wide, cfg.block_kv))
        } else if !is_blackwell_dc && wide {
            256
        } else {
            128
        }
    } else if is_hopper {
        match value_warpgroups {
            Some(warpgroups) => 128 * (1 + warpgroups),
            None => {
                if local_q == 128 { 384 } else { 256 }
            }
        }
    } else if is_blackwell_dc {
        if blackwell_prefill_consumers(local_q) == 2 { 384 } else { 192 }
    } else {
        128
    };
    Ok(PrefillResources {
        smem_bytes,
        tmem_columns,
        threads_per_block,
        pv_k,
    })
}

#[allow(clippy::too_many_arguments)] fn try_prefill_candidate(
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    dtype: MmaDType,
    mask: AttentionMask,
    block_q: u32,
    block_kv: u32,
    head_dim: u32,
    value_dim: u32,
    stages: u32,
    keeps: bool,
    staged: u32,
    values_in_key: bool,
    makes: BackwardMakes,
    split_grads: bool,
) -> Result<PrefillResources, AttentionPlanError> {
    validate_prefill_tiles(facts.family, is_bwd, dtype, block_q, block_kv, head_dim, value_dim, false)?;
    // A backward makes what the request says (`AttentionPlanRequest::makes`); a delta of the output runs a kernel of its
    // own.
    let res = if delta_of_output(is_bwd, makes) {
        output_delta_resources(facts.family, dtype, block_q, block_kv, value_dim, split_grads)?
    } else {
        derive_prefill_resources(PrefillTileConfig {
            family: facts.family,
            is_bwd,
            dtype,
            block_q,
            block_kv,
            head_dim,
            value_dim,
            stages,
            cta_div: 1,
            one_tile: walks_one_key_tile(is_bwd, mask, block_q, block_kv),
            walks_keys: backward_walks_keys(is_bwd, makes),
            key_grads: !is_bwd || makes.key_grads,
            query_grads: !is_bwd || makes_gradients(makes),
            adds_query_grads: is_bwd && makes.adds_query_grads,
            keeps_probabilities: keeps,
            staged_key_bytes: staged,
            values_in_key,
            split_grads,
            ordered_band: is_bwd && makes.ordered_band,
        })?
    };
    if res.smem_bytes > facts.max_smem_bytes {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    if res.tmem_columns > facts.max_tmem_columns {
        return Err(AttentionPlanError::TmemBudgetExceeded);
    }
    if res.threads_per_block > facts.max_threads_per_block {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    Ok(res)
}

fn pick_prefill_kv(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    block_q: u32,
    stages: u32,
) -> Result<(u32, PrefillResources), AttentionPlanError> {
    if req.requested_block_kv > 0 {
        let res = try_prefill_candidate(
            facts,
            is_bwd,
            req.dtype,
            req.mask,
            block_q,
            req.requested_block_kv,
            req.head_dim, req.value_dim,
            stages,
            req.keeps_probabilities, req.staged_key_bytes, req.values_in_key, req.makes, req.split_grads,
        )?;
        return Ok((req.requested_block_kv, res));
    }
    // Backward tile selection along KV:
    // - Hopper / Blackwell: try 128 keys first (2 KV-split consumer WGs on Hopper, full N=128 tcgen05 on Blackwell),
    //   then fall back to 64.
    // - `mma.sync`: square (`block_q x block_q`).
    if is_bwd {
        let first_kv = match facts.family {
            NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem => 128,
            _ => block_q,
        };
        return match try_prefill_candidate(
            facts,
            true,
            req.dtype,
            req.mask,
            block_q,
            first_kv,
            req.head_dim,
            req.value_dim,
            stages,
            req.keeps_probabilities,
            req.staged_key_bytes,
            req.values_in_key,
            req.makes,
            req.split_grads,
        ) {
            Ok(res) => Ok((first_kv, res)),
            Err(why) => {
                if first_kv == 64 {
                    return Err(why);
                }
                match try_prefill_candidate(
                    facts,
                    true,
                    req.dtype,
                    req.mask,
                    block_q,
                    64,
                    req.head_dim,
                    req.value_dim,
                    stages,
                    req.keeps_probabilities,
                    req.staged_key_bytes,
                    req.values_in_key,
                    req.makes,
                    req.split_grads,
                ) {
                    Ok(res) => Ok((64, res)),
                    Err(_) => Err(why),
                }
            }
        };
    }
    match try_prefill_candidate(facts, false, req.dtype, req.mask, block_q, 64, req.head_dim, req.value_dim, stages, req.keeps_probabilities, req.staged_key_bytes, req.values_in_key, req.makes, req.split_grads) {
        Ok(res) => Ok((64, res)),
        Err(first_err) => {
            match try_prefill_candidate(facts, false, req.dtype, req.mask, block_q, 32, req.head_dim, req.value_dim, stages, req.keeps_probabilities, req.staged_key_bytes, req.values_in_key, req.makes, req.split_grads)
            {
                Ok(res) => Ok((32, res)),
                Err(_) => match try_prefill_candidate(
                    facts,
                    false,
                    req.dtype,
                    req.mask,
                    block_q,
                    16,
                    req.head_dim, req.value_dim,
                    stages,
                    req.keeps_probabilities, req.staged_key_bytes, req.values_in_key, req.makes, req.split_grads,
                ) {
                    Ok(res) => Ok((16, res)),
                    Err(_) => Err(first_err),
                },
            }
        }
    }
}

/// The tile of `rows` rows of queries with `stages` stages, or where `rows` is 0 (a forward), as the family has it.
fn pick_prefill_for_stages(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    rows: u32,
    stages: u32,
) -> Result<(u32, u32, PrefillResources), AttentionPlanError> {
    if rows > 0 {
        let (bkv, res) = pick_prefill_kv(req, facts, is_bwd, rows, stages)?;
        return Ok((rows, bkv, res));
    }
    // A forward has two warpgroups share keys and values where they fit: 256 rows on Blackwell, 128 on Hopper.
    match facts.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => match pick_prefill_kv(req, facts, false, 256, stages) {
            Ok((bkv, res)) => Ok((256, bkv, res)),
            Err(first_err) => match pick_prefill_rows(req, facts, 128, stages) {
                Ok(tile) => Ok(tile),
                Err(_) => Err(first_err),
            },
        },
        NvidiaIsaFamily::HopperWgmmaTma => {
            // A tile of 64 rows where its CTA takes every part of the values (`hopper_value_warpgroups`), whose scores
            // no part's CTA then finds again, or where two warpgroups' registers would not hold its part of them
            // (`hopper_rows_hold_values`).
            let takes = hopper_takes_parts(req);
            let holds = hopper_rows_hold_values(128, req.value_dim);
            pick_prefill_rows(req, facts, if takes || !holds { 64 } else { 128 }, stages)
        }
        _ => {
            let (bkv, res) = pick_prefill_kv(req, facts, false, 64, stages)?;
            Ok((64, bkv, res))
        }
    }
}

/// Whether a Hopper forward's tile of 64 rows and 64 keys takes every part of its value head (`hopper_value_warpgroups`).
fn hopper_takes_parts(req: AttentionPlanRequest) -> bool {
    let part_ctas = forward_part_ctas(NvidiaIsaFamily::HopperWgmmaTma, req.dtype, req.values_in_key, req.staged_key_bytes, 64, 64, req.value_dim);
    part_ctas < value_parts(false, req.value_dim)
}

/// The forward tile of `rows` rows of queries where one fits, else of 64.
fn pick_prefill_rows(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    rows: u32,
    stages: u32,
) -> Result<(u32, u32, PrefillResources), AttentionPlanError> {
    match pick_prefill_kv(req, facts, false, rows, stages) {
        Ok((bkv, res)) => Ok((rows, bkv, res)),
        Err(first_err) => match pick_prefill_kv(req, facts, false, 64, stages) {
            Ok((bkv, res)) => Ok((64, bkv, res)),
            Err(_) => Err(first_err),
        },
    }
}

/// The tile of a prefill kernel, as `(stages, block_q, block_kv, resources)`: of the rows of queries that are asked for,
/// or a backward's square of 64 where it fits with any stages and else of 32 (`warpgroups_hold`), or a forward's as the
/// family has it (`pick_prefill_for_stages`).
fn pick_prefill(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
) -> Result<(u32, u32, u32, PrefillResources), AttentionPlanError> {
    if req.requested_block_q > 0 {
        return pick_prefill_staged(req, facts, is_bwd, req.requested_block_q);
    }
    if !is_bwd {
        return pick_prefill_staged(req, facts, false, 0);
    }
    if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        return match pick_prefill_staged(req, facts, true, 128) {
            Ok(tile) => Ok(tile),
            Err(first_err) => match pick_prefill_staged(req, facts, true, 64) {
                Ok(tile) => Ok(tile),
                Err(_) => Err(first_err),
            },
        };
    }
    match pick_prefill_staged(req, facts, true, 64) {
        Ok(tile) => Ok(tile),
        Err(first_err) => match pick_prefill_staged(req, facts, true, 32) {
            Ok(tile) => Ok(tile),
            Err(_) => Err(first_err),
        },
    }
}

/// The tile of `rows` rows (`pick_prefill_for_stages`) with the stages that are asked for, or else with the most up to
/// those its emission overlaps (`overlapped_stages`) at which a tile fits, deepened to those its part's latencies take
/// where they fit (`deepen_prefill`).
fn pick_prefill_staged(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    rows: u32,
) -> Result<(u32, u32, u32, PrefillResources), AttentionPlanError> {
    // A delta of the output has no ring: its kernel's one stage, whatever a request asks (as its emission takes it).
    let ringless = delta_of_output(is_bwd, req.makes);
    let asked = req.requested_stages > 0;
    let mut stages = if ringless {
        1
    } else if asked {
        req.requested_stages
    } else {
        overlapped_stages(facts.family, is_bwd)
    };
    loop {
        match pick_prefill_for_stages(req, facts, is_bwd, rows, stages) {
            Ok((block_q, block_kv, res)) => {
                if ringless || asked {
                    return Ok((stages, block_q, block_kv, res));
                }
                return Ok(deepen_prefill(req, facts, is_bwd, stages, block_q, block_kv, res));
            }
            Err(why) => {
                if asked || stages <= 1 {
                    return Err(why);
                }
            }
        }
        stages -= 1;
    }
}

/// The stages a prefill ring of tiles of `block_q` queries and `block_kv` keys takes on `facts`' part
/// (`legalize::ring_stages`), found with `stages` (which only a Blackwell forward's lookahead reads), and no more than its
/// walk refills; 0, which deepens nothing, where the part has no timing (`NvidiaTargetFacts::ring`) or a step outgrows its
/// counts.
fn prefill_ring_stages(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    block_q: u32,
    block_kv: u32,
    stages: u32,
) -> u64 {
    let Some(ring) = facts.ring else {
        return 0;
    };
    let (bytes, macs, held_steps) = prefill_step_work(req, facts.family, is_bwd, block_q, block_kv, stages);
    // A stage is refilled only by a walk longer than the ring: one deeper than a stage short of its tiles holds nothing.
    // Nor deeper than `cp.async.wait_group` leaves loads on their way, where its copies are `cp.async` (an `mma.sync`
    // family's without TMA, or keys gathered on any): a deeper ring would wait on stages its products do not read.
    let walk = walk_tiles(is_bwd && !backward_walks_keys(is_bwd, req.makes), req.seq_q, req.seq_kv, block_q, block_kv);
    let refilled = at_most(walk.saturating_sub(1), CP_ASYNC_PENDING as u64 + 1);
    match ring.step(bytes, macs, req.dtype.element_bits(), held_steps) {
        Some(step) => at_most(ring_stages(step), refilled),
        None => 0,
    }
}

/// The tiles a prefill CTA's ring walks: a backward's of queries, a forward's of keys.
const fn walk_tiles(is_bwd: bool, seq_q: u32, seq_kv: u32, block_q: u32, block_kv: u32) -> u64 {
    if is_bwd {
        div_ceil_u64(seq_q as u64, block_q as u64)
    } else {
        div_ceil_u64(seq_kv as u64, block_kv as u64)
    }
}

/// The lesser of `a` and `b`.
const fn at_most(a: u64, b: u64) -> u64 {
    if a < b { a } else { b }
}

/// What a step of a prefill ring does, as `(bytes loaded, multiply-adds, steps whose products hold its slot)`: a
/// forward's loads a tile of keys (or of their codes) and of values (none where they lie in the keys) and multiplies
/// both, its slot held through the products of `forward_held_steps`; a backward's loads a tile of queries and of their
/// output's gradient (of its own words, `grad_dtype`) and makes `S`'s and `dP`'s products and those its gradients take
/// (`gradient_widths`), those that read an fp32 gradient once for each of its halves (`AttentionPlanRequest::split_grads`).
/// A count past `u64` stays at its largest, which no step of a ring takes (`RingTiming::step`).
const fn prefill_step_work(
    req: AttentionPlanRequest,
    family: NvidiaIsaFamily,
    is_bwd: bool,
    block_q: u32,
    block_kv: u32,
    stages: u32,
) -> (u64, u64, u32) {
    let (hd, dv) = (req.head_dim as u64, req.value_dim as u64);
    let bits = req.dtype.element_bits() as u64;
    let pairs = (block_q as u64).saturating_mul(block_kv as u64);
    let (rows, row_bits, widths, held_steps) = if is_bwd {
        let grad_bits = grad_dtype(req.dtype, req.split_grads).element_bits() as u64;
        let halves = halved_widths(req.split_grads, req.makes.key_grads, dv);
        let widths = hd.saturating_add(dv).saturating_add(gradient_widths(req.makes, hd, dv)).saturating_add(halves);
        (block_q, hd.saturating_mul(bits).saturating_add(dv.saturating_mul(grad_bits)), widths, 1)
    } else {
        let keys_staged = req.staged_key_bytes > 0;
        let staged_bits = (req.staged_key_bytes as u64).saturating_mul(8);
        let row_bits = forward_row_bits(keys_staged, staged_bits, req.values_in_key, hd, dv, bits);
        (block_kv, row_bits, hd.saturating_add(dv), forward_held_steps(family, block_q, block_kv, req.value_dim, stages))
    };
    let bits_loaded = (rows as u64).saturating_mul(row_bits);
    (div_ceil_u64(bits_loaded, 8), pairs.saturating_mul(widths), held_steps)
}

/// The widths of the products a backward of an fp32 output gradient takes once more for its second half (`split_grads`):
/// `dP`'s, and `dV`'s where it makes the keys' gradients (`key_grads`).
const fn halved_widths(split_grads: bool, key_grads: bool, dv: u64) -> u64 {
    if !split_grads {
        0
    } else if key_grads {
        dv.saturating_mul(2)
    } else {
        dv
    }
}

/// The widths of the products a backward's gradients take beside `S`'s and `dP`'s: `dK`'s and `dV`'s, and `dQ`'s.
const fn gradient_widths(makes: BackwardMakes, hd: u64, dv: u64) -> u64 {
    let keys = if makes.key_grads { hd.saturating_add(dv) } else { 0 };
    let queries = if makes.query_grads { hd } else { 0 };
    keys.saturating_add(queries)
}

/// The bits of a forward's row of keys (`staged_bits` of codes where they are staged) and of values (none where they lie
/// in the keys).
const fn forward_row_bits(keys_staged: bool, staged_bits: u64, values_in_key: bool, hd: u64, dv: u64, bits: u64) -> u64 {
    let keys = if keys_staged { staged_bits } else { hd.saturating_mul(bits) };
    let values = if values_in_key { 0 } else { dv.saturating_mul(bits) };
    keys.saturating_add(values)
}

/// The steps whose products hold a forward's stage: on Blackwell the tiles of scores its warpgroups hold at once
/// (`blackwell_prefill_lookahead`), the next one's multiplied before this one's values; one elsewhere.
const fn forward_held_steps(family: NvidiaIsaFamily, block_q: u32, block_kv: u32, value_dim: u32, stages: u32) -> u32 {
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            blackwell_prefill_lookahead(blackwell_prefill_consumers(block_q), block_kv, value_dim, stages, 512)
        }
        _ => 1,
    }
}

/// The tile `(block_q, block_kv)` found with `stages` stages, with one more at a time while its ring takes more
/// (`prefill_ring_stages`) and they fit. Every stage short of those lengthens each step by the cycles the last of them
/// would hide (`Pipeline.stages_least`), and a deeper ring holds only shared memory.
#[allow(clippy::too_many_arguments)]
fn deepen_prefill(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    is_bwd: bool,
    stages: u32,
    block_q: u32,
    block_kv: u32,
    res: PrefillResources,
) -> (u32, u32, u32, PrefillResources) {
    let want = prefill_ring_stages(req, facts, is_bwd, block_q, block_kv, stages);
    let mut stages = stages;
    let mut res = res;
    let mut fits = true;
    while fits && (stages as u64) < want {
        match stages.checked_add(1) {
            None => fits = false,
            Some(next) => match try_prefill_candidate(
                facts,
                is_bwd,
                req.dtype,
                req.mask,
                block_q,
                block_kv,
                req.head_dim,
                req.value_dim,
                next,
                req.keeps_probabilities,
                req.staged_key_bytes,
                req.values_in_key,
                req.makes,
                req.split_grads,
            ) {
                Ok(deeper) => {
                    stages = next;
                    res = deeper;
                }
                Err(_) => fits = false,
            },
        }
    }
    (stages, block_q, block_kv, res)
}

fn check_prefill_caps(
    req: AttentionPlanRequest,
    is_bwd: bool,
) -> Result<(), AttentionPlanError> {
    if req.page_size > 0 {
        return Err(AttentionPlanError::InvalidPageAlignment);
    }
    if req.requested_splits > 1 {
        return Err(AttentionPlanError::InvalidSplitCount);
    }
    // A delta call of either form takes the 16-bit passes; a backward walks its keys' tiles on its grid, but a delta of
    // the output alone runs on a forward's, of its queries' tiles.
    if !makes_take(is_bwd, req.makes, req.dtype) {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    let walks_keys = is_bwd && !delta_of_output(is_bwd, req.makes) && !backward_walks_keys(is_bwd, req.makes);
    let grid_y_heads = if walks_keys {
        req.num_kv_heads
    } else {
        req.num_q_heads
    };
    // The grid's rows of `[BH, S, D]` are its batch rows' heads; `[B, S, H, D]` takes its heads to the third axis, beside a
    // forward's parts of the value head (`value_parts`), CTAs of their own: within CUDA's either way.
    let heads_rows = (req.batch as u64) * (grid_y_heads as u64);
    let heads_parts = (grid_y_heads as u64) * (value_parts(is_bwd, req.value_dim) as u64);
    if heads_rows > CUDA_MAX_GRID_YZ as u64 || heads_parts > CUDA_MAX_GRID_YZ as u64 {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let seq_axis = if walks_keys { req.seq_kv } else { req.seq_q };
    if seq_axis > CUDA_MAX_GRID_X {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    Ok(())
}

fn plan_attention_prefill(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    gqa_ratio: u32,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    let is_bwd = matches!(req.kind, AttentionScheduleKind::PrefillBackward);
    check_prefill_caps(req, is_bwd)?;
    let (stages, block_q, block_kv, res) = pick_prefill(req, facts, is_bwd)?;
    let swizzle = derive_gemm_swizzle(facts.family, req.dtype, req.head_dim);
    Ok(AttentionLaunchPlan {
        family: facts.family,
        block_q,
        block_kv,
        head_dim: req.head_dim,
        value_dim: req.value_dim,
        gqa_ratio,
        gqa_packed_q: false,
        gqa_group_tile: 1,
        uses_tensor_core: true,
        stages,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block: res.threads_per_block,
        smem_bytes: res.smem_bytes,
        tmem_columns: res.tmem_columns,
        kv_splits: 1,
        page_size: 0,
        swizzle,
    })
}

/// The vector kernels' plan of a decode call (`DecodeSplitKv`, `DecodeDirect` or `DecodeMerge`), as
/// `derive_attention_plan` plans those the forward takes not (`decode_runs_on_forward`).
pub fn derive_vector_decode_plan(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    let gqa_ratio = check_attention_request(req, facts)?;
    match req.kind {
        AttentionScheduleKind::DecodeSplitKv | AttentionScheduleKind::DecodeMerge | AttentionScheduleKind::DecodeDirect => {
            plan_attention_decode(req, facts, gqa_ratio)
        }
        _ => Err(AttentionPlanError::TileUnsupportedOnFamily),
    }
}

/// Derives a complete, hardware-certified `AttentionLaunchPlan` for prefill, FlashDecoding
/// (split-KV + paged KV + GQA packing), or QSA (sinks + packed doc IDs + asymmetric `D_qk`/`D_v`).
pub fn derive_attention_plan(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    let gqa_ratio = check_attention_request(req, facts)?;
    // The tensor cores' plans take the heads as wide as their tiles; the vector decode, as they are.
    let tiled = tiled_request(req);
    let on_forward = decode_runs_on_forward(req, facts, gqa_ratio);
    match req.kind {
        AttentionScheduleKind::DecodeSplitKv | AttentionScheduleKind::DecodeDirect => {
            if on_forward {
                plan_decode_forward(tiled?, facts, gqa_ratio)
            } else {
                plan_attention_decode(req, facts, gqa_ratio)
            }
        }
        // The merge of the parts the split it follows plans: on the forward, of their count alone.
        AttentionScheduleKind::DecodeMerge => {
            if on_forward {
                let split = AttentionPlanRequest { kind: AttentionScheduleKind::DecodeSplitKv, has_sinks: false, ..tiled? };
                let parts = plan_decode_forward(split, facts, gqa_ratio)?;
                plan_decode_merge(req, facts, gqa_ratio, parts.kv_splits)
            } else {
                plan_attention_decode(req, facts, gqa_ratio)
            }
        }
        AttentionScheduleKind::QsaForward | AttentionScheduleKind::QsaBackward => {
            plan_attention_qsa(req, facts, gqa_ratio)
        }
        AttentionScheduleKind::PrefillForward | AttentionScheduleKind::PrefillBackward => {
            plan_attention_prefill(tiled?, facts, gqa_ratio)
        }
    }
}

/// The columns a tile holds of a head `width` wide in `dtype` (`AttentionCodegenSpec::head_cols`): whole steps of the
/// products' `K`, 16 of a 16-bit type and 32 of an 8-bit one, the columns past the head zeros that its loads fill;
/// `None` past `u32`.
pub fn checked_tile_cols(dtype: MmaDType, width: u32) -> Option<u32> {
    checked_align_up(width, if dtype.element_bits() == 8 { 32 } else { 16 })
}

/// The request a tensor-core plan takes of `req`: its heads as wide as their tiles (`checked_tile_cols`), whose columns
/// past a head its loads fill with zeros 16 bytes at a time, so that a head tiles where it is a whole number of 16-byte
/// granules.
fn tiled_request(req: AttentionPlanRequest) -> Result<AttentionPlanRequest, AttentionPlanError> {
    let granule = 128 / req.dtype.element_bits();
    if !req.head_dim.is_multiple_of(granule) || !req.value_dim.is_multiple_of(granule) {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    match (checked_tile_cols(req.dtype, req.head_dim), checked_tile_cols(req.dtype, req.value_dim)) {
        (Some(head_dim), Some(value_dim)) => Ok(AttentionPlanRequest { head_dim, value_dim, ..req }),
        _ => Err(AttentionPlanError::InvalidDimensions),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rime_facts::TargetSm;

    /// A prefill ring is as deep as its part's latencies take (`prefill_ring_stages`, `Pipeline.stages_least`) where
    /// that fits beside its tile, no deeper, and where it does not, one stage more leaves no room for the tile: forward
    /// and backward, heads 64 to 256, on every part nvgpu-lean times. A part it does not time keeps the
    /// stages its emission overlaps.
    #[test]
    fn a_prefill_ring_hides_its_loads_where_they_fit() {
        let mut deepened = 0;
        for sm in [TargetSm::Sm80, TargetSm::Sm86, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            assert_eq!(facts.ring.is_none(), sm == TargetSm::Sm86, "{sm:?}: nvgpu-lean times every part but the A10");
            for (kind, dtype, head) in [
                (AttentionScheduleKind::PrefillForward, MmaDType::Bf16, 64),
                (AttentionScheduleKind::PrefillForward, MmaDType::Bf16, 128),
                (AttentionScheduleKind::PrefillForward, MmaDType::Bf16, 256),
                (AttentionScheduleKind::PrefillBackward, MmaDType::Bf16, 64),
                (AttentionScheduleKind::PrefillBackward, MmaDType::Bf16, 128),
            ] {
                let is_bwd = matches!(kind, AttentionScheduleKind::PrefillBackward);
                let req = AttentionPlanRequest {
                    kind,
                    dtype,
                    batch: 2,
                    seq_q: 4096,
                    seq_kv: 4096,
                    num_q_heads: 16,
                    num_kv_heads: 16,
                    head_dim: head,
                    value_dim: head,
                    page_size: 0,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    has_sinks: false,
                    has_doc_ids: false,
                    accurate: false,
                    uses_pdl: false,
                    keeps_probabilities: false,
                    staged_key_bytes: 0,
                    values_in_key: false,
                    makes: GRADIENTS_MADE,
                    split_grads: false,
                    requested_block_q: 0,
                    requested_block_kv: 0,
                    requested_stages: 0,
                    requested_splits: 0,
                };
                let plan = derive_attention_plan(req, facts).unwrap_or_else(|e| panic!("{sm:?} {kind:?} {dtype:?} {head}: {e:?}"));
                let floor = overlapped_stages(facts.family, is_bwd);
                let want = prefill_ring_stages(req, facts, is_bwd, plan.block_q, plan.block_kv, plan.stages);
                let at = format!("{sm:?} {kind:?} {dtype:?} {head}: {} stages of {}x{}", plan.stages, plan.block_q, plan.block_kv);
                if facts.ring.is_none() {
                    assert_eq!(want, 0, "{at}");
                    assert!(plan.stages <= floor, "{at}: an untimed part's ring is its emission's");
                    continue;
                }
                assert!(want > 0, "{at}: a timed part's ring takes stages");
                assert!(u64::from(plan.stages) <= want.max(u64::from(floor)), "{at}: no deeper than its latencies take ({want})");
                if u64::from(plan.stages) < want {
                    let deeper = try_prefill_candidate(
                        facts, is_bwd, dtype, req.mask, plan.block_q, plan.block_kv, head, head, plan.stages + 1,
                        false, 0, false, GRADIENTS_MADE, false,
                    );
                    assert!(deeper.is_err(), "{at}: short of the {want} its latencies take, though one more fits");
                }
                if plan.stages > floor {
                    deepened += 1;
                }
            }
        }
        assert!(deepened > 0, "some part's latencies take a ring deeper than its emission's");
    }

    /// A QSA ring is as deep as its part's latencies take where that fits beside its tile (`qsa_ring_stages`), no deeper,
    /// and one stage more leaves no room where it is short: forward and backward, heads 64 and 128, causal and over
    /// documents.
    #[test]
    fn a_qsa_ring_hides_its_loads_where_they_fit() {
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (kind, head, has_doc_ids) in [
                (AttentionScheduleKind::QsaForward, 64, false),
                (AttentionScheduleKind::QsaForward, 128, true),
                (AttentionScheduleKind::QsaBackward, 64, false),
                (AttentionScheduleKind::QsaBackward, 128, true),
            ] {
                let is_bwd = matches!(kind, AttentionScheduleKind::QsaBackward);
                let req = AttentionPlanRequest {
                    kind,
                    dtype: MmaDType::Bf16,
                    batch: 2,
                    seq_q: 2048,
                    seq_kv: 2048,
                    num_q_heads: 8,
                    num_kv_heads: 8,
                    head_dim: head,
                    value_dim: head,
                    page_size: 0,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    has_sinks: false,
                    has_doc_ids,
                    accurate: false,
                    uses_pdl: false,
                    keeps_probabilities: false,
                    staged_key_bytes: 0,
                    values_in_key: false,
                    makes: GRADIENTS_MADE,
                    split_grads: false,
                    requested_block_q: 0,
                    requested_block_kv: 0,
                    requested_stages: 0,
                    requested_splits: 0,
                };
                let Some((stages, bq, bkv, _, _)) = pick_qsa_tc(req, facts, is_bwd) else {
                    panic!("{sm:?} {kind:?} {head}: no tensor-core tile");
                };
                let floor = overlapped_stages(facts.family, is_bwd);
                let want = qsa_ring_stages(req, facts, is_bwd, bq, bkv);
                let at = format!("{sm:?} {kind:?} {head} docs {has_doc_ids}: {stages} stages of {bq}x{bkv}, {want} wanted");
                assert!(u64::from(stages) <= want.max(u64::from(floor)), "{at}");
                if u64::from(stages) < want {
                    assert!(try_qsa_tensor_core(req, facts, is_bwd, bq, bkv, stages + 1).is_none(), "{at}: one more fits");
                }
            }
        }
    }
}
