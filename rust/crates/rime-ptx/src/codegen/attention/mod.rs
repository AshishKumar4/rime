//! Unified All-NVIDIA direct PTX FlashAttention code generator (`rime-ptx::codegen::attention`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) lowering ONE legalized `AttentionCodegenSpec`
//! through `legalize_nvidia_request` into target-native tensor-core PTX across ALL NVIDIA GPU
//! families (`sm_100a`/`sm_103a`, `sm_90a`, `sm_120a`, `sm_80`/`sm_86`/`sm_89`).
//!
//! Architectural invariants:
//! - Preserves Attention's own dependent `QK^T -> online softmax -> PV` forward schedule and
//!   `D_i + rematerialized P -> dV, dK, dQ` backward schedule (same vocabulary as GEMM, NOT one
//!   shared mainloop).
//! - Exact element-space coordinates (`q_row = ctaid.x * block_q`), GQA KV-head mapping
//!   (`kv_bh = bh / gqa_ratio`), exact Causal & SlidingWindow masking, per-stage `mbarrier` rings
//!   with ring-wrap parity toggling, full-tile `QK^T` + online softmax + `PV` pipelines, and
//!   full-tile `(bh, q_row, col)` `O` + `LSE` global epilogue stores.
//! - Passes EVERY variant through `legalize_nvidia_request` with derived SMEM, TMEM, register,
//!   and barrier budgets.

pub mod bits;
pub(crate) mod bwd;
mod codes;
pub mod decode;
pub mod indexer;
pub mod plan;
pub(crate) mod programs;
pub(crate) mod surface;

pub use bwd::{caller_two_passes, two_passes};
pub(crate) use bwd::{WarpGrid, hopper_bwd_kv_split, hopper_bwd_staged_dk_rope_fits, hopper_bwd_two_walk_wide};
pub(crate) use plan::hopper_reduces_dq;
pub use decode::{
    DecodeMergeSpec, FlashDecodeSpec, emit_decode_merge_ptx, emit_decode_merge_ptx_with_facts,
    emit_flash_decode_direct_ptx, emit_flash_decode_direct_ptx_with_facts, plan_decode_merge_with_facts,
    emit_flash_decode_split_kv_ptx, emit_flash_decode_split_kv_ptx_with_facts,
};
pub use plan::{
    AttentionLaunchPlan, BackwardMakes, GRADIENTS_MADE, backward_walks_keys, checked_tile_cols, deltas_take,
    grad_dtype, halves_tiled,
    output_delta_resources, passes_take,
    AttentionPlanError, AttentionPlanRequest, AttentionScheduleKind, CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ, PrefillResources, PrefillTileConfig, backward_columns, blackwell_prefill_consumers, owns_probability_tile, splits_key_tile,
    blackwell_prefill_lookahead, derive_attention_gqa_ratio,
    decode_merge_smem_bytes, decode_packed_heads, decode_pages_line_up, decode_runs_on_forward, tensor_cores_take_decode,
    derive_decode_gqa_group_tile, derive_decode_kv_splits, derive_prefill_resources, derive_vector_decode_plan,
    validate_paged_kv_alignment,
    validate_prefill_tiles, value_part, value_parts, values_share_keys, walk_columns, walks_one_key_tile, hopper_probability_words,
    hopper_value_warpgroups, probability_slot_bytes, hopper_values_ring, ring_barrier_bytes,
};
pub use surface::{
    AttentionLayout, AttentionSurface, BandBias, Bias, Carried, CodeKind, CodeScales, Codes,
    DROP_DOMAIN, DROP_THRESHOLD_SCALE, Dropout, Gate, GateAct, KeyCache, KeySpans, Pages,
    QueryPrologue, Rope, RopePullback, Rounds, Sinks,
};

use rime_cute::ComposedLayout;
use rime_facts::TargetSm;

use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::prefetch::{Copies, StepRing, emit_shared_ring, with_ring_registers};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, align_up, emit_tcgen05_local_row_map,
    encode_smem_matrix_desc, encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets, swizzle_lbo_sbo,
    swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{
    IsaLegalityError, IsaRequest, LegalizedIsaPlan, NvidiaIsaFamily, NvidiaTargetFacts,
    isa_family_for, legalize_nvidia_request_with_facts,
};
use crate::codegen::tma::{
    TmaCopy, TmaDataType, check_tma_swizzle_row, emit_elected_tma_issue, emit_smem_ld_addr,
    emit_tma_expect_tx, emit_tma_expect_tx_expr, emit_tma_tile_atoms_copy,
    emit_tma_tile_atoms_rolled, target_supports_tma, tma_atom_bytes, tma_atom_loop_registers,
    tma_atom_subtile_offset,
};
use surface::Side;

/// Whether a Blackwell forward's output lies over its one tile's scores past `P` in tensor memory: where every CTA walks a
/// single tile of keys of `(block_q, block_kv)` under `mask`, and no carried sum of values is in the output before the
/// scores are. A cache's queries sit at the ends of their rows' keys, wherever those fall, so its tiles of queries may
/// reach two tiles of keys under any window.
pub fn output_over_scores(is_bwd: bool, mask: AttentionMask, (block_q, block_kv): (u32, u32), surface: &AttentionSurface) -> bool {
    walks_one_key_tile(is_bwd, mask, block_q, block_kv) && !surface.starts_with_values() && surface.cache.is_none()
}

/// Forward vs backward attention lowering pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionDirection {
    Forward,
    /// The backward that holds a tile of keys and walks the tiles of queries that reach it: every gradient, `dQ` added
    /// up over the key tiles.
    BackwardDkvDq,
    /// The backward's pass of the queries' gradient alone, which holds a tile of queries and their output gradient and
    /// walks the tiles of keys they reach, as a forward does: `dQ` stays in the CTA until it is whole, which no other
    /// CTA adds into, and its rows' rotations turn back there (`AttentionSurface::rope_pullback`).
    BackwardDq,
}

/// Masking mode for attention score tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionMask {
    Full,
    Causal,
    SlidingWindow { window_size: u32 },
}

/// O(1) loop-free exact check for whether [`max_walked_tiles_for_mask`] exceeds `1` (used by
/// Kani-verified `to_isa_request_with_facts` and backward TMEM/ring helpers without loop unwinding).
pub fn mask_may_walk_multiple_tiles(
    forward: bool,
    mask: AttentionMask,
    tile_tokens: u32,
    block_kv: u32,
    gqa_ratio: u32,
) -> bool {
    let AttentionMask::SlidingWindow { window_size } = mask else {
        return true;
    };
    let (block, tile, heads) =
        if forward { (tile_tokens, block_kv, 1) } else { (block_kv, tile_tokens, gqa_ratio) };
    if block == 0 || tile == 0 || window_size == 0 {
        return true;
    }
    heads > 1 || window_size > 1 || block > tile || !tile.is_multiple_of(block)
}

/// Upper bound on key/query tiles walked by one CTA under `mask` for non-cache layouts, shared by
/// `AttentionCodegenSpec::most_tiles` and CM02 prefill stage capping (`cost.rs`).
pub fn max_walked_tiles_for_mask(
    forward: bool,
    mask: AttentionMask,
    tile_tokens: u32,
    block_kv: u32,
    gqa_ratio: u32,
) -> u32 {
    let AttentionMask::SlidingWindow { window_size } = mask else {
        return u32::MAX;
    };
    let (block, tile, heads) =
        if forward { (tile_tokens, block_kv, 1) } else { (block_kv, tile_tokens, gqa_ratio) };
    let (block, tile, window) = (u64::from(block), u64::from(tile), u64::from(window_size));
    if block == 0 || tile == 0 || window == 0 {
        return u32::MAX;
    }
    // Blocks far enough from the first token to see a whole window, at every place relative to the tiles.
    let first = window.next_multiple_of(block * tile);
    let tiles_of = |place: u64| {
        let start = first + place * block;
        let (from, to) =
            if forward { (start + 1 - window, start + block) } else { (start, start + block + window - 1) };
        to.div_ceil(tile) - from / tile
    };
    let tiles = (0..tile).map(tiles_of).max().unwrap_or(0) * u64::from(heads);
    tiles.min(u32::MAX.into()) as u32
}

/// Normalizes prefill swizzle for `values_in_key` (values share the keys' single TMA map, so the
/// swizzle fits one CTA's value part). Shared by `plan_attention_with_facts` and `cost.rs`.
pub fn normalize_prefill_swizzle(
    dtype: MmaDType,
    is_bwd: bool,
    value_cols: u32,
    cta_div: u32,
    values_in_key: bool,
    swizzle: SwizzleMode,
) -> SwizzleMode {
    if values_in_key {
        effective_local_swizzle(dtype, value_part(is_bwd, value_cols) / cta_div.max(1), swizzle)
    } else {
        swizzle
    }
}

impl AttentionMask {
    /// Canonical string parser shared by `rime-py` and `rime-xla`.
    pub fn from_str_name(mask: &str, window_size: u32) -> Result<Self, String> {
        match mask {
            "full" => Ok(Self::Full),
            "causal" => Ok(Self::Causal),
            "sliding_window" => Ok(Self::SlidingWindow { window_size }),
            other => Err(format!("unknown AttentionMask {other:?}")),
        }
    }
}

impl AttentionScheduleKind {
    /// Canonical string parser shared by `rime-py` and `rime-xla`.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "prefill_fwd" => Ok(Self::PrefillForward),
            "prefill_bwd" => Ok(Self::PrefillBackward),
            "decode_split" => Ok(Self::DecodeSplitKv),
            "decode_merge" => Ok(Self::DecodeMerge),
            "decode_direct" => Ok(Self::DecodeDirect),
            other => Err(format!("unknown AttentionScheduleKind {other:?}")),
        }
    }
}

/// Unified FlashAttention lowering specification shared across ALL NVIDIA generations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionCodegenSpec {
    pub symbol: String,
    pub target_sm: TargetSm,
    pub direction: AttentionDirection,
    pub dtype: MmaDType,
    pub block_q: u32,
    pub block_kv: u32,
    /// The width of a query and key head.
    pub head_dim: u32,
    /// The width of a value head and the output's.
    pub value_dim: u32,
    pub stages: u32,
    pub cluster_ctas: u32,
    pub allow_nonportable_cluster: bool,
    pub uses_cta_group_2: bool,
    pub uses_pdl: bool,
    pub mask: AttentionMask,
    pub softcap: bool,
    pub gqa_ratio: u32,
    pub swizzle: SwizzleMode,
    pub surface: AttentionSurface,
    /// Forward: the parts its keys split into, each a CTA's, at least 1; a cache's that writes partials
    /// (`KeyCache::partials`) writes each part's output `f32` and normalized with its LSE, which a merge folds:
    /// `[BH, Sq, splits, Dv]` and `[BH, Sq, splits]`.
    pub kv_splits: u32,
    /// Forward, `[B, S, H, D]`: the query heads of a key head that one tile packs (`1` none), so that its keys stream once
    /// for all of them: row `t * packed_heads + g` of the tile is query `t` of its `g`-th head.
    pub packed_heads: u32,
}

impl AttentionCodegenSpec {
    /// The forward that decodes `req` (`DecodeDirect` or `DecodeSplitKv`) as `derive_attention_plan` planned it on the
    /// forward (`plan.uses_tensor_core`), over the cache `surface` describes (`[B, T, H, D]`): the request's mask, cap and
    /// PDL, the plan's tiles, stages, splits and packed heads.
    pub fn decoding(
        symbol: String,
        target_sm: TargetSm,
        req: &AttentionPlanRequest,
        plan: &AttentionLaunchPlan,
        surface: AttentionSurface,
    ) -> Self {
        Self {
            symbol,
            target_sm,
            direction: AttentionDirection::Forward,
            dtype: req.dtype,
            block_q: plan.block_q,
            block_kv: plan.block_kv,
            head_dim: req.head_dim,
            value_dim: req.value_dim,
            stages: plan.stages,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: req.uses_pdl,
            mask: req.mask,
            softcap: req.softcap,
            gqa_ratio: plan.gqa_ratio,
            swizzle: plan.swizzle,
            surface: AttentionSurface {
                batch_on_x: surface.batch_on_x || req.batch > CUDA_MAX_GRID_YZ,
                ..surface
            },
            kv_splits: plan.kv_splits,
            packed_heads: plan.gqa_group_tile,
        }
    }
}

/// Canonical symbol tag for `AttentionMask` so distinct masks never collide on symbol name.
pub(super) fn attention_mask_tag(mask: AttentionMask) -> String {
    match mask {
        AttentionMask::Full => "full".to_string(),
        AttentionMask::Causal => "causal".to_string(),
        AttentionMask::SlidingWindow { window_size } => format!("sw{window_size}"),
    }
}

pub(super) use crate::codegen::ir::emit_smem_desc_step;

/// Hoists softcap constants once per CTA before the KV loop:
/// - `%f_cap_log2e = cap * log2(e)`
/// - `%f_scale_inv_cap = (scale_log2e * ln(2)) / cap` (fast `rcp.approx.ftz.f32` in default mode,
///   IEEE `div.rn.f32` when `accurate = true`), eliminating per-logit division by `cap`.
pub(super) fn emit_softcap_prologue_f32(
    body: &mut Vec<String>,
    scale_log2e_reg: &str,
    cap_reg: &str,
    accurate: bool,
) {
    body.push(format!("mul.f32 %f_cap_log2e, {cap_reg}, 0f3fb8aa3b;"));
    body.push(format!("mul.f32 %f_tmp, {scale_log2e_reg}, 0f3f317218;"));
    if accurate {
        body.push(format!("div.rn.f32 %f_scale_inv_cap, %f_tmp, {cap_reg};"));
    } else {
        body.push(format!("rcp.approx.ftz.f32 %f_scale_inv_cap, {cap_reg};"));
        body.push("mul.f32 %f_scale_inv_cap, %f_tmp, %f_scale_inv_cap;".into());
    }
}

/// Exact IEEE-precision softcap evaluation is used when `accurate` is requested or when the
/// kernel runs in FP32 `precision="highest"` (`splits_products`), avoiding hardware `MUFU.TANH`
/// rounding loss while keeping BF16/F16/FP8/default-TF32 on fast `tanh.approx.f32`.
pub(crate) fn exact_softcap(spec: &AttentionCodegenSpec) -> bool {
    spec.surface.accurate || splits_products(spec)
}

/// Shared overflow-free softcap evaluation from normalized `z_reg = score_nat / cap`:
/// writes `score_out_reg = tanh(z) * cap_log2e_reg` and optionally `dcap_out_reg = sech^2(z)` via
/// cancellation-free `4 * e / (1 + e)^2` (`e = exp2(-2 * log2(e) * |z|) ∈ [0, 1]`).
///
/// Fast default (`exact = false`) uses hardware `tanh.approx.f32` + `rcp.approx.ftz.f32` (zero
/// `div.rn.f32`); exact mode (`accurate = true` or FP32 `precision="highest"` / FP32 decode) uses a
/// branchless hybrid IEEE `tanhf`: degree-11 odd Taylor polynomial on `|z| < 0.375` (`< 0.25 ULP`,
/// eliminating `1 - e` cancellation where typical logits live) and `(1 - e) / (1 + e)` with
/// `div.rn.f32` for `|z| >= 0.375`. Reuses existing scratch registers (`%f_tmp`, `%f_sc_e`,
/// `%f_sc_den`, `%f_t`, `%p_tmp`).
pub(crate) fn emit_softcap_from_z_f32(
    body: &mut Vec<String>,
    z_reg: &str,
    score_out_reg: &str,
    cap_log2e_reg: &str,
    dcap_out_reg: Option<&str>,
    exact: bool,
) {
    if !exact {
        body.push(format!("tanh.approx.f32 %f_t, {z_reg};"));
        // Rounded on its own (`.rn`), so that no subtraction of the LSE fuses into it.
        body.push(format!("mul.rn.f32 {score_out_reg}, %f_t, {cap_log2e_reg};"));
        if let Some(dcap) = dcap_out_reg {
            body.push(format!("abs.f32 %f_tmp, {z_reg};"));
            body.push("mul.f32 %f_tmp, %f_tmp, 0fc038aa3b;".into()); // -2 * log2(e)
            body.push("ex2.approx.ftz.f32 %f_sc_e, %f_tmp;".into());
            body.push("add.f32 %f_sc_den, %f_sc_e, 0f3f800000;".into()); // 1 + e ∈ [1, 2]
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_sc_den;".into());
            body.push("mul.f32 %f_tmp, %f_tmp, %f_tmp;".into());
            body.push(format!("mul.f32 {dcap}, %f_sc_e, 0f40800000;"));
            body.push(format!("mul.f32 {dcap}, {dcap}, %f_tmp;"));
        }
    } else {
        let c1 = ((-1.0_f64 / 3.0_f64) as f32).to_bits();
        let c2 = ((2.0_f64 / 15.0_f64) as f32).to_bits();
        let c3 = ((-17.0_f64 / 315.0_f64) as f32).to_bits();
        let c4 = ((62.0_f64 / 2835.0_f64) as f32).to_bits();
        let c5 = ((-1382.0_f64 / 155925.0_f64) as f32).to_bits();
        body.push(format!("abs.f32 %f_tmp, {z_reg};"));
        body.push("mul.f32 %f_sc_e, %f_tmp, 0fc038aa3b;".into()); // -2 * log2(e) * |z|
        body.push("ex2.approx.f32 %f_sc_e, %f_sc_e;".into());
        body.push("add.f32 %f_sc_den, %f_sc_e, 0f3f800000;".into()); // 1 + e ∈ [1, 2]
        body.push("div.rn.f32 %f_sc_den, 0f3f800000, %f_sc_den;".into()); // 1 / (1 + e)
        if let Some(dcap) = dcap_out_reg {
            body.push("mul.f32 %f_t, %f_sc_den, %f_sc_den;".into());
            body.push(format!("mul.f32 {dcap}, %f_sc_e, 0f40800000;"));
            body.push(format!("mul.f32 {dcap}, {dcap}, %f_t;"));
        }
        body.push("sub.f32 %f_sc_e, 0f3f800000, %f_sc_e;".into()); // 1 - e
        body.push("mul.f32 %f_t, %f_sc_e, %f_sc_den;".into()); // exp-branch tanh(|z|)
        // Small-|z| (< 0.375) odd Taylor polynomial: a + a^3 * P(a^2), avoiding 1 - e cancellation.
        body.extend([
            "mul.rn.f32 %f_sc_e, %f_tmp, %f_tmp;".into(),
            format!("fma.rn.f32 %f_sc_den, %f_sc_e, 0f{c5:08X}, 0f{c4:08X};"),
            format!("fma.rn.f32 %f_sc_den, %f_sc_den, %f_sc_e, 0f{c3:08X};"),
            format!("fma.rn.f32 %f_sc_den, %f_sc_den, %f_sc_e, 0f{c2:08X};"),
            format!("fma.rn.f32 %f_sc_den, %f_sc_den, %f_sc_e, 0f{c1:08X};"),
            "mul.rn.f32 %f_sc_e, %f_tmp, %f_sc_e;".into(),
            "fma.rn.f32 %f_sc_den, %f_sc_e, %f_sc_den, %f_tmp;".into(),
            "setp.lt.f32 %p_tmp, %f_tmp, 0f3ec00000;".into(),
            "selp.f32 %f_t, %f_sc_den, %f_t, %p_tmp;".into(),
            format!("setp.lt.f32 %p_tmp, {z_reg}, 0f00000000;"),
            "neg.f32 %f_tmp, %f_t;".into(),
            "selp.f32 %f_t, %f_tmp, %f_t, %p_tmp;".into(),
            format!("mul.rn.f32 {score_out_reg}, %f_t, {cap_log2e_reg};"),
        ]);
    }
}

/// Emits `z = sr / cap` of score `sr` (weighed by powers of 2) and `%f_cap` (the cap times `log2(e)`) into `z`, as every
/// prefill forward and backward evaluates it, so that a backward's capped score is its forward's bit for bit: IEEE where
/// the call uses exact softcap (`accurate` or FP32 `precision="highest"`).
pub(crate) fn emit_softcap_z(body: &mut Vec<String>, spec: &AttentionCodegenSpec, sr: &str, z: &str) {
    let div = if exact_softcap(spec) { "div.rn.f32" } else { "div.approx.f32" };
    body.push(format!("{div} {z}, {sr}, %f_cap;"));
}

/// Applies hoisted softcap (`%f_scale_inv_cap`, `%f_cap_log2e` prepared by `emit_softcap_prologue_f32`)
/// to raw dot-product `score_reg`, optionally writing cancellation-free `sech^2(z)` to `dcap_reg`.
pub(super) fn emit_softcap_tanh_f32(
    body: &mut Vec<String>,
    score_reg: &str,
    dcap_reg: Option<&str>,
    accurate: bool,
) {
    body.push(format!("mul.f32 %f_sc_z, {score_reg}, %f_scale_inv_cap;"));
    emit_softcap_from_z_f32(body, "%f_sc_z", score_reg, "%f_cap_log2e", dcap_reg, accurate);
}

pub(super) use crate::codegen::ir::effective_local_swizzle;

impl AttentionCodegenSpec {
    /// The columns a tile holds of the query and key heads (`plan::checked_tile_cols`): the head's, then zeros up to the
    /// products' step, which the loads fill and no store writes back; 0 past `u32`, which no tile takes.
    pub(super) fn head_cols(&self) -> u32 {
        checked_tile_cols(self.dtype, self.head_dim).unwrap_or(0)
    }

    /// The columns a tile holds of the value head, as of the query and key heads (`head_cols`).
    pub(super) fn value_cols(&self) -> u32 {
        checked_tile_cols(self.dtype, self.value_dim).unwrap_or(0)
    }

    /// Whether the call is a backward, of any of its passes.
    pub(super) const fn backward(&self) -> bool {
        !matches!(self.direction, AttentionDirection::Forward)
    }

    /// Whether a CTA holds a tile of queries and walks tiles of keys: a forward, and the backward's pass of the queries'
    /// gradient (`AttentionDirection::BackwardDq`); else it holds a tile of keys and walks tiles of queries.
    pub(super) const fn walks_keys(&self) -> bool {
        matches!(self.direction, AttentionDirection::Forward | AttentionDirection::BackwardDq)
    }

    /// Whether the backward holds the keys' and values' gradients (any but a backward of the queries alone).
    pub(super) const fn makes_key_grads(&self) -> bool {
        matches!(self.direction, AttentionDirection::BackwardDkvDq) && !self.surface.dq_only
    }

    pub(crate) fn single_visit(&self) -> Option<SingleVisit> {
        if !self.backward() || self.uses_cta_group_2 || self.surface.delta || bwd::walk_adds_dq(self) {
            return None;
        }
        SingleVisit::of(self.walks_keys(), self.makes_key_grads(), self.most_tiles(), self.dtype,
            self.block_kv, self.head_cols(), self.value_cols())
    }

    /// Number of CTAs splitting `gqa_ratio` query heads per key tile on a query-walking backward (`1` = unsplit).
    pub const fn bwd_gqa_splits(&self) -> u32 {
        if self.makes_key_grads() && !self.surface.delta && self.surface.gqa_splits > 1 {
            self.surface.gqa_splits
        } else {
            1
        }
    }

    /// Query heads walked sequentially by each CTA on a query-walking backward (`1` when packed across the full GQA group).
    pub(super) const fn bwd_gqa_group(&self) -> u32 {
        if self.packed_heads > 1 {
            self.gqa_ratio / self.packed_heads
        } else {
            let splits = self.bwd_gqa_splits();
            if splits > 1 { self.gqa_ratio / splits } else { self.gqa_ratio }
        }
    }

    /// Whether each tile of keys of a Blackwell backward takes two CTAs (`backward_columns`): one accumulates `dV`, the
    /// other `dK` and `dQ`. A backward of the queries alone or a `cta_group::2` pair holds neither split.
    pub(super) fn splits_key_gradients(&self) -> bool {
        !self.uses_cta_group_2
            && splits_key_tile(self.block_kv, self.head_cols(), self.value_cols(), self.makes_key_grads())
    }

    fn blackwell_pair_bwd_common(&self) -> bool {
        self.direction == AttentionDirection::BackwardDkvDq
            && self.uses_cta_group_2
            && self.cluster_ctas == 2
            && self.block_kv == 128
            && self.dtype == MmaDType::Bf16
            && self.swizzle == SwizzleMode::B128
            && self.head_dim == self.head_cols()
            && self.value_dim == self.value_cols()
            && self.head_dim.is_multiple_of(128)
            && self.value_dim.is_multiple_of(128)
            && self.head_dim <= 256
            && self.value_dim <= 256
            && self.makes_key_grads()
            && !self.surface.delta
            && !self.surface.split_grads
            && !self.surface.bias_grads
            && self.surface.bias.is_none()
            && !self.surface.fill
            && !self.surface.deterministic
            && self.surface.dropout.is_none()
            && self.surface.sinks.is_none()
    }

    /// Whether `self` runs sparse bitmask + optional GQA-packed mode inside `Tcgen05PairedKeys64`.
    pub(super) fn pk64_sparse_bits(&self) -> bool {
        self.surface.separate_dq
            && !self.surface.output_only
            && self.surface.spans.is_some_and(|s| s.bits && s.runs == 1 && !s.ids)
            && !self.varying_key_ids()
    }

    /// Whether `self` uses the Blackwell `cta_group::2` Layout B (`M=128`) 64×128 keys-first
    /// two-pass `dK+dV` backward kernel (`Tcgen05PairedKeys64`, `384t/CTA`, `TURNS = 2`,
    /// `stages >= 2`, `D, Dv ∈ {128, 256}`, with optional `rope_pullback.key`, single-run
    /// `spans.bits`, and GQA `packed_heads`).
    pub fn supports_blackwell_paired_keys64(&self) -> bool {
        if !(self.blackwell_pair_bwd_common()
            && self.block_q == 64
            && self.surface.separate_dq
            && self.stages >= 2)
        {
            return false;
        }
        let spans_ok = self.surface.spans.is_none() || self.pk64_sparse_bits();
        let packed_ok = self.packed_heads <= 1
            || (self.pk64_sparse_bits()
                && self.surface.layout == AttentionLayout::Bshd
                && self.packed_heads == self.gqa_ratio
                && 64u32.is_multiple_of(self.packed_heads)
                && (64 / self.packed_heads) >= 2
                && (64 / self.packed_heads).is_multiple_of(2));
        let rope_ok = self.surface.rope_pullback.is_none() || self.bwd_gqa_splits() <= 1;
        spans_ok && packed_ok && rope_ok
    }

    /// Whether `self` uses a Blackwell `cta_group::2` Layout B (`M=128`) backward kernel
    /// (`128×128` single-pass `pair_bwd` or `64×128` two-pass `Tcgen05PairedKeys64`).
    pub fn supports_blackwell_pair_bwd(&self) -> bool {
        self.supports_blackwell_paired_keys64()
            || (self.blackwell_pair_bwd_common()
                && self.packed_heads <= 1
                && self.surface.rope_pullback.is_none()
                && self.surface.spans.is_none()
                && self.block_q == 128
                && !self.surface.separate_dq
                && (self.stages == 1 || self.stages == 2))
    }

    /// Builds the single-source Blackwell forward layout input shared by `to_isa_request_with_facts`,
    /// `build_blackwell_tcgen05_attn_kernel`, and `cost.rs` ranking.
    pub(super) fn blackwell_fwd_input(
        &self,
        family: NvidiaIsaFamily,
        cta_div: u32,
        threads_per_block: u32,
        facts: NvidiaTargetFacts,
    ) -> BlackwellFwdLayoutInput {
        let multi_tile = if self.surface.cache.is_some() {
            cached_most_tiles(self.walk_mask(), self.tile_tokens(), self.block_kv, self.kv_splits) > 1
        } else {
            !walks_one_key_tile(false, self.walk_mask(), self.tile_tokens(), self.block_kv)
        };
        BlackwellFwdLayoutInput {
            family,
            dtype: self.dtype,
            block_q: self.block_q,
            block_kv: self.block_kv,
            head_cols: self.head_cols(),
            value_cols: self.value_cols(),
            stages: self.stages,
            cta_div,
            threads_per_block,
            multi_tile,
            shares: self.values_share_keys_for(family, cta_div),
            gathers: self.gathers_keys(),
            persistent: self.persistent_decode(),
            has_prologue: self.surface.query_prologue.is_some(),
            has_rounds: self.surface.rounds.is_some(),
            has_codes: self.surface.codes().is_some(),
            has_fill: self.surface.fill,
            has_key_bits: self.surface.spans.is_some_and(|s| s.bits),
            has_key_ids: self.surface.spans.is_some_and(|s| s.ids),
            sparse_meta_surface: supports_fwd_sparse_meta_surface(&self.surface) && !self.varying_key_ids(),
            facts,
        }
    }

    /// Blackwell backward: whether those probabilities take a tile of their own (`owns_probability_tile`).
    pub(super) fn owns_probabilities(&self) -> bool {
        owns_probability_tile(
            NvidiaIsaFamily::BlackwellTcgen05Tmem,
            self.block_kv,
            self.head_cols(),
            self.value_cols(),
            self.makes_key_grads(),
            self.surface.keeps_probabilities(),
        )
    }

    /// The parts of the value head's columns that a forward's CTAs split (`plan::value_parts`), each multiplying the
    /// whole scores by its own: `%r_vpart`, from column `%r_vpart_col` on (`surface::emit_forward_heads`).
    pub(super) fn value_parts(&self) -> u32 {
        value_parts(self.backward(), self.value_cols())
    }

    /// The consumer warpgroups of a Hopper forward whose CTA takes every part of its values
    /// (`plan::hopper_value_warpgroups`): for each 64 rows, the first part's, which scores them, and one for each other part.
    pub(super) fn value_warpgroups(&self) -> Option<u32> {
        let hopper = matches!(self.tile_family(), Ok((NvidiaIsaFamily::HopperWgmmaTma, _)));
        let forward = self.direction == AttentionDirection::Forward;
        hopper_value_warpgroups(hopper && forward, self.values_share_keys(), self.dtype, self.block_q, self.block_kv, self.value_cols())
    }

    /// The CTAs of the grid for each tile of a head's queries: one for each part of the values, or one where the CTA takes
    /// them all (`value_warpgroups`).
    pub(super) fn part_ctas(&self) -> u32 {
        if self.value_warpgroups().is_some() { 1 } else { self.value_parts() }
    }

    /// The columns of the value head's tile that a CTA multiplies by: its part's (`plan::value_part`).
    pub(super) fn value_part(&self) -> u32 {
        value_part(self.backward(), self.value_cols())
    }

    /// The `N` of `P · V` over the CTA's part of the values that `cta_div` CTAs share (`plan::pair_value_cols`), which
    /// the planner holds within `u32`.
    pub(super) fn pv_cols(&self, cta_div: u32) -> u32 {
        plan::pair_value_cols(self.dtype, self.value_part(), cta_div > 1).unwrap_or(0)
    }

    /// Whether the last part of the value head starts before the others' end, so that it ends with the head: its first
    /// columns, which the part before writes, it multiplies but leaves (`%r_vpart_keep`, `surface::emit_forward_heads`).
    pub(super) fn value_parts_overlap(&self) -> bool {
        self.value_parts() * self.value_part() != self.value_cols()
    }

    /// Whether the forward reads its values from the keys' tile, of which they are the leading columns
    /// (`plan::values_share_keys`): its part from the atom of its first column on.
    pub(super) fn values_share_keys(&self) -> bool {
        let Ok((family, cta_div)) = self.tile_family() else { return false };
        self.values_share_keys_for(family, cta_div)
    }

    pub(super) fn values_share_keys_for(&self, family: NvidiaIsaFamily, cta_div: u32) -> bool {
        let forward = self.direction == AttentionDirection::Forward;
        let pv_k = if forward && family == NvidiaIsaFamily::BlackwellTcgen05Tmem {
            align_up(self.block_kv, self.dtype.tcgen05_k())
        } else {
            self.block_kv
        };
        let part_bytes = self.dtype.checked_tile_bytes(self.value_part()).unwrap_or(0);
        let value_bytes = self.dtype.checked_tile_bytes(self.value_cols()).unwrap_or(0);
        let staged = self.surface.staged_key_bytes(self.head_dim, self.value_dim);
        values_share_keys(!forward, self.surface.values_in_key, staged, cta_div, self.block_kv, pv_k, part_bytes, value_bytes)
    }

    /// The heads a forward's grid counts in its third axis, beside the splits of the keys: `[B, S, H, D]`'s query heads,
    /// or key heads where a tile packs a group's query heads; none of `[BH, S, D]`, whose second axis holds them.
    pub(super) fn grid_heads(&self) -> u32 {
        match (self.surface.layout, self.packed_heads > 1) {
            (AttentionLayout::Bhsd, _) => 1,
            (AttentionLayout::Bshd, true) => self.surface.heads / self.gqa_ratio,
            (AttentionLayout::Bshd, false) => self.surface.heads,
        }
    }

    /// The queries of a tile: its rows, over the heads it packs.
    pub(super) fn tile_tokens(&self) -> u32 {
        self.block_q / self.packed_heads.max(1)
    }

    /// Valid query rows loaded into SMEM (`tile_tokens * packed_heads`, `<= block_q`). Strictly less than `block_q`
    /// for non-divisor head packs such as Qwen 28/4 (`packed_heads = 7` inside `block_q = 64` -> `63` valid rows).
    pub(super) fn valid_q_rows(&self) -> u32 {
        self.tile_tokens() * self.packed_heads.max(1)
    }

    /// Number of 16-row Q fragments per warp (`Some(2)` for `128x128 D64` / `128x64 D128` 4-warp,
    /// `Some(1)` for `128x64 D256` 8-warp / `64x64 D256` 4-warp) for Ampere/Ada single-stage split K-then-V forward.
    pub(crate) fn mma_sync_split_kv_frags(&self, family: NvidiaIsaFamily) -> Option<u32> {
        if self.direction != AttentionDirection::Forward
            || self.values_share_keys()
            || !mma_sync_fwd_surface_ok(&self.surface)
        {
            return None;
        }
        mma_sync_fwd_split_kv_frags(
            family,
            self.dtype,
            self.block_q,
            self.block_kv,
            self.head_dim,
            self.head_cols(),
            self.value_dim,
            self.value_cols(),
            self.stages,
            self.cluster_ctas,
            self.uses_cta_group_2,
            self.packed_heads,
            self.kv_splits,
            self.value_parts(),
        )
    }

    /// Whether an Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) `128`-row single-stage forward runs the
    /// FA2 4-warp (`2` 16-row fragments/warp) split K-then-V async schedule (`49 KiB` at `128x128 D64`,
    /// `65 KiB` at `128x64 D128`).
    pub(crate) fn uses_mma_sync_2frag_split_kv(&self, family: NvidiaIsaFamily) -> bool {
        self.mma_sync_split_kv_frags(family) == Some(2)
    }

    /// Whether the forward runs a persistent batch-strided Blackwell `tcgen05` decode loop (`persistent_batch_ctas > 0`).
    pub(super) fn persistent_decode(&self) -> bool {
        self.surface.persistent_batch_ctas > 0
    }

    /// Whether a forward kernel places batch rows on `grid.x` (up to `CUDA_MAX_GRID_X`) and query tiles on `grid.y`
    /// (`<= 65535`): cache decodes whose flattened batch exceeds `65535` (`surface.batch_on_x`).
    pub(super) fn swaps_decode_grid(&self) -> bool {
        matches!(self.direction, AttentionDirection::Forward) && self.surface.batch_on_x
    }

    /// Whether the output (or output-form delta's `O` input) takes the queries' type: a cache's whole call,
    /// as decoding takes it, or a prefill forward / output-form delta with `AttentionSurface::narrow_output`.
    pub(super) fn narrow_output(&self) -> bool {
        self.surface.narrow_output || self.surface.cache.is_some_and(|cache| !cache.partials)
    }

    /// Whether the forward writes its parts of the keys for a merge (`KeyCache::partials`).
    pub(super) fn writes_partials(&self) -> bool {
        self.surface.cache.is_some_and(|cache| cache.partials)
    }

    /// The most tiles that one CTA's loop goes over: the key tiles a block of queries attends to or, backward,
    /// the query tiles that attend to a block of keys, in all heads that share it.
    pub(super) fn most_tiles(&self) -> u32 {
        if self.surface.cache.is_some() {
            return cached_most_tiles(self.walk_mask(), self.tile_tokens(), self.block_kv, self.kv_splits);
        }
        max_walked_tiles_for_mask(
            self.walks_keys(),
            self.walk_mask(),
            self.tile_tokens(),
            self.block_kv,
            self.bwd_gqa_group(),
        )
    }

    /// The most tiles that one CTA's loop goes over: a call that rounds its probabilities walks its keys twice
    /// (`surface::emit_double_walk`).
    pub(super) fn walked_tiles(&self) -> u32 {
        self.most_tiles().saturating_mul(if self.surface.rounds.is_some() { 2 } else { 1 })
    }

    /// O(1) loop-free exact check for `self.walked_tiles() <= 1`, used by Kani-verified
    /// `to_isa_request_with_facts` so symbolic tile dimensions never unwind `max_walked_tiles_for_mask`.
    pub(super) fn walks_at_most_one_tile(&self) -> bool {
        if self.surface.rounds.is_some() {
            return false;
        }
        if self.surface.cache.is_some() {
            return plan::walks_one_cached_tile(
                self.walk_mask(),
                self.tile_tokens(),
                self.block_kv,
                self.kv_splits,
            );
        }
        !mask_may_walk_multiple_tiles(
            self.walks_keys(),
            self.walk_mask(),
            self.tile_tokens(),
            self.block_kv,
            self.bwd_gqa_group(),
        )
    }

    /// Derives exact SMEM, TMEM, and thread budgets through `plan::validate_prefill_tiles` and
    /// `plan::derive_prefill_resources` (single source of truth shared with `derive_attention_plan`).
    /// The tile's family and the CTAs that share it, where its extents are ones the family takes
    /// (`plan::validate_prefill_tiles`): checked before anything walks the tiles.
    pub(super) fn tile_family(&self) -> Result<(NvidiaIsaFamily, u32), IsaLegalityError> {
        let family = products_family(isa_family_for(self.target_sm)?, self.dtype);
        let is_blackwell_dc = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let is_bwd = self.backward();
        if is_bwd && self.uses_cta_group_2 && !(is_blackwell_dc && self.supports_blackwell_pair_bwd()) {
            return Err(IsaLegalityError::CtaGroup2UnsupportedOnTarget);
        }
        let cta_div = if is_blackwell_dc && self.uses_cta_group_2 { 2u32 } else { 1u32 };
        if !self.block_q.is_multiple_of(cta_div) || !self.block_kv.is_multiple_of(cta_div) {
            return Err(self.tile_misaligned());
        }
        // A head's columns go 16 bytes at a time, which a load fills past the head with zeros (`head_cols`).
        let unit = 16 / self.dtype.checked_tile_bytes(1).unwrap_or(2);
        if !self.head_dim.is_multiple_of(unit) || !self.value_dim.is_multiple_of(unit) {
            return Err(self.tile_misaligned());
        }
        validate_prefill_tiles(
            family,
            is_bwd,
            self.dtype,
            self.block_q / cta_div,
            self.block_kv,
            self.head_cols(),
            self.value_cols(),
            self.uses_cta_group_2,
        )
        .map_err(|err| self.plan_error(err))?;
        Ok((family, cta_div))
    }

    fn tile_misaligned(&self) -> IsaLegalityError {
        IsaLegalityError::TileAlignmentInvalid { tile_m: self.block_q, tile_n: self.block_kv, tile_k: self.head_cols() }
    }

    /// A planner's refusal as the legalizer states it.
    fn plan_error(&self, err: AttentionPlanError) -> IsaLegalityError {
        match err {
            AttentionPlanError::UnsupportedDTypeOnTarget => IsaLegalityError::UnsupportedDTypeForTarget,
            AttentionPlanError::TmemBudgetExceeded => IsaLegalityError::TmemExceedsBudget { need: 513, max: 512 },
            AttentionPlanError::SmemBudgetExceeded => IsaLegalityError::ArithmeticOverflow,
            AttentionPlanError::Legalize(e) => e,
            _ => self.tile_misaligned(),
        }
    }

    pub fn to_isa_request(&self) -> Result<(IsaRequest, u32, u32, u32, bool), IsaLegalityError> {
        let facts = NvidiaTargetFacts::for_sm(self.target_sm)?;
        self.to_isa_request_with_facts(facts)
    }

    pub fn to_isa_request_with_facts(
        &self,
        facts: NvidiaTargetFacts,
    ) -> Result<(IsaRequest, u32, u32, u32, bool), IsaLegalityError> {
        let (family, cta_div) = self.tile_family()?;
        let is_blackwell_dc = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let is_bwd = self.backward();
        let local_q = self.block_q / cta_div;
        let local_dv = self.pv_cols(cta_div) / cta_div;
        let bwd_hdr_extra = |threads: u32| -> u32 {
            if is_bwd && !self.uses_cta_group_2 && (self.surface.spans.is_some() || self.surface.bias_grads) {
                let base_hdr = align_up(self.stages.saturating_mul(16).saturating_add(288), 1024);
                let actual_hdr = bwd::bwd_header_bytes(self, family, threads);
                actual_hdr.saturating_sub(base_hdr)
            } else {
                0
            }
        };
        let hopper_hdr_extra = if is_bwd && matches!(family, NvidiaIsaFamily::HopperWgmmaTma) {
            let wide = plan::wide_heads(self.dtype, self.head_cols(), self.value_cols());
            let threads = 128 * (1 + plan::hopper_bwd_consumers(self.walks_keys(), wide, self.block_q, self.block_kv));
            bwd_hdr_extra(threads)
        } else {
            0
        };
        let mut res = derive_prefill_resources(PrefillTileConfig {
            family,
            is_bwd,
            dtype: self.dtype,
            block_q: self.block_q,
            block_kv: self.block_kv,
            head_dim: self.head_cols(),
            value_dim: self.value_cols(),
            stages: self.stages,
            cta_div,
            one_tile: output_over_scores(is_bwd, self.walk_mask(), (self.block_q, self.block_kv), &self.surface),
            one_walk_tile: self.walks_at_most_one_tile(),
            walks_keys: is_bwd && self.walks_keys(),
            key_grads: self.makes_key_grads(),
            query_grads: !self.surface.delta,
            adds_query_grads: is_bwd && bwd::walk_adds_dq(self),
            keeps_probabilities: self.surface.keeps_probabilities(),
            staged_key_bytes: self.surface.staged_key_bytes(self.head_dim, self.value_dim),
            values_in_key: self.surface.values_in_key,
            split_grads: self.surface.split_grads,
            ordered_band: is_bwd && !self.walks_keys() && self.surface.orders_band_grads(),
            max_smem_bytes: facts.max_smem_bytes.saturating_sub(hopper_hdr_extra),
        })
        .map_err(|err| self.plan_error(err))?;
        if is_blackwell_dc && let Some(single) = self.single_visit() {
            res.tmem_columns = single.columns;
        }
        let mut is_pk64 = false;
        if is_bwd && is_blackwell_dc && self.uses_cta_group_2 {
            if let Some(pk64_smem) = bwd::blackwell_bwd_paired_keys64_for(self, facts.max_smem_bytes) {
                res.smem_bytes = pk64_smem;
                res.threads_per_block = 384;
                is_pk64 = true;
            } else if let Some(pair_smem) = bwd::blackwell_pair_64q_smem_for(self, facts.max_smem_bytes) {
                res.smem_bytes = pair_smem;
                res.tmem_columns = 512;
                res.threads_per_block = 384;
            } else if bwd::blackwell_pair_bwd_ws_3wg(self) {
                res.threads_per_block = 384;
            }
        } else if is_bwd && is_blackwell_dc && !self.uses_cta_group_2 {
            if let Some(kf_smem) = bwd::blackwell_bwd_keys_first_for(self, facts.max_smem_bytes) {
                res.smem_bytes = kf_smem;
                res.tmem_columns = 512;
                res.threads_per_block = 512;
            } else if let Some((ws_dq_smem, ws_dq_tmem)) = bwd::blackwell_ws_dq_for(self, facts.max_smem_bytes) {
                res.smem_bytes = ws_dq_smem;
                res.tmem_columns = ws_dq_tmem;
                res.threads_per_block = 256;
            } else {
                let adds_dq = bwd::walk_adds_dq(self);
                let single = self.single_visit().is_some();
                let multi_tile = mask_may_walk_multiple_tiles(
                    self.walks_keys(),
                    self.walk_mask(),
                    self.tile_tokens(),
                    self.block_kv,
                    self.bwd_gqa_group(),
                );
                res.tmem_columns = blackwell_bwd_wide_tmem(
                    family,
                    self.walks_keys(),
                    self.uses_cta_group_2,
                    self.block_kv,
                    self.head_cols(),
                    self.value_cols(),
                    self.makes_key_grads(),
                    self.surface.delta,
                    self.surface.split_grads,
                    single,
                    multi_tile,
                    res.tmem_columns,
                    res.smem_bytes,
                    facts.max_smem_bytes,
                );
                if let Some(asym_smem) = blackwell_bwd_asym_q_ring(
                    family,
                    self.walks_keys(),
                    self.uses_cta_group_2,
                    self.dtype,
                    self.block_q,
                    self.block_kv,
                    self.head_cols(),
                    self.value_cols(),
                    self.stages,
                    self.makes_key_grads(),
                    adds_dq,
                    self.surface.delta,
                    self.surface.split_grads,
                    self.surface.bias_grads,
                    self.surface.spans.is_some(),
                    multi_tile,
                    res.tmem_columns,
                    res.smem_bytes,
                    facts.max_smem_bytes,
                ) {
                    res.smem_bytes = asym_smem;
                }
            }
        } else if is_bwd
            && matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
            && let Some(h256_smem) = bwd::hopper_fa3_d256_smem_for(self, facts.max_smem_bytes)
        {
            res.smem_bytes = h256_smem;
            res.threads_per_block = 384;
        }
        if self.persistent_decode() {
            // 4 softmax warps (WG0) + 4 dedicated producer/MMA warps (WG1: Q, K, V, MMA) with zero warp divergence.
            res.threads_per_block = 256;
            let input = self.blackwell_fwd_input(family, cta_div, res.threads_per_block, facts);
            res.smem_bytes = blackwell_fwd_choice(input)
                .ok_or(IsaLegalityError::ArithmeticOverflow)?
                .smem_bytes;
        } else if !is_bwd && is_blackwell_dc {
            let input = self.blackwell_fwd_input(family, cta_div, res.threads_per_block, facts);
            if let Some(choice) = blackwell_fwd_choice(input) {
                res.smem_bytes = choice.smem_bytes;
                res.threads_per_block = choice.threads_per_block;
            }
            // When a 1-consumer Blackwell forward CTA (`192` threads) has exact 2-CTA/SM residency
            // in SMEM + TMEM with `block_kv <= 64`, round the producer group to a full warpgroup
            // (`256` threads) so `setmaxnreg (40, 208)` + `.minnctapersm 2` sustains 2 CTAs/SM.
            if plan::blackwell_fwd_promote_2cta_threads(
                facts,
                cta_div,
                self.block_kv,
                res.threads_per_block,
                res.tmem_columns,
                res.smem_bytes,
            ) == 256
            {
                let input256 = self.blackwell_fwd_input(family, cta_div, 256, facts);
                let smem256 = if let Some(choice256) = blackwell_fwd_choice(input256) {
                    Some(choice256.smem_bytes)
                } else if let (Some(base192), Some(base256)) = (
                    BlackwellFwdSmem::try_of_input(input, false, false),
                    BlackwellFwdSmem::try_of_input(input256, false, false),
                ) {
                    res.smem_bytes
                        .checked_add(base256.total_smem.saturating_sub(base192.total_smem))
                } else {
                    None
                };
                if let Some(smem256) = smem256
                    && plan::blackwell_fwd_promote_2cta_threads(
                        facts,
                        cta_div,
                        self.block_kv,
                        res.threads_per_block,
                        res.tmem_columns,
                        smem256,
                    ) == 256
                {
                    res.threads_per_block = 256;
                    res.smem_bytes = smem256;
                }
            }
        } else {
            if !is_bwd
                && matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma)
                && self.block_q == 128
                && self.stages == 1
                && !self.uses_mma_sync_2frag_split_kv(family)
            {
                res.threads_per_block = 256;
            }
            let hdr_extra = bwd_hdr_extra(res.threads_per_block);
            if hdr_extra > 0 {
                res.smem_bytes = res
                    .smem_bytes
                    .checked_add(hdr_extra)
                    .ok_or(IsaLegalityError::ArithmeticOverflow)?;
            }
        }
        let uses_tma = target_supports_tma(self.target_sm);
        if uses_tma {
            check_tma_swizzle_row(self.target_sm, self.dtype, self.head_cols(), self.swizzle)?;
            if is_blackwell_dc || is_bwd {
                let p_swz = effective_local_swizzle(self.dtype, res.pv_k, self.swizzle);
                check_tma_swizzle_row(self.target_sm, self.dtype, res.pv_k, p_swz)?;
            }
            let v_swz = effective_local_swizzle(self.dtype, local_dv, self.swizzle);
            check_tma_swizzle_row(self.target_sm, self.dtype, local_dv, v_swz)?;
        }
        // A delta call's walk stages neither `P` nor `dS` (`plan::compute_prefill_smem_for_cfg`, of `query_grads`).
        let smem_bytes = res.smem_bytes;
        // A Blackwell forward issues a product of 128 rows a softmax warpgroup (both CTAs' rows in a pair);
        // `Tcgen05PairedKeys64` contracts `M = block_kv` (`128`) × `N = block_q` (`64`) under `cta_group::2`.
        let (tile_m, tile_n) = if is_blackwell_dc && !is_bwd {
            (self.block_q / blackwell_prefill_consumers(local_q), self.block_kv)
        } else if is_pk64 {
            (self.block_kv, self.block_q)
        } else {
            (self.block_q, self.block_kv)
        };
        let req = IsaRequest {
            target_sm: self.target_sm,
            mma_dtype: self.dtype,
            tile_m,
            tile_n,
            tile_k: self.head_cols(),
            stages: self.stages,
            smem_bytes,
            tmem_columns: res.tmem_columns,
            threads_per_block: res.threads_per_block,
            cluster_ctas: self.cluster_ctas,
            allow_nonportable_cluster: self.allow_nonportable_cluster,
            uses_tma,
            uses_mma: true,
            uses_cta_group_2: self.uses_cta_group_2,
            uses_clc: false,
            uses_pdl: self.uses_pdl,
        };
        Ok((
            req,
            smem_bytes,
            res.tmem_columns,
            res.threads_per_block,
            uses_tma,
        ))
    }
}

/// Whether `rope` turns pairs of a head `head_dim` wide: of its channels, whole groups of four pairs (a pullback turns
/// four at a time, 16 bytes of each side), at least one.
fn rope_fits(rope: surface::Rope, head_dim: u32) -> bool {
    rope.rotary_dim >= 8 && rope.rotary_dim.is_multiple_of(8) && rope.rotary_dim <= head_dim
}

/// The facts of a device as attention's products in `dtype` take it (`NvidiaTargetFacts::family`, `products_family`).
pub const fn products_facts(facts: NvidiaTargetFacts, dtype: MmaDType) -> NvidiaTargetFacts {
    NvidiaTargetFacts { family: products_family(facts.family, dtype), ..facts }
}

/// The family whose products attention issues in `dtype` on a target of the `native` family: TF32 on `mma.sync`, its tiles
/// loaded by TMA, where the target's own are `wgmma` or `tcgen05`. `P · V` reads the values MN-major, which `wgmma` takes
/// in TF32 not at all and `tcgen05` only swizzled 128 bytes in atoms of 32 (PTX ISA 9.7.18.10, CUTLASS's `MmaTF32Op`), a
/// layout no tensor map XLA encodes gives.
pub const fn products_family(native: NvidiaIsaFamily, dtype: MmaDType) -> NvidiaIsaFamily {
    match (native, dtype) {
        (NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem, MmaDType::Tf32) => {
            NvidiaIsaFamily::BlackwellConsumerMmaTma
        }
        (family, _) => family,
    }
}

/// Derives the launch plan of `req` on the device `facts` describe, as attention's products in its type take it
/// (`products_facts`).
pub fn derive_attention_plan(
    req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    plan::derive_attention_plan(req, products_facts(facts, req.dtype))
}

/// Legalizes `spec` for its target's facts and emits native FlashAttention PTX.
pub fn emit_attention_ptx(
    spec: &AttentionCodegenSpec,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_attention_ptx_with_facts(spec, facts)
}

/// Emits FlashAttention PTX planned for the device `facts` describe.
/// Emission-free Stage 4 prefill attention plan carrying legalized ISA metadata and formal ABI.
#[derive(Debug, Clone)]
pub struct PlannedAttentionKernel {
    pub isa_plan: LegalizedIsaPlan,
    pub formal_abi: crate::codegen::abi::FormalKernelAbi,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub uses_tma: bool,
    pub normalized_spec: AttentionCodegenSpec,
    samples: crate::codegen::inst::AuditSamples,
    tiled_exec: Option<crate::codegen::cute::schedule::attention::PlannedTiledSchedule>,
}

impl PlannedAttentionKernel {
    /// Converts this legalized attention kernel plan into the cost-model's [`AttentionLaunchPlan`]
    /// using the exact normalized tile extents, SMEM/TMEM budgets, and cluster geometry.
    pub fn to_launch_plan(&self) -> AttentionLaunchPlan {
        let norm = &self.normalized_spec;
        let output_delta = norm.surface.delta && !norm.delta_walks();
        let packed = norm.packed_heads.max(1);
        AttentionLaunchPlan {
            family: self.isa_plan.family,
            block_q: norm.block_q,
            block_kv: if output_delta { norm.block_kv.min(norm.block_q) } else { norm.block_kv },
            head_dim: norm.head_cols(),
            value_dim: norm.value_cols(),
            gqa_ratio: norm.gqa_ratio,
            gqa_packed_q: packed > 1,
            gqa_group_tile: packed,
            uses_tensor_core: !output_delta || norm.surface.accurate,
            stages: if output_delta { 1 } else { norm.stages },
            cluster_ctas: if output_delta { 1 } else { norm.cluster_ctas },
            uses_cta_group_2: !output_delta && norm.uses_cta_group_2,
            threads_per_block: self.threads_per_block,
            smem_bytes: self.smem_bytes,
            tmem_columns: self.tmem_columns,
            kv_splits: norm.kv_splits,
            page_size: norm.surface.cache.and_then(|c| c.pages).map_or(0, |p| p.size),
            swizzle: norm.swizzle,
        }
    }
}

/// Tensor memory when there is no live accumulator coming from an
/// earlier tile. In the dQ pass S and dP occupy the beginning of
/// memory. The packed dS replaces S in order as each chunk is read,
/// then dQ starts past dS. The other pass moves dS to shared memory
/// before dK reuses S and dP. On an unsplit CTA dV can already be
/// running, so these columns must fit before it.
pub(crate) struct SingleVisit {
    pub columns: u32,
    pub(crate) dq: u32,
}

impl SingleVisit {
    pub(crate) fn of(
        walks_keys: bool, key_grads: bool, visits: u32, dtype: MmaDType, kv: u32, d: u32, v: u32,
    ) -> Option<Self> {
        if visits != 1 { return None; }
        let (dq, live) = if walks_keys {
            let packed = plan::dq_packs_ds_in_tmem(NvidiaIsaFamily::BlackwellTcgen05Tmem, dtype, kv, d);
            let start = if packed { kv * dtype.element_bits() / 32 } else { 0 };
            (start, (2 * kv).max(start + d))
        } else if key_grads && kv <= d {
            (0, if splits_key_tile(kv, d, v, true) { d.max(v) } else { d + v })
        } else {
            return None;
        };
        Some(Self { columns: live.next_power_of_two().max(32), dq })
    }
}

/// Tile-level eligibility for Blackwell `tcgen05` persistent batch-strided cache decode (`stages >= 3`,
/// single-consumer `64`-row tile, page-aligned TMA loads, split `2×Q + stages×K + (stages-1)×V` ring fitting
/// within the single-CTA SMEM budget via `q_bytes <= v_stride`).
#[allow(clippy::too_many_arguments)]
pub fn persistent_blackwell_decode_tile_fits(
    family: NvidiaIsaFamily,
    cta_div: u32,
    dtype: MmaDType,
    page_size: u32,
    values_in_key: bool,
    staged_key_bytes: u32,
    block_q: u32,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
    stages: u32,
    kv_splits: u32,
) -> bool {
    let gathers = staged_key_bytes > 0 || !decode_pages_line_up(page_size, block_kv);
    let pv_k = align_up(block_kv, dtype.tcgen05_k());
    let q_bytes = align_up(dtype.checked_tile_bytes(block_q * head_cols).unwrap_or(u32::MAX), 1024);
    let v_stride = align_up(dtype.checked_tile_bytes(pv_k * value_cols).unwrap_or(0), 1024);
    family == NvidiaIsaFamily::BlackwellTcgen05Tmem
        && cta_div == 1
        && !values_in_key
        && kv_splits == 1
        && value_parts(false, value_cols) == 1
        && blackwell_prefill_consumers(block_q) == 1
        && !gathers
        && stages >= 3
        && q_bytes <= v_stride
}

/// Surface-level eligibility for Blackwell `tcgen05` persistent batch-strided cache decode (independent of tile/stage).
pub fn supports_persistent_blackwell_decode_surface(surface: &AttentionSurface) -> bool {
    let writes_partials = surface.cache.is_some_and(|cache| cache.partials);
    surface.layout == AttentionLayout::Bshd
        && surface.cache.is_some()
        && !writes_partials
        && !surface.values_in_key
        && surface.codes().is_none()
        && surface.spans.is_none()
        && surface.sinks.is_none()
        && surface.carried.is_none()
        && surface.bias.is_none()
        && surface.gate.is_none()
        && surface.query_prologue.is_none()
        && surface.rounds.is_none()
        && !surface.fill
        && !surface.quantized()
        && surface.dropout.is_none()
        && !surface.batch_on_x
}

/// Single source of truth for whether a Blackwell `tcgen05` cache-decode configuration is eligible for
/// persistent batch-strided execution (`AttentionSurface::persistent_batch_ctas > 0`) with a split
/// `2×Q + stages×K + (stages-1)×V` ring fitting within the single-CTA planned SMEM budget (`q_bytes <= v_stride`).
#[allow(clippy::too_many_arguments)]
pub fn supports_persistent_blackwell_decode_cfg(
    family: NvidiaIsaFamily,
    cta_div: u32,
    dtype: MmaDType,
    surface: &AttentionSurface,
    block_q: u32,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
    stages: u32,
    kv_splits: u32,
) -> bool {
    let page_size = surface.cache.and_then(|c| c.pages).map_or(0, |p| p.size);
    let staged_key_bytes = u32::from(surface.codes().is_some());
    supports_persistent_blackwell_decode_surface(surface)
        && persistent_blackwell_decode_tile_fits(
            family,
            cta_div,
            dtype,
            page_size,
            surface.values_in_key,
            staged_key_bytes,
            block_q,
            block_kv,
            head_cols,
            value_cols,
            stages,
            kv_splits,
        )
}

/// Whether `spec` is eligible for Blackwell `tcgen05` persistent batch-strided cache decode.
pub fn supports_persistent_blackwell_decode(spec: &AttentionCodegenSpec) -> bool {
    let Ok((family, cta_div)) = spec.tile_family() else {
        return false;
    };
    spec.direction == AttentionDirection::Forward
        && !spec.uses_cta_group_2
        && spec.cluster_ctas == 1
        && supports_persistent_blackwell_decode_cfg(
            family,
            cta_div,
            spec.dtype,
            &spec.surface,
            spec.block_q,
            spec.block_kv,
            spec.head_cols(),
            spec.value_cols(),
            spec.stages,
            spec.kv_splits,
        )
}

pub fn plan_attention_with_facts(
    spec: &AttentionCodegenSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, EmitError<AttentionPlanError>> {
    let facts = products_facts(facts, spec.dtype);
    if spec.gqa_ratio == 0 || spec.gqa_ratio > u16::MAX as u32 {
        return Err(AttentionPlanError::InvalidGqaRatio.into());
    }
    if matches!(spec.mask, AttentionMask::SlidingWindow { window_size: 0 }) {
        return Err(AttentionPlanError::InvalidWindowSize.into());
    }
    let surface = spec.surface;
    let forward = spec.direction == AttentionDirection::Forward;
    // Where operands give each batch row its own, a batch row holds whole groups of query heads, so the rows of one key
    // head share them. The ABI states heads in its 16-bit factors.
    if surface.heads == 0
        || surface.heads > u32::from(u16::MAX)
        || spec.reads_rows() && !surface.heads.is_multiple_of(spec.gqa_ratio)
    {
        return Err(AttentionPlanError::InvalidGqaRatio.into());
    }
    // A forward's grid holds the heads (key heads where a tile packs a group's) times the splits of the keys and the parts
    // of the values in its third axis, within CUDA's.
    let grid_z = u64::from(spec.grid_heads()) * u64::from(spec.kv_splits) * u64::from(spec.part_ctas());
    if forward && grid_z > u64::from(CUDA_MAX_GRID_YZ) {
        return Err(AttentionPlanError::InvalidSplitCount.into());
    }
    // A tile packs whole groups of a key head's query heads, of the rows a model's projections lay out, by itself; a cache
    // and splits belong to a forward, whose partials take no fill's tail.
    let packed = spec.packed_heads.max(1);
    let gqa_packs = spec.gqa_ratio.is_multiple_of(packed) && spec.block_q >= packed;
    let bwd_packed_ok = !forward
        && matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && packed == spec.gqa_ratio
        && spec.block_q.is_multiple_of(packed)
        && bwd::two_passes(&surface)
        && !surface.delta
        && !surface.dq_only
        && !surface.bias_grads
        && surface.bias.is_none()
        && !surface.deterministic
        && surface.dropout.is_none()
        && !surface.fill
        && !surface.split_grads
        && surface.gqa_splits <= 1
        && !spec.varying_key_ids()
        && (!spec.uses_cta_group_2 || spec.supports_blackwell_paired_keys64());
    if surface.spans.is_some_and(|spans| spans.runs == 0)
        || !surface::valid_key_id_heads(surface.spans, surface.key_id_heads, surface.heads)
        || surface.output_only && (forward || surface.delta || surface.fill)
        || surface.precomputed_support && (forward || !surface.needs_precomputed_support(spec.walk_mask()))
        || packed > 1
            && (!gqa_packs
                || surface.layout != AttentionLayout::Bshd
                || (spec.uses_cta_group_2 && (forward || !bwd_packed_ok))
                || (!forward && !bwd_packed_ok))
        || surface.cache.is_some() && (!forward || spec.uses_cta_group_2 || spec.cluster_ctas > 1)
        || surface.batch_on_x && (!forward || surface.cache.is_none())
        || surface.persistent_batch_ctas > 0
            && (surface.persistent_batch_ctas > CUDA_MAX_GRID_YZ || !supports_persistent_blackwell_decode(spec))
        || surface.narrow_output
            && (!(forward && !spec.writes_partials() || surface.delta && !surface.delta_products)
                || !matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16))
        || spec.kv_splits == 0
        || spec.kv_splits > 1 && !spec.writes_partials()
        || spec.writes_partials() && (surface.fill || surface.starts_with_state())
        // A rounded call's codes take each row's peak over all its keys, which no split of them sees.
        || spec.kv_splits > 1 && surface.rounds.is_some()
        // The ABI ties the operands along a pool's keys to its table by the page's size, a 16-bit factor.
        || surface.cache.is_some_and(|cache| cache.pages.is_some_and(|pages| pages.size == 0 || pages.size > u32::from(u16::MAX)))
        || surface.values_in_key && spec.value_dim > spec.head_dim
        || surface.dq_only && forward
        || surface.starts_with_state() && !forward
        // A delta call makes `D` alone: a backward's walk of `dQ`'s rows, no gradient of the keys or the bias.
        || surface.delta && (forward || !surface.dq_only || surface.bias_grads)
        // The products form is a delta call's, and a dropout's `D` takes its draws, which only the walk's products see.
        || surface.delta_products && !surface.delta
        || surface.delta && surface.dropout.is_some() && !surface.delta_products
        || matches!(surface.bias, Some(Bias::Band { width: 0, .. }))
        || matches!(surface.bias, Some(Bias::Band { bf16: true, .. })) && surface.bias_grads
        || surface.bias_grads && (forward || surface.bias.is_none())
        // A quantized call's forward alone; its rounded weights are every key's, which no dropout takes, a bound below
        // 1 would round every weight to nothing, and every code has to stay exact through the product with the values.
        || surface.quantized() && !forward
        || surface.rounds.is_some_and(|rounds| {
            let bound = f32::from_bits(rounds.bound);
            surface.dropout.is_some() || !(bound.is_finite() && bound >= 1.0) || !rounds.codes_exact_in(spec.dtype)
        })
        // A gate is a whole forward's (a split call's merge takes it) or its output-form delta call's; its scale is finite.
        // A products-form delta walks the output gradient through the gate that a gated delta call returns.
        || surface.gate.is_some_and(|gate| {
            !(forward && !spec.writes_partials() || surface.delta && !surface.delta_products)
                || gate.keeps_ungated && !forward
                || !f32::from_bits(gate.scale).is_finite()
        })
        // A query prologue is a forward's, which returns what it multiplied only where one launch makes the output.
        || surface.query_prologue.is_some_and(|prologue| {
            !forward
                || prologue.keeps && spec.writes_partials()
                || prologue.norm_eps.is_some_and(|eps| f32::from_bits(eps).is_nan() || f32::from_bits(eps) < 0.0)
                || prologue.rope.is_some_and(|rope| !rope_fits(rope, spec.head_dim))
        })
        // A pullback of rotations is a backward's of its gradients.
        || surface.rope_pullback.is_some_and(|back| {
            forward || surface.delta || !(back.query || back.key) || back.key && surface.dq_only || !rope_fits(back.rope, spec.head_dim)
        })
        || surface.deterministic && forward
        // A call of two passes makes the queries' gradient alone by its walk of the keys (`bwd::two_passes`),
        // unless it also computes bias gradients (whose column/point terms still require the key walk).
        || spec.direction == AttentionDirection::BackwardDkvDq && surface.dq_only && bwd::two_passes(&surface) && !surface.bias_grads
        // The pass of the queries' gradient makes `dQ`, not a delta call's `D`. Of the call's surface it makes what the
        // queries' rows take whole: `dQ` turned back by the queries' rotations, and of the bias's gradient a separable
        // bias's rows' sums; the walk of the queries of the call's two passes makes the rest (`bwd::two_passes`).
        || spec.direction == AttentionDirection::BackwardDq && (surface.dq_only || surface.delta)
        // Rows the batch rows choose and a table of pages each say where a row's keys lie; a cache takes one.
        || surface.cache.is_some_and(|cache| cache.sources && cache.pages.is_some())
        // The query prologue's and pullback's loads and stores are of 16-bit elements; gates carry their own
        // `bf16`/`f16`/`f32` dtype independently, and a delta call reads 16-bit elements or fp32 words (`deltas_take`).
        || !passes_take(spec.dtype) && (surface.query_prologue.is_some() || surface.rope_pullback.is_some())
        || surface.delta && !deltas_take(spec.dtype)
        // An output gradient in fp32 is a backward's beside 16-bit operands, whose products take its halves.
        || surface.split_grads && (forward || !passes_take(spec.dtype))
        // A cache of codes takes them into queries of 16 bits, block scales in whole blocks of 32 columns, and scales of no
        // other quantized form.
        || surface.codes().is_some_and(|codes| {
            !matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16)
                || surface.quantized()
                || codes.scales == CodeScales::Block32 && !(spec.head_dim.is_multiple_of(32) && spec.value_dim.is_multiple_of(32))
                // A row of codes lands 16 of them a copy, its rows 16 bytes apart.
                || !(spec.head_dim.is_multiple_of(16) && spec.value_dim.is_multiple_of(16))
        })
    {
        return Err(AttentionPlanError::InvalidDimensions.into());
    }
    // A stage that no tile can reach would only take up shared memory. Values in the keys come through the keys' one map
    // (XLA binds a buffer once), so the queries and keys take the swizzle that fits the values a CTA reads.
    // The tiles' extents first: a window's count of tiles walks them.
    spec.tile_family().map_err(AttentionPlanError::Legalize)?;
    let cta_div = if spec.uses_cta_group_2 && forward { 2 } else { 1 };
    let swizzle = normalize_prefill_swizzle(
        spec.dtype,
        !forward,
        spec.value_cols(),
        cta_div,
        surface.values_in_key,
        spec.swizzle,
    );
    if !bwd::supports_gqa_splits_surface(spec) {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    // Packed heads of none are one, as every emitter reads them. Persistent decode rings carry tiles across batch
    // items, so their stage depth is preserved even when one item's window walks a single tile (`window_size == 1`).
    let normalized_spec = AttentionCodegenSpec {
        stages: if spec.persistent_decode() { spec.stages } else { spec.stages.min(spec.most_tiles()) },
        swizzle,
        packed_heads: packed,
        ..spec.clone()
    };
    if normalized_spec.backward()
        && normalized_spec.cluster_ctas > 1
        && !(matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && normalized_spec.supports_blackwell_pair_bwd())
    {
        return Err(AttentionPlanError::Legalize(
            IsaLegalityError::ClusterExceedsHardwareLimit {
                ctas: normalized_spec.cluster_ctas,
                max: 1,
            },
        )
        .into());
    }
    // A delta call of the output form makes `D` from `O` on a 128-thread non-TMA forward-shaped grid, a kernel of its
    // own whose resources alone it takes (`plan::output_delta_resources`).
    if normalized_spec.surface.delta && !normalized_spec.delta_walks() {
        use crate::codegen::abi::GridDimRule;

        let (family, _) = normalized_spec.tile_family().map_err(AttentionPlanError::Legalize)?;
        let resources = output_delta_resources(
            family,
            normalized_spec.dtype,
            normalized_spec.block_q,
            normalized_spec.block_kv,
            normalized_spec.value_cols(),
            normalized_spec.surface.split_grads,
            normalized_spec.surface.accurate,
        )?;
        let (delta_smem, delta_tmem, delta_threads) =
            (resources.smem_bytes, resources.tmem_columns, resources.threads_per_block);
        let delta_req = IsaRequest {
            target_sm: normalized_spec.target_sm,
            mma_dtype: normalized_spec.dtype,
            tile_m: normalized_spec.block_q,
            tile_n: normalized_spec.block_kv.min(normalized_spec.block_q),
            tile_k: normalized_spec.value_cols(),
            stages: 1,
            smem_bytes: delta_smem,
            tmem_columns: delta_tmem,
            threads_per_block: delta_threads,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_tma: false,
            uses_mma: normalized_spec.surface.accurate,
            uses_cta_group_2: false,
            uses_clc: false,
            uses_pdl: normalized_spec.uses_pdl,
        };
        let delta_plan = legalize_nvidia_request_with_facts(delta_req, facts)
            .map_err(AttentionPlanError::Legalize)?;
        let (mut formal_abi, samples) =
            build_attention_formal_abi(&normalized_spec, &delta_plan, delta_smem, delta_threads, false, None)
                .map_err(EmitError::<AttentionPlanError>::Internal)?;
        let heads = if normalized_spec.surface.layout == AttentionLayout::Bshd {
            normalized_spec.surface.heads
        } else {
            1
        };
        formal_abi.grid_rules = [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: normalized_spec.block_q, mul: 1 },
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(heads),
        ];
        return Ok(PlannedAttentionKernel {
            isa_plan: delta_plan,
            formal_abi,
            smem_bytes: delta_smem,
            tmem_columns: delta_tmem,
            threads_per_block: delta_threads,
            uses_tma: false,
            normalized_spec,
            samples,
            tiled_exec: None,
            tiled: None,
        });
    }
    let (req, smem_bytes, tmem_columns, threads_per_block, uses_tma) =
        normalized_spec.to_isa_request_with_facts(facts).map_err(AttentionPlanError::Legalize)?;
    let plan = legalize_nvidia_request_with_facts(req, facts).map_err(AttentionPlanError::Legalize)?;
    if !bwd::supports_gqa_splits_geometry(&normalized_spec, plan.family, threads_per_block, uses_tma) {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    if !forward
        && bwd::walk_adds_dq(&normalized_spec)
        && !bwd::single_pass_query_rope_supported(&normalized_spec, plan.family, threads_per_block)
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    let pv_k = if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(normalized_spec.direction, AttentionDirection::Forward)
    {
        align_up(normalized_spec.block_kv, normalized_spec.dtype.tcgen05_k())
    } else {
        normalized_spec.block_kv
    };
    let pv_req = IsaRequest {
        tile_n: normalized_spec.pv_cols(plan.cta_group_size),
        tile_k: pv_k,
        ..req
    };
    legalize_nvidia_request_with_facts(pv_req, facts).map_err(AttentionPlanError::Legalize)?;
    if normalized_spec.makes_key_grads() {
        for width in [normalized_spec.head_cols(), normalized_spec.value_cols()] {
            let dk_dv_req = IsaRequest {
                tile_m: normalized_spec.block_kv,
                tile_n: width,
                tile_k: normalized_spec.block_q,
                ..req
            };
            legalize_nvidia_request_with_facts(dk_dv_req, facts)
                .map_err(AttentionPlanError::Legalize)?;
        }
    }
    let tiled_exec = programs::plan_tiled_exec_program(&normalized_spec, plan.family, facts, smem_bytes);
    let smem_bytes = tiled_exec
        .as_ref()
        .map(|t| t.smem_bytes)
        .unwrap_or(smem_bytes);
    let tma_boxes = tiled_exec.as_ref().map(|t| t.tma_boxes);
    let (formal_abi, samples) = build_attention_formal_abi(
        &normalized_spec,
        &plan,
        smem_bytes,
        threads_per_block,
        uses_tma,
        tma_boxes,
    )
    .map_err(EmitError::<AttentionPlanError>::Internal)?;
    Ok(PlannedAttentionKernel {
        isa_plan: plan,
        formal_abi,
        smem_bytes,
        tmem_columns,
        threads_per_block,
        uses_tma,
        normalized_spec,
        samples,
        tiled_exec,
    })
}

pub fn emit_attention_ptx_with_facts(
    spec: &AttentionCodegenSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts = products_facts(facts, spec.dtype);
    let planned = plan_attention_with_facts(spec, facts)?;
    // A delta call of the output form makes `D` from `O`; of the products form, the backward's own walk does (`bwd`).
    if planned.normalized_spec.surface.delta && !planned.normalized_spec.delta_walks() {
        return emit_attention_delta_ptx(planned, facts);
    }
    let spec = &planned.normalized_spec;
    let plan = planned.isa_plan;
    let tmem_columns = planned.tmem_columns;
    let threads_per_block = planned.threads_per_block;
    let mut kernel = if let Some(pt) = planned.tiled_exec.as_ref() {
        let tma_dq = pt.view_bindings.values().any(|b| b.is_tma && b.param_name == "tmap_dq");
        let iface = crate::codegen::cute::schedule::PtxLaunchInterface {
            params: attention_params(spec, planned.uses_tma, tma_dq),
            formal_abi: planned.formal_abi.clone(),
            samples: planned.samples.clone(),
            view_bindings: pt.view_bindings.clone(),
            attention: Some(spec),
            smem_symbol: Some("smem_buf"),
            minnctapersm: pt.minnctapersm,
            aux_smem_view: pt.aux_smem_view,
        };
        crate::codegen::cute::schedule::lower_tiled_schedule(
            &pt.program,
            crate::codegen::cute::schedule::NvidiaLowerTarget {
                sm: spec.target_sm,
                interface: Some(iface),
            },
        )
        .map_err(|e| EmitError::Internal(format!("lower_tiled_schedule failed: {e}")))?
        .kernel
    } else {
        match (spec.direction, plan.family) {
            (AttentionDirection::Forward, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
                build_blackwell_tcgen05_attn_kernel(spec, &plan, facts, planned.smem_bytes, tmem_columns, threads_per_block)
            }
            (AttentionDirection::Forward, NvidiaIsaFamily::HopperWgmmaTma) => {
                build_hopper_wgmma_attn_kernel(spec, threads_per_block)
            }
            (AttentionDirection::Forward, NvidiaIsaFamily::BlackwellConsumerMmaTma) => {
                build_mma_sync_attn_kernel(spec, threads_per_block, true)
            }
            (AttentionDirection::Forward, NvidiaIsaFamily::AmpereAdaMmaSync) => {
                build_mma_sync_attn_kernel(spec, threads_per_block, false)
            }
            (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
                bwd::build_blackwell_tcgen05_attn_bwd_kernel(
                    spec,
                    tmem_columns,
                    threads_per_block,
                    planned.isa_plan.max_smem_bytes,
                )
            }
            (AttentionDirection::BackwardDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
                bwd::build_blackwell_general_dq_kernel(
                    spec,
                    tmem_columns,
                    threads_per_block,
                )
            }
            (AttentionDirection::BackwardDkvDq | AttentionDirection::BackwardDq, NvidiaIsaFamily::HopperWgmmaTma) => {
                bwd::build_hopper_wgmma_attn_bwd_kernel(spec, threads_per_block, planned.smem_bytes)
            }
            (AttentionDirection::BackwardDkvDq | AttentionDirection::BackwardDq, NvidiaIsaFamily::BlackwellConsumerMmaTma) => {
                bwd::build_mma_sync_attn_bwd_kernel(spec, threads_per_block, true)
            }
            (AttentionDirection::BackwardDkvDq | AttentionDirection::BackwardDq, NvidiaIsaFamily::AmpereAdaMmaSync) => {
                bwd::build_mma_sync_attn_bwd_kernel(spec, threads_per_block, false)
            }
        }
    };

    let emitter = if spec.backward() { Emitter::AttentionBackward } else { Emitter::AttentionForward };
    kernel.body.samples = planned.samples;
    certify_kernel(emitter, facts, plan, tmem_columns, kernel, planned.formal_abi)
}

/// Emits a delta call without a dropout (`AttentionSurface::delta`): each query row's `D = rowsum(dO ∘ O)` by the
/// backward's own `dP` product, added into the other terms the call passes, so that a row whose softmax one key holds
/// has `D` bitwise that key's `dP`. It takes the backward's operands as a delta call lays them, by pointer, and walks the
/// queries a tile at a time, as a forward's grid.
fn emit_attention_delta_ptx(
    planned: PlannedAttentionKernel,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let spec = &planned.normalized_spec;
    let (family, _) = spec.tile_family().map_err(AttentionPlanError::Legalize)?;
    let kernel = bwd::build_attention_delta_kernel(
        spec,
        family,
        attention_params(spec, false, false),
        planned.tmem_columns,
        planned.threads_per_block,
    );
    certify_kernel(
        Emitter::AttentionBackward,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

fn build_attention_formal_abi(
    spec: &AttentionCodegenSpec,
    plan: &LegalizedIsaPlan,
    smem_bytes: u32,
    threads_per_block: u32,
    uses_tma: bool,
    tma_boxes: Option<crate::codegen::cute::schedule::attention::TmaAttentionBoxes>,
) -> Result<(crate::codegen::abi::FormalKernelAbi, crate::codegen::inst::AuditSamples), String> {
    use crate::codegen::abi::{
        AliasRule, DimConstraint as Dim, FormalBufferSpec, FormalKernelAbi, FormalParamRole as Role, GridDimRule,
        ScalarParamRule, derive_expected_head_tma_spec, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
    };
    use crate::codegen::tma::BufferDType;

    let surface = spec.surface;
    let tokens = surface.layout == AttentionLayout::Bshd;
    let forward = spec.direction == AttentionDirection::Forward;
    let in_mask = mma_dtype_mask(spec.dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let i32_mask = dtype_bit(BufferDType::S32) | dtype_bit(BufferDType::U32);
    // A cache of codes holds its keys and values as bytes: native `s8` (or `u8` bytes), `e4m3`s, or `e5m2`s.
    let codes = surface.codes();
    let kv_mask = match codes.map(|codes| codes.kind) {
        Some(CodeKind::S8) => dtype_bit(BufferDType::S8) | dtype_bit(BufferDType::U8),
        Some(CodeKind::E4m3) => dtype_bit(BufferDType::F8E4M3Fn),
        Some(CodeKind::E5m2) => dtype_bit(BufferDType::F8E5M2),
        None => in_mask,
    };
    // `emit_attention_ptx_with_facts` holds both at least 1 and, where any operand reads batch rows, the heads whole
    // groups of the keys'.
    let (heads, gqa) = (surface.heads, spec.gqa_ratio);
    let kv_heads = heads / gqa;
    let (Ok(heads16), Ok(gqa16)) = (u16::try_from(heads), u16::try_from(gqa)) else {
        return Err(format!("{heads} query heads in groups of {gqa} pass the ABI's 16-bit factors"));
    };
    let any = Dim::AnyPos;
    let buffer = |dtype_mask: u16, dims: &[Dim], same_dtype_as_arg: Option<u8>| {
        let mut all = [any; 5];
        all[..dims.len()].copy_from_slice(dims);
        FormalBufferSpec { dtype_mask, rank: Some(dims.len() as u8), dims: all, same_dtype_as_arg }
    };
    // Rows of heads `width` wide like those of argument `like` (`[BH, S, W]` or `[B, S, H, W]`), or, for the queries
    // and keys themselves, their own.
    let rows_like = |dtype_mask: u16, like: u8, width: Dim, same: Option<u8>| {
        let at = |dim: u8| Dim::EqArgDim { arg: like, dim };
        if tokens {
            buffer(dtype_mask, &[at(0), at(1), at(2), width], same)
        } else {
            buffer(dtype_mask, &[at(0), at(1), width], same)
        }
    };
    let (q, k) = (0u8, 1u8);
    let q_spec = if tokens {
        buffer(in_mask, &[any, any, Dim::LogicalFixed(heads.into()), Dim::LogicalFixed(spec.head_dim.into())], None)
    } else {
        buffer(in_mask, &[Dim::MultipleOf(heads.max(gqa)), any, Dim::LogicalFixed(spec.head_dim.into())], None)
    };
    // A cache's keys: a pool of pages, or rows of which the batch rows read their own or those `sources` names.
    let head_width = Dim::EqArgDim { arg: q, dim: if tokens { 3 } else { 2 } };
    // Keys in the queries' type, or codes, the values' of the keys' kind.
    let cache_keys = |width: Dim, like: Option<u8>| {
        let at = |dim: u8| like.map_or(any, |arg| Dim::EqArgDim { arg, dim });
        let same = if codes.is_some() { like } else { Some(q) };
        match surface.cache {
            Some(KeyCache { pages: Some(Pages { size, head_major: true }), .. }) => {
                buffer(kv_mask, &[Dim::LogicalFixed(kv_heads.into()), at(1), Dim::Fixed(size.into()), width], same)
            }
            Some(KeyCache { pages: Some(Pages { size, .. }), .. }) => {
                buffer(kv_mask, &[at(0), Dim::Fixed(size.into()), Dim::LogicalFixed(kv_heads.into()), width], same)
            }
            _ if tokens => buffer(kv_mask, &[at(0), at(1), Dim::LogicalFixed(kv_heads.into()), width], same),
            _ => buffer(kv_mask, &[at(0), at(1), width], same),
        }
    };
    let own_rows = surface.cache.is_none_or(|cache| !cache.sources && cache.pages.is_none());
    let k_same = if codes.is_some() { None } else { Some(q) };
    let k_spec = if !own_rows {
        cache_keys(head_width, None)
    } else if tokens {
        buffer(kv_mask, &[Dim::EqArgDim { arg: q, dim: 0 }, any, Dim::LogicalFixed(kv_heads.into()), head_width], k_same)
    } else {
        buffer(kv_mask, &[Dim::DivArgDim { arg: q, dim: 0, div: gqa16 }, any, head_width], k_same)
    };
    let mut args = vec![q_spec, k_spec];
    let v = if surface.values_in_key {
        k
    } else {
        args.push(if !own_rows {
            cache_keys(Dim::LogicalFixed(spec.value_dim.into()), Some(k))
        } else {
            rows_like(kv_mask, k, Dim::LogicalFixed(spec.value_dim.into()), Some(if codes.is_some() { k } else { q }))
        });
        2
    };
    // Prefill places the gate right after values; cached decode (`surface.cache.is_some()`) places it after sinks and
    // carried state (last before any prologue), matching `rime.attention_decode_direct`. Its dtype is independent of `Q`.
    let gate_spec = |gate: surface::Gate| {
        let g_mask = dtype_bit(crate::codegen::rows::primitives::io_to_buffer_dtype(gate.dtype));
        rows_like(g_mask, q, Dim::Fixed(u64::from(if gate.per_head { 1 } else { spec.value_dim })), None)
    };
    let gate_after_values = surface.gate.filter(|_| surface.cache.is_none()).map(|gate| {
        args.push(gate_spec(gate));
        (args.len() - 1) as u8
    });
    // Statistics of each query and head: `[BH, Sq]`, or `[B, Hq, Sq]`.
    let stats = if tokens {
        buffer(f32_mask, &[Dim::EqArgDim { arg: q, dim: 0 }, Dim::Fixed(heads.into()), Dim::EqArgDim { arg: q, dim: 1 }], None)
    } else {
        buffer(f32_mask, &[Dim::EqArgDim { arg: q, dim: 0 }, Dim::EqArgDim { arg: q, dim: 1 }], None)
    };
    let out_rows = |dtype_mask: u16, width: u32| rows_like(dtype_mask, q, Dim::Fixed(width.into()), None);
    let keys_by_tma = uses_tma && !spec.gathers_keys();
    let mut roles = vec![if uses_tma { Role::TmaInput(q) } else { Role::DeviceArg(q) }];
    roles.extend([k, v].map(|arg| if keys_by_tma { Role::TmaInput(arg) } else { Role::DeviceArg(arg) }));
    // Final statistics carry the part of `log2(l)` the rounded LSE lost (`lse_tail`), beside it.
    let tail = usize::from(spec.keeps_tail());
    let (mut rets, mut aliases) = if forward {
        roles.extend([Role::DeviceRet(0), Role::DeviceRet(1)]);
        // Split, the partials of each flattened head, query and part (`[BH, Sq, splits(, Dv)]`); a cache's whole call
        // writes its output in the queries' type.
        let mut rets = if spec.writes_partials() {
            let bh = if tokens { Dim::MulDivArgDim { arg: q, dim: 0, mul: heads16, div: 1 } } else { Dim::EqArgDim { arg: q, dim: 0 } };
            let parts = Dim::Fixed(spec.kv_splits.into());
            // The partials' columns are the values' (their last axis, whatever their layout), or the keys' leading ones.
            let columns = match args[usize::from(v)].rank {
                Some(rank) if !surface.values_in_key => Dim::EqArgDim { arg: v, dim: rank - 1 },
                _ => Dim::Fixed(spec.value_dim.into()),
            };
            vec![
                buffer(f32_mask, &[bh, Dim::EqArgDim { arg: q, dim: 1 }, parts, columns], None),
                buffer(f32_mask, &[bh, Dim::EqArgDim { arg: q, dim: 1 }, parts], None),
            ]
        } else if spec.narrow_output() {
            vec![out_rows(in_mask, spec.value_dim), stats]
        } else {
            vec![out_rows(f32_mask, spec.value_dim), stats]
        };
        if spec.keeps_tail() {
            roles.push(Role::DeviceRet(2));
            rets.push(stats);
        }
        // The output before its gate, and the queries the products took.
        if surface.gate.is_some_and(|gate| gate.keeps_ungated) {
            roles.push(Role::DeviceRet(rets.len() as u8));
            rets.push(rets[0]);
        }
        if surface.query_prologue.is_some_and(|prologue| prologue.keeps) {
            roles.push(Role::DeviceRet(rets.len() as u8));
            rets.push(rows_like(in_mask, q, Dim::Fixed(spec.head_dim.into()), Some(q)));
        }
        (rets, Vec::new())
    } else {
        // The output gradient: in the queries' type, or fp32 beside them (`AttentionSurface::split_grads`).
        let d_out = args.len() as u8;
        let grads = if surface.split_grads { (f32_mask, None) } else { (in_mask, Some(q)) };
        args.push(rows_like(grads.0, q, Dim::LogicalFixed(spec.value_dim.into()), grads.1));
        args.extend(std::iter::repeat_n(stats, 1 + tail));
        // `D`; an output-form delta call passes `O` there, and a products-form one nothing. A delta call passes the other
        // terms where `dQ`'s zeros lie, into which `D` adds up.
        if !spec.delta_walks() {
            let o_mask = if surface.narrow_output { in_mask } else { f32_mask };
            args.push(if surface.delta { out_rows(o_mask, spec.value_dim) } else { stats });
        }
        // `dQ` (a delta call's `D`), added up into an operand of zeros by a walk of the queries of one pass; a walk of the
        // keys writes every element of it, which no other CTA adds into, and a walk of the queries of two passes leaves it
        // to the walk of the keys (`bwd::two_passes`). When a single-pass backward handles `query_rope` on a caller ABI
        // that omits `dQ_zeros` (`bwd::caller_two_passes`), `zeroed_ret_indices` zeroes `dQ` (ret 0) without changing the
        // composite operand signature.
        let writes_dq = bwd::writes_dq(spec);
        let caller_omits_dq_init = !surface.delta && bwd::caller_two_passes(&surface);
        let dq_init = (writes_dq && !spec.walks_keys() && !caller_omits_dq_init).then(|| {
            args.push(if surface.delta { stats } else { out_rows(f32_mask, spec.head_dim) });
            (args.len() - 1) as u8
        });
        let ptrs_end = dq_init.unwrap_or(args.len() as u8);
        roles.push(if uses_tma { Role::TmaInput(d_out) } else { Role::DeviceArg(d_out) });
        roles.extend((d_out + 1..ptrs_end).map(Role::DeviceArg));
        let mut rets = Vec::new();
        // A walk that adds its tiles of `dQ` by TMA (`bwd::reduces_dq`) has a map of it.
        if writes_dq {
            roles.push(if bwd::reduces_dq(spec, plan.max_smem_bytes) { Role::TmaOutput(0) } else { Role::DeviceRet(0) });
            rets.push(if surface.delta { stats } else { out_rows(f32_mask, spec.head_dim) });
        }
        if spec.makes_key_grads() {
            roles.extend([Role::DeviceRet(rets.len() as u8), Role::DeviceRet(rets.len() as u8 + 1)]);
            rets.extend([
                rows_like(f32_mask, k, Dim::Fixed(spec.head_dim.into()), None),
                rows_like(f32_mask, k, Dim::Fixed(spec.value_dim.into()), None),
            ]);
        }
        // A gated delta call's output gradient through the gate, of the type it came in (`grads`), and the gate's own.
        if let Some(gate) = surface.gate {
            roles.extend([Role::DeviceRet(rets.len() as u8), Role::DeviceRet(rets.len() as u8 + 1)]);
            rets.extend([
                rows_like(grads.0, q, Dim::Fixed(spec.value_dim.into()), grads.1),
                gate_spec(gate),
            ]);
        }
        // A call that takes turns (`bwd::takes_turns`): its turns, a word a head and tile of queries, and a deterministic
        // one's ticket, each counted up from an operand of zeros that is its storage and returned, as `dQ` is.
        let mut aliases: Vec<AliasRule> =
            dq_init.map(|arg_index| AliasRule { arg_index, ret_index: 0, required: true }).into_iter().collect();
        let turns = buffer(i32_mask, &stats.dims[..stats.rank.unwrap_or(0) as usize], None);
        let ticket = buffer(i32_mask, &[Dim::Fixed(1)], None);
        for counter in [turns, ticket] {
            if bwd::takes_turns(spec) {
                aliases.push(AliasRule { arg_index: args.len() as u8, ret_index: rets.len() as u8, required: true });
                roles.push(Role::DeviceRet(rets.len() as u8));
                rets.push(counter);
                args.push(counter);
            }
        }
        (rets, aliases)
    };
    // The surface's operands, in the order of its parameters (`surface_params`).
    let batch = if tokens || heads == 1 {
        Dim::EqArgDim { arg: q, dim: 0 }
    } else {
        Dim::DivArgDim { arg: q, dim: 0, div: heads16 }
    };
    let seq_q = Dim::EqArgDim { arg: q, dim: 1 };
    // A cache's keys span its reach: a row of the table's pages (of a size the validation holds to 16 bits), or its
    // rows' keys.
    let pages = surface.cache.and_then(|cache| cache.pages);
    let bounds = args.len() as u8;
    let bits_at = bounds + surface.spans.map_or(0, |spans| 2 + 2 * u8::from(spans.ids));
    let lengths = bits_at + u8::from(surface.spans.is_some_and(|s| s.bits));
    let table = lengths + 1;
    let seq_kv = match pages {
        Some(pages) => Dim::MulDivArgDim { arg: table, dim: 1, mul: pages.size as u16, div: 1 },
        None => Dim::EqArgDim { arg: k, dim: 1 },
    };
    let gate_role_idx = surface.gate.map(|_| {
        let idx = roles.len();
        roles.push(Role::DeviceArg(gate_after_values.unwrap_or(0)));
        idx
    });
    // The spans' bounds before a cache's lengths: an audit's bounds `[start, end)` lead the integer operands.
    let mut extra = Vec::new();
    if let Some(spans) = surface.spans {
        let bound = if spans.runs == 1 {
            buffer(i32_mask, &[batch, seq_q], None)
        } else {
            buffer(i32_mask, &[batch, seq_q, Dim::Fixed(spans.runs.into())], None)
        };
        extra.extend([bound, bound]);
        // A pool's bits, bit `k % 32` of word `k / 32` of its row's keys, are as many words as the operand holds
        // (`key_words`): a key past them is seen by none.
        if spans.ids {
            extra.push(buffer(i32_mask, &[batch, seq_q], None));
            extra.push(match surface.key_id_heads {
                Some(n) => buffer(i32_mask, &[batch, Dim::Fixed(n.into()), seq_kv], None),
                None => buffer(i32_mask, &[batch, seq_kv], None),
            });
        }
        if spans.bits {
            extra.push(buffer(i32_mask, &[batch, any, seq_q], None));
        }
    }
    if surface.cache.is_some() {
        extra.push(buffer(i32_mask, &[batch], None));
    }
    match surface.cache {
        Some(KeyCache { pages: Some(_), .. }) => extra.push(buffer(i32_mask, &[batch, any], None)),
        Some(KeyCache { sources: true, .. }) => extra.push(buffer(i32_mask, &[batch], None)),
        _ => {}
    }
    // A cache's codes' scales, the keys' then the values', head-major: `[Hkv, P, size]` of a pool, `[R, Hkv, Skv]` of
    // rows (`[B, S, H, D]` keys' first axis, `[BH, S, D]` keys' over their heads); `f32` of each token, or an `e8m0` byte
    // of each 32 of its columns.
    if let (Some(codes), Some(cache)) = (codes, surface.cache) {
        let rows = if tokens { Dim::EqArgDim { arg: k, dim: 0 } } else { Dim::DivArgDim { arg: k, dim: 0, div: heads16 / gqa16 } };
        let places = match cache.pages {
            Some(Pages { size, head_major }) => {
                [Dim::Fixed(kv_heads.into()), Dim::EqArgDim { arg: k, dim: if head_major { 1 } else { 0 } }, Dim::Fixed(size.into())]
            }
            None => [rows, Dim::Fixed(kv_heads.into()), Dim::EqArgDim { arg: k, dim: 1 }],
        };
        // Values in the keys take their keys' scales, which both operands hold.
        for width in [spec.head_dim, if surface.values_in_key { spec.head_dim } else { spec.value_dim }] {
            extra.push(match codes.scales {
                CodeScales::Token => buffer(f32_mask, &places, None),
                CodeScales::Block32 => buffer(
                    dtype_bit(BufferDType::F8E8M0Fnu) | dtype_bit(BufferDType::U8),
                    &[places[0], places[1], places[2], Dim::Fixed(u64::from(width / 32))],
                    None,
                ),
            });
        }
    }
    // The bias's operands: its own batch rows, heads and queries, or one of each that all share.
    let own = |yes: bool, dim: Dim| if yes { dim } else { Dim::Fixed(1) };
    let bias_terms = match surface.bias {
        Some(Bias::Key { rows, heads: by_head }) => {
            vec![buffer(f32_mask, &[own(rows, batch), own(by_head, Dim::Fixed(heads.into())), seq_kv], None)]
        }
        Some(Bias::Dense { rows, heads: by_head }) => {
            vec![buffer(f32_mask, &[own(rows, batch), own(by_head, Dim::Fixed(heads.into())), seq_q, seq_kv], None)]
        }
        Some(Bias::Separable) => vec![
            buffer(f32_mask, &[batch, Dim::Fixed(heads.into()), seq_q], None),
            buffer(f32_mask, &[batch, Dim::Fixed(heads.into()), seq_kv], None),
        ],
        Some(Bias::Band { width, rows, heads: by_head, queries, bf16, .. }) => vec![buffer(
            if bf16 { dtype_bit(BufferDType::Bf16) } else { f32_mask },
            &[own(rows, batch), own(by_head, Dim::Fixed(heads.into())), own(queries, seq_q), Dim::Fixed(width.into())],
            None,
        )],
        None => Vec::new(),
    };
    // The bias's first operand, among the arguments that `extra` follows them as.
    let bias_at = (args.len() + extra.len()) as u8;
    extra.extend(bias_terms.iter().copied());
    if let Some(Bias::Band { origin_rows, .. }) = surface.bias {
        extra.push(buffer(i32_mask, &[own(origin_rows, batch), seq_q], None));
    }
    for operand in extra {
        roles.push(Role::DeviceArg(args.len() as u8));
        args.push(operand);
    }
    // The bias's gradient: results laid out as its terms, each added into an operand of zeros that is its storage; or,
    // where the call gathers it, rows of its terms in the launch's scratch (`gathered_bias_grads`).
    let gathers = surface.gathers_bias_grads();
    let mut scratch_specs = Vec::new();
    if gathers {
        roles.push(Role::Scratch(0));
        scratch_specs.push(gathered_bias_grads(spec, bias_at));
    } else if surface.bias_grads {
        for terms in &bias_terms {
            let ret = rets.len() as u8;
            roles.push(Role::DeviceRet(ret));
            rets.push(*terms);
        }
    }
    // The dropout's seed and the places of the batch rows, heads, and queries and keys where they are read.
    let mut places = Vec::new();
    if let Some(dropout) = surface.dropout {
        places.extend([buffer(i32_mask, &[Dim::Fixed(2)], None), buffer(i32_mask, &[batch], None), buffer(i32_mask, &[Dim::Fixed(heads.into())], None)]);
        if dropout.queries {
            places.push(buffer(i32_mask, &[seq_q], None));
        }
        if dropout.keys {
            places.push(buffer(i32_mask, &[seq_kv], None));
        }
    }
    // A quantized call's scales of its queries and keys, of each batch row and query head.
    if surface.query_scales {
        places.push(buffer(f32_mask, &[batch, Dim::Fixed(heads.into()), seq_q], None));
    }
    if surface.key_scales {
        places.push(buffer(f32_mask, &[batch, Dim::Fixed(heads.into()), seq_kv], None));
    }
    let mut initial = Vec::new();
    match surface.sinks {
        Some(Sinks::Head) => initial.push(buffer(f32_mask, &[Dim::Fixed(heads.into())], None)),
        Some(Sinks::Query) => initial.push(buffer(f32_mask, &[batch, seq_q, Dim::Fixed(heads.into())], None)),
        None => {}
    }
    if let Some(carried) = surface.carried {
        initial.extend([stats, stats]);
        if carried.values {
            initial.push(out_rows(f32_mask, spec.value_dim));
        }
    }
    // The query prologue's norm weight and tables, or the tables a backward turns its gradients back by.
    let rows_of = |rope: surface::Rope| if rope.rows { batch } else { Dim::Fixed(1) };
    let mut prologue = Vec::new();
    if let Some(query) = surface.query_prologue {
        if query.norm_eps.is_some() {
            prologue.push(buffer(f32_mask, &[Dim::Fixed(spec.head_dim.into())], None));
        }
        if let Some(rope) = query.rope {
            let table = buffer(f32_mask, &[rows_of(rope), seq_q, Dim::Fixed(u64::from(rope.rotary_dim / 2))], None);
            prologue.extend([table, table]);
        }
    }
    if let Some(back) = surface.rope_pullback {
        for (side, seq) in [(back.query, seq_q), (back.key, seq_kv)] {
            if side {
                let table = buffer(f32_mask, &[rows_of(back.rope), seq, Dim::Fixed(u64::from(back.rope.rotary_dim / 2))], None);
                prologue.extend([table, table]);
            }
        }
    }
    for operand in places.into_iter().chain(initial) {
        roles.push(Role::DeviceArg(args.len() as u8));
        args.push(operand);
    }
    if let (Some(gate), Some(role_idx)) = (surface.gate.filter(|_| surface.cache.is_some()), gate_role_idx) {
        let gate_arg = args.len() as u8;
        args.push(gate_spec(gate));
        roles[role_idx] = Role::DeviceArg(gate_arg);
    }
    for operand in prologue {
        roles.push(Role::DeviceArg(args.len() as u8));
        args.push(operand);
    }
    if surface.precomputed_support {
        let idx = scratch_specs.len() as u8;
        roles.push(Role::Scratch(idx));
        scratch_specs.push(row_support_scratch(surface.support_heads(), bounds, true));
    }
    if surface.bias_grads && !gathers {
        let first = rets.len() - bias_terms.len();
        for (i, terms) in bias_terms.iter().enumerate() {
            aliases.push(AliasRule { arg_index: args.len() as u8, ret_index: (first + i) as u8, required: true });
            args.push(*terms);
        }
    }
    let mut scalar_rules = vec![ScalarParamRule::Any; roles.len()];
    roles.extend([Role::ScalarU32, Role::ScalarU32, Role::ScalarF32]);
    // A pool's keys: the pages a row of its table holds.
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: q, dim: 1 },
        if pages.is_some() { ScalarParamRule::EqArgDim { arg: table, dim: 1 } } else { ScalarParamRule::EqArgDim { arg: k, dim: 1 } },
        ScalarParamRule::Any,
    ]);
    if spec.softcap {
        roles.push(Role::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }
    if surface.fill {
        roles.push(Role::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }
    if let Some(pages) = pages {
        roles.push(Role::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: k, dim: u8::from(pages.head_major) });
    }
    // The rows of a cache the batch rows choose from.
    if surface.cache.is_some_and(|cache| cache.sources) {
        roles.push(Role::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: k, dim: 0 });
    }
    // The words of a row's key bits (`key_words`).
    if surface.spans.is_some_and(|spans| spans.bits) {
        roles.push(Role::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: bits_at, dim: 1 });
    }
    if spec.persistent_decode() {
        roles.push(Role::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: q, dim: 0 });
    }

    // Each map's box: `rows` rows of a head `inner` wide; the queries' of the heads a tile packs, and a head-major
    // pool's of a page.
    let map_of = |dtype: MmaDType, param: u8, rows: u32, inner: u32, swizzle: SwizzleMode| {
        if tokens {
            derive_expected_head_tma_spec(param, rows, inner, dtype, swizzle)
        } else {
            derive_expected_tma_spec(param, 3, rows, inner, dtype, swizzle)
        }
    };
    let map = |param: u8, rows: u32, inner: u32, swizzle: SwizzleMode| map_of(spec.dtype, param, rows, inner, swizzle);
    let packed_map_of = |dtype: MmaDType, param: u8, rows_tok: u32, inner: u32, swizzle: SwizzleMode| {
        let head_rows = derive_expected_head_tma_spec(param, rows_tok, inner, dtype, swizzle)?;
        let [inner, _, rows, ..] = head_rows.box_dim;
        Ok::<_, String>(crate::codegen::abi::FormalTmaExpectation { box_dim: [inner, spec.packed_heads, rows, 1, 1], ..head_rows })
    };
    let packed_map = |param: u8, rows_tok: u32, inner: u32, swizzle: SwizzleMode| {
        packed_map_of(spec.dtype, param, rows_tok, inner, swizzle)
    };
    let key_map = |param: u8, rows: u32, inner: u32, swizzle: SwizzleMode| match pages {
        Some(Pages { head_major: true, .. }) => {
            let page_rows = derive_expected_tma_spec(param, 3, rows, inner, spec.dtype, swizzle)?;
            let [inner, rows, ..] = page_rows.box_dim;
            Ok(crate::codegen::abi::FormalTmaExpectation { rank: 4, box_dim: [inner, rows, 1, 1, 1], ..page_rows })
        }
        // A page-major pool `[P, size, Hkv, W]` lies as `[B, S, H, W]` rows do, whatever the queries' layout.
        Some(_) => derive_expected_head_tma_spec(param, rows, inner, spec.dtype, swizzle),
        None => map(param, rows, inner, swizzle),
    };
    let mut tma_expectations = Vec::new();
    if uses_tma {
        let cta_div = plan.cta_group_size;
        let blackwell = matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        // A forward's box of values is its part's (`value_parts`), a pair's half of it.
        let (local_q, local_kv, local_dv) = if forward && blackwell {
            (spec.block_q / cta_div, spec.block_kv / cta_div, spec.pv_cols(cta_div) / cta_div)
        } else if !forward && blackwell && cta_div == 2 {
            (spec.block_q / 2, spec.block_kv / 2, spec.value_cols())
        } else {
            (spec.block_q, spec.block_kv, spec.value_part())
        };
        let v_swz = effective_local_swizzle(spec.dtype, local_dv, spec.swizzle);
        // A box spans the tile's columns: those past the head lie past the tensor, which fills them with zeros.
        let qk_swz = if forward { spec.swizzle } else { effective_local_swizzle(spec.dtype, spec.head_cols(), spec.swizzle) };
        let hopper_kv_split = matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma)
            && !forward
            && !spec.walks_keys()
            && spec.block_q == 64
            && spec.block_kv == 128;
        let packed_q_toks = if !forward && blackwell && cta_div == 2 {
            spec.tile_tokens() / 2
        } else {
            spec.tile_tokens()
        };
        let boxes = tma_boxes.unwrap_or_default();
        let q_rows = boxes.q_rows.unwrap_or(local_q);
        tma_expectations.push(if spec.packed_heads > 1 {
            packed_map(0, packed_q_toks, spec.head_cols(), qk_swz)?
        } else {
            map(0, q_rows, spec.head_cols(), qk_swz)?
        });
        if keys_by_tma {
            let k_rows = boxes.k_rows.unwrap_or_else(|| {
                if hopper_kv_split { 64 } else { surface::keys_a_load(spec, local_kv) }
            });
            tma_expectations.push(key_map(1, k_rows, spec.head_cols(), qk_swz)?);
            // Values in the keys come through the keys' map.
            let v_rows = boxes.v_rows.unwrap_or_else(|| {
                if hopper_kv_split {
                    64
                } else if !forward && blackwell && cta_div == 2 {
                    local_kv
                } else {
                    surface::keys_a_load(spec, if surface.values_in_key { local_kv } else { spec.block_kv })
                }
            });
            tma_expectations.push(key_map(2, v_rows, local_dv, v_swz)?);
        }
        // The output gradient's box, of its own words (`grad_tile`).
        if !forward {
            let (grad, grad_swz) = grad_tile(spec);
            let do_rows = boxes.do_rows.unwrap_or(local_q);
            tma_expectations.push(if spec.packed_heads > 1 {
                packed_map_of(grad, 3, packed_q_toks, spec.value_cols(), grad_swz)?
            } else {
                map_of(grad, 3, do_rows, spec.value_cols(), grad_swz)?
            });
        }
        // `dQ`'s box of fp32 words derived directly from the verified `TiledProgram` when present.
        if let Some(param) = roles.iter().position(|role| matches!(role, Role::TmaOutput(0))) {
            let (swizzle, _) = bwd::dq_tile(spec);
            let dq_box_rows = boxes.dq_rows.unwrap_or(spec.block_q);
            tma_expectations.push(map_of(MmaDType::Tf32, param as u8, dq_box_rows, spec.head_cols(), swizzle)?);
        }
        // Attention reads full 32-bit IEEE FP32 words from SMEM (`emit_tf32_split` for `precision="highest"`,
        // `emit_halves_tiles_bar` for FP32 `dO` `split_grads`, and RNA `emit_tf32_round_tile` for default
        // TF32). Hardware `TFloat32` (`11`) TMA descriptors truncate the low 13 mantissa bits during GMEM->SMEM
        // copy on Hopper/Blackwell silicon, so every 4-byte float attention map must use exact `Float32` (`7`).
        for exp in &mut tma_expectations {
            if exp.data_type == TmaDataType::TFloat32 {
                exp.data_type = TmaDataType::Float32;
            }
        }
    }

    let mut samples = crate::codegen::inst::AuditSamples::default();
    // A window turns over a ring when both lengths reach the same
    // block at the right alignment. Growing one axis at a time misses
    // that block when Bq is not a multiple of Bkv. Ask for the first
    // such last block, across one period of relative tile positions.
    if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
        && surface.cache.is_none() && spec.walks_keys()
    {
        let (block, tile) = (u64::from(spec.tile_tokens()), u64::from(spec.block_kv));
        let turns = u64::from(spec.most_tiles().min(spec.stages + 1));
        let first = (turns - 1) * tile / block;
        for place in first..first + tile {
            let begin = (place * block + 1).saturating_sub(u64::from(window_size));
            let end = (place + 1) * block;
            if end.div_ceil(tile) - begin / tile >= turns {
                samples.turns = vec![(q, 1, end), (k, 1, end)];
                break;
            }
        }
    }
    if spec.persistent_decode() {
        // Exercise enough batch items per CTA so the 2-stage `Q` ring (`q_empty`), `o_empty`, and the
        // cross-item `K`/`V` rings all turn over even when each item's window walks a single tile (`most_tiles == 1`).
        let turns_per_cta = (spec.stages / spec.most_tiles().max(1)).max(2);
        samples.turns.push((q, 0, u64::from(turns_per_cta) * u64::from(spec.surface.persistent_batch_ctas) + 1));
    }
    let (grid_rules, required_cluster) = if forward {
        // Packed, a tile of queries for each group of a key head's query heads; each part of the keys its own CTAs.
        // Cache decodes place batch rows on `grid.x` (up to `CUDA_MAX_GRID_X`) and query tiles on `grid.y`.
        let packed = spec.packed_heads.max(1);
        let groups = gqa / packed;
        let (x_div, x_mul) = if packed > 1 { (spec.tile_tokens(), groups) } else { (spec.block_q, plan.cta_group_size) };
        let z_heads = spec.grid_heads();
        let q_rule = GridDimRule::CeilDivArgDim { arg: q, dim: 1, div: x_div, mul: x_mul };
        let b_rule = if spec.persistent_decode() {
            GridDimRule::CeilDivArgDimClamped {
                arg: q,
                dim: 0,
                div: 1,
                mul: 1,
                max: spec.surface.persistent_batch_ctas,
            }
        } else {
            GridDimRule::EqArgDim { arg: q, dim: 0 }
        };
        let z_rule = GridDimRule::Fixed(z_heads * spec.kv_splits.max(1) * spec.part_ctas());
        (
            if spec.swaps_decode_grid() { [b_rule, q_rule, z_rule] } else { [q_rule, b_rule, z_rule] },
            [spec.cluster_ctas.max(1), 1, 1],
        )
    } else if spec.walks_keys() {
        // A walk of the keys: a forward's grid of no split or part, a CTA a tile of one head's queries (or a full
        // packed GQA group's `tile_tokens` queries across `kv_heads`).
        let packed = spec.packed_heads.max(1);
        let q_div = if packed > 1 { spec.tile_tokens() } else { spec.block_q };
        let z_heads = if packed > 1 { spec.kv_heads() } else { heads };
        (
            [
                GridDimRule::CeilDivArgDim { arg: q, dim: 1, div: q_div, mul: 1 },
                GridDimRule::EqArgDim { arg: q, dim: 0 },
                GridDimRule::Fixed(if tokens { z_heads } else { 1 }),
            ],
            [1, 1, 1],
        )
    } else {
        let ctas = if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
            && (spec.splits_key_gradients() || spec.uses_cta_group_2)
        {
            2
        } else {
            1
        };
        let gqa_splits = spec.bwd_gqa_splits();
        samples.extra_x_roles = if spec.uses_cta_group_2 { 0 } else { ctas - 1 };
        (
            [
                GridDimRule::CeilDivArgDim { arg: k, dim: 1, div: spec.block_kv, mul: ctas },
                if tokens || gqa_splits == 1 {
                    GridDimRule::EqArgDim { arg: k, dim: 0 }
                } else {
                    GridDimRule::CeilDivArgDim { arg: k, dim: 0, div: 1, mul: gqa_splits }
                },
                GridDimRule::Fixed(if tokens { kv_heads * gqa_splits } else { 1 }),
            ],
            [spec.cluster_ctas.max(1), 1, 1],
        )
    };

    let mut zeroed_ret_indices = Vec::new();
    if !forward && bwd::walk_adds_dq(spec) && !surface.delta && bwd::caller_two_passes(&surface) {
        zeroed_ret_indices.push(0);
    }
    if !forward && spec.bwd_gqa_splits() > 1 {
        let dk_ret = u8::from(bwd::writes_dq(spec));
        zeroed_ret_indices.push(dk_ret);
        zeroed_ret_indices.push(dk_ret + 1);
    }

    // The ABI counts pages while the ring advances by KV tiles per
    // split. Conversion consumes the preceding code tile, so exercise
    // the first refill in the loop as well as in the final drain.
    samples.walk = surface.cache.map(|cache| {
        // The shortest length reaching tile t of split zero is
        // (t - 1) * splits * Bkv + 1. A window that only reaches t
        // by straddling a tile boundary can walk it at this length.
        let turns = spec.stages + 1 + u32::from(cache.codes.is_some());
        let tiles = turns.min(spec.most_tiles());
        let stride = u64::from(spec.block_kv) * u64::from(spec.kv_splits.max(1));
        let keys = (u64::from(tiles - 1) * stride + 1).min(i32::MAX as u64);
        let (arg, elements) = match cache.pages {
            Some(pages) => (table, keys.div_ceil(u64::from(pages.size))),
            None => (k, keys),
        };
        crate::codegen::inst::WalkExtent {
            arg, elements, lengths, keys: keys as u32,
            spans: surface.spans.map(|_| bounds),
            bits: surface.spans.filter(|s| s.bits).map(|_| bits_at),
        }
    });
    Ok((FormalKernelAbi {
        param_roles: roles,
        scalar_rules,
        tma_expectations,
        arg_specs: args,
        ret_specs: rets,
        scratch_specs,
        allowed_aliases: aliases,
        zeroed_ret_indices,
        required_block: [threads_per_block, 1, 1],
        required_cluster,
        grid_rules,
        smem_bytes,
        subbyte_fp4: spec.dtype.is_block_scaled_fp4(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    }, samples))
}

/// The scratch a backward gathers its bias's gradient in (`AttentionSurface::gathers_bias_grads`): `f32`, a row of the
/// bias's terms for each batch row and query head, `[B * Hq, ..]` (`surface::emit_row_terms`), its keys' `Skv`, a dense
/// bias's `Sq x Skv` or a band's `Sq|1 x width` (the width its operand, argument `bias_at`, holds). Each factor of its
/// size is an operand's extent, as a result's are: a launch before zeroes it and the launch only adds into it.
pub fn gathered_bias_grads(spec: &AttentionCodegenSpec, bias_at: u8) -> crate::codegen::abi::FormalScratchSpec {
    use crate::codegen::abi::{FormalScratchSpec, ScratchFactor};

    let (q, k) = (0u8, 1u8);
    // `[B, Sq, Hq, D]` queries hold a batch row's heads apart from it, its queries between; `[BH, Sq, D]` both first.
    let (rows, queried) = if spec.surface.layout == AttentionLayout::Bshd {
        (vec![ScratchFactor::ArgDim { arg: q, dim: 0 }, ScratchFactor::ArgDim { arg: q, dim: 2 }], ScratchFactor::ArgDims { arg: q, first: 0, count: 3 })
    } else {
        (vec![ScratchFactor::ArgDim { arg: q, dim: 0 }], ScratchFactor::ArgDims { arg: q, first: 0, count: 2 })
    };
    let (keys, width) = (ScratchFactor::ArgDim { arg: k, dim: 1 }, ScratchFactor::ArgDim { arg: bias_at, dim: 3 });
    let mut size_factors = [ScratchFactor::One; 4];
    if let Some(Bias::Band { width: band_w, queries: false, .. }) = spec.surface.bias {
        // One slice per key-tile CTA: `[B, Hq, ceil(Skv / block_kv), width]` (or `[BH, ceil(Skv / block_kv), width]`
        // for Bhsd), folding `4 * width` into the fixed factor so all axes fit in 4 `ScratchFactor`s.
        let kv_tiles = ScratchFactor::CeilDivArgDim { arg: k, dim: 1, div: spec.block_kv };
        let factors = if spec.surface.layout == AttentionLayout::Bshd {
            [
                ScratchFactor::Fixed(4 * u64::from(band_w)),
                ScratchFactor::ArgDim { arg: q, dim: 0 },
                ScratchFactor::ArgDim { arg: q, dim: 2 },
                kv_tiles,
            ]
        } else {
            [
                ScratchFactor::Fixed(4 * u64::from(band_w)),
                ScratchFactor::ArgDim { arg: q, dim: 0 },
                kv_tiles,
                ScratchFactor::One,
            ]
        };
        size_factors = factors;
    } else {
        let factors = match spec.surface.bias {
            Some(Bias::Key { .. }) => [rows, vec![keys]].concat(),
            Some(Bias::Dense { .. }) => vec![queried, keys],
            Some(Bias::Band { queries: true, .. }) => vec![queried, width],
            Some(Bias::Band { queries: false, .. }) => unreachable!(),
            Some(Bias::Separable) | None => rows,
        };
        for (at, factor) in std::iter::once(ScratchFactor::Fixed(4)).chain(factors).enumerate() {
            size_factors[at] = factor;
        }
    }
    // Its start aligns 16 bytes, by which a row's adds of four terms at once find their phase (`surface::emit_bias_grad_points`).
    FormalScratchSpec { min_align: 16, size_factors, needs_initialized: true, writes_output: true, unique_writes: false }
}

fn scalar_helper_isa_request(target_sm: TargetSm, threads_per_block: u32) -> IsaRequest {
    IsaRequest {
        target_sm, mma_dtype: MmaDType::Bf16, tile_m: 16, tile_n: 8, tile_k: 16, stages: 1,
        smem_bytes: 0, tmem_columns: 0, threads_per_block, cluster_ctas: 1,
        allow_nonportable_cluster: false, uses_tma: false, uses_mma: false,
        uses_cta_group_2: false, uses_clc: false, uses_pdl: false,
    }
}

/// Scratch buffer specification for precomputed per-row `at_most_one` support flags (`u32 [B, H_eff, Sq]`),
/// shared by `emit_attention_row_support_ptx` (producer) and `build_attention_formal_abi` (consumer).
/// When `support_heads > 1`, `H_eff` is derived from `ptr_key_ids` (`arg = starts_arg + 3, dim = 1`, guaranteed
/// `DimConstraint::Fixed(H_eff)` by `valid_key_id_heads`), keeping the fixed element width at 4 bytes (`u32`).
pub fn row_support_scratch(
    support_heads: u32,
    starts_arg: u8,
    consumer: bool,
) -> crate::codegen::abi::FormalScratchSpec {
    use crate::codegen::abi::{FormalScratchSpec, ScratchFactor};
    FormalScratchSpec {
        min_align: 16,
        size_factors: [
            ScratchFactor::Fixed(4),
            ScratchFactor::ArgDim { arg: starts_arg, dim: 0 },
            ScratchFactor::ArgDim { arg: starts_arg, dim: 1 },
            if support_heads > 1 {
                ScratchFactor::ArgDim { arg: starts_arg + 3, dim: 1 }
            } else {
                ScratchFactor::One
            },
        ],
        needs_initialized: true,
        writes_output: !consumer,
        unique_writes: false,
    }
}

/// Emits the telescoping 64-bit byte address `%rd_sup_ptr` into `ptr_row_support` for row
/// `(batch=%r_batch, head=head_reg, q=query_reg)` (`((batch * h_eff + head) * seq_q + q) * 4`).
/// Shared by `emit_attention_row_support_ptx` (producer) and `bwd::emit_gradient_row` (consumer)
/// so both index the exact same scratch layout and prove ABI-wide bounds identically.
pub(super) fn emit_row_support_ptr(body: &mut Vec<String>, h_eff: u32, head_reg: &str, query_reg: &str) {
    if h_eff == 1 {
        body.push("mul.wide.u32 %rd_sup_off, %r_batch, %r_seq_q;".into());
    } else {
        body.extend([
            "mul.wide.u32 %rd_sup_off, %r_batch, %r_seq_q;".into(),
            format!("mul.lo.u64 %rd_sup_off, %rd_sup_off, {h_eff};"),
            format!("mul.wide.u32 %rd_sup_q, {head_reg}, %r_seq_q;"),
            "add.u64 %rd_sup_off, %rd_sup_off, %rd_sup_q;".into(),
        ]);
    }
    body.extend([
        format!("cvt.u64.u32 %rd_sup_q, {query_reg};"),
        "add.u64 %rd_sup_off, %rd_sup_off, %rd_sup_q;".into(),
        "shl.b64 %rd_sup_off, %rd_sup_off, 2;".into(),
        "ld.param.u64 %rd_sup_ptr, [ptr_row_support];".into(),
        "cvta.to.global.u64 %rd_sup_ptr, %rd_sup_ptr;".into(),
        "add.u64 %rd_sup_ptr, %rd_sup_ptr, %rd_sup_off;".into(),
    ]);
}

/// Emits a certified warp-parallel kernel that computes the per-row visible-key support flag
/// (`u32`, `0` iff at most one distinct key is visible to row `(b, h, q)`, `1` if two or more) into pre-zeroed
/// `ptr_row_support` so every backward KV tile reads it in `O(1)` instead of rescanning sparse spans.
pub fn emit_attention_row_support_ptx(
    mask: AttentionMask,
    spans: KeySpans,
    key_id_heads: Option<u32>,
    heads: u32,
    target_sm: TargetSm,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    use crate::codegen::abi::{
        DimConstraint as Dim, FormalBufferSpec, FormalKernelAbi, FormalParamRole as Role, GridDimRule,
        ScalarParamRule, dtype_bit,
    };
    use crate::codegen::tma::BufferDType;

    if spans.runs == 0 || !(spans.runs > 1 || spans.bits || spans.ids) {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    if matches!(mask, AttentionMask::SlidingWindow { window_size: 0 | 1 }) {
        return Err(AttentionPlanError::InvalidWindowSize.into());
    }
    if heads == 0 || !surface::valid_key_id_heads(Some(spans), key_id_heads, heads) {
        return Err(AttentionPlanError::InvalidGqaRatio.into());
    }
    let h_eff = surface::support_heads_of(key_id_heads, heads);
    if h_eff > u32::from(u16::MAX) {
        return Err(AttentionPlanError::InvalidGqaRatio.into());
    }
    let threads = 128u32;
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let scalar_u32 = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) };
    let i32_mask = dtype_bit(BufferDType::S32) | dtype_bit(BufferDType::U32);
    let buffer = |dims: &[Dim]| FormalBufferSpec {
        dtype_mask: i32_mask,
        rank: Some(dims.len() as u8),
        dims: std::array::from_fn(|i| dims.get(i).copied().unwrap_or(Dim::AnyPos)),
        same_dtype_as_arg: None,
    };
    let batch = Dim::EqArgDim { arg: 0, dim: 0 };
    let seq_q = Dim::EqArgDim { arg: 0, dim: 1 };
    let bound = if spans.runs == 1 {
        buffer(&[Dim::AnyPos, Dim::AnyPos])
    } else {
        buffer(&[Dim::AnyPos, Dim::AnyPos, Dim::Fixed(u64::from(spans.runs))])
    };
    let bound_eq = if spans.runs == 1 {
        buffer(&[batch, seq_q])
    } else {
        buffer(&[batch, seq_q, Dim::Fixed(u64::from(spans.runs))])
    };

    let mut params = vec![pointer("ptr_span_start"), pointer("ptr_span_end")];
    let mut arg_specs = vec![bound, bound_eq];
    let mut param_roles = vec![Role::DeviceArg(0), Role::DeviceArg(1)];
    if spans.ids {
        params.extend([pointer("ptr_query_ids"), pointer("ptr_key_ids")]);
        param_roles.extend([Role::DeviceArg(arg_specs.len() as u8), Role::DeviceArg((arg_specs.len() + 1) as u8)]);
        arg_specs.push(buffer(&[batch, seq_q]));
        arg_specs.push(match key_id_heads {
            Some(n) => buffer(&[batch, Dim::Fixed(u64::from(n)), Dim::AnyPos]),
            None => buffer(&[batch, Dim::AnyPos]),
        });
    }
    let bits_arg = arg_specs.len() as u8;
    if spans.bits {
        params.push(pointer("ptr_key_bits"));
        param_roles.push(Role::DeviceArg(bits_arg));
        arg_specs.push(buffer(&[batch, Dim::AnyPos, seq_q]));
    }
    params.push(pointer("ptr_row_support"));
    param_roles.push(Role::Scratch(0));
    let mut scalar_rules = vec![ScalarParamRule::Any; param_roles.len()];
    params.extend([scalar_u32("seq_q"), scalar_u32("seq_kv")]);
    param_roles.extend([Role::ScalarU32, Role::ScalarU32]);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
    scalar_rules.push(if spans.ids {
        ScalarParamRule::EqArgDim { arg: 3, dim: if key_id_heads.is_some() { 2 } else { 1 } }
    } else {
        ScalarParamRule::Any
    });
    if spans.bits {
        params.push(scalar_u32("key_words"));
        param_roles.push(Role::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: bits_arg, dim: 1 });
    }

    let mut body: Vec<String> = vec![
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "mov.u32 %r_bx, %ctaid.x;".into(),
        "mov.u32 %r_batch, %ctaid.y;".into(),
        "mov.u32 %r_head, %ctaid.z;".into(),
        "mad.lo.u32 %r_q, %r_bx, 4, %r_warp;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "setp.ge.u32 %p_oob, %r_q, %r_seq_q;".into(),
        "@%p_oob bra L_EXIT;".into(),
        format!("mad.lo.u32 %r_bh, %r_batch, {h_eff}, %r_head;"),
        "mov.u32 %r_begin, 0;".into(),
        "mov.u32 %r_end, %r_seq_kv;".into(),
    ];
    if mask != AttentionMask::Full {
        body.extend([
            "add.u32 %r_q1, %r_q, 1;".into(),
            "min.u32 %r_end, %r_end, %r_q1;".into(),
        ]);
        if let AttentionMask::SlidingWindow { window_size } = mask {
            body.extend([
                format!("max.u32 %r_q1, %r_q1, {window_size};"),
                format!("sub.u32 %r_q1, %r_q1, {window_size};"),
                "max.u32 %r_begin, %r_begin, %r_q1;".into(),
            ]);
        }
    }
    body.extend([
        "mul.wide.u32 %rd_bq, %r_batch, %r_seq_q;".into(),
        "cvt.u64.u32 %rd_off, %r_q;".into(),
        "add.u64 %rd_bq, %rd_bq, %rd_off;".into(),
        format!("mul.lo.u64 %rd_off, %rd_bq, {};", 4 * spans.runs),
        "ld.param.u64 %rd_start, [ptr_span_start];".into(),
        "cvta.to.global.u64 %rd_start, %rd_start;".into(),
        "add.u64 %rd_start, %rd_start, %rd_off;".into(),
        "ld.param.u64 %rd_end, [ptr_span_end];".into(),
        "cvta.to.global.u64 %rd_end, %rd_end;".into(),
        "add.u64 %rd_end, %rd_end, %rd_off;".into(),
    ]);
    if spans.ids {
        body.extend([
            "shl.b64 %rd_off, %rd_bq, 2;".into(),
            "ld.param.u64 %rd_ptr, [ptr_query_ids];".into(),
            "cvta.to.global.u64 %rd_ptr, %rd_ptr;".into(),
            "add.u64 %rd_ptr, %rd_ptr, %rd_off;".into(),
            "ld.global.u32 %r_qid, [%rd_ptr];".into(),
            "mul.wide.u32 %rd_off, %r_bh, %r_seq_kv;".into(),
            "shl.b64 %rd_off, %rd_off, 2;".into(),
            "ld.param.u64 %rd_kids, [ptr_key_ids];".into(),
            "cvta.to.global.u64 %rd_kids, %rd_kids;".into(),
            "add.u64 %rd_kids, %rd_kids, %rd_off;".into(),
        ]);
    }
    if spans.bits {
        body.extend([
            "ld.param.u32 %r_words, [key_words];".into(),
            "mul.wide.u32 %rd_off, %r_batch, %r_words;".into(),
            "cvt.u64.u32 %rd_ptr, %r_seq_q;".into(),
            "mul.lo.u64 %rd_off, %rd_off, %rd_ptr;".into(),
            "cvt.u64.u32 %rd_ptr, %r_q;".into(),
            "add.u64 %rd_off, %rd_off, %rd_ptr;".into(),
            "shl.b64 %rd_off, %rd_off, 2;".into(),
            "ld.param.u64 %rd_bits, [ptr_key_bits];".into(),
            "cvta.to.global.u64 %rd_bits, %rd_bits;".into(),
            "add.u64 %rd_bits, %rd_bits, %rd_off;".into(),
        ]);
    }
    body.extend(["mov.u32 %r_seen, 0;".into(), "mov.u32 %r_first, 0;".into()]);

    let needs_bits_loop =
        !matches!(mask, AttentionMask::SlidingWindow { window_size } if window_size <= 993);
    for r in 0..spans.runs {
        body.extend([
            format!("ld.global.u32 %r_lo, [%rd_start + {}];", 4 * r),
            "max.s32 %r_lo, %r_lo, 0;".into(),
            format!("ld.global.u32 %r_hi, [%rd_end + {}];", 4 * r),
            "max.s32 %r_hi, %r_hi, 0;".into(),
            "max.u32 %r_lo, %r_lo, %r_begin;".into(),
            "min.u32 %r_hi, %r_hi, %r_end;".into(),
            "setp.ge.u32 %p_skip, %r_lo, %r_hi;".into(),
            format!("@%p_skip bra L_RUN_NEXT_{r};"),
        ]);
        if !spans.bits && !spans.ids {
            body.extend([
                "sub.u32 %r_len, %r_hi, %r_lo;".into(),
                "setp.ge.u32 %p_two, %r_len, 2;".into(),
                "@%p_two bra L_TWO;".into(),
            ]);
            if r == 0 {
                body.extend(["mov.u32 %r_first, %r_lo;".into(), "mov.u32 %r_seen, 1;".into()]);
            } else {
                body.extend([
                    "setp.eq.u32 %p_t, %r_seen, 0;".into(),
                    format!("@%p_t bra L_RUN_FIRST_{r};"),
                    "setp.ne.u32 %p_two, %r_lo, %r_first;".into(),
                    "@%p_two bra L_TWO;".into(),
                    format!("bra L_RUN_NEXT_{r};"),
                    format!("L_RUN_FIRST_{r}:"),
                    "mov.u32 %r_first, %r_lo;".into(),
                    "mov.u32 %r_seen, 1;".into(),
                ]);
            }
        } else if spans.bits && !spans.ids {
            body.extend([
                "setp.eq.u32 %p_skip, %r_words, 0;".into(),
                format!("@%p_skip bra L_RUN_NEXT_{r};"),
                "sub.u32 %r_hi_m1, %r_hi, 1;".into(),
                "shr.u32 %r_w_start, %r_lo, 5;".into(),
                "shr.u32 %r_w_end_run, %r_hi_m1, 5;".into(),
                "sub.u32 %r_words_m1, %r_words, 1;".into(),
                "min.u32 %r_w_end, %r_w_end_run, %r_words_m1;".into(),
                "setp.gt.u32 %p_skip, %r_w_start, %r_w_end;".into(),
                format!("@%p_skip bra L_RUN_NEXT_{r};"),
                "and.b32 %r_lo_bit, %r_lo, 31;".into(),
                "and.b32 %r_hi_bit, %r_hi_m1, 31;".into(),
                "sub.u32 %r_hi_sh, 31, %r_hi_bit;".into(),
                "mov.u32 %r_w_base, %r_w_start;".into(),
                format!("L_BITS_LOOP_{r}:"),
                "add.u32 %r_w, %r_w_base, %r_lane;".into(),
                "setp.le.u32 %p_in, %r_w, %r_w_end;".into(),
                "setp.ge.u32 %p_t, %r_w, %r_w_base;".into(),
                "and.pred %p_in, %p_in, %p_t;".into(),
                "mov.u32 %r_word, 0;".into(),
                format!("@!%p_in bra L_BITS_MASK_{r};"),
                "mul.wide.u32 %rd_off, %r_w, %r_seq_q;".into(),
                "shl.b64 %rd_off, %rd_off, 2;".into(),
                "add.u64 %rd_ptr, %rd_bits, %rd_off;".into(),
                "ld.global.u32 %r_word, [%rd_ptr];".into(),
                "setp.eq.u32 %p_t, %r_w, %r_w_start;".into(),
                "mov.u32 %r_m, 0xffffffff;".into(),
                "shl.b32 %r_m, %r_m, %r_lo_bit;".into(),
                "@%p_t and.b32 %r_word, %r_word, %r_m;".into(),
                "setp.eq.u32 %p_t, %r_w, %r_w_end_run;".into(),
                "mov.u32 %r_m, 0xffffffff;".into(),
                "shr.u32 %r_m, %r_m, %r_hi_sh;".into(),
                "@%p_t and.b32 %r_word, %r_word, %r_m;".into(),
                format!("L_BITS_MASK_{r}:"),
                "popc.b32 %r_c, %r_word;".into(),
            ]);
            if spans.runs == 1 {
                for delta in [16u32, 8, 4, 2, 1] {
                    body.extend([
                        format!("shfl.sync.bfly.b32 %r_m, %r_c, {delta}, 31, 0xffffffff;"),
                        "add.u32 %r_c, %r_c, %r_m;".into(),
                    ]);
                }
                body.extend([
                    "add.u32 %r_seen, %r_seen, %r_c;".into(),
                    "setp.ge.u32 %p_two, %r_seen, 2;".into(),
                    "@%p_two bra L_TWO;".into(),
                ]);
            } else {
                body.extend([
                    "setp.ge.u32 %p_t, %r_c, 2;".into(),
                    "vote.sync.ballot.b32 %r_m, %p_t, 0xffffffff;".into(),
                    "setp.ne.u32 %p_two, %r_m, 0;".into(),
                    "@%p_two bra L_TWO;".into(),
                    "setp.ne.u32 %p_t, %r_c, 0;".into(),
                    "vote.sync.ballot.b32 %r_m, %p_t, 0xffffffff;".into(),
                    "popc.b32 %r_k, %r_m;".into(),
                    "setp.ge.u32 %p_two, %r_k, 2;".into(),
                    "@%p_two bra L_TWO;".into(),
                    "setp.eq.u32 %p_t, %r_k, 0;".into(),
                    format!("@%p_t bra L_BITS_STEP_{r};"),
                    "sub.u32 %r_src, %r_m, 1;".into(),
                    "xor.b32 %r_src, %r_src, %r_m;".into(),
                    "popc.b32 %r_src, %r_src;".into(),
                    "sub.u32 %r_src, %r_src, 1;".into(),
                    "sub.u32 %r_key, %r_word, 1;".into(),
                    "xor.b32 %r_key, %r_key, %r_word;".into(),
                    "popc.b32 %r_key, %r_key;".into(),
                    "sub.u32 %r_key, %r_key, 1;".into(),
                    "shl.b32 %r_base, %r_w, 5;".into(),
                    "add.u32 %r_key, %r_base, %r_key;".into(),
                    "shfl.sync.idx.b32 %r_key, %r_key, %r_src, 31, 0xffffffff;".into(),
                    "setp.eq.u32 %p_t, %r_seen, 0;".into(),
                    format!("@%p_t bra L_BITS_FIRST_{r};"),
                    "setp.ne.u32 %p_two, %r_key, %r_first;".into(),
                    "@%p_two bra L_TWO;".into(),
                    format!("bra L_BITS_STEP_{r};"),
                    format!("L_BITS_FIRST_{r}:"),
                    "mov.u32 %r_first, %r_key;".into(),
                    "mov.u32 %r_seen, 1;".into(),
                ]);
            }
            body.push(format!("L_BITS_STEP_{r}:"));
            if needs_bits_loop {
                body.extend([
                    "sub.u32 %r_rem, %r_w_end, %r_w_base;".into(),
                    "setp.lt.u32 %p_skip, %r_rem, 32;".into(),
                    format!("@%p_skip bra L_RUN_NEXT_{r};"),
                    "add.u32 %r_w_base, %r_w_base, 32;".into(),
                    format!("bra L_BITS_LOOP_{r};"),
                ]);
            }
        } else {
            if spans.bits {
                body.extend([
                    "setp.eq.u32 %p_skip, %r_words, 0;".into(),
                    format!("@%p_skip bra L_RUN_NEXT_{r};"),
                ]);
            }
            body.extend([
                "sub.u32 %r_hi_m1, %r_hi, 1;".into(),
                "shr.u32 %r_w, %r_lo, 5;".into(),
                "shr.u32 %r_w_end, %r_hi_m1, 5;".into(),
            ]);
            if spans.bits {
                body.extend([
                    "sub.u32 %r_words_m1, %r_words, 1;".into(),
                    "min.u32 %r_w_end, %r_w_end, %r_words_m1;".into(),
                    "setp.gt.u32 %p_skip, %r_w, %r_w_end;".into(),
                    format!("@%p_skip bra L_RUN_NEXT_{r};"),
                ]);
            }
            body.push(format!("L_IDS_LOOP_{r}:"));
            if spans.bits {
                body.extend([
                    "mul.wide.u32 %rd_off, %r_w, %r_seq_q;".into(),
                    "shl.b64 %rd_off, %rd_off, 2;".into(),
                    "add.u64 %rd_ptr, %rd_bits, %rd_off;".into(),
                    "ld.global.u32 %r_word, [%rd_ptr];".into(),
                    "setp.eq.u32 %p_t, %r_word, 0;".into(),
                    format!("@%p_t bra L_IDS_STEP_{r};"),
                ]);
            }
            body.extend([
                "shl.b32 %r_base, %r_w, 5;".into(),
                "add.u32 %r_k, %r_base, %r_lane;".into(),
                "setp.ge.u32 %p_in, %r_k, %r_lo;".into(),
                "setp.lt.u32 %p_t, %r_k, %r_hi;".into(),
                "and.pred %p_in, %p_in, %p_t;".into(),
            ]);
            if spans.bits {
                body.extend([
                    "shr.u32 %r_c, %r_word, %r_lane;".into(),
                    "and.b32 %r_c, %r_c, 1;".into(),
                    "setp.ne.u32 %p_t, %r_c, 0;".into(),
                    "and.pred %p_in, %p_in, %p_t;".into(),
                ]);
            }
            body.extend([
                "mov.u32 %r_kid, 0;".into(),
                format!("@!%p_in bra L_IDS_CMP_{r};"),
                "mul.wide.u32 %rd_off, %r_k, 4;".into(),
                "add.u64 %rd_ptr, %rd_kids, %rd_off;".into(),
                "ld.global.u32 %r_kid, [%rd_ptr];".into(),
                format!("L_IDS_CMP_{r}:"),
                "setp.eq.u32 %p_t, %r_kid, %r_qid;".into(),
                "and.pred %p_in, %p_in, %p_t;".into(),
                "vote.sync.ballot.b32 %r_m, %p_in, 0xffffffff;".into(),
            ]);
            if spans.runs > 1 {
                body.extend([
                    "setp.eq.u32 %p_t, %r_seen, 1;".into(),
                    "shr.u32 %r_src, %r_first, 5;".into(),
                    "setp.eq.u32 %p_in, %r_src, %r_w;".into(),
                    "and.pred %p_t, %p_t, %p_in;".into(),
                    "and.b32 %r_src, %r_first, 31;".into(),
                    "mov.u32 %r_key, 1;".into(),
                    "shl.b32 %r_key, %r_key, %r_src;".into(),
                    "not.b32 %r_key, %r_key;".into(),
                    "@%p_t and.b32 %r_m, %r_m, %r_key;".into(),
                ]);
            }
            body.extend([
                "setp.eq.u32 %p_t, %r_m, 0;".into(),
                format!("@%p_t bra L_IDS_STEP_{r};"),
                "popc.b32 %r_c, %r_m;".into(),
                "add.u32 %r_seen, %r_seen, %r_c;".into(),
                "setp.ge.u32 %p_two, %r_seen, 2;".into(),
                "@%p_two bra L_TWO;".into(),
            ]);
            if spans.runs > 1 {
                body.extend([
                    "sub.u32 %r_key, %r_m, 1;".into(),
                    "xor.b32 %r_key, %r_key, %r_m;".into(),
                    "popc.b32 %r_key, %r_key;".into(),
                    "sub.u32 %r_key, %r_key, 1;".into(),
                    "add.u32 %r_first, %r_base, %r_key;".into(),
                ]);
            }
            body.extend([
                format!("L_IDS_STEP_{r}:"),
                "setp.eq.u32 %p_skip, %r_w, %r_w_end;".into(),
                format!("@%p_skip bra L_RUN_NEXT_{r};"),
                "add.u32 %r_w, %r_w, 1;".into(),
                format!("bra L_IDS_LOOP_{r};"),
            ]);
        }
        body.push(format!("L_RUN_NEXT_{r}:"));
    }

    body.extend([
        "bra L_EXIT;".into(),
        "L_TWO:".into(),
        "setp.ne.u32 %p_t, %r_lane, 0;".into(),
        "@%p_t bra L_EXIT;".into(),
    ]);
    emit_row_support_ptr(&mut body, h_eff, "%r_head", "%r_q");
    body.extend([
        "red.global.or.b32 [%rd_sup_ptr], 1;".into(),
        "L_EXIT:".into(),
        "ret;".into(),
    ]);

    let mask_tag = match mask {
        AttentionMask::Full => "full".into(),
        AttentionMask::Causal => "causal".into(),
        AttentionMask::SlidingWindow { window_size } => format!("sw{window_size}"),
    };
    let mut b32_regs: Vec<&str> = vec![
        "%r_tid", "%r_warp", "%r_lane", "%r_bx", "%r_batch", "%r_head", "%r_bh", "%r_q", "%r_seq_q", "%r_seq_kv",
        "%r_begin", "%r_end", "%r_q1", "%r_seen", "%r_first", "%r_lo", "%r_hi", "%r_len", "%r_out",
    ];
    if spans.bits || spans.ids {
        b32_regs.extend([
            "%r_hi_m1", "%r_w", "%r_w_start", "%r_w_end", "%r_w_end_run", "%r_w_base", "%r_words", "%r_words_m1",
            "%r_lo_bit", "%r_hi_bit", "%r_hi_sh", "%r_word", "%r_m", "%r_c", "%r_k", "%r_base", "%r_src", "%r_key",
            "%r_rem", "%r_qid", "%r_kid",
        ]);
    }
    let mut kernel = PtxKernel {
        name: format!(
            "rime_attn_row_support_{mask_tag}_r{}_i{}_b{}_h{h_eff}",
            spans.runs,
            u8::from(spans.ids),
            u8::from(spans.bits),
        ),
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: None,
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls: vec![
            PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_skip", "%p_two", "%p_t", "%p_in", "%p_single"]),
            PtxRegDecl::named(PtxType::B32, &b32_regs),
            PtxRegDecl::named(
                PtxType::U64,
                &["%rd_bq", "%rd_off", "%rd_ptr", "%rd_start", "%rd_end", "%rd_kids", "%rd_bits", "%rd_sup_ptr", "%rd_sup_off", "%rd_sup_q"],
            ),
        ],
        body: body.into(),
    };
    if spans.bits && !spans.ids && needs_bits_loop {
        if mask != AttentionMask::Full {
            kernel.body.samples.turns.push((0, 1, 1025));
        }
        kernel.body.samples.walk = Some(crate::codegen::inst::WalkExtent {
            arg: bits_arg,
            elements: 33,
            lengths: 1,
            keys: 1056,
            spans: Some(0),
            bits: None,
        });
    } else if spans.ids {
        let kv_dim = if key_id_heads.is_some() { 2 } else { 1 };
        kernel.body.samples.turns.push((3, kv_dim, 64));
        kernel.body.samples.walk = Some(crate::codegen::inst::WalkExtent {
            arg: 0,
            elements: 33,
            lengths: 2,
            keys: 64,
            spans: Some(0),
            bits: spans.bits.then_some(bits_arg),
        });
    }
    let abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        tma_expectations: Vec::new(),
        arg_specs,
        ret_specs: Vec::new(),
        scratch_specs: vec![row_support_scratch(h_eff, 0, false)],
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1; 3],
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: 4, mul: 1 },
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(h_eff),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        starts: Default::default(),
        ptx_blake3: [0; 32],
    };
    let request = scalar_helper_isa_request(target_sm, threads);
    let facts = NvidiaTargetFacts::for_sm(target_sm).map_err(AttentionPlanError::Legalize)?;
    let plan = legalize_nvidia_request_with_facts(request, facts).map_err(AttentionPlanError::Legalize)?;
    certify_kernel(Emitter::AttentionBackward, facts, plan, 0, kernel, abi)
}

/// The launch after a backward that gathers its bias's gradient (`AttentionSurface::gathers_bias_grads`): each term of the
/// gradient, from its storage's zeros (`ptr_init`, whose memory the result `ptr_out` is), plus that term of each batch
/// row and query head that shares it, in their order, from the backward's scratch (`ptr_gathered`, the launch's:
/// `gathered_bias_grads`). Of `batch` batch rows of `heads` query heads, each `queries` rows (a dense bias's and a band's
/// of each query, else one) of `terms` terms; the gradient a tensor of `dims`, as the call lays it out. A block takes a
/// row of the result (`[q, h, b]` its grid), its threads its terms side by side, each adding the rows that share its
/// term one after another.
pub fn emit_gathered_bias_sum(
    bias: Bias,
    (batch, heads): (u32, u32),
    (queries, slices, terms): (u32, u32, u32),
    dims: &[u64],
    target_sm: TargetSm,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    use crate::codegen::abi::{
        AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec, GridDimRule,
        ScalarParamRule, dtype_bit,
    };
    use crate::codegen::tma::BufferDType;

    let (rows, by_head) = match bias {
        Bias::Key { rows, heads } | Bias::Dense { rows, heads } | Bias::Band { rows, heads, .. } => (rows, heads),
        Bias::Separable => (true, true),
    };
    let (own_rows, own_heads) = (if rows { batch } else { 1 }, if by_head { heads } else { 1 });
    let (shared_rows, shared_heads) = (if rows { 1 } else { batch }, if by_head { 1 } else { heads });
    let count = u64::from(own_rows) * u64::from(own_heads) * u64::from(queries) * u64::from(terms);
    if slices == 0 || dims.is_empty() || dims.len() > 5 || dims.iter().product::<u64>() != count {
        return Err(AttentionPlanError::InvalidDimensions.into());
    }
    let facts = NvidiaTargetFacts::for_sm(target_sm).map_err(AttentionPlanError::Legalize)?;
    let threads = terms.next_multiple_of(32).min(256);
    // Bytes from a row of `terms` to the next, from a head's rows (and key-tile slices) to the next head's, and from a
    // batch row's to the next.
    let row_bytes = 4 * u64::from(terms);
    let (head_bytes, batch_bytes) = (
        row_bytes * u64::from(queries) * u64::from(slices),
        row_bytes * u64::from(queries) * u64::from(slices) * u64::from(heads),
    );
    let mut body = Vec::new();
    for (register, param) in [("%rd_init", "ptr_init"), ("%rd_out", "ptr_out"), ("%rd_gathered", "ptr_gathered")] {
        body.extend([format!("ld.param.u64 {register}, [{param}];"), format!("cvta.to.global.u64 {register}, {register};")]);
    }
    body.extend([
        "mov.u32 %r_q, %ctaid.x;".into(),
        "mov.u32 %r_h, %ctaid.y;".into(),
        "mov.u32 %r_b, %ctaid.z;".into(),
        // The result's row, `(b * Ho + h) * Q + q`, and the first of the gathered rows that share it.
        format!("mad.lo.u32 %r_row, %r_b, {own_heads}, %r_h;"),
        format!("mad.lo.u32 %r_row, %r_row, {queries}, %r_q;"),
        format!("mul.wide.u32 %rd_row, %r_row, {row_bytes};"),
        "add.u64 %rd_out, %rd_out, %rd_row;".into(),
        "add.u64 %rd_init, %rd_init, %rd_row;".into(),
        format!("mov.u32 %r_gb, {};", if rows { "%r_b" } else { "0" }),
        format!("mov.u32 %r_gh, {};", if by_head { "%r_h" } else { "0" }),
        format!("mad.lo.u32 %r_row, %r_gb, {heads}, %r_gh;"),
        format!("mad.lo.u32 %r_row, %r_row, {}, %r_q;", u64::from(queries) * u64::from(slices)),
        format!("mul.wide.u32 %rd_row, %r_row, {row_bytes};"),
        "add.u64 %rd_gathered, %rd_gathered, %rd_row;".into(),
        "mov.u32 %r_col, %tid.x;".into(),
        "L_COLUMN:".into(),
        format!("setp.ge.u32 %p_done, %r_col, {terms};"),
        "@%p_done bra L_EXIT;".into(),
        "mul.wide.u32 %rd_col, %r_col, 4;".into(),
        "add.u64 %rd_g, %rd_gathered, %rd_col;".into(),
        "mov.f32 %f_sum, 0f00000000;".into(),
        // The batch rows that share the term, then each one's heads, then key-tile slices in order.
        "mov.u32 %r_i, 0;".into(),
        "L_ROWS:".into(),
        "mov.u64 %rd_gh, %rd_g;".into(),
        "mov.u32 %r_j, 0;".into(),
        "L_HEADS:".into(),
    ]);
    if slices > 1 {
        body.extend([
            "mov.u64 %rd_gs, %rd_gh;".into(),
            "mov.u32 %r_s, 0;".into(),
            "L_SLICES:".into(),
            "ld.global.f32 %f_v, [%rd_gs];".into(),
            "add.f32 %f_sum, %f_sum, %f_v;".into(),
            format!("add.u64 %rd_gs, %rd_gs, {row_bytes};"),
            "add.u32 %r_s, %r_s, 1;".into(),
            format!("setp.lt.u32 %p_more, %r_s, {slices};"),
            "@%p_more bra L_SLICES;".into(),
        ]);
    } else {
        body.extend([
            "ld.global.f32 %f_v, [%rd_gh];".into(),
            "add.f32 %f_sum, %f_sum, %f_v;".into(),
        ]);
    }
    body.extend([
        format!("add.u64 %rd_gh, %rd_gh, {head_bytes};"),
        "add.u32 %r_j, %r_j, 1;".into(),
        format!("setp.lt.u32 %p_more, %r_j, {shared_heads};"),
        "@%p_more bra L_HEADS;".into(),
        format!("add.u64 %rd_g, %rd_g, {batch_bytes};"),
        "add.u32 %r_i, %r_i, 1;".into(),
        format!("setp.lt.u32 %p_more, %r_i, {shared_rows};"),
        "@%p_more bra L_ROWS;".into(),
        "add.u64 %rd_g, %rd_init, %rd_col;".into(),
        "ld.global.f32 %f_v, [%rd_g];".into(),
        "add.f32 %f_sum, %f_v, %f_sum;".into(),
        "add.u64 %rd_g, %rd_out, %rd_col;".into(),
        "st.global.f32 [%rd_g], %f_sum;".into(),
        format!("add.u32 %r_col, %r_col, {threads};"),
        "bra L_COLUMN;".into(),
        "L_EXIT:".into(),
        "ret;".into(),
    ]);
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut u32_regs = vec!["%r_q", "%r_h", "%r_b", "%r_row", "%r_gb", "%r_gh", "%r_col", "%r_i", "%r_j"];
    let mut u64_regs = vec!["%rd_init", "%rd_out", "%rd_gathered", "%rd_row", "%rd_col", "%rd_g", "%rd_gh"];
    if slices > 1 {
        u32_regs.push("%r_s");
        u64_regs.push("%rd_gs");
    }
    let kernel = PtxKernel {
        name: format!("rime_attn_bias_sum_{}", if rows { if by_head { "own" } else { "heads" } } else if by_head { "rows" } else { "all" }),
        params: vec![pointer("ptr_init"), pointer("ptr_out"), pointer("ptr_gathered")],
        directives: KernelDirectives { reqntid: Some([threads, 1, 1]), ..KernelDirectives::default() },
        extern_shared_sym: None,
        reg_decls: vec![
            PtxRegDecl::named(PtxType::Pred, &["%p_done", "%p_more"]),
            PtxRegDecl::named(PtxType::U32, &u32_regs),
            PtxRegDecl::named(PtxType::U64, &u64_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_sum", "%f_v"]),
        ],
        body: body.into(),
    };
    let gradient = FormalBufferSpec {
        dtype_mask: dtype_bit(BufferDType::F32),
        rank: Some(dims.len() as u8),
        dims: std::array::from_fn(|dim| dims.get(dim).map_or(DimConstraint::AnyPos, |extent| DimConstraint::Fixed(*extent))),
        same_dtype_as_arg: None,
    };
    let gathered = 4 * u64::from(batch) * u64::from(heads) * u64::from(queries) * u64::from(slices) * u64::from(terms);
    let param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0), FormalParamRole::Scratch(0)];
    let abi = FormalKernelAbi {
        scalar_rules: vec![ScalarParamRule::Any; param_roles.len()],
        param_roles,
        tma_expectations: Vec::new(),
        arg_specs: vec![gradient],
        ret_specs: vec![gradient],
        scratch_specs: vec![FormalScratchSpec::fixed(16, gathered, true, false)],
        allowed_aliases: vec![AliasRule { arg_index: 0, ret_index: 0, required: true }],
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1; 3],
        grid_rules: [GridDimRule::Fixed(queries), GridDimRule::Fixed(own_heads), GridDimRule::Fixed(own_rows)],
        smem_bytes: 0,
        subbyte_fp4: false,
        starts: Default::default(),
        ptx_blake3: [0; 32],
    };
    let request = scalar_helper_isa_request(target_sm, threads);
    let plan = legalize_nvidia_request_with_facts(request, facts).map_err(AttentionPlanError::Legalize)?;
    certify_kernel(Emitter::AttentionBackward, facts, plan, 0, kernel, abi)
}

pub(crate) fn attention_params(spec: &AttentionCodegenSpec, uses_tma: bool, tma_dq: bool) -> Vec<PtxParam> {
    let mut params = if uses_tma && spec.gathers_keys() {
        // A gathered cache's rows come by their addresses.
        vec![
            PtxParam { name: "tmap_q".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "ptr_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "ptr_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        ]
    } else if uses_tma {
        vec![
            PtxParam { name: "tmap_q".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "tmap_k".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "tmap_v".into(), kind: PtxParamKind::TensorMap },
        ]
    } else {
        vec![
            PtxParam { name: "ptr_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "ptr_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "ptr_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        ]
    };
    match spec.direction {
        AttentionDirection::Forward => {
            params.push(PtxParam { name: "ptr_o".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "ptr_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            if spec.keeps_tail() {
                params.push(PtxParam { name: "ptr_lse_tail".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            if spec.surface.gate.is_some_and(|gate| gate.keeps_ungated) {
                params.push(PtxParam { name: "ptr_o_ungated".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            if spec.surface.query_prologue.is_some_and(|prologue| prologue.keeps) {
                params.push(PtxParam { name: "ptr_q_prologued".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
        }
        AttentionDirection::BackwardDkvDq | AttentionDirection::BackwardDq => {
            if uses_tma {
                params.push(PtxParam { name: "tmap_do".into(), kind: PtxParamKind::TensorMap });
            } else {
                params.push(PtxParam { name: "ptr_do".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            params.push(PtxParam { name: "ptr_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            if spec.keeps_tail() {
                params.push(PtxParam { name: "ptr_lse_tail".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            if !spec.delta_walks() {
                params.push(PtxParam { name: "ptr_d_row".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            if tma_dq {
                params.push(PtxParam { name: "tmap_dq".into(), kind: PtxParamKind::TensorMap });
            } else if bwd::writes_dq(spec) {
                params.push(PtxParam { name: "ptr_dq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            if spec.makes_key_grads() {
                params.push(PtxParam { name: "ptr_dk".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
                params.push(PtxParam { name: "ptr_dv".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            if spec.surface.gate.is_some() {
                params.push(PtxParam { name: "ptr_do_eff".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
                params.push(PtxParam { name: "ptr_dgate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            if bwd::takes_turns(spec) {
                params.push(PtxParam { name: "ptr_turns".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
                params.push(PtxParam { name: "ptr_ticket".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
        }
    }
    params.extend(surface::surface_params(spec));
    params.extend([
        PtxParam { name: "seq_q".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "seq_kv".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "scale_log2e".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
    ]);
    if spec.softcap {
        params.push(PtxParam { name: "softcap_val".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    }
    if spec.surface.fill {
        params.push(PtxParam { name: "fill".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    }
    if spec.surface.cache.is_some_and(|cache| cache.pages.is_some()) {
        params.push(PtxParam { name: "pool_pages".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    }
    if spec.surface.cache.is_some_and(|cache| cache.sources) {
        params.push(PtxParam { name: "pool_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    }
    if spec.surface.spans.is_some_and(|spans| spans.bits) {
        params.push(PtxParam { name: "key_words".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    }
    if spec.persistent_decode() {
        params.push(PtxParam { name: "batch_total".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    }
    params
}

/// Caps the forward's score `sr`, weighed by powers of 2, with `%f_cap` (the cap times `log2(e)`): `cap * tanh(s / cap)`.
fn emit_forward_softcap(body: &mut Vec<String>, spec: &AttentionCodegenSpec, sr: &str) {
    if !spec.softcap {
        return;
    }
    emit_softcap_z(body, spec, sr, "%f_sc_z");
    emit_softcap_from_z_f32(body, "%f_sc_z", sr, "%f_cap", None, exact_softcap(spec));
}

/// Registers `first..first + 4` of a bank, as one vector operand.
pub(super) fn lanes_of_four(bank: &str, first: u32) -> String {
    let lanes: Vec<String> = (first..first + 4).map(|i| format!("{bank}{i}")).collect();
    format!("{{{}}}", lanes.join(", "))
}

/// Emits exact `(q_tok, kv_tok)` validity predicate `%p_mask` covering `seq_q`, `seq_kv`, Causal, and SlidingWindow.
pub(super) fn emit_score_mask_pred(body: &mut Vec<String>, spec: &AttentionCodegenSpec, (q_tok, q_pos): (&str, &str), kv_tok: &str) {
    body.push(format!("setp.lt.u32 %p_mask, {kv_tok}, %r_seq_kv;"));
    body.push(format!("setp.lt.u32 %p_m2, {q_tok}, %r_seq_q;"));
    body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
    match spec.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push(format!("setp.le.s32 %p_m2, {kv_tok}, {q_pos};"));
            body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push(format!("setp.le.s32 %p_m2, {kv_tok}, {q_pos};"));
            body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
            // Since `kv_tok <= q_pos` is already gated into `%p_mask`, `q_pos - kv_tok` is non-negative
            // and wrap-free for every `window_size: u32` (including near `u32::MAX`).
            body.push(format!("sub.u32 %r_win_hi, {q_pos}, {kv_tok};"));
            body.push(format!("setp.lt.u32 %p_m2, %r_win_hi, {window_size};"));
            body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
        }
    }
}

/// Branches the warp to `masked` unless each of its rows, the thread's own from `first` to `last` (their tokens and
/// positions), sees every key of the tile at `%r_kv` inside both sequences, so that the tiles no mask cuts skip it.
fn emit_tile_cut_check(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (first, last): (&surface::QueryRow, &surface::QueryRow),
    slots: &[&str],
    masked: &str,
) {
    emit_tile_cut_check_cached(body, spec, (first, last), slots, masked, false);
}

fn emit_tile_cut_check_cached(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (first, last): (&surface::QueryRow, &surface::QueryRow),
    slots: &[&str],
    masked: &str,
    cached_doc_ids: bool,
) {
    body.extend([
        format!("add.u32 %r_kv_tok, %r_kv, {};", spec.block_kv),
        "setp.gt.u32 %p_mask, %r_kv_tok, %r_seq_kv;".into(),
        format!("setp.ge.u32 %p_m2, {}, %r_seq_q;", last.tok),
        "or.pred %p_mask, %p_mask, %p_m2;".into(),
    ]);
    if let AttentionMask::Causal | AttentionMask::SlidingWindow { .. } = spec.mask {
        body.extend([
            format!("add.u32 %r_kv_tok, %r_kv, {};", spec.block_kv - 1),
            format!("setp.gt.s32 %p_m2, %r_kv_tok, {};", first.pos),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
        ]);
    }
    if let AttentionMask::SlidingWindow { window_size } = spec.mask {
        // The tile's first key is the oldest; past the causal check above, `last - kv` does not wrap.
        body.extend([
            format!("sub.u32 %r_win_hi, {}, %r_kv;", last.pos),
            format!("setp.ge.u32 %p_m2, %r_win_hi, {window_size};"),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
        ]);
    }
    for slot in slots {
        surface::emit_span_cut(body, spec, slot, "%r_kv", spec.block_kv);
    }
    if cached_doc_ids {
        // Uniform-document tile fast path: if all keys in `[kv..kv+block_kv)` share `%r_kid_doc`
        // (`%r_kid_uni != 0`) and every warp query row matches `%r_kid_doc`, the tile needs no masking.
        body.extend([
            "setp.eq.u32 %p_m2, %r_kid_uni, 0;".into(),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
        ]);
        for slot in slots {
            body.extend([
                format!("setp.ne.u32 %p_m2, %r_sf_id{slot}, %r_kid_doc;"),
                "or.pred %p_mask, %p_mask, %p_m2;".into(),
            ]);
        }
    }
    body.extend([
        "vote.sync.ballot.b32 %r_ballot, %p_mask, 0xffffffff;".into(),
        "setp.ne.u32 %p_mask, %r_ballot, 0;".into(),
        format!("@%p_mask bra {masked};"),
    ]);
}

/// Emits KV loop start & end token bounds `%r_kv` / `%r_kv_end` (early-skipping fully masked tiles), narrowed to the keys
/// the block's spans reach: every one of the CTA's `threads` runs it, with 8 bytes a warp of shared memory at `slots_off`.
pub(crate) fn emit_kv_loop_bounds(body: &mut Vec<String>, spec: &AttentionCodegenSpec, threads: u32, slots_off: u32) {
    body.push("mov.u32 %r_kv, 0;".into());
    body.push("mov.u32 %r_kv_end, %r_seq_kv;".into());
    let tokens = spec.tile_tokens();
    // A cache's queries lie past its earlier keys: the tile's first query's position, signed, in `%r_win_hi`.
    let cached = spec.surface.cache.is_some();
    match spec.walk_mask() {
        AttentionMask::Full => {}
        AttentionMask::Causal | AttentionMask::SlidingWindow { .. } if cached => {
            body.extend([
                "add.u32 %r_win_hi, %r_q_row_base, %r_q_shift;".into(),
                format!("add.u32 %r_q_last, %r_win_hi, {tokens};"),
                "min.s32 %r_kv_end, %r_kv_end, %r_q_last;".into(),
                "max.s32 %r_kv_end, %r_kv_end, 0;".into(),
            ]);
        }
        AttentionMask::Causal | AttentionMask::SlidingWindow { .. } => {
            body.push(format!("add.u32 %r_q_last, %r_q_row_base, {tokens};"));
            body.push("setp.lt.u32 %p_m2, %r_q_last, %r_q_row_base;".into());
            body.push("@!%p_m2 min.u32 %r_kv_end, %r_kv_end, %r_q_last;".into());
            if matches!(spec.walk_mask(), AttentionMask::SlidingWindow { .. }) {
                body.push("mov.u32 %r_win_hi, %r_q_row_base;".into());
            }
        }
    }
    if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask() {
        // Start at max(first + 1 - window_size, 0) rounded down to block_kv, in unsigned words whatever the window; a cache's
        // first query before its first key starts there.
        let reach = window_size - 1;
        if cached {
            body.push("max.s32 %r_win_hi, %r_win_hi, 0;".into());
        }
        body.push(format!("max.u32 %r_win_hi, %r_win_hi, {reach};"));
        body.push(format!("sub.u32 %r_kv, %r_win_hi, {reach};"));
        let mask_align = !(spec.block_kv - 1);
        if spec.block_kv.is_power_of_two() {
            body.push(format!("and.b32 %r_kv, %r_kv, {mask_align};"));
        } else {
            body.push(format!("div.u32 %r_kv, %r_kv, {};", spec.block_kv));
            body.push(format!("mul.lo.u32 %r_kv, %r_kv, {};", spec.block_kv));
        }
    }
    surface::emit_key_range(body, spec, threads, slots_off);
    // A split call's CTA walks its part of the tiles: the `%r_split`-th of `kv_splits` shares, as even as whole tiles go.
    let splits = spec.kv_splits;
    if splits > 1 {
        let tile = spec.block_kv;
        body.extend([
            "max.u32 %r_kv_end, %r_kv_end, %r_kv;".into(),
            "sub.u32 %r_split_tiles, %r_kv_end, %r_kv;".into(),
            format!("add.u32 %r_split_tiles, %r_split_tiles, {};", tile * splits - 1),
            format!("div.u32 %r_split_tiles, %r_split_tiles, {};", tile * splits),
            format!("mul.lo.u32 %r_split_tiles, %r_split_tiles, {tile};"),
            "mad.lo.u32 %r_kv, %r_split, %r_split_tiles, %r_kv;".into(),
            "min.u32 %r_kv, %r_kv, %r_kv_end;".into(),
            "add.u32 %r_split_tiles, %r_kv, %r_split_tiles;".into(),
            "min.u32 %r_kv_end, %r_kv_end, %r_split_tiles;".into(),
        ]);
    }
}

/// Scales and masks the scores of a tile in the full-tile 2-row layout that Hopper RS-mode `wgmma.m64nNk16` and
/// Ampere/Ada/SM120 `mma.sync.m16n8k16` share (identical Table-139 4-lane per-row fragment layout: each thread holds
/// `row0 = %r_q_tok` and `row1 = %r_q_tok1`), and leaves each row's largest in `%f_row_max{0,1}` of all four lanes that
/// hold it.
/// Whether the 2-row forward softmax can keep `%f_m{0,1}` unscaled and fuse `s * scale_log2e - m * scale_log2e` into
/// a single `fma.rn.f32` per score element (FA3 fused-scale softmax).
pub(crate) fn fused_softmax_scale(spec: &AttentionCodegenSpec) -> bool {
    !matches!(spec.dtype, MmaDType::Tf32)
        && !spec.softcap
        && spec.surface.bias.is_none()
        && !spec.surface.query_scales
        && !spec.surface.key_scales
        && spec.surface.rounds.is_none()
        && spec.surface.sinks.is_none()
        && spec.surface.carried.is_none()
        && !spec.surface.fill
}

/// Whether 2-row forward softmax has register headroom for 2-way independent `max.f32`/`add.f32`
/// accumulators: `s_groups >= 16` (`block_kv >= 128`) already holds 64 live score accumulators, so
/// heavy-surface (`bias`/`fill`/`spans.bits`/multi-run) kernels sit at the 255-reg ceiling and keep 1-way.
fn two_row_two_way_ilp(spec: &AttentionCodegenSpec, s_groups: u32) -> bool {
    !(s_groups >= 16
        && (spec.surface.bias.is_some()
            || spec.surface.fill
            || spec.surface.spans.is_some_and(|s| s.bits || s.runs > 1)))
}

fn emit_two_row_scores(body: &mut Vec<String>, spec: &AttentionCodegenSpec, s_groups: u32) {
    emit_two_row_scores_cached(body, spec, s_groups, None);
}

fn emit_two_row_scores_cached(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    s_groups: u32,
    cached_kids: Option<&str>,
) {
    let fused_scale = fused_softmax_scale(spec);
    let two_way = two_row_two_way_ilp(spec, s_groups);
    body.extend([
        "// Full-tile 2-row online softmax (row0 = %r_q_tok, row1 = %r_q_tok1).".into(),
        "shl.b32 %r_kv_col, %r_col_lane, 1;".into(),
        "mov.f32 %f_row_max0, 0fFF800000;".into(),
        "mov.f32 %f_row_max1, 0fFF800000;".into(),
    ]);
    if two_way {
        body.extend([
            "mov.f32 %f_m0_new, 0fFF800000;".into(),
            "mov.f32 %f_m1_new, 0fFF800000;".into(),
        ]);
    }
    if fused_scale {
        // When runtime `scale_log2e <= 0`, prescale raw scores once before masking so `scale == 0` never forms
        // `(-inf) * 0 = NaN` and negative scales maximize scaled logits; positive scales skip in 1 uniform branch.
        let prescale_done = format!("L_SM2_PS_{}", body.len());
        body.push(format!("@%p_pos_scale bra {prescale_done};"));
        for r in 0..4 * s_groups {
            body.push(format!("mul.rn.f32 %f_s{r}, %f_s{r}, %f_scale;"));
        }
        body.push(format!("{prescale_done}:"));
    }
    // The thread's columns' bits, which start at `%r_kv_col`.
    for slot in ["0", "1"] {
        surface::emit_span_bits(body, spec, slot, "%r_kv", Some("%r_kv_col"));
    }
    if let Some(kids_base) = cached_kids {
        body.push(format!(
            "ld.shared.v2.u32 {{%r_kid_doc, %r_kid_uni}}, [{kids_base} + {}];",
            4 * spec.block_kv
        ));
    }
    let score = |body: &mut Vec<String>, cut: bool| {
        let needs_kv_tok = cut || spec.surface.bias.is_some() || spec.surface.key_scales;
        if cut && let Some(kids_base) = cached_kids {
            // `%r_kv_col` is always even and `kids_base` is 8-byte aligned, so each `(col_delta=0,1)` pair
            // loads in one `ld.shared.v2.u32` from `[%r_sf_a + 32*g]`.
            body.extend([
                "shl.b32 %r_sf_a, %r_kv_col, 2;".into(),
                format!("add.u32 %r_sf_a, {kids_base}, %r_sf_a;"),
            ]);
        }
        for g in 0..s_groups {
            let base_col = g * 8;
            let r0 = g * 4;
            if cut && cached_kids.is_some() {
                body.push(format!(
                    "ld.shared.v2.u32 {{%r_sf_kid, %r_kid_max}}, [%r_sf_a + {}];",
                    base_col * 4
                ));
            }
            let (odd_max0, odd_max1) = if two_way {
                ("%f_m0_new", "%f_m1_new")
            } else {
                ("%f_row_max0", "%f_row_max1")
            };
            for (col_delta, top_r, bot_r, max0, max1) in [
                (0u32, r0, r0 + 2, "%f_row_max0", "%f_row_max1"),
                (1u32, r0 + 1, r0 + 3, odd_max0, odd_max1),
            ] {
                let col_off = base_col + col_delta;
                if needs_kv_tok {
                    // Derive `%r_kv_tok` from loop-invariant `(%r_kv, %r_kv_col)` rather than an incremental
                    // chain so `ptxas` can rematerialize it across global `key_ids`/`bias` loads without spilling.
                    body.push("add.u32 %r_kv_tok, %r_kv, %r_kv_col;".into());
                    if col_off > 0 {
                        body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {col_off};"));
                    }
                }
                if cut {
                    if cached_kids.is_some() {
                        if col_delta == 1 {
                            body.push("mov.u32 %r_sf_kid, %r_kid_max;".into());
                        }
                    } else if !spec.varying_key_ids() {
                        surface::emit_key_id(body, spec, "0", "%r_kv_tok");
                    }
                }
                surface::emit_key_scale(body, spec, "%r_kv_tok");
                for (q_reg, slot, s_idx, max_reg) in [
                    ("%r_q_tok", "0", top_r, max0),
                    ("%r_q_tok1", "1", bot_r, max1),
                ] {
                    let sr = format!("%f_s{s_idx}");
                    if !fused_scale {
                        body.push(format!("mul.rn.f32 {sr}, {sr}, %f_scale;"));
                    }
                    surface::emit_scales(body, spec, slot, "%r_kv_tok", &sr);
                    emit_forward_softcap(body, spec, &sr);
                    surface::emit_bias(body, spec, slot, "%r_kv_tok", &sr);
                    if cut {
                        let row = surface::query_row(spec, slot);
                        emit_score_mask_pred(body, spec, (&row.tok, &row.pos), "%r_kv_tok");
                        if spec.varying_key_ids() {
                            surface::emit_key_id(body, spec, slot, "%r_kv_tok");
                        }
                        surface::emit_span_pred(body, spec, (slot, false), "%r_kv_tok", (col_off / 32, col_off % 32));
                        surface::emit_hide(body, spec, &sr, (q_reg, "%r_kv_tok"));
                    }
                    body.push(format!("max.f32 {max_reg}, {max_reg}, %f_s{s_idx};"));
                }
            }
        }
    };
    let cached_doc_whole = cached_kids.is_some() && spec.surface.spans.is_some_and(|s| s.ids && !s.bits);
    if spec.tiles_may_be_whole() || cached_doc_whole {
        // A warp whose rows all see every key of the tile (including uniform-doc packed tiles) skips the mask.
        let label = |what: &str| format!("L_SM2_{what}_{}", body.len());
        let (masked, scored) = (label("MASKED"), label("SCORED"));
        emit_tile_cut_check_cached(
            body,
            spec,
            (&surface::query_row(spec, "0"), &surface::query_row(spec, "1")),
            &["0", "1"],
            &masked,
            cached_doc_whole,
        );
        score(body, false);
        body.extend([format!("bra {scored};"), format!("{masked}:")]);
        score(body, true);
        body.push(format!("{scored}:"));
    } else {
        score(body, true);
    }
    if two_way {
        body.extend([
            "max.f32 %f_row_max0, %f_row_max0, %f_m0_new;".into(),
            "max.f32 %f_row_max1, %f_row_max1, %f_m1_new;".into(),
        ]);
    }
    for row_max in ["%f_row_max0", "%f_row_max1"] {
        for delta in [2u32, 1u32] {
            body.push(format!("mov.b32 %b_shfl_in, {row_max};"));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
            ));
            body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
            body.push(format!("max.f32 {row_max}, {row_max}, %f_shfl;"));
        }
    }
}

/// The first walk of a call that rounds its probabilities, in the 2-row layout: each row's peak (`%f_peak{0,1}`) takes
/// the tile's largest score.
fn emit_two_row_peaks(body: &mut Vec<String>, spec: &AttentionCodegenSpec, s_groups: u32) {
    emit_two_row_scores(body, spec, s_groups);
    body.extend(["max.f32 %f_peak0, %f_peak0, %f_row_max0;".into(), "max.f32 %f_peak1, %f_peak1, %f_row_max1;".into()]);
}

/// The first part of the full-tile 2-row online softmax (`emit_two_row_scores`): it finds each row's new maximum and the
/// factor `%f_alpha{0,1}` its output takes, turns the scores into probabilities in place and adds them into `%f_l{0,1}`.
/// It touches neither the output nor `P`, which a product of the tile before may still be using. A call that rounds its
/// probabilities takes its rows' peaks as their maxima from its first tile on, which no later tile passes.
fn emit_two_row_softmax(body: &mut Vec<String>, spec: &AttentionCodegenSpec, s_groups: u32) {
    emit_two_row_softmax_cached(body, spec, s_groups, None, |_| {});
}

/// Shared log2-unit maximum growth threshold before rescaling `O` (FA4 deferred rescale):
/// `0.0` for TF32 and probability-rounding walks, else up to `8.0` bounded by `P`'s dtype max under dropout.
fn softmax_rescale_growth(spec: &AttentionCodegenSpec) -> f32 {
    if spec.surface.rounds.is_some() || matches!(spec.dtype, MmaDType::Tf32) {
        0.0
    } else {
        match spec.surface.dropout {
            None => 8.0,
            Some(dropout) => (p_type_max(spec.dtype) / f32::from_bits(dropout.scale)).log2().min(8.0),
        }
    }
}

fn emit_two_row_softmax_cached(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    s_groups: u32,
    cached_kids: Option<&str>,
    after_scores: impl FnOnce(&mut Vec<String>),
) {
    let fused_scale = fused_softmax_scale(spec);
    let growth = softmax_rescale_growth(spec);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    emit_two_row_scores_cached(body, spec, s_groups, cached_kids);
    after_scores(body);
    if spec.surface.rounds.is_some() {
        body.extend(["max.f32 %f_row_max0, %f_row_max0, %f_peak0;".into(), "max.f32 %f_row_max1, %f_row_max1, %f_peak1;".into()]);
    }
    body.extend([
        "max.f32 %f_m0_new, %f_m0, %f_row_max0;".into(),
        "max.f32 %f_m1_new, %f_m1, %f_row_max1;".into(),
    ]);
    if growth > 0.0 {
        body.push("sub.f32 %f_tmp, %f_m0_new, %f_m0;".into());
        if fused_scale {
            body.push("mul.f32 %f_tmp, %f_tmp, %f_s_eff;".into());
        }
        body.push(format!("setp.gt.f32 %p_mask, %f_tmp, 0f{:08X};", growth.to_bits()));
        body.push("sub.f32 %f_tmp, %f_m1_new, %f_m1;".into());
        if fused_scale {
            body.push("mul.f32 %f_tmp, %f_tmp, %f_s_eff;".into());
        }
        body.extend([
            format!("setp.gt.f32 %p_m2, %f_tmp, 0f{:08X};", growth.to_bits()),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
            "vote.sync.ballot.b32 %r_ballot, %p_mask, 0xffffffff;".into(),
            "setp.ne.u32 %p_mask, %r_ballot, 0;".into(),
            "@!%p_mask mov.f32 %f_m0_new, %f_m0;".into(),
            "@!%p_mask mov.f32 %f_m1_new, %f_m1;".into(),
        ]);
    }
    for (m_reg, m_new, alpha_reg, all_masked_p) in [
        ("%f_m0", "%f_m0_new", "%f_alpha0", "%p_all_masked0"),
        ("%f_m1", "%f_m1_new", "%f_alpha1", "%p_all_masked1"),
    ] {
        body.push(format!("setp.eq.f32 {all_masked_p}, {m_new}, 0fFF800000;"));
        body.push(format!("sub.f32 {alpha_reg}, {m_reg}, {m_new};"));
        if fused_scale {
            body.push(format!("mul.f32 {alpha_reg}, {alpha_reg}, %f_s_eff;"));
        }
        body.push(format!(
            "selp.f32 {alpha_reg}, 0f00000000, {alpha_reg}, {all_masked_p};"
        ));
        body.push(format!("{ex2} {alpha_reg}, {alpha_reg};"));
        body.push(format!("mov.f32 {m_reg}, {m_new};"));
    }
    if fused_scale {
        // Precompute `-m * %f_s_eff` once per row (0.0 when all masked so `(-inf)*s_eff + 0 = -inf` with zero NaN
        // and no per-score `selp` inside the inner loop, while retaining real `%f_m{0,1}` for LSE).
        body.extend([
            "mul.f32 %f_m0_new, %f_m0, %f_s_eff;".into(),
            "neg.f32 %f_m0_new, %f_m0_new;".into(),
            "selp.f32 %f_m0_new, 0f00000000, %f_m0_new, %p_all_masked0;".into(),
            "mul.f32 %f_m1_new, %f_m1, %f_s_eff;".into(),
            "neg.f32 %f_m1_new, %f_m1_new;".into(),
            "selp.f32 %f_m1_new, 0f00000000, %f_m1_new, %p_all_masked1;".into(),
        ]);
    } else {
        body.extend([
            "selp.f32 %f_m0_new, 0f00000000, %f_m0, %p_all_masked0;".into(),
            "selp.f32 %f_m1_new, 0f00000000, %f_m1, %p_all_masked1;".into(),
        ]);
    }
    let two_way = two_row_two_way_ilp(spec, s_groups);
    body.extend([
        "mov.f32 %f_row_sum0, 0f00000000;".into(),
        "mov.f32 %f_row_sum1, 0f00000000;".into(),
    ]);
    if two_way {
        body.extend([
            "mov.f32 %f_row_max0, 0f00000000;".into(),
            "mov.f32 %f_row_max1, 0f00000000;".into(),
        ]);
    }
    let (odd_sum0, odd_sum1) = if two_way {
        ("%f_row_max0", "%f_row_max1")
    } else {
        ("%f_row_sum0", "%f_row_sum1")
    };
    for g in 0..s_groups {
        let r0 = g * 4;
        for (m_sub, regs) in [("%f_m0_new", [r0, r0 + 1]), ("%f_m1_new", [r0 + 2, r0 + 3])] {
            for r in regs {
                if fused_scale {
                    body.push(format!("fma.rn.f32 %f_s{r}, %f_s{r}, %f_s_eff, {m_sub};"));
                } else {
                    body.push(format!("sub.f32 %f_s{r}, %f_s{r}, {m_sub};"));
                }
            }
        }
        for r in r0..r0 + 4 {
            body.push(format!("{ex2} %f_s{r}, %f_s{r};"));
        }
        body.extend([
            format!("add.f32 %f_row_sum0, %f_row_sum0, %f_s{r0};"),
            format!("add.f32 {odd_sum0}, {odd_sum0}, %f_s{};", r0 + 1),
            format!("add.f32 %f_row_sum1, %f_row_sum1, %f_s{};", r0 + 2),
            format!("add.f32 {odd_sum1}, {odd_sum1}, %f_s{};", r0 + 3),
        ]);
        // The values take what the dropout keeps; the sums, every probability.
        if spec.surface.dropout.is_some() {
            for col_delta in 0..2u32 {
                body.push("add.u32 %r_kv_tok, %r_kv, %r_kv_col;".into());
                body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {};", g * 8 + col_delta));
                for (slot, r) in [("0", r0 + col_delta), ("1", r0 + 2 + col_delta)] {
                    surface::emit_drop(body, spec, slot, "%r_kv_tok");
                    body.push(format!("mul.f32 %f_s{r}, %f_s{r}, %f_drop;"));
                }
            }
        }
    }
    if two_way {
        body.extend([
            "add.f32 %f_row_sum0, %f_row_sum0, %f_row_max0;".into(),
            "add.f32 %f_row_sum1, %f_row_sum1, %f_row_max1;".into(),
        ]);
    }
    // Keep lane-local row sums inside the KV loop (`alpha` is uniform across each 4-lane row);
    // `emit_quad_sum_reduce` finalizes the 4-lane butterfly reduction once in the epilogue.
    body.extend([
        "fma.rn.f32 %f_l0, %f_l0, %f_alpha0, %f_row_sum0;".into(),
        "fma.rn.f32 %f_l1, %f_l1, %f_alpha1, %f_row_sum1;".into(),
    ]);
}

/// Finalizes lane-local 4-lane row sums once in the epilogue via `shfl.sync.bfly.b32`
/// (valid because each row's online-softmax rescale `alpha` is uniform across its 4 lanes).
fn emit_quad_sum_reduce(body: &mut Vec<String>, regs: &[&str]) {
    for reg in regs {
        for delta in [2u32, 1u32] {
            body.extend([
                format!("mov.b32 %b_shfl_in, {reg};"),
                format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"),
                "mov.b32 %f_shfl, %b_shfl_out;".into(),
                format!("add.f32 {reg}, {reg}, %f_shfl;"),
            ]);
        }
    }
}

/// The output takes its rows' new maxima: each of a thread's two rows its rescale (`%f_alpha0`, `%f_alpha1`),
/// skipping all `O` multiplies in one warp-ballot branch when every lane's rescale is `1.0`.
fn emit_two_row_rescale(body: &mut Vec<String>, o_groups: u32) {
    let skip_lbl = format!("L_2R_SKIP_RESCALE_{}", body.len());
    body.extend([
        "setp.ne.f32 %p_mask, %f_alpha0, 0f3f800000;".into(),
        "setp.ne.f32 %p_m2, %f_alpha1, 0f3f800000;".into(),
        "or.pred %p_mask, %p_mask, %p_m2;".into(),
        "vote.sync.ballot.b32 %r_ballot, %p_mask, 0xffffffff;".into(),
        "setp.eq.u32 %p_mask, %r_ballot, 0;".into(),
        format!("@%p_mask bra {skip_lbl};"),
    ]);
    for g in 0..o_groups {
        let r0 = g * 4;
        body.push(format!("mul.f32 %f_o{r0}, %f_o{r0}, %f_alpha0;"));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_alpha0;", r0 + 1, r0 + 1));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_alpha1;", r0 + 2, r0 + 2));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_alpha1;", r0 + 3, r0 + 3));
    }
    body.push(format!("{skip_lbl}:"));
}

/// Emits a Hopper consumer's way to its 64 rows' slot of probabilities (`probability_slot_bytes`, of a CTA's `slots` at
/// `at` past the shared memory, each `bytes`): the slot (`%r_p_slot`), its thread's place among the fragments
/// (`%r_p_mine`, 16 bytes each, a warpgroup's 128 of each four words side by side) and its rows' two words
/// (`%r_p_rows`), and the phase of the slot's barriers (`%r_p_phase`).
fn emit_probability_slot(body: &mut Vec<String>, (at, bytes): (u32, u32), slots: u32) {
    body.push(format!("add.u32 %r_p_slot, %r_smem32, {at};"));
    if slots > 1 {
        body.push(format!("mad.lo.u32 %r_p_slot, %r_local_q, {bytes}, %r_p_slot;"));
    }
    body.extend([
        "mad.lo.u32 %r_p_mine, %r_cons_tid, 16, %r_p_slot;".into(),
        "mad.lo.u32 %r_p_rows, %r_cons_tid, 8, %r_p_slot;".into(),
        format!("add.u32 %r_p_rows, %r_p_rows, {};", bytes - 1024 - 16),
        "mov.u32 %r_p_phase, 0;".into(),
    ]);
}

/// The second part: the output takes the rows' new maxima, and the probabilities are packed into register-resident `P`.
fn emit_two_row_rescale_and_pack_p(body: &mut Vec<String>, spec: &AttentionCodegenSpec, o_groups: u32, pv_steps: u32) {
    let pack_op = match spec.dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };
    emit_two_row_rescale(body, o_groups);
    debug_assert_ne!(spec.dtype, MmaDType::Tf32, "TF32 uses per-step emit_two_row_tf32_p_step");
    for step in 0..pv_steps {
        for (pair_idx, g) in [step * 2, step * 2 + 1].into_iter().enumerate() {
            let r0 = g * 4;
            for (is_bot, r_even, r_odd) in [(false, r0, r0 + 1), (true, r0 + 2, r0 + 3)] {
                let p_idx = step * 4 + (pair_idx as u32) * 2 + u32::from(is_bot);
                for r in [r_even, r_odd] {
                    surface::emit_round_codes(body, spec, &format!("%f_s{r}"));
                }
                body.push(format!("{pack_op} %r_p{p_idx}, %f_s{r_odd}, %f_s{r_even};"));
            }
        }
    }
}

/// Sets up lane indices for `emit_two_row_tf32_p_step` (once per tile before `P @ V`).
fn emit_two_row_tf32_p_setup(body: &mut Vec<String>) {
    body.extend([
        "and.b32 %r_pk_lo, %r_lane, 0xFFFFFFFC;".into(),
        "shr.u32 %r_pk_h, %r_col_lane, 1;".into(),
        "add.u32 %r_pk_lo, %r_pk_lo, %r_pk_h;".into(),
        "add.u32 %r_pk_hi, %r_pk_lo, 2;".into(),
        "and.b32 %r_pk_h, %r_col_lane, 1;".into(),
        "setp.ne.u32 %p_pk_odd, %r_pk_h, 0;".into(),
    ]);
}

/// Shuffles four f32/b32 score registers `[s0, s1, s2, s3]` into `%r_p0..3` for one `tf32` `P @ V` step.
fn emit_two_row_tf32_p_shuffle(body: &mut Vec<String>, src_regs: [&str; 4]) {
    // `a0` (row `g`, column `t`), `a1` (`g + 8`), `a2` (column `t + 4`), `a3`.
    for (k, (src, lo, hi)) in [
        ("%r_pk_lo", src_regs[0], src_regs[1]),
        ("%r_pk_lo", src_regs[2], src_regs[3]),
        ("%r_pk_hi", src_regs[0], src_regs[1]),
        ("%r_pk_hi", src_regs[2], src_regs[3]),
    ]
    .into_iter()
    .enumerate()
    {
        body.extend([
            format!("mov.b32 %r_pk_x0, {lo};"),
            format!("mov.b32 %r_pk_x1, {hi};"),
            format!("shfl.sync.idx.b32 %r_pk_x0, %r_pk_x0, {src}, 31, 0xffffffff;"),
            format!("shfl.sync.idx.b32 %r_pk_x1, %r_pk_x1, {src}, 31, 0xffffffff;"),
            format!("selp.b32 %r_p{k}, %r_pk_x1, %r_pk_x0, %p_pk_odd;"),
        ]);
    }
}

/// Packs one `tf32` `P @ V` step (`step`, 8 keys) from `%f_s{step*4..+4}` into `%r_p0..3` on demand,
/// keeping live `%r_p` at 4 registers instead of `4 * pv_steps`.
fn emit_two_row_tf32_p_step(body: &mut Vec<String>, spec: &AttentionCodegenSpec, step: u32) {
    let r0 = step * 4;
    for r in r0..r0 + 4 {
        surface::emit_round_codes(body, spec, &format!("%f_s{r}"));
    }
    let regs = [0, 1, 2, 3].map(|o| format!("%f_s{}", r0 + o));
    emit_two_row_tf32_p_shuffle(body, [&regs[0], &regs[1], &regs[2], &regs[3]]);
}

/// Whether a call's `mma.sync` products split each fp32 operand into exact TF32 parts (`AttentionSurface::highest` of a `tf32` call).
pub(super) fn splits_products(spec: &AttentionCodegenSpec) -> bool {
    spec.surface.highest && spec.dtype == MmaDType::Tf32
}

/// The output gradient's tile, `value_cols` wide: the type of its words (`grad_dtype`, fp32 where the call's gradient
/// arrives in fp32, `AttentionSurface::split_grads`) and the swizzle a box of them takes.
pub(super) fn grad_tile(spec: &AttentionCodegenSpec) -> (MmaDType, SwizzleMode) {
    let dtype = grad_dtype(spec.dtype, spec.surface.split_grads);
    (dtype, effective_local_swizzle(dtype, spec.value_cols(), spec.swizzle))
}

/// Emits the bit-exact 3-part TF32 split of fp32 operand registers `regs` (`x == xh + xm + xl`):
/// - `{prefix}h{i}`: nearest 11-bit TF32 (`+4096 & 0xFFFFE000`), leaving exact 13-bit residual `r1 = x - xh`.
/// - `{prefix}m{i}`: nearest 11-bit TF32 of `r1`, leaving exact 2-bit residual `xl = r1 - xm` (`|xl| <= 2^-22 |x|`).
///
/// Every part has at most 11 significant bits so Tensor Cores (`mma.sync...tf32`) drop zero mantissa bits.
/// A NaN propagates to `xl` via `sub.f32`.
pub(super) fn emit_tf32_split(body: &mut Vec<String>, regs: &[&str], prefix: &str) {
    for (i, reg) in regs.iter().enumerate() {
        body.extend([
            format!("add.u32 {prefix}h{i}, {reg}, 4096;"),
            format!("and.b32 {prefix}h{i}, {prefix}h{i}, 0xFFFFE000;"),
            format!("mov.b32 %f_split, {reg};"),
            format!("mov.b32 %f_split_hi, {prefix}h{i};"),
            "sub.f32 %f_split, %f_split, %f_split_hi;".into(),
            format!("mov.b32 {prefix}m{i}, %f_split;"),
            format!("add.u32 {prefix}m{i}, {prefix}m{i}, 4096;"),
            format!("and.b32 {prefix}m{i}, {prefix}m{i}, 0xFFFFE000;"),
            format!("mov.b32 %f_split_hi, {prefix}m{i};"),
            "sub.f32 %f_split, %f_split, %f_split_hi;".into(),
            format!("mov.b32 {prefix}l{i}, %f_split;"),
        ]);
    }
}

/// Emits the rounding of fp32 operand registers `regs`, which only the tensor cores read after it, to their nearest TF32
/// in place, as XLA's TF32 products round their operands (`cvt.rna`: ties away from zero): half a TF32 unit onto the
/// bits, which a carry takes into the exponent, before the tensor cores drop the 13 bits past TF32's 10, truncating
/// toward zero. A NaN keeps its bits, where the carry could make an infinity of it, or of NVIDIA's canonical
/// `0x7fffffff` a zero; an infinity's 13 bits are zero.
pub(crate) fn emit_tf32_nearest(body: &mut Vec<String>, regs: &[&str]) {
    for reg in regs {
        body.extend([format!("setp.nan.f32 %p_tf_nan, {reg}, {reg};"), format!("@!%p_tf_nan add.u32 {reg}, {reg}, 4096;")]);
    }
}

/// Whether a call rounds its staged tiles of fp32 operands to TF32 in shared memory once (`emit_tf32_round_tile`), which
/// every warp's products then read as they are: a TF32 call's whose products are whole (`splits_products` keeps them
/// exact for its parts).
pub(super) fn rounds_tiles(spec: &AttentionCodegenSpec) -> bool {
    spec.dtype == MmaDType::Tf32 && !splits_products(spec)
}

/// Emits the rounding of the fp32 words of a staged tile, `bytes` (a multiple of 16) from `base`, to their nearest TF32 in
/// place, 16 bytes a thread at a time over `threads` threads (`emit_tf32_nearest`'s rounding, with the 13 bits past
/// TF32's 10 cleared so that a word stays the fp32 number it stands for, and so is rounded again as it is): once a tile,
/// where every warp's products read it. The caller orders the stores before the products' loads.
pub(crate) fn emit_tf32_round_tile(body: &mut Vec<String>, (base, bytes): (&str, u32), (tid, threads): (&str, u32), tag: &str) {
    body.extend([
        format!("shl.b32 %r_tf_at, {tid}, 4;"),
        format!("L_TF_{tag}:"),
        format!("setp.ge.u32 %p_tf_end, %r_tf_at, {bytes};"),
        format!("@%p_tf_end bra L_TF_{tag}_END;"),
        format!("add.u32 %r_tf_addr, {base}, %r_tf_at;"),
        "ld.shared.v4.b32 {%r_tf0, %r_tf1, %r_tf2, %r_tf3}, [%r_tf_addr];".into(),
    ]);
    for reg in ["%r_tf0", "%r_tf1", "%r_tf2", "%r_tf3"] {
        body.extend([
            format!("setp.nan.f32 %p_tf_nan, {reg}, {reg};"),
            format!("@!%p_tf_nan add.u32 {reg}, {reg}, 4096;"),
            format!("@!%p_tf_nan and.b32 {reg}, {reg}, 0xFFFFE000;"),
        ]);
    }
    body.extend([
        "st.shared.v4.b32 [%r_tf_addr], {%r_tf0, %r_tf1, %r_tf2, %r_tf3};".into(),
        format!("add.u32 %r_tf_at, %r_tf_at, {};", threads * 16),
        format!("bra L_TF_{tag};"),
        format!("L_TF_{tag}_END:"),
    ]);
}

/// The exact ordered `(A_part, B_part)` TF32 MMA terms emitted by `emit_split_products` for
/// `precision="highest"` (`x == xh + xm + xl`, omitted terms `<= 2^-33`). Shared single source of
/// truth between codegen and `cost.rs` so CM02 pricing matches the emitted MMA multiplicity (`6x`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tf32SplitPart {
    Hi,
    Mid,
    Lo,
}

pub(crate) const SPLIT_PRODUCT_TERMS: &[(Tf32SplitPart, Tf32SplitPart)] = &[
    (Tf32SplitPart::Lo, Tf32SplitPart::Hi),
    (Tf32SplitPart::Hi, Tf32SplitPart::Lo),
    (Tf32SplitPart::Mid, Tf32SplitPart::Mid),
    (Tf32SplitPart::Mid, Tf32SplitPart::Hi),
    (Tf32SplitPart::Hi, Tf32SplitPart::Mid),
    (Tf32SplitPart::Hi, Tf32SplitPart::Hi),
];

/// Emits `acc += A · B` of one `mma.sync` `k=8` step whose fp32 operands are split into 3 exact TF32 parts
/// (`emit_tf32_split`: `x == xh + xm + xl`, zero bits dropped by Tensor Cores). Accumulates all
/// `SPLIT_PRODUCT_TERMS` from zero into `%f_split_lo0..3` before adding once into `acc` (avoiding
/// running-sum swamping and matching IEEE FP32 accuracy). The trailing `bar.warp.sync 0xffffffff` is
/// already converged (right after `mma.sync.aligned`) and prevents `ptxas` from hoisting independent
/// `%f_split_lo0..3` chains across unrolled `g`/`step` iterations (`0 B` spill).
pub(super) fn emit_split_products(body: &mut Vec<String>, dtype: MmaDType, acc: [&str; 4]) {
    let a_regs = |part: Tf32SplitPart| match part {
        Tf32SplitPart::Hi => "{%r_sah0, %r_sah1, %r_sah2, %r_sah3}",
        Tf32SplitPart::Mid => "{%r_sam0, %r_sam1, %r_sam2, %r_sam3}",
        Tf32SplitPart::Lo => "{%r_sal0, %r_sal1, %r_sal2, %r_sal3}",
    };
    let b_regs = |part: Tf32SplitPart| match part {
        Tf32SplitPart::Hi => "{%r_sbh0, %r_sbh1}",
        Tf32SplitPart::Mid => "{%r_sbm0, %r_sbm1}",
        Tf32SplitPart::Lo => "{%r_sbl0, %r_sbl1}",
    };
    let lo = "{%f_split_lo0, %f_split_lo1, %f_split_lo2, %f_split_lo3}";
    body.extend([
        "mov.f32 %f_split_lo0, 0f00000000;".into(),
        "mov.f32 %f_split_lo1, 0f00000000;".into(),
        "mov.f32 %f_split_lo2, 0f00000000;".into(),
        "mov.f32 %f_split_lo3, 0f00000000;".into(),
    ]);
    for &(ap, bp) in SPLIT_PRODUCT_TERMS {
        body.push(dtype.mma_sync_instruction(lo, a_regs(ap), b_regs(bp), lo, "%r_zero", "%r_zero"));
    }
    for (i, dst) in acc.iter().enumerate() {
        body.push(format!("add.f32 {dst}, {dst}, %f_split_lo{i};"));
    }
    body.push("bar.warp.sync 0xffffffff;".into());
}

/// The registers of a TF32 call's rounding (`emit_tf32_nearest`, `emit_tf32_round_tile`) or split products
/// (`emit_tf32_split`, `emit_split_products`), none where the call is not TF32.
pub(super) fn tf32_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if spec.dtype != MmaDType::Tf32 {
        return Vec::new();
    }
    if !splits_products(spec) {
        return vec![
            PtxRegDecl::named(PtxType::Pred, &["%p_tf_nan", "%p_tf_end", "%p_tf_first"]),
            PtxRegDecl::named(PtxType::B32, &["%r_tf0", "%r_tf1", "%r_tf2", "%r_tf3"]),
            PtxRegDecl::named(PtxType::U32, &["%r_tf_at", "%r_tf_addr"]),
        ];
    }
    vec![
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_sah0", "%r_sah1", "%r_sah2", "%r_sah3",
                "%r_sam0", "%r_sam1", "%r_sam2", "%r_sam3",
                "%r_sal0", "%r_sal1", "%r_sal2", "%r_sal3",
                "%r_sbh0", "%r_sbh1", "%r_sbm0", "%r_sbm1", "%r_sbl0", "%r_sbl1",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_split", "%f_split_hi", "%f_split_lo0", "%f_split_lo1", "%f_split_lo2", "%f_split_lo3"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_sp_k", "%r_sp_at", "%r_sp_in", "%r_sp_qa", "%r_sp_ka", "%r_sp_ac", "%r_sp_bc"],
        ),
        PtxRegDecl::named(PtxType::Pred, &["%p_sp"]),
    ]
}

/// The registers `emit_two_row_tf32_p_step` takes.
fn tf32_p_registers() -> [PtxRegDecl; 2] {
    [
        PtxRegDecl::named(PtxType::U32, &["%r_pk_lo", "%r_pk_hi", "%r_pk_h", "%r_pk_x0", "%r_pk_x1"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_pk_odd"]),
    ]
}

/// The largest finite value of `P` packed in `dtype` for a product with the values.
fn p_type_max(dtype: MmaDType) -> f32 {
    match dtype {
        MmaDType::F16 => 65504.0,
        MmaDType::F8E4M3 => 448.0,
        MmaDType::F8E5M2 => 57344.0,
        MmaDType::NvFp4 | MmaDType::MxFp4 => 6.0,
        MmaDType::Bf16 | MmaDType::Tf32 => f32::MAX,
    }
}

/// Shared full-tile 2-row `LSE` + normalized `O` epilogue for Hopper `wgmma` and `mma.sync`.
fn emit_two_row_o_epilogue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    o_groups: u32,
    lbl_prefix: &str,
) {
    let rows = [surface::query_row(spec, "0"), surface::query_row(spec, "1")];
    emit_two_row_o_epilogue_regs(
        body,
        spec,
        o_groups,
        lbl_prefix,
        (&rows[0], &rows[1]),
        ("%f_o", "%f_m0", "%f_m1", "%f_l0", "%f_l1"),
    );
}

fn emit_two_row_o_epilogue_regs(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    o_groups: u32,
    lbl_prefix: &str,
    (row0, row1): (&surface::QueryRow, &surface::QueryRow),
    (o_prefix, m0, m1, l0, l1): (&str, &str, &str, &str, &str),
) {
    for (l, inv_l) in [(l0, "%f_inv_l0"), (l1, "%f_inv_l1")] {
        body.extend([
            format!("setp.eq.f32 %p_zero_l, {l}, 0f00000000;"),
            format!("selp.f32 %f_l_safe, 0f3f800000, {l}, %p_zero_l;"),
        ]);
        surface::emit_reciprocal(body, spec, inv_l, "%f_l_safe");
    }
    if fused_softmax_scale(spec) {
        for m in [m0, m1] {
            body.extend([
                format!("setp.ne.f32 %p_zero_l, {m}, 0fFF800000;"),
                format!("@%p_zero_l mul.f32 {m}, {m}, %f_s_eff;"),
            ]);
        }
    }
    body.push("setp.eq.u32 %p_lse_w, %r_col_lane, 0;".into());
    emit_lse_store_regs(body, spec, row0, m0, l0, &format!("{lbl_prefix}_SKIP_LSE0"));
    emit_lse_store_regs(body, spec, row1, m1, l1, &format!("{lbl_prefix}_SKIP_LSE1"));
    body.extend([
        "ld.param.u64 %rd_out, [ptr_o];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "shl.b32 %r_col_base, %r_col_lane, 1;".into(),
    ]);
    let hoist_col =
        spec.surface.gate.is_none() && !spec.value_parts_overlap() && spec.value_dim == spec.value_cols();
    let out_elem = if !spec.writes_partials() && spec.narrow_output() {
        spec.dtype.checked_tile_bytes(1).unwrap_or(2)
    } else {
        4
    };
    for ((row, first, inv_l), slot) in [(row0, 0u32, "%f_inv_l0"), (row1, 2u32, "%f_inv_l1")].into_iter().zip(0..) {
        let lbl = format!("{lbl_prefix}_O_{slot}");
        body.extend([format!("setp.lt.u32 %p_in_q, {}, %r_seq_q;", row.tok), format!("@!%p_in_q bra {lbl};")]);
        emit_output_row_address(body, spec, row, "%rd_bh_off", "%rd_out");
        if hoist_col {
            body.extend([
                format!("mul.wide.u32 %rd_o_at, %r_col_base, {out_elem};"),
                "add.u64 %rd_bh_off, %rd_bh_off, %rd_o_at;".into(),
            ]);
        }
        for g in 0..o_groups {
            let (r_even, r_odd) = (g * 4 + first, g * 4 + first + 1);
            body.extend([
                format!("mul.f32 {o_prefix}{r_even}, {o_prefix}{r_even}, {inv_l};"),
                format!("mul.f32 {o_prefix}{r_odd}, {o_prefix}{r_odd}, {inv_l};"),
            ]);
            let col_spec = if hoist_col {
                (None, g * 8)
            } else {
                body.push(format!("add.u32 %r_col_cur, %r_col_base, {};", g * 8));
                (Some("%r_col_cur"), 0)
            };
            emit_output_values(
                body,
                spec,
                "%rd_bh_off",
                col_spec,
                &[format!("{o_prefix}{r_even}"), format!("{o_prefix}{r_odd}")],
                "",
            );
        }
        body.push(format!("{lbl}:"));
    }
}

/// The 2-row state that each thread of Hopper `wgmma` and `mma.sync` starts from: its rows' peaks and totals and, where
/// the call carries them, its output fragment's sums of values.
fn emit_two_row_initial(body: &mut Vec<String>, spec: &AttentionCodegenSpec, o_groups: u32, lbl_prefix: &str) {
    let rows = [surface::query_row(spec, "0"), surface::query_row(spec, "1")];
    surface::emit_initial_row(body, spec, &rows[0], ("%f_m0", "%f_l0", "%f_sf_al0"), &format!("{lbl_prefix}_0"));
    surface::emit_initial_row(body, spec, &rows[1], ("%f_m1", "%f_l1", "%f_sf_al1"), &format!("{lbl_prefix}_1"));
    // Place any non-zero initial total (sinks or carried state) on `%r_col_lane == 0` alone so the
    // epilogue's 4-lane `emit_quad_sum_reduce` recovers the exact initial total once per row.
    if spec.surface.starts_with_state() {
        body.extend([
            "setp.eq.u32 %p_mask, %r_col_lane, 0;".into(),
            "selp.f32 %f_l0, %f_l0, 0f00000000, %p_mask;".into(),
            "selp.f32 %f_l1, %f_l1, 0f00000000, %p_mask;".into(),
        ]);
    }
    if spec.surface.rounds.is_some() {
        body.extend(["mov.f32 %f_peak0, 0fFF800000;".into(), "mov.f32 %f_peak1, 0fFF800000;".into()]);
    }
    for i in 0..o_groups * 4 {
        body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
    }
    if !surface::starts_with_values(spec) {
        return;
    }
    body.push("shl.b32 %r_col_base, %r_col_lane, 1;".into());
    for (row, first, slot) in [(&rows[0], 0u32, "0"), (&rows[1], 2, "1")] {
        body.push(format!("setp.lt.u32 %p_in_q, {}, %r_seq_q;", row.tok));
        surface::emit_initial_values_row(body, spec, "%rd_bh_off", row);
        body.extend([
            "mul.wide.u32 %rd_off, %r_col_base, 4;".into(),
            "add.u64 %rd_bh_off, %rd_bh_off, %rd_off;".into(),
        ]);
        let alpha = surface::carried_alpha(spec, slot);
        for g in 0..o_groups {
            let (even, odd) = (g * 4 + first, g * 4 + first + 1);
            let guard = if spec.value_dim != spec.value_cols() {
                body.push(format!("add.u32 %r_col_cur, %r_col_base, {};", g * 8));
                emit_value_columns_bound(body, spec, (Some("%r_col_cur"), 0), "@%p_in_q ")
            } else {
                "@%p_in_q ".into()
            };
            let byte_off = g * 32;
            let addr = if byte_off == 0 { "[%rd_bh_off]".to_string() } else { format!("[%rd_bh_off + {byte_off}]") };
            body.push(format!("{guard}ld.global.v2.f32 {{%f_o{even}, %f_o{odd}}}, {addr};"));
            if let Some(alpha) = &alpha {
                body.extend([format!("mul.f32 %f_o{even}, %f_o{even}, {alpha};"), format!("mul.f32 %f_o{odd}, %f_o{odd}, {alpha};")]);
            }
        }
    }
}

/// Emits stage-to-bar offset & wrap-only phase parity update for a `stages`-slot mbarrier ring.
fn emit_ring_advance(body: &mut Vec<String>, stages: u32, label_prefix: &str) {
    if stages == 1 {
        body.push("xor.b32 %r_phase, %r_phase, 1;".into());
    } else {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push(format!("@!%p_wrap bra L_{label_prefix}_NO_WRAP;"));
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("xor.b32 %r_phase, %r_phase, 1;".into());
        body.push(format!("L_{label_prefix}_NO_WRAP:"));
    }
}

/// Emits `%rd_off`, the byte offset of row `row`'s statistic: of `[BH, Sq]` (`[B, Hq, Sq]`), or split, of its part in
/// `[BH, Sq, splits]`.
fn emit_stats_offset(body: &mut Vec<String>, spec: &AttentionCodegenSpec, row: &surface::QueryRow) {
    body.extend([
        format!("mul.wide.u32 %rd_off, {}, %r_seq_q;", row.bh),
        format!("cvt.u64.u32 %rd_tmp, {};", row.tok),
        "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
    ]);
    if spec.writes_partials() && spec.kv_splits > 1 {
        body.extend([
            format!("mul.lo.u64 %rd_off, %rd_off, {};", spec.kv_splits),
            "cvt.u64.u32 %rd_tmp, %r_split;".into(),
            "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
        ]);
    }
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
}

/// Emits row `row`'s `LSE = m + log2(l)` (by powers of 2, as every statistic of Rime's) where `%p_lse_w` holds and its
/// query is one.
pub(crate) fn emit_lse_store_regs(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    row: &surface::QueryRow,
    m_reg: &str,
    l_reg: &str,
    label_skip: &str,
) {
    body.push(format!("setp.lt.u32 %p_in_q, {}, %r_seq_q;", row.tok));
    body.push("and.pred %p_in_q, %p_in_q, %p_lse_w;".into());
    // Every part of the value head finds the same LSE; the first writes it.
    if spec.value_parts() > 1 {
        body.push("and.pred %p_in_q, %p_in_q, %p_vpart0;".into());
    }
    body.push(format!("@!%p_in_q bra {label_skip};"));
    body.push(format!("lg2.approx.f32 %f_log_l, {l_reg};"));
    body.push(format!("add.f32 %f_lse, {m_reg}, %f_log_l;"));
    body.push("ld.param.u64 %rd_lse, [ptr_lse];".into());
    body.push("cvta.to.global.u64 %rd_lse, %rd_lse;".into());
    emit_stats_offset(body, spec, row);
    body.push("add.u64 %rd_lse, %rd_lse, %rd_off;".into());
    body.push("st.global.f32 [%rd_lse], %f_lse;".into());
    // What of `m + log2(l)` the rounded LSE lost, exactly (Knuth's two-sum, whichever is larger): `ulp(lse)` of `log2(l)`
    // where the peak is large (2^-18 at 46), and all of it where a fill's logit is so large that the sum rounds to `m`.
    // A row of no keys (an LSE of `-inf`) has none.
    if spec.keeps_tail() {
        body.extend([
            format!("sub.f32 %f_lse_tail, %f_lse, {m_reg};"),
            "sub.f32 %f_lse_ta, %f_lse, %f_lse_tail;".into(),
            format!("sub.f32 %f_lse_ta, {m_reg}, %f_lse_ta;"),
            "sub.f32 %f_lse_tail, %f_log_l, %f_lse_tail;".into(),
            "add.f32 %f_lse_tail, %f_lse_ta, %f_lse_tail;".into(),
            "setp.gt.f32 %p_lse_tf, %f_lse, 0fFF800000;".into(),
            "selp.f32 %f_lse_tail, %f_lse_tail, 0f00000000, %p_lse_tf;".into(),
            "ld.param.u64 %rd_lse, [ptr_lse_tail];".into(),
            "cvta.to.global.u64 %rd_lse, %rd_lse;".into(),
            "add.u64 %rd_lse, %rd_lse, %rd_off;".into(),
            "st.global.f32 [%rd_lse], %f_lse_tail;".into(),
        ]);
    }
    body.push(format!("{label_skip}:"));
}

/// Emits `dst = base + (row `row` of the output) * its bytes`: `f32` rows of the output's layout, the queries' type
/// where it is narrow (`narrow_output`), or, writing partials, the row of its part in `[BH, Sq, splits, Dv]`; from the
/// first column of the CTA's part of the value head (`value_parts`).
pub(crate) fn emit_output_row_address(body: &mut Vec<String>, spec: &AttentionCodegenSpec, row: &surface::QueryRow, dst: &str, base: &str) {
    if spec.writes_partials() {
        body.extend([
            format!("mul.wide.u32 {dst}, {}, %r_seq_q;", row.bh),
            format!("cvt.u64.u32 %rd_tmp, {};", row.tok),
            format!("add.u64 {dst}, {dst}, %rd_tmp;"),
        ]);
        if spec.kv_splits > 1 {
            body.extend([
                format!("mul.lo.u64 {dst}, {dst}, {};", spec.kv_splits),
                "cvt.u64.u32 %rd_tmp, %r_split;".into(),
                format!("add.u64 {dst}, {dst}, %rd_tmp;"),
            ]);
        }
        body.extend([format!("mul.lo.u64 {dst}, {dst}, {};", 4 * spec.value_dim), format!("add.u64 {dst}, {dst}, {base};")]);
        surface::emit_part_columns(body, spec, dst, 4);
    } else {
        let elem = if spec.narrow_output() { spec.dtype.checked_tile_bytes(1).unwrap_or(2) } else { 4 };
        surface::emit_row_address(body, spec, Side::Query, dst, base, (&row.tok, "%r_seq_q"), (&row.bh, &row.head), elem * spec.value_dim);
        surface::emit_part_columns(body, spec, dst, elem);
        surface::emit_gate_rows(body, spec, row, elem * spec.value_dim);
    }
}

/// Emits the store of the output's columns from `col` on (`col_reg` a register holding it, else the immediate `col`), the
/// values in `regs` (an even count), of the row at `row` under `pred` (`""` none): `f32`, or pairs in the queries' type
/// where the output is narrow (`narrow_output`). A gated output stores them before its gate where the forward keeps them
/// (`%rd_ou_row`), then gated (`surface::emit_gate_values`). A value head narrower than its tile (`value_cols`) has no
/// columns past it: the columns of one call lie on one side of its end (of 8 columns each, as its width is), a call
/// known to lie past it stores nothing, and one whose columns a register holds stores under their bound.
fn emit_output_values(body: &mut Vec<String>, spec: &AttentionCodegenSpec, row: &str, (col_reg, col): (Option<&str>, u32), regs: &[String], pred: &str) {
    if value_columns_past(spec, (col_reg, col)) {
        return;
    }
    // The last part of an overlapping value head leaves the columns the part before writes (`value_parts_overlap`): a
    // call's columns lie in one group of 16, which the parts' first columns are multiples of.
    let kept;
    let pred = if spec.value_parts_overlap() {
        body.push(format!("add.u32 %r_vkeep_at, %r_vpart_col, {};", col_reg.unwrap_or("0")));
        if col > 0 {
            body.push(format!("add.u32 %r_vkeep_at, %r_vkeep_at, {col};"));
        }
        body.push("setp.ge.u32 %p_vkeep, %r_vkeep_at, %r_vpart_keep;".into());
        if let Some(guard) = pred.trim().strip_prefix('@') {
            body.push(format!("and.pred %p_vkeep, %p_vkeep, {guard};"));
        }
        kept = "@%p_vkeep ".to_string();
        kept.as_str()
    } else {
        pred
    };
    let bounded = emit_value_columns_bound(body, spec, (col_reg, col), pred);
    let pred = bounded.as_str();
    let elem = if spec.narrow_output() { spec.dtype.checked_tile_bytes(1).unwrap_or(2) } else { 4 };
    let store = |body: &mut Vec<String>, row: &str| {
        let addr = match col_reg {
            Some(reg) => {
                body.extend([format!("mul.wide.u32 %rd_o_at, {reg}, {elem};"), format!("add.u64 %rd_o_at, %rd_o_at, {row};")]);
                "%rd_o_at".to_string()
            }
            None => row.to_string(),
        };
        let first = if col_reg.is_some() { 0 } else { col * elem };
        let at = |bytes: u32| if bytes == 0 { format!("[{addr}]") } else { format!("[{addr} + {bytes}]") };
        let put = |body: &mut Vec<String>, ty: &str, words: &[String]| {
            for (k, chunk) in words.chunks(4).enumerate() {
                let place = at(first + (k as u32) * 16);
                body.push(match chunk.len() {
                    4 => format!("{pred}st.global.v4.{ty} {place}, {{{}}};", chunk.join(", ")),
                    2 => format!("{pred}st.global.v2.{ty} {place}, {{{}}};", chunk.join(", ")),
                    _ => format!("{pred}st.global.{ty} {place}, {};", chunk[0]),
                });
            }
        };
        // An output in fp32 (of a `tf32` call's queries' type) stores as the accumulators hold it.
        if !spec.narrow_output() || spec.dtype == MmaDType::Tf32 {
            put(body, "f32", regs);
            return;
        }
        let cvt = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
        let words: Vec<String> = (0..regs.len() / 2).map(|i| format!("%r_o_pk{i}")).collect();
        for (word, pair) in words.iter().zip(regs.chunks(2)) {
            body.push(format!("{cvt} {word}, {}, {};", pair[1], pair[0]));
        }
        put(body, "b32", &words);
    };
    if let Some(gate) = spec.surface.gate.filter(|_| !spec.writes_partials()) {
        if gate.keeps_ungated {
            store(body, "%rd_ou_row");
        }
        surface::emit_gate_values(body, spec, (col_reg, col), regs, pred);
    }
    store(body, row);
}

/// Whether the value head's columns from `col` on (`col_reg` a register holding them, else the immediate `col`) lie past
/// a head narrower than its tile (`value_cols`), as known when they are emitted: of one part, at known columns.
fn value_columns_past(spec: &AttentionCodegenSpec, (col_reg, col): (Option<&str>, u32)) -> bool {
    col_reg.is_none() && spec.value_parts() == 1 && col >= spec.value_dim
}

/// The guard of an access to the value head's columns from `col` on (`col_reg` a register holding them, else the
/// immediate `col`), under `pred` (`""` none), the columns of one access on one side of the head's end (8 of them each, as
/// a head's width is): `pred`, beside the columns' bound in `%p_ocol` where the head is narrower than its tile
/// (`value_cols`) and where they are is known only as the kernel runs (a register's, or past a part's first column).
fn emit_value_columns_bound(body: &mut Vec<String>, spec: &AttentionCodegenSpec, (col_reg, col): (Option<&str>, u32), pred: &str) -> String {
    let parted = spec.value_parts() > 1;
    if spec.value_dim == spec.value_cols() || col_reg.is_none() && !parted {
        return pred.to_string();
    }
    // The columns' first of the head: past the part's first (`%r_vpart_col`) where the head is in parts.
    let first = match col_reg {
        Some(reg) if parted => {
            body.push(format!("add.u32 %r_ocol_at, %r_vpart_col, {reg};"));
            "%r_ocol_at"
        }
        Some(reg) => reg,
        None => "%r_vpart_col",
    };
    body.extend([format!("add.u32 %r_ocol_at, {first}, {col};"), format!("setp.lt.u32 %p_ocol, %r_ocol_at, {};", spec.value_dim)]);
    if let Some(guard) = pred.trim().strip_prefix('@') {
        body.push(format!("and.pred %p_ocol, %p_ocol, {guard};"));
    }
    "@%p_ocol ".into()
}

/// Emits `%r_v_part_off`, where a forward reads its part of the values (`value_parts`) from the keys' tile
/// (`values_share_keys`): the bytes before the part's first column in a tile `layout` lays out, whose atoms (or rows)
/// that column starts.
fn emit_shared_values_offset(body: &mut Vec<String>, spec: &AttentionCodegenSpec, layout: &ComposedLayout) {
    if spec.values_share_keys() && spec.value_parts() > 1 {
        let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
        let flat = layout.layout.flatten().expect("valid cute tile layout");
        let per_column = if flat.modes.len() == 3 {
            elem * (flat.modes[2].shape as u32)
        } else {
            elem
        };
        body.push(format!("mul.lo.u32 %r_v_part_off, %r_vpart_col, {per_column};"));
    }
}

/// The instruction that sets `dst` to a stage's values from its keys at `keys`: the keys' own tile, at the part's
/// columns (`emit_shared_values_offset`), where the forward reads its values from it, else the tile `kv_tile_bytes` past.
fn values_at(spec: &AttentionCodegenSpec, dst: &str, keys: &str, kv_tile_bytes: u32) -> String {
    match (spec.values_share_keys(), spec.value_parts() > 1) {
        (true, true) => format!("add.u32 {dst}, {keys}, %r_v_part_off;"),
        (true, false) => format!("mov.u32 {dst}, {keys};"),
        (false, _) => format!("add.u32 {dst}, {keys}, {kv_tile_bytes};"),
    }
}

/// Emits, where a forward gathers its values a row at a time from `src` and takes a part of them (`value_parts`), the
/// address `%rd_v_part` of the part's first column of `src`'s first row, and returns the register its rows start at.
fn emit_values_source(body: &mut Vec<String>, spec: &AttentionCodegenSpec, src: &'static str) -> Source {
    if spec.value_parts() == 1 || spec.values_share_keys() {
        return Source { at: src, first: None };
    }
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    body.extend([format!("mul.wide.u32 %rd_v_part, %r_vpart_col, {elem};"), format!("add.u64 %rd_v_part, %rd_v_part, {src};")]);
    Source { at: "%rd_v_part", first: Some("%r_vpart_col") }
}

/// Where a gather's rows start (`emit_key_gather`): the operand's register, and where they start a part of its rows,
/// the register of the part's first column.
#[derive(Clone, Copy)]
struct Source {
    at: &'static str,
    first: Option<&'static str>,
}

impl From<&'static str> for Source {
    fn from(at: &'static str) -> Self {
        Self { at, first: None }
    }
}

/// The registers of a forward's part of the values (`emit_shared_values_offset`, `emit_values_source`, and the column of
/// its tensor map's boxes).
fn value_part_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if spec.value_parts() == 1 {
        return Vec::new();
    }
    vec![PtxRegDecl::named(PtxType::U32, &["%r_v_part_off", "%r_v_part_col"]), PtxRegDecl::named(PtxType::U64, &["%rd_v_part"])]
}

/// The column of the values' tensor map where the CTA's part of them starts, for `emit_key_tile` (`None` for one part).
fn values_columns(spec: &AttentionCodegenSpec) -> Option<(&'static str, &'static str)> {
    (spec.value_parts() > 1).then_some(("%r_vpart_col", "%r_v_part_col"))
}

/// Emits the forward's way to its keys and values: their tensor maps, or the addresses of a cache's rows it gathers.
fn emit_key_sources(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if spec.gathers_keys() {
        body.extend([
            "ld.param.u64 %rd_k, [ptr_k];".into(),
            "cvta.to.global.u64 %rd_k, %rd_k;".into(),
            "ld.param.u64 %rd_v, [ptr_v];".into(),
            "cvta.to.global.u64 %rd_v, %rd_v;".into(),
        ]);
    } else {
        body.extend([
            "mov.u64 %rd_tmap_k, tmap_k;".into(),
            "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
            "mov.u64 %rd_tmap_v, tmap_v;".into(),
            "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
        ]);
    }
}

/// Exact count of 32-bit scalar registers live across `mbarrier.try_wait` in a paged TMA loader warp
/// (loop/ring/page-coord state plus 2 regs per 64-bit pointer), bounding the pre-wait `%r_kv_pg` bank
/// inside `loader_regs` without spilling `setmaxnreg.dec` producer warpgroups.
const fn loader_live_regs(persistent: bool, split_kv_ring: bool, rounds: bool, has_sources: bool) -> u32 {
    // Common live state: smem32, kv, kv_end, stage, phase, loads, table_last, kv_head, kv_in, kv_pidx, bar, parity (12)
    // plus rd_pages (2) and TMA descriptor/table pointers.
    if persistent {
        // One tmap (2) + rd_pages_base (2) + rd_kv_lens_base (2) + batch/stride/total/table_cols/reach/seq_q/pf_len (7).
        12 + 8 + 7 + if has_sources { 4 } else { 0 }
    } else {
        // Both tmap_k and tmap_v (4) + split/values_ring bar & addr regs (4: empty_bar, vfull_bar, vempty_bar, v_addr)
        // + optional double-walk (3).
        12 + 6 + if split_kv_ring { 4 } else { 0 } + if rounds { 3 } else { 0 }
    }
}

/// Pre-wait page-table prefetch mode for a TMA key/value tile of `rows` rows from a paged cache.
#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyPagePrefetch {
    /// Unpaged or gathered cache.
    None,
    /// `pages.size > rows`: carry `%r_kv_page` across consecutive sub-tiles in the same clamped page.
    CarrySinglePage,
    /// `pages.size == rows`: prefetch the tile's single page entry into `%r_kv_page` before empty-wait.
    SinglePage,
    /// `pages.size < rows`: batch-prefetch the first `prefetched` pages (`1..=rows/per`, bounded by the loader
    /// warp's actual register budget minus `loader_live_regs`) into `%r_kv_pg0..prefetched` ahead of empty-wait,
    /// streaming any remaining pages via `%r_kv_pidx + page` while the prefetched TMA boxes are already in flight.
    MultiPage { prefetched: u32 },
}

fn key_tile_page_prefetch(
    spec: &AttentionCodegenSpec,
    rows: u32,
    loader_regs: u32,
    live_regs: u32,
    shared_kv_loader: bool,
) -> KeyPagePrefetch {
    let Some(KeyCache { pages: Some(pages), .. }) = spec.surface.cache else {
        return KeyPagePrefetch::None;
    };
    if spec.gathers_keys() {
        return KeyPagePrefetch::None;
    }
    let per = surface::keys_a_load(spec, rows);
    let n_pages = rows / per;
    if n_pages == 1 {
        if pages.size > rows { KeyPagePrefetch::CarrySinglePage } else { KeyPagePrefetch::SinglePage }
    } else {
        let sm100_ur_limit = |tail_extra: u32| -> u32 {
            if !matches!(spec.target_sm, TargetSm::Sm100a | TargetSm::Sm103a) {
                return u32::MAX;
            }
            // Blackwell provides 63 uniform registers (`UR0..UR62`) per warp. Each hoisted page keeps one
            // `%r_kv_pg{i}` UR and the address registers the TMA emitter keeps live,
            // alongside `live_regs`, CTA header/coord URs, and active bias/span/split uniform bases.
            const SM100_UNIFORM_REGS: u32 = 63;
            let k_bytes = spec.dtype.checked_tile_bytes(spec.head_cols()).unwrap_or(0);
            let k_atoms = crate::codegen::tma::tma_atom_registers(k_bytes
                .checked_div(tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_cols()))
                .unwrap_or(1));
            let local_dv = spec.value_part();
            let v_swz = effective_local_swizzle(spec.dtype, local_dv, spec.swizzle);
            let v_bytes = spec.dtype.checked_tile_bytes(local_dv).unwrap_or(0);
            let v_atoms = if spec.values_share_keys() {
                0
            } else {
                crate::codegen::tma::tma_atom_registers(
                    v_bytes.checked_div(tma_atom_bytes(spec.dtype, v_swz, local_dv)).unwrap_or(1),
                )
            };
            let per_page_urs = 1 + if shared_kv_loader { k_atoms + v_atoms } else { k_atoms.max(v_atoms) };
            let surface_urs = if spec.surface.bias.is_some() { 4 } else { 0 }
                + if spec.surface.spans.is_some() { 4 } else { 0 }
                + if spec.kv_splits > 1 { 2 } else { 0 };
            let base_urs = live_regs + if shared_kv_loader { 26 } else { 22 } + surface_urs + tail_extra;
            (SM100_UNIFORM_REGS.saturating_sub(base_urs) / per_page_urs.max(1)).max(1)
        };
        let bank = loader_regs.saturating_sub(live_regs).max(1).min(sm100_ur_limit(0));
        if n_pages <= bank {
            KeyPagePrefetch::MultiPage { prefetched: n_pages }
        } else {
            // On a shared K+V loader warp, all hoisted `%r_kv_pg*` stay live across K's rolled tail loop
            // for V's reuse, overlapping with `%r_kv_at`, `%r_kv_dst`, and `%r_kv_page`.
            let tail_overlap = if shared_kv_loader { 3 } else { 0 };
            let prefetched = loader_regs
                .saturating_sub(live_regs + tail_overlap)
                .max(1)
                .min(sm100_ur_limit(tail_overlap));
            KeyPagePrefetch::MultiPage { prefetched: n_pages.min(prefetched) }
        }
    }
}

fn emit_key_tile_prefetch_init(body: &mut Vec<String>, mode: KeyPagePrefetch) {
    if mode == KeyPagePrefetch::CarrySinglePage {
        surface::emit_key_place_cached_init(body);
    }
}

fn emit_key_tile_prefetch(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv: &str, mode: KeyPagePrefetch) {
    match mode {
        KeyPagePrefetch::None => {}
        KeyPagePrefetch::CarrySinglePage => surface::emit_key_place_cached(body, spec, kv),
        KeyPagePrefetch::SinglePage => surface::emit_key_place(body, spec, kv),
        KeyPagePrefetch::MultiPage { prefetched } => surface::emit_key_place_pages_batch(body, spec, kv, prefetched),
    }
}

/// The registers that loading a cache's keys takes beyond those of a kernel, which has `has` already: a row gather's
/// (`emit_key_gather`, where the keys gather or no TMA loads them) and a tile of several pages' (`emit_key_tile`),
/// matching the exact `page_prefetch` bank selected for the emitter's loader register budget.
fn key_load_registers(spec: &AttentionCodegenSpec, page_prefetch: KeyPagePrefetch, has: &[&str]) -> Vec<PtxRegDecl> {
    let pages = spec.surface.cache.and_then(|cache| cache.pages);
    let gathers = spec.gathers_keys() || !target_supports_tma(spec.target_sm);
    let (mut u32s, mut u64s, mut preds) = (Vec::new(), Vec::new(), Vec::new());
    let mut decls = Vec::new();
    if target_supports_tma(spec.target_sm) {
        // Queries still load via TMA (`emit_query_tile_copy`) even when keys/values gather (`page_size == 1`),
        // so wide narrow-swizzle tiles (`D=80, B32` -> 5 atoms) need rolled atom loop scratch for every TMA target.
        decls.extend(tma_atom_loop_registers());
    }
    if gathers {
        u32s.extend(["%r_cp", "%r_cp_row", "%r_cp_col", "%r_cp_bytes", "%r_g_row", "%r_dst", "%r_src_size", "%r_cp_lim"]);
        u64s.extend(["%rd_k", "%rd_v", "%rd_ptr", "%rd_tmp"]);
        preds.extend(["%p_cp_done", "%p_cp_in", "%p_cp_col"]);
        if pages.is_some() {
            preds.push("%p_cp_pg");
        }
    } else {
        if pages.is_some_and(|pages| pages.size < spec.block_kv) {
            u32s.extend(["%r_kv_at", "%r_kv_dst"]);
        }
        match page_prefetch {
            KeyPagePrefetch::CarrySinglePage => {
                u32s.extend(["%r_kv_pidx", "%r_kv_pidx_cur"]);
                preds.push("%p_pg_miss");
            }
            KeyPagePrefetch::MultiPage { prefetched } => {
                u32s.push("%r_kv_pidx");
                decls.push(PtxRegDecl::bank(PtxType::U32, "%r_kv_pg", prefetched));
                let n_pages = spec.block_kv / surface::keys_a_load(spec, spec.block_kv);
                if prefetched < n_pages {
                    preds.push("%p_pg_tail");
                }
            }
            KeyPagePrefetch::None | KeyPagePrefetch::SinglePage => {}
        }
    }
    for (ty, names) in [(PtxType::U32, u32s), (PtxType::U64, u64s), (PtxType::Pred, preds)] {
        let names: Vec<&str> = names.into_iter().filter(|name| !has.contains(name)).collect();
        if !names.is_empty() {
            decls.push(PtxRegDecl::named(ty, &names));
        }
    }
    // A cache of codes' gather and conversion (`codes`).
    if spec.surface.codes().is_some() {
        decls.extend(codes::code_registers());
    }
    decls
}

/// Registers used by `emit_zero_packed_q_tail` (and Ampere `cp.async` packed-tail predication) when
/// `valid_q_rows < block_q`.
fn packed_q_tail_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if spec.valid_q_rows() >= spec.block_q {
        return Vec::new();
    }
    vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_qp"]),
        PtxRegDecl::named(PtxType::U32, &["%r_qp_i", "%r_qp_off", "%r_qp_zero"]),
    ]
}

/// Zeroes the trailing unused query rows `[valid_q_rows..block_q)` of every TMA column atom in `Q` SMEM
/// when a non-divisor head pack (e.g. GQA=7 inside `block_q=64` -> 63 valid rows) leaves padding rows
/// untouched by TMA. Must run before `fence.proxy.async.shared::cta` + `bar.sync 0`.
fn emit_zero_packed_q_tail(body: &mut Vec<String>, spec: &AttentionCodegenSpec, q_off: u32, threads_per_block: u32) {
    let valid = spec.valid_q_rows();
    if valid >= spec.block_q {
        return;
    }
    let row_bytes = spec.dtype.checked_tile_bytes(spec.head_cols()).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_cols());
    let num_atoms = row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let tail_words = (spec.block_q - valid) * atom_bytes / 4;
    body.push("mov.u32 %r_qp_zero, 0;".into());
    for atom in 0..num_atoms {
        let base = q_off + (atom * spec.block_q + valid) * atom_bytes;
        body.extend([
            "mov.u32 %r_qp_i, %r_tid;".into(),
            format!("L_Q_PAD_{atom}:"),
            format!("setp.ge.u32 %p_qp, %r_qp_i, {tail_words};"),
            format!("@%p_qp bra L_Q_PAD_END_{atom};"),
            "shl.b32 %r_qp_off, %r_qp_i, 2;".into(),
            "add.u32 %r_qp_off, %r_qp_off, %r_smem32;".into(),
            format!("st.shared.u32 [%r_qp_off + {base}], %r_qp_zero;"),
            format!("add.u32 %r_qp_i, %r_qp_i, {threads_per_block};"),
            format!("bra L_Q_PAD_{atom};"),
            format!("L_Q_PAD_END_{atom}:"),
        ]);
    }
}

/// Loads the tile's queries by TMA into `dst`, completing on `bar` (local `shared::cta`, or paired
/// `cta_group::2.shared::cluster` when `paired`): `rows` rows of a head from `row` on, or packed,
/// `tile_tokens` queries of the `packed_heads` heads from `%r_q_head` on.
fn emit_query_tile_copy(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    dst: &str,
    row: &str,
    bar: &str,
    rows: u32,
    paired: bool,
) {
    let copy = if paired { TmaCopy::PairedLoad(bar) } else { TmaCopy::Load(bar) };
    if spec.packed_heads > 1 {
        let tokens = spec.tile_tokens();
        emit_tma_tile_atoms_rolled(
            body,
            (spec.dtype, spec.swizzle),
            (spec.head_cols(), spec.block_q, tokens, tokens),
            (dst, "%rd_tmap_q"),
            None,
            crate::codegen::tma::TileRows::Tokens { head: "%r_q_head", row, batch: "%r_batch" },
            copy,
        );
    } else {
        emit_tma_tile_atoms_copy(
            body,
            (spec.dtype, spec.swizzle),
            (spec.head_cols(), rows),
            (dst, "%rd_tmap_q"),
            surface::tile_rows(spec, row, "%r_bid_bh", "%r_q_head"),
            copy,
        );
    }
}

/// Loads the tile's queries by local `shared::cta` TMA into `dst`, completing on `bar`.
fn emit_query_tile(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, row: &str, bar: &str, rows: u32) {
    emit_query_tile_copy(body, spec, dst, row, bar, rows, false);
}

/// Loads a tile of keys or values by TMA into `dst` (atoms of `pitch` rows, `rows` of them loaded, `inner` columns from
/// `col` on where given), completing on `bar` (paired `cta_group::2.shared::cluster` when `paired`): from key `kv` on,
/// consuming pre-wait prefetched page IDs when `prefetch != KeyPagePrefetch::None` and rolling any tail pages beyond the
/// loader's register budget in a `.pragma "nounroll"` loop labeled `L_PG_TAIL_{tag}`.
#[allow(clippy::too_many_arguments)]
fn emit_key_tile_with_mode(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (dst, tmap, bar): (&str, &str, &str),
    (inner, swizzle): (u32, SwizzleMode),
    (pitch, rows): (u32, u32),
    kv: &str,
    col: Option<(&str, &str)>,
    paired: bool,
    prefetch: KeyPagePrefetch,
    tag: &str,
) {
    let per = surface::keys_a_load(spec, rows);
    let n_pages = rows / per;
    let atom_bytes = tma_atom_bytes(spec.dtype, swizzle, inner);
    let copy = if paired { TmaCopy::PairedLoad(bar) } else { TmaCopy::Load(bar) };
    let outer = if per == rows { crate::codegen::recurrence::plan::tma_outer_box_dim(rows) } else { per };
    let emit_page = |body: &mut Vec<String>, to: &str, at_row: &str, page_reg: &str| {
        emit_tma_tile_atoms_rolled(
            body,
            (spec.dtype, swizzle),
            (inner, pitch, per, outer),
            (to, tmap),
            col,
            surface::key_tile_rows_placed(spec, at_row, page_reg, "%r_kv_in"),
            copy,
        );
    };
    if let KeyPagePrefetch::MultiPage { prefetched } = prefetch {
        let hoisted = n_pages.min(prefetched);
        let step_bytes = per * atom_bytes;
        for page in 0..hoisted {
            let to = if page == 0 {
                dst.to_string()
            } else {
                body.push(format!("add.u32 %r_kv_dst, {dst}, {};", page * step_bytes));
                "%r_kv_dst".to_string()
            };
            emit_page(body, &to, kv, &format!("%r_kv_pg{page}"));
        }
        if hoisted < n_pages {
            // Keep streamed tail pages in a rolled loop so ptxas does not hoist parallel global
            // page-table loads across a 40-register setmaxnreg producer warpgroup.
            body.extend([
                format!("mov.u32 %r_kv_at, {hoisted};"),
                format!("add.u32 %r_kv_dst, {dst}, {};", hoisted * step_bytes),
                format!("L_PG_TAIL_{tag}:"),
                ".pragma \"nounroll\";".into(),
            ]);
            surface::emit_key_place_page_offset(body, surface::PageOffset::Reg("%r_kv_at"), "%r_kv_page");
            emit_page(body, "%r_kv_dst", kv, "%r_kv_page");
            body.extend([
                format!("add.u32 %r_kv_dst, %r_kv_dst, {step_bytes};"),
                "add.u32 %r_kv_at, %r_kv_at, 1;".into(),
                format!("setp.lt.u32 %p_pg_tail, %r_kv_at, {n_pages};"),
                format!("@%p_pg_tail bra L_PG_TAIL_{tag};"),
            ]);
        }
        return;
    }
    for page in 0..n_pages {
        let to = if page == 0 {
            dst.to_string()
        } else {
            body.push(format!("add.u32 %r_kv_dst, {dst}, {};", page * per * atom_bytes));
            "%r_kv_dst".to_string()
        };
        let at_row = if prefetch == KeyPagePrefetch::None {
            let at = if page == 0 {
                kv.to_string()
            } else {
                body.push(format!("add.u32 %r_kv_at, {kv}, {};", page * per));
                "%r_kv_at".to_string()
            };
            surface::emit_key_place(body, spec, &at);
            at
        } else {
            kv.to_string()
        };
        emit_page(body, &to, &at_row, "%r_kv_page");
    }
}

/// Loads a tile of keys or values by local `shared::cta` TMA into `dst`, placing page entries on demand.
#[allow(clippy::too_many_arguments)]
fn emit_key_tile(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (dst, tmap, bar): (&str, &str, &str),
    (inner, swizzle): (u32, SwizzleMode),
    (pitch, rows): (u32, u32),
    kv: &str,
    col: Option<(&str, &str)>,
) {
    emit_key_tile_with_mode(body, spec, (dst, tmap, bar), (inner, swizzle), (pitch, rows), kv, col, false, KeyPagePrefetch::None, "");
}

pub(super) use crate::codegen::cute::{
    composed_atom_bytes, composed_row_bytes, row_layout as cute_row_layout,
    tile_layout as cute_tile_layout,
};

/// Builds a `rime_cute::ComposedLayout` for `spec`'s key/value tile `inner` elements wide.
pub(super) fn cute_spec_layout(
    spec: &AttentionCodegenSpec,
    (inner, swizzle, pitch, atoms): (u32, SwizzleMode, u32, bool),
) -> ComposedLayout {
    cute_tile_layout(
        spec.dtype.checked_tile_bytes(inner).unwrap_or(0),
        swizzle,
        tma_atom_bytes(spec.dtype, swizzle, inner).max(16),
        pitch,
        atoms,
    )
}

/// Maps `MmaDType` to `codegen::cute::Tcgen05Kind` for shared `tcgen05.mma` lowering.
pub(super) const fn cute_tcgen05_kind(dtype: MmaDType) -> crate::codegen::cute::Tcgen05Kind {
    match dtype {
        MmaDType::Bf16 | MmaDType::F16 => crate::codegen::cute::Tcgen05Kind::F16,
        MmaDType::Tf32 => crate::codegen::cute::Tcgen05Kind::Tf32,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => crate::codegen::cute::Tcgen05Kind::F8f6f4,
        MmaDType::MxFp4 => crate::codegen::cute::Tcgen05Kind::Mxf4,
        MmaDType::NvFp4 => crate::codegen::cute::Tcgen05Kind::Mxf4Nvf4,
    }
}

/// Emits `dst = base +` the swizzled shared-memory byte offset of `(row, col)` under `composed`
/// (`col` and `tmp` overwritten), matching `ComposedLayout::crd2idx(row * row_bytes + col)` bit-for-bit.
pub(super) fn emit_composed_place(
    body: &mut Vec<String>,
    composed: &ComposedLayout,
    (dst, base): (&str, &str),
    (row, col, tmp): (&str, &str, &str),
) {
    crate::codegen::cute::emit_composed_addr(body, composed, (dst, base), (row, col, tmp, col));
}

/// Whether a forward CTA with `%r_seq_kv == 0` or `%r_kv >= %r_kv_end` can fast-exit before `mbarrier.init`,
/// `tcgen05.alloc`, `setmaxnreg`, and TMA `Q` load, directly zero-filling `O` and writing `LSE = -inf`.
fn can_fast_empty_fwd(spec: &AttentionCodegenSpec, pair: bool) -> bool {
    let out_elem = if spec.writes_partials() || !spec.narrow_output() {
        4
    } else {
        spec.dtype.checked_tile_bytes(1).unwrap_or(2)
    };
    !pair
        && spec.cluster_ctas == 1
        && !spec.uses_pdl
        && !spec.surface.spans.is_some_and(|s| s.bits)
        && spec.value_parts() == 1
        && !spec.surface.fill
        && spec.surface.sinks.is_none()
        && spec.surface.carried.is_none()
        && spec.surface.gate.is_none()
        && spec.surface.rounds.is_none()
        && !spec.surface.query_prologue.is_some_and(|p| p.keeps)
        && (out_elem * spec.value_dim).is_multiple_of(16)
}

fn empty_fwd_registers(enabled: bool) -> Vec<PtxRegDecl> {
    if !enabled {
        return Vec::new();
    }
    vec![
        PtxRegDecl::named(PtxType::U32, &["%r_eo_i", "%r_eo_r", "%r_eo_v", "%r_eo_z"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_eo_row"]),
    ]
}

/// Emits the zero-TMA, zero-barrier empty-CTA fast exit (`L_{tag}_EMPTY_CTA`) writing `LSE = -inf`
/// (and `lse_tail = 0` when kept) and coalesced 16-byte `st.global.v4.u32` zeros to `O` across all
/// `threads_per_block` threads, then `ret;`. Contains zero collective/protocol ops.
fn emit_empty_fwd_fast_exit(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    threads_per_block: u32,
    tag: &str,
) {
    let valid_q = spec.valid_q_rows();
    let out_elem = if spec.writes_partials() || !spec.narrow_output() {
        4
    } else {
        spec.dtype.checked_tile_bytes(1).unwrap_or(2)
    };
    let vecs_per_row = (out_elem * spec.value_dim) / 16;
    let total_vecs = valid_q * vecs_per_row;
    body.extend([
        format!("L_{tag}_EMPTY_CTA:"),
        "ld.param.u64 %rd_lse, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse, %rd_lse;".into(),
        "mov.u32 %r_eo_r, %r_tid;".into(),
        format!("L_{tag}_EL_LOOP:"),
        format!("setp.ge.u32 %p_done, %r_eo_r, {valid_q};"),
        format!("@%p_done bra L_{tag}_EL_DONE;"),
    ]);
    let row0 = surface::emit_query_row(body, spec, "0", "%r_eo_r");
    body.extend([
        format!("setp.ge.u32 %p_done, {}, %r_seq_q;", row0.tok),
        format!("@%p_done bra L_{tag}_EL_DONE;"),
    ]);
    emit_stats_offset(body, spec, &row0);
    body.extend([
        "add.u64 %rd_tmp, %rd_lse, %rd_off;".into(),
        "st.global.f32 [%rd_tmp], 0fFF800000;".into(),
    ]);
    if spec.keeps_tail() {
        body.extend([
            "ld.param.u64 %rd_tmp, [ptr_lse_tail];".into(),
            "cvta.to.global.u64 %rd_tmp, %rd_tmp;".into(),
            "add.u64 %rd_tmp, %rd_tmp, %rd_off;".into(),
            "st.global.f32 [%rd_tmp], 0f00000000;".into(),
        ]);
    }
    body.extend([
        format!("add.u32 %r_eo_r, %r_eo_r, {threads_per_block};"),
        format!("bra L_{tag}_EL_LOOP;"),
        format!("L_{tag}_EL_DONE:"),
        "ld.param.u64 %rd_out, [ptr_o];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "mov.u32 %r_eo_z, 0;".into(),
        "mov.u32 %r_eo_i, %r_tid;".into(),
        format!("L_{tag}_EO_LOOP:"),
        format!("setp.ge.u32 %p_done, %r_eo_i, {total_vecs};"),
        format!("@%p_done bra L_{tag}_EO_DONE;"),
    ]);
    surface::emit_div_rem_const(body, ("%r_eo_r", "%r_eo_v"), "%r_eo_i", vecs_per_row);
    let row_o = surface::emit_query_row(body, spec, "0", "%r_eo_r");
    body.extend([
        format!("setp.ge.u32 %p_done, {}, %r_seq_q;", row_o.tok),
        format!("@%p_done bra L_{tag}_EO_DONE;"),
    ]);
    emit_output_row_address(body, spec, &row_o, "%rd_eo_row", "%rd_out");
    body.extend([
        "shl.b32 %r_eo_v, %r_eo_v, 4;".into(),
        "cvt.u64.u32 %rd_tmp, %r_eo_v;".into(),
        "add.u64 %rd_eo_row, %rd_eo_row, %rd_tmp;".into(),
        "st.global.v4.u32 [%rd_eo_row], {%r_eo_z, %r_eo_z, %r_eo_z, %r_eo_z};".into(),
        format!("add.u32 %r_eo_i, %r_eo_i, {threads_per_block};"),
        format!("bra L_{tag}_EO_LOOP;"),
        format!("L_{tag}_EO_DONE:"),
        "ret;".into(),
    ]);
}

/// Emits warp-uniform predicate `%p_warp_active`: true iff at least one lane of this warp owns a query row
/// inside `%r_seq_q` with at least one non-empty span (when `spans` is present without `fill` or carried values),
/// letting fully padded or empty-span warps skip softmax/MUFU/TMEM work without diverging on barriers or MMA.
fn emit_warp_active_pred(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slots: &[(&str, &str)],
    extra_guard: Option<&str>,
) {
    for (idx, &(slot, q_tok)) in slots.iter().enumerate() {
        body.push(format!("setp.lt.u32 %p_mask, {q_tok}, %r_seq_q;"));
        if let Some(guard) = extra_guard {
            body.push(format!("and.pred %p_mask, %p_mask, {guard};"));
        }
        if let Some(spans) =
            spec.surface.spans.filter(|s| s.runs > 0 && !spec.surface.fill && !surface::starts_with_values(spec))
        {
            for r in 0..spans.runs {
                body.push(format!("setp.lt.u32 %p_m2, %r_sf_lo{slot}_{r}, %r_sf_hi{slot}_{r};"));
                body.push(if r == 0 {
                    "mov.pred %p_sf_run, %p_m2;".into()
                } else {
                    "or.pred %p_sf_run, %p_sf_run, %p_m2;".into()
                });
            }
            body.push("and.pred %p_mask, %p_mask, %p_sf_run;".into());
        }
        body.push(if idx == 0 {
            "mov.pred %p_warp_active, %p_mask;".into()
        } else {
            "or.pred %p_warp_active, %p_warp_active, %p_mask;".into()
        });
    }
    body.extend([
        "vote.sync.ballot.b32 %r_warp_act, %p_warp_active, 0xffffffff;".into(),
        "setp.ne.u32 %p_warp_active, %r_warp_act, 0;".into(),
    ]);
}

/// Emits the copy of a tile of keys or values, `rows` rows from key `kv` on, into `dst` as `layout` lays them, 16 bytes
/// at a time by the `lanes` threads that `lane` numbers: each row from where `emit_key_row_address` finds it (`src`, rows
/// of `src_row_bytes`), zeros past the keys, from a page outside the pool, or past the row (the tile's columns past a
/// head, `head_cols`, from the source's first column on).
#[allow(clippy::too_many_arguments)]
fn emit_key_gather(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (dst, src, src_row_bytes): (&str, Source, u32),
    layout: &ComposedLayout,
    (kv, rows): (&str, u32),
    (lane, lanes): (&str, u32),
    tag: &str,
) {
    let layout_row_bytes = composed_row_bytes(layout);
    let chunks = layout_row_bytes / 16;
    body.extend([
        format!("mov.u32 %r_cp, {lane};"),
        format!("L_GATHER_{tag}:"),
        format!("setp.ge.u32 %p_cp_done, %r_cp, {};", rows * chunks),
        format!("@%p_cp_done bra L_GATHER_DONE_{tag};"),
    ]);
    surface::emit_div_rem_const(body, ("%r_cp_row", "%r_cp_col"), "%r_cp", chunks);
    body.extend([
        "shl.b32 %r_cp_col, %r_cp_col, 4;".into(),
        format!("add.u32 %r_g_row, {kv}, %r_cp_row;"),
        "setp.lt.u32 %p_cp_in, %r_g_row, %r_seq_kv;".into(),
        "selp.u32 %r_g_row, %r_g_row, 0, %p_cp_in;".into(),
    ]);
    if spec.surface.cache.is_some_and(|cache| cache.pages.is_some()) {
        surface::emit_key_place(body, spec, "%r_g_row");
        body.extend([
            "setp.lt.u32 %p_cp_pg, %r_kv_page, %r_pool_pages;".into(),
            "and.pred %p_cp_in, %p_cp_in, %p_cp_pg;".into(),
            "selp.u32 %r_kv_page, %r_kv_page, 0, %p_cp_in;".into(),
        ]);
    }
    // The tile's columns that pass the row's end, of a head narrower than its tile or a part's past the head, are zeros.
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    match src.first {
        Some(first) => body.extend([
            format!("mad.lo.u32 %r_cp_lim, {first}, {elem}, %r_cp_col;"),
            format!("setp.lt.u32 %p_cp_col, %r_cp_lim, {src_row_bytes};"),
            "and.pred %p_cp_in, %p_cp_in, %p_cp_col;".into(),
        ]),
        None if layout_row_bytes > src_row_bytes => body.extend([
            format!("setp.lt.u32 %p_cp_col, %r_cp_col, {src_row_bytes};"),
            "and.pred %p_cp_in, %p_cp_in, %p_cp_col;".into(),
        ]),
        None => {}
    }
    body.push("selp.u32 %r_src_size, 16, 0, %p_cp_in;".into());
    surface::emit_key_row_address(body, spec, "%rd_ptr", src.at, "%r_g_row", src_row_bytes);
    body.extend(["cvt.u64.u32 %rd_tmp, %r_cp_col;".into(), "add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into()]);
    emit_composed_place(body, layout, ("%r_dst", dst), ("%r_cp_row", "%r_cp_col", "%r_cp_bytes"));
    crate::codegen::cute::emit_cp_async(
        body,
        crate::codegen::cute::CopyAtom::CpAsync { bytes: 16, cache_global: true },
        "%r_dst",
        "%rd_ptr",
        Some("%r_src_size"),
    );
    body.extend([
        format!("add.u32 %r_cp, %r_cp, {lanes};"),
        format!("bra L_GATHER_{tag};"),
        format!("L_GATHER_DONE_{tag}:"),
    ]);
}

/// Emits the end of a stage of codes whose copies the loading warp has waited for (`cp.async.wait_group`): once the
/// products of the tile `stages` before have read its tiles (where the ring `refills`, `%p_cc_pend_refill` of its
/// empty barrier `%r_cc_pend_ebar` at parity `%r_cc_pend_epar`), its lanes meet, take the stage the `%r_cc_pend_*`
/// registers name (its area, tiles and barrier) into its tiles (`codes::emit_code_convert`, `rows` keys), hand
/// what they wrote to the async proxy the products read through, and each arrives at the stage's barrier.
#[allow(clippy::too_many_arguments)]
fn emit_code_stage_end(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    codes: &codes::CodeStage,
    (keys, values): (&ComposedLayout, &ComposedLayout),
    rows: u32,
    refills: bool,
    tag: &str,
) {
    // The products read the tiles through the async proxy; the lanes write them through the generic one.
    if refills {
        body.extend([
            format!("@!%p_cc_pend_refill bra L_CC_FREE_{tag};"),
            format!("L_CC_EMPTY_{tag}:"),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_cc, [%r_cc_pend_ebar], %r_cc_pend_epar;".into(),
            format!("@!%p_cc bra L_CC_EMPTY_{tag};"),
            "fence.proxy.async.shared::cta;".into(),
            format!("L_CC_FREE_{tag}:"),
        ]);
    }
    body.push("bar.warp.sync 0xffffffff;".into());
    codes::emit_code_convert(body, spec, codes, "%r_cc_pend_area", ("%r_cc_pend_k", keys), ("%r_cc_pend_v", values), rows, ("%r_lane", 32), tag);
    body.extend(["fence.proxy.async.shared::cta;".into(), "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_cc_pend_bar];".into()]);
}

/// Commit the current copy and consume the previous group if the
/// window admits one. The drain consumes the final (or only) group.
fn emit_code_pending(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    codes: &codes::CodeStage,
    layouts: (&ComposedLayout, &ComposedLayout),
    rows: u32,
    tag: &str,
) {
    crate::codegen::cute::emit_cp_async_commit(body);
    let walked = spec.walked_tiles();
    if walked > 1 {
        body.push(format!("@!%p_cc_pending bra L_{tag}_CONVERTED;"));
        crate::codegen::cute::emit_cp_async_wait(body, 1);
        emit_code_stage_end(body, spec, codes, layouts, rows, walked - 1 > spec.stages, tag);
        body.push(format!("L_{tag}_CONVERTED:"));
    }
    body.push("setp.eq.u32 %p_cc_pending, %r_lane, %r_lane;".into());
    body.push("mov.u32 %r_cc_pend_area, %r_cc_area;".into());
}

/// Single source of truth for Blackwell `tcgen05` forward SMEM header, barrier, metadata, and tile offsets
/// via `rime_cute::SmemStorage` (shared by `to_isa_request` and `build_blackwell_tcgen05_attn_kernel`).
struct BlackwellFwdSmem {
    k_stages: u32,
    v_stages: u32,
    q_stages: u32,
    lookahead: u32,
    slots: u32,
    threads_per_block: u32,
    split_kv_ring: bool,
    split_kv_3k2v: bool,
    fwd_sparse_meta: bool,
    skip_bits: bool,
    q_empty_off: u32,
    kv_full_off: u32,
    kv_empty_off: u32,
    v_full_off: u32,
    v_empty_off: u32,
    meta_full_off: u32,
    s_full_off: u32,
    p_full_off: u32,
    p_half0_off: u32,
    o_full_off: u32,
    q_ready_off: u32,
    q_landed_off: u32,
    o_empty_off: u32,
    tmem_slot_off: u32,
    slots_off: u32,
    stage_kv_off: u32,
    s_kv_off: u32,
    v_bits_off: u32,
    v_kids_off: u32,
    v_uni_off: u32,
    q_off: u32,
    kv_base: u32,
    v_base: u32,
    k_stride: u32,
    v_stride: u32,
    kv_stage_stride: u32,
    q_bytes: u32,
    k_tile_bytes: u32,
    v_tile_bytes: u32,
    total_smem: u32,
}

/// Most KV tiles one CTA of a cached decode walks (`AttentionCodegenSpec::most_tiles` for `cache.is_some()`),
/// shared between codegen stage normalization and `cost.rs` ranking.
pub(crate) fn cached_most_tiles(mask: AttentionMask, tile_tokens: u32, block_kv: u32, kv_splits: u32) -> u32 {
    // A variable prefix can place the left edge at the last key in a tile. Split only after rounding it down.
    let AttentionMask::SlidingWindow { window_size } = mask else {
        return u32::MAX;
    };
    let tile = u64::from(block_kv);
    let keys = u64::from(window_size) + u64::from(tile_tokens) - 1;
    let tiles = (keys + tile - 1).div_ceil(tile * u64::from(kv_splits.max(1)));
    tiles.min(u64::from(u32::MAX)) as u32
}

/// Single source of truth for the surface eligibility of the `sm_80` 4-warp 2-fragment split-KV forward
/// kernel (`AttentionCodegenSpec::uses_mma_sync_2frag_split_kv` and `cost::AttentionCostSurface::from_surface`).
pub(crate) fn mma_sync_fwd_surface_ok(surface: &AttentionSurface) -> bool {
    !surface.values_in_key
        && surface.spans.is_none()
        && surface.bias.is_none()
        && surface.dropout.is_none()
        && surface.sinks.is_none()
        && surface.carried.is_none()
        && surface.gate.is_none()
        && surface.query_prologue.is_none()
        && surface.rounds.is_none()
        && surface.cache.is_none()
        && !surface.query_scales
        && !surface.key_scales
        && !surface.fill
}

/// Single source of truth for the tile/geometry eligibility and per-warp fragment count (`Some(2)` for
/// `128x128 D64` / `128x64 D128`, `Some(1)` for `128x64 D256` / `64x64 D256`) of the `sm_80`/`sm_86`
/// single-stage split K-then-V forward kernel, shared between `AttentionCodegenSpec` and `cost.rs`.
#[allow(clippy::too_many_arguments)]
pub(crate) const fn mma_sync_fwd_split_kv_frags(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    block_q: u32,
    block_kv: u32,
    head_dim: u32,
    head_cols: u32,
    value_dim: u32,
    value_cols: u32,
    stages: u32,
    cluster_ctas: u32,
    uses_cta_group_2: bool,
    packed_heads: u32,
    kv_splits: u32,
    value_parts: u32,
) -> Option<u32> {
    if !(matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync)
        && matches!(dtype, MmaDType::Bf16 | MmaDType::F16)
        && stages == 1
        && cluster_ctas == 1
        && !uses_cta_group_2
        && packed_heads <= 1
        && kv_splits <= 1
        && value_parts == 1
        && head_dim == head_cols
        && value_dim == value_cols)
    {
        return None;
    }
    if block_q == 128 && matches!(block_kv, 64 | 128) && block_kv.saturating_add(value_dim) <= 192 {
        Some(2)
    } else if (matches!(block_q, 64 | 128) && matches!(block_kv, 64 | 96) && head_dim == 256 && value_dim == 256)
        || (block_q == 64 && block_kv == 64 && matches!(head_dim, 64 | 128) && value_dim == head_dim)
    {
        Some(1)
    } else {
        None
    }
}

/// Surface-level eligibility for Blackwell `tcgen05` `fwd_sparse_meta` (`128×64` forward with
/// `spans.bits && runs == 1`, no fill/rounds/codes/bias/scales/output_only/dropout/persistent decode).
pub fn supports_fwd_sparse_meta_surface(surface: &AttentionSurface) -> bool {
    surface.spans.is_some_and(|s| s.bits && s.runs == 1)
        && !surface.fill
        && surface.rounds.is_none()
        && surface.codes().is_none()
        && surface.persistent_batch_ctas == 0
        && surface.bias.is_none()
        && !surface.key_scales
        && !surface.query_scales
        && !surface.output_only
        && surface.dropout.is_none()
}

/// Single source of truth for whether a 1-CTA Blackwell `tcgen05` `stages == 1` backward kernel
/// upgrades its `Q`/`dO` ring to asymmetric `2×Q + 1×dO` (`+q_slot` SMEM, e.g. `128×128 D=128` at
/// `230,400 B <= 232,448 B`) so `Q_{t+1}` prefetches behind compute and `dO_{t+1}` overlaps `dQ_t` drain.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blackwell_bwd_asym_q_ring(
    family: NvidiaIsaFamily,
    walks_keys: bool,
    uses_cta_group_2: bool,
    dtype: MmaDType,
    block_q: u32,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
    stages: u32,
    key_grads: bool,
    adds_dq: bool,
    delta: bool,
    split_grads: bool,
    bias_grads: bool,
    has_spans: bool,
    multi_tile: bool,
    tmem_columns: u32,
    base_smem: u32,
    max_smem_bytes: u32,
) -> Option<u32> {
    if family != NvidiaIsaFamily::BlackwellTcgen05Tmem
        || walks_keys
        || uses_cta_group_2
        || stages != 1
        || !key_grads
        || !adds_dq
        || delta
        || split_grads
        || bias_grads
        || has_spans
        || !multi_tile
        || splits_key_tile(block_kv, head_cols, value_cols, key_grads)
    {
        return None;
    }
    let scratch = head_cols.checked_add(value_cols)?;
    let need = block_kv.checked_mul(2)?.max(head_cols);
    if scratch.checked_add(need)? > tmem_columns {
        return None;
    }
    let q_slot = align_up(dtype.checked_tile_bytes(block_q.checked_mul(head_cols)?)?, 1024);
    let do_slot = align_up(dtype.checked_tile_bytes(block_q.checked_mul(value_cols)?)?, 1024);
    let total = base_smem.checked_add(q_slot)?;
    // Only upgrade a 1-stage ring to asymmetric `2×Q + 1×dO` when a uniform 2-stage (`2×Q + 2×dO`)
    // ring does not fit in SMEM (so the 1-stage `dO` ring leaves no unused room for a second `dO` slot).
    (total <= max_smem_bytes && total.saturating_add(do_slot) > max_smem_bytes).then_some(total)
}

/// Single source of truth for upgrading a multi-tile 1-CTA Blackwell backward CTA's TMEM allocation
/// to `512` columns when SMEM already caps residency at 1 CTA/SM (`2 * smem_bytes > max_smem_bytes`)
/// and separate `S` + `dP` require `> base_tmem` (`<= 512`), giving `D=64 128×128` (`dK64|dV64|S128|dP128 = 384`)
/// full `dP`/softmax overlap with zero occupancy loss.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blackwell_bwd_wide_tmem(
    family: NvidiaIsaFamily,
    walks_keys: bool,
    uses_cta_group_2: bool,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
    key_grads: bool,
    delta: bool,
    split_grads: bool,
    single_visit: bool,
    multi_tile: bool,
    base_tmem: u32,
    smem_bytes: u32,
    max_smem_bytes: u32,
) -> u32 {
    if family != NvidiaIsaFamily::BlackwellTcgen05Tmem
        || walks_keys
        || uses_cta_group_2
        || !key_grads
        || delta
        || split_grads
        || single_visit
        || !multi_tile
        || base_tmem >= 512
        || smem_bytes.saturating_mul(2) <= max_smem_bytes
        || splits_key_tile(block_kv, head_cols, value_cols, key_grads)
    {
        return base_tmem;
    }
    let sep_dp = head_cols.saturating_add(value_cols).saturating_add(block_kv.saturating_mul(2));
    if sep_dp > base_tmem && sep_dp <= 512 { 512 } else { base_tmem }
}

/// Whether a forward causal kernel remaps its 3D CTA/cluster grid so `q_blk` is outermost reversed
/// and `(batch, head, packed_group)` innermost, eliminating causal wave-tail starvation across heads with zero ABI change.
fn can_causal_fwd_grid_remap(spec: &AttentionCodegenSpec) -> bool {
    matches!(spec.walk_mask(), AttentionMask::Causal)
        && (spec.cluster_ctas == 1 || spec.uses_cta_group_2)
        && !spec.swaps_decode_grid()
        && !spec.persistent_decode()
        && !(matches!(spec.target_sm, TargetSm::Sm80 | TargetSm::Sm86 | TargetSm::Sm89)
            && spec.surface.rounds.is_some())
}

/// Number of packed head groups folded into `grid.x` for forward (`gqa_ratio / packed_heads` when packed, else `1`).
const fn fwd_packed_groups(spec: &AttentionCodegenSpec) -> u32 {
    if spec.packed_heads > 1 { spec.gqa_ratio / spec.packed_heads } else { 1 }
}

/// Shared L2-bounded KV-head band parameters `(max_kv_rows, copies_per_kv)` for causal forward
/// grid remapping, shared between PTX emission (`attention/mod.rs`) and `cost.rs` wave pricing.
/// Caps each head band's resident K+V working set to half L2 (`l2_bytes / 2`) so wide heads (`D=256`,
/// `1024 B/row`) stay L2-resident across causal bands (`[48, 40, 40]` on `2x8192x256`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fwd_causal_l2_band_params(
    target_sm: TargetSm,
    dtype: MmaDType,
    head_cols: u32,
    value_cols: u32,
    values_share_keys: bool,
    gqa_ratio: u32,
    packed_heads: u32,
    kv_splits: u32,
    part_ctas: u32,
) -> Option<(u32, u32)> {
    if kv_splits > 1 || part_ctas > 1 {
        return None;
    }
    let l2_bytes = rime_facts::catalog::target_for_sm(target_sm).ok()?.l2_bytes?;
    if l2_bytes <= 0 {
        return None;
    }
    let row_elems = if values_share_keys { head_cols } else { head_cols.saturating_add(value_cols) };
    let row_bytes = u64::from(row_elems).saturating_mul(u64::from(dtype.element_bits())) / 8;
    if row_bytes == 0 {
        return None;
    }
    let max_kv_rows = ((l2_bytes as u64 / 2) / row_bytes).clamp(1, u64::from(u32::MAX)) as u32;
    let copies_per_kv = (gqa_ratio / packed_heads.max(1)).max(1);
    Some((max_kv_rows, copies_per_kv))
}

pub(crate) use surface::CausalBandPartition;

/// Exact balanced head-band partition emitted by [`surface::emit_causal_tile_outer_remap_banded`]
/// for forward causal grids with half-L2 KV-head banding.
pub(crate) fn fwd_causal_l2_bands(
    params: Option<(u32, u32)>,
    seq_kv: u32,
    total_tiles: u64,
    total_copies: u64,
) -> CausalBandPartition {
    surface::balanced_l2_band_partition(
        params.map(|(max_rows, cpk)| (max_rows, cpk, 0)),
        seq_kv,
        total_tiles,
        total_copies,
    )
}

fn fwd_causal_l2_band(spec: &AttentionCodegenSpec) -> Option<(&'static str, u32, u32, u32)> {
    let (max_kv_rows, cpk) = fwd_causal_l2_band_params(
        spec.target_sm,
        spec.dtype,
        spec.head_cols(),
        spec.value_cols(),
        spec.values_share_keys(),
        spec.gqa_ratio,
        spec.packed_heads,
        spec.kv_splits,
        spec.part_ctas(),
    )?;
    Some(("%r_seq_kv", max_kv_rows, cpk, 0))
}

/// Emits forward head coordinates from remapped `(%r_bid_q, %r_cg_y, %r_cg_z)` or raw `%ctaid.{x,y,z}`.
fn emit_forward_heads_remapped(body: &mut Vec<String>, spec: &AttentionCodegenSpec, causal_remap: bool) {
    if causal_remap {
        surface::emit_forward_heads_on(body, spec, "%r_bid_q", "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_forward_heads(body, spec);
    }
}

/// Loads `tmap_q`, emits key/value sources, and derives forward head coordinates for TMA forward kernels.
fn emit_tma_fwd_sources_and_heads(body: &mut Vec<String>, spec: &AttentionCodegenSpec, causal_remap: bool) {
    body.extend([
        "mov.u64 %rd_tmap_q, tmap_q;".into(),
        "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
    ]);
    emit_key_sources(body, spec);
    emit_forward_heads_remapped(body, spec, causal_remap);
}

/// Geometry and surface flags governing Blackwell forward SMEM layout (`split_kv_3k2v`, `fwd_sparse_meta` and the
/// persistent decode ring), shared across `to_isa_request_with_facts`, codegen, and `cost.rs`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlackwellFwdLayoutInput {
    pub family: NvidiaIsaFamily,
    pub dtype: MmaDType,
    pub block_q: u32,
    pub block_kv: u32,
    pub head_cols: u32,
    pub value_cols: u32,
    pub stages: u32,
    pub cta_div: u32,
    pub threads_per_block: u32,
    pub multi_tile: bool,
    pub shares: bool,
    pub gathers: bool,
    pub persistent: bool,
    pub has_prologue: bool,
    pub has_rounds: bool,
    pub has_codes: bool,
    pub has_fill: bool,
    pub has_key_bits: bool,
    pub has_key_ids: bool,
    pub sparse_meta_surface: bool,
    pub facts: NvidiaTargetFacts,
}

/// Selected Blackwell forward ring variant and its exact emitted SMEM/thread configuration (single source of truth).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlackwellFwdChoice {
    pub smem_bytes: u32,
    pub threads_per_block: u32,
    pub split_kv_3k2v: bool,
    pub fwd_sparse_meta: bool,
}

/// Whether `input` splits a 2-stage ring into `3xK + 2xV`:
/// `128x64` (1-CTA) or `256x128` (`cta_group::2`) at `D=256`, and 2-consumer `256x128` (1-CTA) at `D=128`.
fn split_kv_3k2v_for_input(input: BlackwellFwdLayoutInput) -> bool {
    let d256_ok = input.head_cols == 256
        && value_part(false, input.value_cols) == 256
        && ((input.cta_div == 1 && input.block_q == 128 && input.block_kv == 64)
            || (input.cta_div == 2 && input.block_q == 256 && input.block_kv == 128));
    let d128_2wg_ok = input.cta_div == 1
        && input.block_q == 256
        && input.block_kv == 128
        && input.head_cols == 128
        && value_part(false, input.value_cols) == 128;
    input.family == NvidiaIsaFamily::BlackwellTcgen05Tmem
        && (d256_ok || d128_2wg_ok)
        && !input.persistent
        && !input.gathers
        && !input.has_rounds
        && !input.shares
        && !input.has_codes
        && input.dtype.element_bits() == 16
        && input.stages == 2
        && input.multi_tile
}

/// Derives the selected Blackwell forward SMEM/thread variant from `input` (returns `None` when the standard
/// unified ring in `plan.rs` applies without `split_kv_3k2v` or `fwd_sparse_meta`).
pub(crate) fn blackwell_fwd_choice(input: BlackwellFwdLayoutInput) -> Option<BlackwellFwdChoice> {
    if input.family != NvidiaIsaFamily::BlackwellTcgen05Tmem {
        return None;
    }
    let max_smem = input.facts.max_smem_bytes;
    if input.persistent {
        let sm = BlackwellFwdSmem::try_of_input(input, false, false)?;
        return Some(BlackwellFwdChoice {
            smem_bytes: sm.total_smem,
            threads_per_block: sm.threads_per_block,
            split_kv_3k2v: false,
            fwd_sparse_meta: false,
        });
    }
    let want_split = split_kv_3k2v_for_input(input);
    let meta_eligible = input.cta_div == 1
        && !input.gathers
        && input.block_q == 128
        && input.block_kv == 64
        && input.sparse_meta_surface;
    let mut selected = (false, false);
    if want_split {
        if meta_eligible
            && let Some(sm) = BlackwellFwdSmem::try_of_input(input, true, true)
            && sm.total_smem <= max_smem
        {
            selected = (true, true);
        } else if !meta_eligible
            && let Some(sm) = BlackwellFwdSmem::try_of_input(input, true, false)
            && sm.total_smem <= max_smem
        {
            selected = (true, false);
        }
    }
    if selected == (false, false) && meta_eligible {
        if let Some(sm) = BlackwellFwdSmem::try_of_input(input, false, true)
            && sm.total_smem <= max_smem
        {
            selected = (false, true);
        } else if want_split
            && let Some(sm) = BlackwellFwdSmem::try_of_input(input, true, false)
            && sm.total_smem <= max_smem
        {
            selected = (true, false);
        }
    }
    let (split_kv_3k2v, fwd_sparse_meta) = selected;
    if split_kv_3k2v || fwd_sparse_meta {
        let sm = BlackwellFwdSmem::try_of_input(input, split_kv_3k2v, fwd_sparse_meta)?;
        Some(BlackwellFwdChoice {
            smem_bytes: sm.total_smem,
            threads_per_block: sm.threads_per_block,
            split_kv_3k2v,
            fwd_sparse_meta,
        })
    } else {
        None
    }
}

impl BlackwellFwdSmem {
    fn of(
        spec: &AttentionCodegenSpec,
        family: NvidiaIsaFamily,
        cta_group: u32,
        threads_per_block: u32,
        facts: NvidiaTargetFacts,
    ) -> Self {
        let input = spec.blackwell_fwd_input(family, cta_group, threads_per_block, facts);
        let choice = blackwell_fwd_choice(input);
        let split_kv_3k2v = choice.is_some_and(|c| c.split_kv_3k2v);
        let fwd_sparse_meta = choice.is_some_and(|c| c.fwd_sparse_meta);
        Self::try_of_input(input, split_kv_3k2v, fwd_sparse_meta)
            .expect("legalized Blackwell forward SMEM fits u32")
    }

    fn try_of_input(input: BlackwellFwdLayoutInput, split_kv_3k2v: bool, fwd_sparse_meta: bool) -> Option<Self> {
        let cta_group = input.cta_div;
        let pair = cta_group == 2;
        let local_q = input.block_q / cta_group;
        let local_kv = input.block_kv / cta_group;
        let n_pv = plan::pair_value_cols(input.dtype, value_part(false, input.value_cols), pair)?;
        let shares = input.shares;
        let local_dv = n_pv / cta_group;
        let consumers = blackwell_prefill_consumers(local_q);
        let tc_k = input.dtype.tcgen05_k();
        let pv_k = align_up(input.block_kv, tc_k);
        let persistent = input.persistent;
        let split_kv_ring = persistent || split_kv_3k2v;
        let k_stages = if split_kv_3k2v { 3u32 } else { input.stages };
        let v_stages = if persistent { input.stages.checked_sub(1)? } else if split_kv_3k2v { 2u32 } else { input.stages };
        let lookahead = blackwell_prefill_lookahead(consumers, input.block_kv, n_pv, k_stages, 512);
        let slots = consumers.checked_mul(lookahead)?;
        let eff_threads = if persistent {
            256
        } else if consumers == 2 {
            384
        } else {
            input.threads_per_block.min(256)
        };
        let q_stages = if persistent { 2u32 } else { 1u32 };
        let raw_q_bytes = input.dtype.checked_tile_bytes(local_q.checked_mul(input.head_cols)?)?;
        let q_bytes = align_up(raw_q_bytes, 1024);
        let k_tile_bytes = input.dtype.checked_tile_bytes(local_kv.checked_mul(input.head_cols)?)?;
        let v_tile_bytes = if shares { 0 } else { input.dtype.checked_tile_bytes(input.block_kv.checked_mul(local_dv)?)? };
        let v_stage_bytes = if shares { 0 } else { input.dtype.checked_tile_bytes(pv_k.checked_mul(local_dv)?)? };
        let kv_stage_stride = align_up(k_tile_bytes.checked_add(v_stage_bytes)?, 1024);
        let k_stride = align_up(k_tile_bytes, 1024);
        let v_stride = align_up(v_stage_bytes, 1024);

        let q_empty_off = 8u32.checked_mul(q_stages)?;
        let kv_full_off = if persistent { q_empty_off.checked_add(8u32.checked_mul(q_stages)?)? } else { 8 };
        let kv_empty_off = kv_full_off.checked_add(8u32.checked_mul(k_stages)?)?;
        let v_full_off = kv_empty_off.checked_add(8u32.checked_mul(k_stages)?)?;
        let v_empty_off = v_full_off.checked_add(8u32.checked_mul(v_stages)?)?;
        let meta_full_off = if split_kv_ring {
            v_empty_off.checked_add(8u32.checked_mul(v_stages)?)?
        } else {
            kv_empty_off.checked_add(8u32.checked_mul(k_stages)?)?
        };
        let s_full_off = meta_full_off.checked_add(if fwd_sparse_meta { 8u32.checked_mul(v_stages)? } else { 0 })?;
        let p_full_off = s_full_off.checked_add(8u32.checked_mul(slots)?)?;
        let p_half0_off = p_full_off.checked_add(8u32.checked_mul(slots)?)?;
        let o_full_off = p_half0_off.checked_add(if fwd_sparse_meta { 0 } else { 8u32.checked_mul(slots)? })?;
        let q_ready_off = o_full_off.checked_add(16u32.checked_mul(consumers)?)?;
        let q_landed_off = q_ready_off.checked_add(8)?;
        let o_empty_off = q_ready_off;
        let tmem_slot_off =
            q_ready_off.checked_add(if input.has_prologue { 8 * cta_group } else if persistent { 8 } else { 0 })?;
        let slots_off = align_up(tmem_slot_off.checked_add(4)?, 8);
        let slots_end = slots_off.checked_add(8 * eff_threads / 32)?;
        let skip_bits = input.has_key_bits
            && !input.has_fill
            && !input.has_rounds
            && !pair
            && !input.has_codes
            && !input.gathers
            && input.block_kv.is_multiple_of(32);
        let stage_kv_off = align_up(slots_end, 4);
        let s_kv_off = stage_kv_off.checked_add(if skip_bits { 4u32.checked_mul(k_stages)? } else { 0 })?;
        let after_kv = s_kv_off.checked_add(if skip_bits { 4u32.checked_mul(slots)? } else { 0 })?;
        let has_ids = fwd_sparse_meta && input.has_key_ids;
        let v_bits_off = align_up(after_kv, 16);
        let v_kids_off = v_bits_off.checked_add(if fwd_sparse_meta { v_stages.checked_mul(1024)? } else { 0 })?;
        let v_uni_off = align_up(v_kids_off.checked_add(if has_ids { v_stages.checked_mul(256)? } else { 0 })?, 8);
        let after_meta = v_uni_off.checked_add(if has_ids { v_stages.checked_mul(8)? } else { 0 })?;
        let header_end = align_up(after_meta, 16);

        let mut sm = rime_cute::SmemStorage::new(1024).ok()?;
        let _ = sm.tile(1, header_end.max(1024), 1).ok()?;
        let (q_off, kv_base, v_base, total_smem) = if persistent {
            let qo = sm.tile(2, q_bytes, 1).ok()?;
            let kb = sm.tile(k_stages, k_stride, 1).ok()?;
            let vb = sm.tile(v_stages, v_stride, 1).ok()?;
            (qo, kb, vb, sm.bytes())
        } else if split_kv_3k2v {
            let qo = sm.tile(1, q_bytes, 1).ok()?;
            let kb = sm.tile(k_stages, k_stride, 1).ok()?;
            let vb = sm.tile(v_stages, v_stride, 1).ok()?;
            (qo, kb, vb, sm.bytes())
        } else {
            let qo = sm.tile(1, q_bytes, 1).ok()?;
            let kb = sm.tile(k_stages, kv_stage_stride, 1).ok()?;
            (qo, kb, kb.checked_add(k_tile_bytes)?, sm.bytes())
        };
        Some(Self {
            k_stages,
            v_stages,
            q_stages,
            lookahead,
            slots,
            threads_per_block: eff_threads,
            split_kv_ring,
            split_kv_3k2v,
            fwd_sparse_meta,
            skip_bits,
            q_empty_off,
            kv_full_off,
            kv_empty_off,
            v_full_off,
            v_empty_off,
            meta_full_off,
            s_full_off,
            p_full_off,
            p_half0_off,
            o_full_off,
            q_ready_off,
            q_landed_off,
            o_empty_off,
            tmem_slot_off,
            slots_off,
            stage_kv_off,
            s_kv_off,
            v_bits_off,
            v_kids_off,
            v_uni_off,
            q_off,
            kv_base,
            v_base,
            k_stride,
            v_stride,
            kv_stage_stride,
            q_bytes,
            k_tile_bytes,
            v_tile_bytes,
            total_smem,
        })
    }
}

/// Emits warp-wide `spans.bits` check across `q_rows` query rows from `q_base_reg` on and `[kv_reg, kv_reg + block_kv)`
/// keys (`block_kv` a multiple of 32), setting `out_pred` to whether any bit is set (uniform across all 32 warp lanes).
/// When `save_words` is true (`q_rows == 128`, `block_kv == 64`), retains each lane's 4 rows × 2 aligned words in
/// `%r_bt_s{0..3}_{0..1}` for zero-reload publication into SMEM.
fn emit_fwd_check_kv_tile_bits(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    q_base_reg: &str,
    kv_reg: &str,
    q_rows: u32,
    out_pred: &str,
    save_words: bool,
) {
    let words = spec.block_kv / 32;
    let q_iters = q_rows.div_ceil(32);
    body.extend([
        format!("shr.u32 %r_bt_w0, {kv_reg}, 5;"),
        format!("and.b32 %r_bt_sh, {kv_reg}, 31;"),
        format!("setp.ne.u32 {out_pred}, %r_bt_sh, 0;"),
        "mov.u32 %r_bt_any, 0;".into(),
        "mul.wide.u32 %rd_bt_wstride, %r_seq_q, 4;".into(),
        // Compute base pointer for `qi = 0` once and step by `32 * 4 = 128` bytes across `q_iters`.
        format!("add.u32 %r_bt_q, {q_base_reg}, %r_lane;"),
        "mul.wide.u32 %rd_bt_tmp, %r_bt_w0, %r_seq_q;".into(),
        "cvt.u64.u32 %rd_bt_cur, %r_bt_q;".into(),
        "add.u64 %rd_bt_tmp, %rd_bt_tmp, %rd_bt_cur;".into(),
        "shl.b64 %rd_bt_tmp, %rd_bt_tmp, 2;".into(),
        "add.u64 %rd_bt_tmp, %rd_sf_bits, %rd_bt_tmp;".into(),
    ]);
    for qi in 0..q_iters {
        let q_off = qi * 32;
        if q_off == 0 {
            body.push("mov.u32 %r_bt_t, %r_lane;".into());
        } else {
            body.push(format!("add.u32 %r_bt_t, %r_lane, {q_off};"));
        }
        body.push(format!("add.u32 %r_bt_q, {q_base_reg}, %r_bt_t;"));
        if q_rows < (qi + 1) * 32 {
            body.extend([
                format!("setp.lt.u32 %p_bt_qok, %r_bt_t, {q_rows};"),
                "setp.lt.u32 %p_bt_ld, %r_bt_q, %r_seq_q;".into(),
                "and.pred %p_bt_qok, %p_bt_qok, %p_bt_ld;".into(),
            ]);
        } else {
            body.push("setp.lt.u32 %p_bt_qok, %r_bt_q, %r_seq_q;".into());
        }
        body.extend([
            if qi == 0 {
                "mov.u64 %rd_bt_cur, %rd_bt_tmp;".into()
            } else {
                format!("add.u64 %rd_bt_cur, %rd_bt_tmp, {};", qi * 128)
            },
            "setp.lt.u32 %p_bt_ld, %r_bt_w0, %r_sf_words;".into(),
            "and.pred %p_bt_ld, %p_bt_ld, %p_bt_qok;".into(),
            "mov.u32 %r_bt_prev, 0;".into(),
            "@%p_bt_ld ld.global.u32 %r_bt_prev, [%rd_bt_cur];".into(),
        ]);
        for j in 0..words {
            body.extend([
                "add.u64 %rd_bt_cur, %rd_bt_cur, %rd_bt_wstride;".into(),
                format!("add.u32 %r_bt_t, %r_bt_w0, {};", j + 1),
                "setp.lt.u32 %p_bt_ld, %r_bt_t, %r_sf_words;".into(),
                "and.pred %p_bt_ld, %p_bt_ld, %p_bt_qok;".into(),
            ]);
            if j + 1 == words {
                // Skip trailing overlap word load when `kv_reg` is 32-aligned (`%r_bt_sh == 0`).
                body.push(format!("and.pred %p_bt_ld, %p_bt_ld, {out_pred};"));
            }
            body.extend([
                "mov.u32 %r_bt_next, 0;".into(),
                "@%p_bt_ld ld.global.u32 %r_bt_next, [%rd_bt_cur];".into(),
                "shf.r.clamp.b32 %r_bt_v, %r_bt_prev, %r_bt_next, %r_bt_sh;".into(),
                "or.b32 %r_bt_any, %r_bt_any, %r_bt_v;".into(),
            ]);
            if save_words {
                body.push(format!("mov.u32 %r_bt_s{qi}_{j}, %r_bt_v;"));
            }
            if j + 1 < words {
                body.push("mov.u32 %r_bt_prev, %r_bt_next;".into());
            }
        }
    }
    body.extend([
        format!("setp.ne.u32 {out_pred}, %r_bt_any, 0;"),
        format!("vote.sync.ballot.b32 %r_bt_bal, {out_pred}, 0xffffffff;"),
        format!("setp.ne.u32 {out_pred}, %r_bt_bal, 0;"),
    ]);
}

/// Publishes surviving tile's 128×2 aligned bitmask words and (if `spans.ids`) 64 `key_ids` + `(min, max)`
/// uniform-doc pair from the 32 load-warp lanes into `stage_reg`'s `v_empty`-bound SMEM metadata slot.
fn emit_publish_fwd_sparse_meta(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    stage_reg: &str,
    kv_reg: &str,
    smem: &BlackwellFwdSmem,
) {
    let q_iters = spec.tile_tokens().div_ceil(32);
    body.extend([
        format!("shl.b32 %r_bt_t, {stage_reg}, 10;"),
        "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
        "shl.b32 %r_bt_v, %r_lane, 3;".into(),
        "add.u32 %r_bt_t, %r_bt_t, %r_bt_v;".into(),
    ]);
    for qi in 0..q_iters {
        body.push(format!(
            "st.shared.v2.u32 [%r_bt_t + {}], {{%r_bt_s{qi}_0, %r_bt_s{qi}_1}};",
            smem.v_bits_off + qi * 256
        ));
    }
    if spec.surface.spans.is_some_and(|s| s.ids) {
        body.extend([
            format!("shl.b32 %r_bt_t, {stage_reg}, 8;"),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            "shl.b32 %r_bt_v, %r_lane, 2;".into(),
            "add.u32 %r_bt_t, %r_bt_t, %r_bt_v;".into(),
            format!("add.u32 %r_bt_q, {kv_reg}, %r_lane;"),
            "min.u32 %r_bt_q, %r_bt_q, %r_sf_kv_last;".into(),
            "mul.wide.u32 %rd_sf, %r_bt_q, 4;".into(),
            "add.u64 %rd_sf_ptr, %rd_sf_kids, %rd_sf;".into(),
            "ld.global.u32 %r_bt_prev, [%rd_sf_ptr];".into(),
            format!("add.u32 %r_bt_q, {kv_reg}, %r_lane;"),
            "add.u32 %r_bt_q, %r_bt_q, 32;".into(),
            "min.u32 %r_bt_q, %r_bt_q, %r_sf_kv_last;".into(),
            "mul.wide.u32 %rd_sf, %r_bt_q, 4;".into(),
            "add.u64 %rd_sf_ptr, %rd_sf_kids, %rd_sf;".into(),
            "ld.global.u32 %r_bt_next, [%rd_sf_ptr];".into(),
            format!("st.shared.u32 [%r_bt_t + {}], %r_bt_prev;", smem.v_kids_off),
            format!("st.shared.u32 [%r_bt_t + {}], %r_bt_next;", smem.v_kids_off + 128),
            "min.s32 %r_bt_v, %r_bt_prev, %r_bt_next;".into(),
            "max.s32 %r_bt_any, %r_bt_prev, %r_bt_next;".into(),
        ]);
        for lanes in [16u32, 8, 4, 2, 1] {
            body.extend([
                format!("shfl.sync.bfly.b32 %r_bt_q, %r_bt_v, {lanes}, 31, 0xffffffff;"),
                "min.s32 %r_bt_v, %r_bt_v, %r_bt_q;".into(),
                format!("shfl.sync.bfly.b32 %r_bt_q, %r_bt_any, {lanes}, 31, 0xffffffff;"),
                "max.s32 %r_bt_any, %r_bt_any, %r_bt_q;".into(),
            ]);
        }
        body.extend([
            format!("shl.b32 %r_bt_t, {stage_reg}, 3;"),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            format!("@%p_w0 st.shared.v2.u32 [%r_bt_t + {}], {{%r_bt_v, %r_bt_any}};", smem.v_uni_off),
        ]);
    }
    body.push("bar.warp.sync 0xffffffff;".into());
}

/// Shared predicate for whether a 1-CTA Blackwell forward CTA runs in 2-CTA/SM `setmaxnreg (40, 208)`
/// mode (persistent decode whenever `>= 2` CTAs/SM fit; non-persistent only when promoted at exact 2 CTAs/SM).
#[allow(clippy::too_many_arguments)]
pub(crate) const fn blackwell_fwd_two_cta_resident(
    facts: NvidiaTargetFacts,
    cta_div: u32,
    persistent: bool,
    block_kv: u32,
    consumers: u32,
    threads_per_block: u32,
    tmem_columns: u32,
    smem_bytes: u32,
) -> bool {
    threads_per_block == 256
        && consumers == 1
        && if persistent {
            plan::blackwell_fwd_fits_2cta(facts, cta_div, block_kv, tmem_columns, smem_bytes)
        } else {
            plan::blackwell_fwd_promote_2cta_threads(facts, cta_div, block_kv, 192, tmem_columns, smem_bytes) == 256
        }
}

/// Shared `setmaxnreg` `(producer, consumer)` register budgets for 1-CTA Blackwell forward
/// (`persistent_decode`, 2-CTA-resident promoted `256`-thread CTAs, and multi-consumer `idle_warps > 0` CTAs).
pub(crate) fn blackwell_fwd_setmaxnreg(
    persistent: bool,
    two_cta_resident: bool,
    consumers: u32,
    threads_per_block: u32,
) -> Option<(u32, u32)> {
    let idle_warps = if persistent { 0 } else { (threads_per_block / 32).saturating_sub(4 * consumers + 2) };
    if persistent {
        // At 2 CTAs/SM, `(40, 208)` fits 2 * 128 * 248 = 63,488 <= 65,536 regs/SM.
        // At 1 CTA/SM, SMEM/TMEM already caps residency at 1 CTA/SM (`65,536` regs available),
        // so give the loader+MMA warpgroup 96 regs (`128 * (96 + 232) = 41,984 <= 65,536`) instead
        // of starving wide `bkv=256` persistent tiles at 40 regs.
        Some(if two_cta_resident { (40, 208) } else { (96, 232) })
    } else if two_cta_resident {
        Some((40, 208))
    } else {
        (idle_warps > 0).then(|| hopper_setmaxnreg_budgets(consumers + 1, 1))
    }
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`): a warp-specialized FlashAttention forward. One warp loads the CTA's queries
/// once and its ring of keys and values by TMA, one warp issues every `tcgen05.mma`, and each softmax warpgroup holds up to
/// 128 rows of queries; a CTA of 256 rows has two, which share the ring. A warpgroup's scores land in tensor memory, it
/// writes `P` back over them, and `P · V` reads `P` from there (PTX ISA 9.7.18.10). A product's reads of A come before the
/// next one's writes of D from the same thread (9.7.18.6.2), so the scores of a later tile issue right behind `P · V` over
/// the same columns, and the tensor core multiplies for one warpgroup while the other computes its softmax. Where tensor
/// memory has room, each warpgroup has the scores of two tiles in flight (`blackwell_prefill_lookahead`).
///
/// A warp rescales its output only once a row's maximum has grown by more than 2^8 since it last did, as FlashAttention 4
/// does: until then its rows keep their old maximum, `P` stays below 2^8, and the result is the same. A pair of CTAs
/// (`cta_group::2`) splits the rows, keys and values of one tile, and the leader multiplies for both.
fn build_blackwell_tcgen05_attn_kernel(
    spec: &AttentionCodegenSpec,
    plan: &LegalizedIsaPlan,
    facts: NvidiaTargetFacts,
    smem_bytes: u32,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    let cta_group = plan.cta_group_size;
    let pair = cta_group == 2;
    let cta_mod = if pair { "cta_group::2" } else { "cta_group::1" };
    let local_q = spec.block_q / cta_group;
    let local_kv = spec.block_kv / cta_group;
    // The CTA's part of the values (`value_parts`), which a pair splits the columns of between its CTAs, each its share's
    // whole swizzle atoms (`n_pv`, `pv_cols`), and which a CTA may read from its keys' tile (`values_share_keys`).
    let part = spec.value_part();
    let n_pv = spec.pv_cols(cta_group);
    let shares = spec.values_share_keys();
    let local_dv = n_pv / cta_group;
    let consumers = blackwell_prefill_consumers(local_q);
    let rows = local_q / consumers;
    let smem_cfg = BlackwellFwdSmem::of(spec, plan.family, cta_group, threads_per_block, facts);
    let lookahead = smem_cfg.lookahead;
    let load_warp = 4 * consumers;
    let m_mma = rows * cta_group;
    // A cache's rows that no box of a tensor map places come one at a time, by the load warp's lanes.
    let gathers = spec.gathers_keys();
    // A window bounds the tiles one CTA walks: what serves a tile past them (a stage loaded again, scores issued ahead,
    // an output rescaled for a later tile) would never run, so it is not emitted.
    // A call that rounds its probabilities walks its key tiles twice (`surface::emit_double_walk`), only the second's
    // multiplying values.
    let (tiles, walked, rounds) = (spec.most_tiles(), spec.walked_tiles(), spec.surface.rounds.is_some());
    let tc_kind = cute_tcgen05_kind(spec.dtype);
    let tc_k = spec.dtype.tcgen05_k();
    let cta_group_u8 = if pair { 2u8 } else { 1u8 };
    let tc_op = crate::codegen::cute::mma_operand_type(spec.dtype);
    let qk_atom = crate::codegen::cute::MmaAtom::tcgen05(tc_op, cta_group_u8, m_mma, spec.block_kv, tc_k, false);
    let pv_atom = crate::codegen::cute::MmaAtom::tcgen05(tc_op, cta_group_u8, m_mma, n_pv, tc_k, false);
    let qk_tiled = crate::codegen::cute::TiledMma::new(qk_atom, [1, 1, 1], [1, 1, 1])
        .expect("valid Blackwell forward QK TiledMma");
    let pv_tiled = crate::codegen::cute::TiledMma::new(pv_atom, [1, 1, 1], [1, 1, 1])
        .expect("valid Blackwell forward PV TiledMma");
    let bits = spec.dtype.element_bits();
    let pv_k = align_up(spec.block_kv, tc_k);
    let q_tx_bytes = spec
        .dtype
        .checked_tile_bytes(if spec.packed_heads > 1 { spec.valid_q_rows() } else { local_q } * spec.head_cols())
        .unwrap_or(0);
    let persistent = spec.persistent_decode();
    let split_kv_ring = smem_cfg.split_kv_ring;
    let split_kv_3k2v = smem_cfg.split_kv_3k2v;
    let fwd_sparse_meta = smem_cfg.fwd_sparse_meta;
    let skip_bits = smem_cfg.skip_bits;
    let k_stages = smem_cfg.k_stages;
    let v_stages = smem_cfg.v_stages;
    let q_stages = smem_cfg.q_stages;
    let slots = smem_cfg.slots;
    let q_bytes = smem_cfg.q_bytes;
    let k_tile_bytes = smem_cfg.k_tile_bytes;
    let v_tile_bytes = smem_cfg.v_tile_bytes;
    let kv_tx_bytes = k_tile_bytes + v_tile_bytes;
    let kv_stage_stride = smem_cfg.kv_stage_stride;
    let k_stride = smem_cfg.k_stride;
    let v_stride = smem_cfg.v_stride;
    let q_empty_off = smem_cfg.q_empty_off;
    let kv_full_off = smem_cfg.kv_full_off;
    let kv_empty_off = smem_cfg.kv_empty_off;
    let v_full_off = smem_cfg.v_full_off;
    let v_empty_off = smem_cfg.v_empty_off;
    let meta_full_off = smem_cfg.meta_full_off;
    let s_full_off = smem_cfg.s_full_off;
    let p_full_off = smem_cfg.p_full_off;
    let p_half0_off = smem_cfg.p_half0_off;
    let o_full_off = smem_cfg.o_full_off;
    let prologue = spec.surface.query_prologue.is_some();
    let q_ready_off = smem_cfg.q_ready_off;
    let q_landed_off = smem_cfg.q_landed_off;
    let o_empty_off = smem_cfg.o_empty_off;
    let tmem_slot_off = smem_cfg.tmem_slot_off;
    let slots_off = smem_cfg.slots_off;
    let stage_kv_off = smem_cfg.stage_kv_off;
    let s_kv_off = smem_cfg.s_kv_off;
    let q_off = smem_cfg.q_off;
    let kv_base = smem_cfg.kv_base;
    let v_base = smem_cfg.v_base;
    let two_cta_resident = blackwell_fwd_two_cta_resident(
        facts,
        cta_group,
        persistent,
        spec.block_kv,
        consumers,
        threads_per_block,
        tmem_columns,
        smem_bytes,
    );
    // A cache of codes lands each stage's codes past the stages' tiles (`codes`), which the load warp takes into them.
    let codes = codes::CodeStage::of(spec, kv_base + k_stages * kv_stage_stride);
    let refills = walked > k_stages || persistent || (skip_bits && walked >= k_stages);
    let v_refills = walked > v_stages || persistent || (skip_bits && !split_kv_ring && walked >= v_stages);
    let scores_ahead = walked > lookahead || skip_bits;
    let several = tiles > 1;
    // `P` packs `32 / bits` elements a column of tensor memory, low element first; a product takes `tc_k` of them.
    let per_col = 32 / bits;
    let p_cols = pv_k / per_col;
    // Tensor memory, as the planner counts it: warpgroup `g` has the scores of slot `b` at column `g * span + b * block_kv`,
    // then its output; where every CTA walks one tile of keys, its output lies over that tile's scores past `P`.
    let (o_col, span) = if output_over_scores(false, spec.walk_mask(), (spec.block_q, spec.block_kv), &spec.surface) {
        (p_cols, spec.block_kv.max(p_cols + n_pv))
    } else {
        (lookahead * spec.block_kv, lookahead * spec.block_kv + n_pv)
    };

    let v_swz = effective_local_swizzle(spec.dtype, local_dv, spec.swizzle);
    let idesc_qk = crate::codegen::cute::tcgen05_idesc(qk_atom, spec.dtype, false, false, None);
    // `P` is K-major in tensor memory; `V` is MN-major (`N = n_pv` contiguous, `K = pv_k` strided).
    let idesc_pv = crate::codegen::cute::tcgen05_idesc(pv_atom, spec.dtype, false, true, None);
    let (lbo, sbo) = swizzle_lbo_sbo(spec.swizzle);
    let (v_lbo, v_sbo) = swizzle_mn_major_lbo_sbo(v_swz, pv_k);
    let qk_desc_hi = encode_tcgen05_smem_desc(0, lbo, sbo, 0, spec.swizzle);
    let v_desc_hi = encode_tcgen05_smem_desc(0, v_lbo, v_sbo, 0, v_swz);
    let qk_steps = (spec.head_cols() / tc_k).max(1);
    let pv_steps = (pv_k / tc_k).max(1);
    let d_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_cols());
    let v_atom_bytes = tma_atom_bytes(spec.dtype, v_swz, local_dv);
    let tc_k_bytes = spec.dtype.checked_tile_bytes(tc_k).unwrap_or(16);
    let p_step_cols = tc_k / per_col;
    // Scores are worked in chunks of 16 columns; a row of up to 128 stays in registers, unless each column also reads a
    // key's scale beside its bias, whose loads would hold a row's every score at once: then a chunk at a time.
    let chunks = spec.block_kv / 16;
    let in_regs = spec.block_kv <= 128 && !spec.surface.key_scales;
    let fused_scale = fused_softmax_scale(spec) && in_regs;
    let s_regs = if in_regs { spec.block_kv } else { 16 };
    let p_chunk_cols = 16 / per_col;
    let p_pad_cols = (pv_k - spec.block_kv) / per_col;
    let o_chunks = part / 16;
    let fast_f32x2_p = in_regs
        && !rounds
        && matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16)
        && spec.surface.rounds.is_none()
        && spec.surface.dropout.is_none()
        && !spec.surface.key_scales
        && p_pad_cols == 0
        && (spec.block_kv == 64 || spec.block_kv == 128);
    let split_p_pub = fast_f32x2_p
        && !fwd_sparse_meta
        && spec.block_kv == 128
        && pv_steps >= 2
        && pv_steps.is_multiple_of(2);
    // Double-buffer `tcgen05.ld.x16` of `O` across `%f_o0..15` and dead `%f_s0..15` on 1-CTA/SM and
    // 2-CTA pair kernels; keep `two_cta_resident` (`minnctapersm = 2`) kernels on the single-bank
    // `%f_o0..15` epilogue so the entry/rejoin budget stays within 128 regs (0 B spill).
    let double_buf_o = o_chunks >= 2 && !two_cta_resident;

    let tmem_ld = |body: &mut Vec<String>, first: u32, n: u32, bank: &str, addr: &str| {
        let names: Vec<String> = (first..first + n).map(|i| format!("{bank}{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        crate::codegen::cute::emit_tcgen05_ld(body, crate::codegen::cute::Tcgen05LdShape::S32x32b, &refs, addr);
    };
    let tmem_st = |body: &mut Vec<String>, addr: &str, first: u32, n: u32, bank: &str| {
        let names: Vec<String> = (first..first + n).map(|i| format!("{bank}{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        crate::codegen::cute::emit_tcgen05_st(body, crate::codegen::cute::Tcgen05LdShape::S32x32b, addr, &refs);
    };
    let commit = |body: &mut Vec<String>, bar: &str| {
        crate::codegen::cute::emit_tcgen05_commit(body, cta_group_u8, None, bar, pair.then_some("%rh_mcast"));
    };
    // Waits on the barrier at register `bar` for `parity`; barriers that another CTA arrives on are waited at cluster scope.
    let wait = |body: &mut Vec<String>, bar: &str, parity: &str, tag: &str, remote: bool| {
        let scope = if remote && pair {
            rime_schedule::ir::Scope::Cluster
        } else {
            rime_schedule::ir::Scope::Cta
        };
        crate::codegen::cute::schedule::attention::emit_mbar_wait(body, &format!("L_WAIT_{tag}"), "%p_done", bar, parity, scope);
    };
    // Arrives on the leader's barrier at register `bar` (a CTA of its own is its own leader).
    // On 2-CTA pairs, use the directional restricted proxy release + `.relaxed.cluster` arrive so
    // `ptxas` avoids `MEMBAR.ALL.GPU` draining in-flight K/V TMA copies every KV tile.
    let arrive_on_leader = |body: &mut Vec<String>, bar: &str| {
        if pair {
            crate::codegen::cute::schedule::attention::emit_mbar_arrive_cluster_restricted(body, bar, "%rd_peer_bar");
        } else {
            body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [{bar}];"));
        }
    };

    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    let causal_remap = can_causal_fwd_grid_remap(spec);
    let (q_axis, q_naxis) = if spec.swaps_decode_grid() { ("%ctaid.y", "%nctaid.y") } else { ("%ctaid.x", "%nctaid.x") };
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
    ]);
    if causal_remap {
        surface::emit_causal_tile_outer_remap_banded(
            &mut body,
            if pair { 2 } else { 1 },
            fwd_packed_groups(spec),
            true,
            "%r_bid_q",
            fwd_causal_l2_band(spec),
        );
    } else {
        body.push(format!("mov.u32 %r_bid_q, {q_axis};"));
        emit_causal_q_reverse(&mut body, spec, q_naxis);
        if pair {
            body.push("shr.u32 %r_bid_q, %r_bid_q, 1;".into());
        }
    }
    if pair {
        // Two peer CTAs in a cluster share ONE `block_q` tile (`cluster_q`), so both compute
        // the same `%r_q_row_base` and bounds of keys while splitting rows of `Q`/`K` and columns of `V` by `%cluster_ctarank`.
        body.extend([
            format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {};", spec.block_q),
            "mov.u32 %r_ctarank, %cluster_ctarank;".into(),
            "and.b32 %r_peer, %r_ctarank, 1;".into(),
            "setp.eq.u32 %p_leader, %r_peer, 0;".into(),
            format!("mad.lo.u32 %r_q_cta_base, %r_peer, {local_q}, %r_q_row_base;"),
            format!("mul.lo.u32 %r_k_cta_off, %r_peer, {local_kv};"),
            format!("mul.lo.u32 %r_v_col_base, %r_peer, {local_dv};"),
            "mov.u32 %r_loaders, 1;".into(),
            "@%p_leader mov.u32 %r_loaders, 2;".into(),
            "mov.u16 %rh_mcast, 3;".into(),
        ]);
    } else {
        if spec.packed_heads <= 1 {
            body.push(format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {};", spec.block_q));
        }
        body.push("mov.u32 %r_k_cta_off, 0;".into());
    }
    body.extend([
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
    ]);
    if fused_scale {
        body.extend([
            "setp.gt.f32 %p_pos_scale, %f_scale, 0f00000000;".into(),
            "selp.f32 %f_s_eff, %f_scale, 0f3f800000, %p_pos_scale;".into(),
        ]);
    }
    emit_forward_heads_remapped(&mut body, spec, causal_remap);
    emit_shared_values_offset(&mut body, spec, &cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, local_kv, true)));
    // A pair's CTA loads its half of its part's columns.
    if pair && spec.value_parts() > 1 {
        body.push("add.u32 %r_v_col_base, %r_v_col_base, %r_vpart_col;".into());
    }
    if !pair {
        // A tile of packed heads has its first query from `emit_forward_heads`.
        body.push("mov.u32 %r_q_cta_base, %r_q_row_base;".into());
    }
    let fast_empty = !persistent && can_fast_empty_fwd(spec, pair);
    if persistent {
        body.extend([
            "ld.param.u32 %r_batch_total, [batch_total];".into(),
            "mov.u32 %r_batch_stride, %nctaid.y;".into(),
        ]);
        surface::emit_persistent_cache_setup(&mut body, spec);
        body.extend([
            "mov.u64 %rd_smem, smem_buf;".into(),
            "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        ]);
    } else {
        surface::emit_surface_setup(&mut body, spec);
        if fast_empty {
            body.extend([
                "setp.eq.u32 %p_done, %r_seq_kv, 0;".into(),
                "@%p_done bra L_BW_EMPTY_CTA;".into(),
            ]);
        }
        body.extend([
            "mov.u64 %rd_smem, smem_buf;".into(),
            "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        ]);
        emit_kv_loop_bounds(&mut body, spec, threads_per_block, slots_off);
        if fast_empty {
            body.extend([
                "setp.ge.u32 %p_done, %r_kv, %r_kv_end;".into(),
                "@%p_done bra L_BW_EMPTY_CTA;".into(),
            ]);
        }
    }
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
    }
    // The loading thread initializes the barriers; warp 0 allocates tensor memory. Only softmax threads store results.
    // On pairs, direct `.cta_group::2.shared::cluster` TMA completes leader mbarriers with one leader `expect_tx`.
    body.extend([
        format!("setp.eq.u32 %p_w0, %r_tid, {};", 32 * load_warp),
        "setp.lt.u32 %p_alloc, %r_tid, 32;".into(),
        "setp.ne.u32 %p_in_q, %r_tid, %r_tid;".into(),
        "mov.u64 %rd_out, 0;".into(),
    ]);
    if !double_buf_o {
        // The output's last columns, stored by every thread after tensor memory is freed: zero where no key was seen.
        body.extend((0..16).map(|i| format!("mov.f32 %f_o{i}, 0f00000000;")));
    }
    // A slot's `P` is written by the 4 warps of its warpgroup; the leader of a pair counts those of both CTAs.
    if pair {
        body.push("shl.b32 %r_softmax_warps, %r_loaders, 2;".into());
    }
    let p_arrivals = if pair { "%r_softmax_warps" } else { "4" };
    for qs in 0..q_stages {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", 8 * qs));
    }
    if persistent {
        for qs in 0..q_stages {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_empty_off + 8 * qs));
        }
    }
    if split_kv_ring {
        let v_empty_arrivals = if fwd_sparse_meta { 2 } else { 1 };
        for vs in 0..v_stages {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", v_full_off + 8 * vs));
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {v_empty_arrivals};", v_empty_off + 8 * vs));
        }
    }
    if fwd_sparse_meta {
        for vs in 0..v_stages {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", meta_full_off + 8 * vs));
        }
    }
    if prologue {
        // Every softmax warp of the pair hands over its rows; the leader's products tell each CTA its queries landed.
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {q_ready_off}], {};", 4 * consumers * cta_group));
        if pair {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {q_landed_off}], 1;"));
        }
    }
    // A gathered stage is full once each lane of the load warp's copies have landed; TMA stages complete in 1 arrival.
    let kv_arrivals = if gathers { "32" } else { "1" };
    let kv_empty_arrivals = if skip_bits { 2 } else { 1 };
    let s_full_arrivals = if skip_bits { 2 } else { 1 };
    for s in 0..k_stages {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {kv_arrivals};", kv_full_off + 8 * s));
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {kv_empty_arrivals};", kv_empty_off + 8 * s));
    }
    for slot in 0..slots {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {s_full_arrivals};", s_full_off + 8 * slot));
        body.push(format!(
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {p_arrivals};",
            p_full_off + 8 * slot
        ));
        if split_p_pub {
            body.push(format!(
                "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {p_arrivals};",
                p_half0_off + 8 * slot
            ));
        }
    }
    for g in 0..consumers {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", o_full_off + 16 * g));
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", o_full_off + 16 * g + 8));
    }
    if persistent {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {o_empty_off}], 4;"));
    }
    crate::codegen::cute::emit_tmem_alloc(
        &mut body, cta_group, "%p_alloc", "L_ATTN_AFTER_ALLOC", &format!("%r_smem32 + {tmem_slot_off}"), tmem_columns,
    );
    if pv_k > spec.block_kv {
        // TMA fills rows `0..block_kv` of each `V` atom. The products read `pv_k`, so zero the rest once.
        let v_row_bytes = spec.dtype.checked_tile_bytes(local_dv).unwrap_or(0);
        let num_v_atoms = v_row_bytes.checked_div(v_atom_bytes).unwrap_or(1);
        let pad_words = (pv_k - spec.block_kv) * v_atom_bytes / 4;
        body.push("mov.u32 %r_zero, 0;".into());
        for (stage, atom) in (0..v_stages).flat_map(|s| (0..num_v_atoms).map(move |a| (s, a))) {
            let v_slot = if split_kv_ring {
                v_base + stage * v_stride
            } else {
                kv_base + stage * kv_stage_stride + k_tile_bytes
            };
            let pad = v_slot + (atom * pv_k + spec.block_kv) * v_atom_bytes;
            for word in (0..pad_words).step_by(threads_per_block as usize) {
                let threads = (pad_words - word).min(threads_per_block);
                body.extend([
                    format!("setp.lt.u32 %p_pad, %r_tid, {threads};"),
                    "shl.b32 %r_pad_off, %r_tid, 2;".into(),
                    "add.u32 %r_pad_off, %r_pad_off, %r_smem32;".into(),
                    format!("@%p_pad st.shared.u32 [%r_pad_off + {}], %r_zero;", pad + word * 4),
                ]);
            }
        }
    }
    emit_zero_packed_q_tail(&mut body, spec, q_off, threads_per_block);
    if persistent {
        emit_zero_packed_q_tail(&mut body, spec, q_off + q_bytes, threads_per_block);
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
    ]);
    if pair {
        body.extend([
            "fence.mbarrier_init.release.cluster;".into(),
            "barrier.cluster.arrive.release.aligned;".into(),
            "barrier.cluster.wait.acquire.aligned;".into(),
        ]);
    } else {
        body.push("bar.sync 0;".into());
    }
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem, [%r_smem32 + {tmem_slot_off}];"),
    ]);
    surface::emit_double_walk(&mut body, spec);
    // Warps past the one that multiplies only fill its warpgroup, whose registers `setmaxnreg` hands to the softmax: an
    // SM sub-partition holds a quarter of the register file, and the warps of the block spread over all four. That
    // warpgroup then leaves on its own (`ptxas` drops a raise whose path meets a lowered one), and the softmax
    // warpgroups meet without it: what it leaves behind are products the softmax waits for.
    let idle_warps = if persistent { 0 } else { threads_per_block / 32 - load_warp - 2 };
    let registers = blackwell_fwd_setmaxnreg(persistent, two_cta_resident, consumers, threads_per_block);
    let loader_regs = registers.map_or(255, |(fewer, _)| fewer);
    let has_sources = spec.surface.cache.is_some_and(|cache| cache.sources);
    let page_prefetch = if persistent || (!pair && !gathers && !fwd_sparse_meta && codes.is_none()) {
        key_tile_page_prefetch(
            spec,
            spec.block_kv,
            loader_regs,
            loader_live_regs(persistent, split_kv_3k2v, rounds, has_sources),
            !persistent,
        )
    } else {
        KeyPagePrefetch::None
    };
    let role_exit = if registers.is_some() { "L_ROLE_EXIT" } else { "L_REJOIN" };
    let meet = if registers.is_some() { format!("barrier.sync 1, {};", 128 * consumers) } else { "bar.sync 0;".into() };
    body.extend([
        format!("setp.lt.u32 %p_role, %r_warp, {load_warp};"),
        "@%p_role bra L_SOFTMAX;".into(),
    ]);
    if let Some((fewer, _)) = registers {
        body.push(format!("setmaxnreg.dec.sync.aligned.u32 {fewer};"));
    }
    if persistent {
        // Dedicated warps inside WG1: warp 4 = Q loader, warp 5 = K loader, warp 6 = V loader, warp 7 = MMA issuer.
        body.extend([
            format!("setp.lt.u32 %p_role, %r_warp, {};", load_warp + 3),
            "@%p_role bra L_LOAD;".into(),
        ]);
    } else {
        body.extend([
            format!("setp.eq.u32 %p_role, %r_warp, {load_warp};"),
            "@%p_role bra L_LOAD;".into(),
        ]);
        if idle_warps > 0 {
            body.extend([format!("setp.gt.u32 %p_role, %r_warp, {};", load_warp + 1), format!("@%p_role bra {role_exit};")]);
        }
    }

    // ============================================================================================
    // MMA warp: lane 0 issues every product. In a pair the leader's does, and the other's passes on its loads.
    // ============================================================================================
    let issue_qk_slot = |body: &mut Vec<String>, g: u32, slot_reg: &str, tag: &str| {
        if split_kv_ring && g + 1 == consumers && !persistent && refills && skip_bits {
            // Release generic `stage_kv` read on `kv_empty` ahead of `tcgen05.mma`/`commit` (`UTCBAR`) so the
            // two-arrival empty barrier receives its thread arrival before async `UTCBAR` commits.
            body.extend([
                "mad.lo.u32 %r_bar, %r_qk_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {kv_empty_off};"),
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            ]);
        }
        // Scores of warpgroup `g` into slot `slot_reg`, from the stage at `%r_k_addr`.
        body.extend([
            format!("mad.lo.u32 %r_mma_col, {slot_reg}, {}, %r_tmem;", spec.block_kv),
            format!("add.u32 %r_mma_col, %r_mma_col, {};", g * span),
        ]);
        let (q_base_reg, q_base_off) = if persistent { ("%r_q_addr", 0u32) } else { ("%r_smem32", q_off) };
        let qk_desc_expr = format!("{qk_desc_hi}");
        let (mut prev_q, mut prev_k) = (None, None);
        for step in 0..qk_steps {
            let q_step_off =
                q_base_off + g * rows * d_atom_bytes + tma_atom_subtile_offset(local_q, d_atom_bytes, tc_k_bytes, step);
            let k_step_off = tma_atom_subtile_offset(local_kv, d_atom_bytes, tc_k_bytes, step);
            let acc = if step == 0 { "%p_acc_zero" } else { "%p_acc_one" };
            emit_smem_desc_step(body, ("%rd_desc_q", &qk_desc_expr), (q_base_reg, q_step_off, prev_q), ("%r_step_a", "%rd_tmp"));
            emit_smem_desc_step(body, ("%rd_desc_k", &qk_desc_expr), ("%r_k_addr", k_step_off, prev_k), ("%r_step_b", "%rd_tmp"));
            prev_q = Some(q_step_off);
            prev_k = Some(k_step_off);
            crate::codegen::cute::emit_tcgen05_mma(
                body,
                qk_tiled,
                crate::codegen::cute::Tcgen05Operands {
                    pred: None,
                    d_tmem: "%r_mma_col",
                    a: crate::codegen::cute::Tcgen05A::SmemDesc("%rd_desc_q"),
                    b_desc: "%rd_desc_k",
                    idesc_reg: "%r_idesc_qk",
                    acc_pred: acc,
                    scale_tmem: None,
                    kind: tc_kind,
                    collector: None,
                },
            );
        }
        body.extend([
            format!("mad.lo.u32 %r_bar, {slot_reg}, 8, %r_smem32;"),
            format!("add.u32 %r_bar, %r_bar, {};", s_full_off + 8 * g * lookahead),
        ]);
        commit(body, "%r_bar");
        if split_kv_ring && g + 1 == consumers {
            // Release `K` SMEM slot immediately after the last consumer's `QK` (before softmax and `PV`),
            // decoupling `K` from `V`.
            let release_k = |body: &mut Vec<String>| {
                body.extend([
                    "mad.lo.u32 %r_bar, %r_qk_stage, 8, %r_smem32;".into(),
                    format!("add.u32 %r_bar, %r_bar, {kv_empty_off};"),
                ]);
                commit(body, "%r_bar");
            };
            if persistent {
                release_k(body);
            } else if refills {
                if !skip_bits {
                    body.extend([
                        format!("add.u32 %r_kv_tok, %r_qk_kv, {};", k_stages * spec.block_kv),
                        "setp.lt.u32 %p_refill, %r_kv_tok, %r_kv_end;".into(),
                        format!("@!%p_refill bra L_MMA_K_KEPT_{tag};"),
                    ]);
                    release_k(body);
                    body.push(format!("L_MMA_K_KEPT_{tag}:"));
                } else {
                    release_k(body);
                }
            }
        }
    };
    let issue_qk = |body: &mut Vec<String>, g: u32, tag: &str| issue_qk_slot(body, g, "%r_b", tag);
    let emit_persistent_item_bounds = |body: &mut Vec<String>, exit_lbl: &str, empty_lbl: &str, needs_key_tables: bool| {
        body.extend([
            "setp.ge.u32 %p_batch_done, %r_batch, %r_batch_total;".into(),
            format!("@%p_batch_done bra {exit_lbl};"),
        ]);
        surface::emit_persistent_batch_consume_and_prefetch(body, spec, needs_key_tables);
        emit_kv_loop_bounds(body, spec, threads_per_block, slots_off);
        body.extend([
            "setp.eq.u32 %p_item_empty, %r_seq_kv, 0;".into(),
            "setp.ge.u32 %p_kv_end, %r_kv, %r_kv_end;".into(),
            "or.pred %p_item_empty, %p_item_empty, %p_kv_end;".into(),
            format!("@%p_item_empty bra {empty_lbl};"),
        ]);
    };
    // The stage of the tile the next scores read: `%r_qk_stage`, full at parity `%r_qk_phase`.
    let await_qk_stage = |body: &mut Vec<String>, tag: &str| {
        body.extend([
            "mad.lo.u32 %r_bar, %r_qk_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {kv_full_off};"),
        ]);
        wait(body, "%r_bar", "%r_qk_phase", tag, true);
        if gathers {
            // The gathered rows came through the generic proxy; the products read them through the async one.
            body.push("fence.proxy.async.shared::cta;".into());
        }
        let k_step_stride = if split_kv_ring { k_stride } else { kv_stage_stride };
        body.extend([
            format!("mad.lo.u32 %r_k_addr, %r_qk_stage, {k_step_stride}, %r_smem32;"),
            format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
        ]);
    };
    let advance_qk = |body: &mut Vec<String>| {
        body.extend([
            format!("add.u32 %r_qk_kv, %r_qk_kv, {};", spec.block_kv),
            "add.u32 %r_qk_stage, %r_qk_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_qk_stage, {k_stages};"),
            "@%p_wrap mov.u32 %r_qk_stage, 0;".into(),
            "@%p_wrap xor.b32 %r_qk_phase, %r_qk_phase, 1;".into(),
        ]);
    };
    body.extend([
        "setp.eq.u32 %p_issue, %r_lane, 0;".into(),
        format!("@!%p_issue bra {role_exit};"),
    ]);
    if pair {
        // Direct paired TMA completes CTA 0's mbarriers with zero peer MMA-warp software relay.
        body.push(format!("@!%p_leader bra {role_exit};"));
    }
    body.push("mov.u32 %r_oslot, 0;".into());
    if persistent {
        body.extend([
            format!("mov.u32 %r_idesc_qk, {idesc_qk};"),
            format!("mov.u32 %r_idesc_pv, {idesc_pv};"),
            "setp.ne.u32 %p_acc_zero, %r_tid, %r_tid;".into(),
            "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
            "mov.u32 %r_qs, 0;".into(),
            "mov.u32 %r_q_phase, 0;".into(),
            "mov.u32 %r_o_empty_phase, 0;".into(),
            "setp.ne.u32 %p_has_o, %r_tid, %r_tid;".into(),
            "mov.u32 %r_qk_stage, 0;".into(),
            "mov.u32 %r_qk_phase, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_v_phase, 0;".into(),
            "mov.u32 %r_b, 0;".into(),
            "mov.u32 %r_round, 0;".into(),
        ]);
        surface::emit_persistent_batch_prefetch_init(&mut body, spec, false);
        body.push("L_MMA_BATCH:".into());
        emit_persistent_item_bounds(&mut body, "L_MMA_BATCH_EXIT", "L_MMA_BATCH_EMPTY", false);
        body.extend([
            "mad.lo.u32 %r_bar, %r_qs, 8, %r_smem32;".into(),
            format!("mad.lo.u32 %r_q_addr, %r_qs, {q_bytes}, %r_smem32;"),
            format!("add.u32 %r_q_addr, %r_q_addr, {q_off};"),
        ]);
        wait(&mut body, "%r_bar", "%r_q_phase", "MMA_Q", true);
        body.extend([
            "setp.ne.u32 %p_pv_acc, %r_tid, %r_tid;".into(),
            "setp.ne.u32 %p_q_sent, %r_tid, %r_tid;".into(),
            "mov.u32 %r_qk_kv, %r_kv;".into(),
            "mov.u32 %r_qk_b, %r_b;".into(),
        ]);
        for b in 0..lookahead.min(tiles) {
            body.extend([
                "setp.lt.u32 %p_more, %r_qk_kv, %r_kv_end;".into(),
                format!("@!%p_more bra L_MMA_FIRST_{b};"),
            ]);
            await_qk_stage(&mut body, &format!("MMA_FIRST_{b}"));
            issue_qk_slot(&mut body, 0, "%r_qk_b", &format!("PF{b}"));
            advance_qk(&mut body);
            if lookahead == 2 {
                body.push("xor.b32 %r_qk_b, %r_qk_b, 1;".into());
            }
            body.push(format!("L_MMA_FIRST_{b}:"));
        }
        if tiles <= lookahead {
            // Every tile of this item was scored above; release `Q[%r_qs]` before `L_MMA_LOOP` so `Q[next]` never waits on `P` or `V`.
            body.extend([
                "mad.lo.u32 %r_bar, %r_qs, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
            ]);
            commit(&mut body, "%r_bar");
        } else {
            body.extend([
                "setp.ge.u32 %p_q_done, %r_qk_kv, %r_kv_end;".into(),
                "@!%p_q_done bra L_MMA_Q_FIRST_KEPT;".into(),
                "mad.lo.u32 %r_bar, %r_qs, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
            ]);
            commit(&mut body, "%r_bar");
            body.extend([
                "setp.eq.u32 %p_q_sent, %r_tid, %r_tid;".into(),
                "L_MMA_Q_FIRST_KEPT:".into(),
            ]);
        }
        body.extend([
            "L_MMA_LOOP:".into(),
            "setp.ge.u32 %p_kv_end, %r_kv, %r_kv_end;".into(),
            "@%p_kv_end bra L_MMA_BATCH_NEXT;".into(),
        ]);
    } else {
        if pair && !prologue {
            // Matching `L_LOAD`: skip waiting on `q_bar` when 0 KV tiles are walked.
            body.extend([
                "setp.ge.u32 %p_kv_end, %r_kv, %r_kv_end;".into(),
                format!("@%p_kv_end bra {role_exit};"),
            ]);
        }
        body.push("mov.u32 %r_bar, %r_smem32;".into());
        wait(&mut body, "%r_bar", "0", "MMA_Q", true);
        if prologue {
            // The queries are here in both CTAs of a pair: each one's softmax takes its prologue, then the products start.
            if pair {
                body.extend([
                    format!("add.u32 %r_bar, %r_smem32, {q_landed_off};"),
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                    "cvt.u64.u32 %rd_peer_bar, %r_bar;".into(),
                    "mapa.shared::cluster.u64 %rd_peer_bar, %rd_peer_bar, 1;".into(),
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_peer_bar];".into(),
                ]);
            }
            body.push(format!("add.u32 %r_bar, %r_smem32, {q_ready_off};"));
            wait(&mut body, "%r_bar", "0", "MMA_QP", true);
            if pair {
                body.push("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into());
            }
        }
        body.extend([
            format!("mov.u32 %r_idesc_qk, {idesc_qk};"),
            format!("mov.u32 %r_idesc_pv, {idesc_pv};"),
            "setp.ne.u32 %p_acc_zero, %r_tid, %r_tid;".into(),
            "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
            // The first product of values adds to the carried sum the softmax stored, or starts the output.
            format!("setp.{}.u32 %p_pv_acc, %r_tid, %r_tid;", if surface::starts_with_values(spec) { "eq" } else { "ne" }),
            "mov.u32 %r_qk_kv, %r_kv;".into(),
            "mov.u32 %r_qk_stage, 0;".into(),
            "mov.u32 %r_qk_phase, 0;".into(),
        ]);
        // The first `lookahead` tiles' scores, each into its own slot.
        if skip_bits {
            body.extend([
                "mov.u32 %r_inflight, 0;".into(),
                "setp.eq.u32 %p_more, %r_tid, %r_tid;".into(),
            ]);
            for b in 0..lookahead {
                body.extend([
                    format!("@!%p_more bra L_MMA_FIRST_{b};"),
                    format!("mov.u32 %r_b, {b};"),
                ]);
                await_qk_stage(&mut body, &format!("MMA_FIRST_{b}"));
                body.extend([
                    "shl.b32 %r_bt_t, %r_qk_stage, 2;".into(),
                    "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                    format!("ld.shared.u32 %r_bt_kv, [%r_bt_t + {stage_kv_off}];"),
                    "setp.eq.u32 %p_bt_end, %r_bt_kv, 0xFFFFFFFF;".into(),
                ]);
                for g in 0..consumers {
                    body.push(format!(
                        "st.shared.u32 [%r_smem32 + {}], %r_bt_kv;",
                        s_kv_off + 4 * (g * lookahead + b)
                    ));
                }
                body.push(format!("@!%p_bt_end bra L_MMA_FIRST_GO_{b};"));
                body.push("setp.ne.u32 %p_more, %r_tid, %r_tid;".into());
                for g in 0..consumers {
                    let sbar = s_full_off + 8 * (g * lookahead + b);
                    body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {sbar}];"));
                    body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {sbar}];"));
                }
                body.extend([
                    format!("bra L_MMA_FIRST_{b};"),
                    format!("L_MMA_FIRST_GO_{b}:"),
                ]);
                for g in 0..consumers {
                    let sbar = s_full_off + 8 * (g * lookahead + b);
                    body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {sbar}];"));
                    issue_qk(&mut body, g, &format!("SF{b}_{g}"));
                }
                body.push("add.u32 %r_inflight, %r_inflight, 1;".into());
                advance_qk(&mut body);
                body.push(format!("L_MMA_FIRST_{b}:"));
            }
        } else {
            for b in 0..lookahead {
                body.extend([
                    "setp.lt.u32 %p_more, %r_qk_kv, %r_kv_end;".into(),
                    format!("@!%p_more bra L_MMA_FIRST_{b};"),
                    format!("mov.u32 %r_b, {b};"),
                ]);
                await_qk_stage(&mut body, &format!("MMA_FIRST_{b}"));
                for g in 0..consumers {
                    issue_qk(&mut body, g, &format!("DF{b}_{g}"));
                }
                advance_qk(&mut body);
                body.push(format!("L_MMA_FIRST_{b}:"));
            }
        }
        body.extend([
            "mov.u32 %r_b, 0;".into(),
            "mov.u32 %r_round, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
        ]);
        if split_kv_3k2v {
            body.push("mov.u32 %r_v_phase, 0;".into());
        }
        body.push("L_MMA_LOOP:".into());
        if skip_bits {
            body.extend([
                "setp.eq.u32 %p_kv_end, %r_inflight, 0;".into(),
                format!("@%p_kv_end bra {role_exit};"),
                "sub.u32 %r_inflight, %r_inflight, 1;".into(),
                "setp.ne.u32 %p_just_ended, %r_tid, %r_tid;".into(),
            ]);
        } else {
            body.extend([
                "setp.ge.u32 %p_kv_end, %r_kv, %r_kv_end;".into(),
                format!("@%p_kv_end bra {role_exit};"),
            ]);
        }
    }
    // The MMA warp walks on the walk's coordinate: a first walk's tile takes no product of values.
    if rounds {
        body.push("setp.lt.u32 %p_peak, %r_kv, %r_kv_wrap;".into());
    }
    if split_kv_ring {
        body.extend([
            format!("mad.lo.u32 %r_v_addr, %r_stage, {v_stride}, %r_smem32;"),
            format!("add.u32 %r_v_addr, %r_v_addr, {v_base};"),
        ]);
    } else {
        body.extend([
            format!("mad.lo.u32 %r_v_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
            format!("add.u32 %r_v_addr, %r_v_addr, {kv_base};"),
            values_at(spec, "%r_v_addr", "%r_v_addr", k_tile_bytes),
        ]);
    }
    if !skip_bits {
        body.push("setp.lt.u32 %p_more, %r_qk_kv, %r_kv_end;".into());
    }
    // The scores of tile `t + lookahead` into the slot of tile `t`, right behind the product that read its `P`. Waiting for
    // that tile's keys before releasing tile `t`'s stage, as a second warpgroup's scores issued between their `P · V`
    // would, leaves `stages - lookahead` loads on their way, so that order takes two stages beyond the lookahead (and
    // with fewer the stage could even be tile `t`'s own). Otherwise every warpgroup's `P · V` of tile `t` comes first.
    let interleaved = consumers == 1 || k_stages >= lookahead + 2;
    let score_ahead = |body: &mut Vec<String>, g: u32| {
        if skip_bits {
            if g == 0 {
                body.push("@!%p_more bra L_MMA_NEXT_0;".into());
                await_qk_stage(body, "MMA_NEXT");
                body.extend([
                    "shl.b32 %r_bt_t, %r_qk_stage, 2;".into(),
                    "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                    format!("ld.shared.u32 %r_bt_kv, [%r_bt_t + {stage_kv_off}];"),
                    "shl.b32 %r_bt_t, %r_b, 2;".into(),
                    "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                    format!("st.shared.u32 [%r_bt_t + {s_kv_off}], %r_bt_kv;"),
                    "setp.eq.u32 %p_bt_end, %r_bt_kv, 0xFFFFFFFF;".into(),
                    "@!%p_bt_end bra L_MMA_ISSUE_0;".into(),
                    "setp.ne.u32 %p_more, %r_tid, %r_tid;".into(),
                    "setp.eq.u32 %p_just_ended, %r_tid, %r_tid;".into(),
                    "mad.lo.u32 %r_bar, %r_b, 8, %r_smem32;".into(),
                    format!("add.u32 %r_bar, %r_bar, {s_full_off};"),
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                    "bra L_MMA_NEXT_0;".into(),
                    "L_MMA_ISSUE_0:".into(),
                    "mad.lo.u32 %r_bar, %r_b, 8, %r_smem32;".into(),
                    format!("add.u32 %r_bar, %r_bar, {s_full_off};"),
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                ]);
                issue_qk(body, 0, "SN0");
                body.push("L_MMA_NEXT_0:".into());
            } else {
                body.extend([
                    format!("@%p_just_ended bra L_MMA_END_{g};"),
                    format!("@!%p_more bra L_MMA_NEXT_{g};"),
                    "shl.b32 %r_bt_t, %r_b, 2;".into(),
                    "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                    format!(
                        "st.shared.u32 [%r_bt_t + {}], %r_bt_kv;",
                        s_kv_off + 4 * g * lookahead
                    ),
                    "mad.lo.u32 %r_bar, %r_b, 8, %r_smem32;".into(),
                    format!("add.u32 %r_bar, %r_bar, {};", s_full_off + 8 * g * lookahead),
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                ]);
                issue_qk(body, g, &format!("SN{g}"));
                body.extend([
                    format!("bra L_MMA_NEXT_{g};"),
                    format!("L_MMA_END_{g}:"),
                    "shl.b32 %r_bt_t, %r_b, 2;".into(),
                    "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                    format!(
                        "st.shared.u32 [%r_bt_t + {}], 0xFFFFFFFF;",
                        s_kv_off + 4 * g * lookahead
                    ),
                    "mad.lo.u32 %r_bar, %r_b, 8, %r_smem32;".into(),
                    format!("add.u32 %r_bar, %r_bar, {};", s_full_off + 8 * g * lookahead),
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                    format!("L_MMA_NEXT_{g}:"),
                ]);
            }
        } else {
            body.push(format!("@!%p_more bra L_MMA_NEXT_{g};"));
            if g == 0 {
                await_qk_stage(body, "MMA_NEXT");
            }
            issue_qk(body, g, &format!("DN{g}"));
            body.push(format!("L_MMA_NEXT_{g}:"));
        }
    };
    for g in 0..consumers {
        let first_p_off = if split_p_pub { p_half0_off } else { p_full_off };
        // `P · V` of warpgroup `g`: on `split_p_pub`, wait `p_half0` first so steps `0..pv_steps/2`
        // overlap directly with Softmax computing Half 1 (`cols 64..128`)!
        body.extend([
            "mad.lo.u32 %r_bar, %r_b, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {};", first_p_off + 8 * g * lookahead),
        ]);
        wait(&mut body, "%r_bar", "%r_round", &format!("MMA_P{g}"), true);
        if pair {
            body.push("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into());
        }
        // What the softmax did with the slot comes before the products that follow, a first walk's scores too.
        body.push("tcgen05.fence::after_thread_sync;".into());
        if split_kv_ring && g == 0 {
            // Wait once per tile for dedicated `V` TMA load (`v_full[%r_stage]`, cluster-scoped on pairs) before `PV`.
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {v_full_off};"),
            ]);
            wait(&mut body, "%r_bar", "%r_v_phase", "MMA_V", true);
        }
        if persistent {
            // Wait for the previous persistent batch item's softmax TMEM `O` read before overwriting `O` on tile 0.
            body.extend([
                "@%p_pv_acc bra L_MMA_O_READY;".into(),
                "@!%p_has_o bra L_MMA_O_FIRST;".into(),
                format!("add.u32 %r_bar, %r_smem32, {o_empty_off};"),
            ]);
            wait(&mut body, "%r_bar", "%r_o_empty_phase", "MMA_O_EMPTY", false);
            body.extend([
                "tcgen05.fence::after_thread_sync;".into(),
                "xor.b32 %r_o_empty_phase, %r_o_empty_phase, 1;".into(),
                "L_MMA_O_FIRST:".into(),
                "setp.eq.u32 %p_has_o, %r_tid, %r_tid;".into(),
                "L_MMA_O_READY:".into(),
            ]);
        }
        if g + 1 == consumers
            && v_refills
            && !persistent
            && !split_p_pub
            && ((skip_bits && !split_kv_ring) || (split_kv_ring && fwd_sparse_meta))
        {
            // Release generic `p_full`-ordered metadata / `stage_kv` reads ahead of `PV` `tcgen05.commit` (`UTCBAR`).
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {};", if split_kv_ring { v_empty_off } else { kv_empty_off }),
                "@%p_more mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            ]);
        }
        if rounds {
            body.push(format!("@%p_peak bra L_MMA_VALUED_{g};"));
        }
        body.extend([
            format!("mad.lo.u32 %r_mma_col, %r_b, {}, %r_tmem;", spec.block_kv),
            format!("add.u32 %r_mma_col, %r_mma_col, {};", g * span),
            format!("add.u32 %r_mma_out, %r_tmem, {};", g * span + o_col),
        ]);
        let v_desc_expr = format!("{v_desc_hi}");
        let pv_mid = pv_steps / 2;
        let emit_pv_steps = |body: &mut Vec<String>, range: std::ops::Range<u32>| {
            let mut prev_v = None;
            for step in range {
                let acc = if step == 0 { "%p_pv_acc" } else { "%p_acc_one" };
                let v_step_off = step * tc_k * v_atom_bytes;
                body.push(format!("add.u32 %r_mma_a, %r_mma_col, {};", step * p_step_cols));
                emit_smem_desc_step(body, ("%rd_desc_v", &v_desc_expr), ("%r_v_addr", v_step_off, prev_v), ("%r_step_b", "%rd_tmp"));
                prev_v = Some(v_step_off);
                crate::codegen::cute::emit_tcgen05_mma(
                    body,
                    pv_tiled,
                    crate::codegen::cute::Tcgen05Operands {
                        pred: None,
                        d_tmem: "%r_mma_out",
                        a: crate::codegen::cute::Tcgen05A::TmemAddr("%r_mma_a"),
                        b_desc: "%rd_desc_v",
                        idesc_reg: "%r_idesc_pv",
                        acc_pred: acc,
                        scale_tmem: None,
                        kind: tc_kind,
                        collector: None,
                    },
                );
            }
        };
        if split_p_pub {
            emit_pv_steps(&mut body, 0..pv_mid);
            body.extend([
                "mad.lo.u32 %r_bar, %r_b, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {};", p_full_off + 8 * g * lookahead),
            ]);
            wait(&mut body, "%r_bar", "%r_round", &format!("MMA_P1_{g}"), true);
            if pair {
                body.push("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into());
            }
            body.push("tcgen05.fence::after_thread_sync;".into());
            if g + 1 == consumers && v_refills && !persistent && skip_bits && !split_kv_ring {
                body.extend([
                    "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                    format!("add.u32 %r_bar, %r_bar, {kv_empty_off};"),
                    "@%p_more mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                ]);
            }
            emit_pv_steps(&mut body, pv_mid..pv_steps);
        } else {
            emit_pv_steps(&mut body, 0..pv_steps);
        }
        body.extend([
            "mad.lo.u32 %r_bar, %r_oslot, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {};", o_full_off + 16 * g),
        ]);
        commit(&mut body, "%r_bar");
        if rounds {
            body.push(format!("L_MMA_VALUED_{g}:"));
        }
        if g + 1 == consumers && v_refills {
            // Every product that reads this stage is issued: it is free once they finish. Only a stage that loads again
            // is released, so no arrival comes after the CTA is done (persistent decode drains the final ring at exit).
            if !persistent {
                if skip_bits {
                    body.push("@!%p_more bra L_MMA_STAGE_KEPT;".into());
                } else {
                    body.extend([
                        format!("add.u32 %r_kv_tok, %r_kv, {};", v_stages * spec.block_kv),
                        "setp.lt.u32 %p_refill, %r_kv_tok, %r_kv_end;".into(),
                        "@!%p_refill bra L_MMA_STAGE_KEPT;".into(),
                    ]);
                }
            }
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {};", if split_kv_ring { v_empty_off } else { kv_empty_off }),
            ]);
            commit(&mut body, "%r_bar");
            body.push("L_MMA_STAGE_KEPT:".into());
        }
        if interleaved && scores_ahead {
            score_ahead(&mut body, g);
        }
    }
    if !interleaved && scores_ahead {
        for g in 0..consumers {
            score_ahead(&mut body, g);
        }
    }
    body.push("@!%p_more bra L_MMA_SAME;".into());
    if skip_bits {
        body.push("add.u32 %r_inflight, %r_inflight, 1;".into());
    }
    advance_qk(&mut body);
    body.push("L_MMA_SAME:".into());
    if persistent && tiles > lookahead {
        // Release `Q[%r_qs]` SMEM immediately once the final `QK` of this batch item has been issued.
        body.extend([
            "setp.ge.u32 %p_q_done, %r_qk_kv, %r_kv_end;".into(),
            "@!%p_q_done bra L_MMA_Q_KEPT;".into(),
            "@%p_q_sent bra L_MMA_Q_KEPT;".into(),
            "mad.lo.u32 %r_bar, %r_qs, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
        ]);
        commit(&mut body, "%r_bar");
        body.extend([
            "setp.eq.u32 %p_q_sent, %r_tid, %r_tid;".into(),
            "L_MMA_Q_KEPT:".into(),
        ]);
    }
    body.extend([
        format!("add.u32 %r_kv, %r_kv, {};", spec.block_kv),
        "add.u32 %r_stage, %r_stage, 1;".into(),
        format!("setp.eq.u32 %p_wrap, %r_stage, {v_stages};"),
        "@%p_wrap mov.u32 %r_stage, 0;".into(),
    ]);
    if split_kv_ring {
        body.push("@%p_wrap xor.b32 %r_v_phase, %r_v_phase, 1;".into());
    }
    body.push(format!(
        "{}xor.b32 %r_oslot, %r_oslot, 1;",
        if rounds { "@!%p_peak " } else { "" }
    ));
    body.push(format!(
        "{}setp.eq.u32 %p_pv_acc, %r_tid, %r_tid;",
        if rounds { "@!%p_peak " } else { "" }
    ));
    if lookahead == 2 {
        body.extend([
            "xor.b32 %r_b, %r_b, 1;".into(),
            "setp.eq.u32 %p_wrap, %r_b, 0;".into(),
            "@%p_wrap xor.b32 %r_round, %r_round, 1;".into(),
        ]);
    } else {
        body.push("xor.b32 %r_round, %r_round, 1;".into());
    }
    body.push("bra L_MMA_LOOP;".into());
    if persistent {
        body.extend([
            "L_MMA_BATCH_NEXT:".into(),
            "xor.b32 %r_qs, %r_qs, 1;".into(),
            "setp.eq.u32 %p_wrap, %r_qs, 0;".into(),
            "@%p_wrap xor.b32 %r_q_phase, %r_q_phase, 1;".into(),
            "L_MMA_BATCH_EMPTY:".into(),
            "add.u32 %r_batch, %r_batch, %r_batch_stride;".into(),
            "bra L_MMA_BATCH;".into(),
            "L_MMA_BATCH_EXIT:".into(),
            format!("@!%p_has_o bra {role_exit};"),
            format!("add.u32 %r_bar, %r_smem32, {o_empty_off};"),
        ]);
        wait(&mut body, "%r_bar", "%r_o_empty_phase", "MMA_O_EXIT", false);
        body.push(format!("bra {role_exit};"));
    }

    // ============================================================================================
    // Load warp: lane 0 loads the queries once and refills each stage once its products are done.
    // Persistent Blackwell decode dedicates warp 4 (2-stage Q), warp 5 (stages-stage K), and
    // warp 6 ((stages-1)-stage V) concurrently with zero cross-tensor head-of-line blocking.
    // Materialize each TMA tensor-map descriptor inside the role/issue that uses it so unused
    // descriptors never occupy SM100 uniform registers across ring waits.
    // ============================================================================================
    body.push("L_LOAD:".into());
    if gathers {
        emit_key_sources(&mut body, spec);
    }
    if persistent {
        let emit_drain = |body: &mut Vec<String>, ring_stages: u32, empty_off: u32, tag: &str| {
            body.extend([
                format!("setp.lt.u32 %p_first_round, %r_loads, {ring_stages};"),
                "@%p_first_round mov.u32 %r_stage, 0;".into(),
                "@%p_first_round mov.u32 %r_phase, 1;".into(),
                format!("min.u32 %r_drain, %r_loads, {ring_stages};"),
                format!("L_LD_{tag}_DRAIN:"),
                "setp.eq.u32 %p_done, %r_drain, 0;".into(),
                format!("@%p_done bra {role_exit};"),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {empty_off};"),
                "xor.b32 %r_parity, %r_phase, 1;".into(),
            ]);
            wait(body, "%r_bar", "%r_parity", &format!("LD_{tag}_DR"), false);
            body.push("sub.u32 %r_drain, %r_drain, 1;".into());
            emit_ring_advance(body, ring_stages, &format!("LD_{tag}_DR"));
            body.push(format!("bra L_LD_{tag}_DRAIN;"));
        };
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            "elect.sync _|%p_role, 0xffffffff;".into(),
            format!("@!%p_role bra {role_exit};"),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_phase, 0;".into(),
            "mov.u32 %r_loads, 0;".into(),
            format!("setp.eq.u32 %p_role, %r_warp, {load_warp};"),
            "@%p_role bra L_LOAD_Q_START;".into(),
            format!("setp.eq.u32 %p_role, %r_warp, {};", load_warp + 1),
            "@%p_role bra L_LOAD_K_START;".into(),
        ]);
        let emit_kv_lane = |body: &mut Vec<String>,
                            tag: &str,
                            ring_stages: u32,
                            (full_off, empty_off): (u32, u32),
                            (base_off, stride, tx_bytes): (u32, u32, u32),
                            (addr_reg, tmap_reg, tmap_sym): (&str, &str, &str),
                            (cols, swz): (u32, SwizzleMode),
                            rows_pair: (u32, u32)| {
            debug_assert_eq!(rows_pair.1, spec.block_kv);
            body.extend([
                format!("L_LOAD_{tag}_START:"),
                format!("mov.u64 {tmap_reg}, {tmap_sym};"),
                format!("cvta.param.u64 {tmap_reg}, {tmap_reg};"),
            ]);
            surface::emit_persistent_batch_prefetch_init(body, spec, true);
            body.push(format!("L_LOAD_{tag}_BATCH:"));
            emit_persistent_item_bounds(body, &format!("L_LOAD_{tag}_EXIT"), &format!("L_LOAD_{tag}_NEXT"), true);
            body.push("mov.u32 %r_load_kv, %r_kv;".into());
            emit_key_tile_prefetch_init(body, page_prefetch);
            body.extend([
                format!("L_LOAD_{tag}_LOOP:"),
                "setp.ge.u32 %p_kv_end, %r_load_kv, %r_kv_end;".into(),
                format!("@%p_kv_end bra L_LOAD_{tag}_NEXT;"),
            ]);
            emit_key_tile_prefetch(body, spec, "%r_load_kv", page_prefetch);
            body.extend([
                format!("setp.lt.u32 %p_first_round, %r_loads, {ring_stages};"),
                format!("@%p_first_round bra L_LOAD_{tag}_ISSUE;"),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {empty_off};"),
                "xor.b32 %r_parity, %r_phase, 1;".into(),
            ]);
            wait(body, "%r_bar", "%r_parity", &format!("LD_{tag}_EMPTY"), false);
            body.extend([
                format!("L_LOAD_{tag}_ISSUE:"),
                format!("mad.lo.u32 {addr_reg}, %r_stage, {stride}, %r_smem32;"),
                format!("add.u32 {addr_reg}, {addr_reg}, {base_off};"),
                "mad.lo.u32 %r_load_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_load_bar, %r_load_bar, {full_off};"),
                format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_load_bar], {tx_bytes};"),
            ]);
            emit_key_tile_with_mode(
                body,
                spec,
                (addr_reg, tmap_reg, "%r_load_bar"),
                (cols, swz),
                rows_pair,
                "%r_load_kv",
                None,
                false,
                page_prefetch,
                tag,
            );
            body.extend([
                format!("add.u32 %r_load_kv, %r_load_kv, {};", spec.block_kv),
                "add.u32 %r_loads, %r_loads, 1;".into(),
            ]);
            emit_ring_advance(body, ring_stages, &format!("LD_{tag}"));
            body.extend([
                format!("bra L_LOAD_{tag}_LOOP;"),
                format!("L_LOAD_{tag}_NEXT:"),
                "add.u32 %r_batch, %r_batch, %r_batch_stride;".into(),
                format!("bra L_LOAD_{tag}_BATCH;"),
                format!("L_LOAD_{tag}_EXIT:"),
            ]);
            emit_drain(body, ring_stages, empty_off, tag);
        };
        // Warp 6: dedicated `(stages - 1)`-stage `V` TMA loader.
        emit_kv_lane(
            &mut body,
            "V",
            v_stages,
            (v_full_off, v_empty_off),
            (v_base, v_stride, v_tile_bytes),
            ("%r_load_v", "%rd_tmap_v", "tmap_v"),
            (local_dv, v_swz),
            (pv_k, spec.block_kv),
        );
        // Warp 5: dedicated `stages`-stage `K` TMA loader.
        emit_kv_lane(
            &mut body,
            "K",
            spec.stages,
            (kv_full_off, kv_empty_off),
            (kv_base, k_stride, k_tile_bytes),
            ("%r_load_k", "%rd_tmap_k", "tmap_k"),
            (spec.head_cols(), spec.swizzle),
            (local_kv, local_kv),
        );

        // Warp 4: dedicated 2-stage `Q` TMA loader.
        body.extend([
            "L_LOAD_Q_START:".into(),
            "mov.u64 %rd_tmap_q, tmap_q;".into(),
            "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
        ]);
        surface::emit_persistent_batch_prefetch_init(&mut body, spec, false);
        body.push("L_LOAD_Q_BATCH:".into());
        emit_persistent_item_bounds(&mut body, "L_LOAD_Q_EXIT", "L_LOAD_Q_NEXT", false);
        body.extend([
            format!("setp.lt.u32 %p_first_round, %r_loads, {q_stages};"),
            "@%p_first_round bra L_LOAD_Q_ISSUE;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
            "xor.b32 %r_parity, %r_phase, 1;".into(),
        ]);
        wait(&mut body, "%r_bar", "%r_parity", "LD_Q_EMPTY", false);
        body.extend([
            "L_LOAD_Q_ISSUE:".into(),
            format!("mad.lo.u32 %r_q_addr, %r_stage, {q_bytes}, %r_smem32;"),
            format!("add.u32 %r_q_addr, %r_q_addr, {q_off};"),
            "mad.lo.u32 %r_load_bar, %r_stage, 8, %r_smem32;".into(),
            format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_load_bar], {q_tx_bytes};"),
        ]);
        emit_query_tile(&mut body, spec, "%r_q_addr", "%r_q_cta_base", "%r_load_bar", local_q);
        body.push("add.u32 %r_loads, %r_loads, 1;".into());
        emit_ring_advance(&mut body, q_stages, "LD_Q");
        body.extend([
            "L_LOAD_Q_NEXT:".into(),
            "add.u32 %r_batch, %r_batch, %r_batch_stride;".into(),
            "bra L_LOAD_Q_BATCH;".into(),
            "L_LOAD_Q_EXIT:".into(),
        ]);
        emit_drain(&mut body, q_stages, q_empty_off, "Q");
    } else {
    body.push(format!("add.u32 %r_q_addr, %r_smem32, {q_off};"));
    let load_walk = if rounds { "%r_walk" } else { "%r_load_kv" };
    if !gathers && !skip_bits {
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            "elect.sync _|%p_role, 0xffffffff;".into(),
            format!("@!%p_role bra {role_exit};"),
        ]);
        if pair && !prologue {
            body.extend([
                "setp.ge.u32 %p_kv_end, %r_kv, %r_kv_end;".into(),
                format!("@%p_kv_end bra {role_exit};"),
            ]);
        }
        body.extend([
            "mov.u32 %r_load_bar, %r_smem32;".into(),
            "mov.u64 %rd_tmap_q, tmap_q;".into(),
            "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
        ]);
        emit_tma_expect_tx(&mut body, "%r_load_bar", q_tx_bytes, pair);
        emit_query_tile_copy(&mut body, spec, "%r_q_addr", "%r_q_cta_base", "%r_load_bar", local_q, pair);
    } else {
        emit_elected_tma_issue(&mut body, "%p_role", "L_LOAD_Q_DONE", true, |body| {
            body.extend([
                "mov.u32 %r_load_bar, %r_smem32;".into(),
                "mov.u64 %rd_tmap_q, tmap_q;".into(),
                "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
            ]);
            emit_tma_expect_tx(body, "%r_load_bar", q_tx_bytes, pair);
            emit_query_tile_copy(body, spec, "%r_q_addr", "%r_q_cta_base", "%r_load_bar", local_q, pair);
        });
    }
    // The loader walks on the walk's coordinate `load_walk`, its tile's keys at `%r_load_kv`.
    body.extend([
        format!("mov.u32 {load_walk}, %r_kv;"),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_phase, 0;".into(),
        "mov.u32 %r_loads, 0;".into(),
    ]);
    emit_key_tile_prefetch_init(&mut body, page_prefetch);
    if split_kv_3k2v {
        body.extend(["mov.u32 %r_v_stage, 0;".into(), "mov.u32 %r_v_phase, 0;".into()]);
    }
    if codes.is_some() {
        // No stage of codes waits for its conversion yet.
        body.push("setp.ne.u32 %p_cc_pending, %r_lane, %r_lane;".into());
    }
    let v_cols = if pair { Some(("%r_v_col_base", "%r_v_col_cur")) } else { values_columns(spec) };
    let emit_v_tma = |body: &mut Vec<String>, v_addr: &str, v_bar: &str| {
        body.extend([
            "mov.u64 %rd_tmap_v, tmap_v;".into(),
            "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
        ]);
        if spec.surface.cache.is_some() {
            emit_key_tile_with_mode(
                body,
                spec,
                (v_addr, "%rd_tmap_v", v_bar),
                (local_dv, v_swz),
                (pv_k, spec.block_kv),
                "%r_load_kv",
                v_cols,
                pair,
                page_prefetch,
                "V",
            );
        } else {
            let v_box = if spec.surface.values_in_key { local_kv } else { spec.block_kv };
            emit_tma_tile_atoms_rolled(
                body,
                (spec.dtype, v_swz),
                (local_dv, pv_k, spec.block_kv, v_box),
                (v_addr, "%rd_tmap_v"),
                v_cols,
                surface::tile_rows(spec, "%r_load_kv", "%r_bid_kv", "%r_kv_head"),
                if pair { TmaCopy::PairedLoad(v_bar) } else { TmaCopy::Load(v_bar) },
            );
        }
    };
    let emit_k_tma = |body: &mut Vec<String>| {
        body.extend([
            "mov.u64 %rd_tmap_k, tmap_k;".into(),
            "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        ]);
        emit_key_tile_with_mode(
            body,
            spec,
            ("%r_load_k", "%rd_tmap_k", "%r_load_bar"),
            (spec.head_cols(), spec.swizzle),
            (local_kv, local_kv),
            "%r_k_kv_row",
            None,
            pair,
            page_prefetch,
            "K",
        );
    };
    body.extend([
        "L_LOAD_LOOP:".into(),
        format!("setp.ge.u32 %p_kv_end, {load_walk}, %r_kv_end;"),
        format!(
            "@%p_kv_end bra {};",
            if codes.is_some() {
                "L_LOAD_DRAIN"
            } else if skip_bits {
                "L_LOAD_SENTINEL"
            } else {
                role_exit
            }
        ),
    ]);
    if skip_bits {
        emit_fwd_check_kv_tile_bits(
            &mut body,
            spec,
            "%r_q_cta_base",
            "%r_load_kv",
            spec.tile_tokens(),
            "%p_bt_any",
            fwd_sparse_meta,
        );
        body.push("@!%p_bt_any bra L_LOAD_SKIP;".into());
    }
    if split_kv_3k2v {
        // Split 3xK + 2xV ring (`128x64 D=256` 1-CTA, `256x128 D=256` pair, `256x128 D=128` 2-WG 1-CTA):
        // issue `K` first (unblocking `QK` lookahead), then wait `v_empty` (publishing `v_bits`/`v_kids`/`v_uni` +
        // `meta_full` when `fwd_sparse_meta`) and issue `V`.
        if skip_bits {
            body.push("@!%p_w0 bra L_LOAD_K_DONE;".into());
        }
        emit_key_tile_prefetch(&mut body, spec, "%r_load_kv", page_prefetch);
        if refills {
            body.extend([
                format!("setp.lt.u32 %p_first_round, %r_loads, {k_stages};"),
                "@%p_first_round bra L_LOAD_K_ISSUE;".into(),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {kv_empty_off};"),
                "xor.b32 %r_parity, %r_phase, 1;".into(),
            ]);
            wait(&mut body, "%r_bar", "%r_parity", "LOAD_K_EMPTY", true);
            body.push("L_LOAD_K_ISSUE:".into());
        }
        if skip_bits {
            body.extend([
                "shl.b32 %r_bt_t, %r_stage, 2;".into(),
                "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                format!("st.shared.u32 [%r_bt_t + {stage_kv_off}], %r_load_kv;"),
            ]);
        }
        body.extend([
            format!("mad.lo.u32 %r_load_k, %r_stage, {k_stride}, %r_smem32;"),
            format!("add.u32 %r_load_k, %r_load_k, {kv_base};"),
            "mad.lo.u32 %r_load_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_load_bar, %r_load_bar, {kv_full_off};"),
            "add.u32 %r_k_kv_row, %r_load_kv, %r_k_cta_off;".into(),
        ]);
        emit_tma_expect_tx(&mut body, "%r_load_bar", k_tile_bytes, pair);
        emit_k_tma(&mut body);
        if skip_bits && fwd_sparse_meta {
            body.push("L_LOAD_K_DONE:".into());
        }
        if v_refills {
            body.extend([
                format!("setp.lt.u32 %p_first_round, %r_loads, {v_stages};"),
                "@%p_first_round bra L_LOAD_V_ISSUE;".into(),
                "mad.lo.u32 %r_bar, %r_v_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {v_empty_off};"),
                "xor.b32 %r_parity, %r_v_phase, 1;".into(),
            ]);
            wait(&mut body, "%r_bar", "%r_parity", "LOAD_V_EMPTY", true);
            body.push("L_LOAD_V_ISSUE:".into());
        }
        if fwd_sparse_meta {
            emit_publish_fwd_sparse_meta(&mut body, spec, "%r_v_stage", "%r_load_kv", &smem_cfg);
            body.extend([
                "@!%p_w0 bra L_LOAD_V_DONE;".into(),
                "mad.lo.u32 %r_bar, %r_v_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {meta_full_off};"),
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            ]);
        }
        body.extend([
            format!("mad.lo.u32 %r_load_v, %r_v_stage, {v_stride}, %r_smem32;"),
            format!("add.u32 %r_load_v, %r_load_v, {v_base};"),
            "mad.lo.u32 %r_load_bar, %r_v_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_load_bar, %r_load_bar, {v_full_off};"),
        ]);
        emit_tma_expect_tx(&mut body, "%r_load_bar", v_tile_bytes, pair);
        emit_v_tma(&mut body, "%r_load_v", "%r_load_bar");
        if skip_bits {
            body.push(if fwd_sparse_meta { "L_LOAD_V_DONE:".into() } else { "L_LOAD_K_DONE:".into() });
            body.push("bar.warp.sync 0xffffffff;".into());
        }
        body.extend([
            "add.u32 %r_loads, %r_loads, 1;".into(),
            "xor.b32 %r_v_stage, %r_v_stage, 1;".into(),
            "setp.eq.u32 %p_wrap, %r_v_stage, 0;".into(),
            "@%p_wrap xor.b32 %r_v_phase, %r_v_phase, 1;".into(),
        ]);
        emit_ring_advance(&mut body, k_stages, "LOAD");
    } else {
    if skip_bits && !fwd_sparse_meta {
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            "elect.sync _|%p_role, 0xffffffff;".into(),
            "@!%p_role bra L_LOAD_AFTER_TMA;".into(),
        ]);
    }
    if rounds {
        surface::emit_walk_position(&mut body, "%r_walk", "%r_load_kv");
    }
    emit_key_tile_prefetch(&mut body, spec, "%r_load_kv", page_prefetch);
    // A stage is filled again once the products of the tile `stages` before have read it; a stage of codes lands in its
    // own area, and only its conversion into the tiles waits (`emit_code_stage_end`).
    if refills && codes.is_none() {
        body.extend([
            format!("setp.lt.u32 %p_first_round, %r_loads, {k_stages};"),
            "@%p_first_round bra L_LOAD_ISSUE;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {kv_empty_off};"),
            "xor.b32 %r_parity, %r_phase, 1;".into(),
        ]);
        wait(&mut body, "%r_bar", "%r_parity", "LOAD_EMPTY", true);
        // The products read the stage through the async proxy; the lanes' copies write it through the generic one.
        if gathers {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("L_LOAD_ISSUE:".into());
    }
    if fwd_sparse_meta {
        emit_publish_fwd_sparse_meta(&mut body, spec, "%r_stage", "%r_load_kv", &smem_cfg);
        body.extend([
            "elect.sync _|%p_role, 0xffffffff;".into(),
            "@!%p_role bra L_LOAD_AFTER_TMA;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {meta_full_off};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        ]);
    }
    body.extend([
        format!("mad.lo.u32 %r_load_k, %r_stage, {kv_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_load_k, %r_load_k, {kv_base};"),
        values_at(spec, "%r_load_v", "%r_load_k", k_tile_bytes),
        "mad.lo.u32 %r_load_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_load_bar, %r_load_bar, {kv_full_off};"),
        "add.u32 %r_k_kv_row, %r_load_kv, %r_k_cta_off;".into(),
    ]);
    // The first walk loads the keys alone.
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    let (k_row_bytes, v_row_bytes) = (elem * spec.head_dim, if spec.surface.values_in_key { elem * spec.head_dim } else { elem * spec.value_dim });
    let v_src = if spec.surface.values_in_key { "%rd_k" } else { "%rd_v" };
    let k_layout = cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, local_kv, true));
    let v_layout = cute_spec_layout(spec, (local_dv, v_swz, pv_k, true));
    if let Some(codes) = &codes {
        // This stage's codes as a group of copies, then the stage before's, landed, into its tiles: its products wait on
        // its barrier, at which every lane arrives once its part is in.
        // The lanes' reads of the area when they last took it into its tiles come before their copies into it now.
        body.push("bar.warp.sync 0xffffffff;".into());
        codes.emit_area(&mut body, "%r_cc_area", "%r_loads", "%r_smem32");
        codes::emit_code_gather(&mut body, spec, codes, "%r_cc_area", ("%r_k_kv_row", local_kv), ("%r_lane", 32), "LOAD");
        emit_code_pending(&mut body, spec, codes, (&k_layout, &v_layout), local_kv, "LOAD");
        body.extend([
            "mov.u32 %r_cc_pend_k, %r_load_k;".into(),
            "mov.u32 %r_cc_pend_v, %r_load_v;".into(),
            "mov.u32 %r_cc_pend_bar, %r_load_bar;".into(),
            format!("setp.ge.u32 %p_cc_pend_refill, %r_loads, {k_stages};"),
            "mad.lo.u32 %r_cc_pend_ebar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_cc_pend_ebar, %r_cc_pend_ebar, {kv_empty_off};"),
            "xor.b32 %r_cc_pend_epar, %r_phase, 1;".into(),
        ]);
    } else if gathers {
        emit_key_gather(
            &mut body,
            spec,
            ("%r_load_k", "%rd_k".into(), k_row_bytes),
            &k_layout,
            ("%r_k_kv_row", local_kv),
            ("%r_lane", 32),
            "LOAD_K",
        );
    } else {
        if skip_bits {
            body.extend([
                "shl.b32 %r_bt_t, %r_stage, 2;".into(),
                "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                format!("st.shared.u32 [%r_bt_t + {stage_kv_off}], %r_load_kv;"),
            ]);
        }
        if rounds {
            let scale = if pair { 2 } else { 1 };
            body.push(format!(
                "selp.u32 %r_peak_tx, {}, {}, %p_peak;",
                k_tile_bytes * scale,
                kv_tx_bytes * scale
            ));
            emit_tma_expect_tx_expr(&mut body, "%r_load_bar", "%r_peak_tx", pair);
        } else {
            emit_tma_expect_tx(&mut body, "%r_load_bar", kv_tx_bytes, pair);
        }
        emit_k_tma(&mut body);
    }
    if rounds {
        body.push("@%p_peak bra L_LOAD_VALUED;".into());
    }
    // The tile's keys load into `pv_k` rows of each atom, the padded rows staying zero; values in the keys come through
    // the keys' map, its boxes of `local_kv` rows.
    if codes.is_some() || shares {
    } else if gathers {
        let v_src = emit_values_source(&mut body, spec, v_src);
        emit_key_gather(
            &mut body,
            spec,
            ("%r_load_v", v_src, v_row_bytes),
            &v_layout,
            ("%r_load_kv", spec.block_kv),
            ("%r_lane", 32),
            "LOAD_V",
        );
    } else {
        emit_v_tma(&mut body, "%r_load_v", "%r_load_bar");
    }
    if rounds {
        body.push("L_LOAD_VALUED:".into());
    }
    if gathers && codes.is_none() {
        body.push("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_load_bar];".into());
    }
    if skip_bits {
        body.extend([
            "L_LOAD_AFTER_TMA:".into(),
            "bar.warp.sync 0xffffffff;".into(),
        ]);
    }
    body.push("add.u32 %r_loads, %r_loads, 1;".into());
    emit_ring_advance(&mut body, k_stages, "LOAD");
    } // end split/combined L_LOAD body
    if skip_bits {
        body.extend([
            "L_LOAD_SKIP:".into(),
            format!("add.u32 {load_walk}, {load_walk}, {};", spec.block_kv),
            "bra L_LOAD_LOOP;".into(),
            "L_LOAD_SENTINEL:".into(),
            format!("@!%p_w0 bra {role_exit};"),
        ]);
        if refills {
            body.extend([
                format!("setp.lt.u32 %p_first_round, %r_loads, {k_stages};"),
                "@%p_first_round bra L_LOAD_SENT_WR;".into(),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {kv_empty_off};"),
                "xor.b32 %r_parity, %r_phase, 1;".into(),
            ]);
            wait(&mut body, "%r_bar", "%r_parity", "LOAD_SENT_EMPTY", true);
            body.push("L_LOAD_SENT_WR:".into());
        }
        body.extend([
            "shl.b32 %r_bt_t, %r_stage, 2;".into(),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            format!("st.shared.u32 [%r_bt_t + {stage_kv_off}], 0xFFFFFFFF;"),
            "mad.lo.u32 %r_load_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_load_bar, %r_load_bar, {kv_full_off};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_load_bar];".into(),
            format!("bra {role_exit};"),
        ]);
    } else {
        body.extend([
            format!("add.u32 {load_walk}, {load_walk}, {};", spec.block_kv),
            "bra L_LOAD_LOOP;".into(),
        ]);
    }
    // The last stage of codes, once its copies land.
    if let Some(codes) = &codes {
        let k_layout = cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, local_kv, true));
        let v_layout = cute_spec_layout(spec, (local_dv, v_swz, pv_k, true));
        body.extend(["L_LOAD_DRAIN:".into(), format!("@!%p_cc_pending bra {role_exit};")]);
        crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
        emit_code_stage_end(&mut body, spec, codes, (&k_layout, &v_layout), local_kv, refills, "DRAIN");
        body.push(format!("bra {role_exit};"));
    }
    } // end non-persistent L_LOAD
    if registers.is_some() {
        body.push("L_ROLE_EXIT:".into());
        if pair {
            body.extend([
                "barrier.cluster.arrive.release.aligned;".into(),
                "barrier.cluster.wait.acquire.aligned;".into(),
            ]);
        }
        body.push("ret;".into());
    }

    // Shared double-buffered TMEM `O` rescale helper (`32` float regs when `step == 16`, or `64` regs when `step == 32`)
    // using packed `mul.rn.f32x2`.
    let emit_tmem_rescale = |body: &mut Vec<String>, use_x32: bool| {
        let (step, n_steps, bufs): (u32, u32, [(&str, u32); 2]) = if use_x32 {
            (32, o_chunks / 2, [("%f_s", 0), ("%f_s", 32)])
        } else if o_chunks >= 2 {
            (16, o_chunks, [("%f_o", 0), ("%f_s", 0)])
        } else {
            (16, 1, [("%f_o", 0), ("%f_o", 0)])
        };
        let (p0, b0) = bufs[0];
        body.extend([
            "mov.b64 %rd_tmp2, {%f_alpha, %f_alpha};".into(),
            "mov.u32 %r_tmem_col, %r_tmem_o;".into(),
        ]);
        tmem_ld(body, b0, step, p0, "%r_tmem_col");
        for c in 0..n_steps {
            let (pc, bc) = bufs[(c & 1) as usize];
            crate::codegen::cute::emit_tcgen05_wait_ld(body);
            if c + 1 < n_steps {
                if c > 0 {
                    crate::codegen::cute::emit_tcgen05_wait_st(body);
                }
                let (pn, bn) = bufs[((c + 1) & 1) as usize];
                body.push(format!("add.u32 %r_tmem_col, %r_tmem_o, {};", (c + 1) * step));
                tmem_ld(body, bn, step, pn, "%r_tmem_col");
            }
            crate::codegen::cute::schedule::attention::emit_f32x2_scale_regs(body, pc, bc, step, "%rd_tmp2");
            body.push(format!("add.u32 %r_tmem_col, %r_tmem_o, {};", c * step));
            tmem_st(body, "%r_tmem_col", bc, step, pc);
        }
    };

    // ============================================================================================
    // Softmax warpgroups: each thread holds one row of its warpgroup's queries (Layout D/A; Layout F for 64 rows).
    // ============================================================================================
    body.push("L_SOFTMAX:".into());
    if let Some((_, more)) = registers {
        body.push(format!("setmaxnreg.inc.sync.aligned.u32 {more};"));
    }
    body.extend([
        "shr.u32 %r_g, %r_warp, 2;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        "and.b32 %r_sm_tid, %r_tid, 127;".into(),
    ]);
    emit_tcgen05_local_row_map(&mut body, rows, "%r_sm_tid", "%r_wq", "%r_local_q", "%p_active_warp", "%r_lane");
    // The thread's row of the tile: its warpgroup's, past the rows of the pair's other CTA.
    body.extend([
        "sub.u32 %r_q_r0, %r_q_cta_base, %r_q_row_base;".into(),
        format!("mad.lo.u32 %r_q_r0, %r_g, {rows}, %r_q_r0;"),
        "add.u32 %r_q_r0, %r_q_r0, %r_local_q;".into(),
    ]);
    let row0 = surface::emit_query_row(&mut body, spec, "0", "%r_q_r0");
    body.extend([
        // A warp reads and writes the 32 lanes of tensor memory its index in the warpgroup names.
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into(),
        format!("mad.lo.u32 %r_tmem_s, %r_g, {span}, %r_tmem_row;"),
        format!("add.u32 %r_tmem_o, %r_tmem_s, {o_col};"),
        format!("mad.lo.u32 %r_sbar, %r_g, {}, %r_smem32;", 8 * lookahead),
        format!("add.u32 %r_pbar, %r_sbar, {p_full_off};"),
        format!("add.u32 %r_ph0bar, %r_sbar, {p_half0_off};"),
        format!("add.u32 %r_sbar, %r_sbar, {s_full_off};"),
        "mad.lo.u32 %r_obar, %r_g, 16, %r_smem32;".into(),
        format!("add.u32 %r_obar, %r_obar, {o_full_off};"),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
    ]);
    if prologue {
        // The rows' prologue once the queries have landed, then each warp hands its rows to the products.
        if pair {
            body.push(format!("add.u32 %r_pl_tile, %r_smem32, {q_landed_off};"));
            wait(&mut body, "%r_pl_tile", "0", "SM_QL", true);
        } else {
            wait(&mut body, "%r_smem32", "0", "SM_Q", false);
        }
        body.extend([
            "sub.u32 %r_pl_base, %r_q_cta_base, %r_q_row_base;".into(),
            format!("add.u32 %r_pl_tile, %r_smem32, {q_off};"),
        ]);
        let tile = surface::QueryTile::Atoms { pitch: local_q, swizzle: spec.swizzle };
        // Every softmax warp cooperates across its 32 lanes over the CTA's `local_q` rows.
        surface::emit_query_prologue(&mut body, spec, ("%r_pl_tile", tile), (local_q, Some("%r_pl_base"), "%r_warp", 4 * consumers), "SM");
        if !pair {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_SM_QP_ARRIVED;".into(),
            format!("add.u32 %r_bar, %r_smem32, {q_ready_off};"),
        ]);
        arrive_on_leader(&mut body, "%r_bar");
        body.push("L_SM_QP_ARRIVED:".into());
    }
    surface::emit_initial_row(&mut body, spec, &row0, ("%f_m", "%f_l", "%f_sf_al0"), "SM");
    surface::emit_span_row(&mut body, spec, "0", "%r_q_tok", "SM");
    surface::emit_row_terms(&mut body, spec, "0");
    let skip_dead_warps = consumers == 1 && !rounds && !spec.surface.fill;
    if skip_dead_warps {
        emit_warp_active_pred(&mut body, spec, &[("0", "%r_q_tok")], Some("%p_active_warp"));
    }
    if rounds {
        body.push("mov.f32 %f_peak0, 0fFF800000;".into());
    }
    if surface::starts_with_values(spec) {
        // The carried sum of values goes where the output adds up, before the first product of values reads it.
        body.extend(["setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(), "and.pred %p_in_q, %p_in_q, %p_active_warp;".into()]);
        surface::emit_initial_values_row(&mut body, spec, "%rd_out", &row0);
        let alpha = surface::carried_alpha(spec, "0");
        for chunk in 0..o_chunks {
            for i in 0..16 {
                let col = chunk * 16 + i;
                body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
                if !value_columns_past(spec, (None, col)) {
                    let guard = emit_value_columns_bound(&mut body, spec, (None, col), "@%p_in_q ");
                    body.push(format!("{guard}ld.global.f32 %f_o{i}, [%rd_out + {}];", col * 4));
                }
                if let Some(alpha) = &alpha {
                    body.push(format!("mul.f32 %f_o{i}, %f_o{i}, {alpha};"));
                }
            }
            body.push(format!("add.u32 %r_tmem_col, %r_tmem_o, {};", chunk * 16));
            tmem_st(&mut body, "%r_tmem_col", 0, 16, "%f_o");
            crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
        }
        if skip_dead_warps {
            body.push("tcgen05.fence::before_thread_sync;".into());
        }
    }
    // The softmax walks on the walk's coordinate `walk`, its tile's keys at `%r_kv`.
    let walk = if rounds { "%r_walk" } else { "%r_kv" };
    body.extend([
        "mov.u32 %r_b, 0;".into(),
        "mov.u32 %r_round, 0;".into(),
        // Monotonic tile counter across alternating 2-slot `o_full[0..2]` barriers: tile `t` waits `(t-1)&1` at phase `((t-1)>>1)&1`.
        "mov.u32 %r_otile, 0;".into(),
    ]);
    if persistent {
        body.extend([
            "ld.param.u64 %rd_o_base, [ptr_o];".into(),
            "cvta.to.global.u64 %rd_o_base, %rd_o_base;".into(),
        ]);
        surface::emit_persistent_batch_prefetch_init(&mut body, spec, false);
        body.extend([
            "L_SM_BATCH:".into(),
            "setp.ge.u32 %p_batch_done, %r_batch, %r_batch_total;".into(),
            "@%p_batch_done bra L_REJOIN;".into(),
            format!("mad.lo.u32 %r_bid_bh, %r_batch, {}, %r_q_head;", spec.surface.heads),
        ]);
        if spec.packed_heads > 1 {
            body.push(format!("mad.lo.u32 {}, %r_batch, {}, {};", row0.bh, spec.surface.heads, row0.head));
        }
        surface::emit_persistent_batch_consume_and_prefetch(&mut body, spec, false);
        emit_kv_loop_bounds(&mut body, spec, threads_per_block, slots_off);
        if row0.pos != row0.tok {
            body.push(format!("add.u32 {}, {}, %r_q_shift;", row0.pos, row0.tok));
        }
        body.extend([
            "mov.f32 %f_m, 0fFF800000;".into(),
            "mov.f32 %f_l, 0f00000000;".into(),
            "setp.eq.u32 %p_first_kv, %r_tid, %r_tid;".into(),
            "setp.eq.u32 %p_item_empty, %r_seq_kv, 0;".into(),
            "setp.ge.u32 %p_kv_end, %r_kv, %r_kv_end;".into(),
            "or.pred %p_item_empty, %p_item_empty, %p_kv_end;".into(),
            "@%p_item_empty bra L_SM_EMPTY;".into(),
        ]);
    } else {
        body.push("setp.eq.u32 %p_first_kv, %r_tid, %r_tid;".into());
    }
    if rounds {
        body.push("mov.u32 %r_walk, %r_kv;".into());
    }
    if fwd_sparse_meta {
        body.extend([
            "mov.u32 %r_sm_stage, 0;".into(),
            "mov.u32 %r_sm_phase, 0;".into(),
            "mov.u32 %r_vm_lo, %r_sf_lo0_0;".into(),
            "min.u32 %r_vm_hi, %r_sf_hi0_0, %r_seq_kv;".into(),
        ]);
        match spec.mask {
            AttentionMask::Full => {}
            AttentionMask::Causal => {
                body.extend([
                    format!("setp.lt.s32 %p_vm, {}, 0;", row0.pos),
                    format!("add.u32 %r_vm_t, {}, 1;", row0.pos),
                    "selp.u32 %r_vm_t, 0, %r_vm_t, %p_vm;".into(),
                    "min.u32 %r_vm_hi, %r_vm_hi, %r_vm_t;".into(),
                ]);
            }
            AttentionMask::SlidingWindow { window_size } => {
                body.extend([
                    format!("setp.lt.s32 %p_vm, {}, 0;", row0.pos),
                    format!("add.u32 %r_vm_t, {}, 1;", row0.pos),
                    "selp.u32 %r_vm_t, 0, %r_vm_t, %p_vm;".into(),
                    "min.u32 %r_vm_hi, %r_vm_hi, %r_vm_t;".into(),
                ]);
                if window_size == 0 {
                    body.push("mov.u32 %r_vm_hi, 0;".into());
                } else {
                    body.extend([
                        format!("setp.gt.u32 %p_vm, %r_vm_t, {window_size};"),
                        format!("sub.u32 %r_vm_t, %r_vm_t, {window_size};"),
                        "selp.u32 %r_vm_t, %r_vm_t, 0, %p_vm;".into(),
                        "max.u32 %r_vm_lo, %r_vm_lo, %r_vm_t;".into(),
                    ]);
                }
            }
        }
    }
    body.push("L_SM_LOOP:".into());
    if skip_bits {
        body.push("mad.lo.u32 %r_bar, %r_b, 8, %r_sbar;".into());
        wait(&mut body, "%r_bar", "%r_round", "SM_S", true);
        body.extend([
            format!("mad.lo.u32 %r_bt_t, %r_g, {lookahead}, %r_b;"),
            "shl.b32 %r_bt_t, %r_bt_t, 2;".into(),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            format!("ld.shared.u32 %r_kv, [%r_bt_t + {s_kv_off}];"),
            "setp.eq.u32 %p_kv_end, %r_kv, 0xFFFFFFFF;".into(),
            "@%p_kv_end bra L_SM_EPILOGUE;".into(),
        ]);
        if fwd_sparse_meta {
            body.extend([
                "mad.lo.u32 %r_bar, %r_sm_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {meta_full_off};"),
            ]);
            wait(&mut body, "%r_bar", "%r_sm_phase", "SM_META", false);
        } else if in_regs {
            surface::emit_id_bits(&mut body, spec, "0", "%r_kv");
            surface::emit_key_terms_ahead(&mut body, spec, "%r_kv");
        }
    } else {
        body.extend([
            format!("setp.ge.u32 %p_kv_end, {walk}, %r_kv_end;"),
            "@%p_kv_end bra L_SM_EPILOGUE;".into(),
        ]);
        if rounds {
            surface::emit_walk_position(&mut body, "%r_walk", "%r_kv");
        }
        body.extend([
            "mad.lo.u32 %r_bar, %r_b, 8, %r_sbar;".into(),
        ]);
        // A row's ids of the tile's keys and its keys' terms, while its scores are still made: the loads of each key would
        // otherwise meet the row's every score. Rolled `!in_regs` tiles load per 16-key chunk inside `L_SM_P1_LOOP`.
        if in_regs {
            surface::emit_id_bits(&mut body, spec, "0", "%r_kv");
            surface::emit_key_terms_ahead(&mut body, spec, "%r_kv");
        }
        wait(&mut body, "%r_bar", "%r_round", "SM_S", true);
    }
    if skip_dead_warps {
        body.push("@!%p_warp_active bra L_SM_WAIT_O;".into());
    }
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_scol, %r_b, {}, %r_tmem_s;", spec.block_kv),
        "mov.f32 %f_row_max, 0fFF800000;".into(),
        "mov.f32 %f_rmax1, 0fFF800000;".into(),
        "mov.f32 %f_rmax2, 0fFF800000;".into(),
        "mov.f32 %f_rmax3, 0fFF800000;".into(),
    ]);
    let rmax_lanes = ["%f_row_max", "%f_rmax1", "%f_rmax2", "%f_rmax3"];
    let rsum_lanes = ["%f_row_sum", "%f_rsum1", "%f_rsum2", "%f_rsum3"];
    let vec_band = in_regs && matches!(spec.surface.bias, Some(Bias::Band { .. }));
    // Scales, caps and masks score `sr` of key column `col` relative to `kv_base`, and takes it into 4-way independent
    // row-max accumulators (P1-11: breaks the 128-deep serial `max.f32` chain on Blackwell).
    let score = |body: &mut Vec<String>, sr: &str, kv_base: &str, col: u32, masked: bool, id_bits: bool| {
        if masked || (!vec_band && spec.surface.bias.is_some()) || spec.surface.key_scales {
            body.push(format!("add.u32 %r_kv_tok, {kv_base}, {col};"));
        }
        if !vec_band {
            surface::emit_key_scale(body, spec, "%r_kv_tok");
            if !fused_scale {
                body.push(format!("mul.rn.f32 {sr}, {sr}, %f_scale;"));
            }
            surface::emit_scales(body, spec, "0", "%r_kv_tok", sr);
            emit_forward_softcap(body, spec, sr);
            if surface::key_terms_ahead(spec) {
                surface::emit_key_bias_ahead(body, spec, "0", col, sr);
            } else {
                surface::emit_bias(body, spec, "0", "%r_kv_tok", sr);
            }
        }
        if masked {
            let row = surface::query_row(spec, "0");
            emit_score_mask_pred(body, spec, (&row.tok, &row.pos), "%r_kv_tok");
            if !id_bits {
                surface::emit_key_id(body, spec, "0", "%r_kv_tok");
            }
            surface::emit_span_pred(body, spec, ("0", id_bits), "%r_kv_tok", (col / 32, col % 32));
            surface::emit_hide(body, spec, sr, ("%r_q_tok", "%r_kv_tok"));
        }
        let acc = rmax_lanes[(col & 3) as usize];
        body.push(format!("max.f32 {acc}, {acc}, {sr};"));
    };
    if fwd_sparse_meta {
        // Issue wide `.x32` TMEM loads first, then build the 64-bit visibility mask `(%r_vm0, %r_vm1)` from SMEM
        // `v_bits`/`v_uni`/`v_kids` while the TMEM loads are in flight, overlapping mask construction with TMEM latency.
        let ld_w = if spec.block_kv.is_multiple_of(32) { 32u32 } else { 16u32 };
        for chunk in 0..spec.block_kv / ld_w {
            body.push(format!("add.u32 %r_tmem_col, %r_scol, {};", chunk * ld_w));
            tmem_ld(&mut body, chunk * ld_w, ld_w, "%f_s", "%r_tmem_col");
        }
        body.extend([
            "shl.b32 %r_bt_t, %r_sm_stage, 10;".into(),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
        ]);
        if spec.packed_heads > 1 {
            surface::emit_divide(&mut body, "%r_bt_v", "%r_local_q", spec.packed_heads);
            body.push("shl.b32 %r_bt_v, %r_bt_v, 3;".into());
        } else {
            body.push("shl.b32 %r_bt_v, %r_local_q, 3;".into());
        }
        body.extend([
            "add.u32 %r_bt_t, %r_bt_t, %r_bt_v;".into(),
            format!("ld.shared.v2.u32 {{%r_vm0, %r_vm1}}, [%r_bt_t + {}];", smem_cfg.v_bits_off),
            // Intersect `[%r_vm_lo, %r_vm_hi)` with `[%r_kv, %r_kv + 64)` in one 64-bit shift mask.
            "add.u32 %r_vm_t, %r_kv, 64;".into(),
            "min.u32 %r_bt_v, %r_vm_hi, %r_vm_t;".into(),
            "max.u32 %r_bt_q, %r_vm_lo, %r_kv;".into(),
            "setp.lt.u32 %p_vm, %r_bt_q, %r_bt_v;".into(),
            "sub.u32 %r_vm_t, %r_bt_v, %r_bt_q;".into(),
            "sub.u32 %r_bt_q, %r_bt_q, %r_kv;".into(),
            "sub.u32 %r_vm_t, 64, %r_vm_t;".into(),
            "shr.u64 %rd_tmp, 0xFFFFFFFFFFFFFFFF, %r_vm_t;".into(),
            "shl.b64 %rd_tmp, %rd_tmp, %r_bt_q;".into(),
            "selp.b64 %rd_tmp, %rd_tmp, 0, %p_vm;".into(),
            "cvt.u32.u64 %r_bt_v, %rd_tmp;".into(),
            "and.b32 %r_vm0, %r_vm0, %r_bt_v;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 32;".into(),
            "cvt.u32.u64 %r_bt_v, %rd_tmp;".into(),
            "and.b32 %r_vm1, %r_vm1, %r_bt_v;".into(),
        ]);
        if spec.surface.spans.is_some_and(|s| s.ids) {
            body.extend([
                "shl.b32 %r_bt_t, %r_sm_stage, 3;".into(),
                "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                format!("ld.shared.v2.u32 {{%r_kv_uni_doc, %r_bt_v}}, [%r_bt_t + {}];", smem_cfg.v_uni_off),
                "setp.eq.u32 %p_kv_uni_doc, %r_kv_uni_doc, %r_bt_v;".into(),
                "@!%p_kv_uni_doc bra L_SM_MIXED_DOC;".into(),
                "setp.eq.u32 %p_vm, %r_sf_id0, %r_kv_uni_doc;".into(),
                "selp.u32 %r_vm0, %r_vm0, 0, %p_vm;".into(),
                "selp.u32 %r_vm1, %r_vm1, 0, %p_vm;".into(),
                "bra L_SM_DOC_DONE;".into(),
                "L_SM_MIXED_DOC:".into(),
                "shl.b32 %r_bt_t, %r_sm_stage, 8;".into(),
                "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            ]);
            for (w, dst) in [(0u32, "%r_vm0"), (1u32, "%r_vm1")] {
                body.extend([
                    format!("setp.eq.u32 %p_vm, {dst}, 0;"),
                    format!("@%p_vm bra L_SM_MIXED_SKIP_{w};"),
                    "mov.u32 %r_bt_v, 0;".into(),
                ]);
                for q4 in 0..8u32 {
                    let off = smem_cfg.v_kids_off + (w * 32 + q4 * 4) * 4;
                    body.push(format!(
                        "ld.shared.v4.u32 {{%r_bt_s0_0, %r_bt_s0_1, %r_bt_s1_0, %r_bt_s1_1}}, [%r_bt_t + {off}];"
                    ));
                    for (lane_i, reg) in ["%r_bt_s0_0", "%r_bt_s0_1", "%r_bt_s1_0", "%r_bt_s1_1"].into_iter().enumerate() {
                        let bit = q4 * 4 + lane_i as u32;
                        body.extend([
                            format!("setp.eq.u32 %p_vm, %r_sf_id0, {reg};"),
                            format!("@%p_vm or.b32 %r_bt_v, %r_bt_v, {};", 1u32 << bit),
                        ]);
                    }
                }
                body.extend([
                    format!("and.b32 {dst}, {dst}, %r_bt_v;"),
                    format!("L_SM_MIXED_SKIP_{w}:"),
                ]);
            }
            body.push("L_SM_DOC_DONE:".into());
        }
        // Warp-uniform all-visible test overlapped behind the in-flight TMEM score loads: interior dense/QSA
        // tiles skip all 64 per-column bit tests and selects (-192 ALU insns/tile).
        body.extend([
            "and.b32 %r_vm_t, %r_vm0, %r_vm1;".into(),
            "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
            "vote.sync.ballot.b32 %r_vm_t, %p_vm, 0xffffffff;".into(),
            "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
        ]);
        crate::codegen::cute::emit_tcgen05_wait_ld(&mut body);
        if fused_scale {
            body.push("@%p_pos_scale bra L_SM_PS_META_DONE;".into());
            for col in 0..spec.block_kv {
                body.push(format!("mul.rn.f32 %f_s{col}, %f_s{col}, %f_scale;"));
            }
            body.push("L_SM_PS_META_DONE:".into());
        }
        let emit_meta_scores = |body: &mut Vec<String>, masked: bool| {
            for col in 0..spec.block_kv {
                let sr = format!("%f_s{col}");
                let acc = rmax_lanes[(col & 3) as usize];
                if !fused_scale {
                    body.push(format!("mul.rn.f32 {sr}, {sr}, %f_scale;"));
                }
                emit_forward_softcap(body, spec, &sr);
                if masked {
                    let vm = if col < 32 { "%r_vm0" } else { "%r_vm1" };
                    body.extend([
                        format!("and.b32 %r_vm_t, {vm}, {};", 1u32 << (col & 31)),
                        "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                        format!("selp.f32 {sr}, {sr}, 0fFF800000, %p_mask;"),
                    ]);
                }
                body.push(format!("max.f32 {acc}, {acc}, {sr};"));
            }
        };
        body.push("@!%p_vm bra L_SM_META_MASKED;".into());
        emit_meta_scores(&mut body, false);
        body.extend(["bra L_SM_META_SCORED;".into(), "L_SM_META_MASKED:".into()]);
        emit_meta_scores(&mut body, true);
        body.push("L_SM_META_SCORED:".into());
    } else if in_regs {
        let ld_w = if spec.block_kv.is_multiple_of(32) { 32u32 } else { 16u32 };
        for chunk in 0..spec.block_kv / ld_w {
            body.push(format!("add.u32 %r_tmem_col, %r_scol, {};", chunk * ld_w));
            tmem_ld(&mut body, chunk * ld_w, ld_w, "%f_s", "%r_tmem_col");
        }
        surface::emit_span_bits(&mut body, spec, "0", "%r_kv", None);
        crate::codegen::cute::emit_tcgen05_wait_ld(&mut body);
        if fused_scale {
            body.push("@%p_pos_scale bra L_SM_PS_DONE;".into());
            for col in 0..spec.block_kv {
                body.push(format!("mul.rn.f32 %f_s{col}, %f_s{col}, %f_scale;"));
            }
            body.push("L_SM_PS_DONE:".into());
        }
        if vec_band {
            // Scale, cap, and add vectorized `Bias::Band` once before the unmasked/masked split.
            for col in 0..spec.block_kv {
                let sr = format!("%f_s{col}");
                body.push(format!("mul.rn.f32 {sr}, {sr}, %f_scale;"));
                surface::emit_scales(&mut body, spec, "0", "%r_kv_tok", &sr);
                emit_forward_softcap(&mut body, spec, &sr);
            }
            surface::emit_band_bias_tile(&mut body, spec, "0", "%r_kv", spec.block_kv);
        }
        if spec.tiles_may_be_whole() {
            let row = surface::query_row(spec, "0");
            emit_tile_cut_check(&mut body, spec, (&row, &row), &["0"], "L_SM_MASKED");
            for col in 0..spec.block_kv {
                score(&mut body, &format!("%f_s{col}"), "%r_kv", col, false, true);
            }
            body.extend(["bra L_SM_SCORED;".into(), "L_SM_MASKED:".into()]);
        }
        for col in 0..spec.block_kv {
            score(&mut body, &format!("%f_s{col}"), "%r_kv", col, true, true);
        }
        body.push("L_SM_SCORED:".into());
    } else {
        // Wider or key-scaled tiles: roll 16-column chunks in a `.pragma "nounroll"` loop, keeping
        // scaled scores in tensor memory for Pass 2 without hoisting 16 unrolled chunks in one block.
        body.extend([
            "mov.u32 %r_tmem_col, %r_scol;".into(),
            "mov.u32 %r_chunk_kv, %r_kv;".into(),
            "mov.u32 %r_chunk_i, 0;".into(),
            "L_SM_P1_LOOP:".into(),
            ".pragma \"nounroll\";".into(),
        ]);
        crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
        tmem_ld(&mut body, 0, 16, "%f_s", "%r_tmem_col");
        surface::emit_key_terms_ahead_words(&mut body, spec, "%r_chunk_kv", 1);
        surface::emit_span_bits_words(&mut body, spec, "0", "%r_chunk_kv", None, 1);
        crate::codegen::cute::emit_tcgen05_wait_ld(&mut body);
        for c in 0..16 {
            score(&mut body, &format!("%f_s{c}"), "%r_chunk_kv", c, true, false);
        }
        tmem_st(&mut body, "%r_tmem_col", 0, 16, "%f_s");
        body.extend([
            "add.u32 %r_tmem_col, %r_tmem_col, 16;".into(),
            "add.u32 %r_chunk_kv, %r_chunk_kv, 16;".into(),
            "add.u32 %r_chunk_i, %r_chunk_i, 1;".into(),
            format!("setp.lt.u32 %p_chunk, %r_chunk_i, {chunks};"),
            "@%p_chunk bra L_SM_P1_LOOP;".into(),
        ]);
    }
    // Balanced 4-way max reduction.
    body.extend([
        "max.f32 %f_row_max, %f_row_max, %f_rmax1;".into(),
        "max.f32 %f_rmax2, %f_rmax2, %f_rmax3;".into(),
        "max.f32 %f_row_max, %f_row_max, %f_rmax2;".into(),
    ]);
    if rows == 64 {
        // In a 64-row product only half of each warp has scores.
        // Inactive lanes still vote, so give them the neutral peak.
        body.push("@!%p_active_warp mov.f32 %f_row_max, 0fFF800000;".into());
    }
    // A first walk's tile only finds its rows' peaks, which every tile of the second takes as their maxima.
    if rounds {
        body.extend(["@%p_peak bra L_SM_PEAKED;".into(), "max.f32 %f_row_max, %f_row_max, %f_peak0;".into()]);
    }
    // Moves to a new maximum only where some row of the warp grew past 2^8 of its old one, all rows of that warp at once;
    // a dropout's weight multiplies `P` before it packs, so that growth leaves room for the weight in `P`'s type. Codes
    // are rounded at each row's maximum itself.
    let growth = softmax_rescale_growth(spec);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    body.extend([
        "max.f32 %f_m_new, %f_m, %f_row_max;".into(),
        "sub.f32 %f_tmp, %f_m_new, %f_m;".into(),
    ]);
    if fused_scale {
        body.push("mul.f32 %f_tmp, %f_tmp, %f_s_eff;".into());
    }
    body.extend([
        format!("setp.gt.f32 %p_rescale, %f_tmp, 0f{:08X};", growth.to_bits()),
        "vote.sync.ballot.b32 %r_ballot, %p_rescale, 0xffffffff;".into(),
        "setp.ne.u32 %p_rescale, %r_ballot, 0;".into(),
        "@!%p_rescale mov.f32 %f_m_new, %f_m;".into(),
        "setp.eq.f32 %p_all_masked, %f_m_new, 0fFF800000;".into(),
        "sub.f32 %f_alpha, %f_m, %f_m_new;".into(),
    ]);
    if fused_scale {
        body.push("mul.f32 %f_alpha, %f_alpha, %f_s_eff;".into());
    }
    body.extend([
        "selp.f32 %f_alpha, 0f00000000, %f_alpha, %p_all_masked;".into(),
        format!("{ex2} %f_alpha, %f_alpha;"),
        "mov.f32 %f_m, %f_m_new;".into(),
        "mov.f32 %f_row_sum, 0f00000000;".into(),
        "mov.f32 %f_rsum1, 0f00000000;".into(),
        "mov.f32 %f_rsum2, 0f00000000;".into(),
        "mov.f32 %f_rsum3, 0f00000000;".into(),
    ]);
    // `P = 2^(s * s_eff - m * s_eff)`, packed over the scores it came from (4-way independent sum accumulators).
    // When `%p_all_masked` holds (`%f_m == -inf`), every score in this tile is `-inf`, so using `0.0` as subtrahend
    // yields `-inf` -> `ex2(-inf) = 0.0` while keeping real `%f_m` for recurrence/LSE (eliminates `block_kv` `selp`s).
    if fused_scale {
        body.extend([
            "mul.f32 %f_tmp, %f_m, %f_s_eff;".into(),
            "neg.f32 %f_tmp, %f_tmp;".into(),
            "selp.f32 %f_tmp, 0f00000000, %f_tmp, %p_all_masked;".into(),
        ]);
    } else {
        body.push("selp.f32 %f_tmp, 0f00000000, %f_m, %p_all_masked;".into());
    }
    let emit_p_chunk = |body: &mut Vec<String>, base: u32, p_word: u32, kv_base: &str, kv_off: u32, dst_col: &str| {
        for g4 in 0..4u32 {
            let c0 = g4 * 4;
            let s4: Vec<String> = (0..4u32).map(|k| format!("%f_s{}", base + c0 + k)).collect();
            for sr in &s4 {
                if fused_scale {
                    body.push(format!("fma.rn.f32 {sr}, {sr}, %f_s_eff, %f_tmp;"));
                } else {
                    body.push(format!("sub.f32 {sr}, {sr}, %f_tmp;"));
                }
            }
            for sr in &s4 {
                body.push(format!("{ex2} {sr}, {sr};"));
            }
            for (k, sr) in s4.iter().enumerate() {
                let sacc = rsum_lanes[k];
                body.push(format!("add.f32 {sacc}, {sacc}, {sr};"));
            }
            if spec.surface.rounds.is_some() || spec.surface.dropout.is_some() {
                for (k, sr) in s4.iter().enumerate() {
                    surface::emit_round_codes(body, spec, sr);
                    // The values take what the dropout keeps; the sum, every probability.
                    if spec.surface.dropout.is_some() {
                        body.push(format!("add.u32 %r_kv_tok, {kv_base}, {};", kv_off + c0 + k as u32));
                        surface::emit_drop(body, spec, "0", "%r_kv_tok");
                        body.push(format!("mul.f32 {sr}, {sr}, %f_drop;"));
                    }
                }
            }
        }
        let words = emit_pack_p(body, spec.dtype, base, p_word);
        tmem_st(body, dst_col, p_word, words, "%r_p");
    };
    // Waits on alternating 2-slot `o_full[(%r_otile - 1) & 1]` at phase `((%r_otile - 1) >> 1) & 1`.
    let wait_prev_o = |body: &mut Vec<String>, tag: &str| {
        body.extend([
            "sub.u32 %r_step_a, %r_otile, 1;".into(),
            "and.b32 %r_step_b, %r_step_a, 1;".into(),
            "mad.lo.u32 %r_bar, %r_step_b, 8, %r_obar;".into(),
            "shr.u32 %r_opar, %r_step_a, 1;".into(),
            "and.b32 %r_opar, %r_opar, 1;".into(),
        ]);
        wait(body, "%r_bar", "%r_opar", tag, true);
    };
    let carried = surface::starts_with_values(spec);
    let p_bank = if fast_f32x2_p {
        32
    } else if in_regs {
        chunks.min(2) * p_chunk_cols
    } else {
        p_chunk_cols
    };
    let use_x32 = o_chunks >= 2 && o_chunks.is_multiple_of(2) && s_regs >= 64;
    if fast_f32x2_p {
        // Packed `f32x2` softmax + wide `STTM.x32`: compute Half 0 (`cols 0..64`) ahead of `wait_prev_o`
        // to hide previous `PV` latency, run warp-uniform rescale without branching across any sync op,
        // then (when `split_p_pub` / `block_kv == 128`) publish Half 0 on `p_half0_bar` so `PV` steps
        // `0..pv_steps/2` overlap directly with Half 1 (`cols 64..128`) softmax!
        if !fused_scale {
            body.push("neg.f32 %f_tmp, %f_tmp;".into());
        } else {
            body.push("mov.b64 %rd_s_eff2, {%f_s_eff, %f_s_eff};".into());
        }
        body.extend([
            "mov.b64 %rd_tmp2, {%f_tmp, %f_tmp};".into(),
            "mov.b64 %rd_rsum0, {%f_row_sum, %f_row_sum};".into(),
            "mov.b64 %rd_rsum1, {%f_row_sum, %f_row_sum};".into(),
        ]);
        crate::codegen::cute::schedule::attention::emit_blackwell_fwd_p64_f32x2(&mut body, spec.dtype, fused_scale, ex2, 0, "%r_scol");
        if skip_dead_warps {
            body.push("L_SM_WAIT_O:".into());
        }
        if several || carried {
            if several {
                body.push(format!("@%p_first_kv bra {};", if carried { "L_SM_RS_GO" } else { "L_SM_H0_SYNC" }));
                wait_prev_o(&mut body, "SM_O");
                body.push("tcgen05.fence::after_thread_sync;".into());
                if carried {
                    body.push("L_SM_RS_GO:".into());
                }
            }
            if skip_dead_warps {
                body.push("@!%p_warp_active bra L_SM_H0_SYNC;".into());
            }
            body.push("@!%p_rescale bra L_SM_H0_SYNC;".into());
            emit_tmem_rescale(&mut body, use_x32);
            body.push("L_SM_H0_SYNC:".into());
        } else if skip_dead_warps {
            body.push("L_SM_H0_SYNC:".into());
        }
        if split_p_pub {
            crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
            body.extend([
                "tcgen05.fence::before_thread_sync;".into(),
                "bar.warp.sync 0xffffffff;".into(),
                "@!%p_l0 bra L_SM_H0_DONE;".into(),
                "mad.lo.u32 %r_bar, %r_b, 8, %r_ph0bar;".into(),
            ]);
            arrive_on_leader(&mut body, "%r_bar");
            body.push("L_SM_H0_DONE:".into());
            if skip_dead_warps {
                body.push("@!%p_warp_active bra L_SM_FULL_SYNC;".into());
            }
            body.extend([
                "mov.b64 %rd_tmp2, {%f_tmp, %f_tmp};".into(),
                "add.u32 %r_tmem_col, %r_scol, 32;".into(),
            ]);
            crate::codegen::cute::schedule::attention::emit_blackwell_fwd_p64_f32x2(&mut body, spec.dtype, fused_scale, ex2, 64, "%r_tmem_col");
        } else if skip_dead_warps {
            body.push("@!%p_warp_active bra L_SM_FULL_SYNC;".into());
        }
        body.extend([
            "add.rn.f32x2 %rd_rsum0, %rd_rsum0, %rd_rsum1;".into(),
            "mov.b64 {%f_row_sum, %f_rsum1}, %rd_rsum0;".into(),
            "add.f32 %f_row_sum, %f_row_sum, %f_rsum1;".into(),
        ]);
        crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
        body.push("tcgen05.fence::before_thread_sync;".into());
        if skip_dead_warps {
            body.push("L_SM_FULL_SYNC:".into());
        }
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_SM_ARRIVED;".into(),
            "mad.lo.u32 %r_bar, %r_b, 8, %r_pbar;".into(),
        ]);
        arrive_on_leader(&mut body, "%r_bar");
    } else {
        if in_regs {
            for chunk in 0..chunks {
                if chunk >= 2 {
                    crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
                }
                body.push(format!("add.u32 %r_tmem_col, %r_scol, {};", chunk * p_chunk_cols));
                emit_p_chunk(&mut body, chunk * 16, (chunk & 1) * p_chunk_cols, "%r_kv", chunk * 16, "%r_tmem_col");
            }
        } else {
            // Rolled Pass 2 keeps live score/pack state bounded to one 16-column chunk across wide tiles.
            body.extend([
                "mov.u32 %r_tmem_col, %r_scol;".into(),
                "mov.u32 %r_p_tmem_col, %r_scol;".into(),
                "mov.u32 %r_chunk_i, 0;".into(),
            ]);
            if spec.surface.dropout.is_some() {
                body.push("mov.u32 %r_chunk_kv, %r_kv;".into());
            }
            body.extend(["L_SM_P2_LOOP:".into(), ".pragma \"nounroll\";".into()]);
            crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
            tmem_ld(&mut body, 0, 16, "%f_s", "%r_tmem_col");
            crate::codegen::cute::emit_tcgen05_wait_ld(&mut body);
            emit_p_chunk(&mut body, 0, 0, "%r_chunk_kv", 0, "%r_p_tmem_col");
            body.extend([
                "add.u32 %r_tmem_col, %r_tmem_col, 16;".into(),
                format!("add.u32 %r_p_tmem_col, %r_p_tmem_col, {p_chunk_cols};"),
            ]);
            if spec.surface.dropout.is_some() {
                body.push("add.u32 %r_chunk_kv, %r_chunk_kv, 16;".into());
            }
            body.extend([
                "add.u32 %r_chunk_i, %r_chunk_i, 1;".into(),
                format!("setp.lt.u32 %p_chunk, %r_chunk_i, {chunks};"),
                "@%p_chunk bra L_SM_P2_LOOP;".into(),
            ]);
        }
        body.extend([
            "add.f32 %f_row_sum, %f_row_sum, %f_rsum1;".into(),
            "add.f32 %f_rsum2, %f_rsum2, %f_rsum3;".into(),
            "add.f32 %f_row_sum, %f_row_sum, %f_rsum2;".into(),
        ]);
        if p_pad_cols > 0 {
            // The products read `pv_k` keys; the ones past `block_kv` weigh nothing.
            let zero = format!("%r_p{p_bank}");
            body.push(format!("mov.b32 {zero}, 0;"));
            let zeros = vec![zero.as_str(); p_pad_cols as usize];
            body.push(format!("add.u32 %r_tmem_col, %r_scol, {};", chunks * p_chunk_cols));
            crate::codegen::cute::emit_tcgen05_st(&mut body, crate::codegen::cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &zeros);
        }
        if skip_dead_warps {
            body.push("L_SM_WAIT_O:".into());
        }
        if several || carried {
            if several {
                body.push(format!("@%p_first_kv bra {};", if carried { "L_SM_RESCALE" } else { "L_SM_KEPT" }));
                wait_prev_o(&mut body, "SM_O");
                body.push("tcgen05.fence::after_thread_sync;".into());
            }
            body.push("L_SM_RESCALE:".into());
            if skip_dead_warps {
                body.push("@!%p_warp_active bra L_SM_SKIP_ARRIVE;".into());
            }
            body.push("@!%p_rescale bra L_SM_KEPT;".into());
            emit_tmem_rescale(&mut body, use_x32);
        }
        body.push("L_SM_KEPT:".into());
        crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "L_SM_SKIP_ARRIVE:".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_SM_ARRIVED;".into(),
            "mad.lo.u32 %r_bar, %r_b, 8, %r_pbar;".into(),
        ]);
        arrive_on_leader(&mut body, "%r_bar");
    }
    // The next tile: its keys and its slot of scores.
    let next_tile = |body: &mut Vec<String>| {
        body.push(format!("add.u32 {walk}, {walk}, {};", spec.block_kv));
        if fwd_sparse_meta {
            if v_stages == 2 {
                body.extend([
                    "xor.b32 %r_sm_stage, %r_sm_stage, 1;".into(),
                    "setp.eq.u32 %p_wrap, %r_sm_stage, 0;".into(),
                    "@%p_wrap xor.b32 %r_sm_phase, %r_sm_phase, 1;".into(),
                ]);
            } else {
                body.extend([
                    "add.u32 %r_sm_stage, %r_sm_stage, 1;".into(),
                    format!("setp.eq.u32 %p_wrap, %r_sm_stage, {v_stages};"),
                    "@%p_wrap mov.u32 %r_sm_stage, 0;".into(),
                    "@%p_wrap xor.b32 %r_sm_phase, %r_sm_phase, 1;".into(),
                ]);
            }
        }
        if lookahead == 2 {
            body.extend([
                "xor.b32 %r_b, %r_b, 1;".into(),
                "setp.eq.u32 %p_wrap, %r_b, 0;".into(),
                "@%p_wrap xor.b32 %r_round, %r_round, 1;".into(),
            ]);
        } else {
            body.push("xor.b32 %r_round, %r_round, 1;".into());
        }
        body.push("bra L_SM_LOOP;".into());
    };
    body.push("L_SM_ARRIVED:".into());
    if skip_dead_warps {
        body.push("@!%p_warp_active bra L_SM_SKIP_FMA;".into());
    }
    body.push("fma.rn.f32 %f_l, %f_l, %f_alpha, %f_row_sum;".into());
    if skip_dead_warps {
        body.push("L_SM_SKIP_FMA:".into());
    }
    body.extend([
        "add.u32 %r_otile, %r_otile, 1;".into(),
        "setp.ne.u32 %p_first_kv, %r_tid, %r_tid;".into(),
    ]);
    next_tile(&mut body);
    if rounds {
        // A first walk's tile: the row's peak takes it, and its slot is free once every warp has read it.
        body.extend([
            "L_SM_PEAKED:".into(),
            "max.f32 %f_peak0, %f_peak0, %f_row_max;".into(),
        ]);
        crate::codegen::cute::emit_tcgen05_wait_st(&mut body);
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_SM_PEAK_ARRIVED;".into(),
            "mad.lo.u32 %r_bar, %r_b, 8, %r_pbar;".into(),
        ]);
        arrive_on_leader(&mut body, "%r_bar");
        body.push("L_SM_PEAK_ARRIVED:".into());
        next_tile(&mut body);
    }

    // The epilogue: `O / l` and `m + log2(l)`, the last 16 columns stored once tensor memory is freed.
    body.extend(["L_SM_EPILOGUE:".into(), "@%p_first_kv bra L_SM_EMPTY;".into()]);
    wait_prev_o(&mut body, "SM_LAST");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "L_SM_EMPTY:".into(),
    ]);
    body.extend([
        "setp.eq.f32 %p_zero_l, %f_l, 0f00000000;".into(),
        "selp.f32 %f_l_safe, 0f3f800000, %f_l, %p_zero_l;".into(),
    ]);
    surface::emit_reciprocal(&mut body, spec, "%f_inv_l", "%f_l_safe");
    if fused_scale {
        body.push("mul.f32 %f_m, %f_m, %f_s_eff;".into());
    }
    body.push("mov.pred %p_lse_w, %p_active_warp;".into());
    emit_lse_store_regs(&mut body, spec, &row0, "%f_m", "%f_l", "L_SM_SKIP_LSE");
    body.extend([
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
        "and.pred %p_in_q, %p_in_q, %p_active_warp;".into(),
    ]);
    if persistent {
        emit_output_row_address(&mut body, spec, &row0, "%rd_out", "%rd_o_base");
    } else {
        body.extend([
            "ld.param.u64 %rd_off, [ptr_o];".into(),
            "cvta.to.global.u64 %rd_off, %rd_off;".into(),
        ]);
        emit_output_row_address(&mut body, spec, &row0, "%rd_out", "%rd_off");
    }

    let o_regs: Vec<String> = (0..16).map(|i| format!("%f_o{i}")).collect();
    let s_ep_regs: Vec<String> = (0..16).map(|i| format!("%f_s{i}")).collect();
    // A value head narrower than its tile ends within a chunk: its halves of 8 columns, each on one side of the end.
    let store_o = |body: &mut Vec<String>, chunk: u32, regs: &[String]| {
        if spec.value_dim < spec.value_cols() {
            for half in 0..2 {
                emit_output_values(
                    body,
                    spec,
                    "%rd_out",
                    (None, chunk * 16 + half * 8),
                    &regs[8 * half as usize..8 * (half as usize + 1)],
                    "@%p_in_q ",
                );
            }
        } else {
            emit_output_values(body, spec, "%rd_out", (None, chunk * 16), regs, "@%p_in_q ");
        }
    };
    // Stage FP32 `O` in two `value_dim/2` halves through dead `Q` SMEM (`q_off`, zero extra SMEM)
    // so gated/narrow 1-row/thread epilogues issue warp-coalesced 16B `LDG.E.128`/`STG.E.128`
    // (`ReleaseBeforeStore`: half 1 drains TMEM to SMEM before `tcgen05.dealloc` at `L_REJOIN`
    // and flushes to GMEM only after `L_TMEM_FREED`).
    let can_stage_coalesced_o = !persistent
        && !pair
        && !carried
        && !spec.writes_partials()
        && spec.value_parts() == 1
        && !spec.value_parts_overlap()
        && matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16)
        && spec.value_dim == spec.value_cols()
        && spec.value_dim >= 64
        && spec.value_dim <= 512
        && spec.value_dim.is_multiple_of(64)
        && spec.value_dim <= spec.head_cols()
        && local_q.is_multiple_of(32)
        && rows == 128
        && spec.valid_q_rows() == local_q
        && double_buf_o
        && (spec.surface.gate.is_some() || spec.narrow_output())
        && spec.surface.gate.is_none_or(|g| {
            !g.per_head && !g.keeps_ungated && g.dtype != crate::codegen::reduction::ReductionIoDType::F32
        });
    let o_overlay_off = q_off;
    let half_cols = spec.value_dim / 2;
    let half_chunks = o_chunks / 2;
    let co_row_bytes = half_cols * 4;
    let co_warp_bytes = 32 * co_row_bytes;
    let emit_stage_o_half = |body: &mut Vec<String>, start_chunk: u32| {
        body.extend([
            format!("mad.lo.u32 %r_q_addr, %r_warp, {co_warp_bytes}, %r_smem32;"),
            format!("add.u32 %r_q_addr, %r_q_addr, {o_overlay_off};"),
            format!("mad.lo.u32 %r_k_addr, %r_lane, {co_row_bytes}, %r_q_addr;"),
            "and.b32 %r_step_a, %r_lane, 7;".into(),
            "shl.b32 %r_step_a, %r_step_a, 4;".into(),
            format!("add.u32 %r_tmem_col, %r_tmem_o, {};", start_chunk * 16),
        ]);
        tmem_ld(body, 0, 16, "%f_o", "%r_tmem_col");
        for i in 0..half_chunks {
            let regs: &[String] = if (i & 1) == 0 { &o_regs } else { &s_ep_regs };
            crate::codegen::cute::emit_tcgen05_wait_ld(body);
            if i + 1 < half_chunks {
                let next_bank = if ((i + 1) & 1) == 0 { "%f_o" } else { "%f_s" };
                body.push(format!("add.u32 %r_tmem_col, %r_tmem_o, {};", (start_chunk + i + 1) * 16));
                tmem_ld(body, 0, 16, next_bank, "%r_tmem_col");
            }
            for reg in regs {
                body.push(format!("mul.f32 {reg}, {reg}, %f_inv_l;"));
            }
            for v in 0..4u32 {
                let eff_col = crate::codegen::cute::warp_transpose_f32_col_swz(i * 64 + v * 16);
                let b = (v * 4) as usize;
                body.extend([
                    format!("xor.b32 %r_step_b, %r_step_a, {eff_col};"),
                    "add.u32 %r_step_b, %r_step_b, %r_k_addr;".into(),
                    format!(
                        "st.shared.v4.f32 [%r_step_b], {{{}, {}, {}, {}}};",
                        regs[b], regs[b + 1], regs[b + 2], regs[b + 3],
                    ),
                ]);
            }
        }
        body.push("bar.warp.sync 0xffffffff;".into());
    };
    let co_gate_4x = can_stage_coalesced_o && spec.surface.gate.is_some();
    let emit_flush_o_half = |body: &mut Vec<String>, col_start: u32, tag: &str| {
        let lanes_per_row = (half_cols / 8).next_power_of_two();
        let rows_per_step = 32 / lanes_per_row;
        let lpr_shift = lanes_per_row.trailing_zeros();
        let lpr_mask = lanes_per_row - 1;
        let partial_lanes = lanes_per_row * 8 > half_cols;
        let o_elem = if spec.narrow_output() { 2u32 } else { 4u32 };
        let ld_p = if partial_lanes { "@%p_pad " } else { "" };
        let cvt_o = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
        body.extend([
            "ld.param.u64 %rd_off, [ptr_o];".into(),
            "cvta.to.global.u64 %rd_off, %rd_off;".into(),
            format!("mad.lo.u32 %r_q_addr, %r_warp, {co_warp_bytes}, %r_smem32;"),
            format!("add.u32 %r_q_addr, %r_q_addr, {q_off};"),
            format!("and.b32 %r_v_addr, %r_lane, {lpr_mask};"),
            "shl.b32 %r_v_addr, %r_v_addr, 3;".into(),
        ]);
        if partial_lanes {
            body.extend([
                format!("setp.lt.u32 %p_pad, %r_v_addr, {half_cols};"),
                "selp.u32 %r_k_addr, %r_v_addr, 0, %p_pad;".into(),
                "shl.b32 %r_k_addr, %r_k_addr, 2;".into(),
            ]);
        } else {
            body.push("shl.b32 %r_k_addr, %r_v_addr, 2;".into());
        }
        body.extend([
            format!("add.u32 %r_load_v, %r_v_addr, {col_start};"),
            format!("mul.wide.u32 %rd_co_ooff, %r_load_v, {o_elem};"),
            "add.u64 %rd_off, %rd_off, %rd_co_ooff;".into(),
        ]);
        if let Some(gate) = spec.surface.gate {
            let g_elem = gate.dtype.element_bytes();
            body.extend([
                "ld.param.u64 %rd_co_gbase, [ptr_gate];".into(),
                "cvta.to.global.u64 %rd_co_gbase, %rd_co_gbase;".into(),
                format!("mul.wide.u32 %rd_co_goff, %r_load_v, {g_elem};"),
                "add.u64 %rd_co_gbase, %rd_co_gbase, %rd_co_goff;".into(),
            ]);
        }
        body.extend([
            format!("shr.u32 %r_b, %r_lane, {lpr_shift};"),
            format!("L_CO_LOOP_{tag}:"),
            "setp.ge.u32 %p_done, %r_b, 32;".into(),
            format!("@%p_done bra L_CO_DONE_{tag};"),
        ]);
        // 4-way batch (`steps ∈ {4, 8, 16}` divides 4 cleanly): pre-issue all 4 independent coalesced
        // `gate` `LDG.E.128` packets ahead of consumption so 4× MLP hides L2/DRAM latency.
        for u in 0..4u32 {
            let row_delta = u * rows_per_step;
            body.push("shl.b32 %r_step_a, %r_warp, 5;".into());
            body.push("add.u32 %r_step_a, %r_step_a, %r_b;".into());
            if row_delta > 0 {
                body.push(format!("add.u32 %r_step_a, %r_step_a, {row_delta};"));
            }
            let qrow = surface::emit_query_row(body, spec, "0", "%r_step_a");
            body.push(format!("setp.lt.u32 %p_co_q{u}, {}, %r_seq_q;", qrow.tok));
            if partial_lanes {
                body.push(format!("and.pred %p_co_q{u}, %p_co_q{u}, %p_pad;"));
            }
            surface::emit_row_address(
                body, spec, surface::Side::Query, &format!("%rd_co_out{u}"), "%rd_off",
                (&qrow.tok, "%r_seq_q"), (&qrow.bh, &qrow.head), o_elem * spec.value_dim,
            );
            if let Some(gate) = spec.surface.gate {
                surface::emit_row_address(
                    body, spec, surface::Side::Query, "%rd_gate_row", "%rd_co_gbase",
                    (&qrow.tok, "%r_seq_q"), (&qrow.bh, &qrow.head), gate.dtype.element_bytes() * spec.value_dim,
                );
                let g0 = u * 4;
                for k in 0..4u32 {
                    body.push(format!("mov.b32 %r_co_g{}, 0;", g0 + k));
                }
                body.push(format!(
                    "@%p_co_q{u} ld.global.v4.b32 {{%r_co_g{}, %r_co_g{}, %r_co_g{}, %r_co_g{}}}, [%rd_gate_row];",
                    g0, g0 + 1, g0 + 2, g0 + 3,
                ));
            }
        }
        for u in 0..4u32 {
            let row_delta = u * rows_per_step;
            let row_r = if row_delta == 0 {
                "%r_b"
            } else {
                body.push(format!("add.u32 %r_load_k, %r_b, {row_delta};"));
                "%r_load_k"
            };
            crate::codegen::cute::emit_warp_transpose_f32_smem_off(
                body, "%r_step_a", (row_r, "%r_k_addr"), co_row_bytes, ("%r_step_b", "%r_load_bar"),
            );
            body.extend([
                "add.u32 %r_step_b, %r_step_a, %r_q_addr;".into(),
                "xor.b32 %r_step_a, %r_step_a, 16;".into(),
                "add.u32 %r_step_a, %r_step_a, %r_q_addr;".into(),
                format!("{ld_p}ld.shared.v4.f32 {{%f_o0, %f_o1, %f_o2, %f_o3}}, [%r_step_b];"),
                format!("{ld_p}ld.shared.v4.f32 {{%f_o4, %f_o5, %f_o6, %f_o7}}, [%r_step_a];"),
            ]);
            if let Some(gate) = spec.surface.gate {
                let g0 = u * 4;
                let g_regs = [
                    format!("%r_co_g{g0}"),
                    format!("%r_co_g{}", g0 + 1),
                    format!("%r_co_g{}", g0 + 2),
                    format!("%r_co_g{}", g0 + 3),
                ];
                surface::emit_gate_apply_16bit_v4(
                    body, gate, [&g_regs[0], &g_regs[1], &g_regs[2], &g_regs[3]], &o_regs[..8],
                );
            }
            if spec.narrow_output() {
                for p in 0..4usize {
                    body.push(format!("{cvt_o} %r_o_pk{p}, %f_o{}, %f_o{};", 2 * p + 1, 2 * p));
                }
                body.push(format!(
                    "@%p_co_q{u} st.global.v4.b32 [%rd_co_out{u}], {{%r_o_pk0, %r_o_pk1, %r_o_pk2, %r_o_pk3}};"
                ));
            } else {
                body.extend([
                    format!("@%p_co_q{u} st.global.v4.f32 [%rd_co_out{u}], {{%f_o0, %f_o1, %f_o2, %f_o3}};"),
                    format!("@%p_co_q{u} st.global.v4.f32 [%rd_co_out{u} + 16], {{%f_o4, %f_o5, %f_o6, %f_o7}};"),
                ]);
            }
        }
        body.extend([
            format!("add.u32 %r_b, %r_b, {};", 4 * rows_per_step),
            format!("bra L_CO_LOOP_{tag};"),
            format!("L_CO_DONE_{tag}:"),
        ]);
    };
    if can_stage_coalesced_o {
        body.push("@%p_first_kv bra L_SM_O_EMPTY;".into());
        if skip_dead_warps {
            body.push("@!%p_warp_active bra L_SM_O_EMPTY;".into());
        }
        // Order async-proxy `Q` TMA / `S` MMA retirement before generic SMEM overwrite of `q_off`.
        body.push("fence.proxy.async.shared::cta;".into());
        emit_stage_o_half(&mut body, 0);
        emit_flush_o_half(&mut body, 0, "H0");
        body.push("bar.warp.sync 0xffffffff;".into());
        emit_stage_o_half(&mut body, half_chunks);
        body.extend(["bra L_REJOIN;".into(), "L_SM_O_EMPTY:".into()]);
        let gate_mutates = spec.surface.gate.is_some();
        for chunk in 0..o_chunks {
            if chunk == 0 || gate_mutates {
                body.extend((0..16).map(|i| format!("mov.f32 %f_o{i}, 0f00000000;")));
            }
            store_o(&mut body, chunk, &o_regs);
        }
    } else if double_buf_o {
        let has_empty_o = !carried || skip_dead_warps;
        if !carried {
            body.push("@%p_first_kv bra L_SM_O_EMPTY;".into());
        }
        if skip_dead_warps {
            body.push(if persistent {
                "@!%p_warp_active bra L_SM_O_REL;".into()
            } else {
                "@!%p_warp_active bra L_SM_O_EMPTY;".into()
            });
        }
        let ep_buf = |chunk: u32| -> (&str, &[String]) {
            if ((o_chunks - 1 - chunk) & 1) == 0 {
                ("%f_o", &o_regs)
            } else {
                ("%f_s", &s_ep_regs)
            }
        };
        let (first_bank, _) = ep_buf(0);
        body.push("mov.u32 %r_tmem_col, %r_tmem_o;".into());
        tmem_ld(&mut body, 0, 16, first_bank, "%r_tmem_col");
        for chunk in 0..o_chunks {
            let (_, regs) = ep_buf(chunk);
            crate::codegen::cute::emit_tcgen05_wait_ld(&mut body);
            if chunk + 1 < o_chunks {
                let (next_bank, _) = ep_buf(chunk + 1);
                body.push(format!("add.u32 %r_tmem_col, %r_tmem_o, {};", (chunk + 1) * 16));
                tmem_ld(&mut body, 0, 16, next_bank, "%r_tmem_col");
            } else if persistent {
                body.extend([
                    "tcgen05.fence::before_thread_sync;".into(),
                    "L_SM_O_REL:".into(),
                    "bar.warp.sync 0xffffffff;".into(),
                    format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {o_empty_off}];"),
                ]);
                if skip_dead_warps {
                    body.push("@!%p_warp_active bra L_SM_O_EMPTY;".into());
                }
            }
            for reg in regs {
                body.push(format!("mul.f32 {reg}, {reg}, %f_inv_l;"));
            }
            // Keep zero global stores between the final `tcgen05.ld` and TMEM release (`ReleaseBeforeStore`).
            if chunk + 2 < o_chunks {
                store_o(&mut body, chunk, regs);
            } else if persistent && chunk + 1 == o_chunks {
                store_o(&mut body, o_chunks - 2, &s_ep_regs);
                store_o(&mut body, o_chunks - 1, &o_regs);
            }
        }
        if has_empty_o {
            body.push(if persistent { "bra L_SM_O_DONE;".into() } else { "bra L_REJOIN;".into() });
            body.push("L_SM_O_EMPTY:".into());
            let empty_chunks = if persistent { o_chunks } else { o_chunks.saturating_sub(2) };
            let gate_mutates = spec.surface.gate.is_some() && !spec.writes_partials();
            for chunk in 0..empty_chunks {
                if chunk == 0 || gate_mutates {
                    body.extend((0..16).map(|i| format!("mov.f32 %f_o{i}, 0f00000000;")));
                }
                store_o(&mut body, chunk, &o_regs);
            }
            if !persistent {
                body.extend((0..16).map(|i| format!("mov.f32 %f_s{i}, 0f00000000;")));
                if empty_chunks == 0 || gate_mutates {
                    body.extend((0..16).map(|i| format!("mov.f32 %f_o{i}, 0f00000000;")));
                }
            }
            if persistent {
                body.push("L_SM_O_DONE:".into());
            }
        }
    } else {
        let gate_mutates = spec.surface.gate.is_some() && !spec.writes_partials();
        for chunk in 0..o_chunks {
            let need_zero_skip = (!carried || skip_dead_warps)
                && ((gate_mutates && chunk > 0) || (persistent && chunk == 0));
            let skip_lbl = if need_zero_skip {
                format!("L_SM_ZERO_O_{chunk}")
            } else {
                format!("L_SM_STORE_O_{chunk}")
            };
            // Without a tile of keys the output holds nothing, unless a carried sum of values is there.
            if !carried {
                body.push(format!("@%p_first_kv bra {skip_lbl};"));
            }
            if skip_dead_warps {
                if persistent && chunk + 1 == o_chunks {
                    body.push(format!("@!%p_warp_active bra L_SM_O_REL_{chunk};"));
                } else {
                    body.push(format!("@!%p_warp_active bra {skip_lbl};"));
                }
            }
            body.push(format!("add.u32 %r_tmem_col, %r_tmem_o, {};", chunk * 16));
            tmem_ld(&mut body, 0, 16, "%f_o", "%r_tmem_col");
            crate::codegen::cute::emit_tcgen05_wait_ld(&mut body);
            if persistent && chunk + 1 == o_chunks {
                body.extend([
                    "tcgen05.fence::before_thread_sync;".into(),
                    format!("L_SM_O_REL_{chunk}:"),
                    "bar.warp.sync 0xffffffff;".into(),
                    format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {o_empty_off}];"),
                ]);
                if skip_dead_warps && need_zero_skip {
                    body.push(format!("@!%p_warp_active bra {skip_lbl};"));
                }
            }
            if need_zero_skip {
                body.push(format!("bra L_SM_STORE_O_{chunk};"));
                body.push(format!("{skip_lbl}:"));
                body.extend((0..16).map(|i| format!("mov.f32 %f_o{i}, 0f00000000;")));
            }
            body.push(format!("L_SM_STORE_O_{chunk}:"));
            for i in 0..16 {
                body.push(format!("mul.f32 %f_o{i}, %f_o{i}, %f_inv_l;"));
            }
            if persistent || chunk + 1 < o_chunks {
                store_o(&mut body, chunk, &o_regs);
            }
        }
    }
    if persistent {
        body.extend([
            "add.u32 %r_batch, %r_batch, %r_batch_stride;".into(),
            "bra L_SM_BATCH;".into(),
        ]);
    } else {
        body.push("bra L_REJOIN;".into());
    }

    // ============================================================================================
    // The roles that stayed meet here: warp 0 frees tensor memory, then the softmax threads store their last columns.
    // ============================================================================================
    body.extend(["L_REJOIN:".into(), "tcgen05.fence::before_thread_sync;".into()]);
    if pair {
        body.extend([
            "barrier.cluster.arrive.release.aligned;".into(),
            "barrier.cluster.wait.acquire.aligned;".into(),
        ]);
    } else {
        body.push(meet.clone());
    }
    body.extend([
        "@!%p_alloc bra L_TMEM_FREED;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r_tmem, {tmem_columns};"),
        "L_TMEM_FREED:".into(),
    ]);
    if !persistent {
        if can_stage_coalesced_o {
            if registers.is_none() {
                body.extend([
                    "mov.u32 %r_bar, %tid.x;".into(),
                    format!("setp.lt.u32 %p_role, %r_bar, {};", 32 * load_warp),
                    "@!%p_role bra L_AFTER_FINAL_O;".into(),
                ]);
            }
            body.push("@%p_first_kv bra L_AFTER_FINAL_O;".into());
            if skip_dead_warps {
                body.push("@!%p_warp_active bra L_AFTER_FINAL_O;".into());
            }
            emit_flush_o_half(&mut body, half_cols, "H1");
            body.push("L_AFTER_FINAL_O:".into());
        } else if double_buf_o {
            if registers.is_none() {
                body.extend([
                    "mov.u32 %r_bar, %tid.x;".into(),
                    format!("setp.lt.u32 %p_role, %r_bar, {};", 32 * load_warp),
                    "@!%p_role bra L_AFTER_FINAL_O;".into(),
                ]);
            }
            store_o(&mut body, o_chunks - 2, &s_ep_regs);
            store_o(&mut body, o_chunks - 1, &o_regs);
            if registers.is_none() {
                body.push("L_AFTER_FINAL_O:".into());
            }
        } else {
            store_o(&mut body, o_chunks - 1, &o_regs);
        }
    }
    emit_pdl_exit(&mut body, spec.uses_pdl, Some(&meet));
    if fast_empty {
        emit_empty_fwd_fast_exit(&mut body, spec, threads_per_block, "BW");
    }

    let reqnctapercluster = (spec.cluster_ctas > 1).then_some([spec.cluster_ctas, 1, 1]);
    let mut preds = vec![
        "%p_w0",
        "%p_alloc",
        "%p_active_warp",
        "%p_done",
        "%p_kv_end",
        "%p_acc_zero",
        "%p_acc_one",
        "%p_pv_acc",
        "%p_mask",
        "%p_m2",
        "%p_all_masked",
        "%p_wrap",
        "%p_zero_l",
        "%p_lse_w",
        "%p_in_q",
        "%p_issue",
        "%p_first_kv",
        "%p_first_round",
        "%p_refill",
        "%p_more",
        "%p_rescale",
        "%p_role",
        "%p_l0",
        "%p_pad",
        "%p_warp_active",
        "%p_pos_scale",
    ];
    if skip_bits {
        preds.extend(["%p_bt_any", "%p_bt_qok", "%p_bt_ld", "%p_bt_end", "%p_just_ended"]);
    }
    if fwd_sparse_meta {
        preds.extend(["%p_vm", "%p_kv_uni_doc"]);
    }
    if pair {
        preds.push("%p_leader");
    }
    if persistent {
        preds.extend(["%p_batch_done", "%p_item_empty", "%p_has_o", "%p_q_done", "%p_q_sent", "%p_pf_batch"]);
    }
    if !in_regs {
        preds.push("%p_chunk");
    }
    if can_stage_coalesced_o {
        preds.extend(["%p_co_q0", "%p_co_q1", "%p_co_q2", "%p_co_q3"]);
    }
    let mut u32s = vec![
        "%r_tid",
        "%r_warp",
        "%r_lane",
        "%r_g",
        "%r_wq",
        "%r_sm_tid",
        "%r_local_q",
        "%r_bid_q",
        "%r_bid_bh",
        "%r_bid_kv",
        "%r_q_row_base",
        "%r_q_cta_base",
        "%r_k_cta_off",
        "%r_k_kv_row",
        "%r_v_col_cur",
        "%r_tma_row",
        "%r_q_last",
        "%r_win_hi",
        "%r_q_tok",
        "%r_kv_tok",
        "%r_seq_q",
        "%r_seq_kv",
        "%r_kv",
        "%r_kv_end",
        "%r_smem32",
        "%r_tmem_row",
        "%r_tmem_s",
        "%r_tmem_o",
        "%r_tmem_col",
        "%r_scol",
        "%r_sbar",
        "%r_pbar",
        "%r_obar",
        "%r_bar",
        "%r_b",
        "%r_round",
        "%r_opar",
        "%r_stage",
        "%r_phase",
        "%r_parity",
        "%r_qk_kv",
        "%r_qk_stage",
        "%r_qk_phase",
        "%r_q_addr",
        "%r_k_addr",
        "%r_v_addr",
        "%r_step_a",
        "%r_step_b",
        "%r_load_kv",
        "%r_loads",
        "%r_load_k",
        "%r_load_v",
        "%r_load_bar",
        "%r_pad_off",
        "%r_zero",
    ];
    if pair {
        u32s.extend(["%r_ctarank", "%r_peer", "%r_v_col_base", "%r_loaders", "%r_softmax_warps"]);
    }
    if persistent {
        u32s.extend([
            "%r_batch_total",
            "%r_batch_stride",
            "%r_table_cols",
            "%r_qs",
            "%r_q_phase",
            "%r_v_phase",
            "%r_o_empty_phase",
            "%r_qk_b",
            "%r_drain",
            "%r_pf_len",
            "%r_batch_next",
            "%r_pf_rem",
        ]);
        if spec.surface.cache.is_some_and(|cache| cache.sources) {
            u32s.push("%r_pf_src");
        }
    }
    if !in_regs {
        u32s.extend(["%r_chunk_i", "%r_chunk_kv", "%r_p_tmem_col"]);
    }
    if split_kv_3k2v {
        u32s.extend(["%r_v_stage", "%r_v_phase"]);
    }
    if skip_bits {
        u32s.extend([
            "%r_inflight",
            "%r_bt_w0",
            "%r_bt_sh",
            "%r_bt_any",
            "%r_bt_q",
            "%r_bt_t",
            "%r_bt_prev",
            "%r_bt_next",
            "%r_bt_v",
            "%r_bt_bal",
            "%r_bt_kv",
        ]);
    }
    if fwd_sparse_meta {
        u32s.extend([
            "%r_bt_s0_0",
            "%r_bt_s0_1",
            "%r_bt_s1_0",
            "%r_bt_s1_1",
            "%r_bt_s2_0",
            "%r_bt_s2_1",
            "%r_bt_s3_0",
            "%r_bt_s3_1",
            "%r_sm_stage",
            "%r_sm_phase",
            "%r_vm_lo",
            "%r_vm_hi",
            "%r_vm_t",
            "%r_vm0",
            "%r_vm1",
            "%r_kv_uni_doc",
        ]);
    }
    let b16s: Vec<String> = if matches!(spec.dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2) {
        (0..8).map(|i| format!("%h_p{i}")).collect()
    } else {
        Vec::new()
    };
    u32s.extend(["%r_q_r0", "%r_ph0bar", "%r_oslot", "%r_otile"]);
    let mut u64s = vec!["%rd_smem", "%rd_tmap_q", "%rd_tmap_k", "%rd_tmap_v", "%rd_tmp", "%rd_lse", "%rd_out", "%rd_off", "%rd_peer_bar"];
    if skip_bits {
        u64s.extend(["%rd_bt_wstride", "%rd_bt_cur", "%rd_bt_tmp"]);
    }
    if persistent {
        u64s.extend(["%rd_kv_lens_base", "%rd_pages_base", "%rd_sources_base", "%rd_o_base"]);
    }
    if can_stage_coalesced_o {
        u64s.extend(["%rd_co_ooff", "%rd_co_out0", "%rd_co_out1", "%rd_co_out2", "%rd_co_out3"]);
    }
    if co_gate_4x {
        u64s.extend(["%rd_co_gbase", "%rd_co_goff"]);
    }
    let mut reg_decls = surface::surface_registers(spec, &["0"]);
    if surface::key_terms_ahead(spec) {
        let words = if in_regs { spec.bit_words() } else { 1 };
        let terms: Vec<String> = ["%r_kb_at".to_string(), "%r_kb_col".into()].into_iter().chain((0..words).map(|w| format!("%r_kb{w}"))).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &terms.iter().map(String::as_str).collect::<Vec<_>>()));
    }
    reg_decls.extend(key_load_registers(
        spec,
        page_prefetch,
        &[preds.as_slice(), u32s.as_slice(), u64s.as_slice()].concat(),
    ));
    reg_decls.extend(value_part_registers(spec));
    reg_decls.extend(packed_q_tail_registers(spec));
    reg_decls.extend(empty_fwd_registers(fast_empty));
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::U16, &["%rh_mcast"]),
        PtxRegDecl::bank(PtxType::B32, "%r_p", p_bank + 1),
    ]);
    if co_gate_4x {
        reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%r_co_g", 16));
    }
    reg_decls.extend([
        // `tcgen05.mma` takes its tensor-memory addresses in `.b32` registers.
        PtxRegDecl::named(
            PtxType::B32,
            &["%r_tmem", "%r_idesc_qk", "%r_idesc_pv", "%r_ballot", "%r_warp_act", "%r_mma_col", "%r_mma_a", "%r_mma_out"],
        ),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(
            PtxType::B64,
            &[
                "%rd_desc_q", "%rd_desc_k", "%rd_desc_v",
                "%rd_s_eff2", "%rd_tmp2", "%rd_rsum0", "%rd_rsum1",
                "%rd_v0", "%rd_v1", "%rd_v2", "%rd_v3",
            ],
        ),
        PtxRegDecl::named(PtxType::U64, &u64s),
        PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_o", 16),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_scale",
                "%f_s_eff",
                "%f_cap",
                "%f_m",
                "%f_l",
                "%f_l_safe",
                "%f_tmp",
                "%f_row_max",
                "%f_rmax1",
                "%f_rmax2",
                "%f_rmax3",
                "%f_row_sum",
                "%f_rsum1",
                "%f_rsum2",
                "%f_rsum3",
                "%f_m_new",
                "%f_alpha",
                "%f_inv_l",
                "%f_log_l",
                "%f_lse",
            ],
        ),
    ]);
    if !b16s.is_empty() {
        let names: Vec<&str> = b16s.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::B16, &names));
    }
    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, false),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(if two_cta_resident { 2 } else { 1 }),
            reqnctapercluster,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls,
        body: body.into(),
    }
}

/// Packs 16 probabilities `%f_s{base}..` into the `%r_p` words from `word` on, `32 / bits` a word with the lowest key in the
/// low bits, as tensor memory holds an A operand (PTX ISA 9.7.18.10.4). Returns the words.
fn emit_pack_p(body: &mut Vec<String>, dtype: MmaDType, base: u32, word: u32) -> u32 {
    match dtype {
        MmaDType::Bf16 | MmaDType::F16 => {
            let op = if dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
            for i in 0..8 {
                body.push(format!("{op} %r_p{}, %f_s{}, %f_s{};", word + i, base + 2 * i + 1, base + 2 * i));
            }
            8
        }
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
            let op = if dtype == MmaDType::F8E4M3 { "cvt.rn.satfinite.e4m3x2.f32" } else { "cvt.rn.satfinite.e5m2x2.f32" };
            for i in 0..8 {
                body.push(format!("{op} %h_p{i}, %f_s{}, %f_s{};", base + 2 * i + 1, base + 2 * i));
            }
            for i in 0..4 {
                body.push(format!("mov.b32 %r_p{}, {{%h_p{}, %h_p{}}};", word + i, 2 * i, 2 * i + 1));
            }
            4
        }
        MmaDType::Tf32 | MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
    }
}

/// Reverses causal Q-tile launch order so the longest (bottom) query tiles launch first and hide wave tails.
fn emit_causal_q_reverse(body: &mut Vec<String>, spec: &AttentionCodegenSpec, q_naxis: &str) {
    if spec.walk_mask() == AttentionMask::Causal && spec.packed_heads == 1 {
        body.extend([
            format!("mov.u32 %r_q_last, {q_naxis};"),
            "sub.u32 %r_q_last, %r_q_last, 1;".into(),
            "sub.u32 %r_bid_q, %r_q_last, %r_bid_q;".into(),
        ]);
    }
}

/// Shared prologue for 2-row forward kernels (Hopper WGMMA and `mma.sync`): PDL wait, CTA/lane setup,
/// causal global longest-first remap (or per-head Q reversal), query-block origin, sequence extents,
/// and effective softmax scale. Returns whether `(%r_cg_y, %r_cg_z)` holds remapped `(y, z)` coordinates.
fn emit_two_row_fwd_prologue(body: &mut Vec<String>, spec: &AttentionCodegenSpec, extra_lane: &[&str]) -> bool {
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    let causal_remap = can_causal_fwd_grid_remap(spec);
    body.extend(["mov.u32 %r_tid, %tid.x;".into(), "ld.param.u32 %r_seq_kv, [seq_kv];".into()]);
    if causal_remap {
        surface::emit_causal_tile_outer_remap_banded(
            body,
            1,
            fwd_packed_groups(spec),
            true,
            "%r_bid_q",
            fwd_causal_l2_band(spec),
        );
    } else {
        let (q_axis, q_naxis) = if spec.swaps_decode_grid() { ("%ctaid.y", "%nctaid.y") } else { ("%ctaid.x", "%nctaid.x") };
        body.push(format!("mov.u32 %r_bid_q, {q_axis};"));
        emit_causal_q_reverse(body, spec, q_naxis);
    }
    if spec.packed_heads <= 1 {
        body.push(format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {};", spec.block_q));
    }
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.extend(extra_lane.iter().map(|&s| s.to_string()));
    body.extend([
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        "setp.gt.f32 %p_pos_scale, %f_scale, 0f00000000;".into(),
        "selp.f32 %f_s_eff, %f_scale, 0f3f800000, %p_pos_scale;".into(),
    ]);
    causal_remap
}

/// Shared F32/B32 register declarations for 2-row forward attention kernels (Hopper WGMMA and `mma.sync`).
fn two_row_fwd_f32_regs() -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_scale", "%f_s_eff", "%f_cap", "%f_m0", "%f_l0", "%f_m1", "%f_l1",
                "%f_l_safe", "%f_tmp", "%f_row_max0", "%f_row_max1", "%f_row_sum0", "%f_row_sum1",
                "%f_shfl", "%f_m0_new", "%f_m1_new", "%f_alpha0", "%f_alpha1",
                "%f_inv_l0", "%f_inv_l1", "%f_out", "%f_log_l", "%f_lse",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%r_ballot"]),
    ]
}

/// Emits the standard PDL launch-dependents epilogue tail (with optional barrier instruction) before `ret;`.
pub(crate) fn emit_pdl_exit(body: &mut Vec<String>, uses_pdl: bool, sync: Option<&str>) {
    if uses_pdl {
        if let Some(bar) = sync {
            body.push(bar.into());
        }
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
}

/// Single source of truth for whether a Hopper WGMMA forward kernel overlaps `QK_t` with `PV_{t-1}`
/// (shared between `build_hopper_wgmma_attn_kernel` and `cost.rs`): requires stage headroom (`stages >= 3`
/// or `values_ring && stages >= 2`) and derives consumer register headroom from the same
/// [`plan::hopper_fwd_consumer_regs_fit`] budget that governs Hopper forward admissibility.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hopper_fwd_overlapped(
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    block_kv: u32,
    value_cols: u32,
    stages: u32,
    values_ring: bool,
    consumer_wgs: u32,
) -> bool {
    if family != NvidiaIsaFamily::HopperWgmmaTma || !(stages >= 3 || (values_ring && stages >= 2)) {
        return false;
    }
    plan::hopper_fwd_consumer_regs_fit(
        consumer_wgs,
        block_kv,
        value_cols,
        hopper_probability_words(dtype, block_kv),
    )
}

/// Hopper (`sm_90a`): warp-specialized `setmaxnreg` + TMA Q/K/V ring + `wgmma.mma_async` QK
/// (SS K-major) -> full-tile 2-row online softmax -> register-resident RS-mode `PV` WGMMA
/// (MN-major `V` with `imm-trans-b = 1`, zero SMEM `P` staging). Every 64 rows of queries have a warpgroup, and all of
/// them share the keys and values the first warpgroup loads: while one computes its softmax, another multiplies.
fn build_hopper_wgmma_attn_kernel(spec: &AttentionCodegenSpec, threads_per_block: u32) -> PtxKernel {
    let raw_q_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_q * spec.head_cols())
        .unwrap_or(0);
    let q_tx_bytes = spec
        .dtype
        .checked_tile_bytes(spec.valid_q_rows() * spec.head_cols())
        .unwrap_or(0);
    let q_bytes = align_up(raw_q_bytes, 1024);
    let kv_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * spec.head_cols())
        .unwrap_or(0);
    // The CTA's part of the values (`value_parts`), a tile of its own unless it reads them from the keys' tile.
    let part = spec.value_part();
    let shares = spec.values_share_keys();
    let v_tile_bytes = if shares { 0 } else { spec.dtype.checked_tile_bytes(spec.block_kv * part).unwrap_or(0) };
    let kv_stage_stride = align_up(kv_tile_bytes + v_tile_bytes, 1024);
    // Values with a tile of their own that no cache of codes converts take a ring of their own at two stages
    // (`plan::hopper_values_ring`): each stage's values a full and an empty barrier beside its keys', `values_bars` past
    // them, so that its keys are free once scored and its values once multiplied. Barriers (`plan::ring_barrier_bytes` a
    // stage), then 8 bytes a warp for the spans' reach, then the stages' keys where the walk skips the tiles its bits
    // leave empty.
    let (local_dv, staged) = (if shares { 0 } else { part }, spec.surface.staged_key_bytes(spec.head_dim, spec.value_dim));
    let values_ring = hopper_values_ring(NvidiaIsaFamily::HopperWgmmaTma, local_dv, staged, spec.stages);
    let values_bars = spec.stages * 16;
    let slots_off = 8 + spec.stages * ring_barrier_bytes(NvidiaIsaFamily::HopperWgmmaTma, local_dv, staged, spec.stages);
    let consumers = spec.block_q / 64;
    let value_wgs = spec.value_warpgroups();
    let consumer_wgs = value_wgs.unwrap_or(consumers);
    let (prod_dec_regs, cons_inc_regs) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let wgmma_n = spec.block_kv;
    let o_n = part;
    let s_groups = (wgmma_n / 8).max(2);
    let s_regs = s_groups * 4;
    let o_regs = (o_n / 2).max(4);
    let o_groups = o_regs / 4;
    let p_regs = hopper_probability_words(spec.dtype, spec.block_kv);
    let overlapped = hopper_fwd_overlapped(
        NvidiaIsaFamily::HopperWgmmaTma,
        spec.dtype,
        spec.block_kv,
        spec.value_cols(),
        spec.stages,
        values_ring,
        consumer_wgs,
    );
    let rounds = spec.surface.rounds.is_some();
    // A cache's rows that no box of a tensor map places come one at a time, by the producer's first warp.
    let gathers = spec.gathers_keys();
    let skip_bits = spec.surface.spans.is_some_and(|s| s.bits)
        && !spec.surface.fill
        && !rounds
        && spec.surface.codes().is_none()
        && !gathers
        && spec.block_kv.is_multiple_of(32);
    let stage_kv_off = align_up(slots_off + 8 * threads_per_block / 32, 4);
    let mut header_end = stage_kv_off + if skip_bits { 4 * spec.stages } else { 0 };
    let pingpong = consumers == 2
        && overlapped
        && value_wgs.is_none()
        && !rounds
        && !skip_bits
        && spec.head_cols() <= 128
        && part <= 128;
    let pp_bar0 = align_up(header_end, 8);
    let pp_bar1 = pp_bar0 + 8;
    if pingpong {
        header_end = pp_bar1 + 8;
    }
    // Cache per-stage `key_ids` + `(tile_doc_id, tile_doc_uniform)` in the unused `[header_end .. 1024)` SMEM
    // padding (8-byte aligned for `ld/st.shared.v2.u32`) so packed-document tiles hit the unmasked fast path
    // on uniform-doc tiles and read 2-wide SMEM pairs on boundaries (zero extra SMEM, zero global `ptr_key_ids`
    // loads inside consumer softmax).
    let kids_off = align_up(header_end, 8);
    let kids_stride = 4 * spec.block_kv + 8;
    let cache_fwd_key_ids = spec.surface.spans.is_some_and(|s| s.ids && !s.bits)
        && !spec.varying_key_ids()
        && !gathers
        && spec.surface.codes().is_none()
        && !rounds
        && spec.block_kv <= 128
        && spec.block_kv.is_multiple_of(32)
        && kids_off + spec.stages * kids_stride <= 1024;
    if cache_fwd_key_ids {
        header_end = kids_off + spec.stages * kids_stride;
    }
    let q_off = align_up(header_end, 1024);
    let kv_base = q_off + q_bytes;
    // A cache of codes lands each stage's codes past the stages' tiles (`codes`), which the producer's first warp takes
    // into them.
    let codes = codes::CodeStage::of(spec, kv_base + spec.stages * kv_stage_stride);
    let (lbo, sbo) = swizzle_lbo_sbo(spec.swizzle);
    let desc_base = encode_smem_matrix_desc(0, lbo, sbo, 0, spec.swizzle);
    // `V` is loaded `[block_kv, part]` (MN-major: `N = part` contiguous, `K = block_kv` strided), so `PV` WGMMA uses
    // `imm-trans-b = 1` with MN-major LBO/SBO spanning multi-atom `N`; the keys' tile lays its part out alike.
    let v_swz = effective_local_swizzle(spec.dtype, part, spec.swizzle);
    let (v_lbo, v_sbo) = swizzle_mn_major_lbo_sbo(v_swz, spec.block_kv);
    let desc_v_base = encode_smem_matrix_desc(0, v_lbo, v_sbo, 0, v_swz);
    let wk = spec.dtype.wgmma_k();
    let qk_steps = (spec.head_cols() / wk).max(1);
    let pv_steps = (spec.block_kv / wk).max(1);
    let qk_atom = crate::codegen::cute::MmaAtom::wgmma(crate::codegen::cute::mma_operand_type(spec.dtype), wgmma_n, wk);
    let pv_atom = crate::codegen::cute::MmaAtom::wgmma(crate::codegen::cute::mma_operand_type(spec.dtype), o_n, wk);
    // Where the CTA takes every part of its values (`value_warpgroups`), the warpgroup that scores each 64 rows multiplies
    // by the first part and hands their probabilities to one for each other part through a slot past the ring
    // (`probability_slot_bytes`), whose two barriers end it: the probabilities are in it, and the other parts took them.
    let slot_bytes = probability_slot_bytes(spec.dtype, spec.block_kv).unwrap_or(0);
    let slots_at = kv_base + spec.stages * kv_stage_stride;
    let slot_rows_at = p_regs * 512;
    let slot_full_at = slot_rows_at + 1024;
    let d_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_cols());

    let mut body: Vec<String> = Vec::new();
    let causal_remap = emit_two_row_fwd_prologue(&mut body, spec, &["shr.u32 %r_wg, %r_tid, 7;"]);
    emit_tma_fwd_sources_and_heads(&mut body, spec, causal_remap);
    surface::emit_surface_setup(&mut body, spec);
    emit_shared_values_offset(&mut body, spec, &cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, spec.block_kv, true)));
    let fast_empty = can_fast_empty_fwd(spec, false);
    if fast_empty {
        body.extend([
            "setp.eq.u32 %p_done, %r_seq_kv, 0;".into(),
            "@%p_done bra L_H_EMPTY_CTA;".into(),
        ]);
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
    emit_kv_loop_bounds(&mut body, spec, threads_per_block, slots_off);
    if fast_empty {
        body.extend([
            "setp.ge.u32 %p_done, %r_kv, %r_kv_end;".into(),
            "@%p_done bra L_H_EMPTY_CTA;".into(),
        ]);
    }
    if spec.softcap {
        // Fold `log2(e)` into `%f_cap` once in the prologue so `(s * log2e) / (cap * log2e) == s / cap`
        // and `tanh(s / cap) * (cap * log2e)` directly feeds `ex2.approx.f32` with zero inner-loop tax.
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
    }
    body.extend([
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + 0], 1;".into(),
    ]);
    let empty_bar_base = 8 + spec.stages * 8;
    for s in 0..spec.stages {
        let full_off = 8 + s * 8;
        let empty_off = empty_bar_base + s * 8;
        let stage_bars = [full_off, empty_off].into_iter();
        let bars = if values_ring { stage_bars.clone().chain(stage_bars.map(|at| at + values_bars)).collect() } else { stage_bars.collect::<Vec<_>>() };
        for (k, at) in bars.into_iter().enumerate() {
            let count = if k % 2 == 0 { if gathers { 32 } else { 1 } } else { 128 * consumer_wgs };
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {at}], {count};"));
        }
    }
    if let Some(wgs) = value_wgs {
        for r in 0..consumers {
            let full = slots_at + r * slot_bytes + slot_full_at;
            body.extend([
                format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {full}], 128;"),
                format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {};", full + 8, 128 * (wgs / consumers - 1)),
            ]);
        }
    }
    if pingpong {
        body.extend([
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {pp_bar0}], 128;"),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {pp_bar1}], 128;"),
        ]);
    }
    emit_zero_packed_q_tail(&mut body, spec, q_off, threads_per_block);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
    ]);
    // A call that rounds its probabilities walks the keys twice (`surface::emit_double_walk`): both loops then run on the
    // walk's coordinate, from which each tile's keys' position and whether it is the first walk's (`%p_peak`) follow.
    surface::emit_double_walk(&mut body, spec);
    let walk = if rounds { "%r_walk" } else { "%r_kv" };
    let walk_start = |body: &mut Vec<String>| {
        if rounds {
            body.push("mov.u32 %r_walk, %r_kv;".into());
        }
    };
    let walk_position = |body: &mut Vec<String>| {
        if rounds {
            surface::emit_walk_position(body, "%r_walk", "%r_kv");
        }
    };
    body.extend([
        "setp.eq.u32 %p_prod, %r_wg, 0;".into(),
        "@!%p_prod bra L_H_CONSUMER;".into(),
        // Producer warpgroup (`wg == 0`): shed registers (`setmaxnreg.dec`), immediately retire all
        // non-issuer threads (`tid != 0`) so delayed producer warps can never stall on a recycled
        // `empty_bar` parity, then let thread 0 issue TMA Q once and drive the `stages`-deep KV ring.
        // Exits cleanly via `L_H_PROD_EXIT: ret;` with zero control-flow rejoin into consumer.
        format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"),
    ]);
    // Thread 0 loads by TMA; the first warp gathers a cache's rows, scans `spans.bits`, or caches `key_ids`.
    body.extend(["setp.lt.u32 %p_prod, %r_tid, 32;".into(), "@!%p_prod bra L_H_PROD_EXIT;".into()]);
    if gathers || skip_bits || cache_fwd_key_ids {
        emit_elected_tma_issue(&mut body, "%p_prod", "L_H_Q_DONE", true, |body| {
            body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + 0], {q_tx_bytes};"));
            emit_query_tile(body, spec, "%r_q_addr", "%r_q_row_base", "%r_smem32 + 0", spec.block_q);
        });
    } else {
        body.extend([
            "elect.sync _|%p_prod, 0xffffffff;".into(),
            "@!%p_prod bra L_H_PROD_EXIT;".into(),
            format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + 0], {q_tx_bytes};"),
        ]);
        emit_query_tile(&mut body, spec, "%r_q_addr", "%r_q_row_base", "%r_smem32 + 0", spec.block_q);
    }
    let hopper_page_prefetch = if !gathers && !cache_fwd_key_ids && codes.is_none() {
        key_tile_page_prefetch(
            spec,
            spec.block_kv,
            prod_dec_regs,
            loader_live_regs(false, values_ring, rounds, false),
            true,
        )
    } else {
        KeyPagePrefetch::None
    };
    body.extend([
        "mov.u32 %r_iter, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_phase, 0;".into(),
    ]);
    emit_key_tile_prefetch_init(&mut body, hopper_page_prefetch);
    if codes.is_some() {
        body.push("setp.ne.u32 %p_cc_pending, %r_lane, %r_lane;".into());
    }
    walk_start(&mut body);
    body.extend([
        "L_H_PROD_LOOP:".into(),
        format!("setp.ge.u32 %p_done, {walk}, %r_kv_end;"),
        format!(
            "@%p_done bra {};",
            if codes.is_some() {
                "L_H_PROD_DRAIN"
            } else if skip_bits {
                "L_H_PROD_SENTINEL"
            } else {
                "L_H_PROD_EXIT"
            }
        ),
    ]);
    walk_position(&mut body);
    if skip_bits {
        emit_fwd_check_kv_tile_bits(&mut body, spec, "%r_q_row_base", "%r_kv", spec.tile_tokens(), "%p_bt_any", false);
        body.extend([
            "@!%p_bt_any bra L_H_PROD_SKIP;".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "elect.sync _|%p_prod, 0xffffffff;".into(),
            "@!%p_prod bra L_H_PROD_AFTER_TMA;".into(),
        ]);
    }
    body.extend([
        "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_empty_bar, %r_kv_bar, {empty_bar_base};"),
        "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
    ]);
    if values_ring {
        body.extend([
            format!("add.u32 %r_vfull_bar, %r_kv_bar, {values_bars};"),
            format!("add.u32 %r_vempty_bar, %r_empty_bar, {values_bars};"),
        ]);
    }
    emit_key_tile_prefetch(&mut body, spec, "%r_kv", hopper_page_prefetch);
    // A stage of codes lands in its own area, and only its conversion into the tiles waits (`emit_code_stage_end`).
    // Inside the tile loop `%r_iter < walked_tiles()`, so a tile refills a stage only when `walked_tiles() > stages`;
    // the post-loop `skip_bits` sentinel pushes one extra entry, so it refills when `walked_tiles() >= stages`.
    let tile_refills = spec.walked_tiles() > spec.stages;
    let sentinel_refills = skip_bits && spec.walked_tiles() >= spec.stages;
    if tile_refills && codes.is_none() {
        body.extend([
            format!("setp.lt.u32 %p_prefill, %r_iter, {};", spec.stages),
            "@%p_prefill bra L_H_PROD_ISSUE;".into(),
            "L_H_SPIN_EMPTY:".into(),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_empty_bar], %r_phase;".into(),
            "@!%p_arr bra L_H_SPIN_EMPTY;".into(),
        ]);
        // The products read the stage through the async proxy; gathered copies write it through the generic one.
        if gathers {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("L_H_PROD_ISSUE:".into());
    }
    if cache_fwd_key_ids {
        // Producer warp 0 cooperatively loads this stage's `block_kv` key doc IDs into header SMEM, reduces
        // `(min, max)` across all 32 lanes to detect uniform-doc tiles, and warp-syncs before lane 0 arrives on
        // `mbarrier.arrive.expect_tx.release.cta`.
        body.extend([
            format!("mad.lo.u32 %r_kids_stage, %r_stage, {kids_stride}, %r_smem32;"),
            format!("add.u32 %r_kids_stage, %r_kids_stage, {kids_off};"),
            "shl.b32 %r_sf_a, %r_lane, 2;".into(),
            "add.u32 %r_sf_a, %r_kids_stage, %r_sf_a;".into(),
        ]);
        for chunk in 0..spec.block_kv / 32 {
            let off_elems = chunk * 32;
            body.push("add.u32 %r_sf_kid, %r_kv, %r_lane;".into());
            if off_elems > 0 {
                body.push(format!("add.u32 %r_sf_kid, %r_sf_kid, {off_elems};"));
            }
            body.extend([
                "min.u32 %r_sf_kid, %r_sf_kid, %r_sf_kv_last;".into(),
                "mul.wide.u32 %rd_sf, %r_sf_kid, 4;".into(),
                "add.u64 %rd_sf_ptr, %rd_sf_kids, %rd_sf;".into(),
                "ld.global.u32 %r_sf_kid, [%rd_sf_ptr];".into(),
                format!("st.shared.u32 [%r_sf_a + {}], %r_sf_kid;", off_elems * 4),
            ]);
            if chunk == 0 {
                body.extend([
                    "mov.u32 %r_kid_doc, %r_sf_kid;".into(),
                    "mov.u32 %r_kid_max, %r_sf_kid;".into(),
                ]);
            } else {
                body.extend([
                    "min.s32 %r_kid_doc, %r_kid_doc, %r_sf_kid;".into(),
                    "max.s32 %r_kid_max, %r_kid_max, %r_sf_kid;".into(),
                ]);
            }
        }
        for delta in [16u32, 8, 4, 2, 1] {
            body.extend([
                format!("shfl.sync.bfly.b32 %r_sf_a, %r_kid_doc, {delta}, 31, 0xffffffff;"),
                "min.s32 %r_kid_doc, %r_kid_doc, %r_sf_a;".into(),
                format!("shfl.sync.bfly.b32 %r_sf_a, %r_kid_max, {delta}, 31, 0xffffffff;"),
                "max.s32 %r_kid_max, %r_kid_max, %r_sf_a;".into(),
            ]);
        }
        body.extend([
            "setp.eq.u32 %p_prod, %r_lane, 0;".into(),
            "setp.eq.s32 %p_m2, %r_kid_doc, %r_kid_max;".into(),
            "selp.u32 %r_kid_uni, 1, 0, %p_m2;".into(),
            format!(
                "@%p_prod st.shared.v2.u32 [%r_kids_stage + {}], {{%r_kid_doc, %r_kid_uni}};",
                4 * spec.block_kv
            ),
            "bar.warp.sync 0xffffffff;".into(),
            "elect.sync _|%p_prod, 0xffffffff;".into(),
            "@!%p_prod bra L_H_PROD_AFTER_TMA;".into(),
        ]);
    }
    body.extend([
        format!("mad.lo.u32 %r_k_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
        values_at(spec, "%r_v_addr", "%r_k_addr", kv_tile_bytes),
    ]);
    // The first walk loads the keys alone.
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    let k_row_bytes = elem * spec.head_dim;
    let (v_src, v_row_bytes) = if spec.surface.values_in_key { ("%rd_k", k_row_bytes) } else { ("%rd_v", elem * spec.value_dim) };
    let k_layout = cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, spec.block_kv, true));
    let v_layout = cute_spec_layout(spec, (part, v_swz, spec.block_kv, true));
    // The stage's keys, which its consumers read once it lands: where the walk skips tiles, theirs is not the next.
    if skip_bits {
        body.extend([
            "shl.b32 %r_bt_t, %r_stage, 2;".into(),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            format!("st.shared.u32 [%r_bt_t + {stage_kv_off}], %r_kv;"),
        ]);
    }
    if let Some(codes) = &codes {
        // This stage's codes as a group of copies, then the stage before's, landed, into its tiles (`emit_code_stage_end`).
        // The lanes' reads of the area when they last took it into its tiles come before their copies into it now.
        body.push("bar.warp.sync 0xffffffff;".into());
        codes.emit_area(&mut body, "%r_cc_area", "%r_iter", "%r_smem32");
        codes::emit_code_gather(&mut body, spec, codes, "%r_cc_area", ("%r_kv", spec.block_kv), ("%r_lane", 32), "H");
        emit_code_pending(&mut body, spec, codes, (&k_layout, &v_layout), spec.block_kv, "H");
        body.extend([
            "mov.u32 %r_cc_pend_k, %r_k_addr;".into(),
            "mov.u32 %r_cc_pend_v, %r_v_addr;".into(),
            "mov.u32 %r_cc_pend_bar, %r_kv_bar;".into(),
            format!("setp.ge.u32 %p_cc_pend_refill, %r_iter, {};", spec.stages),
            "mov.u32 %r_cc_pend_ebar, %r_empty_bar;".into(),
            "mov.u32 %r_cc_pend_epar, %r_phase;".into(),
        ]);
    } else if gathers {
        emit_key_gather(
            &mut body,
            spec,
            ("%r_k_addr", "%rd_k".into(), k_row_bytes),
            &k_layout,
            ("%r_kv", spec.block_kv),
            ("%r_lane", 32),
            "H_K",
        );
        // The keys of a ring of their own land on their barrier apart from the values.
        if values_ring {
            body.push("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_kv_bar];".into());
        }
    } else if values_ring {
        body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], {kv_tile_bytes};"));
        emit_key_tile_with_mode(&mut body, spec, ("%r_k_addr", "%rd_tmap_k", "%r_kv_bar"), (spec.head_cols(), spec.swizzle), (spec.block_kv, spec.block_kv), "%r_kv", None, false, hopper_page_prefetch, "HK");
    } else {
        if rounds {
            body.extend([
                format!("selp.u32 %r_peak_tx, {kv_tile_bytes}, {}, %p_peak;", kv_tile_bytes + v_tile_bytes),
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], %r_peak_tx;".into(),
            ]);
        } else {
            body.push(format!(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], {};",
                kv_tile_bytes + v_tile_bytes
            ));
        }
        emit_key_tile_with_mode(&mut body, spec, ("%r_k_addr", "%rd_tmap_k", "%r_kv_bar"), (spec.head_cols(), spec.swizzle), (spec.block_kv, spec.block_kv), "%r_kv", None, false, hopper_page_prefetch, "HK");
    }
    // The values of a ring of their own wait for their stage apart from the keys; a tile of the first walk has none, and
    // its stage's values' barrier completes bare, so that both rings take every tile.
    if values_ring {
        if tile_refills {
            body.extend([
                format!("setp.lt.u32 %p_prefill, %r_iter, {};", spec.stages),
                "@%p_prefill bra L_H_PROD_V;".into(),
                "L_H_SPIN_VEMPTY:".into(),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_vempty_bar], %r_phase;".into(),
                "@!%p_arr bra L_H_SPIN_VEMPTY;".into(),
            ]);
            if gathers {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("L_H_PROD_V:".into());
        }
        if rounds && !gathers {
            body.extend([
                "@%p_peak mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_vfull_bar];".into(),
                "@%p_peak bra L_H_PROD_NEXT;".into(),
            ]);
        } else if rounds {
            body.push("@%p_peak bra L_H_PROD_NEXT;".into());
        }
        if gathers {
            let v_src = emit_values_source(&mut body, spec, v_src);
            emit_key_gather(&mut body, spec, ("%r_v_addr", v_src, v_row_bytes), &v_layout, ("%r_kv", spec.block_kv), ("%r_lane", 32), "H_V");
        } else {
            body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_vfull_bar], {v_tile_bytes};"));
            emit_key_tile_with_mode(&mut body, spec, ("%r_v_addr", "%rd_tmap_v", "%r_vfull_bar"), (part, v_swz), (spec.block_kv, spec.block_kv), "%r_kv", values_columns(spec), false, hopper_page_prefetch, "HV");
        }
    } else if rounds {
        body.push("@%p_peak bra L_H_PROD_NEXT;".into());
    }
    if codes.is_some() || shares || values_ring {
    } else if gathers {
        let v_src = emit_values_source(&mut body, spec, v_src);
        emit_key_gather(
            &mut body,
            spec,
            ("%r_v_addr", v_src, v_row_bytes),
            &v_layout,
            ("%r_kv", spec.block_kv),
            ("%r_lane", 32),
            "H_V",
        );
    } else {
        emit_key_tile_with_mode(&mut body, spec, ("%r_v_addr", "%rd_tmap_v", "%r_kv_bar"), (part, v_swz), (spec.block_kv, spec.block_kv), "%r_kv", values_columns(spec), false, hopper_page_prefetch, "HV");
    }
    body.push("L_H_PROD_NEXT:".into());
    if gathers && codes.is_none() {
        let landed = if values_ring { "%r_vfull_bar" } else { "%r_kv_bar" };
        body.push(format!("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{landed}];"));
    }
    if skip_bits || cache_fwd_key_ids {
        body.extend([
            "L_H_PROD_AFTER_TMA:".into(),
            "bar.warp.sync 0xffffffff;".into(),
        ]);
    }
    if spec.stages == 1 {
        body.extend([
            "setp.ge.u32 %p_not_pre, %r_iter, 1;".into(),
            "@%p_not_pre xor.b32 %r_phase, %r_phase, 1;".into(),
        ]);
    } else {
        body.extend([
            "add.u32 %r_stage, %r_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
            "@%p_wrap mov.u32 %r_stage, 0;".into(),
            format!("setp.ge.u32 %p_not_pre, %r_iter, {};", spec.stages),
            "and.pred %p_flip, %p_wrap, %p_not_pre;".into(),
            "@%p_flip xor.b32 %r_phase, %r_phase, 1;".into(),
        ]);
    }
    body.push("add.u32 %r_iter, %r_iter, 1;".into());
    if skip_bits {
        body.push("L_H_PROD_SKIP:".into());
    }
    body.extend([
        format!("add.u32 {walk}, {walk}, {};", spec.block_kv),
        "bra L_H_PROD_LOOP;".into(),
    ]);
    if skip_bits {
        body.extend([
            "L_H_PROD_SENTINEL:".into(),
            "@!%p_w0 bra L_H_PROD_EXIT;".into(),
            "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_empty_bar, %r_kv_bar, {empty_bar_base};"),
            "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
        ]);
        if sentinel_refills {
            body.extend([
                format!("setp.lt.u32 %p_prefill, %r_iter, {};", spec.stages),
                "@%p_prefill bra L_H_PROD_SENT_WR;".into(),
                "L_H_SPIN_SENT_EMPTY:".into(),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_empty_bar], %r_phase;".into(),
                "@!%p_arr bra L_H_SPIN_SENT_EMPTY;".into(),
                "L_H_PROD_SENT_WR:".into(),
            ]);
        }
        body.extend([
            "shl.b32 %r_bt_t, %r_stage, 2;".into(),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            format!("st.shared.u32 [%r_bt_t + {stage_kv_off}], 0xFFFFFFFF;"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_kv_bar];".into(),
            "bra L_H_PROD_EXIT;".into(),
        ]);
    }
    // The last stage of codes, once its copies land.
    if let Some(codes) = &codes {
        body.extend(["L_H_PROD_DRAIN:".into(), "@!%p_cc_pending bra L_H_PROD_EXIT;".into()]);
        crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
        emit_code_stage_end(&mut body, spec, codes, (&k_layout, &v_layout), spec.block_kv, tile_refills, "H_DRAIN");
    }
    body.extend([
        "L_H_PROD_EXIT:".into(),
        "ret;".into(),
        // Consumer warpgroup (`wg == 1`): claim derived launch-pool registers (`setmaxnreg.inc`),
        // wait on Q TMA once, then pipeline WGMMA `QK^T` -> online softmax -> RS `PV` across stages.
        "L_H_CONSUMER:".into(),
        format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"),
    ]);
    if value_wgs.is_some() {
        body.extend([format!("setp.gt.u32 %p_vwg, %r_wg, {consumers};"), "@%p_vwg bra L_HV;".into()]);
    }
    body.extend([
        "L_H_WAIT_Q:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_smem32 + 0], 0;".into(),
        "@!%p_arr bra L_H_WAIT_Q;".into(),
    ]);
    if spec.surface.query_prologue.is_some() {
        // All `4 * consumers` consumer warps cooperate across their 32 lanes over `spec.block_q` rows.
        body.extend([
            "sub.u32 %r_pl_w, %r_tid, 128;".into(),
            "shr.u32 %r_pl_w, %r_pl_w, 5;".into(),
            format!("add.u32 %r_pl_tile, %r_smem32, {q_off};"),
        ]);
        let tile = surface::QueryTile::Atoms { pitch: spec.block_q, swizzle: spec.swizzle };
        surface::emit_query_prologue(&mut body, spec, ("%r_pl_tile", tile), (spec.block_q, None, "%r_pl_w", 4 * consumers), "H");
        body.extend(["fence.proxy.async.shared::cta;".into(), format!("barrier.sync 1, {};", 128 * consumers)]);
    }
    // Consumer warpgroup row coordinates: wgmma Table-139 (`warp = (tid - 128) >> 5`, `group = lane >> 2`),
    // holding TWO independent rows of the tile per thread, the second 8 past the first (`emit_query_row`).
    body.extend([
        "and.b32 %r_cons_tid, %r_tid, 127;".into(),
        "shr.u32 %r_cons_warp, %r_cons_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_q_r0, %r_cons_warp, 16, %r_group;".into(),
    ]);
    if consumers > 1 {
        body.extend([
            "sub.u32 %r_local_q, %r_wg, 1;".into(),
            "mad.lo.u32 %r_q_r0, %r_local_q, 64, %r_q_r0;".into(),
            format!("mad.lo.u32 %r_q_addr, %r_local_q, {}, %r_q_addr;", 64 * d_atom_bytes),
        ]);
    }
    surface::emit_query_row(&mut body, spec, "0", "%r_q_r0");
    body.push("add.u32 %r_q_r1, %r_q_r0, 8;".into());
    surface::emit_query_row(&mut body, spec, "1", "%r_q_r1");
    if value_wgs.is_some() {
        emit_probability_slot(&mut body, (slots_at, slot_bytes), consumers);
    }
    // The warpgroup that scores 64 rows hands what the other parts take of a tile (or at the end, the rows' totals) once
    // they took the last: each thread its words, from its place among the 128.
    let hand_over = |body: &mut Vec<String>, words: &[(&str, &str)], tag: &str| {
        body.extend([
            "xor.b32 %r_p_wait, %r_p_phase, 1;".into(),
            format!("L_H_SLOT_FREE_{tag}:"),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_p_slot + {}], %r_p_wait;", slot_full_at + 8),
            format!("@!%p_arr bra L_H_SLOT_FREE_{tag};"),
        ]);
        for (op, operand) in words {
            body.push(format!("{op} {operand};"));
        }
        body.extend([
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_p_slot + {slot_full_at}];"),
            "xor.b32 %r_p_phase, %r_p_phase, 1;".into(),
        ]);
    };
    let probability_words = (0..pv_steps)
        .map(|j| {
            let regs = (0..4).map(|w| format!("%r_p{}", 4 * j + w)).collect::<Vec<_>>().join(", ");
            (j, regs)
        })
        .collect::<Vec<_>>();
    let tile_words = probability_words
        .iter()
        .map(|(j, regs)| ("st.shared.v4.b32".to_string(), format!("[%r_p_mine + {}], {{{regs}}}", j * 2048)))
        .chain([("st.shared.v2.f32".to_string(), "[%r_p_rows], {%f_alpha0, %f_alpha1}".to_string())])
        .collect::<Vec<_>>();
    let tile_words = tile_words.iter().map(|(op, operand)| (op.as_str(), operand.as_str())).collect::<Vec<_>>();
    // The barrier that frees a stage's values: the values' own on their ring, else the stage's.
    let values_empty = if values_ring { "%r_vempty_bar" } else { "%r_empty_bar" };
    // The wait for a stage's values, at `bar` in phase `phase`, where they have a ring of their own: the keys' wait took
    // the stage's otherwise.
    let wait_values = |body: &mut Vec<String>, (bar, phase): (&str, &str), tag: &str| {
        if values_ring {
            body.extend([
                format!("L_H_WAIT_V_{tag}:"),
                format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [{bar}], {phase};"),
                format!("@!%p_arr bra L_H_WAIT_V_{tag};"),
            ]);
            // Gathered rows came through the generic proxy; `wgmma` reads them through the async one.
            if gathers {
                body.push("fence.proxy.async.shared::cta;".into());
            }
        }
    };
    // A stage's keys are free once scored, on a ring of their own.
    let free_keys = |body: &mut Vec<String>| {
        if values_ring {
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into());
        }
    };
    emit_two_row_initial(&mut body, spec, o_groups, "L_H_INIT");
    surface::emit_span_row(&mut body, spec, "0", "%r_q_tok", "H0");
    surface::emit_span_row(&mut body, spec, "1", "%r_q_tok1", "H1");
    surface::emit_row_terms(&mut body, spec, "0");
    surface::emit_row_terms(&mut body, spec, "1");
    let skip_dead_warps = value_wgs.is_none() && !rounds && !spec.surface.fill;
    if skip_dead_warps {
        emit_warp_active_pred(&mut body, spec, &[("0", "%r_q_tok"), ("1", "%r_q_tok1")], None);
        if overlapped {
            for i in 0..p_regs {
                body.push(format!("mov.b32 %r_p{i}, 0;"));
            }
        }
    }
    body.extend([
        "mov.u32 %r_phase, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "setp.eq.u32 %p_first_kv, %r_tid, %r_tid;".into(),
    ]);
    if pingpong {
        body.extend([
            "mov.u32 %r_pp_par, 0;".into(),
            "setp.eq.u32 %p_pp_wg0, %r_local_q, 0;".into(),
            format!("add.u32 %r_pp_b0, %r_smem32, {pp_bar0};"),
            format!("add.u32 %r_pp_b1, %r_smem32, {pp_bar1};"),
            "selp.u32 %r_pp_wait, %r_pp_b1, %r_pp_b0, %p_pp_wg0;".into(),
            "selp.u32 %r_pp_sig, %r_pp_b0, %r_pp_b1, %p_pp_wg0;".into(),
        ]);
    }
    walk_start(&mut body);
    body.push("L_H_KV_LOOP:".into());
    if !skip_bits {
        body.extend([
            format!("setp.ge.u32 %p_done, {walk}, %r_kv_end;"),
            format!("@%p_done bra {};", if overlapped { "L_H_TAIL" } else { "L_H_EXIT" }),
        ]);
        walk_position(&mut body);
    }
    body.extend([
        format!("mad.lo.u32 %r_k_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
        values_at(spec, "%r_v_addr", "%r_k_addr", kv_tile_bytes),
        "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_empty_bar, %r_kv_bar, {empty_bar_base};"),
        "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
    ]);
    if values_ring {
        body.extend([
            format!("add.u32 %r_vfull_bar, %r_kv_bar, {values_bars};"),
            format!("add.u32 %r_vempty_bar, %r_empty_bar, {values_bars};"),
        ]);
    }
    body.extend([
        "L_H_WAIT:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_kv_bar], %r_phase;".into(),
        "@!%p_arr bra L_H_WAIT;".into(),
    ]);
    if skip_bits {
        body.extend([
            "shl.b32 %r_bt_t, %r_stage, 2;".into(),
            "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
            format!("ld.shared.u32 %r_kv, [%r_bt_t + {stage_kv_off}];"),
            "setp.eq.u32 %p_done, %r_kv, 0xFFFFFFFF;".into(),
            format!("@%p_done bra {};", if overlapped { "L_H_TAIL" } else { "L_H_EXIT" }),
        ]);
    }
    if cache_fwd_key_ids {
        body.extend([
            format!("mad.lo.u32 %r_kids_stage, %r_stage, {kids_stride}, %r_smem32;"),
            format!("add.u32 %r_kids_stage, %r_kids_stage, {kids_off};"),
        ]);
    }
    if gathers {
        // The gathered rows came through the generic proxy; `wgmma` reads them through the async one.
        body.push("fence.proxy.async.shared::cta;".into());
    }
    if pingpong {
        // Alternate WGMMA ownership between consumer WG0 and WG1 so one runs Tensor Cores while the other runs MUFU softmax.
        body.extend([
            "and.pred %p_arr, %p_pp_wg0, %p_first_kv;".into(),
            "@%p_arr bra L_H_PP_GO;".into(),
            "L_H_PP_WAIT:".into(),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_pp_wait], %r_pp_par;".into(),
            "@!%p_arr bra L_H_PP_WAIT;".into(),
            "xor.b32 %r_pp_par, %r_pp_par, 1;".into(),
            "L_H_PP_GO:".into(),
        ]);
    }
    crate::codegen::cute::emit_wgmma_fence(&mut body);
    let wk_bytes = spec.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let v_wk_bytes = wk * tma_atom_bytes(spec.dtype, v_swz, part);
    let qk_desc_expr = format!("{desc_base}");
    let (mut prev_q, mut prev_k) = (None, None);
    for step in 0..qk_steps {
        let q_step_off = tma_atom_subtile_offset(spec.block_q, d_atom_bytes, wk_bytes, step);
        let k_step_off = tma_atom_subtile_offset(spec.block_kv, d_atom_bytes, wk_bytes, step);
        emit_smem_desc_step(&mut body, ("%rd_dq", &qk_desc_expr), ("%r_q_addr", q_step_off, prev_q), ("%r_step_a", "%rd_tmp"));
        emit_smem_desc_step(&mut body, ("%rd_dk", &qk_desc_expr), ("%r_k_addr", k_step_off, prev_k), ("%r_step_b", "%rd_tmp"));
        prev_q = Some(q_step_off);
        prev_k = Some(k_step_off);
        crate::codegen::cute::emit_wgmma_atom(
            &mut body,
            qk_atom,
            spec.dtype,
            crate::codegen::cute::WgmmaA::SmemDesc("%rd_dq"),
            "%rd_dk",
            "%f_s",
            0,
            step > 0,
            false,
            false,
        );
    }
    crate::codegen::cute::emit_wgmma_commit(&mut body);
    // The first walk's tiles only find their rows' peaks (and no values multiply before the second's first tile).
    if rounds {
        body.push("@%p_peak bra L_H_PEAKS;".into());
    }
    // Register-resident RS-mode `PV` WGMMA with MN-major `V` (`imm-trans-b = 1`) of the values at `v`.
    let multiply_values = |body: &mut Vec<String>, v: &str| {
        let v_desc_expr = format!("{desc_v_base}");
        let mut prev_v = None;
        for step in 0..pv_steps {
            let p_base = step * 4;
            let v_step_off = step * v_wk_bytes;
            emit_smem_desc_step(body, ("%rd_dk", &v_desc_expr), (v, v_step_off, prev_v), ("%r_step_b", "%rd_tmp"));
            prev_v = Some(v_step_off);
            let a_regs = [
                format!("%r_p{p_base}"),
                format!("%r_p{}", p_base + 1),
                format!("%r_p{}", p_base + 2),
                format!("%r_p{}", p_base + 3),
            ];
            crate::codegen::cute::emit_wgmma_atom(
                body,
                pv_atom,
                spec.dtype,
                crate::codegen::cute::WgmmaA::Regs([&a_regs[0], &a_regs[1], &a_regs[2], &a_regs[3]]),
                "%rd_dk",
                "%f_o",
                0,
                true,
                false,
                true,
            );
        }
        crate::codegen::cute::emit_wgmma_commit(body);
    };
    let fwd_cached_kids = cache_fwd_key_ids.then_some("%r_kids_stage");
    let emit_softmax_with_skip = |body: &mut Vec<String>| {
        if !cache_fwd_key_ids {
            free_keys(body);
        }
        if skip_dead_warps {
            body.push("@!%p_warp_active bra L_H_SKIP_SM;".into());
        }
        emit_two_row_softmax_cached(body, spec, s_groups, fwd_cached_kids, |b| {
            if cache_fwd_key_ids && !skip_dead_warps {
                free_keys(b);
            }
        });
        if skip_dead_warps {
            body.push("L_H_SKIP_SM:".into());
            if cache_fwd_key_ids {
                free_keys(body);
            }
        }
    };
    if overlapped {
        // The values of the tile before multiply behind these scores; the softmax needs only the scores.
        // Signal the peer WG immediately after committing WGMMA group(s) (issue-only handoff matching FA3),
        // before `wait_group`, so the peer issues its next QK/PV right behind ours into Tensor Cores.
        body.push("@%p_first_kv bra L_H_SCORES_ONLY;".into());
        wait_values(&mut body, ("%r_vfull_prev", "%r_vphase_prev"), "PREV");
        crate::codegen::cute::emit_wgmma_fence(&mut body);
        multiply_values(&mut body, "%r_v_prev");
        if pingpong {
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_pp_sig];".into());
        }
        crate::codegen::cute::emit_wgmma_wait(&mut body, 1);
        body.extend(["bra L_H_SCORED;".into(), "L_H_SCORES_ONLY:".into()]);
        if pingpong {
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_pp_sig];".into());
        }
        crate::codegen::cute::emit_wgmma_wait(&mut body, 0);
        body.push("L_H_SCORED:".into());
        emit_softmax_with_skip(&mut body);
        // The output and `P` are free, and the stage before with them, once its values are multiplied.
        // Emit `wait_group 0` unconditionally before `@%p_first_kv` so ptxas sees no path reading `%f_o*` with `PV` in flight (C7514).
        crate::codegen::cute::emit_wgmma_wait(&mut body, 0);
        body.extend([
            "@%p_first_kv bra L_H_PACK;".into(),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_prev];".into(),
            "L_H_PACK:".into(),
        ]);
        if skip_dead_warps {
            body.push("@!%p_warp_active bra L_H_SKIP_PACK;".into());
        }
        emit_two_row_rescale_and_pack_p(&mut body, spec, o_groups, pv_steps);
        if skip_dead_warps {
            body.push("L_H_SKIP_PACK:".into());
        }
        if value_wgs.is_some() {
            hand_over(&mut body, &tile_words, "OV");
        }
        body.extend(["mov.u32 %r_v_prev, %r_v_addr;".into(), format!("mov.u32 %r_empty_prev, {values_empty};")]);
        if values_ring {
            body.extend(["mov.u32 %r_vfull_prev, %r_vfull_bar;".into(), "mov.u32 %r_vphase_prev, %r_phase;".into()]);
        }
    } else {
        crate::codegen::cute::emit_wgmma_wait(&mut body, 0);
        emit_softmax_with_skip(&mut body);
        if skip_dead_warps {
            // Zero `%r_p` on the skipped branch so every path into `PV` defines `%r_p` locally and
            // `%r_p` is never loop-carried live across `QK` on serialized schedules.
            body.push("@!%p_warp_active bra L_H_ZERO_P;".into());
        }
        emit_two_row_rescale_and_pack_p(&mut body, spec, o_groups, pv_steps);
        if skip_dead_warps {
            body.extend(["bra L_H_SKIP_PACK;".into(), "L_H_ZERO_P:".into()]);
            for i in 0..p_regs {
                body.push(format!("mov.b32 %r_p{i}, 0;"));
            }
            body.push("L_H_SKIP_PACK:".into());
        }
        if value_wgs.is_some() {
            hand_over(&mut body, &tile_words, "IN");
        }
        wait_values(&mut body, ("%r_vfull_bar", "%r_phase"), "IN");
        crate::codegen::cute::emit_wgmma_fence(&mut body);
        multiply_values(&mut body, "%r_v_addr");
        crate::codegen::cute::emit_wgmma_wait(&mut body, 0);
        body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [{values_empty}];"));
    }
    body.extend([
        "setp.ne.u32 %p_first_kv, %r_tid, %r_tid;".into(),
        "L_H_ADVANCE:".into(),
        format!("add.u32 {walk}, {walk}, {};", spec.block_kv),
    ]);
    emit_ring_advance(&mut body, spec.stages, "H");
    body.push("bra L_H_KV_LOOP;".into());
    if rounds {
        body.push("L_H_PEAKS:".into());
        crate::codegen::cute::emit_wgmma_wait(&mut body, 0);
        emit_two_row_peaks(&mut body, spec, s_groups);
        body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into());
        // A tile of the first walk has no values: its stage's values' barrier completed bare, and frees the stage.
        if values_ring {
            wait_values(&mut body, ("%r_vfull_bar", "%r_phase"), "PEAK");
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_vempty_bar];".into());
        }
        body.push("bra L_H_ADVANCE;".into());
    }
    if overlapped {
        // The last tile's values.
        body.extend(["L_H_TAIL:".into(), "@%p_first_kv bra L_H_EXIT;".into()]);
        wait_values(&mut body, ("%r_vfull_prev", "%r_vphase_prev"), "TAIL");
        crate::codegen::cute::emit_wgmma_fence(&mut body);
        multiply_values(&mut body, "%r_v_prev");
        crate::codegen::cute::emit_wgmma_wait(&mut body, 0);
        body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_prev];".into());
    }
    body.push("L_H_EXIT:".into());
    emit_quad_sum_reduce(&mut body, &["%f_l0", "%f_l1"]);
    if value_wgs.is_some() {
        hand_over(&mut body, &[("st.shared.v2.f32", "[%r_p_rows], {%f_l0, %f_l1}")], "END");
    }
    emit_two_row_o_epilogue(&mut body, spec, o_groups, "L_H");
    body.push("L_H_DONE:".into());
    emit_pdl_exit(&mut body, spec.uses_pdl, Some(&format!("barrier.sync 1, {};", 128 * consumer_wgs)));
    if fast_empty {
        emit_empty_fwd_fast_exit(&mut body, spec, threads_per_block, "H");
    }
    let ring_registers = if values_ring {
        vec![PtxRegDecl::named(PtxType::U32, &["%r_vfull_bar", "%r_vempty_bar", "%r_vfull_prev", "%r_vphase_prev"])]
    } else {
        Vec::new()
    };
    let pp_registers = if pingpong {
        vec![
            PtxRegDecl::named(PtxType::U32, &["%r_pp_par", "%r_pp_b0", "%r_pp_b1", "%r_pp_wait", "%r_pp_sig"]),
            PtxRegDecl::named(PtxType::Pred, &["%p_pp_wg0"]),
        ]
    } else {
        Vec::new()
    };
    let kids_registers = if cache_fwd_key_ids {
        vec![PtxRegDecl::named(PtxType::U32, &["%r_kids_stage", "%r_kid_doc", "%r_kid_uni", "%r_kid_max"])]
    } else {
        Vec::new()
    };
    let handoff_registers = match value_wgs {
        Some(_) => vec![
            PtxRegDecl::named(PtxType::U32, &["%r_p_slot", "%r_p_mine", "%r_p_rows", "%r_p_phase", "%r_p_wait"]),
            PtxRegDecl::named(PtxType::Pred, &["%p_vwg"]),
        ],
        None => Vec::new(),
    };
    // A warpgroup of another part of the values: each tile it takes its rows' rescale and probabilities from the slot,
    // frees it, and multiplies by its part (read from the keys' tile, `values_at`); at the end, it takes their totals.
    if value_wgs.is_some() {
        body.extend([
            "L_HV:".into(),
            "and.b32 %r_cons_tid, %r_tid, 127;".into(),
            "shr.u32 %r_cons_warp, %r_cons_tid, 5;".into(),
            "shr.u32 %r_group, %r_lane, 2;".into(),
            "and.b32 %r_col_lane, %r_lane, 3;".into(),
            "mad.lo.u32 %r_q_r0, %r_cons_warp, 16, %r_group;".into(),
        ]);
        if consumers > 1 {
            body.extend([
                "sub.u32 %r_local_q, %r_wg, 1;".into(),
                format!("rem.u32 %r_local_q, %r_local_q, {consumers};"),
                "mad.lo.u32 %r_q_r0, %r_local_q, 64, %r_q_r0;".into(),
            ]);
        }
        surface::emit_query_row(&mut body, spec, "0", "%r_q_r0");
        body.push("add.u32 %r_q_r1, %r_q_r0, 8;".into());
        surface::emit_query_row(&mut body, spec, "1", "%r_q_r1");
        emit_two_row_initial(&mut body, spec, o_groups, "L_HV_INIT");
        emit_probability_slot(&mut body, (slots_at, slot_bytes), consumers);
        let take = |body: &mut Vec<String>, words: &[String], tag: &str| {
            body.extend([
                format!("L_HV_SLOT_FULL_{tag}:"),
                format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_p_slot + {slot_full_at}], %r_p_phase;"),
                format!("@!%p_arr bra L_HV_SLOT_FULL_{tag};"),
            ]);
            body.extend(words.iter().cloned());
        };
        body.extend(["mov.u32 %r_phase, 0;".into(), "mov.u32 %r_stage, 0;".into()]);
        walk_start(&mut body);
        body.push("L_HV_LOOP:".into());
        // Where the walk skips tiles, the stages the producer filled end with its sentinel (read once they land).
        if !skip_bits {
            body.extend([format!("setp.ge.u32 %p_done, {walk}, %r_kv_end;"), "@%p_done bra L_HV_EXIT;".into()]);
            walk_position(&mut body);
        }
        body.extend([
            format!("mad.lo.u32 %r_k_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
            format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
            values_at(spec, "%r_v_addr", "%r_k_addr", kv_tile_bytes),
            "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_empty_bar, %r_kv_bar, {empty_bar_base};"),
            "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
            "L_HV_WAIT:".into(),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_kv_bar], %r_phase;".into(),
            "@!%p_arr bra L_HV_WAIT;".into(),
        ]);
        if skip_bits {
            body.extend([
                "shl.b32 %r_bt_t, %r_stage, 2;".into(),
                "add.u32 %r_bt_t, %r_bt_t, %r_smem32;".into(),
                format!("ld.shared.u32 %r_kv, [%r_bt_t + {stage_kv_off}];"),
                "setp.eq.u32 %p_done, %r_kv, 0xFFFFFFFF;".into(),
                "@%p_done bra L_HV_EXIT;".into(),
            ]);
        }
        // The first walk's tiles have no probabilities: the stage is free once it landed.
        if rounds {
            body.push("@%p_peak bra L_HV_FREE;".into());
        }
        let tile_loads = probability_words
            .iter()
            .map(|(j, regs)| format!("ld.shared.v4.b32 {{{regs}}}, [%r_p_mine + {}];", j * 2048))
            .chain(["ld.shared.v2.f32 {%f_alpha0, %f_alpha1}, [%r_p_rows];".to_string()])
            .chain([
                format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_p_slot + {}];", slot_full_at + 8),
                "xor.b32 %r_p_phase, %r_p_phase, 1;".into(),
            ])
            .collect::<Vec<_>>();
        take(&mut body, &tile_loads, "TILE");
        emit_two_row_rescale(&mut body, o_groups);
        crate::codegen::cute::emit_wgmma_fence(&mut body);
        multiply_values(&mut body, "%r_v_addr");
        crate::codegen::cute::emit_wgmma_wait(&mut body, 0);
        body.push("L_HV_FREE:".into());
        body.extend([
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into(),
            format!("add.u32 {walk}, {walk}, {};", spec.block_kv),
        ]);
        emit_ring_advance(&mut body, spec.stages, "HV");
        body.extend(["bra L_HV_LOOP;".into(), "L_HV_EXIT:".into()]);
        take(&mut body, &["ld.shared.v2.f32 {%f_l0, %f_l1}, [%r_p_rows];".to_string()], "END");
        emit_two_row_o_epilogue(&mut body, spec, o_groups, "L_HV");
        body.push("bra L_H_DONE;".into());
    }

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, false),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (spec.cluster_ctas > 1).then_some([spec.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: [surface::surface_registers(spec, &["0", "1"]), key_load_registers(spec, hopper_page_prefetch, &["%rd_tmp", "%rd_ptr", "%p_done"]), value_part_registers(spec), packed_q_tail_registers(spec), empty_fwd_registers(fast_empty), handoff_registers, ring_registers, pp_registers, kids_registers, vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_prod",
                    "%p_done",
                    "%p_arr",
                    "%p_prefill",
                    "%p_not_pre",
                    "%p_flip",
                    "%p_mask",
                    "%p_m2",
                    "%p_all_masked0",
                    "%p_all_masked1",
                    "%p_wrap",
                    "%p_zero_l",
                    "%p_lse_w",
                    "%p_in_q",
                    "%p_first_kv",
                    "%p_pos_scale",
                    "%p_warp_active",
                    "%p_bt_any",
                    "%p_bt_qok",
                    "%p_bt_ld",
                ],
            ),
            PtxRegDecl::named(PtxType::B32, &["%r_warp_act"]),
            PtxRegDecl::bank(PtxType::B32, "%r_p", p_regs),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_bid_q",
                    "%r_bid_bh",
                    "%r_bid_kv",
                    "%r_q_row_base",
                    "%r_q_last",
                    "%r_win_hi",
                    "%r_v_prev",
                    "%r_empty_prev",
                    "%r_cons_tid",
                    "%r_cons_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_local_q",
                    "%r_q_r0",
                    "%r_q_r1",
                    "%r_q_tok",
                    "%r_q_tok1",
                    "%r_kv_col",
                    "%r_kv_tok",
                    "%r_wg",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_kv_end",
                    "%r_smem32",
                    "%r_q_addr",
                    "%r_kv",
                    "%r_iter",
                    "%r_phase",
                    "%r_stage",
                    "%r_kv_bar",
                    "%r_empty_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_step_a",
                    "%r_step_b",
                    "%r_col_base",
                    "%r_row_cur",
                    "%r_col_cur",
                    "%r_bt_w0",
                    "%r_bt_sh",
                    "%r_bt_any",
                    "%r_bt_q",
                    "%r_bt_t",
                    "%r_bt_prev",
                    "%r_bt_next",
                    "%r_bt_v",
                    "%r_bt_bal",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_dq",
                    "%rd_dk",
                    "%rd_tmp",
                    "%rd_lse",
                    "%rd_out",
                    "%rd_bh_off",
                    "%rd_off",
                    "%rd_ptr",
                    "%rd_bt_wstride",
                    "%rd_bt_cur",
                    "%rd_bt_tmp",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_o", o_regs),
        ], two_row_fwd_f32_regs(), surface::causal_grid_remap_registers(causal_remap)]
        .concat(),
        body: body.into(),
    }
}

/// Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) and Consumer Blackwell (`sm_120a`) full-tile register-resident
/// `mma.sync` FlashAttention-2 (zero SMEM `P` staging, shared 2-row online softmax + `O`/`LSE` epilogue).
fn build_mma_sync_attn_kernel(
    spec: &AttentionCodegenSpec,
    threads_per_block: u32,
    uses_tma: bool,
) -> PtxKernel {
    if !uses_tma
        && let Some(m_frags) = spec.mma_sync_split_kv_frags(NvidiaIsaFamily::AmpereAdaMmaSync)
        && threads_per_block == (spec.block_q / (16 * m_frags)) * 32
    {
        return build_mma_sync_split_kv_fwd_kernel(spec, threads_per_block, m_frags);
    }
    let mk = spec.dtype.mma_sync_k();
    let split = splits_products(spec);
    let raw_q_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_q * spec.head_cols())
        .unwrap_or(0);
    let q_tx_bytes = spec
        .dtype
        .checked_tile_bytes(spec.valid_q_rows() * spec.head_cols())
        .unwrap_or(0);
    let q_bytes = align_up(raw_q_bytes, 1024);
    let kv_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * spec.head_cols())
        .unwrap_or(0);
    // The CTA's part of the values (`value_parts`), a tile of its own unless it reads them from the keys' tile.
    let part = spec.value_part();
    let shares = spec.values_share_keys();
    let v_tile_bytes = if shares { 0 } else { spec.dtype.checked_tile_bytes(spec.block_kv * part).unwrap_or(0) };
    let kv_stage_stride = align_up(kv_tile_bytes + v_tile_bytes, 1024);
    // Barriers, then 8 bytes a warp for the spans' reach.
    let slots_off = 8 + spec.stages * 16;
    let q_off = align_up(slots_off + 8 * threads_per_block / 32, 1024);
    let kv_base = q_off + q_bytes;
    // A cache of codes lands each stage's codes in its area, the ring's stage, which every thread takes into the one set
    // of tiles right before it multiplies them (`plan::key_tile_sets` of an `mma.sync` family).
    let codes = codes::CodeStage::of(spec, kv_base + kv_stage_stride);
    // A row of the query and key tiles, and of the heads in memory, which the tiles' columns pass where a head is narrower.
    let q_row_bytes = spec.dtype.checked_tile_bytes(spec.head_cols()).unwrap_or(0);
    let head_bytes = spec.dtype.checked_tile_bytes(spec.head_dim).unwrap_or(0);
    // The values' rows in memory: the keys' where the values are their leading columns.
    let v_src_row_bytes = if spec.surface.values_in_key { head_bytes } else { spec.dtype.checked_tile_bytes(spec.value_dim).unwrap_or(0) };
    // The CTA's tile of values: its part's columns, or the keys' tile where it reads them from there.
    let v_swz = if shares { spec.swizzle } else { effective_local_swizzle(spec.dtype, part, spec.swizzle) };
    let v_row_bytes = if shares { q_row_bytes } else { spec.dtype.checked_tile_bytes(part).unwrap_or(0) };
    let v_width = if shares { spec.head_cols() } else { part };
    // A part of the values that the keys' atoms hold (`emit_composed_place`), each load placed by its own column from
    // the part's first on: an unswizzled map's atoms, up to a box's 256 columns, may hold a part's first column inside.
    let places_part = shares && spec.value_parts() > 1 && uses_tma;
    let key_layout = cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, spec.block_kv, uses_tma));
    // A stage's values from its keys at `tiles`: the keys' tile itself where each load places its own column.
    let values_of = |tiles: &str| if places_part { format!("mov.u32 %r_v_addr, {tiles};") } else { values_at(spec, "%r_v_addr", tiles, kv_tile_bytes) };
    let qk_steps = (spec.head_cols() / mk).max(1);
    let pv_steps = (spec.block_kv / mk).max(1);
    let s_groups = (spec.block_kv / 8).max(2);
    let s_regs = s_groups * 4;
    let o_n_tiles = (part / 8).max(1);
    let o_regs = o_n_tiles * 4;
    let p_regs = if spec.dtype == MmaDType::Tf32 { 4 } else { pv_steps * 4 };

    let mut body: Vec<String> = Vec::new();
    let causal_remap = emit_two_row_fwd_prologue(
        &mut body,
        spec,
        &[
            "shr.u32 %r_warp, %r_tid, 5;",
            "shr.u32 %r_group, %r_lane, 2;",
            "and.b32 %r_col_lane, %r_lane, 3;",
            "mad.lo.u32 %r_local_q, %r_warp, 16, %r_group;",
        ],
    );
    emit_forward_heads_remapped(&mut body, spec, causal_remap);
    surface::emit_surface_setup(&mut body, spec);
    if !places_part {
        emit_shared_values_offset(&mut body, spec, &key_layout);
    }
    surface::emit_query_row(&mut body, spec, "0", "%r_local_q");
    body.push("add.u32 %r_q_r1, %r_local_q, 8;".into());
    surface::emit_query_row(&mut body, spec, "1", "%r_q_r1");
    // A cache's rows that no box of a tensor map places come one at a time, by every thread.
    let keys_by_tma = uses_tma && !spec.gathers_keys();
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
    ]);
    emit_two_row_initial(&mut body, spec, o_n_tiles, "L_MMA_INIT");
    surface::emit_span_row(&mut body, spec, "0", "%r_q_tok", "M0");
    surface::emit_span_row(&mut body, spec, "1", "%r_q_tok1", "M1");
    surface::emit_row_terms(&mut body, spec, "0");
    surface::emit_row_terms(&mut body, spec, "1");
    if uses_tma {
        body.extend(["mov.u64 %rd_tmap_q, tmap_q;".into(), "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into()]);
        emit_key_sources(&mut body, spec);
        body.extend([
            "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + 0], 1;".into(),
        ]);
        for s in 0..spec.stages {
            let off = 8 + s * 8;
            body.push(format!(
                "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], 1;"
            ));
        }
        emit_zero_packed_q_tail(&mut body, spec, q_off, threads_per_block);
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            "bar.sync 0;".into(),
        ]);
        emit_elected_tma_issue(&mut body, "%p_done", "L_Q_ISSUED", false, |body| {
            body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + 0], {q_tx_bytes};"));
            emit_query_tile(body, spec, "%r_q_addr", "%r_q_row_base", "%r_smem32 + 0", spec.block_q);
        });
    } else {
        // Ampere/Ada full-tile 16B-chunk `cp.async.cg` load of Q tile into SMEM[q_off].
        let q_chunks = raw_q_bytes / 16;
        body.extend([
            "ld.param.u64 %rd_q, [ptr_q];".into(),
            "cvta.to.global.u64 %rd_q, %rd_q;".into(),
            "ld.param.u64 %rd_k, [ptr_k];".into(),
            "cvta.to.global.u64 %rd_k, %rd_k;".into(),
            "ld.param.u64 %rd_v, [ptr_v];".into(),
            "cvta.to.global.u64 %rd_v, %rd_v;".into(),
            "mov.u32 %r_cp, %r_tid;".into(),
            "L_CP_Q:".into(),
            format!("setp.ge.u32 %p_cp_done, %r_cp, {q_chunks};"),
            "@%p_cp_done bra L_CP_Q_DONE;".into(),
            "shl.b32 %r_cp_bytes, %r_cp, 4;".into(),
        ]);
        surface::emit_div_rem_const(&mut body, ("%r_cp_row", "%r_cp_col"), "%r_cp_bytes", q_row_bytes);
        // Row `r` of a tile of packed heads is query `r / packed_heads` of head `r % packed_heads`.
        let packed = spec.packed_heads;
        let q_head = if packed > 1 {
            surface::emit_div_rem_const(&mut body, ("%r_g_row", "%r_g_head"), "%r_cp_row", packed);
            body.extend([
                "add.u32 %r_g_head, %r_g_head, %r_q_head;".into(),
                "add.u32 %r_g_row, %r_q_row_base, %r_g_row;".into(),
            ]);
            "%r_g_head"
        } else {
            body.push("add.u32 %r_g_row, %r_q_row_base, %r_cp_row;".into());
            "%r_q_head"
        };
        body.extend([
            "setp.lt.u32 %p_cp_in, %r_g_row, %r_seq_q;".into(),
            "selp.u32 %r_g_row, %r_g_row, 0, %p_cp_in;".into(),
        ]);
        if spec.valid_q_rows() < spec.block_q {
            body.extend([
                format!("setp.lt.u32 %p_qp, %r_cp_row, {};", spec.valid_q_rows()),
                "and.pred %p_cp_in, %p_cp_in, %p_qp;".into(),
            ]);
        }
        // The tile's columns past a narrower head are zeros.
        if q_row_bytes > head_bytes {
            body.extend([format!("setp.lt.u32 %p_cp_col, %r_cp_col, {head_bytes};"), "and.pred %p_cp_in, %p_cp_in, %p_cp_col;".into()]);
        }
        body.push("selp.u32 %r_src_size, 16, 0, %p_cp_in;".into());
        surface::emit_row_address(
            &mut body,
            spec,
            Side::Query,
            "%rd_ptr",
            "%rd_q",
            ("%r_g_row", "%r_seq_q"),
            ("%r_bid_bh", q_head),
            head_bytes,
        );
        crate::codegen::tma::emit_swizzle(
            &mut body,
            "%r_cp_bytes",
            "%r_swz",
            crate::codegen::tma::row_bank_swizzle(q_row_bytes),
        );
        body.extend([
            "cvt.u64.u32 %rd_tmp, %r_cp_col;".into(),
            "add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into(),
            "add.u32 %r_dst, %r_q_addr, %r_cp_bytes;".into(),
        ]);
        crate::codegen::cute::emit_cp_async(
            &mut body,
            crate::codegen::cute::CopyAtom::CpAsync { bytes: 16, cache_global: true },
            "%r_dst",
            "%rd_ptr",
            Some("%r_src_size"),
        );
        body.extend([
            format!("add.u32 %r_cp, %r_cp, {threads_per_block};"),
            "bra L_CP_Q;".into(),
            "L_CP_Q_DONE:".into(),
        ]);
        crate::codegen::cute::emit_cp_async_commit(&mut body);
    }

    emit_kv_loop_bounds(&mut body, spec, threads_per_block, slots_off);
    let block_kv = spec.block_kv;
    body.extend([
        // The number of key tiles, 0 where the mask leaves none.
        "mov.u32 %r_kv0, %r_kv;".into(),
        "max.u32 %r_kv_end, %r_kv_end, %r_kv0;".into(),
        "sub.u32 %r_kv_tiles, %r_kv_end, %r_kv0;".into(),
        format!("add.u32 %r_kv_tiles, %r_kv_tiles, {};", block_kv - 1),
        format!("div.u32 %r_kv_tiles, %r_kv_tiles, {block_kv};"),
        format!("add.u32 %r_kv_smem, %r_smem32, {kv_base};"),
    ]);
    if let Some(codes) = &codes {
        body.push(format!("add.u32 %r_cc_smem, %r_smem32, {};", codes.start));
    }
    if keys_by_tma {
        body.push("mov.pred %p_t0, %p_w0;".into());
        body.push("add.u32 %r_kv_bars, %r_smem32, 8;".into());
    }
    // A call that rounds its probabilities walks the key tiles twice, the first time for its rows' peaks: step `t` is
    // then tile `t mod tiles`, and the first walk's (`%p_peak`) below `tiles`.
    let rounds = spec.surface.rounds.is_some();
    // P1-4: compact active `spans.bits` KV tiles in 32-tile chunks BEFORE loading on Ampere/Ada/SM120
    // (both `cp.async` and SM120a TMA, carrying ring stage/parity seamlessly across chunks with zero extra SMEM).
    let skip_bits = spec.surface.spans.is_some_and(|s| s.bits)
        && !spec.surface.fill
        && !rounds
        && block_kv.is_multiple_of(32)
        && spec.tile_tokens().div_ceil(32) * 32 <= threads_per_block;
    let skip_smem = bwd::BwdSkipSmem::of(spec, slots_off, threads_per_block);
    debug_assert!(!skip_bits || skip_smem.stage_meta_off + 4 * spec.stages <= q_off);
    if rounds {
        body.push("shl.b32 %r_kv_steps, %r_kv_tiles, 1;".into());
    }
    let position = |body: &mut Vec<String>, step: &str, at: &str| {
        if skip_bits {
            body.extend([
                format!("shl.b32 {at}, {step}, 2;"),
                format!("add.u32 {at}, {at}, %r_smem32;"),
                format!("ld.shared.u32 {at}, [{at} + {}];", skip_smem.active_q_off),
                format!("mad.lo.u32 {at}, {at}, {block_kv}, %r_kv0;"),
            ]);
        } else if rounds {
            body.extend([
                format!("setp.lt.u32 %p_peak, {step}, %r_kv_tiles;"),
                format!("selp.u32 {at}, 0, %r_kv_tiles, %p_peak;"),
                format!("sub.u32 {at}, {step}, {at};"),
                format!("mad.lo.u32 {at}, {at}, {block_kv}, %r_kv0;"),
            ]);
        } else {
            body.push(format!("mad.lo.u32 {at}, {step}, {block_kv}, %r_kv0;"));
        }
    };
    let ring = StepRing {
        stages: spec.stages,
        stage_stride: codes.as_ref().map_or(kv_stage_stride, |codes| codes.stride),
        steps: if rounds { "%r_kv_steps" } else { "%r_kv_tiles" },
        smem: if codes.is_some() { "%r_cc_smem" } else { "%r_kv_smem" },
        refills: spec.walked_tiles() > spec.stages,
    };
    let copies = if keys_by_tma {
        Copies::Tma { bars: "%r_kv_bars", bar: "%r_kv_bar" }
    } else {
        Copies::CpAsync { tensor_cores: false }
    };
    // The first walk loads the keys alone.
    let load = |body: &mut Vec<String>, tile: &str, suffix: &str| {
        if !skip_bits {
            position(body, tile, "%r_load_kv");
        }
        body.push(values_of("%r_sbase"));
        if keys_by_tma {
            if rounds {
                body.extend([
                    format!("selp.u32 %r_peak_tx, {kv_tile_bytes}, {}, %p_peak;", kv_tile_bytes + v_tile_bytes),
                    "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], %r_peak_tx;".into(),
                ]);
            } else {
                body.push(format!(
                    "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], {};",
                    kv_tile_bytes + v_tile_bytes
                ));
            }
            emit_key_tile(body, spec, ("%r_sbase", "%rd_tmap_k", "%r_kv_bar"), (spec.head_cols(), spec.swizzle), (block_kv, block_kv), "%r_load_kv", None);
            if shares {
                return;
            }
            if rounds {
                body.push(format!("@%p_peak bra L_TMA_V_DONE_{suffix};"));
            }
            emit_key_tile(body, spec, ("%r_v_addr", "%rd_tmap_v", "%r_kv_bar"), (part, v_swz), (block_kv, block_kv), "%r_load_kv", values_columns(spec));
            if rounds {
                body.push(format!("L_TMA_V_DONE_{suffix}:"));
            }
            return;
        }
        // A cache of codes lands them past the stage's tiles, which the step takes them into.
        if let Some(codes) = &codes {
            codes::emit_code_gather(body, spec, codes, "%r_sbase", ("%r_load_kv", block_kv), ("%r_tid", threads_per_block), suffix);
            return;
        }
        // Keys, then values, 16 bytes a thread at a time, in the layout the tensor maps would give them where they exist;
        // a row past the keys is zeros.
        let v_src = if spec.surface.values_in_key { "%rd_k" } else { "%rd_v" };
        emit_key_gather(
            body,
            spec,
            ("%r_sbase", "%rd_k".into(), head_bytes),
            &cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, block_kv, uses_tma)),
            ("%r_load_kv", block_kv),
            ("%r_tid", threads_per_block),
            &format!("K_{suffix}"),
        );
        if shares {
            return;
        }
        let v_src = emit_values_source(body, spec, v_src);
        if rounds {
            body.push(format!("@%p_peak bra L_CP_V_DONE_{suffix};"));
        }
        emit_key_gather(
            body,
            spec,
            ("%r_v_addr", v_src, v_src_row_bytes),
            &cute_spec_layout(spec, (part, v_swz, block_kv, uses_tma)),
            ("%r_load_kv", block_kv),
            ("%r_tid", threads_per_block),
            &format!("V_{suffix}"),
        );
        if rounds {
            body.push(format!("L_CP_V_DONE_{suffix}:"));
        }
    };
    let mma_op_b = |a_regs: &str, b_regs: &str, d0: &str, d1: &str, d2: &str, d3: &str, c0: &str, c1: &str, c2: &str, c3: &str| {
        spec.dtype.mma_sync_instruction(
            &format!("{{{d0}, {d1}, {d2}, {d3}}}"),
            a_regs,
            b_regs,
            &format!("{{{c0}, {c1}, {c2}, {c3}}}"),
            "%r_sfa",
            "%r_sfb",
        )
    };
    let mma_op = |a_regs: &str, d0: &str, d1: &str, d2: &str, d3: &str, c0: &str, c1: &str, c2: &str, c3: &str| {
        mma_op_b(a_regs, "{%r_b0, %r_b1}", d0, d1, d2, d3, c0, c1, c2, c3)
    };
    body.extend([
        // Bit-exact `ldmatrix` lane offsets:
        // - `Q` (`m8n8.x4`): row = `warp*16 + (lane & 15)`, col_bytes = `(lane & 16)`
        // - `K` (`m8n8.x2`): row = `n_tile*8 + (lane & 7)`, col_bytes = `(lane & 8) << 1`
        // - `K` (`m8n8.x4`): row = `n_pair*16 + (lane & 7) + ((lane & 16) >> 1)`, col_bytes = `(lane & 8) << 1`
        // - `V` (`m8n8.x4.trans`): row = `step*16 + (lane & 15)` (`%r_lm_arow`), col_bytes = `n_pair*32 + (lane & 16)`
        "and.b32 %r_lm_arow, %r_lane, 15;".into(),
        "and.b32 %r_lm_acol, %r_lane, 16;".into(),
        "and.b32 %r_lm_brow, %r_lane, 7;".into(),
        "shr.u32 %r_lm_b4row, %r_lm_acol, 1;".into(),
        "add.u32 %r_lm_b4row, %r_lm_brow, %r_lm_b4row;".into(),
        "and.b32 %r_lm_bcol, %r_lane, 8;".into(),
        "shl.b32 %r_lm_bcol, %r_lm_bcol, 1;".into(),
        "mad.lo.u32 %r_q_warp_row, %r_warp, 16, %r_lm_arow;".into(),
    ]);
    // A `tf32` lane's column of the values, its group's (`emit_two_row_tf32_p_step`'s `g`), in bytes.
    if spec.dtype == MmaDType::Tf32 {
        body.push("shl.b32 %r_v_lane, %r_group, 2;".into());
    }
    let await_queries = |body: &mut Vec<String>, tag: &str| {
        if uses_tma {
            body.extend([
                format!("L_WAIT_Q_{tag}:"),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_smem32 + 0], 0;".into(),
                format!("@!%p_arr bra L_WAIT_Q_{tag};"),
            ]);
        }
    };
    let step = |body: &mut Vec<String>| {
        if !skip_bits && (uses_tma || spec.surface.query_prologue.is_some()) {
            // The queries load beside the first key tiles; their prologue, a row a thread, before any product reads them.
            body.push("setp.ne.u32 %p_done, %r_kidx, 0;".into());
            body.push("@%p_done bra L_QUERIES_HERE;".into());
            await_queries(body, "FIRST");
            if spec.surface.query_prologue.is_some() {
                body.push("shr.u32 %r_pl_w, %r_tid, 5;".into());
                let tile = if uses_tma { surface::QueryTile::Atoms { pitch: spec.block_q, swizzle: spec.swizzle } } else { surface::QueryTile::Rows };
                surface::emit_query_prologue(body, spec, ("%r_q_addr", tile), (spec.block_q, None, "%r_pl_w", threads_per_block / 32), "MS");
                body.push("bar.sync 0;".into());
            }
            body.push("L_QUERIES_HERE:".into());
        }
        if !skip_bits {
            position(body, "%r_kidx", "%r_kv");
        }
        // The stage's tiles, or with codes the one set.
        let tiles = if codes.is_some() { "%r_kv_smem" } else { "%r_sbase" };
        body.extend([format!("mov.u32 %r_k_addr, {tiles};"), values_of(tiles)]);
        // The stage's codes, landed and seen by every thread, into its tiles, before any product reads them.
        if let Some(codes) = &codes {
            let k_lay = cute_spec_layout(spec, (spec.head_cols(), spec.swizzle, block_kv, uses_tma));
            let v_lay = cute_spec_layout(spec, (part, v_swz, block_kv, uses_tma));
            codes::emit_code_convert(
                body,
                spec,
                codes,
                "%r_sbase",
                ("%r_k_addr", &k_lay),
                ("%r_v_addr", &v_lay),
                block_kv,
                ("%r_tid", threads_per_block),
                "MS",
            );
            body.push("bar.sync 0;".into());
        }
        // TF32 operands round to their nearest in their staged tiles once (`rounds_tiles`): the queries on the first
        // step, after any prologue, the keys and values each; `P` rounds in its registers.
        if rounds_tiles(spec) {
            if !skip_bits {
                body.extend(["setp.ne.u32 %p_tf_first, %r_kidx, 0;".into(), "@%p_tf_first bra L_TF_Q_DONE;".into()]);
                emit_tf32_round_tile(body, ("%r_q_addr", raw_q_bytes), ("%r_tid", threads_per_block), "Q");
                body.push("L_TF_Q_DONE:".into());
            }
            emit_tf32_round_tile(body, ("%r_k_addr", kv_tile_bytes), ("%r_tid", threads_per_block), "K");
            if !shares {
                emit_tf32_round_tile(body, ("%r_v_addr", v_tile_bytes), ("%r_tid", threads_per_block), "V");
            }
            // Copies of later tiles into these slots write through the async proxy, after these stores.
            if uses_tma {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
        }
        for i in 0..s_regs {
            body.push(format!("mov.f32 %f_s{i}, 0f00000000;"));
        }
        // Full-tile `QK^T` across ALL `qk_steps = head_dim / 16` and ALL `s_groups = block_kv / 8` N-tiles.
        let mk_bytes = spec.dtype.checked_tile_bytes(mk).unwrap_or(32);
        let n8_bytes = spec.dtype.checked_tile_bytes(8).unwrap_or(16);
        let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
        let d_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_cols());
        let v_atom_bytes = tma_atom_bytes(spec.dtype, v_swz, v_width);
        if split {
            // Loop `k = 0..qk_steps` in PTX so `ptxas` never hoists 3-part split registers across unrolled K steps.
            let qk_total_bytes = qk_steps * mk_bytes;
            let stride = if uses_tma { d_atom_bytes.max(1) } else { q_row_bytes };
            body.extend([
                "mov.u32 %r_sp_k, 0;".into(),
                "L_SP_QK:".into(),
            ]);
            if uses_tma {
                surface::emit_div_rem_const(body, ("%r_sp_at", "%r_sp_in"), "%r_sp_k", stride);
                body.extend([
                    format!("mad.lo.u32 %r_sp_qa, %r_sp_at, {}, %r_q_addr;", spec.block_q * stride),
                    format!("mad.lo.u32 %r_sp_ka, %r_sp_at, {}, %r_k_addr;", spec.block_kv * stride),
                ]);
            } else {
                body.extend([
                    "mov.u32 %r_sp_in, %r_sp_k;".into(),
                    "mov.u32 %r_sp_qa, %r_q_addr;".into(),
                    "mov.u32 %r_sp_ka, %r_k_addr;".into(),
                ]);
            }
            let emit_qk_ld = |body: &mut Vec<String>, (dst, base, row, col): (&str, &str, &str, &str), (rows, byte_col): (u32, u32), regs: &[&str]| {
                emit_smem_ld_addr(body, dst, base, row, col, rows, q_row_bytes, d_atom_bytes, byte_col, uses_tma, spec.swizzle, "%r_swz");
                crate::codegen::cute::emit_ldmatrix(body, crate::codegen::cute::CopyAtom::LdMatrix { matrices: regs.len() as u8, transpose: false }, regs, dst);
            };
            body.extend([
                "add.u32 %r_sp_ac, %r_lm_acol, %r_sp_in;".into(),
                "add.u32 %r_sp_bc, %r_lm_bcol, %r_sp_in;".into(),
            ]);
            emit_qk_ld(body, ("%r_ld_a", "%r_sp_qa", "%r_q_warp_row", "%r_sp_ac"), (spec.block_q, 0), &["%r_a0", "%r_a1", "%r_a2", "%r_a3"]);
            emit_tf32_split(body, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sa");
            for g in 0..s_groups {
                let k_row_off = g * 8;
                let s0 = format!("%f_s{}", g * 4);
                let s1 = format!("%f_s{}", g * 4 + 1);
                let s2 = format!("%f_s{}", g * 4 + 2);
                let s3 = format!("%f_s{}", g * 4 + 3);
                if k_row_off == 0 {
                    body.push("mov.u32 %r_k_row, %r_lm_brow;".into());
                } else {
                    body.push(format!("add.u32 %r_k_row, %r_lm_brow, {k_row_off};"));
                }
                emit_qk_ld(body, ("%r_ld_b", "%r_sp_ka", "%r_k_row", "%r_sp_bc"), (spec.block_kv, 0), &["%r_b0", "%r_b1"]);
                emit_tf32_split(body, &["%r_b0", "%r_b1"], "%r_sb");
                emit_split_products(body, spec.dtype, [&s0, &s1, &s2, &s3]);
            }
            body.extend([
                format!("add.u32 %r_sp_k, %r_sp_k, {mk_bytes};"),
                format!("setp.lt.u32 %p_sp, %r_sp_k, {qk_total_bytes};"),
                "@%p_sp bra L_SP_QK;".into(),
            ]);
        } else {
            let use_x4_b = spec.dtype != MmaDType::Tf32 && s_groups.is_multiple_of(2);
            for step in 0..qk_steps {
                let k_byte = step * mk_bytes;
                emit_smem_ld_addr(body, "%r_ld_a", "%r_q_addr", "%r_q_warp_row", "%r_lm_acol", spec.block_q, q_row_bytes, d_atom_bytes, k_byte, uses_tma, spec.swizzle, "%r_swz");
                crate::codegen::cute::emit_ldmatrix(body, crate::codegen::cute::CopyAtom::LdMatrix { matrices: 4, transpose: false }, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_ld_a");
                let emit_k_addr = |body: &mut Vec<String>, row_reg: &str| {
                    emit_smem_ld_addr(
                        body,
                        "%r_ld_b",
                        "%r_k_addr",
                        row_reg,
                        "%r_lm_bcol",
                        spec.block_kv,
                        q_row_bytes,
                        d_atom_bytes,
                        k_byte,
                        uses_tma,
                        spec.swizzle,
                        "%r_swz",
                    );
                };
                if use_x4_b {
                    let n_pairs = s_groups / 2;
                    let emit_k_x4 = |body: &mut Vec<String>, pair: u32, bank: usize| {
                        let k_row_off = pair * 16;
                        if k_row_off == 0 {
                            body.push("mov.u32 %r_k_row, %r_lm_b4row;".into());
                        } else {
                            body.push(format!("add.u32 %r_k_row, %r_lm_b4row, {k_row_off};"));
                        }
                        emit_k_addr(body, "%r_k_row");
                        let b = if bank == 0 {
                            ["%r_b0", "%r_b1", "%r_b2", "%r_b3"]
                        } else {
                            ["%r_b4", "%r_b5", "%r_b6", "%r_b7"]
                        };
                        crate::codegen::cute::emit_ldmatrix(
                            body,
                            crate::codegen::cute::CopyAtom::LdMatrix { matrices: 4, transpose: false },
                            &b,
                            "%r_ld_b",
                        );
                    };
                    emit_k_x4(body, 0, 0);
                    for p in 0..n_pairs {
                        let cur = (p as usize) & 1;
                        if p + 1 < n_pairs {
                            emit_k_x4(body, p + 1, cur ^ 1);
                        }
                        let (lo_b, hi_b) = if cur == 0 {
                            ("{%r_b0, %r_b1}", "{%r_b2, %r_b3}")
                        } else {
                            ("{%r_b4, %r_b5}", "{%r_b6, %r_b7}")
                        };
                        for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                            let g = p * 2 + sub;
                            let s0 = format!("%f_s{}", g * 4);
                            let s1 = format!("%f_s{}", g * 4 + 1);
                            let s2 = format!("%f_s{}", g * 4 + 2);
                            let s3 = format!("%f_s{}", g * 4 + 3);
                            body.push(mma_op_b("{%r_a0, %r_a1, %r_a2, %r_a3}", b_regs, &s0, &s1, &s2, &s3, &s0, &s1, &s2, &s3));
                        }
                    }
                } else {
                    for g in 0..s_groups {
                        let k_row_off = g * 8;
                        let s0 = format!("%f_s{}", g * 4);
                        let s1 = format!("%f_s{}", g * 4 + 1);
                        let s2 = format!("%f_s{}", g * 4 + 2);
                        let s3 = format!("%f_s{}", g * 4 + 3);
                        if k_row_off == 0 {
                            body.push("mov.u32 %r_k_row, %r_lm_brow;".into());
                        } else {
                            body.push(format!("add.u32 %r_k_row, %r_lm_brow, {k_row_off};"));
                        }
                        emit_k_addr(body, "%r_k_row");
                        crate::codegen::cute::emit_ldmatrix(
                            body,
                            crate::codegen::cute::CopyAtom::LdMatrix { matrices: 2, transpose: false },
                            &["%r_b0", "%r_b1"],
                            "%r_ld_b",
                        );
                        body.push(mma_op("{%r_a0, %r_a1, %r_a2, %r_a3}", &s0, &s1, &s2, &s3, &s0, &s1, &s2, &s3));
                    }
                }
            }
        }
        if rounds {
            body.push("@%p_peak bra L_MMA_PEAKS;".into());
        }
        // Shared full-tile 2-row online softmax packing `P` directly into `%r_p` (zero SMEM P!).
        // TF32 packs 4 registers per `P @ V` step on demand to cap live registers (`-60` regs on `bkv=128`).
        emit_two_row_softmax(body, spec, s_groups);
        if spec.dtype == MmaDType::Tf32 {
            emit_two_row_rescale(body, o_n_tiles);
            emit_two_row_tf32_p_setup(body);
        } else {
            emit_two_row_rescale_and_pack_p(body, spec, o_n_tiles, pv_steps);
        }
        // Register-resident `P @ V` across `pv_steps = block_kv / mk` and `o_n_tiles = head_dim / 8`.
        // For `precision="highest"` 3-part TF32 (`split`), loop `step = 0..pv_steps` in PTX (`L_SP_PV`)
        // to cut unrolled PTX size by `pv_steps`x (`~15k -> ~1k` lines), keeping `ptxas` at 0 B spill.
        if split {
            for r in 0..pv_steps * 4 {
                surface::emit_round_codes(body, spec, &format!("%f_s{r}"));
            }
            body.extend([
                "mov.u32 %r_sp_k, 0;".into(),
                "L_SP_PV:".into(),
                "mov.b32 %r_a0, %f_s0;".into(),
                "mov.b32 %r_a1, %f_s1;".into(),
                "mov.b32 %r_a2, %f_s2;".into(),
                "mov.b32 %r_a3, %f_s3;".into(),
            ]);
            for step in 1..pv_steps {
                let r0 = step * 4;
                body.extend([
                    format!("setp.eq.u32 %p_sp, %r_sp_k, {step};"),
                    format!("@%p_sp mov.b32 %r_a0, %f_s{r0};"),
                    format!("@%p_sp mov.b32 %r_a1, %f_s{};", r0 + 1),
                    format!("@%p_sp mov.b32 %r_a2, %f_s{};", r0 + 2),
                    format!("@%p_sp mov.b32 %r_a3, %f_s{};", r0 + 3),
                ]);
            }
            emit_two_row_tf32_p_shuffle(body, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"]);
            emit_tf32_split(body, &["%r_p0", "%r_p1", "%r_p2", "%r_p3"], "%r_sa");
            body.push(format!("mad.lo.u32 %r_sp_in, %r_sp_k, {mk}, %r_col_lane;"));
            for n_tile in 0..o_n_tiles {
                let n_col_byte = n_tile * n8_bytes;
                let d0 = format!("%f_o{}", n_tile * 4);
                let d1 = format!("%f_o{}", n_tile * 4 + 1);
                let d2 = format!("%f_o{}", n_tile * 4 + 2);
                let d3 = format!("%f_o{}", n_tile * 4 + 3);
                for (reg, dk) in [("%r_b0", 0u32), ("%r_b1", 4u32)] {
                    if dk == 0 {
                        body.push("mov.u32 %r_v_row, %r_sp_in;".into());
                    } else {
                        body.push(format!("add.u32 %r_v_row, %r_sp_in, {dk};"));
                    }
                    if places_part {
                        body.push(format!("mad.lo.u32 %r_v_colb, %r_vpart_col, {elem}, {n_col_byte};"));
                        body.push("add.u32 %r_v_colb, %r_v_colb, %r_v_lane;".into());
                        emit_composed_place(body, &key_layout, ("%r_ld_b", "%r_v_addr"), ("%r_v_row", "%r_v_colb", "%r_v_atom"));
                    } else {
                        emit_smem_ld_addr(body, "%r_ld_b", "%r_v_addr", "%r_v_row", "%r_v_lane", spec.block_kv, v_row_bytes, v_atom_bytes, n_col_byte, uses_tma, v_swz, "%r_swz");
                    }
                    body.push(format!("ld.shared.b32 {reg}, [%r_ld_b];"));
                }
                emit_tf32_split(body, &["%r_b0", "%r_b1"], "%r_sb");
                emit_split_products(body, spec.dtype, [&d0, &d1, &d2, &d3]);
            }
            body.extend([
                "add.u32 %r_sp_k, %r_sp_k, 1;".into(),
                format!("setp.lt.u32 %p_sp, %r_sp_k, {pv_steps};"),
                "@%p_sp bra L_SP_PV;".into(),
            ]);
        } else {
            for step in 0..pv_steps {
                let v_row_base = step * mk;
                let (p_regs_arg, p): (String, Vec<String>) = if spec.dtype == MmaDType::Tf32 {
                    emit_two_row_tf32_p_step(body, spec, step);
                    (
                        "{%r_p0, %r_p1, %r_p2, %r_p3}".into(),
                        vec!["%r_p0".into(), "%r_p1".into(), "%r_p2".into(), "%r_p3".into()],
                    )
                } else {
                    let p_base = step * 4;
                    (
                        format!("{{%r_p{}, %r_p{}, %r_p{}, %r_p{}}}", p_base, p_base + 1, p_base + 2, p_base + 3),
                        (p_base..p_base + 4).map(|i| format!("%r_p{i}")).collect(),
                    )
                };
                let p: Vec<&str> = p.iter().map(String::as_str).collect();
                if spec.dtype == MmaDType::Tf32 {
                    emit_tf32_nearest(body, &p);
                }
                // A `tf32` call's loads below place their own rows.
                if spec.dtype != MmaDType::Tf32 {
                    if v_row_base == 0 {
                        body.push("mov.u32 %r_v_row, %r_lm_arow;".into());
                    } else {
                        body.push(format!("add.u32 %r_v_row, %r_lm_arow, {v_row_base};"));
                    }
                }
                let use_x4_v = spec.dtype != MmaDType::Tf32
                    && !places_part
                    && o_n_tiles.is_multiple_of(2)
                    && (!uses_tma || v_atom_bytes >= 32);
                if use_x4_v {
                    let o_pairs = o_n_tiles / 2;
                    let emit_v_x4 = |body: &mut Vec<String>, pair: u32, bank: usize| {
                        let n_col_byte = pair * 2 * n8_bytes;
                        emit_smem_ld_addr(
                            body,
                            "%r_ld_b",
                            "%r_v_addr",
                            "%r_v_row",
                            "%r_lm_acol",
                            spec.block_kv,
                            v_row_bytes,
                            v_atom_bytes,
                            n_col_byte,
                            uses_tma,
                            v_swz,
                            "%r_swz",
                        );
                        let b = if bank == 0 {
                            ["%r_b0", "%r_b1", "%r_b2", "%r_b3"]
                        } else {
                            ["%r_b4", "%r_b5", "%r_b6", "%r_b7"]
                        };
                        crate::codegen::cute::emit_ldmatrix(
                            body,
                            crate::codegen::cute::CopyAtom::LdMatrix { matrices: 4, transpose: true },
                            &b,
                            "%r_ld_b",
                        );
                    };
                    emit_v_x4(body, 0, 0);
                    for p in 0..o_pairs {
                        let cur = (p as usize) & 1;
                        if p + 1 < o_pairs {
                            emit_v_x4(body, p + 1, cur ^ 1);
                        }
                        let (lo_b, hi_b) = if cur == 0 {
                            ("{%r_b0, %r_b1}", "{%r_b2, %r_b3}")
                        } else {
                            ("{%r_b4, %r_b5}", "{%r_b6, %r_b7}")
                        };
                        for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                            let n_tile = p * 2 + sub;
                            let d0 = format!("%f_o{}", n_tile * 4);
                            let d1 = format!("%f_o{}", n_tile * 4 + 1);
                            let d2 = format!("%f_o{}", n_tile * 4 + 2);
                            let d3 = format!("%f_o{}", n_tile * 4 + 3);
                            body.push(mma_op_b(&p_regs_arg, b_regs, &d0, &d1, &d2, &d3, &d0, &d1, &d2, &d3));
                        }
                    }
                } else {
                    for n_tile in 0..o_n_tiles {
                        let n_col_byte = n_tile * n8_bytes;
                        let d0 = format!("%f_o{}", n_tile * 4);
                        let d1 = format!("%f_o{}", n_tile * 4 + 1);
                        let d2 = format!("%f_o{}", n_tile * 4 + 2);
                        let d3 = format!("%f_o{}", n_tile * 4 + 3);
                        if spec.dtype == MmaDType::Tf32 {
                            // `b0`, `b1` at (key, column) `(t, g)` and `(t + 4, g)`, an fp32 at a time: `ldmatrix` turns only
                            // 16-bit ones.
                            for (reg, dk) in [("%r_b0", 0), ("%r_b1", 4)] {
                                body.push(format!("add.u32 %r_v_row, %r_col_lane, {};", v_row_base + dk));
                                if places_part {
                                    body.push(format!("mad.lo.u32 %r_v_colb, %r_vpart_col, {elem}, {n_col_byte};"));
                                    body.push("add.u32 %r_v_colb, %r_v_colb, %r_v_lane;".into());
                                    emit_composed_place(body, &key_layout, ("%r_ld_b", "%r_v_addr"), ("%r_v_row", "%r_v_colb", "%r_v_atom"));
                                } else {
                                    emit_smem_ld_addr(body, "%r_ld_b", "%r_v_addr", "%r_v_row", "%r_v_lane", spec.block_kv, v_row_bytes, v_atom_bytes, n_col_byte, uses_tma, v_swz, "%r_swz");
                                }
                                body.push(format!("ld.shared.b32 {reg}, [%r_ld_b];"));
                            }
                        } else {
                            if places_part {
                                body.push(format!("mad.lo.u32 %r_v_colb, %r_vpart_col, {elem}, {n_col_byte};"));
                                emit_composed_place(body, &key_layout, ("%r_ld_b", "%r_v_addr"), ("%r_v_row", "%r_v_colb", "%r_v_atom"));
                            } else {
                                emit_smem_ld_addr(
                                    body,
                                    "%r_ld_b",
                                    "%r_v_addr",
                                    "%r_v_row",
                                    "0",
                                    spec.block_kv,
                                    v_row_bytes,
                                    v_atom_bytes,
                                    n_col_byte,
                                    uses_tma,
                                    v_swz,
                                    "%r_swz",
                                );
                            }
                            crate::codegen::cute::emit_ldmatrix(
                                body,
                                crate::codegen::cute::CopyAtom::LdMatrix { matrices: 2, transpose: true },
                                &["%r_b0", "%r_b1"],
                                "%r_ld_b",
                            );
                        }
                        body.push(mma_op(&p_regs_arg, &d0, &d1, &d2, &d3, &d0, &d1, &d2, &d3));
                    }
                }
            }
        }
        if rounds {
            body.extend(["bra L_MMA_STEPPED;".into(), "L_MMA_PEAKS:".into()]);
            emit_two_row_peaks(body, spec, s_groups);
            body.push("L_MMA_STEPPED:".into());
        }
    };
    if skip_bits {
        // Finish Q once before scanning active `spans.bits` KV tile chunks so Q prologue and TF32 rounding run once.
        await_queries(&mut body, "Q_ONCE");
        if !uses_tma {
            crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
            body.push("bar.sync 0;".into());
        }
        if spec.surface.query_prologue.is_some() {
            body.push("shr.u32 %r_pl_w, %r_tid, 5;".into());
            let tile = if uses_tma { surface::QueryTile::Atoms { pitch: spec.block_q, swizzle: spec.swizzle } } else { surface::QueryTile::Rows };
            surface::emit_query_prologue(&mut body, spec, ("%r_q_addr", tile), (spec.block_q, None, "%r_pl_w", threads_per_block / 32), "MS");
            body.push("bar.sync 0;".into());
        }
        if rounds_tiles(spec) {
            emit_tf32_round_tile(&mut body, ("%r_q_addr", raw_q_bytes), ("%r_tid", threads_per_block), "Q");
            body.push("bar.sync 0;".into());
        }
        // Continuous cross-chunk ring: prefills up to `stages` active tiles across 32-tile chunks before
        // consuming the first tile and refills 1-for-1 per step, preserving TMA parity and `LoadsInFlight`
        // overlap across chunk boundaries on both Ampere/Ada `cp.async` and SM120a TMA.
        let stage_stride = ring.stage_stride;
        let smem_base = ring.smem;
        body.extend([
            "mov.u32 %r_q_tiles_tot, %r_kv_tiles;".into(),
            "mov.u32 %r_qchunk, 0;".into(),
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_kv_tiles, 0;".into(),
            "mov.u32 %r_load_stage, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            "mov.u32 %r_in_flight, 0;".into(),
        ]);
        if spec.stages > 1 {
            body.push(format!("mov.u32 %r_pre_left, {};", spec.stages));
        }
        body.extend([
            "L_MF_CHK:".into(),
            "setp.lt.u32 %p_kdone, %r_load_tile, %r_kv_tiles;".into(),
            "@%p_kdone bra L_MF_HAVE;".into(),
            "setp.ge.u32 %p_kdone, %r_qchunk, %r_q_tiles_tot;".into(),
            "@%p_kdone bra L_MF_CONSUME;".into(),
        ]);
        bwd::emit_scan_active_q_chunk(&mut body, spec, skip_smem, "MF");
        body.extend([
            format!("add.u32 %r_qchunk, %r_qchunk, {};", bwd::BWD_Q_CHUNK),
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_kv_tiles, %r_n_active;".into(),
            "bra L_MF_CHK;".into(),
            "L_MF_HAVE:".into(),
            "shl.b32 %r_kv_meta, %r_load_tile, 2;".into(),
            "add.u32 %r_kv_meta, %r_kv_meta, %r_smem32;".into(),
            format!("ld.shared.u32 %r_load_kv, [%r_kv_meta + {}];", skip_smem.active_q_off),
            format!("mad.lo.u32 %r_load_kv, %r_load_kv, {block_kv}, %r_kv0;"),
            format!("mad.lo.u32 %r_sbase, %r_load_stage, {stage_stride}, {smem_base};"),
            "shl.b32 %r_kv_meta, %r_load_stage, 2;".into(),
            "add.u32 %r_kv_meta, %r_kv_meta, %r_smem32;".into(),
        ]);
        if keys_by_tma {
            body.extend([
                "shl.b32 %r_kv_bar, %r_load_stage, 3;".into(),
                "add.u32 %r_kv_bar, %r_kv_bar, %r_kv_bars;".into(),
            ]);
            emit_elected_tma_issue(&mut body, "%p_done", "L_MF_TMA_DONE", false, |body| {
                // Written before `mbarrier.arrive.expect_tx.release.cta` -> visible to all threads after `try_wait.acquire.cta`.
                body.push(format!("st.shared.u32 [%r_kv_meta + {}], %r_load_kv;", skip_smem.stage_meta_off));
                load(body, "%r_load_tile", "MF");
            });
            body.push("bar.warp.sync 0xffffffff;".into());
        } else {
            body.extend([
                "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
                format!("@%p_w0 st.shared.u32 [%r_kv_meta + {}], %r_load_kv;", skip_smem.stage_meta_off),
            ]);
            load(&mut body, "%r_load_tile", "MF");
            crate::codegen::cute::emit_cp_async_commit(&mut body);
        }
        body.extend([
            "add.u32 %r_load_tile, %r_load_tile, 1;".into(),
            "add.u32 %r_load_stage, %r_load_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_load_stage, {};", spec.stages),
            "@%p_wrap mov.u32 %r_load_stage, 0;".into(),
            "add.u32 %r_in_flight, %r_in_flight, 1;".into(),
        ]);
        if spec.stages > 1 {
            body.extend([
                "setp.gt.u32 %p_kdone, %r_pre_left, 0;".into(),
                "@!%p_kdone bra L_MF_CONSUME;".into(),
                "sub.u32 %r_pre_left, %r_pre_left, 1;".into(),
                "setp.gt.u32 %p_kdone, %r_pre_left, 0;".into(),
                "@%p_kdone bra L_MF_CHK;".into(),
            ]);
        }
        body.extend([
            "L_MF_CONSUME:".into(),
            "setp.eq.u32 %p_kdone, %r_in_flight, 0;".into(),
            "@%p_kdone bra L_MMA_EXIT;".into(),
            format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, {smem_base};"),
        ]);
        if keys_by_tma {
            body.extend([
                "shl.b32 %r_kv_bar, %r_stage, 3;".into(),
                "add.u32 %r_kv_bar, %r_kv_bar, %r_kv_bars;".into(),
                "L_MF_SPIN_TMA:".into(),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_kv_bar], %r_par;".into(),
                "@!%p_done bra L_MF_SPIN_TMA;".into(),
            ]);
        } else {
            let max_pend = (spec.stages - 1).min(crate::codegen::prefetch::CP_ASYNC_PENDING);
            for pend in (1..=max_pend).rev() {
                body.extend([
                    format!("setp.le.u32 %p_done, %r_in_flight, {pend};"),
                    format!("@%p_done bra L_MF_CPW_{};", pend - 1),
                ]);
                crate::codegen::cute::emit_cp_async_wait(&mut body, pend);
                body.extend(["bra L_MF_CPW_DONE;".into(), format!("L_MF_CPW_{}:", pend - 1)]);
            }
            crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
            body.extend(["L_MF_CPW_DONE:".into(), "bar.sync 0;".into()]);
        }
        body.extend([
            "shl.b32 %r_kv_meta, %r_stage, 2;".into(),
            "add.u32 %r_kv_meta, %r_kv_meta, %r_smem32;".into(),
            format!("ld.shared.u32 %r_kv, [%r_kv_meta + {}];", skip_smem.stage_meta_off),
        ]);
        step(&mut body);
        if keys_by_tma {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.extend([
            "bar.sync 0;".into(),
            "sub.u32 %r_in_flight, %r_in_flight, 1;".into(),
            "add.u32 %r_stage, %r_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
            "@%p_wrap mov.u32 %r_stage, 0;".into(),
            "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
            "bra L_MF_CHK;".into(),
            "L_MMA_EXIT:".into(),
        ]);
    } else {
        emit_shared_ring(&mut body, ring, copies, "L_MMA_EXIT", &load, &step, &|_| {});
        body.push("L_MMA_EXIT:".into());
        // Without a key tile nothing waited for the queries, which still land in this CTA.
        await_queries(&mut body, "LAST");
        if !uses_tma {
            crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
        }
        // A tile of queries no key reaches (its spans' or its cache's) still keeps `Q'`, which the first step's prologue would
        // have written.
        if spec.surface.query_prologue.is_some_and(|prologue| prologue.keeps) && (spec.surface.spans.is_some() || spec.surface.cache.is_some()) {
            body.extend(["setp.ne.u32 %p_done, %r_kv_tiles, 0;".into(), "@%p_done bra L_PL_WALKED;".into(), "bar.sync 0;".into()]);
            body.push("shr.u32 %r_pl_w, %r_tid, 5;".into());
            let tile = if uses_tma { surface::QueryTile::Atoms { pitch: spec.block_q, swizzle: spec.swizzle } } else { surface::QueryTile::Rows };
            surface::emit_query_prologue(&mut body, spec, ("%r_q_addr", tile), (spec.block_q, None, "%r_pl_w", threads_per_block / 32), "ME");
            body.push("L_PL_WALKED:".into());
        }
    }
    emit_quad_sum_reduce(&mut body, &["%f_l0", "%f_l1"]);
    emit_two_row_o_epilogue(&mut body, spec, o_n_tiles, "L_MMA");
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
    }
    emit_pdl_exit(&mut body, spec.uses_pdl, None);

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, uses_tma, false),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (spec.cluster_ctas > 1).then_some([spec.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: with_ring_registers([surface::surface_registers(spec, &["0", "1"]), value_part_registers(spec), packed_q_tail_registers(spec), key_load_registers(spec, KeyPagePrefetch::None, &[
            "%r_cp", "%r_cp_row", "%r_cp_col", "%r_cp_bytes", "%r_g_row", "%r_dst", "%r_src_size", "%rd_k", "%rd_v", "%rd_ptr",
            "%rd_tmp", "%p_cp_done", "%p_cp_in",
        ]), (spec.packed_heads > 1).then(|| PtxRegDecl::named(PtxType::U32, &["%r_g_head"])).into_iter().collect(),
        places_part.then(|| PtxRegDecl::named(PtxType::U32, &["%r_v_colb", "%r_v_atom"])).into_iter().collect(),
        if spec.dtype == MmaDType::Tf32 {
            [tf32_p_registers().as_slice(), &[PtxRegDecl::named(PtxType::U32, &["%r_v_lane"])]].concat()
        } else {
            Vec::new()
        }, if skip_bits {
            vec![
                PtxRegDecl::named(PtxType::Pred, &["%p_bt", "%p_bt_w", "%p_bt_qok", "%p_bt_ld"]),
                PtxRegDecl::named(
                    PtxType::U32,
                    &[
                        "%r_q_tiles_tot", "%r_qchunk", "%r_n_active", "%r_bt_len", "%r_bt_w0", "%r_bt_q",
                        "%r_bt_i", "%r_bt_any", "%r_bt_t", "%r_bt_v", "%r_bt_bal", "%r_bt_bit", "%r_bt_mask",
                        "%r_bt_slot", "%r_load_stage", "%r_load_tile", "%r_in_flight", "%r_pre_left", "%r_kv_meta",
                    ],
                ),
                PtxRegDecl::named(PtxType::U64, &["%rd_bt_wstride", "%rd_bt_ptr", "%rd_bt_tmp", "%rd_bt_cur"]),
            ]
        } else {
            Vec::new()
        }, tf32_registers(spec), vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_done",
                    "%p_t0",
                    "%p_kdone",
                    "%p_wait",
                    "%p_arr",
                    "%p_mask",
                    "%p_m2",
                    "%p_all_masked0",
                    "%p_all_masked1",
                    "%p_wrap",
                    "%p_cp_done",
                    "%p_cp_in",
                    "%p_zero_l",
                    "%p_lse_w",
                    "%p_in_q",
                    "%p_pos_scale",
                ],
            ),
            PtxRegDecl::bank(PtxType::B32, "%r_p", p_regs),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_bid_q",
                    "%r_bid_bh",
                    "%r_bid_kv",
                    "%r_q_row_base",
                    "%r_q_last",
                    "%r_win_hi",
                    "%r_local_q",
                    "%r_q_r1",
                    "%r_q_tok",
                    "%r_q_tok1",
                    "%r_kv_col",
                    "%r_kv_tok",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_kv_end",
                    "%r_smem32",
                    "%r_q_addr",
                    "%r_kv",
                    "%r_kv0",
                    "%r_kv_tiles",
                    "%r_kv_steps",
                    "%r_kv_smem",
                    "%r_kv_bars",
                    "%r_load_kv",
                    "%r_kidx",
                    "%r_par",
                    "%r_boff",
                    "%r_sbase",
                    "%r_stage",
                    "%r_kv_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_cp",
                    "%r_cp_bytes",
                    "%r_cp_row",
                    "%r_cp_col",
                    "%r_g_row",
                    "%r_src_size",
                    "%r_dst",
                    "%r_lm_arow",
                    "%r_lm_acol",
                    "%r_lm_brow",
                    "%r_lm_b4row",
                    "%r_lm_bcol",
                    "%r_q_warp_row",
                    "%r_k_row",
                    "%r_ld_a",
                    "%r_ld_b",
                    "%r_swz",
                    "%r_v_row",
                    "%r_col_base",
                    "%r_row_cur",
                    "%r_col_cur",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_b2", "%r_b3", "%r_b4", "%r_b5", "%r_b6", "%r_b7"],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_q",
                    "%rd_k",
                    "%rd_v",
                    "%rd_bh_off",
                    "%rd_lse",
                    "%rd_out",
                    "%rd_off",
                    "%rd_tmp",
                    "%rd_ptr",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_o", o_regs),
        ], two_row_fwd_f32_regs(), surface::causal_grid_remap_registers(causal_remap)]
        .concat()),
        body: body.into(),
    }
}

/// Whether a dense `[tile_rows, row_bytes]` 16-byte `cp.async.cg` tile load can use the unrolled
/// branch-free wave schedule (`emit_dense_cp_async_waves`), shared by `sm_80` forward and backward.
const fn can_emit_dense_cp_async(row_bytes: u32, tile_rows: u32, threads_per_block: u32) -> bool {
    if row_bytes == 0 || !row_bytes.is_multiple_of(16) {
        return false;
    }
    let chunks_per_row = row_bytes / 16;
    chunks_per_row.is_power_of_two()
        && chunks_per_row <= threads_per_block
        && tile_rows.is_multiple_of(threads_per_block / chunks_per_row)
}

/// Shared unrolled branch-free dense 16-byte `cp.async.cg` tile loader for `sm_80` forward and backward:
/// computes the head-0 base pointer and CuTe-swizzled (`row_bank_swizzle`) SMEM offset once, then unrolls
/// constant-stride waves with immediate SMEM offsets whenever `rows_per_wave % 8 == 0`.
#[allow(clippy::too_many_arguments)]
fn emit_dense_cp_async_waves(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    (tile_rows, row_bytes, threads_per_block): (u32, u32, u32),
    (src_base0, row_start, seq_reg, smem_base): (&str, &str, &str, &str),
    (col, row, g_row, bytes, dst, src_size, pred_in): (&str, &str, &str, &str, &str, &str, &str),
) {
    let chunks_per_row = row_bytes / 16;
    let rows_per_wave = threads_per_block / chunks_per_row;
    let waves = tile_rows / rows_per_wave;
    let c_mask = chunks_per_row - 1;
    let r_shift = chunks_per_row.trailing_zeros();
    let global_row_stride = match spec.surface.layout {
        AttentionLayout::Bhsd => u64::from(row_bytes),
        AttentionLayout::Bshd => {
            let heads = match side {
                Side::Query => spec.surface.heads.max(1),
                Side::Key => spec.kv_heads(),
            };
            u64::from(heads) * u64::from(row_bytes)
        }
    };
    let row_swz = crate::codegen::tma::row_bank_swizzle(row_bytes);
    body.extend([
        format!("and.b32 {col}, %r_tid, {c_mask};"),
        format!("shl.b32 {col}, {col}, 4;"),
        format!("shr.u32 {row}, %r_tid, {r_shift};"),
        format!("add.u32 {g_row}, {row_start}, {row};"),
        format!("mul.wide.u32 %rd_ptr, {g_row}, {global_row_stride};"),
        format!("cvt.u64.u32 %rd_tmp, {col};"),
        format!("add.u64 %rd_safe, {src_base0}, %rd_tmp;"),
        "add.u64 %rd_ptr, %rd_ptr, %rd_safe;".into(),
        format!("mad.lo.u32 {bytes}, {row}, {row_bytes}, {col};"),
    ]);
    if rows_per_wave.is_multiple_of(8) {
        crate::codegen::tma::emit_swizzle(body, bytes, "%r_swz", row_swz);
        body.push(format!("add.u32 {dst}, {smem_base}, {bytes};"));
    }
    let wave_g_bytes = u64::from(rows_per_wave) * global_row_stride;
    let wave_s_bytes = rows_per_wave * row_bytes;
    for w in 0..waves {
        if w > 0 {
            body.extend([
                format!("add.u32 {g_row}, {g_row}, {rows_per_wave};"),
                format!("add.u64 %rd_ptr, %rd_ptr, {wave_g_bytes};"),
            ]);
        }
        body.extend([
            format!("setp.lt.u32 {pred_in}, {g_row}, {seq_reg};"),
            format!("selp.b64 %rd_use, %rd_ptr, %rd_safe, {pred_in};"),
            format!("selp.u32 {src_size}, 16, 0, {pred_in};"),
        ]);
        let cp_atom = crate::codegen::cute::CopyAtom::CpAsync { bytes: 16, cache_global: true };
        if rows_per_wave.is_multiple_of(8) {
            let imm = w * wave_s_bytes;
            let addr = if imm == 0 { dst.to_string() } else { format!("{dst} + {imm}") };
            crate::codegen::cute::emit_cp_async(body, cp_atom, &addr, "%rd_use", Some(src_size));
        } else {
            let imm = w * wave_s_bytes;
            if imm == 0 {
                body.push(format!("mov.u32 {dst}, {bytes};"));
            } else {
                body.push(format!("add.u32 {dst}, {bytes}, {imm};"));
            }
            crate::codegen::tma::emit_swizzle(body, dst, "%r_swz", row_swz);
            body.push(format!("add.u32 {dst}, {smem_base}, {dst};"));
            crate::codegen::cute::emit_cp_async(body, cp_atom, dst, "%rd_use", Some(src_size));
        }
    }
}

/// Unrolled dense 16-byte `cp.async.cg` tile loader for 128-thread `sm_80` FA2 forward.
#[allow(clippy::too_many_arguments)]
fn emit_fa2_dense_cp_async(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    (tile_rows, row_bytes, threads): (u32, u32, u32),
    src_base0: &str,
    row_start: &str,
    seq_reg: &str,
    smem_base: &str,
    tag: &str,
) {
    if can_emit_dense_cp_async(row_bytes, tile_rows, threads) {
        emit_dense_cp_async_waves(
            body,
            spec,
            side,
            (tile_rows, row_bytes, threads),
            (src_base0, row_start, seq_reg, smem_base),
            ("%r_cp_col", "%r_cp_row", "%r_g_row", "%r_cp_bytes", "%r_dst", "%r_src_size", "%p_cp_in"),
        );
    } else {
        let chunks_per_row = row_bytes / 16;
        let global_row_stride = match spec.surface.layout {
            AttentionLayout::Bhsd => u64::from(row_bytes),
            AttentionLayout::Bshd => {
                let heads = match side {
                    Side::Query => spec.surface.heads.max(1),
                    Side::Key => spec.kv_heads(),
                };
                u64::from(heads) * u64::from(row_bytes)
            }
        };
        let total_chunks = tile_rows * chunks_per_row;
        body.extend([
            "mov.u32 %r_cp, %r_tid;".into(),
            format!("L_FA2_CP_{tag}:"),
            format!("setp.ge.u32 %p_cp_done, %r_cp, {total_chunks};"),
            format!("@%p_cp_done bra L_FA2_CP_END_{tag};"),
        ]);
        surface::emit_div_rem_const(body, ("%r_cp_row", "%r_cp_col"), "%r_cp", chunks_per_row);
        body.extend([
            "shl.b32 %r_cp_col, %r_cp_col, 4;".into(),
            format!("add.u32 %r_g_row, {row_start}, %r_cp_row;"),
            format!("setp.lt.u32 %p_cp_in, %r_g_row, {seq_reg};"),
            "selp.u32 %r_g_row, %r_g_row, 0, %p_cp_in;".into(),
            "selp.u32 %r_src_size, 16, 0, %p_cp_in;".into(),
            format!("mul.wide.u32 %rd_ptr, %r_g_row, {global_row_stride};"),
            "cvt.u64.u32 %rd_tmp, %r_cp_col;".into(),
            "add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into(),
            format!("add.u64 %rd_ptr, %rd_ptr, {src_base0};"),
            format!("mad.lo.u32 %r_cp_bytes, %r_cp_row, {row_bytes}, %r_cp_col;"),
        ]);
        crate::codegen::tma::emit_swizzle(body, "%r_cp_bytes", "%r_swz", crate::codegen::tma::row_bank_swizzle(row_bytes));
        body.push(format!("add.u32 %r_dst, {smem_base}, %r_cp_bytes;"));
        crate::codegen::cute::emit_cp_async(
            body,
            crate::codegen::cute::CopyAtom::CpAsync { bytes: 16, cache_global: true },
            "%r_dst",
            "%rd_ptr",
            Some("%r_src_size"),
        );
        body.extend([
            format!("add.u32 %r_cp, %r_cp, {threads};"),
            format!("bra L_FA2_CP_{tag};"),
            format!("L_FA2_CP_END_{tag}:"),
        ]);
    }
}

/// Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) single-stage split K-then-V FlashAttention-2 forward:
/// supports both 2-fragment-per-warp (`m_frags=2`, 128t: `128x128 D64` 49 KiB, `128x64 D128` 65 KiB)
/// and 1-fragment-per-warp (`m_frags=1`, `128x64 D256` 256t 129 KiB, `64x64 D256` 128t 97 KiB),
/// overlapping `V[t]` behind `QK[t]` + softmax and `K[t+1]` behind softmax + `P @ V[t]`.
fn build_mma_sync_split_kv_fwd_kernel(spec: &AttentionCodegenSpec, threads_per_block: u32, m_frags: u32) -> PtxKernel {
    let two_frag = m_frags == 2;
    let warp_q_rows = 16 * m_frags;
    let mk = 16u32;
    let mk_bytes = 32u32;
    let n8_bytes = 16u32;
    let block_q = spec.block_q;
    let block_kv = spec.block_kv;
    let head_cols = spec.head_cols();
    let value_cols = spec.value_cols();
    let q_row_bytes = head_cols * 2;
    let v_row_bytes = value_cols * 2;
    let q_bytes = align_up(block_q * q_row_bytes, 1024);
    let k_bytes = align_up(block_kv * q_row_bytes, 1024);
    let q_off = 1024u32;
    let k_off = q_off + q_bytes;
    let v_off = k_off + k_bytes;

    let qk_steps = head_cols / mk;
    let pv_steps = block_kv / mk;
    let s_groups = block_kv / 8;
    let s_pairs = s_groups / 2;
    let s_regs = s_groups * 4;
    let o_n_tiles = value_cols / 8;
    let o_pairs = o_n_tiles / 2;
    let o_regs = o_n_tiles * 4;
    let p_regs = pv_steps * 4;
    let fused_scale = fused_softmax_scale(spec);
    let growth = softmax_rescale_growth(spec);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let pack_op = match spec.dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };
    let mma_op = |a_regs: &str, b_regs: &str, d0: &str, d1: &str, d2: &str, d3: &str| {
        spec.dtype.mma_sync_instruction(
            &format!("{{{d0}, {d1}, {d2}, {d3}}}"),
            a_regs,
            b_regs,
            &format!("{{{d0}, {d1}, {d2}, {d3}}}"),
            "%r_sfa",
            "%r_sfb",
        )
    };

    let mut body: Vec<String> = Vec::with_capacity(512);
    let local_q_init = format!("mad.lo.u32 %r_local_q, %r_warp, {warp_q_rows}, %r_group;");
    let causal_remap = emit_two_row_fwd_prologue(
        &mut body,
        spec,
        &[
            "shr.u32 %r_warp, %r_tid, 5;",
            "shr.u32 %r_group, %r_lane, 2;",
            "and.b32 %r_col_lane, %r_lane, 3;",
            &local_q_init,
        ],
    );
    emit_forward_heads_remapped(&mut body, spec, causal_remap);
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
    }
    body.extend([
        "add.u32 %r_q_tok, %r_q_row_base, %r_local_q;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
        format!("add.u32 %r_k_addr, %r_smem32, {k_off};"),
        format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
        "ld.param.u64 %rd_q, [ptr_q];".into(),
        "cvta.to.global.u64 %rd_q, %rd_q;".into(),
        "ld.param.u64 %rd_k, [ptr_k];".into(),
        "cvta.to.global.u64 %rd_k, %rd_k;".into(),
        "ld.param.u64 %rd_v, [ptr_v];".into(),
        "cvta.to.global.u64 %rd_v, %rd_v;".into(),
        "mov.u32 %r_zero, 0;".into(),
    ]);
    // Precompute head-0 base pointers once (`%rd_q0`, `%rd_k0`, `%rd_v0`) for zero-mul dense `cp.async.cg`.
    surface::emit_row_address(&mut body, spec, Side::Query, "%rd_q0", "%rd_q", ("%r_zero", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), q_row_bytes);
    surface::emit_row_address(&mut body, spec, Side::Key, "%rd_k0", "%rd_k", ("%r_zero", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head"), q_row_bytes);
    surface::emit_row_address(&mut body, spec, Side::Key, "%rd_v0", "%rd_v", ("%r_zero", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head"), v_row_bytes);

    // Initialize running softmax state & output accumulators.
    body.extend([
        "mov.f32 %f_m0, 0fFF800000;".into(),
        "mov.f32 %f_m1, 0fFF800000;".into(),
        "mov.f32 %f_l0, 0f00000000;".into(),
        "mov.f32 %f_l1, 0f00000000;".into(),
    ]);
    if two_frag {
        body.extend([
            "mov.f32 %f_m2, 0fFF800000;".into(),
            "mov.f32 %f_m3, 0fFF800000;".into(),
            "mov.f32 %f_l2, 0f00000000;".into(),
            "mov.f32 %f_l3, 0f00000000;".into(),
        ]);
    }
    for i in 0..o_regs {
        body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
        if two_frag {
            body.push(format!("mov.f32 %f_u{i}, 0f00000000;"));
        }
    }

    emit_kv_loop_bounds(&mut body, spec, threads_per_block, 0);
    body.extend([
        "setp.ge.u32 %p_kdone, %r_kv, %r_kv_end;".into(),
        "@%p_kdone bra L_FA2_EPILOGUE;".into(),
        "and.b32 %r_lm_arow, %r_lane, 15;".into(),
        "and.b32 %r_lm_acol, %r_lane, 16;".into(),
        "and.b32 %r_lm_b4row, %r_lane, 7;".into(),
        "shr.u32 %r_k_row, %r_lm_acol, 1;".into(),
        "add.u32 %r_lm_b4row, %r_lm_b4row, %r_k_row;".into(),
        "and.b32 %r_lm_bcol, %r_lane, 8;".into(),
        "shl.b32 %r_lm_bcol, %r_lm_bcol, 1;".into(),
        format!("mad.lo.u32 %r_q_warp_row, %r_warp, {warp_q_rows}, %r_lm_arow;"),
        "shl.b32 %r_kv_col, %r_col_lane, 1;".into(),
    ]);
    // Prologue: launch Group 0 (`Q + K[0]`) and Group 1 (`V[0]`) back-to-back without waiting between
    // independent destinations, then wait only for `Q + K[0]` (`wait_group 1`) while `V[0]` overlaps `QK[0]`.
    emit_fa2_dense_cp_async(&mut body, spec, Side::Query, (block_q, q_row_bytes, threads_per_block), "%rd_q0", "%r_q_row_base", "%r_seq_q", "%r_q_addr", "Q");
    emit_fa2_dense_cp_async(&mut body, spec, Side::Key, (block_kv, q_row_bytes, threads_per_block), "%rd_k0", "%r_kv", "%r_seq_kv", "%r_k_addr", "K0");
    crate::codegen::cute::emit_cp_async_commit(&mut body);
    emit_fa2_dense_cp_async(&mut body, spec, Side::Key, (block_kv, v_row_bytes, threads_per_block), "%rd_v0", "%r_kv", "%r_seq_kv", "%r_v_addr", "V0");
    crate::codegen::cute::emit_cp_async_commit(&mut body);
    crate::codegen::cute::emit_cp_async_wait(&mut body, 1);
    let multi_kv_tile = mask_may_walk_multiple_tiles(true, spec.walk_mask(), spec.block_q, spec.block_kv, 1);
    body.extend([
        "bar.sync 0;".into(),
        // `%p_kdone` = true on tile 0 (specializes first tile to skip `alpha` ex2 & `O * 0` rescale), false after.
        "setp.eq.u32 %p_kdone, %r_zero, 0;".into(),
    ]);
    if multi_kv_tile {
        body.push("L_FA2_LOOP:".into());
    }

    // 2. S = Q @ K[t]^T (`m_frags` 16-row fragments sharing every `ldmatrix.x4` K load).
    let qk_double_b = s_regs < 64;
    for i in 0..s_regs {
        body.push(format!("mov.f32 %f_s{i}, 0f00000000;"));
        if two_frag {
            body.push(format!("mov.f32 %f_t{i}, 0f00000000;"));
        }
    }
    let emit_q_a = |body: &mut Vec<String>, ks: u32, frag: u32| {
        let k_byte = ks * mk_bytes;
        let (row, regs) = if frag == 0 {
            ("%r_q_warp_row", ["%r_a0", "%r_a1", "%r_a2", "%r_a3"])
        } else {
            body.push("add.u32 %r_k_row, %r_q_warp_row, 16;".into());
            ("%r_k_row", ["%r_a4", "%r_a5", "%r_a6", "%r_a7"])
        };
        emit_smem_ld_addr(body, "%r_ld_a", "%r_q_addr", row, "%r_lm_acol", block_q, q_row_bytes, q_row_bytes, k_byte, false, SwizzleMode::None, "%r_swz");
        crate::codegen::cute::emit_ldmatrix(body, crate::codegen::cute::CopyAtom::LdMatrix { matrices: 4, transpose: false }, &regs, "%r_ld_a");
    };
    let emit_k_x4 = |body: &mut Vec<String>, ks: u32, pair: u32, bank: usize| {
        let k_byte = ks * mk_bytes;
        let k_row_off = pair * 16;
        if k_row_off == 0 {
            body.push("mov.u32 %r_k_row, %r_lm_b4row;".into());
        } else {
            body.push(format!("add.u32 %r_k_row, %r_lm_b4row, {k_row_off};"));
        }
        emit_smem_ld_addr(body, "%r_ld_b", "%r_k_addr", "%r_k_row", "%r_lm_bcol", block_kv, q_row_bytes, q_row_bytes, k_byte, false, SwizzleMode::None, "%r_swz");
        let b = if bank == 0 { ["%r_b0", "%r_b1", "%r_b2", "%r_b3"] } else { ["%r_b4", "%r_b5", "%r_b6", "%r_b7"] };
        crate::codegen::cute::emit_ldmatrix(body, crate::codegen::cute::CopyAtom::LdMatrix { matrices: 4, transpose: false }, &b, "%r_ld_b");
    };
    if qk_double_b {
        emit_q_a(&mut body, 0, 0);
        if two_frag {
            emit_q_a(&mut body, 0, 1);
        }
        emit_k_x4(&mut body, 0, 0, 0);
        for ks in 0..qk_steps {
            for p in 0..s_pairs {
                let cur = ((ks * s_pairs + p) as usize) & 1;
                let (lo_b, hi_b) = if cur == 0 {
                    ("{%r_b0, %r_b1}", "{%r_b2, %r_b3}")
                } else {
                    ("{%r_b4, %r_b5}", "{%r_b6, %r_b7}")
                };
                if p + 1 < s_pairs {
                    emit_k_x4(&mut body, ks, p + 1, cur ^ 1);
                    for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                        let r = (p * 2 + sub) * 4;
                        body.push(mma_op("{%r_a0, %r_a1, %r_a2, %r_a3}", b_regs, &format!("%f_s{r}"), &format!("%f_s{}", r + 1), &format!("%f_s{}", r + 2), &format!("%f_s{}", r + 3)));
                        if two_frag {
                            body.push(mma_op("{%r_a4, %r_a5, %r_a6, %r_a7}", b_regs, &format!("%f_t{r}"), &format!("%f_t{}", r + 1), &format!("%f_t{}", r + 2), &format!("%f_t{}", r + 3)));
                        }
                    }
                } else {
                    if ks + 1 < qk_steps {
                        emit_k_x4(&mut body, ks + 1, 0, cur ^ 1);
                    }
                    for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                        let r = (p * 2 + sub) * 4;
                        body.push(mma_op("{%r_a0, %r_a1, %r_a2, %r_a3}", b_regs, &format!("%f_s{r}"), &format!("%f_s{}", r + 1), &format!("%f_s{}", r + 2), &format!("%f_s{}", r + 3)));
                    }
                    if ks + 1 < qk_steps {
                        emit_q_a(&mut body, ks + 1, 0);
                    }
                    if two_frag {
                        for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                            let r = (p * 2 + sub) * 4;
                            body.push(mma_op("{%r_a4, %r_a5, %r_a6, %r_a7}", b_regs, &format!("%f_t{r}"), &format!("%f_t{}", r + 1), &format!("%f_t{}", r + 2), &format!("%f_t{}", r + 3)));
                        }
                        if ks + 1 < qk_steps {
                            emit_q_a(&mut body, ks + 1, 1);
                        }
                    }
                }
            }
        }
    } else {
        for ks in 0..qk_steps {
            emit_q_a(&mut body, ks, 0);
            if two_frag {
                emit_q_a(&mut body, ks, 1);
            }
            for p in 0..s_pairs {
                emit_k_x4(&mut body, ks, p, 0);
                for (sub, b_regs) in [(0u32, "{%r_b0, %r_b1}"), (1u32, "{%r_b2, %r_b3}")] {
                    let r = (p * 2 + sub) * 4;
                    body.push(mma_op("{%r_a0, %r_a1, %r_a2, %r_a3}", b_regs, &format!("%f_s{r}"), &format!("%f_s{}", r + 1), &format!("%f_s{}", r + 2), &format!("%f_s{}", r + 3)));
                    if two_frag {
                        body.push(mma_op("{%r_a4, %r_a5, %r_a6, %r_a7}", b_regs, &format!("%f_t{r}"), &format!("%f_t{}", r + 1), &format!("%f_t{}", r + 2), &format!("%f_t{}", r + 3)));
                    }
                }
            }
            if ks + 1 < qk_steps {
                body.push("bar.warp.sync 0xffffffff;".into());
            }
        }
    }

    // 3. K[t] is consumed — launch K[t+1] asynchronously so it overlaps both softmax and P @ V[t].
    if multi_kv_tile {
        body.extend([
            "bar.sync 0;".into(),
            format!("add.u32 %r_kv_next, %r_kv, {block_kv};"),
            "setp.lt.u32 %p_more, %r_kv_next, %r_kv_end;".into(),
            "@!%p_more bra L_FA2_NO_NEXT_K;".into(),
        ]);
        emit_fa2_dense_cp_async(&mut body, spec, Side::Key, (block_kv, q_row_bytes, threads_per_block), "%rd_k0", "%r_kv_next", "%r_seq_kv", "%r_k_addr", "KN");
        crate::codegen::cute::emit_cp_async_commit(&mut body);
        body.push("L_FA2_NO_NEXT_K:".into());
    }

    // 4. Online softmax + lazy rescale + register-packed P for each 16-row fragment sequentially,
    //    so `%f_s` dies into `%r_p` (`-32` regs) before `%f_t` runs its score-max/mask/pack pass.
    //    Recompute `%r_q_tok1/2/3` locally inside each fragment's cut branch instead of holding 3 extra live regs.
    let [row0, row1, row2, row3] = ["0", "1", "2", "3"].map(|s| surface::query_row(spec, s));
    let frag_specs = [
        (0u32, "%f_s", "%f_o", "%r_p", (0u32, 8u32, "%r_q_tok", "%r_q_tok1", &row0, &row1), ("%f_m0", "%f_m1"), ("%f_l0", "%f_l1")),
        (1u32, "%f_t", "%f_u", "%r_q", (16u32, 24u32, "%r_q_tok2", "%r_q_tok3", &row2, &row3), ("%f_m2", "%f_m3"), ("%f_l2", "%f_l3")),
    ];
    for &(frag, s_bank, o_bank, p_bank, (row_off_a, row_off_b, q_a, q_b, r_a, r_b), (m_a, m_b), (l_a, l_b)) in
        &frag_specs[..m_frags as usize]
    {
        if fused_scale {
            let ps_lbl = format!("L_FA2_PS_{frag}");
            body.push(format!("@%p_pos_scale bra {ps_lbl};"));
            for r in 0..s_regs {
                body.push(format!("mul.rn.f32 {s_bank}{r}, {s_bank}{r}, %f_scale;"));
            }
            body.push(format!("{ps_lbl}:"));
        }
        body.extend([
            "mov.f32 %f_row_max0, 0fFF800000;".into(),
            "mov.f32 %f_m0_new, 0fFF800000;".into(),
            "mov.f32 %f_row_max1, 0fFF800000;".into(),
            "mov.f32 %f_m1_new, 0fFF800000;".into(),
        ]);
        let emit_frag_score_max = |body: &mut Vec<String>, cut: bool| {
            for g in 0..s_groups {
                let r0 = g * 4;
                for (col_delta, top_r, bot_r, max0, max1) in [
                    (0u32, r0, r0 + 2, "%f_row_max0", "%f_row_max1"),
                    (1u32, r0 + 1, r0 + 3, "%f_m0_new", "%f_m1_new"),
                ] {
                    if cut {
                        if g == 0 && col_delta == 0 {
                            body.push("add.u32 %r_kv_tok, %r_kv, %r_kv_col;".into());
                        } else if col_delta == 1 {
                            body.push("add.u32 %r_kv_tok, %r_kv_tok, 1;".into());
                        } else {
                            body.push("add.u32 %r_kv_tok, %r_kv_tok, 7;".into());
                        }
                    }
                    for (q_reg, idx, max_reg) in [(q_a, top_r, max0), (q_b, bot_r, max1)] {
                        let sr = format!("{s_bank}{idx}");
                        if !fused_scale {
                            body.push(format!("mul.rn.f32 {sr}, {sr}, %f_scale;"));
                        }
                        emit_forward_softcap(body, spec, &sr);
                        if cut {
                            emit_score_mask_pred(body, spec, (q_reg, q_reg), "%r_kv_tok");
                            body.push(format!("selp.f32 {sr}, {sr}, 0fFF800000, %p_mask;"));
                        }
                        body.push(format!("max.f32 {max_reg}, {max_reg}, {sr};"));
                    }
                }
            }
        };
        if row_off_a > 0 {
            body.push(format!("add.u32 {q_a}, %r_q_tok, {row_off_a};"));
        }
        body.push(format!("add.u32 {q_b}, %r_q_tok, {row_off_b};"));
        let (masked_lbl, scored_lbl) = (format!("L_FA2_SM_MASK_{frag}"), format!("L_FA2_SM_DONE_{frag}"));
        emit_tile_cut_check(&mut body, spec, (r_a, r_b), &[], &masked_lbl);
        emit_frag_score_max(&mut body, false);
        body.extend([format!("bra {scored_lbl};"), format!("{masked_lbl}:")]);
        emit_frag_score_max(&mut body, true);
        body.extend([
            format!("{scored_lbl}:"),
            "max.f32 %f_row_max0, %f_row_max0, %f_m0_new;".into(),
            "max.f32 %f_row_max1, %f_row_max1, %f_m1_new;".into(),
        ]);
        for row_max in ["%f_row_max0", "%f_row_max1"] {
            for delta in [2u32, 1u32] {
                body.extend([
                    format!("mov.b32 %b_shfl_in, {row_max};"),
                    format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"),
                    "mov.b32 %f_shfl, %b_shfl_out;".into(),
                    format!("max.f32 {row_max}, {row_max}, %f_shfl;"),
                ]);
            }
        }
        body.extend([
            format!("max.f32 %f_m0_new, {m_a}, %f_row_max0;"),
            format!("max.f32 %f_m1_new, {m_b}, %f_row_max1;"),
        ]);
        if growth > 0.0 && multi_kv_tile {
            body.push(format!("sub.f32 %f_tmp, %f_m0_new, {m_a};"));
            if fused_scale {
                body.push("mul.f32 %f_tmp, %f_tmp, %f_s_eff;".into());
            }
            body.push(format!("setp.gt.f32 %p_mask, %f_tmp, 0f{:08X};", growth.to_bits()));
            body.push(format!("sub.f32 %f_tmp, %f_m1_new, {m_b};"));
            if fused_scale {
                body.push("mul.f32 %f_tmp, %f_tmp, %f_s_eff;".into());
            }
            body.extend([
                format!("setp.gt.f32 %p_m2, %f_tmp, 0f{:08X};", growth.to_bits()),
                "or.pred %p_mask, %p_mask, %p_m2;".into(),
                "vote.sync.ballot.b32 %r_ballot, %p_mask, 0xffffffff;".into(),
                "setp.ne.u32 %p_mask, %r_ballot, 0;".into(),
                format!("@!%p_mask mov.f32 %f_m0_new, {m_a};"),
                format!("@!%p_mask mov.f32 %f_m1_new, {m_b};"),
            ]);
        }
        for (m_reg, m_new, alpha_reg, all_masked_p) in [
            (m_a, "%f_m0_new", "%f_alpha0", "%p_all_masked0"),
            (m_b, "%f_m1_new", "%f_alpha1", "%p_all_masked1"),
        ] {
            body.push(format!("setp.eq.f32 {all_masked_p}, {m_new}, 0fFF800000;"));
            if multi_kv_tile {
                body.push(format!("sub.f32 {alpha_reg}, {m_reg}, {m_new};"));
                if fused_scale {
                    body.push(format!("mul.f32 {alpha_reg}, {alpha_reg}, %f_s_eff;"));
                }
                body.push(format!("selp.f32 {alpha_reg}, 0f00000000, {alpha_reg}, {all_masked_p};"));
                body.push(format!("{ex2} {alpha_reg}, {alpha_reg};"));
            }
            body.push(format!("mov.f32 {m_reg}, {m_new};"));
        }
        if fused_scale {
            body.extend([
                format!("mul.f32 %f_m0_new, {m_a}, %f_s_eff;"),
                "neg.f32 %f_m0_new, %f_m0_new;".into(),
                "selp.f32 %f_m0_new, 0f00000000, %f_m0_new, %p_all_masked0;".into(),
                format!("mul.f32 %f_m1_new, {m_b}, %f_s_eff;"),
                "neg.f32 %f_m1_new, %f_m1_new;".into(),
                "selp.f32 %f_m1_new, 0f00000000, %f_m1_new, %p_all_masked1;".into(),
            ]);
        } else {
            body.extend([
                format!("selp.f32 %f_m0_new, 0f00000000, {m_a}, %p_all_masked0;"),
                format!("selp.f32 %f_m1_new, 0f00000000, {m_b}, %p_all_masked1;"),
            ]);
        }
        body.extend([
            "mov.f32 %f_row_sum0, 0f00000000;".into(),
            "mov.f32 %f_row_max0, 0f00000000;".into(),
            "mov.f32 %f_row_sum1, 0f00000000;".into(),
            "mov.f32 %f_row_max1, 0f00000000;".into(),
        ]);
        // Fuse `ex2`, 2-way row sum accumulation, and 16-bit `P` packing per `pv_step` so FP32 score registers
        // die immediately before the `row_sum` reduction and conditional `O` rescale branch.
        for step in 0..pv_steps {
            let g0 = step * 2;
            let g1 = g0 + 1;
            for g in [g0, g1] {
                let r0 = g * 4;
                for (m_sub, regs) in [("%f_m0_new", [r0, r0 + 1]), ("%f_m1_new", [r0 + 2, r0 + 3])] {
                    for r in regs {
                        if fused_scale {
                            body.push(format!("fma.rn.f32 {s_bank}{r}, {s_bank}{r}, %f_s_eff, {m_sub};"));
                        } else {
                            body.push(format!("sub.f32 {s_bank}{r}, {s_bank}{r}, {m_sub};"));
                        }
                    }
                }
                for r in r0..r0 + 4 {
                    body.push(format!("{ex2} {s_bank}{r}, {s_bank}{r};"));
                }
                body.extend([
                    format!("add.f32 %f_row_sum0, %f_row_sum0, {s_bank}{r0};"),
                    format!("add.f32 %f_row_max0, %f_row_max0, {s_bank}{};", r0 + 1),
                    format!("add.f32 %f_row_sum1, %f_row_sum1, {s_bank}{};", r0 + 2),
                    format!("add.f32 %f_row_max1, %f_row_max1, {s_bank}{};", r0 + 3),
                ]);
            }
            let p_base = step * 4;
            let (s0, s1) = (g0 * 4, g1 * 4);
            body.extend([
                format!("{pack_op} {p_bank}{p_base}, {s_bank}{}, {s_bank}{s0};", s0 + 1),
                format!("{pack_op} {p_bank}{}, {s_bank}{}, {s_bank}{};", p_base + 1, s0 + 3, s0 + 2),
                format!("{pack_op} {p_bank}{}, {s_bank}{}, {s_bank}{s1};", p_base + 2, s1 + 1),
                format!("{pack_op} {p_bank}{}, {s_bank}{}, {s_bank}{};", p_base + 3, s1 + 3, s1 + 2),
            ]);
        }
        body.extend([
            "add.f32 %f_row_sum0, %f_row_sum0, %f_row_max0;".into(),
            "add.f32 %f_row_sum1, %f_row_sum1, %f_row_max1;".into(),
        ]);
        // Keep lane-local `row_sum` inside the KV loop (deferring the 4-lane quad butterfly shuffle to once in
        // the epilogue, since `alpha` is uniform across each 4-lane row) and skip `O * alpha` rescale on tile 0.
        if multi_kv_tile {
            let first_lbl = format!("L_FA2_FIRST_L_{frag}");
            let done_l_lbl = format!("L_FA2_DONE_L_{frag}");
            body.extend([
                format!("@%p_kdone bra {first_lbl};"),
                format!("fma.rn.f32 {l_a}, {l_a}, %f_alpha0, %f_row_sum0;"),
                format!("fma.rn.f32 {l_b}, {l_b}, %f_alpha1, %f_row_sum1;"),
            ]);
            let skip_lbl = format!("L_FA2_SKIP_RSC_{frag}");
            body.extend([
                "setp.ne.f32 %p_mask, %f_alpha0, 0f3f800000;".into(),
                "setp.ne.f32 %p_m2, %f_alpha1, 0f3f800000;".into(),
                "or.pred %p_mask, %p_mask, %p_m2;".into(),
                "vote.sync.ballot.b32 %r_ballot, %p_mask, 0xffffffff;".into(),
                "setp.eq.u32 %p_mask, %r_ballot, 0;".into(),
                format!("@%p_mask bra {skip_lbl};"),
            ]);
            for g in 0..o_n_tiles {
                let r0 = g * 4;
                body.push(format!("mul.f32 {o_bank}{r0}, {o_bank}{r0}, %f_alpha0;"));
                body.push(format!("mul.f32 {o_bank}{}, {o_bank}{}, %f_alpha0;", r0 + 1, r0 + 1));
                body.push(format!("mul.f32 {o_bank}{}, {o_bank}{}, %f_alpha1;", r0 + 2, r0 + 2));
                body.push(format!("mul.f32 {o_bank}{}, {o_bank}{}, %f_alpha1;", r0 + 3, r0 + 3));
            }
            body.extend([
                format!("{skip_lbl}:"),
                format!("bra {done_l_lbl};"),
                format!("{first_lbl}:"),
                format!("mov.f32 {l_a}, %f_row_sum0;"),
                format!("mov.f32 {l_b}, %f_row_sum1;"),
                format!("{done_l_lbl}:"),
                "bar.warp.sync 0xffffffff;".into(),
            ]);
        } else {
            body.extend([
                format!("mov.f32 {l_a}, %f_row_sum0;"),
                format!("mov.f32 {l_b}, %f_row_sum1;"),
                "bar.warp.sync 0xffffffff;".into(),
            ]);
        }
    }

    // 5. Wait for V[t] only (leaving K[t+1] in flight while P @ V[t] executes).
    if multi_kv_tile {
        body.push("@!%p_more bra L_FA2_WV0;".into());
        crate::codegen::cute::emit_cp_async_wait(&mut body, 1);
        body.extend(["bra L_FA2_WV_DONE;".into(), "L_FA2_WV0:".into()]);
        crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
        body.extend(["L_FA2_WV_DONE:".into(), "bar.sync 0;".into()]);
    } else {
        crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
        body.push("bar.sync 0;".into());
    }

    // 6. O_m0 += P_m0 @ V[t] and O_m1 += P_m1 @ V[t] sharing every double-buffered `ldmatrix.x4.trans` V load.
    for step in 0..pv_steps {
        let v_row_base = step * mk;
        let p_base = step * 4;
        let p0_regs = format!("{{%r_p{p_base}, %r_p{}, %r_p{}, %r_p{}}}", p_base + 1, p_base + 2, p_base + 3);
        let p1_regs = format!("{{%r_q{p_base}, %r_q{}, %r_q{}, %r_q{}}}", p_base + 1, p_base + 2, p_base + 3);
        if v_row_base == 0 {
            body.push("mov.u32 %r_v_row, %r_lm_arow;".into());
        } else {
            body.push(format!("add.u32 %r_v_row, %r_lm_arow, {v_row_base};"));
        }
        let emit_v_x4 = |body: &mut Vec<String>, pair: u32, bank: usize| {
            let n_col_byte = pair * 2 * n8_bytes;
            emit_smem_ld_addr(body, "%r_ld_b", "%r_v_addr", "%r_v_row", "%r_lm_acol", block_kv, v_row_bytes, v_row_bytes, n_col_byte, false, SwizzleMode::None, "%r_swz");
            let b = if bank == 0 { ["%r_b0", "%r_b1", "%r_b2", "%r_b3"] } else { ["%r_b4", "%r_b5", "%r_b6", "%r_b7"] };
            crate::codegen::cute::emit_ldmatrix(body, crate::codegen::cute::CopyAtom::LdMatrix { matrices: 4, transpose: true }, &b, "%r_ld_b");
        };
        emit_v_x4(&mut body, 0, 0);
        for p in 0..o_pairs {
            let cur = (p as usize) & 1;
            if p + 1 < o_pairs {
                emit_v_x4(&mut body, p + 1, cur ^ 1);
            }
            let (lo_b, hi_b) = if cur == 0 {
                ("{%r_b0, %r_b1}", "{%r_b2, %r_b3}")
            } else {
                ("{%r_b4, %r_b5}", "{%r_b6, %r_b7}")
            };
            for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                let nt = p * 2 + sub;
                let r = nt * 4;
                body.push(mma_op(&p0_regs, b_regs, &format!("%f_o{r}"), &format!("%f_o{}", r + 1), &format!("%f_o{}", r + 2), &format!("%f_o{}", r + 3)));
                if two_frag {
                    body.push(mma_op(&p1_regs, b_regs, &format!("%f_u{r}"), &format!("%f_u{}", r + 1), &format!("%f_u{}", r + 2), &format!("%f_u{}", r + 3)));
                }
            }
        }
    }
    // 7. Release `V[t]` via `bar.sync 0`, launch `V[t+1]` BEFORE waiting on `K[t+1]` (`NeededWaits`:
    //    `V[t+1]` does not depend on `K[t+1]`), then wait only for `K[t+1]` (`wait_group 1`) while `V[t+1]`
    //    flies across `QK[t+1]`.
    if multi_kv_tile {
        body.extend([
            "@!%p_more bra L_FA2_EPILOGUE;".into(),
            "bar.sync 0;".into(),
            "mov.u32 %r_kv, %r_kv_next;".into(),
        ]);
        emit_fa2_dense_cp_async(&mut body, spec, Side::Key, (block_kv, v_row_bytes, threads_per_block), "%rd_v0", "%r_kv", "%r_seq_kv", "%r_v_addr", "VN");
        crate::codegen::cute::emit_cp_async_commit(&mut body);
        crate::codegen::cute::emit_cp_async_wait(&mut body, 1);
        body.extend([
            "bar.sync 0;".into(),
            "setp.ne.u32 %p_kdone, %r_zero, 0;".into(),
            "bra L_FA2_LOOP;".into(),
        ]);
    }
    body.extend([
        "L_FA2_EPILOGUE:".into(),
        "add.u32 %r_q_tok1, %r_q_tok, 8;".into(),
    ]);
    if two_frag {
        body.extend([
            "add.u32 %r_q_tok2, %r_q_tok, 16;".into(),
            "add.u32 %r_q_tok3, %r_q_tok, 24;".into(),
        ]);
        emit_quad_sum_reduce(&mut body, &["%f_l0", "%f_l1", "%f_l2", "%f_l3"]);
    } else {
        emit_quad_sum_reduce(&mut body, &["%f_l0", "%f_l1"]);
    }
    // Coalesced 16-byte `st.global.v4.b32` SMEM-staged `O` epilogue for narrow 16-bit outputs: reuses `%r_q_addr`
    // (already dead after the KV loop, `block_q x D` bytes) with bank-conflict-free row XOR swizzle so all threads
    // emit full 128B-sector coalesced global writes instead of half-sector 4-byte `st.global.b32`.
    let o_chunks = v_row_bytes / 16;
    let coalesced_narrow_o = spec.narrow_output()
        && spec.head_dim == spec.value_dim
        && v_row_bytes.is_multiple_of(16)
        && o_chunks.is_power_of_two()
        && o_chunks <= threads_per_block
        && block_q.is_multiple_of(threads_per_block / o_chunks)
        && (threads_per_block / o_chunks).is_multiple_of(8);
    if coalesced_narrow_o {
        body.push("bar.sync 0;".into());
        body.push("setp.eq.u32 %p_lse_w, %r_col_lane, 0;".into());
        body.push("shl.b32 %r_col_base, %r_col_lane, 2;".into());
        let lse_frags = [
            (0u32, &row0, &row1, "%f_m0", "%f_m1", "%f_l0", "%f_l1"),
            (1u32, &row2, &row3, "%f_m2", "%f_m3", "%f_l2", "%f_l3"),
        ];
        for &(frag, r_a, r_b, m_a, m_b, l_a, l_b) in &lse_frags[..m_frags as usize] {
            if fused_softmax_scale(spec) {
                for m in [m_a, m_b] {
                    body.extend([
                        format!("setp.ne.f32 %p_zero_l, {m}, 0fFF800000;"),
                        format!("@%p_zero_l mul.f32 {m}, {m}, %f_s_eff;"),
                    ]);
                }
            }
            emit_lse_store_regs(&mut body, spec, r_a, m_a, l_a, &format!("L_FA2_M{frag}_SKIP_LSE0"));
            emit_lse_store_regs(&mut body, spec, r_b, m_b, l_b, &format!("L_FA2_M{frag}_SKIP_LSE1"));
            // LSE is stored; overwrite `%f_l0..` in place with `1 / l` so all rows share one swizzle per `g`.
            for l in [l_a, l_b] {
                body.extend([
                    format!("setp.eq.f32 %p_zero_l, {l}, 0f00000000;"),
                    format!("selp.f32 %f_l_safe, 0f3f800000, {l}, %p_zero_l;"),
                ]);
                surface::emit_reciprocal(&mut body, spec, l, "%f_l_safe");
            }
        }
        // `row_bank_swizzle` has `bits <= 3`, so `row + {8, 16, 24}` share identical swizzle bits with `row`.
        let store_rows = [
            (0u32, "%f_o", 0u32, "%f_l0"),
            (8, "%f_o", 2, "%f_l1"),
            (16, "%f_u", 0, "%f_l2"),
            (24, "%f_u", 2, "%f_l3"),
        ];
        for g in 0..o_n_tiles {
            emit_smem_ld_addr(
                &mut body,
                "%r_ld_a",
                "%r_q_addr",
                "%r_local_q",
                "%r_col_base",
                block_q,
                v_row_bytes,
                v_row_bytes,
                g * 16,
                false,
                SwizzleMode::None,
                "%r_swz",
            );
            for &(row_off, o_bank, first, inv_l) in &store_rows[..(2 * m_frags) as usize] {
                let (r_even, r_odd) = (g * 4 + first, g * 4 + first + 1);
                let byte_off = row_off * v_row_bytes;
                let dst = if byte_off == 0 { "[%r_ld_a]".to_string() } else { format!("[%r_ld_a + {byte_off}]") };
                body.extend([
                    format!("mul.f32 %f_out, {o_bank}{r_even}, {inv_l};"),
                    format!("mul.f32 %f_tmp, {o_bank}{r_odd}, {inv_l};"),
                    format!("{pack_op} %r_a0, %f_tmp, %f_out;"),
                    format!("st.shared.b32 {dst}, %r_a0;"),
                ]);
            }
        }
        body.extend([
            "bar.sync 0;".into(),
            "ld.param.u64 %rd_out, [ptr_o];".into(),
            "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        ]);
        surface::emit_row_address(
            &mut body,
            spec,
            Side::Query,
            "%rd_bh_off",
            "%rd_out",
            ("%r_zero", "%r_seq_q"),
            ("%r_bid_bh", "%r_q_head"),
            v_row_bytes,
        );
        let rows_per_wave = threads_per_block / o_chunks;
        let waves = block_q / rows_per_wave;
        let c_mask = o_chunks - 1;
        let r_shift = o_chunks.trailing_zeros();
        let global_row_stride = match spec.surface.layout {
            AttentionLayout::Bhsd => u64::from(v_row_bytes),
            AttentionLayout::Bshd => u64::from(spec.surface.heads.max(1)) * u64::from(v_row_bytes),
        };
        let wave_g_bytes = u64::from(rows_per_wave) * global_row_stride;
        let wave_s_bytes = rows_per_wave * v_row_bytes;
        body.extend([
            format!("and.b32 %r_cp_col, %r_tid, {c_mask};"),
            "shl.b32 %r_cp_col, %r_cp_col, 4;".into(),
            format!("shr.u32 %r_cp_row, %r_tid, {r_shift};"),
            "add.u32 %r_g_row, %r_q_row_base, %r_cp_row;".into(),
            format!("mul.wide.u32 %rd_ptr, %r_g_row, {global_row_stride};"),
            "cvt.u64.u32 %rd_tmp, %r_cp_col;".into(),
            "add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into(),
            "add.u64 %rd_ptr, %rd_ptr, %rd_bh_off;".into(),
            format!("mad.lo.u32 %r_cp_bytes, %r_cp_row, {v_row_bytes}, %r_cp_col;"),
        ]);
        crate::codegen::tma::emit_swizzle(
            &mut body,
            "%r_cp_bytes",
            "%r_swz",
            crate::codegen::tma::row_bank_swizzle(v_row_bytes),
        );
        body.push("add.u32 %r_dst, %r_q_addr, %r_cp_bytes;".into());
        for w in 0..waves {
            if w > 0 {
                body.extend([
                    format!("add.u32 %r_g_row, %r_g_row, {rows_per_wave};"),
                    format!("add.u64 %rd_ptr, %rd_ptr, {wave_g_bytes};"),
                ]);
            }
            let imm = w * wave_s_bytes;
            let smem_op = if imm == 0 { "[%r_dst]".to_string() } else { format!("[%r_dst + {imm}]") };
            body.extend([
                "setp.lt.u32 %p_in_q, %r_g_row, %r_seq_q;".into(),
                format!("@%p_in_q ld.shared.v4.b32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, {smem_op};"),
                "@%p_in_q st.global.v4.b32 [%rd_ptr], {%r_a0, %r_a1, %r_a2, %r_a3};".into(),
            ]);
        }
    } else {
        emit_two_row_o_epilogue_regs(&mut body, spec, o_n_tiles, "L_FA2_M0", (&row0, &row1), ("%f_o", "%f_m0", "%f_m1", "%f_l0", "%f_l1"));
        if two_frag {
            emit_two_row_o_epilogue_regs(&mut body, spec, o_n_tiles, "L_FA2_M1", (&row2, &row3), ("%f_u", "%f_m2", "%f_m3", "%f_l2", "%f_l3"));
        }
    }
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
    }
    emit_pdl_exit(&mut body, spec.uses_pdl, None);

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, false, false),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: [
            surface::surface_registers(spec, &["0", "1"]),
            vec![
                PtxRegDecl::named(
                    PtxType::Pred,
                    &[
                        "%p_kdone", "%p_more", "%p_mask", "%p_m2", "%p_all_masked0", "%p_all_masked1",
                        "%p_cp_done", "%p_cp_in", "%p_zero_l", "%p_lse_w", "%p_in_q", "%p_pos_scale",
                    ],
                ),
                PtxRegDecl::bank(PtxType::B32, "%r_p", p_regs),
                PtxRegDecl::bank(PtxType::B32, "%r_q", if two_frag { p_regs } else { 1 }),
                PtxRegDecl::named(
                    PtxType::U32,
                    &[
                        "%r_tid", "%r_zero", "%r_lane", "%r_warp", "%r_group", "%r_col_lane",
                        "%r_bid_q", "%r_bid_bh", "%r_bid_kv", "%r_q_row_base", "%r_q_last", "%r_win_hi",
                        "%r_local_q", "%r_q_tok", "%r_q_tok1", "%r_q_tok2", "%r_q_tok3",
                        "%r_kv_col", "%r_kv_tok", "%r_seq_q", "%r_seq_kv", "%r_kv_end",
                        "%r_smem32", "%r_q_addr", "%r_k_addr", "%r_v_addr", "%r_kv", "%r_kv_next",
                        "%r_cp", "%r_cp_bytes", "%r_cp_row", "%r_cp_col", "%r_g_row", "%r_src_size", "%r_dst",
                        "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_b4row", "%r_lm_bcol",
                        "%r_q_warp_row", "%r_q_warp_row1", "%r_k_row", "%r_v_row", "%r_ld_a", "%r_ld_b", "%r_swz",
                        "%r_col_base", "%r_col_cur",
                    ],
                ),
                PtxRegDecl::named(
                    PtxType::B32,
                    &[
                        "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_a4", "%r_a5", "%r_a6", "%r_a7",
                        "%r_b0", "%r_b1", "%r_b2", "%r_b3", "%r_b4", "%r_b5", "%r_b6", "%r_b7",
                        "%r_sfa", "%r_sfb",
                    ],
                ),
                PtxRegDecl::named(
                    PtxType::U64,
                    &[
                        "%rd_smem", "%rd_q", "%rd_k", "%rd_v", "%rd_q0", "%rd_k0", "%rd_v0",
                        "%rd_bh_off", "%rd_lse", "%rd_out", "%rd_off", "%rd_tmp", "%rd_ptr", "%rd_safe", "%rd_use",
                    ],
                ),
                PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
                PtxRegDecl::bank(PtxType::F32, "%f_t", if two_frag { s_regs } else { 1 }),
                PtxRegDecl::bank(PtxType::F32, "%f_o", o_regs),
                PtxRegDecl::bank(PtxType::F32, "%f_u", if two_frag { o_regs } else { 1 }),
                PtxRegDecl::named(
                    PtxType::F32,
                    &["%f_m2", "%f_m3", "%f_l2", "%f_l3", "%f_row_max2", "%f_row_max3"],
                ),
            ],
            two_row_fwd_f32_regs(),
            surface::causal_grid_remap_registers(causal_remap),
        ]
        .concat(),
        body: body.into(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    /// The merge of the vector kernels' split decode `req` plans for `target_sm` (its splits), of no sinks or carried
    /// state.
    fn merge_of(
        target_sm: TargetSm,
        io_dtype: crate::codegen::reduction::ReductionIoDType,
        req: AttentionPlanRequest,
    ) -> DecodeMergeSpec {
        let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
        let split = AttentionPlanRequest { kind: AttentionScheduleKind::DecodeSplitKv, ..req };
        let splits = derive_vector_decode_plan(split, facts).unwrap().kv_splits;
        DecodeMergeSpec {
            target_sm,
            io_dtype,
            splits,
            value_dim: req.value_dim,
            heads: req.num_q_heads,
            sinks: None,
            carried: None,
            gate: None,
            accurate: req.accurate,
            uses_pdl: req.uses_pdl,
        }
    }

    use super::*;
    use crate::codegen::legalize::NvidiaTargetFacts;
    use crate::codegen::ir::audit_kernel_ir;

    fn assert_paired_tma_direct(kernel: &PtxKernel, context: &str) {
        let stmts = kernel.body.stmts().unwrap();
        assert!(
            stmts.iter().any(|s| matches!(
                s,
                crate::codegen::inst::PtxStmt::Op {
                    inst: crate::codegen::inst::PtxInst::TmaLoad { cta_group_2: true, .. },
                    ..
                }
            )),
            "{context}: expected direct cta_group::2 paired TMA load"
        );
        assert!(
            stmts.iter().any(|s| matches!(
                s,
                crate::codegen::inst::PtxStmt::Op {
                    inst: crate::codegen::inst::PtxInst::MapaCluster { bits64: false, .. },
                    ..
                }
            )),
            "{context}: expected mapa.shared::cluster.u32 peer barrier remap"
        );
    }

    fn assert_partitioned_paged_tma(
        kernel: &PtxKernel,
        n_pages: u32,
        atoms_per_page: u32,
        max_bank: u32,
        context: &str,
    ) {
        use crate::codegen::inst::{Guard, Imm, Operand, PtxInst, PtxStmt, ScalarOp};
        let stmts = kernel.body.stmts().unwrap();
        let mut prefetched_tmas = 0u32;
        let mut streamed_tmas = 0u32;
        let mut distinct_hoisted = std::collections::BTreeSet::new();
        for stmt in stmts {
            if let PtxStmt::Op { inst: PtxInst::TmaLoad { coords, .. }, .. } = stmt
                && coords.len() == 4
                && matches!(&coords[1], Operand::Reg(r) if r.as_str() == "%r_kv_in")
                && let Operand::Reg(page_reg) = &coords[2]
            {
                if page_reg.as_str() == "%r_kv_page" {
                    streamed_tmas += 1;
                } else {
                    prefetched_tmas += 1;
                    distinct_hoisted.insert(page_reg.as_str().to_string());
                }
            }
        }
        let hoisted_pages = distinct_hoisted.len() as u32;
        let want_hoisted = n_pages.min(max_bank);
        assert_eq!(
            hoisted_pages, want_hoisted,
            "{context}: hoisted page operands must match derived register-budget partition"
        );
        assert_eq!(
            prefetched_tmas,
            hoisted_pages * atoms_per_page,
            "{context}: every hoisted page operand must feed all K/V atoms"
        );
        if hoisted_pages == n_pages {
            assert_eq!(streamed_tmas, 0, "{context}: full-hoist tile must not emit streamed tail TMA loads");
            return;
        }
        // Derive each rolled tail loop directly from guarded backward branches whose body performs
        // paged `%r_kv_in` TMA loads without an mbarrier wait; verify counter init (`hoisted_pages`),
        // `+1` step, `< n_pages` bound, nonzero SMEM destination increment, `.pragma "nounroll"`,
        // and coverage of both distinct K and V tensor maps.
        let mut labels = std::collections::HashMap::<&str, usize>::new();
        for (idx, stmt) in stmts.iter().enumerate() {
            if let PtxStmt::Label(lbl) = stmt {
                labels.insert(lbl.as_str(), idx);
            }
        }
        let mut verified_tail_tmas = 0u32;
        let mut tail_maps = std::collections::BTreeSet::<String>::new();
        for (end, stmt) in stmts.iter().enumerate() {
            let PtxStmt::Op {
                guard: Some(Guard { pred, negated: false }),
                inst: PtxInst::Bra { target },
            } = stmt
            else {
                continue;
            };
            let Some(&start) = labels.get(target.as_str()) else { continue };
            if start >= end {
                continue;
            }
            let body = &stmts[start + 1..end];
            let has_wait = body.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::MbarTryWait { .. }, .. }));
            let loop_tmas: Vec<_> = body
                .iter()
                .filter_map(|s| match s {
                    PtxStmt::Op { inst: PtxInst::TmaLoad { dst, map, coords, .. }, .. }
                        if coords.len() == 4
                            && matches!(&coords[1], Operand::Reg(r) if r.as_str() == "%r_kv_in")
                            && matches!(&coords[2], Operand::Reg(r) if r.as_str() == "%r_kv_page") =>
                    {
                        Some((dst, map))
                    }
                    _ => None,
                })
                .collect();
            if has_wait || loop_tmas.is_empty() {
                continue;
            }
            assert!(
                body.iter().any(|s| matches!(s, PtxStmt::Op { guard: None, inst: PtxInst::NoUnroll })),
                "{context} ({target}): rolled tail loop must carry .pragma \"nounroll\""
            );
            let (counter, bound) = body
                .iter()
                .find_map(|s| match s {
                    PtxStmt::Op {
                        guard: None,
                        inst: PtxInst::Scalar { op: ScalarOp::SetpLtU32, dst, srcs },
                    } if dst == pred => match srcs.as_slice() {
                        [Operand::Reg(c), Operand::Imm(Imm::Dec(lim))] => Some((c.as_str(), *lim)),
                        _ => None,
                    },
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{context} ({target}): backedge guard {pred} missing counter < bound"));
            assert_eq!(bound, u64::from(n_pages), "{context} ({target}): tail loop upper bound must equal {n_pages}");
            let has_counter_step = body.iter().any(|s| {
                matches!(
                    s,
                    PtxStmt::Op {
                        guard: None,
                        inst: PtxInst::Scalar { op: ScalarOp::AddU32, dst, srcs },
                    } if dst.as_str() == counter
                        && matches!(srcs.as_slice(), [Operand::Reg(r), Operand::Imm(Imm::Dec(1))] if r.as_str() == counter)
                )
            });
            assert!(has_counter_step, "{context} ({target}): tail loop counter {counter} must increment by 1");
            let init_val = stmts[..start]
                .iter()
                .rev()
                .take_while(|s| !matches!(s, PtxStmt::Label(_)))
                .find_map(|s| match s {
                    PtxStmt::Op {
                        guard: None,
                        inst: PtxInst::Scalar { op: ScalarOp::MovU32, dst, srcs },
                    } if dst.as_str() == counter => match srcs.as_slice() {
                        [Operand::Imm(Imm::Dec(v))] => Some(*v),
                        _ => None,
                    },
                    _ => None,
                });
            assert_eq!(
                init_val,
                Some(u64::from(hoisted_pages)),
                "{context} ({target}): tail loop counter {counter} must initialize to {hoisted_pages}"
            );
            for (dst, map) in &loop_tmas {
                let Operand::Reg(dst_reg) = &dst.base else {
                    panic!("{context} ({target}): streamed TMA destination must use register base");
                };
                let has_dst_step = body.iter().any(|s| {
                    matches!(
                        s,
                        PtxStmt::Op {
                            guard: None,
                            inst: PtxInst::Scalar { op: ScalarOp::AddU32, dst, srcs },
                        } if dst == dst_reg
                            && matches!(srcs.as_slice(), [Operand::Reg(r), Operand::Imm(Imm::Dec(step))] if r == dst_reg && *step > 0)
                    )
                });
                assert!(has_dst_step, "{context} ({target}): streamed TMA destination {dst_reg} must advance each page");
                tail_maps.insert(map.as_str().to_string());
            }
            verified_tail_tmas += loop_tmas.len() as u32;
        }
        assert_eq!(tail_maps.len(), 2, "{context}: rolled tail loops must cover distinct K and V tensor maps");
        assert_eq!(
            verified_tail_tmas, atoms_per_page,
            "{context}: verified rolled tail loops must cover all K and V atoms"
        );
        assert_eq!(streamed_tmas, atoms_per_page, "{context}: unexpected streamed TMA loads outside tail loops");
    }

    #[test]
    fn emits_and_audits_attention_across_all_nvidia_families() {
        let cases = [
            (
                TargetSm::Sm100a,
                AttentionDirection::Forward,
                2,
                true,
                true,
                true,
                2,
                AttentionMask::Causal,
                "tcgen05.mma.cta_group::2",
            ),
            (
                TargetSm::Sm103a,
                AttentionDirection::BackwardDkvDq,
                1,
                false,
                true,
                false,
                2,
                AttentionMask::SlidingWindow { window_size: 256 },
                "tcgen05.mma.cta_group::1",
            ),
            (
                TargetSm::Sm90a,
                AttentionDirection::Forward,
                1,
                false,
                false,
                true,
                2,
                AttentionMask::Causal,
                "wgmma.mma_async.sync.aligned",
            ),
            (
                TargetSm::Sm120a,
                AttentionDirection::Forward,
                1,
                false,
                false,
                false,
                2,
                AttentionMask::SlidingWindow { window_size: 128 },
                "cp.async.bulk.tensor.3d",
            ),
            (
                TargetSm::Sm89,
                AttentionDirection::Forward,
                1,
                false,
                false,
                true,
                2,
                AttentionMask::Causal,
                "cp.async.cg.shared.global",
            ),
        ];
        for (sm, direction, cluster_ctas, g2, pdl, softcap, stages, mask, needle) in cases {
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_attn_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                direction,
                dtype: MmaDType::Bf16,
                block_q: if g2 { 256 } else { 64 },
                block_kv: 64,
                head_dim: 64,
                value_dim: 64,
                stages,
                cluster_ctas,
                allow_nonportable_cluster: false,
                uses_cta_group_2: g2,
                uses_pdl: pdl,
                mask,
                softcap,
                gqa_ratio: 4,
                swizzle: SwizzleMode::B128,
                surface: Default::default(),
                kv_splits: 1,
                packed_heads: 1,
            };
            let generated = emit_attention_ptx(&spec).unwrap();
            for k in &generated.module.kernels {
                audit_kernel_ir(k).unwrap();
            }
            assert!(generated.ptx_text.contains(needle));
            if direction == AttentionDirection::BackwardDkvDq {
                assert!(generated.ptx_text.contains("red.global.add."));
                assert!(generated.ptx_text.contains("[ptr_d_row]"));
                assert!(generated.ptx_text.contains("[ptr_dk]"));
                assert!(generated.ptx_text.contains("[ptr_dv]"));
                assert!(generated.ptx_text.contains("[ptr_dq]"));
                assert!(generated.ptx_text.contains("[ptr_lse]"));
            } else if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
                assert!(generated.ptx_text.contains("ld.param.u64 %rd_lse, [ptr_lse];"));
                if g2 {
                    assert!(generated.ptx_text.contains("shr.u32 %r_bid_q, %r_bid_q, 1;"));
                }
            } else {
                assert!(generated.ptx_text.contains("shfl.sync.bfly.b32"));
                assert!(generated.ptx_text.contains("cvt.rn.bf16x2.f32 %r_p0"));
                assert!(generated.ptx_text.contains("ld.param.u64 %rd_lse, [ptr_lse];"));
            }
            assert!(generated.ptx_text.contains(&format!(".target {}", sm.ptx_arch_name().unwrap())));
        }

        // Verify real FlashAttention backward across ALL 4 NVIDIA architectures (Blackwell, Hopper, SM120, Ampere/Ada).
        for sm in [TargetSm::Sm100a, TargetSm::Sm90a, TargetSm::Sm120a, TargetSm::Sm89] {
            let bwd = AttentionCodegenSpec {
                symbol: format!("rime_attn_bwd_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 64,
                block_kv: 64,
                head_dim: 64,
                value_dim: 64,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Causal,
                softcap: true,
                gqa_ratio: 4,
                swizzle: SwizzleMode::B128,
                surface: Default::default(),
                kv_splits: 1,
                packed_heads: 1,
            };
            let gen_bwd = emit_attention_ptx(&bwd).unwrap();
            for k in &gen_bwd.module.kernels {
                audit_kernel_ir(k).unwrap();
            }
        }

        // Verify multi-atom TMA splitting for production Llama-3 `head_dim=128` BF16 with `B128` swizzle.
        let d128 = AttentionCodegenSpec {
            symbol: "rime_attn_d128_sm90a".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 128,
            value_dim: 128,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 4,
            swizzle: SwizzleMode::B128,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let gen128 = emit_attention_ptx(&d128).unwrap();
        assert!(gen128.ptx_text.contains("{0, %r_q_row_base, %r_bid_bh}"));
        assert!(gen128.ptx_text.contains("{64, %r_q_row_base, %r_bid_bh}"));
        assert!(gen128.ptx_text.contains("{64, %r_kv, %r_bid_kv}"));

        // Verify Blackwell FP8 `block_kv=16` pads PV contraction `pv_k=32` with explicit zero fill
        // in both P and V SMEM instead of contracting uninitialized tail lanes.
        let fp8_bkv16 = AttentionCodegenSpec {
            symbol: "rime_attn_fp8_bkv16_sm100a".into(),
            target_sm: TargetSm::Sm100a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::F8E4M3,
            block_q: 128,
            block_kv: 16,
            head_dim: 128,
            value_dim: 128,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let gen_fp8_16 = emit_attention_ptx(&fp8_bkv16).unwrap();
        for k in &gen_fp8_16.module.kernels {
            audit_kernel_ir(k).unwrap();
        }
        // Values the keys' leading columns come through the keys' map: the tile's 16 rows load, the padded ones stay
        // zero, and the barrier counts the bytes that land, alone or in a pair.
        for (pair, block_q) in [(false, 128), (true, 256)] {
            let in_key = AttentionCodegenSpec {
                symbol: format!("rime_attn_fp8_bkv16_in_key_{pair}_sm100a"),
                block_q,
                cluster_ctas: if pair { 2 } else { 1 },
                uses_cta_group_2: pair,
                surface: AttentionSurface { values_in_key: true, ..AttentionSurface::default() },
                ..fp8_bkv16.clone()
            };
            let emitted = emit_attention_ptx(&in_key).unwrap();
            if pair {
                assert_paired_tma_direct(&emitted.module.kernels[0], "pair fwd");
            }
        }
    }

    /// A window shorter than the ring leaves the loop fewer tiles than stages. The kernel must then hold no
    /// stage and no code that such a loop never gets to.
    /// A ring deeper than the audit's runs of a stated tile turn over is audited as long as it takes: every stage it
    /// refills runs. Eighty stages of 1 KiB beside heads 16 wide on B300 (the depth CM02 once searched to): its refills
    /// run only past 80 tiles, which no run of 64 reached ("ran in none of 22 audited launches").
    #[test]
    fn a_ring_deeper_than_the_short_audits_is_audited_whole() {
        let spec = AttentionCodegenSpec {
            symbol: "rime_attn_deep_ring".into(),
            target_sm: TargetSm::Sm103a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 128,
            block_kv: 16,
            head_dim: 16,
            value_dim: 16,
            stages: 80,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B32,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        emit_attention_ptx(&spec).unwrap();
    }

    /// Key bitmasks carry their word count in `key_words` for both paged and non-paged calls, so padded masks
    /// (`W = ceil(Skv / 32) + 1`) and exact masks (`W = ceil(Skv / 32)`) both pass ABI and emit cleanly on
    /// Blackwell and Hopper forward and backward. Also covers FP8 KV paged decode (`codes = E4m3`) across
    /// split counts and tight windows (`walked == stages + 1`) so `L_CC_EMPTY_LOAD` / `L_CC_EMPTY_H` never
    /// emit dead waits or fail protocol audit.
    #[test]
    fn key_bits_word_count_and_fp8_kv_paged_decode_audit_cleanly() {
        use crate::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};

        let make_spec = |symbol: String,
                         target_sm: TargetSm,
                         direction: AttentionDirection,
                         (block_q, block_kv, head_dim, value_dim, stages): (u32, u32, u32, u32, u32),
                         (gqa_ratio, kv_splits, packed_heads): (u32, u32, u32),
                         swizzle: SwizzleMode,
                         surface: AttentionSurface| AttentionCodegenSpec {
            symbol,
            target_sm,
            direction,
            dtype: MmaDType::Bf16,
            block_q,
            block_kv,
            head_dim,
            value_dim,
            stages,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio,
            swizzle,
            surface,
            kv_splits,
            packed_heads,
        };
        for sm in [TargetSm::Sm103a, TargetSm::Sm90a] {
            for dir in [AttentionDirection::Forward, AttentionDirection::BackwardDkvDq] {
                let (block_q, block_kv) = match (sm, dir) {
                    (TargetSm::Sm103a, AttentionDirection::Forward) => (128, 64),
                    (TargetSm::Sm103a, AttentionDirection::BackwardDkvDq) => (64, 64),
                    (_, _) => (64, 64),
                };
                let spec = make_spec(
                    format!("rime_attn_bits_any_{sm:?}_{dir:?}"),
                    sm,
                    dir,
                    (block_q, block_kv, 256, 256, 2),
                    (8, 1, 1),
                    SwizzleMode::B128,
                    AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 16,
                        spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                        ..AttentionSurface::default()
                    },
                );
                let emitted = emit_attention_ptx(&spec).unwrap();
                if sm == TargetSm::Sm103a && dir == AttentionDirection::BackwardDkvDq {
                    // With one query head per split the second key-gradient
                    // role needs a second causal query tile to reach its wait.
                    let mut split = spec.clone();
                    split.mask = AttentionMask::Causal;
                    split.surface.gqa_splits = split.gqa_ratio;
                    split.surface.spans = Some(KeySpans { runs: 1, ids: false, bits: true });
                    emit_attention_ptx(&split).unwrap();
                }
                // Verify ABI accepts BOTH W = ceil(Skv/32) = 8 and W = ceil(Skv/32) + 1 = 9 at Skv = 256.
                if matches!(dir, AttentionDirection::Forward) {
                    for words in [8u64, 9u64] {
                        let args = [
                            BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [2, 256, 16, 256, 1] },
                            BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [2, 256, 2, 256, 1] },
                            BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [2, 256, 2, 256, 1] },
                            BufferContract { dtype: BufferDType::S32, rank: 2, dims: [2, 256, 1, 1, 1] },
                            BufferContract { dtype: BufferDType::S32, rank: 2, dims: [2, 256, 1, 1, 1] },
                            BufferContract { dtype: BufferDType::S32, rank: 2, dims: [2, 256, 1, 1, 1] },
                            BufferContract { dtype: BufferDType::S32, rank: 2, dims: [2, 256, 1, 1, 1] },
                            BufferContract { dtype: BufferDType::S32, rank: 3, dims: [2, words, 256, 1, 1] },
                        ];
                        let rets = [
                            BufferContract { dtype: BufferDType::F32, rank: 4, dims: [2, 256, 16, 256, 1] },
                            BufferContract { dtype: BufferDType::F32, rank: 3, dims: [2, 16, 256, 1, 1] },
                            BufferContract { dtype: BufferDType::F32, rank: 3, dims: [2, 16, 256, 1, 1] },
                        ];
                        let free = [KernelParamBinding::ScalarF32Bits(0.1f32.to_bits())];
                        emitted
                            .formal_abi
                            .eval_launch(sm, &args, &rets, &free, None)
                            .unwrap_or_else(|e| panic!("{sm:?} words={words}: {e}"));
                    }
                }
            }
            for (kv_splits, page) in [(1, 64), (8, 64), (16, 64), (32, 1)] {
                let stages = 2;
                let fp8_paged = make_spec(
                    format!("rime_attn_fp8_kv_{sm:?}_sp{kv_splits}_st{stages}"),
                    sm,
                    AttentionDirection::Forward,
                    (64, 64, 256, 256, stages),
                    (8, kv_splits, 8),
                    SwizzleMode::B128,
                    AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 16,
                        spans: (page > 1).then_some(KeySpans { runs: 1, ids: false, bits: true }),
                        cache: Some(KeyCache {
                            pages: Some(super::surface::Pages { size: page, head_major: true }),
                            sources: false,
                            partials: kv_splits > 1,
                            codes: Some(Codes { kind: CodeKind::E4m3, scales: CodeScales::Token }),
                        }),
                        ..AttentionSurface::default()
                    },
                );
                emit_attention_ptx(&fp8_paged)
                    .unwrap_or_else(|e| panic!("fp8 paged {sm:?} sp={kv_splits} st={stages}: {e}"));
                if page == 1 {
                    let mask = AttentionMask::SlidingWindow { window_size: 512 };
                    emit_attention_ptx(&AttentionCodegenSpec { mask, ..fp8_paged }).unwrap();
                }
            }
        }

        // `CodeScales::Block32` vectorized scale gathers (`align ∈ {2, 4, 8}`) preserve 1-byte ABI
        // starts across Ampere/Hopper/Blackwell and match FP64 truth bit-for-bit across aligned and
        // +1B-shifted scale pointers (proving both the vectorized path and byte fallback).
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, run_ptx_grid_3d,
            s32_bytes,
        };
        let fp8_e4m3_to_f64 = |b: u8| -> f64 {
            let sign = if (b & 0x80) != 0 { -1.0 } else { 1.0 };
            let exp = (b >> 3) & 0x0F;
            let mant = b & 0x07;
            if exp == 0 {
                sign * (f64::from(mant) * 2.0f64.powi(-9))
            } else {
                sign * (1.0 + f64::from(mant) / 8.0) * 2.0f64.powi(i32::from(exp) - 7)
            }
        };
        for (hd, dv) in [(128u32, 64u32), (256u32, 256u32)] {
            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
                let surface = AttentionSurface {
                    layout: AttentionLayout::Bhsd,
                    heads: 1,
                    cache: Some(KeyCache {
                        pages: None,
                        sources: false,
                        partials: false,
                        codes: Some(Codes { kind: CodeKind::E4m3, scales: CodeScales::Block32 }),
                    }),
                    ..AttentionSurface::default()
                };
                let spec = make_spec(
                    format!("rime_test_block32_{hd}_{dv}_{sm:?}"),
                    sm,
                    AttentionDirection::Forward,
                    (64, 64, hd, dv, 2),
                    (1, 1, 1),
                    SwizzleMode::B128,
                    surface,
                );
                let emitted = emit_attention_ptx(&spec)
                    .unwrap_or_else(|e| panic!("block32 {hd}x{dv} {sm:?}: {e}"));
                let abi = &emitted.formal_abi;
                let find_arg = |name: &str| {
                    emitted.module.kernels[0]
                        .params
                        .iter()
                        .zip(&abi.param_roles)
                        .find_map(|(p, r)| match r {
                            crate::codegen::abi::FormalParamRole::DeviceArg(a) if p.name == name => Some(usize::from(*a)),
                            _ => None,
                        })
                        .unwrap_or_else(|| panic!("missing {name} arg"))
                };
                assert_eq!(abi.starts.args[find_arg("ptr_key_code_scales")], 1, "block32 {hd}x{dv} {sm:?} K scales must keep 1B ABI start");
                assert_eq!(abi.starts.args[find_arg("ptr_value_code_scales")], 1, "block32 {hd}x{dv} {sm:?} V scales must keep 1B ABI start");

                if sm == TargetSm::Sm80 {
                    let (sq, skv, cap) = (2usize, 70usize, 72usize);
                    let (hdu, dvu) = (hd as usize, dv as usize);
                    let scale = 1.0 / (hdu as f64).sqrt();
                    let scale_log2e = (scale * std::f64::consts::LOG2_E) as f32;
                    let q_f32: Vec<f32> = (0..sq * hdu)
                        .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.08)))
                        .collect();
                    let q_bytes = bf16_bytes(&q_f32);
                    // Finite non-NaN E4M3 codes (0x18..0x37, ±0.0625..1.875) + E8M0 exponents (124..129).
                    let k_codes: Vec<u8> = (0..cap * hdu).map(|i| (0x18 + ((i * 5 + 3) % 32) as u8) | if i % 3 == 0 { 0x80 } else { 0 }).collect();
                    let v_codes: Vec<u8> = (0..cap * dvu).map(|i| (0x18 + ((i * 11 + 1) % 32) as u8) | if i % 2 == 0 { 0x80 } else { 0 }).collect();
                    let k_exp: Vec<u8> = (0..cap * (hdu / 32)).map(|i| 124 + ((i * 3 + 1) % 6) as u8).collect();
                    let v_exp: Vec<u8> = (0..cap * (dvu / 32)).map(|i| 124 + ((i * 5 + 2) % 6) as u8).collect();
                    let decode_row = |codes: &[u8], exps: &[u8], row: usize, w: usize| -> Vec<f64> {
                        (0..w)
                            .map(|c| {
                                let raw = fp8_e4m3_to_f64(codes[row * w + c]);
                                let s = f64::from(f32::from_bits(u32::from(exps[row * (w / 32) + c / 32]) << 23));
                                f64::from(bf16_to_f32(f32_to_bf16((raw * s) as f32)))
                            })
                            .collect()
                    };
                    let mut ref_o = vec![0.0f64; sq * dvu];
                    for qi in 0..sq {
                        let q_row = &q_f32[qi * hdu..(qi + 1) * hdu];
                        let mut scores = vec![0.0f64; skv];
                        let mut peak = f64::NEG_INFINITY;
                        for (ki, score) in scores.iter_mut().enumerate() {
                            let kd = decode_row(&k_codes, &k_exp, ki, hdu);
                            let dot: f64 = q_row.iter().zip(&kd).map(|(&qv, &kv)| f64::from(qv) * kv).sum();
                            *score = dot * scale;
                            peak = peak.max(*score);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - peak).exp()).collect();
                        let denom: f64 = exps.iter().sum();
                        let out_row = &mut ref_o[qi * dvu..(qi + 1) * dvu];
                        for (ki, &ev) in exps.iter().enumerate() {
                            let p = ev / denom;
                            let vd = decode_row(&v_codes, &v_exp, ki, dvu);
                            for (dst, &vv) in out_row.iter_mut().zip(&vd) {
                                *dst += p * vv;
                            }
                        }
                    }
                    let launch = abi
                        .eval_launch(
                            sm,
                            &[
                                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [1, sq as u64, hd as u64, 1, 1] },
                                BufferContract { dtype: BufferDType::F8E4M3Fn, rank: 3, dims: [1, cap as u64, hd as u64, 1, 1] },
                                BufferContract { dtype: BufferDType::F8E4M3Fn, rank: 3, dims: [1, cap as u64, dv as u64, 1, 1] },
                                BufferContract { dtype: BufferDType::S32, rank: 1, dims: [1, 1, 1, 1, 1] },
                                BufferContract { dtype: BufferDType::U8, rank: 4, dims: [1, 1, cap as u64, (hd / 32) as u64, 1] },
                                BufferContract { dtype: BufferDType::U8, rank: 4, dims: [1, 1, cap as u64, (dv / 32) as u64, 1] },
                            ],
                            &[
                                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [1, sq as u64, dv as u64, 1, 1] },
                                BufferContract { dtype: BufferDType::F32, rank: 2, dims: [1, sq as u64, 1, 1, 1] },
                            ],
                            &[KernelParamBinding::ScalarF32Bits(scale_log2e.to_bits())],
                            None,
                        )
                        .unwrap_or_else(|e| panic!("block32 {hd}x{dv} eval_launch: {e}"));
                    let mut out_bytes: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
                    for shift in [0usize, 1usize] {
                        let mut k_exp_buf = vec![0xFFu8; shift];
                        k_exp_buf.extend_from_slice(&k_exp);
                        let mut v_exp_buf = vec![0xFFu8; shift];
                        v_exp_buf.extend_from_slice(&v_exp);
                        let bufs = vec![
                            q_bytes.clone(),
                            k_codes.clone(),
                            v_codes.clone(),
                            vec![0xAAu8; sq * dvu * 2],
                            vec![0xAAu8; sq * 4],
                            s32_bytes(&[skv as i32]),
                            k_exp_buf,
                            v_exp_buf,
                        ];
                        let p_val = |idx: usize| if shift == 0 { ParamVal::Buf(idx) } else { ParamVal::BufFrom(idx, shift) };
                        let params = [
                            ("ptr_q", ParamVal::Buf(0)),
                            ("ptr_k", ParamVal::Buf(1)),
                            ("ptr_v", ParamVal::Buf(2)),
                            ("ptr_o", ParamVal::Buf(3)),
                            ("ptr_lse", ParamVal::Buf(4)),
                            ("ptr_kv_lens", ParamVal::Buf(5)),
                            ("ptr_key_code_scales", p_val(6)),
                            ("ptr_value_code_scales", p_val(7)),
                            ("seq_q", ParamVal::U32(sq as u32)),
                            ("seq_kv", ParamVal::U32(cap as u32)),
                            ("scale_log2e", ParamVal::F32(scale_log2e)),
                        ];
                        let res = run_ptx_grid_3d(
                            &emitted.ptx_text,
                            launch.grid(),
                            emitted.threads_per_block,
                            emitted.smem_bytes,
                            &params,
                            bufs,
                        );
                        let got = read_bf16s(&res.buffers[3]);
                        assert_eq!(got.len(), ref_o.len());
                        for (i, (&g, &r)) in got.iter().zip(&ref_o).enumerate() {
                            assert!(g.is_finite(), "block32 {hd}x{dv} shift={shift} O[{i}] non-finite: {g}");
                            let tol = 2e-2 * r.abs().max(1.0);
                            assert!(
                                (f64::from(g) - r).abs() < tol,
                                "block32 {hd}x{dv} shift={shift} O[{i}] got={g} ref={r} tol={tol}"
                            );
                        }
                        out_bytes[shift] = res.buffers[3].clone();
                    }
                    assert_eq!(out_bytes[0], out_bytes[1], "block32 {hd}x{dv}: aligned and +1B-shifted outputs must match bit-for-bit");
                }
            }
        }

        // Unswizzled `Sm120a` `QueryTile::Atoms` non-power-of-two head width (`D = 96`, 192B atom)
        // with leading non-interleaved `rotary_dim = 64` + RMSNorm (`keeps = true`): row 1 sits at
        // `base + 192`, so XOR 64 would corrupt it to `base + 128` unless `atom % (2 * half_bytes) == 0`.
        {
            use super::surface::{QueryPrologue, Rope};
            let (sq, d, rot, half) = (4usize, 96usize, 64usize, 32usize);
            let eps = 1e-5f32;
            let scale_log2e = (1.0 / (d as f64).sqrt() * std::f64::consts::LOG2_E) as f32;
            let surface = AttentionSurface {
                layout: AttentionLayout::Bhsd,
                heads: 1,
                query_prologue: Some(QueryPrologue {
                    norm_eps: Some(eps.to_bits()),
                    rope: Some(Rope { rotary_dim: rot as u32, interleaved: false, trailing: false, rows: false }),
                    rope_first: false,
                    keeps: true,
                }),
                ..AttentionSurface::default()
            };
            let spec = make_spec(
                "rime_test_sm120a_d96_unswizzled_prologue".into(),
                TargetSm::Sm120a,
                AttentionDirection::Forward,
                (64, 64, d as u32, d as u32, 2),
                (1, 1, 1),
                SwizzleMode::None,
                surface,
            );
            let emitted = emit_attention_ptx(&spec).expect("sm120a d96 unswizzled prologue must emit");
            let q_host: Vec<f32> = (0..sq * d)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 5) % 19) as f32 - 9.0) * 0.1)))
                .collect();
            let w_host: Vec<f32> = (0..d).map(|c| 0.75 + ((c * 3) % 7) as f32 * 0.08).collect();
            let cos_host: Vec<f32> = (0..sq * half)
                .map(|i| (0.17 * (i as f64 + 1.0)).cos() as f32)
                .collect();
            let sin_host: Vec<f32> = (0..sq * half)
                .map(|i| (0.17 * (i as f64 + 1.0)).sin() as f32)
                .collect();
            let mut ref_qp = vec![0.0f64; sq * d];
            for r in 0..sq {
                let row = &q_host[r * d..(r + 1) * d];
                let mean_sq: f64 = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / d as f64;
                let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
                for p in 0..half {
                    let xa = f64::from(row[p]) * inv * f64::from(w_host[p]);
                    let xb = f64::from(row[p + half]) * inv * f64::from(w_host[p + half]);
                    let c = f64::from(cos_host[r * half + p]);
                    let s = f64::from(sin_host[r * half + p]);
                    ref_qp[r * d + p] = xa * c - xb * s;
                    ref_qp[r * d + p + half] = xa * s + xb * c;
                }
                for (dst, (&x, &w)) in ref_qp[r * d + rot..(r + 1) * d]
                    .iter_mut()
                    .zip(row[rot..].iter().zip(&w_host[rot..]))
                {
                    *dst = f64::from(x) * inv * f64::from(w);
                }
            }
            let tma_qkv = |buf: usize| ParamVal::Tma3d {
                buf,
                batches: 1,
                rows: sq as u32,
                cols: d as u32,
                box_rows: 64,
                box_cols: d as u32,
                elem_bytes: 2,
            };
            let res = run_ptx_grid_3d(
                &emitted.ptx_text,
                [1, 1, 1],
                emitted.threads_per_block,
                emitted.smem_bytes,
                &[
                    ("tmap_q", tma_qkv(0)),
                    ("tmap_k", tma_qkv(1)),
                    ("tmap_v", tma_qkv(2)),
                    ("ptr_o", ParamVal::Buf(3)),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_q_prologued", ParamVal::Buf(6)),
                    ("ptr_query_norm", ParamVal::Buf(7)),
                    ("ptr_query_cos", ParamVal::Buf(8)),
                    ("ptr_query_sin", ParamVal::Buf(9)),
                    ("seq_q", ParamVal::U32(sq as u32)),
                    ("seq_kv", ParamVal::U32(sq as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                ],
                vec![
                    bf16_bytes(&q_host),
                    bf16_bytes(&q_host),
                    bf16_bytes(&q_host),
                    vec![0xAAu8; sq * d * 4],
                    vec![0xAAu8; sq * 4],
                    vec![0xAAu8; sq * 4],
                    vec![0xAAu8; sq * d * 2],
                    f32_bytes(&w_host),
                    f32_bytes(&cos_host),
                    f32_bytes(&sin_host),
                ],
            );
            let got_qp = read_bf16s(&res.buffers[6]);
            assert_eq!(got_qp.len(), ref_qp.len());
            for (i, (&g, &r)) in got_qp.iter().zip(&ref_qp).enumerate() {
                assert!(g.is_finite(), "sm120a d96 prologue Q'[{i}] non-finite: {g}");
                assert!(
                    (f64::from(g) - r).abs() < 2e-2,
                    "sm120a d96 prologue Q'[{i}] got={g} ref={r}"
                );
            }
        }
    }

    /// `spans.bits` tile skipping in forward and backward matches f64 truth on both Blackwell
    /// (`Sm103a`, including `block_q=128` 2-consumer interleaved forward) and Hopper (`Sm90a`):
    /// unaligned span start (`19`, crossing 32-bit word boundaries), empty/all-zero query rows,
    /// empty/all-zero key tiles, GQA (`H_q=4, H_kv=2`), and multi-chunk (`>32` Q-tiles) backward.
    #[test]
    fn spans_bits_tile_skipping_matches_f64_forward_and_backward_on_blackwell_and_hopper() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid_3d, s32_bytes,
        };

        let rbf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let log2e = std::f64::consts::LOG2_E;
        let (hq, hkv, gqa, d) = (4usize, 2usize, 2usize, 64usize);
        let scale = 1.0 / (d as f64).sqrt();
        let scale_log2e = (scale * log2e) as f32;

        // Case 1: Mixed sparse forward + backward (`Sq = 192`, `Skv = 320`, `key_words = 10`).
        // - Unaligned `span_start = 19`, `span_end = 320` on every query.
        // - `q in 0..64`: active ONLY in KV tile 0 (`k in 19..63`) and KV tile 2 (`k in 147..190`).
        // - `q in 64..128`: ALL ZERO bits (empty second consumer half on Blackwell `block_q=128`,
        //   all-empty CTA on Hopper `block_q=64`).
        // - `q in 128..192`: active ONLY in KV tile 1 (`k in 83..146`) and KV tile 3 (`k in 211..250`).
        // - KV tile 4 (`k in 256..320`): ALL ZERO across ALL queries (empty KV CTA in backward).
        let (sq, skv, key_words) = (192usize, 320usize, 10usize);
        let fill = |len: usize, step: usize, period: usize, amp: f32| -> Vec<f32> {
            (0..len)
                .map(|i| rbf16((((i * step + 3) % period) as f32 - (period / 2) as f32) * amp))
                .collect()
        };
        let q = fill(hq * sq * d, 7, 13, 0.08);
        let k = fill(hkv * skv * d, 5, 11, 0.08);
        let v = fill(hkv * skv * d, 11, 15, 0.09);
        let d_o = fill(hq * sq * d, 13, 9, 0.11);
        let span_start = vec![19i32; sq];
        let span_end = vec![skv as i32; sq];
        // The first query sees precisely key 19. Include a singleton
        // away from column zero in the combined and query-only walks.
        let mut key_bits = vec![0i32; key_words * sq];
        let mut visible = vec![false; sq * skv];
        for qi in 0..sq {
            for ki in 0..skv {
                let on = if qi == 0 {
                    ki == 19
                } else if qi == 1 {
                    ki == 19 || ki == 149
                } else if qi < 64 {
                    ((19..63).contains(&ki) && (qi + ki) % 3 == 0)
                        || ((147..190).contains(&ki) && (qi * 3 + ki) % 4 == 0)
                } else if qi < 128 {
                    false
                } else {
                    (64..128).contains(&ki)
                        || ((128..146).contains(&ki) && (qi + ki * 2) % 3 == 0)
                        || ((211..250).contains(&ki) && (qi + ki) % 5 == 0)
                };
                if on {
                    key_bits[(ki / 32) * sq + qi] |= 1i32 << (ki % 32);
                    visible[qi * skv + ki] = (19..skv).contains(&ki);
                }
            }
        }

        // Exact f64 reference for forward (`O`, `lse`) and backward (`dQ`, `dK`, `dV`).
        let mut ref_o = vec![0.0f64; hq * sq * d];
        let mut ref_dq = vec![0.0f64; hq * sq * d];
        let mut ref_dk = vec![0.0f64; hkv * skv * d];
        let mut ref_dv = vec![0.0f64; hkv * skv * d];
        for h in 0..hq {
            let kv_h = h / gqa;
            for qi in 0..sq {
                let mut peak = f64::NEG_INFINITY;
                let mut scores = vec![f64::NEG_INFINITY; skv];
                for ki in 0..skv {
                    if !visible[qi * skv + ki] {
                        continue;
                    }
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot += f64::from(q[(h * sq + qi) * d + j])
                            * f64::from(k[(kv_h * skv + ki) * d + j]);
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    if s > peak {
                        peak = s;
                    }
                }
                if peak.is_finite() {
                    let mut denom = 0.0f64;
                    let mut probs = vec![0.0f64; skv];
                    for ki in 0..skv {
                        if scores[ki].is_finite() {
                            let e = (scores[ki] - peak).exp();
                            probs[ki] = e;
                            denom += e;
                        }
                    }
                    for ki in 0..skv {
                        probs[ki] /= denom;
                        let p = probs[ki];
                        if p != 0.0 {
                            for j in 0..d {
                                ref_o[(h * sq + qi) * d + j] +=
                                    p * f64::from(v[(kv_h * skv + ki) * d + j]);
                            }
                        }
                    }
                    let mut along = 0.0f64;
                    for j in 0..d {
                        along +=
                            ref_o[(h * sq + qi) * d + j] * f64::from(d_o[(h * sq + qi) * d + j]);
                    }
                    for ki in 0..skv {
                        let p = probs[ki];
                        if p == 0.0 {
                            continue;
                        }
                        let mut dp = 0.0f64;
                        for j in 0..d {
                            dp += f64::from(d_o[(h * sq + qi) * d + j])
                                * f64::from(v[(kv_h * skv + ki) * d + j]);
                        }
                        let ds = p * (dp - along) * scale;
                        for j in 0..d {
                            ref_dq[(h * sq + qi) * d + j] +=
                                ds * f64::from(k[(kv_h * skv + ki) * d + j]);
                            ref_dk[(kv_h * skv + ki) * d + j] +=
                                ds * f64::from(q[(h * sq + qi) * d + j]);
                            ref_dv[(kv_h * skv + ki) * d + j] +=
                                p * f64::from(d_o[(h * sq + qi) * d + j]);
                        }
                    }
                }
            }
        }

        let surface = AttentionSurface {
            layout: AttentionLayout::Bhsd,
            heads: hq as u32,
            spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
            ..AttentionSurface::default()
        };

        let make_spec = |symbol: String,
                         target_sm: TargetSm,
                         direction: AttentionDirection,
                         block_q: u32,
                         gqa_ratio: u32,
                         surface: AttentionSurface| AttentionCodegenSpec {
            symbol,
            target_sm,
            direction,
            dtype: MmaDType::Bf16,
            block_q,
            block_kv: 64,
            head_dim: d as u32,
            value_dim: d as u32,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio,
            swizzle: SwizzleMode::B128,
            surface,
            kv_splits: 1,
            packed_heads: 1,
        };
        let tmap_dq = |batches: usize, rows: usize| {
            ParamVal::Writable(Box::new(ParamVal::Tma3d {
                buf: 7,
                batches: batches as u32,
                rows: rows as u32,
                cols: d as u32,
                box_rows: 64,
                box_cols: 32,
                elem_bytes: 4,
            }))
        };

        for sm in [TargetSm::Sm103a, TargetSm::Sm90a] {
            let fwd_bq = if sm == TargetSm::Sm103a { 128 } else { 64 };
            let fwd_spec = make_spec(
                format!("rime_attn_bits_skip_fwd_{sm:?}"),
                sm,
                AttentionDirection::Forward,
                fwd_bq,
                gqa as u32,
                surface,
            );
            let fwd_k = emit_attention_ptx(&fwd_spec).unwrap();
            let fwd_res = run_ptx_grid_3d(
                &fwd_k.ptx_text,
                [sq.div_ceil(fwd_bq as usize) as u32, hq as u32, 1],
                fwd_k.threads_per_block,
                fwd_k.smem_bytes,
                &[
                    (
                        "tmap_q",
                        ParamVal::Tma3d {
                            buf: 0,
                            batches: hq as u32,
                            rows: sq as u32,
                            cols: d as u32,
                            box_rows: fwd_bq,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_k",
                        ParamVal::Tma3d {
                            buf: 1,
                            batches: hkv as u32,
                            rows: skv as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_v",
                        ParamVal::Tma3d {
                            buf: 2,
                            batches: hkv as u32,
                            rows: skv as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    ("ptr_o", ParamVal::Buf(3)),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_span_start", ParamVal::Buf(6)),
                    ("ptr_span_end", ParamVal::Buf(7)),
                    ("ptr_key_bits", ParamVal::Buf(8)),
                    ("seq_q", ParamVal::U32(sq as u32)),
                    ("seq_kv", ParamVal::U32(skv as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                    ("key_words", ParamVal::U32(key_words as u32)),
                ],
                vec![
                    bf16_bytes(&q),
                    bf16_bytes(&k),
                    bf16_bytes(&v),
                    vec![0xAAu8; hq * sq * d * 4],
                    vec![0xAAu8; hq * sq * 4],
                    vec![0xAAu8; hq * sq * 4],
                    s32_bytes(&span_start),
                    s32_bytes(&span_end),
                    s32_bytes(&key_bits),
                ],
            );
            let got_o = read_f32s(&fwd_res.buffers[3]);
            for i in 0..ref_o.len() {
                assert!(
                    (f64::from(got_o[i]) - ref_o[i]).abs() < 2e-2 * ref_o[i].abs().max(1.0),
                    "Fwd spans.bits {sm:?} O[{i}] got={} ref={}",
                    got_o[i],
                    ref_o[i]
                );
            }
            // Empty rows `q in 64..128` must be exact zero.
            for h in 0..hq {
                for qi in 64..128 {
                    for j in 0..d {
                        assert_eq!(got_o[(h * sq + qi) * d + j], 0.0, "empty row {h}:{qi}:{j}");
                    }
                }
            }

            // Compute `d_row` from `got_o` and `d_o`, then run backward.
            let mut d_row = vec![0.0f32; hq * sq];
            for h in 0..hq {
                for qi in 0..sq {
                    let mut sum = 0.0f32;
                    for j in 0..d {
                        sum += got_o[(h * sq + qi) * d + j] * d_o[(h * sq + qi) * d + j];
                    }
                    // A vector and a matrix dot can differ by one
                    // rounding step even for a unit probability.
                    d_row[h * sq + qi] = if qi == 0 { sum.next_up() } else { sum };
                }
            }
            let bwd_spec = make_spec(
                format!("rime_attn_bits_skip_bwd_{sm:?}"),
                sm,
                AttentionDirection::BackwardDkvDq,
                64,
                gqa as u32,
                AttentionSurface { output_only: true, ..surface },
            );
            let bwd_k = emit_attention_ptx(&bwd_spec).unwrap();
            let bwd_res = run_ptx_grid_3d(
                &bwd_k.ptx_text,
                [skv.div_ceil(64) as u32, hkv as u32, 1],
                bwd_k.threads_per_block,
                bwd_k.smem_bytes,
                &[
                    (
                        "tmap_q",
                        ParamVal::Tma3d {
                            buf: 0,
                            batches: hq as u32,
                            rows: sq as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_k",
                        ParamVal::Tma3d {
                            buf: 1,
                            batches: hkv as u32,
                            rows: skv as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_v",
                        ParamVal::Tma3d {
                            buf: 2,
                            batches: hkv as u32,
                            rows: skv as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_do",
                        ParamVal::Tma3d {
                            buf: 3,
                            batches: hq as u32,
                            rows: sq as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_d_row", ParamVal::Buf(6)),
                    // Blackwell adds `dQ` through its pointer, Hopper by TMA through its map (`bwd::reduces_dq`).
                    ("ptr_dq", ParamVal::Buf(7)),
                    ("tmap_dq", tmap_dq(hq, sq)),
                    ("ptr_dk", ParamVal::Buf(8)),
                    ("ptr_dv", ParamVal::Buf(9)),
                    ("ptr_span_start", ParamVal::Buf(10)),
                    ("ptr_span_end", ParamVal::Buf(11)),
                    ("ptr_key_bits", ParamVal::Buf(12)),
                    ("seq_q", ParamVal::U32(sq as u32)),
                    ("seq_kv", ParamVal::U32(skv as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                    ("key_words", ParamVal::U32(key_words as u32)),
                ],
                vec![
                    bf16_bytes(&q),
                    bf16_bytes(&k),
                    bf16_bytes(&v),
                    bf16_bytes(&d_o),
                    fwd_res.buffers[4].clone(),
                    fwd_res.buffers[5].clone(),
                    f32_bytes(&d_row),
                    vec![0u8; hq * sq * d * 4],
                    vec![0xAAu8; hkv * skv * d * 4],
                    vec![0xAAu8; hkv * skv * d * 4],
                    s32_bytes(&span_start),
                    s32_bytes(&span_end),
                    s32_bytes(&key_bits),
                ],
            );
            let got_dq = read_f32s(&bwd_res.buffers[7]);
            let got_dk = read_f32s(&bwd_res.buffers[8]);
            let got_dv = read_f32s(&bwd_res.buffers[9]);
            for ((name, got), want) in [
                ("dQ", &got_dq, &ref_dq),
                ("dK", &got_dk, &ref_dk),
                ("dV", &got_dv, &ref_dv),
            ]
            .into_iter()
            .map(|(n, g, w)| ((n, g), w))
            {
                for i in 0..want.len() {
                    assert!(
                        (f64::from(got[i]) - want[i]).abs() < 3e-2 * want[i].abs().max(1.0),
                        "Bwd spans.bits {sm:?} {name}[{i}] got={} ref={}",
                        got[i],
                        want[i]
                    );
                }
            }
            // Empty KV tile 4 (`k in 256..320`) must write exact zero `dK`/`dV`.
            for kv_h in 0..hkv {
                for ki in 256..skv {
                    for j in 0..d {
                        let idx = (kv_h * skv + ki) * d + j;
                        assert_eq!(got_dk[idx], 0.0, "empty kv tile {sm:?} dK[{idx}]");
                        assert_eq!(got_dv[idx], 0.0, "empty kv tile {sm:?} dV[{idx}]");
                    }
                }
            }

            // The pass of the queries' gradient alone holds each tile of queries and walks the key tiles its bits reach:
            // every element of `dQ` written over a buffer of garbage, and the rows that see no key exactly nothing.
            let dq_spec = AttentionCodegenSpec {
                symbol: format!("rime_attn_bits_skip_dq_{sm:?}"),
                direction: AttentionDirection::BackwardDq,
                ..bwd_spec.clone()
            };
            let dq_k = emit_attention_ptx(&dq_spec).unwrap();
            let tma = |buf: usize, batches: usize, rows: usize| ParamVal::Tma3d {
                buf,
                batches: batches as u32,
                rows: rows as u32,
                cols: d as u32,
                box_rows: 64,
                box_cols: d as u32,
                elem_bytes: 2,
            };
            let dq_res = run_ptx_grid_3d(
                &dq_k.ptx_text,
                [sq.div_ceil(64) as u32, hq as u32, 1],
                dq_k.threads_per_block,
                dq_k.smem_bytes,
                &[
                    ("tmap_q", tma(0, hq, sq)),
                    ("tmap_k", tma(1, hkv, skv)),
                    ("tmap_v", tma(2, hkv, skv)),
                    ("tmap_do", tma(3, hq, sq)),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dq", ParamVal::Buf(7)),
                    ("ptr_span_start", ParamVal::Buf(8)),
                    ("ptr_span_end", ParamVal::Buf(9)),
                    ("ptr_key_bits", ParamVal::Buf(10)),
                    ("seq_q", ParamVal::U32(sq as u32)),
                    ("seq_kv", ParamVal::U32(skv as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                    ("key_words", ParamVal::U32(key_words as u32)),
                ],
                vec![
                    bf16_bytes(&q),
                    bf16_bytes(&k),
                    bf16_bytes(&v),
                    bf16_bytes(&d_o),
                    fwd_res.buffers[4].clone(),
                    fwd_res.buffers[5].clone(),
                    f32_bytes(&d_row),
                    vec![0xAAu8; hq * sq * d * 4],
                    s32_bytes(&span_start),
                    s32_bytes(&span_end),
                    s32_bytes(&key_bits),
                ],
            );
            let walked_dq = read_f32s(&dq_res.buffers[7]);
            for h in 0..hq {
                let row = h * sq * d;
                for gradient in [&got_dq, &walked_dq] {
                    assert!(gradient[row..row + d].iter().all(|&x| x == 0.0), "{sm:?} head {h}");
                }
            }
            for (i, want) in ref_dq.iter().enumerate() {
                let got = f64::from(walked_dq[i]);
                assert!((got - want).abs() < 3e-2 * want.abs().max(1.0), "queries' pass {sm:?} dQ[{i}] got={got} ref={want}");
            }
            for h in 0..hq {
                for qi in 64..128 {
                    for j in 0..d {
                        assert_eq!(walked_dq[(h * sq + qi) * d + j], 0.0, "queries' pass {sm:?}: a row of no key {h}:{qi}:{j}");
                    }
                }
            }
        }

        // Case 2: Multi-chunk (`33` Q-tiles = `2112` queries, `Skv = 64`, `key_words = 2`) backward
        // where ONLY Q-tile 0 (`q=0..63`, chunk 0) and Q-tile 32 (`q=2048..2111`, chunk 1) are
        // active. Verifies the 32-tile chunked bitmask scanner crosses chunk boundaries cleanly
        // on both Blackwell and Hopper while skipping all 31 empty Q-tiles.
        let (sq2, skv2, kw2) = (2112usize, 64usize, 2usize);
        let q2 = fill(sq2 * d, 7, 13, 0.08);
        let k2 = fill(skv2 * d, 5, 11, 0.08);
        let v2 = fill(skv2 * d, 11, 15, 0.09);
        let do2 = fill(sq2 * d, 13, 9, 0.11);
        let s0_2 = vec![0i32; sq2];
        let s1_2 = vec![skv2 as i32; sq2];
        let mut kb2 = vec![0i32; kw2 * sq2];
        let mut lse2 = vec![0.0f32; sq2];
        let mut lse_tail2 = vec![0.0f32; sq2];
        let mut drow2 = vec![0.0f32; sq2];
        let mut ref_dq2 = vec![0.0f64; sq2 * d];
        let mut ref_dk2 = vec![0.0f64; skv2 * d];
        let mut ref_dv2 = vec![0.0f64; skv2 * d];
        for qi in (0..64).chain(2048..2112) {
            for ki in 0..skv2 {
                if (qi + ki) % 4 == 0 {
                    kb2[(ki / 32) * sq2 + qi] |= 1i32 << (ki % 32);
                }
            }
            let mut peak = f64::NEG_INFINITY;
            let mut scores = vec![f64::NEG_INFINITY; skv2];
            for ki in 0..skv2 {
                if (kb2[(ki / 32) * sq2 + qi] & (1i32 << (ki % 32))) == 0 {
                    continue;
                }
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += f64::from(q2[qi * d + j]) * f64::from(k2[ki * d + j]);
                }
                scores[ki] = dot * scale;
                if scores[ki] > peak {
                    peak = scores[ki];
                }
            }
            let mut denom = 0.0f64;
            let mut probs = vec![0.0f64; skv2];
            for ki in 0..skv2 {
                if scores[ki].is_finite() {
                    probs[ki] = (scores[ki] - peak).exp();
                    denom += probs[ki];
                }
            }
            let lse_exact = (peak + denom.ln()) * log2e;
            lse2[qi] = lse_exact as f32;
            lse_tail2[qi] = (lse_exact - f64::from(lse2[qi])) as f32;
            let mut out_q = vec![0.0f64; d];
            for ki in 0..skv2 {
                probs[ki] /= denom;
                for j in 0..d {
                    out_q[j] += probs[ki] * f64::from(v2[ki * d + j]);
                }
            }
            let mut along = 0.0f64;
            for j in 0..d {
                along += out_q[j] * f64::from(do2[qi * d + j]);
            }
            drow2[qi] = along as f32;
            for ki in 0..skv2 {
                let p = probs[ki];
                if p == 0.0 {
                    continue;
                }
                let mut dp = 0.0f64;
                for j in 0..d {
                    dp += f64::from(do2[qi * d + j]) * f64::from(v2[ki * d + j]);
                }
                let ds = p * (dp - along) * scale;
                for j in 0..d {
                    ref_dq2[qi * d + j] += ds * f64::from(k2[ki * d + j]);
                    ref_dk2[ki * d + j] += ds * f64::from(q2[qi * d + j]);
                    ref_dv2[ki * d + j] += p * f64::from(do2[qi * d + j]);
                }
            }
        }
        let surface2 = AttentionSurface {
            layout: AttentionLayout::Bhsd,
            heads: 1,
            spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
            ..AttentionSurface::default()
        };
        for sm in [TargetSm::Sm103a, TargetSm::Sm90a] {
            let bwd2 = make_spec(
                format!("rime_attn_bits_chunk2_bwd_{sm:?}"),
                sm,
                AttentionDirection::BackwardDkvDq,
                64,
                1,
                surface2,
            );
            let k_bwd2 = emit_attention_ptx(&bwd2).unwrap();
            let res2 = run_ptx_grid_3d(
                &k_bwd2.ptx_text,
                [1, 1, 1],
                k_bwd2.threads_per_block,
                k_bwd2.smem_bytes,
                &[
                    (
                        "tmap_q",
                        ParamVal::Tma3d {
                            buf: 0,
                            batches: 1,
                            rows: sq2 as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_k",
                        ParamVal::Tma3d {
                            buf: 1,
                            batches: 1,
                            rows: skv2 as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_v",
                        ParamVal::Tma3d {
                            buf: 2,
                            batches: 1,
                            rows: skv2 as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_do",
                        ParamVal::Tma3d {
                            buf: 3,
                            batches: 1,
                            rows: sq2 as u32,
                            cols: d as u32,
                            box_rows: 64,
                            box_cols: d as u32,
                            elem_bytes: 2,
                        },
                    ),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dq", ParamVal::Buf(7)),
                    ("tmap_dq", tmap_dq(1, sq2)),
                    ("ptr_dk", ParamVal::Buf(8)),
                    ("ptr_dv", ParamVal::Buf(9)),
                    ("ptr_span_start", ParamVal::Buf(10)),
                    ("ptr_span_end", ParamVal::Buf(11)),
                    ("ptr_key_bits", ParamVal::Buf(12)),
                    ("seq_q", ParamVal::U32(sq2 as u32)),
                    ("seq_kv", ParamVal::U32(skv2 as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                    ("key_words", ParamVal::U32(kw2 as u32)),
                ],
                vec![
                    bf16_bytes(&q2),
                    bf16_bytes(&k2),
                    bf16_bytes(&v2),
                    bf16_bytes(&do2),
                    f32_bytes(&lse2),
                    f32_bytes(&lse_tail2),
                    f32_bytes(&drow2),
                    vec![0u8; sq2 * d * 4],
                    vec![0xAAu8; skv2 * d * 4],
                    vec![0xAAu8; skv2 * d * 4],
                    s32_bytes(&s0_2),
                    s32_bytes(&s1_2),
                    s32_bytes(&kb2),
                ],
            );
            let got_dq2 = read_f32s(&res2.buffers[7]);
            let got_dk2 = read_f32s(&res2.buffers[8]);
            let got_dv2 = read_f32s(&res2.buffers[9]);
            for (name, got, want) in [
                ("dQ2", &got_dq2, &ref_dq2),
                ("dK2", &got_dk2, &ref_dk2),
                ("dV2", &got_dv2, &ref_dv2),
            ] {
                for i in 0..want.len() {
                    assert!(
                        (f64::from(got[i]) - want[i]).abs() < 3e-2 * want[i].abs().max(1.0),
                        "Multi-chunk bwd {sm:?} {name}[{i}] got={} ref={}",
                        got[i],
                        want[i]
                    );
                }
            }
            // Middle 31 skipped Q-tiles must stay exact zero.
            for qi in 64..2048 {
                for j in 0..d {
                    assert_eq!(got_dq2[qi * d + j], 0.0, "skipped chunk0/1 {sm:?} dQ2[{qi},{j}]");
                }
            }
        }

        // Case 3: Hopper `spans.bits` QSA (`runs: 1, bits: true`) with deeper rings (`stages = 3, 4`)
        // and exact `walked_tiles == stages` window must pass full protocol audit (`L_H_SPIN_EMPTY`
        // exercised when `walked_tiles > stages` and omitted inside the loop when `walked_tiles == stages`).
        let bits_only_surface = AttentionSurface {
            layout: AttentionLayout::Bhsd,
            heads: 4,
            spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
            ..AttentionSurface::default()
        };
        for &(block_kv, stages, mask) in &[
            (64u32, 3u32, AttentionMask::Causal),
            (128u32, 3u32, AttentionMask::Causal),
            (64u32, 4u32, AttentionMask::Causal),
            (128u32, 2u32, AttentionMask::SlidingWindow { window_size: 128 }),
        ] {
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_attn_bits_only_sm90_bkv{block_kv}_st{stages}"),
                target_sm: TargetSm::Sm90a,
                direction: AttentionDirection::Forward,
                dtype: MmaDType::Bf16,
                block_q: 128,
                block_kv,
                head_dim: 64,
                value_dim: 64,
                stages,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B128,
                surface: bits_only_surface,
                kv_splits: 1,
                packed_heads: 1,
            };
            emit_attention_ptx(&spec).unwrap_or_else(|e| {
                panic!("Hopper bits-only bkv={block_kv} st={stages} mask={mask:?} failed: {e}")
            });
        }

        // Case 4: Per-head `[B, Hq, K]` key IDs (`key_id_heads = Some(hq)`) with GQA (`hq = 2, hkv = 1`):
        // head 0 matches keys `0..32` (with query 0 narrowed to singleton key 0), while head 1 matches
        // keys `32..64` (with query 0 seeing no key). Exercises `varying_key_ids` on backward GQA
        // (`bwd_gqa_group = 2`) and `output_only` singleton exact zero on both Blackwell and Hopper.
        let (hq4, hkv4, sq4, skv4) = (2usize, 1usize, 64usize, 64usize);
        let q4 = fill(hq4 * sq4 * d, 11, 17, 0.08);
        let k4 = fill(hkv4 * skv4 * d, 5, 13, 0.08);
        let v4 = fill(hkv4 * skv4 * d, 7, 19, 0.09);
        let do4 = fill(hq4 * sq4 * d, 13, 11, 0.10);
        let mut s0_4 = vec![0i32; sq4];
        let mut s1_4 = vec![skv4 as i32; sq4];
        s0_4[0] = 0;
        s1_4[0] = 1;
        let qids4 = vec![1i32; sq4];
        let mut kids4 = vec![2i32; hq4 * skv4];
        kids4[..32].fill(1);
        for ki in 32..skv4 {
            kids4[skv4 + ki] = 1;
        }
        let mut ref_o4 = vec![0.0f64; hq4 * sq4 * d];
        let mut ref_dq4 = vec![0.0f64; hq4 * sq4 * d];
        let mut ref_dk4 = vec![0.0f64; hkv4 * skv4 * d];
        let mut ref_dv4 = vec![0.0f64; hkv4 * skv4 * d];
        for h in 0..hq4 {
            for qi in 0..sq4 {
                let mut peak = f64::NEG_INFINITY;
                let mut scores = vec![f64::NEG_INFINITY; skv4];
                for ki in (s0_4[qi] as usize)..(s1_4[qi] as usize) {
                    if kids4[h * skv4 + ki] != qids4[qi] {
                        continue;
                    }
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot += f64::from(q4[(h * sq4 + qi) * d + j]) * f64::from(k4[ki * d + j]);
                    }
                    scores[ki] = dot * scale;
                    if scores[ki] > peak {
                        peak = scores[ki];
                    }
                }
                if !peak.is_finite() {
                    continue;
                }
                let mut denom = 0.0f64;
                let mut probs = vec![0.0f64; skv4];
                for ki in 0..skv4 {
                    if scores[ki].is_finite() {
                        probs[ki] = (scores[ki] - peak).exp();
                        denom += probs[ki];
                    }
                }
                let mut out_q = vec![0.0f64; d];
                for ki in 0..skv4 {
                    probs[ki] /= denom;
                    for j in 0..d {
                        out_q[j] += probs[ki] * f64::from(v4[ki * d + j]);
                    }
                }
                for j in 0..d {
                    ref_o4[(h * sq4 + qi) * d + j] = out_q[j];
                }
                let mut along = 0.0f64;
                for j in 0..d {
                    along += out_q[j] * f64::from(do4[(h * sq4 + qi) * d + j]);
                }
                for ki in 0..skv4 {
                    let p = probs[ki];
                    if p == 0.0 {
                        continue;
                    }
                    let mut dp = 0.0f64;
                    for j in 0..d {
                        dp += f64::from(do4[(h * sq4 + qi) * d + j]) * f64::from(v4[ki * d + j]);
                    }
                    let ds = p * (dp - along) * scale;
                    for j in 0..d {
                        ref_dq4[(h * sq4 + qi) * d + j] += ds * f64::from(k4[ki * d + j]);
                        ref_dk4[ki * d + j] += ds * f64::from(q4[(h * sq4 + qi) * d + j]);
                        ref_dv4[ki * d + j] += p * f64::from(do4[(h * sq4 + qi) * d + j]);
                    }
                }
            }
        }
        let head_id_surface = AttentionSurface {
            layout: AttentionLayout::Bhsd,
            heads: hq4 as u32,
            spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
            key_id_heads: Some(hq4 as u32),
            ..AttentionSurface::default()
        };
        for sm in [TargetSm::Sm103a, TargetSm::Sm90a] {
            let fwd4 = make_spec(
                format!("rime_attn_key_id_heads_fwd_{sm:?}"),
                sm,
                AttentionDirection::Forward,
                64,
                hq4 as u32,
                head_id_surface,
            );
            let k_fwd4 = emit_attention_ptx(&fwd4).unwrap();
            let tma4 = |buf: usize, batches: usize, rows: usize| ParamVal::Tma3d {
                buf,
                batches: batches as u32,
                rows: rows as u32,
                cols: d as u32,
                box_rows: 64,
                box_cols: d as u32,
                elem_bytes: 2,
            };
            let fwd4_res = run_ptx_grid_3d(
                &k_fwd4.ptx_text,
                [1, hq4 as u32, 1],
                k_fwd4.threads_per_block,
                k_fwd4.smem_bytes,
                &[
                    ("tmap_q", tma4(0, hq4, sq4)),
                    ("tmap_k", tma4(1, hkv4, skv4)),
                    ("tmap_v", tma4(2, hkv4, skv4)),
                    ("ptr_o", ParamVal::Buf(3)),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_span_start", ParamVal::Buf(6)),
                    ("ptr_span_end", ParamVal::Buf(7)),
                    ("ptr_query_ids", ParamVal::Buf(8)),
                    ("ptr_key_ids", ParamVal::Buf(9)),
                    ("seq_q", ParamVal::U32(sq4 as u32)),
                    ("seq_kv", ParamVal::U32(skv4 as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                ],
                vec![
                    bf16_bytes(&q4),
                    bf16_bytes(&k4),
                    bf16_bytes(&v4),
                    vec![0xAAu8; hq4 * sq4 * d * 4],
                    vec![0xAAu8; hq4 * sq4 * 4],
                    vec![0xAAu8; hq4 * sq4 * 4],
                    s32_bytes(&s0_4),
                    s32_bytes(&s1_4),
                    s32_bytes(&qids4),
                    s32_bytes(&kids4),
                ],
            );
            let got_o4 = read_f32s(&fwd4_res.buffers[3]);
            for (i, want) in ref_o4.iter().enumerate() {
                assert!(
                    (f64::from(got_o4[i]) - want).abs() < 2e-2 * want.abs().max(1.0),
                    "Fwd key_id_heads {sm:?} O[{i}] got={} ref={want}",
                    got_o4[i],
                );
            }
            assert!(got_o4[sq4 * d..sq4 * d + d].iter().all(|&x| x == 0.0), "head 1 empty row 0 {sm:?}");

            let mut d_row4 = vec![0.0f32; hq4 * sq4];
            for h in 0..hq4 {
                for qi in 0..sq4 {
                    let mut sum = 0.0f32;
                    for j in 0..d {
                        sum += got_o4[(h * sq4 + qi) * d + j] * do4[(h * sq4 + qi) * d + j];
                    }
                    d_row4[h * sq4 + qi] = if h == 0 && qi == 0 { sum.next_up() } else { sum };
                }
            }
            let bwd4 = AttentionCodegenSpec {
                symbol: format!("rime_attn_key_id_heads_bwd_{sm:?}"),
                direction: AttentionDirection::BackwardDkvDq,
                surface: AttentionSurface { output_only: true, ..head_id_surface },
                ..fwd4.clone()
            };
            let k_bwd4 = emit_attention_ptx(&bwd4).unwrap();
            let bwd4_res = run_ptx_grid_3d(
                &k_bwd4.ptx_text,
                [1, hkv4 as u32, 1],
                k_bwd4.threads_per_block,
                k_bwd4.smem_bytes,
                &[
                    ("tmap_q", tma4(0, hq4, sq4)),
                    ("tmap_k", tma4(1, hkv4, skv4)),
                    ("tmap_v", tma4(2, hkv4, skv4)),
                    ("tmap_do", tma4(3, hq4, sq4)),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dq", ParamVal::Buf(7)),
                    ("tmap_dq", tmap_dq(hq4, sq4)),
                    ("ptr_dk", ParamVal::Buf(8)),
                    ("ptr_dv", ParamVal::Buf(9)),
                    ("ptr_span_start", ParamVal::Buf(10)),
                    ("ptr_span_end", ParamVal::Buf(11)),
                    ("ptr_query_ids", ParamVal::Buf(12)),
                    ("ptr_key_ids", ParamVal::Buf(13)),
                    ("seq_q", ParamVal::U32(sq4 as u32)),
                    ("seq_kv", ParamVal::U32(skv4 as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                ],
                vec![
                    bf16_bytes(&q4),
                    bf16_bytes(&k4),
                    bf16_bytes(&v4),
                    bf16_bytes(&do4),
                    fwd4_res.buffers[4].clone(),
                    fwd4_res.buffers[5].clone(),
                    f32_bytes(&d_row4),
                    vec![0u8; hq4 * sq4 * d * 4],
                    vec![0xAAu8; hkv4 * skv4 * d * 4],
                    vec![0xAAu8; hkv4 * skv4 * d * 4],
                    s32_bytes(&s0_4),
                    s32_bytes(&s1_4),
                    s32_bytes(&qids4),
                    s32_bytes(&kids4),
                ],
            );
            let got_dq4 = read_f32s(&bwd4_res.buffers[7]);
            let got_dk4 = read_f32s(&bwd4_res.buffers[8]);
            let got_dv4 = read_f32s(&bwd4_res.buffers[9]);
            for (name, got, want) in [
                ("dQ4", &got_dq4, &ref_dq4),
                ("dK4", &got_dk4, &ref_dk4),
                ("dV4", &got_dv4, &ref_dv4),
            ] {
                for (i, want) in want.iter().enumerate() {
                    assert!(
                        (f64::from(got[i]) - want).abs() < 3e-2 * want.abs().max(1.0),
                        "Bwd key_id_heads {sm:?} {name}[{i}] got={} ref={want}",
                        got[i],
                    );
                }
            }
            for h in 0..hq4 {
                let row = h * sq4 * d;
                assert!(
                    got_dq4[row..row + d].iter().all(|&x| x == 0.0),
                    "output_only singleton/empty row 0 must be exact zero {sm:?} head {h}"
                );
            }
            // Also verify packed-head forward (`varying_key_ids() && packed_heads > 1`) compiles and audits cleanly.
            let packed_fwd4 = AttentionCodegenSpec {
                symbol: format!("rime_attn_key_id_heads_packed_fwd_{sm:?}"),
                surface: AttentionSurface { layout: AttentionLayout::Bshd, ..head_id_surface },
                packed_heads: hq4 as u32,
                ..fwd4.clone()
            };
            emit_attention_ptx(&packed_fwd4)
                .unwrap_or_else(|e| panic!("packed_heads key_id_heads {sm:?} failed: {e}"));
        }

        // Case 5: Shared-head `spans.ids` (Hopper 8B-aligned `v2.u32` cached `key_ids` + uniform-doc fast path;
        // Blackwell 4-wide `ld.shared.v4.b32` doc-boundary scan + warp-uniform all-visible fast path + 4-chunk
        // double-buffered non-interleaved RoPE pullback + NaN-sentinel empty KV tile zero-skip + `BackwardDq`).
        let (sq5, skv5, half5) = (128usize, 192usize, d / 2);
        let hash_bf16 = |seed: u32, len: usize, amp: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let mut x = (i as u32).wrapping_add(seed).wrapping_mul(0x9E37_79B9);
                    x ^= x >> 16;
                    x = x.wrapping_mul(0x85EB_CA6B);
                    x ^= x >> 13;
                    rbf16((((x & 0xFFFF) as f32) / 32767.5 - 1.0) * amp)
                })
                .collect()
        };
        let nan_bytes = |n: usize| f32_bytes(&vec![f32::NAN; n]);
        let q5 = hash_bf16(11, sq5 * d, 1.8);
        let k5 = hash_bf16(29, skv5 * d, 1.8);
        let v5 = hash_bf16(47, skv5 * d, 1.2);
        let do5 = hash_bf16(71, sq5 * d, 1.2);
        let s0_5 = vec![0i32; sq5];
        let s1_5 = vec![skv5 as i32; sq5];
        let qids5: Vec<i32> = (0..sq5).map(|q| if q < 32 { 0 } else if q < 64 { 1 } else { 2 }).collect();
        let kids5: Vec<i32> = (0..skv5).map(|k| if k < 32 { 0 } else if k < 64 { 1 } else if k < 128 { 2 } else { 9 }).collect();
        let q_cos5: Vec<f32> = (0..sq5 * half5).map(|i| (i as f32 * 0.13 + 0.37).cos()).collect();
        let q_sin5: Vec<f32> = (0..sq5 * half5).map(|i| (i as f32 * 0.13 + 0.37).sin()).collect();
        let k_cos5: Vec<f32> = (0..skv5 * half5).map(|i| (i as f32 * 0.17 + 0.53).cos()).collect();
        let k_sin5: Vec<f32> = (0..skv5 * half5).map(|i| (i as f32 * 0.17 + 0.53).sin()).collect();
        let mut ref_o5 = vec![0.0f64; sq5 * d];
        let mut ref_dq5 = vec![0.0f64; sq5 * d];
        let mut ref_dk5 = vec![0.0f64; skv5 * d];
        let mut ref_dv5 = vec![0.0f64; skv5 * d];
        for qi in 0..sq5 {
            let mut peak = f64::NEG_INFINITY;
            let mut scores = vec![f64::NEG_INFINITY; skv5];
            for ki in 0..skv5 {
                if qids5[qi] != kids5[ki] {
                    continue;
                }
                let dot: f64 = (0..d).map(|j| f64::from(q5[qi * d + j]) * f64::from(k5[ki * d + j])).sum();
                scores[ki] = dot * scale;
                peak = peak.max(scores[ki]);
            }
            let probs: Vec<f64> = scores.iter().map(|&s| if s.is_finite() { (s - peak).exp() } else { 0.0 }).collect();
            let denom: f64 = probs.iter().sum();
            for ki in 0..skv5 {
                let p = probs[ki] / denom;
                if p == 0.0 {
                    continue;
                }
                for j in 0..d {
                    ref_o5[qi * d + j] += p * f64::from(v5[ki * d + j]);
                }
            }
            let along: f64 = (0..d).map(|j| ref_o5[qi * d + j] * f64::from(do5[qi * d + j])).sum();
            for ki in 0..skv5 {
                let p = probs[ki] / denom;
                if p == 0.0 {
                    continue;
                }
                let dp: f64 = (0..d).map(|j| f64::from(do5[qi * d + j]) * f64::from(v5[ki * d + j])).sum();
                let ds = p * (dp - along) * scale;
                for j in 0..d {
                    ref_dq5[qi * d + j] += ds * f64::from(k5[ki * d + j]);
                    ref_dk5[ki * d + j] += ds * f64::from(q5[qi * d + j]);
                    ref_dv5[ki * d + j] += p * f64::from(do5[qi * d + j]);
                }
            }
        }
        let inv_rope_ref = |src: &[f64], rows: usize, cos: &[f32], sin: &[f32]| -> Vec<f64> {
            let mut out = src.to_vec();
            for r in 0..rows {
                for j in 0..half5 {
                    let (a, b) = (src[r * d + j], src[r * d + half5 + j]);
                    let (c, s) = (f64::from(cos[r * half5 + j]), f64::from(sin[r * half5 + j]));
                    out[r * d + j] = c * a + s * b;
                    out[r * d + half5 + j] = c * b - s * a;
                }
            }
            out
        };
        let check_blocks = |tag: &str, got: &[f32], want: &[f64], ranges: &[std::ops::Range<usize>], tol: f64| {
            for range in ranges {
                let (mut chunk_err2, mut chunk_ref2) = ([0.0f64; 8], [0.0f64; 8]);
                for r in range.clone() {
                    for j in 0..d {
                        let idx = r * d + j;
                        assert!(got[idx].is_finite(), "{tag} non-finite at [{r},{j}]={}", got[idx]);
                        let diff = f64::from(got[idx]) - want[idx];
                        chunk_err2[j / 8] += diff * diff;
                        chunk_ref2[j / 8] += want[idx] * want[idx];
                    }
                }
                for ch in 0..8 {
                    assert!(chunk_ref2[ch] > 1e-2, "{tag} rows {range:?} chunk {ch} ref energy too small: {}", chunk_ref2[ch]);
                    let rel = (chunk_err2[ch] / chunk_ref2[ch]).sqrt();
                    assert!(rel < tol, "{tag} rows {range:?} chunk {ch} rel_l2={rel:.4} >= {tol}");
                }
            }
        };
        let active_blocks = [0..32, 32..64, 64..128];
        let ref_dq5_rot = inv_rope_ref(&ref_dq5, sq5, &q_cos5, &q_sin5);
        let ref_dk5_rot = inv_rope_ref(&ref_dk5, skv5, &k_cos5, &k_sin5);
        let doc_ids_surf = AttentionSurface {
            layout: AttentionLayout::Bhsd,
            heads: 1,
            spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
            ..AttentionSurface::default()
        };
        let tma5 = |buf: usize, rows: usize| ParamVal::Tma3d {
            buf,
            batches: 1,
            rows: rows as u32,
            cols: d as u32,
            box_rows: 64,
            box_cols: d as u32,
            elem_bytes: 2,
        };
        let fwd5_spec = make_spec("rime_attn_doc_ids_cached_fwd_sm90a".into(), TargetSm::Sm90a, AttentionDirection::Forward, 64, 1, doc_ids_surf);
        let k_fwd5 = emit_attention_ptx(&fwd5_spec).unwrap();
        let fwd5_res = run_ptx_grid_3d(
            &k_fwd5.ptx_text,
            [2, 1, 1],
            k_fwd5.threads_per_block,
            k_fwd5.smem_bytes,
            &[
                ("tmap_q", tma5(0, sq5)), ("tmap_k", tma5(1, skv5)), ("tmap_v", tma5(2, skv5)),
                ("ptr_o", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                ("ptr_span_start", ParamVal::Buf(6)), ("ptr_span_end", ParamVal::Buf(7)),
                ("ptr_query_ids", ParamVal::Buf(8)), ("ptr_key_ids", ParamVal::Buf(9)),
                ("seq_q", ParamVal::U32(sq5 as u32)), ("seq_kv", ParamVal::U32(skv5 as u32)), ("scale_log2e", ParamVal::F32(scale_log2e)),
            ],
            vec![
                bf16_bytes(&q5), bf16_bytes(&k5), bf16_bytes(&v5),
                nan_bytes(sq5 * d), nan_bytes(sq5), nan_bytes(sq5),
                s32_bytes(&s0_5), s32_bytes(&s1_5), s32_bytes(&qids5), s32_bytes(&kids5),
            ],
        );
        let got_o5 = read_f32s(&fwd5_res.buffers[3]);
        check_blocks("Hopper cached kids O", &got_o5, &ref_o5, &active_blocks, 2e-2);
        let (fwd5_lse, fwd5_tail) = (fwd5_res.buffers[4].clone(), fwd5_res.buffers[5].clone());

        // Blackwell `fwd_sparse_meta` (`block_q=128`, `bits+ids`) witness exercising `L_SM_MIXED_DOC`,
        // zero-half skips (`L_SM_MIXED_SKIP_{0,1}`) with matching doc IDs inside the zeroed halves,
        // predicated `or.b32` filtering of swapped doc IDs in the active halves, and batched `emit_p_chunk`.
        let kw5 = skv5 / 32;
        let mut kids5_meta = kids5.clone();
        kids5_meta[4] = 1;
        kids5_meta[36] = 0;
        let mut kbits5_meta = vec![0i32; kw5 * sq5];
        let mut ref_o5_meta = vec![0.0f64; sq5 * d];
        for qi in 0..sq5 {
            let mut peak = f64::NEG_INFINITY;
            let mut scores = vec![f64::NEG_INFINITY; skv5];
            for ki in 0..skv5 {
                let bit_on = if qi < 32 {
                    ki < 32
                } else if qi < 64 {
                    (32..64).contains(&ki)
                } else {
                    ki < 128
                };
                if bit_on {
                    kbits5_meta[(ki / 32) * sq5 + qi] |= 1i32 << (ki % 32);
                }
                if bit_on && qids5[qi] == kids5_meta[ki] {
                    let dot: f64 = (0..d).map(|j| f64::from(q5[qi * d + j]) * f64::from(k5[ki * d + j])).sum();
                    scores[ki] = dot * scale;
                    peak = peak.max(scores[ki]);
                }
            }
            let probs: Vec<f64> = scores.iter().map(|&s| if s.is_finite() { (s - peak).exp() } else { 0.0 }).collect();
            let denom: f64 = probs.iter().sum();
            for ki in 0..skv5 {
                let p = probs[ki] / denom;
                if p != 0.0 {
                    for j in 0..d {
                        ref_o5_meta[qi * d + j] += p * f64::from(v5[ki * d + j]);
                    }
                }
            }
        }
        let meta_surf = AttentionSurface {
            spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
            ..doc_ids_surf
        };
        let fwd5_bw_spec = make_spec("rime_attn_doc_ids_meta_fwd_sm103a".into(), TargetSm::Sm103a, AttentionDirection::Forward, 128, 1, meta_surf);
        let k_fwd5_bw = emit_attention_ptx(&fwd5_bw_spec).unwrap();
        let tma5_q128 = ParamVal::Tma3d { buf: 0, batches: 1, rows: sq5 as u32, cols: d as u32, box_rows: 128, box_cols: d as u32, elem_bytes: 2 };
        let fwd5_bw_res = run_ptx_grid_3d(
            &k_fwd5_bw.ptx_text,
            [1, 1, 1],
            k_fwd5_bw.threads_per_block,
            k_fwd5_bw.smem_bytes,
            &[
                ("tmap_q", tma5_q128), ("tmap_k", tma5(1, skv5)), ("tmap_v", tma5(2, skv5)),
                ("ptr_o", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                ("ptr_span_start", ParamVal::Buf(6)), ("ptr_span_end", ParamVal::Buf(7)),
                ("ptr_key_bits", ParamVal::Buf(8)), ("ptr_query_ids", ParamVal::Buf(9)), ("ptr_key_ids", ParamVal::Buf(10)),
                ("seq_q", ParamVal::U32(sq5 as u32)), ("seq_kv", ParamVal::U32(skv5 as u32)),
                ("scale_log2e", ParamVal::F32(scale_log2e)), ("key_words", ParamVal::U32(kw5 as u32)),
            ],
            vec![
                bf16_bytes(&q5), bf16_bytes(&k5), bf16_bytes(&v5),
                nan_bytes(sq5 * d), nan_bytes(sq5), nan_bytes(sq5),
                s32_bytes(&s0_5), s32_bytes(&s1_5), s32_bytes(&kbits5_meta), s32_bytes(&qids5), s32_bytes(&kids5_meta),
            ],
        );
        check_blocks("Sm103a fwd_sparse_meta O", &read_f32s(&fwd5_bw_res.buffers[3]), &ref_o5_meta, &active_blocks, 2e-2);
        let d_row5: Vec<f32> = (0..sq5).map(|qi| (0..d).map(|j| got_o5[qi * d + j] * do5[qi * d + j]).sum()).collect();
        let bwd5_hp_spec = make_spec("rime_attn_doc_ids_cached_bwd_sm90a".into(), TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, 64, 1, doc_ids_surf);
        let k_bwd5_hp = emit_attention_ptx(&bwd5_hp_spec).unwrap();
        let bwd5_hp_res = run_ptx_grid_3d(
            &k_bwd5_hp.ptx_text,
            [3, 1, 1],
            k_bwd5_hp.threads_per_block,
            k_bwd5_hp.smem_bytes,
            &[
                ("tmap_q", tma5(0, sq5)), ("tmap_k", tma5(1, skv5)), ("tmap_v", tma5(2, skv5)), ("tmap_do", tma5(3, sq5)),
                ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                ("ptr_dq", ParamVal::Buf(7)), ("tmap_dq", tmap_dq(1, sq5)),
                ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                ("ptr_span_start", ParamVal::Buf(10)), ("ptr_span_end", ParamVal::Buf(11)),
                ("ptr_query_ids", ParamVal::Buf(12)), ("ptr_key_ids", ParamVal::Buf(13)),
                ("seq_q", ParamVal::U32(sq5 as u32)), ("seq_kv", ParamVal::U32(skv5 as u32)), ("scale_log2e", ParamVal::F32(scale_log2e)),
            ],
            vec![
                bf16_bytes(&q5), bf16_bytes(&k5), bf16_bytes(&v5), bf16_bytes(&do5),
                fwd5_lse.clone(), fwd5_tail.clone(), f32_bytes(&d_row5),
                vec![0u8; sq5 * d * 4], nan_bytes(skv5 * d), nan_bytes(skv5 * d),
                s32_bytes(&s0_5), s32_bytes(&s1_5), s32_bytes(&qids5), s32_bytes(&kids5),
            ],
        );
        let (got_dq5_hp, got_dk5_hp, got_dv5_hp) = (read_f32s(&bwd5_hp_res.buffers[7]), read_f32s(&bwd5_hp_res.buffers[8]), read_f32s(&bwd5_hp_res.buffers[9]));
        check_blocks("Sm90a cached kids dQ5", &got_dq5_hp, &ref_dq5, &active_blocks, 3e-2);
        check_blocks("Sm90a cached kids dK5", &got_dk5_hp, &ref_dk5, &active_blocks, 3e-2);
        check_blocks("Sm90a cached kids dV5", &got_dv5_hp, &ref_dv5, &active_blocks, 3e-2);
        assert!(got_dk5_hp[128 * d..].iter().all(|&x| x == 0.0) && got_dv5_hp[128 * d..].iter().all(|&x| x == 0.0), "Sm90a empty KV tile 2 must zero NaN-sentinel dK/dV");
        let rope_surf = AttentionSurface {
            rope_pullback: Some(RopePullback {
                rope: Rope { rotary_dim: d as u32, interleaved: false, trailing: false, rows: false },
                query: true,
                key: true,
            }),
            ..doc_ids_surf
        };
        let bwd5_spec = make_spec("rime_attn_doc_ids_rope_bwd_sm103a".into(), TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, 64, 1, rope_surf);
        let k_bwd5 = emit_attention_ptx(&bwd5_spec).unwrap();
        let bwd5_res = run_ptx_grid_3d(
            &k_bwd5.ptx_text,
            [3, 1, 1],
            k_bwd5.threads_per_block,
            k_bwd5.smem_bytes,
            &[
                ("tmap_q", tma5(0, sq5)), ("tmap_k", tma5(1, skv5)), ("tmap_v", tma5(2, skv5)), ("tmap_do", tma5(3, sq5)),
                ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                ("ptr_dq", ParamVal::Buf(7)), ("tmap_dq", tmap_dq(1, sq5)),
                ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                ("ptr_span_start", ParamVal::Buf(10)), ("ptr_span_end", ParamVal::Buf(11)),
                ("ptr_query_ids", ParamVal::Buf(12)), ("ptr_key_ids", ParamVal::Buf(13)),
                ("ptr_query_cos", ParamVal::Buf(14)), ("ptr_query_sin", ParamVal::Buf(15)),
                ("ptr_key_cos", ParamVal::Buf(16)), ("ptr_key_sin", ParamVal::Buf(17)),
                ("seq_q", ParamVal::U32(sq5 as u32)), ("seq_kv", ParamVal::U32(skv5 as u32)), ("scale_log2e", ParamVal::F32(scale_log2e)),
            ],
            vec![
                bf16_bytes(&q5), bf16_bytes(&k5), bf16_bytes(&v5), bf16_bytes(&do5),
                fwd5_lse.clone(), fwd5_tail.clone(), f32_bytes(&d_row5),
                vec![0u8; sq5 * d * 4], nan_bytes(skv5 * d), nan_bytes(skv5 * d),
                s32_bytes(&s0_5), s32_bytes(&s1_5), s32_bytes(&qids5), s32_bytes(&kids5),
                f32_bytes(&q_cos5), f32_bytes(&q_sin5), f32_bytes(&k_cos5), f32_bytes(&k_sin5),
            ],
        );
        let (got_dq5, got_dk5, got_dv5) = (read_f32s(&bwd5_res.buffers[7]), read_f32s(&bwd5_res.buffers[8]), read_f32s(&bwd5_res.buffers[9]));
        check_blocks("Sm103a doc+rope dQ5", &got_dq5, &ref_dq5_rot, &active_blocks, 3e-2);
        check_blocks("Sm103a doc+rope dK5", &got_dk5, &ref_dk5_rot, &active_blocks, 3e-2);
        check_blocks("Sm103a doc+rope dV5", &got_dv5, &ref_dv5, &active_blocks, 3e-2);
        assert!(got_dk5[128 * d..].iter().all(|&x| x == 0.0) && got_dv5[128 * d..].iter().all(|&x| x == 0.0), "empty KV tile 2 must zero NaN-sentinel dK/dV");

        let dq5_spec = make_spec("rime_attn_doc_ids_dq_sm103a".into(), TargetSm::Sm103a, AttentionDirection::BackwardDq, 64, 1, doc_ids_surf);
        let k_dq5 = emit_attention_ptx(&dq5_spec).unwrap();
        let dq5_res = run_ptx_grid_3d(
            &k_dq5.ptx_text,
            [2, 1, 1],
            k_dq5.threads_per_block,
            k_dq5.smem_bytes,
            &[
                ("tmap_q", tma5(0, sq5)), ("tmap_k", tma5(1, skv5)), ("tmap_v", tma5(2, skv5)), ("tmap_do", tma5(3, sq5)),
                ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                ("ptr_dq", ParamVal::Buf(7)),
                ("ptr_span_start", ParamVal::Buf(8)), ("ptr_span_end", ParamVal::Buf(9)),
                ("ptr_query_ids", ParamVal::Buf(10)), ("ptr_key_ids", ParamVal::Buf(11)),
                ("seq_q", ParamVal::U32(sq5 as u32)), ("seq_kv", ParamVal::U32(skv5 as u32)), ("scale_log2e", ParamVal::F32(scale_log2e)),
            ],
            vec![
                bf16_bytes(&q5), bf16_bytes(&k5), bf16_bytes(&v5), bf16_bytes(&do5),
                fwd5_lse, fwd5_tail, f32_bytes(&d_row5),
                nan_bytes(sq5 * d), s32_bytes(&s0_5), s32_bytes(&s1_5), s32_bytes(&qids5), s32_bytes(&kids5),
            ],
        );
        check_blocks("Sm103a BackwardDq doc_ids dQ5", &read_f32s(&dq5_res.buffers[7]), &ref_dq5, &active_blocks, 3e-2);

        // Case 6: Multi-batch, multi-head BSHD causal GQA (`B=2, S=256, Hq=4, Hkv=2`) exercising:
        // - global longest-first causal CTA/cluster remap (`group_x=1` & `group_x=2`),
        // - Blackwell 1-CTA `wide_tmem=512` `disjoint_dq` (`D=64 128×128 st=2`),
        // - Blackwell 1-CTA `asym_q_ring` `2×Q+1×dO` (`D=128 128×128 st=1`, `230,400 B` SMEM, `dq_over_dp`),
        // - Blackwell 2-CTA pair fwd (`256×128 st=3`) & pair bwd (`128×128 st=2`, `Forward` walk, batched ALU),
        // - Blackwell `BackwardDq` (`128×64 st=2`, batched ALU, causal remap),
        // - Hopper fwd (`128×64 st=3`, issue-only ping-pong handoff) & Hopper bwd (`64×128 st=3`, `Forward` walk, `output_only`).
        let (b6, s6, hq6, hkv6) = (2usize, 256usize, 4usize, 2usize);
        let gqa6 = hq6 / hkv6;
        let check_bshd = |tag: &str, got: &[f32], want: &[f64], heads: usize, hd: usize, tol: f64| {
            assert_eq!(got.len(), want.len(), "{tag} len");
            for (i, &v) in got.iter().enumerate() {
                assert!(v.is_finite(), "{tag} non-finite at {i}: {v}");
            }
            for bi in 0..b6 {
                for hi in 0..heads {
                    for blk in [0usize, 128] {
                        let (mut err2, mut ref2) = (0.0f64, 0.0f64);
                        for ri in blk..blk + 128 {
                            let base = ((bi * s6 + ri) * heads + hi) * hd;
                            for j in 0..hd {
                                let dlt = f64::from(got[base + j]) - want[base + j];
                                err2 += dlt * dlt;
                                ref2 += want[base + j] * want[base + j];
                            }
                        }
                        assert!(ref2 > 1e-2, "{tag} b={bi} h={hi} blk={blk} degenerate ref energy {ref2}");
                        let rel = (err2 / ref2).sqrt();
                        assert!(rel < tol, "{tag} b={bi} h={hi} blk={blk} rel L2 {rel:.4} >= {tol}");
                    }
                }
            }
        };
        for hd6 in [64usize, 128usize] {
            let sc6 = 1.0f64 / (hd6 as f64).sqrt();
            let sc6_l2e = (sc6 * std::f64::consts::LOG2_E) as f32;
            let q6 = hash_bf16(101 + hd6 as u32, b6 * s6 * hq6 * hd6, 1.4);
            let k6 = hash_bf16(211 + hd6 as u32, b6 * s6 * hkv6 * hd6, 1.4);
            let v6 = hash_bf16(307 + hd6 as u32, b6 * s6 * hkv6 * hd6, 1.1);
            let do6 = hash_bf16(409 + hd6 as u32, b6 * s6 * hq6 * hd6, 1.1);
            let mut ref_o6 = vec![0.0f64; b6 * s6 * hq6 * hd6];
            let mut ref_lse6 = vec![0.0f32; b6 * hq6 * s6];
            let mut ref_d6 = vec![0.0f32; b6 * hq6 * s6];
            let mut ref_dq6 = vec![0.0f64; b6 * s6 * hq6 * hd6];
            let mut ref_dk6 = vec![0.0f64; b6 * s6 * hkv6 * hd6];
            let mut ref_dv6 = vec![0.0f64; b6 * s6 * hkv6 * hd6];
            for bi in 0..b6 {
                for hi in 0..hq6 {
                    let khi = hi / gqa6;
                    for qi in 0..s6 {
                        let qbase = ((bi * s6 + qi) * hq6 + hi) * hd6;
                        let mut peak = f64::NEG_INFINITY;
                        let mut scs = Vec::with_capacity(qi + 1);
                        for ki in 0..=qi {
                            let kbase = ((bi * s6 + ki) * hkv6 + khi) * hd6;
                            let dot: f64 = (0..hd6).map(|j| f64::from(q6[qbase + j]) * f64::from(k6[kbase + j])).sum();
                            let s = dot * sc6;
                            peak = peak.max(s);
                            scs.push(s);
                        }
                        let mut probs = Vec::with_capacity(qi + 1);
                        let mut denom = 0.0f64;
                        for &s in &scs {
                            let e = (s - peak).exp();
                            denom += e;
                            probs.push(e);
                        }
                        let lse = peak + denom.ln();
                        ref_lse6[(bi * hq6 + hi) * s6 + qi] = (lse * std::f64::consts::LOG2_E) as f32;
                        for (ki, &e) in probs.iter().enumerate() {
                            let p = e / denom;
                            let vbase = ((bi * s6 + ki) * hkv6 + khi) * hd6;
                            for j in 0..hd6 {
                                ref_o6[qbase + j] += p * f64::from(v6[vbase + j]);
                            }
                        }
                        let along: f64 = (0..hd6).map(|j| ref_o6[qbase + j] * f64::from(do6[qbase + j])).sum();
                        ref_d6[(bi * hq6 + hi) * s6 + qi] = along as f32;
                        for (ki, &e) in probs.iter().enumerate() {
                            let p = e / denom;
                            let kvbase = ((bi * s6 + ki) * hkv6 + khi) * hd6;
                            let dp: f64 = (0..hd6).map(|j| f64::from(do6[qbase + j]) * f64::from(v6[kvbase + j])).sum();
                            let ds = if qi == 0 { 0.0 } else { p * (dp - along) * sc6 };
                            for j in 0..hd6 {
                                ref_dq6[qbase + j] += ds * f64::from(k6[kvbase + j]);
                                ref_dk6[kvbase + j] += ds * f64::from(q6[qbase + j]);
                                ref_dv6[kvbase + j] += p * f64::from(do6[qbase + j]);
                            }
                        }
                    }
                }
            }
            let tma4 = |buf: usize, heads: usize, box_rows: u32, box_cols: u32| ParamVal::Tma4d {
                buf, batches: b6 as u32, rows: s6 as u32, heads: heads as u32, cols: hd6 as u32,
                box_rows, box_cols, elem_bytes: 2,
            };
            let bshd_surf = AttentionSurface { layout: AttentionLayout::Bshd, heads: hq6 as u32, ..AttentionSurface::default() };
            let bshd_out_only = AttentionSurface { output_only: true, ..bshd_surf };
            let mk6 = |sym: &str, sm: TargetSm, dir: AttentionDirection, (bq, bkv, st): (u32, u32, u32), pair: bool, surf: AttentionSurface| {
                AttentionCodegenSpec {
                    symbol: sym.into(), target_sm: sm, direction: dir, dtype: MmaDType::Bf16,
                    block_q: bq, block_kv: bkv, head_dim: hd6 as u32, value_dim: hd6 as u32, stages: st,
                    cluster_ctas: if pair { 2 } else { 1 }, allow_nonportable_cluster: false, uses_cta_group_2: pair,
                    uses_pdl: false, mask: AttentionMask::Causal, softcap: false, gqa_ratio: gqa6 as u32,
                    swizzle: SwizzleMode::B128, surface: surf, kv_splits: 1, packed_heads: 1,
                }
            };
            let box_c = (hd6 as u32).min(64);
            let run_fwd6 = |tag: &str, spec: &AttentionCodegenSpec, q_br: u32, k_br: u32, v_br: u32, v_bc: u32, gx: u32| {
                let k = emit_attention_ptx(spec).unwrap_or_else(|e| panic!("{tag} emit: {e}"));
                let res = run_ptx_grid_3d(
                    &k.ptx_text, [gx, b6 as u32, hq6 as u32], k.threads_per_block, k.smem_bytes,
                    &[
                        ("tmap_q", tma4(0, hq6, q_br, box_c)),
                        ("tmap_k", tma4(1, hkv6, k_br, box_c)),
                        ("tmap_v", tma4(2, hkv6, v_br, v_bc)),
                        ("ptr_o", ParamVal::Buf(3)),
                        ("ptr_lse", ParamVal::Buf(4)),
                        ("ptr_lse_tail", ParamVal::Buf(5)),
                        ("seq_q", ParamVal::U32(s6 as u32)),
                        ("seq_kv", ParamVal::U32(s6 as u32)),
                        ("scale_log2e", ParamVal::F32(sc6_l2e)),
                    ],
                    vec![
                        bf16_bytes(&q6), bf16_bytes(&k6), bf16_bytes(&v6),
                        nan_bytes(b6 * s6 * hq6 * hd6), nan_bytes(b6 * hq6 * s6), nan_bytes(b6 * hq6 * s6),
                    ],
                );
                check_bshd(tag, &read_f32s(&res.buffers[3]), &ref_o6, hq6, hd6, 2.5e-2);
            };
            let run_bwd6 = |tag: &str, spec: &AttentionCodegenSpec, q_br: u32, kv_br: u32, gx: u32, tmap_dq: bool| -> GeneratedKernel {
                let k = emit_attention_ptx(spec).unwrap_or_else(|e| panic!("{tag} emit: {e}"));
                let dq_param = if tmap_dq {
                    ParamVal::Writable(Box::new(ParamVal::Tma4d {
                        buf: 7, batches: b6 as u32, rows: s6 as u32, heads: hq6 as u32, cols: hd6 as u32,
                        box_rows: 64, box_cols: 32, elem_bytes: 4,
                    }))
                } else {
                    ParamVal::Buf(7)
                };
                let dq_name = if tmap_dq { "tmap_dq" } else { "ptr_dq" };
                let res = run_ptx_grid_3d(
                    &k.ptx_text, [gx, b6 as u32, hkv6 as u32], k.threads_per_block, k.smem_bytes,
                    &[
                        ("tmap_q", tma4(0, hq6, q_br, box_c)),
                        ("tmap_k", tma4(1, hkv6, kv_br, box_c)),
                        ("tmap_v", tma4(2, hkv6, kv_br, box_c)),
                        ("tmap_do", tma4(3, hq6, q_br, box_c)),
                        ("ptr_lse", ParamVal::Buf(4)),
                        ("ptr_lse_tail", ParamVal::Buf(5)),
                        ("ptr_d_row", ParamVal::Buf(6)),
                        (dq_name, dq_param),
                        ("ptr_dk", ParamVal::Buf(8)),
                        ("ptr_dv", ParamVal::Buf(9)),
                        ("seq_q", ParamVal::U32(s6 as u32)),
                        ("seq_kv", ParamVal::U32(s6 as u32)),
                        ("scale_log2e", ParamVal::F32(sc6_l2e)),
                    ],
                    vec![
                        bf16_bytes(&q6), bf16_bytes(&k6), bf16_bytes(&v6), bf16_bytes(&do6),
                        f32_bytes(&ref_lse6), vec![0u8; b6 * hq6 * s6 * 4], f32_bytes(&ref_d6),
                        vec![0u8; b6 * s6 * hq6 * hd6 * 4], nan_bytes(b6 * s6 * hkv6 * hd6), nan_bytes(b6 * s6 * hkv6 * hd6),
                    ],
                );
                let (gdq, gdk, gdv) = (read_f32s(&res.buffers[7]), read_f32s(&res.buffers[8]), read_f32s(&res.buffers[9]));
                check_bshd(&format!("{tag} dQ"), &gdq, &ref_dq6, hq6, hd6, 3.5e-2);
                check_bshd(&format!("{tag} dK"), &gdk, &ref_dk6, hkv6, hd6, 3.5e-2);
                check_bshd(&format!("{tag} dV"), &gdv, &ref_dv6, hkv6, hd6, 3.5e-2);
                for bi in 0..b6 {
                    for hi in 0..hq6 {
                        let r0 = (bi * s6 * hq6 + hi) * hd6;
                        assert!(gdq[r0..r0 + hd6].iter().all(|&x| x == 0.0), "{tag} row 0 singleton must be exact zero");
                    }
                }
                k
            };
            if hd6 == 64 {
                run_fwd6("Sm103a d64 fwd remap", &mk6("rime_c6_bw_d64_fwd", TargetSm::Sm103a, AttentionDirection::Forward, (128, 64, 3), false, bshd_surf), 128, 64, 64, 64, 2);
                // 4-WG 1-CTA `128Q × 128K` (`TiledProgram` + `SmemOverlaySlab`, `512` threads, `512` TMEM, `tmap_dq` 2×64 panels).
                let k_kf64 = run_bwd6("Sm103a d64 128x128 tiled bwd", &mk6("rime_c6_bw_d64_kf", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, (128, 128, 2), false, bshd_out_only), 128, 128, 2, true);
                assert_eq!((k_kf64.threads_per_block, k_kf64.tmem_columns), (512, 512), "D=64 128x128 must select 512t tiled 128x128 backward");
                // Small-SMEM `D=64 64x128 st=2`: `2*smem <= max_smem` keeps 256 TMEM (`!separate_dp`), preserving 2-CTA residency.
                let k_bw64_64x128 = run_bwd6("Sm103a d64 64x128 st2 non-wide bwd", &mk6("rime_c6_bw_d64_64x128", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, (64, 128, 2), false, bshd_out_only), 64, 128, 2, false);
                assert_eq!(k_bw64_64x128.tmem_columns, 256, "D=64 64x128 st=2 must keep 256 TMEM");
                run_fwd6("Sm90a d64 pp fwd", &mk6("rime_c6_h_d64_fwd", TargetSm::Sm90a, AttentionDirection::Forward, (128, 64, 3), false, bshd_surf), 128, 64, 64, 64, 2);
                run_bwd6("Sm90a d64 bwd remap+fwd", &mk6("rime_c6_h_d64_bwd", TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, (64, 128, 3), false, bshd_out_only), 64, 64, 2, true);
            } else {
                let k_kf128 = run_bwd6("Sm103a d128 128x128 tiled bwd", &mk6("rime_c6_bw_d128_kf", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, (128, 128, 1), false, bshd_out_only), 128, 128, 2, true);
                assert_eq!((k_kf128.threads_per_block, k_kf128.smem_bytes), (512, 232_448), "D=128 128x128 must select 512t 232,448 B tiled 128x128 backward");
                run_fwd6("Sm103a d128 256x128 3k2v corr fwd", &mk6("rime_c6_bw_d128_2wg", TargetSm::Sm103a, AttentionDirection::Forward, (256, 128, 2), false, bshd_surf), 256, 128, 128, 64, 1);
                run_fwd6("Sm103a d128 pair fwd remap", &mk6("rime_c6_bw_d128_pfwd", TargetSm::Sm103a, AttentionDirection::Forward, (256, 128, 3), true, bshd_surf), 128, 64, 128, 64, 2);
                let k_pb2 = run_bwd6("Sm103a d128 pair3wg st2 bwd", &mk6("rime_c6_bw_d128_pbwd", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, (128, 128, 2), true, bshd_out_only), 32, 64, 4, false);
                assert_eq!(k_pb2.threads_per_block, 384, "pair bwd st=2 must use 384t 3-WG warp specialization");
                run_bwd6("Sm90a d128 RS dQ bwd", &mk6("rime_c6_h_d128_bwd", TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, (64, 128, 3), false, bshd_out_only), 64, 64, 2, true);
                let dq_spec = mk6("rime_c6_bw_d128_dq", TargetSm::Sm103a, AttentionDirection::BackwardDq, (128, 64, 2), false, AttentionSurface { separate_dq: true, ..bshd_out_only });
                let k_dq = emit_attention_ptx(&dq_spec).unwrap();
                let res_dq = run_ptx_grid_3d(
                    &k_dq.ptx_text, [2, b6 as u32, hq6 as u32], k_dq.threads_per_block, k_dq.smem_bytes,
                    &[
                        ("tmap_q", tma4(0, hq6, 128, box_c)), ("tmap_k", tma4(1, hkv6, 64, box_c)),
                        ("tmap_v", tma4(2, hkv6, 64, box_c)), ("tmap_do", tma4(3, hq6, 128, box_c)),
                        ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                        ("ptr_dq", ParamVal::Buf(7)),
                        ("seq_q", ParamVal::U32(s6 as u32)), ("seq_kv", ParamVal::U32(s6 as u32)), ("scale_log2e", ParamVal::F32(sc6_l2e)),
                    ],
                    vec![
                        bf16_bytes(&q6), bf16_bytes(&k6), bf16_bytes(&v6), bf16_bytes(&do6),
                        f32_bytes(&ref_lse6), vec![0u8; b6 * hq6 * s6 * 4], f32_bytes(&ref_d6), nan_bytes(b6 * s6 * hq6 * hd6),
                    ],
                );
                check_bshd("Sm103a d128 BackwardDq remap+batch", &read_f32s(&res_dq.buffers[7]), &ref_dq6, hq6, hd6, 3.5e-2);

                // Hopper asymmetric `Dqk = 192, Dv = 128` (`dk_overlap` + `emit_col_split_dq_overlap`) and
                // `Dqk = 128, Dv = 192` (`dv_overlap`, verifying non-zero tail columns `128..192`) against
                // exact FP64 truth across `dQ`, `dK`, and `dV`.
                for (dqk_m, dv_m, asym_tag) in [(192usize, 128usize, "192_128"), (128, 192, "128_192")] {
                    let (sm, hq_m, hkv_m) = (128usize, 2usize, 1usize);
                    let q_m = hash_bf16(401, sm * hq_m * dqk_m, 0.8);
                    let k_m = hash_bf16(409, sm * hkv_m * dqk_m, 0.8);
                    let v_m = hash_bf16(419, sm * hkv_m * dv_m, 0.8);
                    let do_m = hash_bf16(421, sm * hq_m * dv_m, 0.8);
                    let sc_m = 1.0f64 / (dqk_m as f64).sqrt();
                    let mut ref_lse_m = vec![0.0f32; hq_m * sm];
                    let mut ref_d_m = vec![0.0f32; hq_m * sm];
                    let mut ref_dq_m = vec![0.0f64; sm * hq_m * dqk_m];
                    let mut ref_dk_m = vec![0.0f64; sm * hkv_m * dqk_m];
                    let mut ref_dv_m = vec![0.0f64; sm * hkv_m * dv_m];
                    for hi in 0..hq_m {
                        for qi in 0..sm {
                            let qb = (qi * hq_m + hi) * dqk_m;
                            let dob = (qi * hq_m + hi) * dv_m;
                            let mut peak = f64::NEG_INFINITY;
                            let mut scs = Vec::with_capacity(qi + 1);
                            for ki in 0..=qi {
                                let kb = ki * dqk_m;
                                let dot: f64 = (0..dqk_m).map(|j| f64::from(q_m[qb + j]) * f64::from(k_m[kb + j])).sum();
                                let s = dot * sc_m;
                                peak = peak.max(s);
                                scs.push(s);
                            }
                            let exps: Vec<f64> = scs.iter().map(|&s| (s - peak).exp()).collect();
                            let denom: f64 = exps.iter().sum();
                            ref_lse_m[hi * sm + qi] = ((peak + denom.ln()) * log2e) as f32;
                            let mut o_row = vec![0.0f64; dv_m];
                            for (ki, &e) in exps.iter().enumerate() {
                                let p = e / denom;
                                for j in 0..dv_m {
                                    o_row[j] += p * f64::from(v_m[ki * dv_m + j]);
                                }
                            }
                            let along: f64 = (0..dv_m).map(|j| o_row[j] * f64::from(do_m[dob + j])).sum();
                            ref_d_m[hi * sm + qi] = along as f32;
                            for (ki, &e) in exps.iter().enumerate() {
                                let p = e / denom;
                                let dp: f64 = (0..dv_m).map(|j| f64::from(do_m[dob + j]) * f64::from(v_m[ki * dv_m + j])).sum();
                                let ds = if qi == 0 { 0.0 } else { p * (dp - along) * sc_m };
                                for j in 0..dqk_m {
                                    ref_dq_m[qb + j] += ds * f64::from(k_m[ki * dqk_m + j]);
                                    ref_dk_m[ki * dqk_m + j] += ds * f64::from(q_m[qb + j]);
                                }
                                for j in 0..dv_m {
                                    ref_dv_m[ki * dv_m + j] += p * f64::from(do_m[dob + j]);
                                }
                            }
                        }
                    }
                    let mla_spec = AttentionCodegenSpec {
                        symbol: format!("rime_c6_h_mla_{asym_tag}_bwd"), target_sm: TargetSm::Sm90a,
                        direction: AttentionDirection::BackwardDkvDq, dtype: MmaDType::Bf16,
                        block_q: 64, block_kv: 64, head_dim: dqk_m as u32, value_dim: dv_m as u32, stages: 2,
                        cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
                        mask: AttentionMask::Causal, softcap: false, gqa_ratio: hq_m as u32, swizzle: SwizzleMode::B128,
                        surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: hq_m as u32, ..AttentionSurface::default() },
                        kv_splits: 1, packed_heads: 1,
                    };
                    let k_mla = emit_attention_ptx(&mla_spec).expect("Hopper asymmetric bwd emit");
                    let tma_m = |buf: usize, heads: usize, cols: usize| ParamVal::Tma4d {
                        buf, batches: 1, rows: sm as u32, heads: heads as u32, cols: cols as u32,
                        box_rows: 64, box_cols: 64, elem_bytes: 2,
                    };
                    let uses_tmap_dq = dqk_m == 128;
                    let (dq_name, dq_param) = if uses_tmap_dq {
                        (
                            "tmap_dq",
                            ParamVal::Writable(Box::new(ParamVal::Tma4d {
                                buf: 7, batches: 1, rows: sm as u32, heads: hq_m as u32, cols: dqk_m as u32,
                                box_rows: 64, box_cols: 32, elem_bytes: 4,
                            })),
                        )
                    } else {
                        ("ptr_dq", ParamVal::Buf(7))
                    };
                    let res_mla = run_ptx_grid_3d(
                        &k_mla.ptx_text, [2, 1, 1], k_mla.threads_per_block, k_mla.smem_bytes,
                        &[
                            ("tmap_q", tma_m(0, hq_m, dqk_m)), ("tmap_k", tma_m(1, hkv_m, dqk_m)),
                            ("tmap_v", tma_m(2, hkv_m, dv_m)), ("tmap_do", tma_m(3, hq_m, dv_m)),
                            ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                            ("ptr_d_row", ParamVal::Buf(6)), (dq_name, dq_param),
                            ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                            ("seq_q", ParamVal::U32(sm as u32)), ("seq_kv", ParamVal::U32(sm as u32)),
                            ("scale_log2e", ParamVal::F32((sc_m * log2e) as f32)),
                        ],
                        vec![
                            bf16_bytes(&q_m), bf16_bytes(&k_m), bf16_bytes(&v_m), bf16_bytes(&do_m),
                            f32_bytes(&ref_lse_m), vec![0u8; hq_m * sm * 4], f32_bytes(&ref_d_m),
                            vec![0u8; sm * hq_m * dqk_m * 4], nan_bytes(sm * hkv_m * dqk_m), nan_bytes(sm * hkv_m * dv_m),
                        ],
                    );
                    let check_flat = |what: &str, got: &[f32], want: &[f64]| {
                        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                            assert!(g.is_finite() && (f64::from(g) - w).abs() < 3.5e-2 * w.abs().max(1.0), "{what}[{i}] got={g} want={w}");
                        }
                    };
                    let got_dv_m = read_f32s(&res_mla.buffers[9]);
                    check_flat(&format!("Sm90a MLA {asym_tag} dQ"), &read_f32s(&res_mla.buffers[7]), &ref_dq_m);
                    check_flat(&format!("Sm90a MLA {asym_tag} dK"), &read_f32s(&res_mla.buffers[8]), &ref_dk_m);
                    check_flat(&format!("Sm90a MLA {asym_tag} dV"), &got_dv_m, &ref_dv_m);
                    if dv_m == 192 {
                        let tail_energy: f32 = (0..sm).flat_map(|r| &got_dv_m[r * dv_m + 128..r * dv_m + 192]).map(|x| x.abs()).sum();
                        assert!(tail_energy > 1.0, "Sm90a Dv=192 tail columns [128..192) must be populated");
                    }
                }

                // Hopper 3-consumer-WG (`192x128 D=64`, 512t) Causal forward (`Sq=256` -> full + partial tail CTA),
                // Hopper `q_split` (`128x128`, 384t, both `D=64 B128` `BackwardDkvDq`/`BackwardDq` and `D=32 B64`),
                // and Ampere `sm_80` `64x64 D=256` (`256`t, 2 col-groups, `dq_slices=4`) Causal backward vs FP64.
                let causal_ref = |s: usize, hq: usize, hkv: usize, d: usize, seed: u32| {
                    let (q, k, v, do_t) = (
                        hash_bf16(seed, s * hq * d, 0.7), hash_bf16(seed + 7, s * hkv * d, 0.7),
                        hash_bf16(seed + 13, s * hkv * d, 0.7), hash_bf16(seed + 19, s * hq * d, 0.7),
                    );
                    let sc = 1.0f64 / (d as f64).sqrt();
                    let gqa = hq / hkv;
                    let (mut o, mut lse, mut drow) = (vec![0.0f64; s * hq * d], vec![0.0f32; hq * s], vec![0.0f32; hq * s]);
                    let (mut dq, mut dk, mut dv) = (vec![0.0f64; s * hq * d], vec![0.0f64; s * hkv * d], vec![0.0f64; s * hkv * d]);
                    for hi in 0..hq {
                        let kvh = hi / gqa;
                        for qi in 0..s {
                            let qb = (qi * hq + hi) * d;
                            let mut peak = f64::NEG_INFINITY;
                            let scs: Vec<f64> = (0..=qi).map(|ki| {
                                let kb = (ki * hkv + kvh) * d;
                                let v_s = (0..d).map(|j| f64::from(q[qb + j]) * f64::from(k[kb + j])).sum::<f64>() * sc;
                                peak = peak.max(v_s);
                                v_s
                            }).collect();
                            let exps: Vec<f64> = scs.iter().map(|&x| (x - peak).exp()).collect();
                            let den: f64 = exps.iter().sum();
                            lse[hi * s + qi] = ((peak + den.ln()) * log2e) as f32;
                            for (ki, &e) in exps.iter().enumerate() {
                                let (p, vb) = (e / den, (ki * hkv + kvh) * d);
                                for j in 0..d { o[qb + j] += p * f64::from(v[vb + j]); }
                            }
                            let along: f64 = (0..d).map(|j| o[qb + j] * f64::from(do_t[qb + j])).sum();
                            drow[hi * s + qi] = along as f32;
                            for (ki, &e) in exps.iter().enumerate() {
                                let (p, kb) = (e / den, (ki * hkv + kvh) * d);
                                let dp: f64 = (0..d).map(|j| f64::from(do_t[qb + j]) * f64::from(v[kb + j])).sum();
                                let ds = if qi == 0 { 0.0 } else { p * (dp - along) * sc };
                                for j in 0..d {
                                    dq[qb + j] += ds * f64::from(k[kb + j]);
                                    dk[kb + j] += ds * f64::from(q[qb + j]);
                                    dv[kb + j] += p * f64::from(do_t[qb + j]);
                                }
                            }
                        }
                    }
                    (q, k, v, do_t, sc, o, lse, drow, dq, dk, dv)
                };
                let check_tol = |tag: &str, got: &[f32], want: &[f64], tol: f64| {
                    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                        assert!(g.is_finite() && (f64::from(g) - w).abs() < tol * w.abs().max(1.0), "{tag}[{i}] got={g} want={w}");
                    }
                };
                // (a) Hopper 192x128 D=64 3-consumer-WG forward + 128x128 D=64 q_split BackwardDkvDq & BackwardDq.
                let (s_h, hq_h, hkv_h, d_h) = (256usize, 2usize, 1usize, 64usize);
                let (q_h, k_h, v_h, do_h, sc_h, ref_o_h, ref_lse_h, ref_d_h, ref_dq_h, ref_dk_h, ref_dv_h) =
                    causal_ref(s_h, hq_h, hkv_h, d_h, 501);
                let bshd_h = AttentionSurface { layout: AttentionLayout::Bshd, heads: hq_h as u32, ..AttentionSurface::default() };
                let tma_h = |buf: usize, heads: usize, br: u32, bc: u32, eb: u32| ParamVal::Tma4d {
                    buf, batches: 1, rows: s_h as u32, heads: heads as u32, cols: d_h as u32, box_rows: br, box_cols: bc, elem_bytes: eb,
                };
                let h192_spec = AttentionCodegenSpec {
                    symbol: "rime_c6_h_192x128_d64_fwd".into(), target_sm: TargetSm::Sm90a, direction: AttentionDirection::Forward,
                    dtype: MmaDType::Bf16, block_q: 192, block_kv: 128, head_dim: 64, value_dim: 64, stages: 3,
                    cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
                    mask: AttentionMask::Causal, softcap: false, gqa_ratio: 2, swizzle: SwizzleMode::B128,
                    surface: bshd_h, kv_splits: 1, packed_heads: 1,
                };
                let k_h192 = emit_attention_ptx(&h192_spec).expect("Hopper 192x128 fwd emit");
                assert_eq!(k_h192.threads_per_block, 512);
                let res_h192 = run_ptx_grid_3d(
                    &k_h192.ptx_text, [2, 1, hq_h as u32], 512, k_h192.smem_bytes,
                    &[
                        ("tmap_q", tma_h(0, hq_h, 192, 64, 2)), ("tmap_k", tma_h(1, hkv_h, 128, 64, 2)),
                        ("tmap_v", tma_h(2, hkv_h, 128, 64, 2)), ("ptr_o", ParamVal::Buf(3)),
                        ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                        ("seq_q", ParamVal::U32(s_h as u32)), ("seq_kv", ParamVal::U32(s_h as u32)),
                        ("scale_log2e", ParamVal::F32((sc_h * log2e) as f32)),
                    ],
                    vec![
                        bf16_bytes(&q_h), bf16_bytes(&k_h), bf16_bytes(&v_h),
                        nan_bytes(s_h * hq_h * d_h), nan_bytes(hq_h * s_h), nan_bytes(hq_h * s_h),
                    ],
                );
                check_tol("Sm90a 192x128 d64 fwd O", &read_f32s(&res_h192.buffers[3]), &ref_o_h, 2.5e-2);
                let lse_ref_f64: Vec<f64> = ref_lse_h.iter().map(|&x| f64::from(x)).collect();
                check_tol("Sm90a 192x128 d64 fwd LSE", &read_f32s(&res_h192.buffers[4]), &lse_ref_f64, 1.5e-2);

                let hq128_spec = AttentionCodegenSpec {
                    symbol: "rime_c6_h_128x128_d64_bwd".into(), direction: AttentionDirection::BackwardDkvDq,
                    block_q: 128, block_kv: 128, stages: 3, ..h192_spec.clone()
                };
                let k_hq128 = emit_attention_ptx(&hq128_spec).expect("Hopper 128x128 q_split bwd emit");
                assert_eq!((k_hq128.threads_per_block, k_hq128.smem_bytes), (384, 200_704));
                let res_hq128 = run_ptx_grid_3d(
                    &k_hq128.ptx_text, [2, 1, 1], 384, k_hq128.smem_bytes,
                    &[
                        ("tmap_q", tma_h(0, hq_h, 128, 64, 2)), ("tmap_k", tma_h(1, hkv_h, 64, 64, 2)),
                        ("tmap_v", tma_h(2, hkv_h, 64, 64, 2)), ("tmap_do", tma_h(3, hq_h, 128, 64, 2)),
                        ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                        ("tmap_dq", ParamVal::Writable(Box::new(tma_h(7, hq_h, 128, 32, 4)))),
                        ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                        ("seq_q", ParamVal::U32(s_h as u32)), ("seq_kv", ParamVal::U32(s_h as u32)),
                        ("scale_log2e", ParamVal::F32((sc_h * log2e) as f32)),
                    ],
                    vec![
                        bf16_bytes(&q_h), bf16_bytes(&k_h), bf16_bytes(&v_h), bf16_bytes(&do_h),
                        f32_bytes(&ref_lse_h), vec![0u8; hq_h * s_h * 4], f32_bytes(&ref_d_h),
                        vec![0u8; s_h * hq_h * d_h * 4], nan_bytes(s_h * hkv_h * d_h), nan_bytes(s_h * hkv_h * d_h),
                    ],
                );
                check_tol("Sm90a 128x128 d64 q_split dQ", &read_f32s(&res_hq128.buffers[7]), &ref_dq_h, 3.5e-2);
                check_tol("Sm90a 128x128 d64 q_split dK", &read_f32s(&res_hq128.buffers[8]), &ref_dk_h, 3.5e-2);
                check_tol("Sm90a 128x128 d64 q_split dV", &read_f32s(&res_hq128.buffers[9]), &ref_dv_h, 3.5e-2);

                let hq128_dq_spec = AttentionCodegenSpec {
                    symbol: "rime_c6_h_128x128_d64_dq".into(), direction: AttentionDirection::BackwardDq,
                    stages: 2, surface: AttentionSurface { separate_dq: true, ..bshd_h }, ..hq128_spec.clone()
                };
                let k_hq128_dq = emit_attention_ptx(&hq128_dq_spec).expect("Hopper 128x128 q_split BackwardDq emit");
                assert_eq!(k_hq128_dq.threads_per_block, 384);
                let res_hq128_dq = run_ptx_grid_3d(
                    &k_hq128_dq.ptx_text, [2, 1, hq_h as u32], 384, k_hq128_dq.smem_bytes,
                    &[
                        ("tmap_q", tma_h(0, hq_h, 128, 64, 2)), ("tmap_k", tma_h(1, hkv_h, 128, 64, 2)),
                        ("tmap_v", tma_h(2, hkv_h, 128, 64, 2)), ("tmap_do", tma_h(3, hq_h, 128, 64, 2)),
                        ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                        ("ptr_dq", ParamVal::Buf(7)),
                        ("seq_q", ParamVal::U32(s_h as u32)), ("seq_kv", ParamVal::U32(s_h as u32)),
                        ("scale_log2e", ParamVal::F32((sc_h * log2e) as f32)),
                    ],
                    vec![
                        bf16_bytes(&q_h), bf16_bytes(&k_h), bf16_bytes(&v_h), bf16_bytes(&do_h),
                        f32_bytes(&ref_lse_h), vec![0u8; hq_h * s_h * 4], f32_bytes(&ref_d_h), nan_bytes(s_h * hq_h * d_h),
                    ],
                );
                check_tol("Sm90a 128x128 d64 q_split BackwardDq", &read_f32s(&res_hq128_dq.buffers[7]), &ref_dq_h, 3.5e-2);

                // (b) Hopper 128x128 D=32 B64 multi-atom `q_split` backward (4 B64 atoms across K=128).
                let (s32, d32) = (128usize, 32usize);
                let (q32, k32, v32, do32, sc32, _, lse32, dr32, r_dq32, r_dk32, r_dv32) = causal_ref(s32, 1, 1, d32, 557);
                let hq32_spec = AttentionCodegenSpec {
                    symbol: "rime_c6_h_128x128_d32_b64".into(), head_dim: 32, value_dim: 32, stages: 2, gqa_ratio: 1,
                    swizzle: SwizzleMode::B64, surface: AttentionSurface::default(), ..hq128_spec.clone()
                };
                let k_hq32 = emit_attention_ptx(&hq32_spec).expect("Hopper 128x128 d32 B64 emit");
                let tma32 = |buf: usize, eb: u32| ParamVal::Tma3d {
                    buf, batches: 1, rows: s32 as u32, cols: 32, box_rows: 128, box_cols: 32, elem_bytes: eb,
                };
                let res_hq32 = run_ptx_grid_3d(
                    &k_hq32.ptx_text, [1, 1, 1], 384, k_hq32.smem_bytes,
                    &[
                        ("tmap_q", tma32(0, 2)), ("tmap_k", tma32(1, 2)), ("tmap_v", tma32(2, 2)), ("tmap_do", tma32(3, 2)),
                        ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                        ("tmap_dq", ParamVal::Writable(Box::new(tma32(7, 4)))),
                        ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                        ("seq_q", ParamVal::U32(s32 as u32)), ("seq_kv", ParamVal::U32(s32 as u32)),
                        ("scale_log2e", ParamVal::F32((sc32 * log2e) as f32)),
                    ],
                    vec![
                        bf16_bytes(&q32), bf16_bytes(&k32), bf16_bytes(&v32), bf16_bytes(&do32),
                        f32_bytes(&lse32), vec![0u8; s32 * 4], f32_bytes(&dr32),
                        vec![0u8; s32 * d32 * 4], nan_bytes(s32 * d32), nan_bytes(s32 * d32),
                    ],
                );
                check_tol("Sm90a 128x128 d32 B64 dQ", &read_f32s(&res_hq32.buffers[7]), &r_dq32, 3.5e-2);
                check_tol("Sm90a 128x128 d32 B64 dK", &read_f32s(&res_hq32.buffers[8]), &r_dk32, 3.5e-2);
                check_tol("Sm90a 128x128 d32 B64 dV", &read_f32s(&res_hq32.buffers[9]), &r_dv32, 3.5e-2);

                // (b2) Hopper `128x128 D=64` split-grad accurate output delta (`256`t, 2 WGs) + one-key backward:
                //      non-BF16 FP32 `dO` (non-zero low half `dO_lo`) with `O[r] == V[0]` bitwise must yield bitwise
                //      `D[r] == dP[r, 0]` (`dS == 0` -> exact `dQ == 0`, `dK == 0`) across all 128 rows, plus Ampere
                //      `sm_80` `128x128` accurate delta at `256` threads (`WarpGrid::of(128, 256).cols == 1`).
                {
                    let (sq1, d1) = (128usize, 64usize);
                    let mut q1 = vec![0.0f32; sq1 * d1];
                    let mut k1 = vec![0.0f32; d1];
                    k1[0] = 1.0;
                    let v1 = hash_bf16(701, d1, 1.0);
                    let mut o1 = vec![0.0f32; sq1 * d1];
                    let mut do1 = vec![0.0f32; sq1 * d1];
                    let mut lse1 = vec![0.0f32; sq1];
                    let mut ref_d1 = vec![0.0f64; sq1];
                    let mut ref_dv1 = vec![0.0f64; d1];
                    let sc1 = 1.0f32;
                    for r in 0..sq1 {
                        q1[r * d1] = rbf16(((r % 17) as f32 - 8.0) * 0.125);
                        lse1[r] = q1[r * d1] * sc1;
                        for c in 0..d1 {
                            let vc = v1[c];
                            o1[r * d1 + c] = vc;
                            // Deterministic FP32 with non-zero low half (`hi + lo`) to exercise fused split_a_delta.
                            let raw = (((r * 37 + c * 13 + 7) % 1009) as f32 - 504.0) * 1.137e-3;
                            do1[r * d1 + c] = raw;
                            ref_d1[r] += f64::from(raw) * f64::from(vc);
                            ref_dv1[c] += f64::from(raw);
                        }
                    }
                    let delta_surf = AttentionSurface {
                        delta: true, delta_products: false, dq_only: true,
                        split_grads: true, accurate: true, narrow_output: true,
                        ..AttentionSurface::default()
                    };
                    let delta_h_spec = AttentionCodegenSpec {
                        symbol: "rime_c6_h_delta_acc_sg_128_d64".into(), target_sm: TargetSm::Sm90a,
                        direction: AttentionDirection::BackwardDkvDq, dtype: MmaDType::Bf16,
                        block_q: 128, block_kv: 128, head_dim: 64, value_dim: 64, stages: 1,
                        mask: AttentionMask::Full, gqa_ratio: 1, swizzle: SwizzleMode::B128,
                        surface: delta_surf, ..hq128_spec.clone()
                    };
                    let run_delta1 = |spec: &AttentionCodegenSpec, tag: &str| {
                        let k = emit_attention_ptx(spec).unwrap_or_else(|e| panic!("{tag} emit: {e}"));
                        assert_eq!(k.threads_per_block, 256, "{tag} must launch 256 threads for block_q=128");
                        let res = run_ptx_grid_3d(
                            &k.ptx_text, [1, 1, 1], 256, k.smem_bytes,
                            &[
                                ("ptr_q", ParamVal::Buf(0)), ("ptr_k", ParamVal::Buf(1)), ("ptr_v", ParamVal::Buf(2)),
                                ("ptr_do", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                                ("ptr_d_row", ParamVal::Buf(6)), ("ptr_dq", ParamVal::Buf(7)),
                                ("seq_q", ParamVal::U32(sq1 as u32)), ("seq_kv", ParamVal::U32(1)), ("scale_log2e", ParamVal::F32(sc1)),
                            ],
                            vec![
                                bf16_bytes(&q1), bf16_bytes(&k1), bf16_bytes(&v1), f32_bytes(&do1),
                                f32_bytes(&lse1), vec![0u8; sq1 * 4], bf16_bytes(&o1), vec![0u8; sq1 * 4],
                            ],
                        );
                        let d_out = read_f32s(&res.buffers[7]);
                        check_tol(tag, &d_out, &ref_d1, 1e-4);
                        d_out
                    };
                    let d_out = run_delta1(&delta_h_spec, "Sm90a 128x128 accurate split_grads delta D");

                    let bwd1_spec = AttentionCodegenSpec {
                        symbol: "rime_c6_h_128x128_sg_onekey".into(), stages: 2,
                        surface: AttentionSurface { split_grads: true, ..AttentionSurface::default() },
                        ..delta_h_spec.clone()
                    };
                    let k_b1 = emit_attention_ptx(&bwd1_spec).expect("Hopper 128x128 split_grads one-key bwd emit");
                    let tma1 = |buf: usize, rows: u32, box_cols: u32, eb: u32| ParamVal::Tma3d {
                        buf, batches: 1, rows, cols: 64, box_rows: 128, box_cols, elem_bytes: eb,
                    };
                    let res_b1 = run_ptx_grid_3d(
                        &k_b1.ptx_text, [1, 1, 1], 384, k_b1.smem_bytes,
                        &[
                            ("tmap_q", tma1(0, sq1 as u32, 64, 2)), ("tmap_k", tma1(1, 1, 64, 2)),
                            ("tmap_v", tma1(2, 1, 64, 2)), ("tmap_do", tma1(3, sq1 as u32, 32, 4)),
                            ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                            ("tmap_dq", ParamVal::Writable(Box::new(tma1(7, sq1 as u32, 32, 4)))),
                            ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                            ("seq_q", ParamVal::U32(sq1 as u32)), ("seq_kv", ParamVal::U32(1)), ("scale_log2e", ParamVal::F32(sc1)),
                        ],
                        vec![
                            bf16_bytes(&q1), bf16_bytes(&k1), bf16_bytes(&v1), f32_bytes(&do1),
                            f32_bytes(&lse1), vec![0u8; sq1 * 4], f32_bytes(&d_out),
                            vec![0u8; sq1 * d1 * 4], nan_bytes(d1), nan_bytes(d1),
                        ],
                    );
                    let dq1 = read_f32s(&res_b1.buffers[7]);
                    let dk1 = read_f32s(&res_b1.buffers[8]);
                    let dv1 = read_f32s(&res_b1.buffers[9]);
                    assert!(dq1.iter().all(|&x| x == 0.0), "Sm90a 128x128 split_grads one-key dQ must be bitwise 0 (D == dP)");
                    assert!(dk1.iter().all(|&x| x == 0.0), "Sm90a 128x128 split_grads one-key dK must be bitwise 0 (D == dP)");
                    check_tol("Sm90a 128x128 split_grads one-key dV", &dv1, &ref_dv1, 1e-3);

                    let delta_a_spec = AttentionCodegenSpec {
                        symbol: "rime_c6_a80_delta_acc_sg_128_d64".into(), target_sm: TargetSm::Sm80,
                        swizzle: SwizzleMode::None, ..delta_h_spec
                    };
                    run_delta1(&delta_a_spec, "Sm80 128x128 accurate split_grads delta D");
                }

                // (c) Ampere `sm_80` 64x64 `D=256` & `D=224` (`256`t, 2 col-groups, derived `<=32`-col chunked `dQ`
                //     slices including `112 = 32+32+32+16` remainder) Causal backward vs FP64.
                let (sa, hqa, hkva) = (128usize, 2usize, 1usize);
                for (da, seed_a) in [(256usize, 601u32), (224, 631)] {
                    let (qa, ka, va, doa, sca, _, lsea, dra, r_dqa, r_dka, r_dva) = causal_ref(sa, hqa, hkva, da, seed_a);
                    let a_spec = AttentionCodegenSpec {
                        symbol: format!("rime_c6_a100_64x64_d{da}_bwd"), target_sm: TargetSm::Sm80,
                        direction: AttentionDirection::BackwardDkvDq, block_q: 64, block_kv: 64,
                        head_dim: da as u32, value_dim: da as u32, stages: 1, gqa_ratio: 2,
                        swizzle: SwizzleMode::None, surface: bshd_h, ..hq128_spec.clone()
                    };
                    let k_a = emit_attention_ptx(&a_spec).expect("Sm80 64x64 wide bwd emit");
                    assert_eq!(k_a.threads_per_block, 256);
                    let res_a = run_ptx_grid_3d(
                        &k_a.ptx_text, [2, 1, 1], 256, k_a.smem_bytes,
                        &[
                            ("ptr_q", ParamVal::Buf(0)), ("ptr_k", ParamVal::Buf(1)), ("ptr_v", ParamVal::Buf(2)), ("ptr_do", ParamVal::Buf(3)),
                            ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                            ("ptr_dq", ParamVal::Buf(7)), ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                            ("seq_q", ParamVal::U32(sa as u32)), ("seq_kv", ParamVal::U32(sa as u32)),
                            ("scale_log2e", ParamVal::F32((sca * log2e) as f32)),
                        ],
                        vec![
                            bf16_bytes(&qa), bf16_bytes(&ka), bf16_bytes(&va), bf16_bytes(&doa),
                            f32_bytes(&lsea), vec![0u8; hqa * sa * 4], f32_bytes(&dra),
                            vec![0u8; sa * hqa * da * 4], nan_bytes(sa * hkva * da), nan_bytes(sa * hkva * da),
                        ],
                    );
                    check_tol(&format!("Sm80 64x64 d{da} dQ"), &read_f32s(&res_a.buffers[7]), &r_dqa, 4.5e-2);
                    check_tol(&format!("Sm80 64x64 d{da} dK"), &read_f32s(&res_a.buffers[8]), &r_dka, 4.5e-2);
                    check_tol(&format!("Sm80 64x64 d{da} dV"), &read_f32s(&res_a.buffers[9]), &r_dva, 4.5e-2);
                }
            }
        }

        // Case 7: the output's rescale in tensor memory past a >2^8 logit jump, beside rows whose `alpha` stays 1,
        // across one softmax warpgroup, two of them with a `3K+2V` ring, a pair of CTAs (2 tiles, and 4 whose
        // phases wrap), and a `Q512xKV128` pair, plus `Tcgen05KeysFirst` `softcap=true` + empty causal KV.
        {
            let surf7 = AttentionSurface { layout: AttentionLayout::Bshd, heads: 1, ..AttentionSurface::default() };
            let mk_c7 = |symbol: String, direction, (bq, bkv, hd, st): (u32, u32, u32, u32), pair, mask, softcap, surface| {
                AttentionCodegenSpec {
                    symbol, target_sm: TargetSm::Sm103a, direction, dtype: MmaDType::Bf16,
                    block_q: bq, block_kv: bkv, head_dim: hd, value_dim: hd, stages: st,
                    cluster_ctas: if pair { 2 } else { 1 }, allow_nonportable_cluster: false, uses_cta_group_2: pair,
                    uses_pdl: false, mask, softcap, gqa_ratio: 1, swizzle: SwizzleMode::B128,
                    surface, kv_splits: 1, packed_heads: 1,
                }
            };
            let full_fwd_ref = |sq: usize, skv: usize, hd: usize, (s0, s1, s2): (u32, u32, u32), jump_step: usize| {
                let sc = 1.0f64 / (hd as f64).sqrt();
                let mut q = hash_bf16(s0, sq * hd, 0.9);
                let mut k = hash_bf16(s1, skv * hd, 0.9);
                let v = hash_bf16(s2, skv * hd, 1.0);
                // Force >2^8 rescale on alternating row bands at `k >= 128` while keeping the other bands at `alpha == 1.0`.
                for qi in 0..sq {
                    if (qi / jump_step).is_multiple_of(2) {
                        for j in 0..8 {
                            q[qi * hd + j] = rbf16(4.0);
                        }
                    }
                }
                for ki in 128..skv {
                    for j in 0..8 {
                        k[ki * hd + j] = rbf16(4.0);
                    }
                }
                let mut ref_o = vec![0.0f64; sq * hd];
                let mut ref_lse = vec![0.0f64; sq];
                for qi in 0..sq {
                    let mut m = f64::NEG_INFINITY;
                    let mut scs = vec![0.0f64; skv];
                    for ki in 0..skv {
                        let dot: f64 = (0..hd).map(|j| f64::from(q[qi * hd + j]) * f64::from(k[ki * hd + j])).sum();
                        scs[ki] = dot * sc;
                        m = m.max(scs[ki]);
                    }
                    let mut sum = 0.0f64;
                    for ki in 0..skv {
                        let p = (scs[ki] - m).exp();
                        sum += p;
                        for j in 0..hd {
                            ref_o[qi * hd + j] += p * f64::from(v[ki * hd + j]);
                        }
                    }
                    ref_lse[qi] = (m + sum.ln()) * log2e;
                    for j in 0..hd {
                        ref_o[qi * hd + j] /= sum;
                    }
                }
                (q, k, v, (sc * log2e) as f32, ref_o, ref_lse)
            };
            struct C7Ref<'a> {
                q: &'a [f32],
                k: &'a [f32],
                v: &'a [f32],
                sc_l2e: f32,
                ref_o: &'a [f64],
                ref_lse: &'a [f64],
            }
            let run_c7_fwd = |tag: &str,
                              (sq, skv, hd): (usize, usize, usize),
                              (bq, bkv, st): (u32, u32, u32),
                              pair: bool,
                              (q_br, k_br, v_br, v_bc, gx): (u32, u32, u32, u32, u32),
                              c7: C7Ref<'_>| {
                let C7Ref { q, k, v, sc_l2e, ref_o, ref_lse } = c7;
                let sp = mk_c7(format!("rime_c7_{tag}"), AttentionDirection::Forward, (bq, bkv, hd as u32, st), pair, AttentionMask::Full, false, surf7);
                let kern = emit_attention_ptx(&sp).unwrap_or_else(|e| panic!("{tag} emit: {e}"));
                let res = run_ptx_grid_3d(
                    &kern.ptx_text,
                    [gx, 1, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &[
                        ("tmap_q", ParamVal::Tma4d { buf: 0, batches: 1, rows: sq as u32, heads: 1, cols: hd as u32, box_rows: q_br, box_cols: 64, elem_bytes: 2 }),
                        ("tmap_k", ParamVal::Tma4d { buf: 1, batches: 1, rows: skv as u32, heads: 1, cols: hd as u32, box_rows: k_br, box_cols: 64, elem_bytes: 2 }),
                        ("tmap_v", ParamVal::Tma4d { buf: 2, batches: 1, rows: skv as u32, heads: 1, cols: hd as u32, box_rows: v_br, box_cols: v_bc, elem_bytes: 2 }),
                        ("ptr_o", ParamVal::Buf(3)),
                        ("ptr_lse", ParamVal::Buf(4)),
                        ("ptr_lse_tail", ParamVal::Buf(5)),
                        ("seq_q", ParamVal::U32(sq as u32)),
                        ("seq_kv", ParamVal::U32(skv as u32)),
                        ("scale_log2e", ParamVal::F32(sc_l2e)),
                    ],
                    vec![
                        bf16_bytes(q), bf16_bytes(k), bf16_bytes(v),
                        nan_bytes(sq * hd), nan_bytes(sq), nan_bytes(sq),
                    ],
                );
                let got_o = read_f32s(&res.buffers[3]);
                let got_lse = read_f32s(&res.buffers[4]);
                for i in 0..sq * hd {
                    assert!(
                        got_o[i].is_finite() && (f64::from(got_o[i]) - ref_o[i]).abs() < 2.5e-2 * ref_o[i].abs().max(1.0),
                        "{tag} O[{i}] got={} ref={}",
                        got_o[i], ref_o[i],
                    );
                }
                for qi in 0..sq {
                    assert!(
                        got_lse[qi].is_finite() && (f64::from(got_lse[qi]) - ref_lse[qi]).abs() < 2e-2 * ref_lse[qi].abs().max(1.0),
                        "{tag} LSE[{qi}] got={} ref={}",
                        got_lse[qi], ref_lse[qi],
                    );
                }
            };
            let (q7, k7, v7, sc7_l2e, ref_o7, ref_lse7) = full_fwd_ref(256, 256, 128, (301, 307, 311), 64);
            for (tag, tiles, pair, boxes) in [
                ("rescale_1wg_128x128", (128u32, 128u32, 2u32), false, (128u32, 128u32, 128u32, 64u32, 2u32)),
                ("rescale_2wg_256x128_3k2v", (256, 128, 2), false, (256, 128, 128, 64, 1)),
                ("rescale_pair_256x128", (256, 128, 2), true, (128, 64, 128, 64, 2)),
                ("rescale_pair_256x64_4tile", (256, 64, 3), true, (128, 32, 64, 64, 2)),
            ] {
                run_c7_fwd(tag, (256, 256, 128), tiles, pair, boxes, C7Ref { q: &q7, k: &k7, v: &v7, sc_l2e: sc7_l2e, ref_o: &ref_o7, ref_lse: &ref_lse7 });
            }
            // Blackwell `Q512xKV128` 2-CTA pair forward: `local_q = 256`, whose two alternating softmax warpgroups
            // and the loader's make `384` threads a CTA.
            let sp512_128 = mk_c7(
                "rime_c7_pair_512x128_d128".into(),
                AttentionDirection::Forward,
                (512, 128, 128, 3),
                true,
                AttentionMask::Causal,
                false,
                surf7,
            );
            let k128 = emit_attention_ptx(&sp512_128).expect("pair 512x128 D=128 emit");
            assert_eq!((k128.threads_per_block, k128.tmem_columns), (384, 512));
            // Wide narrow-swizzle (`D=80, B32` -> 5 TMA atoms) gathered-KV (`page_size == 1`) forward still
            // loads Q via rolled TMA atoms and must declare `%p_tma_a`/`%r_tma_a_*` across TMA families.
            for (tag, sm, bq, bkv) in [
                ("bw_d80_b32_pg1", TargetSm::Sm100a, 64u32, 64u32),
                ("hp_d80_b32_pg1", TargetSm::Sm90a, 64, 64),
            ] {
                let gspec = AttentionCodegenSpec {
                    target_sm: sm,
                    swizzle: SwizzleMode::B32,
                    ..mk_c7(
                        format!("rime_c7_{tag}"),
                        AttentionDirection::Forward,
                        (bq, bkv, 80, 2),
                        false,
                        AttentionMask::Full,
                        false,
                        AttentionSurface {
                            layout: AttentionLayout::Bshd,
                            heads: 4,
                            cache: Some(KeyCache {
                                pages: Some(Pages { size: 1, head_major: true }),
                                sources: false,
                                partials: false,
                                codes: None,
                            }),
                            ..AttentionSurface::default()
                        },
                    )
                };
                let g_em = emit_attention_ptx(&gspec).unwrap_or_else(|e| panic!("{tag} emit: {e}"));
                let q_tmas = g_em.module.kernels[0]
                    .body
                    .stmts()
                    .unwrap()
                    .iter()
                    .filter(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: crate::codegen::inst::PtxInst::TmaLoad { .. }, .. }))
                    .count();
                assert_eq!(q_tmas, 1, "{tag} 5-atom B32 Q TMA must roll into a single TMA load instruction");
            }
            // Verify L2-bounded balanced KV-head banding in `emit_causal_tile_outer_remap_banded` is an
            // exact bijection across 1-band, balanced 2-band, uneven 3-band (`[4, 4, 2]`), paired clusters
            // (`group_x = 2`), packed groups (`inner_x = 2`), and wave-floored backward (`16` copies, `32`
            // tiles, floor `148` -> `[6, 5, 5]`, every band `>= 148` CTAs).
            for (tag, grid, gx, ix, seq_kv, band, want_part) in [
                ("1band_unpacked", [3u32, 2u32, 4u32], 1u32, 1u32, 4096u32, (64_512u32, 2u32, 0u32), CausalBandPartition::uniform(8)),
                ("2band_pair", [6, 2, 4], 2, 1, 8192, (24_576, 2, 0), CausalBandPartition::uniform(4)),
                ("3band_uneven", [4, 2, 5], 1, 1, 8192, (16_384, 2, 0), CausalBandPartition { hi_bands: 2, hi_copies: 4, lo_copies: 2 }),
                ("2band_packed", [6, 2, 3], 1, 2, 8192, (24_576, 2, 0), CausalBandPartition::uniform(6)),
                ("wave_floor_16x32", [32, 16, 1], 1, 1, 4096, (20_480, 1, 148), CausalBandPartition { hi_bands: 1, hi_copies: 6, lo_copies: 5 }),
            ] {
                let mut rbody = vec![
                    "ld.param.u64 %rd_out, [ptr_out];".into(),
                    "cvta.to.global.u64 %rd_out, %rd_out;".into(),
                    "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
                ];
                surface::emit_causal_tile_outer_remap_banded(&mut rbody, gx, ix, true, "%r_bid_q", Some(("%r_seq_kv", band.0, band.1, band.2)));
                rbody.extend([
                    "mov.u32 %r_t0, %ctaid.z;".into(),
                    "mov.u32 %r_t1, %nctaid.y;".into(),
                    "mov.u32 %r_cg_t0, %ctaid.y;".into(),
                    "mad.lo.u32 %r_t0, %r_t0, %r_t1, %r_cg_t0;".into(),
                    "mov.u32 %r_t1, %nctaid.x;".into(),
                    "mov.u32 %r_cg_t0, %ctaid.x;".into(),
                    "mad.lo.u32 %r_t0, %r_t0, %r_t1, %r_cg_t0;".into(),
                    "mul.lo.u32 %r_t0, %r_t0, 12;".into(),
                    "cvt.u64.u32 %rd_off, %r_t0;".into(),
                    "add.u64 %rd_out, %rd_out, %rd_off;".into(),
                    "st.global.u32 [%rd_out], %r_bid_q;".into(),
                    "st.global.u32 [%rd_out + 4], %r_cg_y;".into(),
                    "st.global.u32 [%rd_out + 8], %r_cg_z;".into(),
                    "ret;".into(),
                ]);
                let mut rregs = vec![
                    PtxRegDecl::named(PtxType::U64, &["%rd_out", "%rd_off"]),
                    PtxRegDecl::named(PtxType::U32, &["%r_seq_kv", "%r_bid_q", "%r_t0", "%r_t1"]),
                ];
                rregs.extend(surface::causal_grid_remap_registers(true));
                let rmod = crate::codegen::ir::PtxModule {
                    ptx_version: (8, 5),
                    target_sm: TargetSm::Sm100a,
                    kernels: vec![PtxKernel {
                        name: format!("rime_c7_remap_{tag}"),
                        params: vec![
                            PtxParam { name: "ptr_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                            PtxParam { name: "seq_kv".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                        ],
                        directives: KernelDirectives { reqntid: Some([1, 1, 1]), ..KernelDirectives::default() },
                        extern_shared_sym: None,
                        reg_decls: rregs,
                        body: rbody.into(),
                    }],
                    mma_throughput: false,
                };
                let n_ctas = (grid[0] * grid[1] * grid[2]) as usize;
                let res = run_ptx_grid_3d(
                    &rmod.emit_text().unwrap(),
                    grid,
                    1,
                    0,
                    &[("ptr_out", ParamVal::Buf(0)), ("seq_kv", ParamVal::U32(seq_kv))],
                    vec![vec![0u8; n_ctas * 12]],
                );
                let raw = &res.buffers[0];
                let mut seen = std::collections::BTreeSet::new();
                let total_copies = u64::from(grid[1] * grid[2] * ix);
                let total_q = (grid[0] / gx) / ix;
                assert_eq!(surface::balanced_l2_band_partition(Some(band), seq_kv, u64::from(total_q), total_copies), want_part, "{tag}");
                let hi_w = want_part.hi_copies as u32;
                let lo_w = want_part.lo_copies as u32;
                let hi_cnt = want_part.hi_bands as u32;
                let split_copies = hi_cnt * hi_w;
                let split_lin = split_copies * total_q;
                for cta in 0..n_ctas {
                    let qx = u32::from_le_bytes(raw[cta * 12..cta * 12 + 4].try_into().unwrap());
                    let ry = u32::from_le_bytes(raw[cta * 12 + 4..cta * 12 + 8].try_into().unwrap());
                    let rz = u32::from_le_bytes(raw[cta * 12 + 8..cta * 12 + 12].try_into().unwrap());
                    assert!(qx < grid[0] / gx && ry < grid[1] && rz < grid[2], "{tag} cta={cta} OOB ({qx},{ry},{rz})");
                    let lin = cta as u32 / gx;
                    let (want_band, copy_lo, copy_hi) = if lin < split_lin {
                        let b = lin / (hi_w * total_q);
                        (b, b * hi_w, (b + 1) * hi_w)
                    } else {
                        let b2 = (lin - split_lin) / (lo_w * total_q);
                        let lo = split_copies + b2 * lo_w;
                        (hi_cnt + b2, lo, (lo + lo_w).min(total_copies as u32))
                    };
                    let copy_id = (ry * grid[2] + rz) * ix + (qx % ix);
                    assert!(
                        copy_id >= copy_lo && copy_id < copy_hi,
                        "{tag} cta={cta} copy={copy_id} must stay in band {want_band} [{copy_lo}..{copy_hi})"
                    );
                    if band.2 > 0 {
                        assert!((copy_hi - copy_lo) * total_q >= band.2, "{tag} band {want_band} violates wave floor {}", band.2);
                    }
                    if gx == 2 {
                        let peer = cta ^ 1;
                        let pqx = u32::from_le_bytes(raw[peer * 12..peer * 12 + 4].try_into().unwrap());
                        let pry = u32::from_le_bytes(raw[peer * 12 + 4..peer * 12 + 8].try_into().unwrap());
                        let prz = u32::from_le_bytes(raw[peer * 12 + 8..peer * 12 + 12].try_into().unwrap());
                        assert_eq!((qx, ry, rz), (pqx, pry, prz), "{tag} paired CTAs must match");
                    }
                    seen.insert((qx, ry, rz));
                    if cta == 0 {
                        assert_eq!((qx, ry, rz), ((total_q - 1) * ix, 0, 0), "{tag} cta=0 must start longest-first");
                    }
                }
                assert_eq!(seen.len(), n_ctas / gx as usize, "{tag} banded remap must be an exact bijection");
            }
            let (q5, k5, v5, sc5_l2e, ref_o5, ref_lse5) = full_fwd_ref(512, 256, 64, (331, 337, 347), 128);
            run_c7_fwd(
                "pair_512x128_d64",
                (512, 256, 64),
                (512, 128, 3),
                true,
                (256, 64, 128, 32, 2),
                C7Ref { q: &q5, k: &k5, v: &v5, sc_l2e: sc5_l2e, ref_o: &ref_o5, ref_lse: &ref_lse5 },
            );

            let causal_bwd_ref = |sq: usize, skv: usize, hd: usize, cap: Option<f64>, q: &[f32], k: &[f32], v: &[f32], d_o: &[f32]| {
                let sc = 1.0f64 / (hd as f64).sqrt();
                let (mut lse, mut d_row) = (vec![0.0f32; sq], vec![0.0f32; sq]);
                let (mut dq, mut dk, mut dv) = (vec![0.0f64; sq * hd], vec![0.0f64; skv * hd], vec![0.0f64; skv * hd]);
                for qi in 0..sq {
                    let lim = (qi + 1).min(skv);
                    let (mut m, mut cs, mut dcap) = (f64::NEG_INFINITY, vec![0.0f64; lim], vec![1.0f64; lim]);
                    for ki in 0..lim {
                        let dot: f64 = (0..hd).map(|j| f64::from(q[qi * hd + j]) * f64::from(k[ki * hd + j])).sum();
                        cs[ki] = match cap {
                            Some(c) => {
                                let z = (dot * sc / c).tanh();
                                dcap[ki] = 1.0 - z * z;
                                c * z
                            }
                            None => dot * sc,
                        };
                        m = m.max(cs[ki]);
                    }
                    let (mut sum, mut o_row) = (0.0f64, vec![0.0f64; hd]);
                    for ki in 0..lim {
                        let p = (cs[ki] - m).exp();
                        sum += p;
                        for j in 0..hd {
                            o_row[j] += p * f64::from(v[ki * hd + j]);
                        }
                    }
                    lse[qi] = ((m + sum.ln()) * log2e) as f32;
                    let d_val: f64 = (0..hd).map(|j| (o_row[j] / sum) * f64::from(d_o[qi * hd + j])).sum();
                    d_row[qi] = d_val as f32;
                    for ki in 0..lim {
                        let p = (cs[ki] - m).exp() / sum;
                        let dp: f64 = (0..hd).map(|j| f64::from(d_o[qi * hd + j]) * f64::from(v[ki * hd + j])).sum();
                        let ds = if qi == 0 { 0.0 } else { p * (dp - d_val) * dcap[ki] * sc };
                        for j in 0..hd {
                            dq[qi * hd + j] += ds * f64::from(k[ki * hd + j]);
                            dk[ki * hd + j] += ds * f64::from(q[qi * hd + j]);
                            dv[ki * hd + j] += p * f64::from(d_o[qi * hd + j]);
                        }
                    }
                }
                (sc, lse, d_row, dq, dk, dv)
            };

            let split_lse_tail = |lse: &[f32]| -> (Vec<f32>, Vec<f32>) {
                let mut hi = Vec::with_capacity(lse.len());
                let mut tail = Vec::with_capacity(lse.len());
                for (qi, &v) in lse.iter().enumerate() {
                    let t = 0.25f32 + 0.02 * (qi % 5) as f32;
                    hi.push(v - t);
                    tail.push(t);
                }
                (hi, tail)
            };

            // 1-CTA `128Q × 128K` `D=64` `softcap=true` + empty causal KV tile + nonzero `lse_tail`.
            let (sq_e, skv_e, hd_e, cap_e) = (64usize, 256usize, 64usize, 20.0f64);
            let q_e = hash_bf16(401, sq_e * hd_e, 1.4);
            let k_e = hash_bf16(409, skv_e * hd_e, 1.4);
            let v_e = hash_bf16(419, skv_e * hd_e, 1.1);
            let do_e = hash_bf16(421, sq_e * hd_e, 1.1);
            let (sc_e, ref_lse_e, ref_d_e, ref_dq_e, ref_dk_e, ref_dv_e) =
                causal_bwd_ref(sq_e, skv_e, hd_e, Some(cap_e), &q_e, &k_e, &v_e, &do_e);
            let (lse_hi_e, lse_tail_e) = split_lse_tail(&ref_lse_e);
            let kf_sc_spec = mk_c7(
                "rime_c7_kf_d64_softcap_empty".into(),
                AttentionDirection::BackwardDkvDq,
                (128, 128, hd_e as u32, 2),
                false,
                AttentionMask::Causal,
                true,
                AttentionSurface { output_only: true, ..surf7 },
            );
            let k_e_gen = emit_attention_ptx(&kf_sc_spec).unwrap();
            assert_eq!(k_e_gen.threads_per_block, 512);
            let res_e = run_ptx_grid_3d(
                &k_e_gen.ptx_text,
                [2, 1, 1],
                k_e_gen.threads_per_block,
                k_e_gen.smem_bytes,
                &[
                    ("tmap_q", ParamVal::Tma4d { buf: 0, batches: 1, rows: sq_e as u32, heads: 1, cols: hd_e as u32, box_rows: 128, box_cols: 64, elem_bytes: 2 }),
                    ("tmap_k", ParamVal::Tma4d { buf: 1, batches: 1, rows: skv_e as u32, heads: 1, cols: hd_e as u32, box_rows: 128, box_cols: 64, elem_bytes: 2 }),
                    ("tmap_v", ParamVal::Tma4d { buf: 2, batches: 1, rows: skv_e as u32, heads: 1, cols: hd_e as u32, box_rows: 128, box_cols: 64, elem_bytes: 2 }),
                    ("tmap_do", ParamVal::Tma4d { buf: 3, batches: 1, rows: sq_e as u32, heads: 1, cols: hd_e as u32, box_rows: 128, box_cols: 64, elem_bytes: 2 }),
                    ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                    ("tmap_dq", ParamVal::Writable(Box::new(ParamVal::Tma4d { buf: 7, batches: 1, rows: sq_e as u32, heads: 1, cols: hd_e as u32, box_rows: 64, box_cols: 32, elem_bytes: 4 }))),
                    ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                    ("seq_q", ParamVal::U32(sq_e as u32)), ("seq_kv", ParamVal::U32(skv_e as u32)),
                    ("scale_log2e", ParamVal::F32((sc_e * log2e) as f32)), ("softcap_val", ParamVal::F32(cap_e as f32)),
                ],
                vec![
                    bf16_bytes(&q_e), bf16_bytes(&k_e), bf16_bytes(&v_e), bf16_bytes(&do_e),
                    f32_bytes(&lse_hi_e), f32_bytes(&lse_tail_e), f32_bytes(&ref_d_e),
                    vec![0u8; sq_e * hd_e * 4], nan_bytes(skv_e * hd_e), nan_bytes(skv_e * hd_e),
                ],
            );
            let check_grads = |tag: &str, bufs: &[Vec<u8>], want: [&[f64]; 3]| {
                for (name, idx, w) in [("dQ", 7usize, want[0]), ("dK", 8, want[1]), ("dV", 9, want[2])] {
                    let got = read_f32s(&bufs[idx]);
                    for i in 0..w.len() {
                        assert!(
                            got[i].is_finite() && (f64::from(got[i]) - w[i]).abs() < 3.5e-2 * w[i].abs().max(1.0),
                            "{tag} {name}[{i}] got={} ref={}",
                            got[i], w[i],
                        );
                    }
                }
            };
            check_grads("kf softcap empty", &res_e.buffers, [&ref_dq_e, &ref_dk_e, &ref_dv_e]);
            assert!(read_f32s(&res_e.buffers[8])[128 * hd_e..].iter().all(|&x| x == 0.0), "empty causal KV block 1 dK must be exact zero");
            assert!(read_f32s(&res_e.buffers[9])[128 * hd_e..].iter().all(|&x| x == 0.0), "empty causal KV block 1 dV must be exact zero");

            // 3-WG `pair_bwd st=1` at `D=256` (`209 KiB`, `384t/CTA`, exercising `do_col_bar`/`q_col_bar` paired TMA).
            let (s_p, hd_p) = (256usize, 256usize);
            let (q_p, k_p, v_p, do_p) = (
                hash_bf16(501, s_p * hd_p, 1.0), hash_bf16(509, s_p * hd_p, 1.0),
                hash_bf16(521, s_p * hd_p, 1.0), hash_bf16(523, s_p * hd_p, 1.0),
            );
            let (sc_p, ref_lse_p, ref_d_p, ref_dq_p, ref_dk_p, ref_dv_p) =
                causal_bwd_ref(s_p, s_p, hd_p, None, &q_p, &k_p, &v_p, &do_p);
            let pb_d256_spec = mk_c7(
                "rime_c7_pair3wg_d256_st1".into(),
                AttentionDirection::BackwardDkvDq,
                (128, 128, hd_p as u32, 1),
                true,
                AttentionMask::Causal,
                false,
                AttentionSurface { output_only: true, ..surf7 },
            );
            let k_pb256 = emit_attention_ptx(&pb_d256_spec).unwrap();
            assert_eq!(k_pb256.threads_per_block, 384);
            let tma_p = |buf: usize, box_rows: u32| ParamVal::Tma4d { buf, batches: 1, rows: s_p as u32, heads: 1, cols: hd_p as u32, box_rows, box_cols: 64, elem_bytes: 2 };
            let res_pb256 = run_ptx_grid_3d(
                &k_pb256.ptx_text,
                [4, 1, 1],
                k_pb256.threads_per_block,
                k_pb256.smem_bytes,
                &[
                    ("tmap_q", tma_p(0, 32)), ("tmap_k", tma_p(1, 64)), ("tmap_v", tma_p(2, 64)), ("tmap_do", tma_p(3, 32)),
                    ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dq", ParamVal::Buf(7)), ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                    ("seq_q", ParamVal::U32(s_p as u32)), ("seq_kv", ParamVal::U32(s_p as u32)),
                    ("scale_log2e", ParamVal::F32((sc_p * log2e) as f32)),
                ],
                vec![
                    bf16_bytes(&q_p), bf16_bytes(&k_p), bf16_bytes(&v_p), bf16_bytes(&do_p),
                    f32_bytes(&ref_lse_p), vec![0u8; s_p * 4], f32_bytes(&ref_d_p),
                    vec![0u8; s_p * hd_p * 4], nan_bytes(s_p * hd_p), nan_bytes(s_p * hd_p),
                ],
            );
            check_grads("pair3wg d256 st1", &res_pb256.buffers, [&ref_dq_p, &ref_dk_p, &ref_dv_p]);

            // 3-WG `Tcgen05PairedKeys64` (`64x128 D=256 st=2`, `separate_dq: true`, `226 KiB`, `384t/CTA`):
            // (a) Causal `S=256` (4 query tiles: ring wrap + `p_empty`/`q_empty`/`stats_empty` + `output_only`),
            // (b) Causal + `softcap=true` with `seq_q=128, seq_kv=256` (empty KV block 1 `%r_tiles == 0`).
            let pk64_d256_spec = mk_c7(
                "rime_c7_pk64_d256_st2".into(),
                AttentionDirection::BackwardDkvDq,
                (64, 128, hd_p as u32, 2),
                true,
                AttentionMask::Causal,
                false,
                AttentionSurface { separate_dq: true, output_only: true, ..surf7 },
            );
            let k_pk64 = emit_attention_ptx(&pk64_d256_spec).expect("pk64 d256 st2 emit");
            assert_eq!((k_pk64.threads_per_block, k_pk64.tmem_columns), (384, 512));
            let tma_pk_q = |buf: usize, rows: usize| ParamVal::Tma4d { buf, batches: 1, rows: rows as u32, heads: 1, cols: hd_p as u32, box_rows: 32, box_cols: 64, elem_bytes: 2 };
            let tma_pk_kv = |buf: usize, rows: usize| ParamVal::Tma4d { buf, batches: 1, rows: rows as u32, heads: 1, cols: hd_p as u32, box_rows: 64, box_cols: 64, elem_bytes: 2 };
            let (lse_hi_p, lse_tail_p) = split_lse_tail(&ref_lse_p);
            let res_pk64 = run_ptx_grid_3d(
                &k_pk64.ptx_text,
                [4, 1, 1],
                k_pk64.threads_per_block,
                k_pk64.smem_bytes,
                &[
                    ("tmap_q", tma_pk_q(0, s_p)), ("tmap_k", tma_pk_kv(1, s_p)),
                    ("tmap_v", tma_pk_kv(2, s_p)), ("tmap_do", tma_pk_q(3, s_p)),
                    ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dk", ParamVal::Buf(7)), ("ptr_dv", ParamVal::Buf(8)),
                    ("seq_q", ParamVal::U32(s_p as u32)), ("seq_kv", ParamVal::U32(s_p as u32)),
                    ("scale_log2e", ParamVal::F32((sc_p * log2e) as f32)),
                ],
                vec![
                    bf16_bytes(&q_p), bf16_bytes(&k_p), bf16_bytes(&v_p), bf16_bytes(&do_p),
                    f32_bytes(&lse_hi_p), f32_bytes(&lse_tail_p), f32_bytes(&ref_d_p),
                    nan_bytes(s_p * hd_p), nan_bytes(s_p * hd_p),
                ],
            );
            let assert_rel_l2 = |tag: &str, got: &[f32], want: &[f64], max_rel: f64| {
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for (&g, &w) in got.iter().zip(want.iter()) {
                    assert!(g.is_finite(), "{tag}: non-finite {g}");
                    let d = f64::from(g) - w;
                    num += d * d;
                    den += w * w;
                }
                assert!(den > 0.0, "{tag}: reference slice has zero energy");
                let rel = (num / den).sqrt();
                assert!(rel < max_rel, "{tag}: rel L2 {rel:.4e} >= {max_rel:.4e}");
            };
            let check_dkv = |tag: &str, bufs: &[Vec<u8>], want: [&[f64]; 2], empty_from: Option<usize>| {
                for (name, idx, w) in [("dK", 7usize, want[0]), ("dV", 8, want[1])] {
                    let got = read_f32s(&bufs[idx]);
                    for (i, (&g, &r)) in got.iter().zip(w.iter()).enumerate() {
                        assert!(
                            g.is_finite() && (f64::from(g) - r).abs() < 3.5e-2 * r.abs().max(1.0),
                            "{tag} {name}[{i}] got={g} ref={r}",
                        );
                    }
                    let active_end = empty_from.unwrap_or(w.len());
                    assert_rel_l2(&format!("{tag} {name}"), &got[..active_end], &w[..active_end], 2.5e-2);
                    if let Some(from) = empty_from {
                        assert!(got[from..].iter().all(|&x| x == 0.0), "{tag} empty causal KV {name} must be exact zero");
                    }
                }
            };
            check_dkv("pk64 d256 st2", &res_pk64.buffers, [&ref_dk_p, &ref_dv_p], None);
            let (sq_pe, skv_pe, cap_pe) = (128usize, 256usize, 8.0f64);
            let (sc_pe, ref_lse_pe, ref_d_pe, _, ref_dk_pe, ref_dv_pe) =
                causal_bwd_ref(sq_pe, skv_pe, hd_p, Some(cap_pe), &q_p[..sq_pe * hd_p], &k_p, &v_p, &do_p[..sq_pe * hd_p]);
            let (lse_hi_pe, lse_tail_pe) = split_lse_tail(&ref_lse_pe);
            let pk64_sc_spec = mk_c7(
                "rime_c7_pk64_d256_softcap_empty".into(),
                AttentionDirection::BackwardDkvDq,
                (64, 128, hd_p as u32, 2),
                true,
                AttentionMask::Causal,
                true,
                AttentionSurface { separate_dq: true, ..surf7 },
            );
            let k_pk64_sc = emit_attention_ptx(&pk64_sc_spec).expect("pk64 d256 softcap emit");
            let res_pk64_sc = run_ptx_grid_3d(
                &k_pk64_sc.ptx_text,
                [4, 1, 1],
                k_pk64_sc.threads_per_block,
                k_pk64_sc.smem_bytes,
                &[
                    ("tmap_q", tma_pk_q(0, sq_pe)), ("tmap_k", tma_pk_kv(1, skv_pe)),
                    ("tmap_v", tma_pk_kv(2, skv_pe)), ("tmap_do", tma_pk_q(3, sq_pe)),
                    ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dk", ParamVal::Buf(7)), ("ptr_dv", ParamVal::Buf(8)),
                    ("seq_q", ParamVal::U32(sq_pe as u32)), ("seq_kv", ParamVal::U32(skv_pe as u32)),
                    ("scale_log2e", ParamVal::F32((sc_pe * log2e) as f32)), ("softcap_val", ParamVal::F32(cap_pe as f32)),
                ],
                vec![
                    bf16_bytes(&q_p[..sq_pe * hd_p]), bf16_bytes(&k_p), bf16_bytes(&v_p), bf16_bytes(&do_p[..sq_pe * hd_p]),
                    f32_bytes(&lse_hi_pe), f32_bytes(&lse_tail_pe), f32_bytes(&ref_d_pe),
                    nan_bytes(skv_pe * hd_p), nan_bytes(skv_pe * hd_p),
                ],
            );
            check_dkv("pk64 d256 softcap", &res_pk64_sc.buffers, [&ref_dk_pe, &ref_dv_pe], Some(128 * hd_p));

            // 3-WG `Tcgen05PairedKeys64` sparse-bits + GQA `packed_heads = 8` + `rope_pullback` (both `query` and `key`)
            // + companion `BackwardDq` (`packed_heads = 8` + `rope_pullback.query`) + `packed_heads = 1` sparse-bits
            // (`q_iters = 2`, rolled `L_PK64_SV`, `232,448 B`): covers bitmask Q-tile skipping, ring wrap (`act_cnt = 3 > 2`),
            // and all-empty KV pair (`r_tiles > 0 && act_cnt == 0`) sentinel exit + exact zeroing.
            let (b_qsa, sq_qsa, skv_qsa, hq_qsa, rot_dim) = (2usize, 32usize, 256usize, 8usize, 64usize);
            let rot_half = rot_dim / 2;
            let words_qsa = skv_qsa / 32;
            let q_qsa = hash_bf16(701, b_qsa * sq_qsa * hq_qsa * hd_p, 0.5);
            let k_qsa = hash_bf16(709, b_qsa * skv_qsa * hd_p, 0.5);
            let v_qsa = hash_bf16(719, b_qsa * skv_qsa * hd_p, 0.5);
            let do_qsa = hash_bf16(727, b_qsa * sq_qsa * hq_qsa * hd_p, 0.5);
            let q_cos: Vec<f32> = (0..b_qsa * sq_qsa * rot_half)
                .map(|i| (((i * 7 + 1) % 23) as f64 * 0.13).cos() as f32)
                .collect();
            let q_sin: Vec<f32> = (0..b_qsa * sq_qsa * rot_half)
                .map(|i| (((i * 7 + 1) % 23) as f64 * 0.13).sin() as f32)
                .collect();
            let k_cos: Vec<f32> = (0..b_qsa * skv_qsa * rot_half)
                .map(|i| (((i * 5 + 3) % 29) as f64 * 0.11).cos() as f32)
                .collect();
            let k_sin: Vec<f32> = (0..b_qsa * skv_qsa * rot_half)
                .map(|i| (((i * 5 + 3) % 29) as f64 * 0.11).sin() as f32)
                .collect();
            let s0_qsa = vec![0i32; b_qsa * sq_qsa];
            let s1_qsa = vec![skv_qsa as i32; b_qsa * sq_qsa];
            let mut bits_qsa = vec![0i32; b_qsa * words_qsa * sq_qsa];
            for b in 0..b_qsa {
                for t in 0..sq_qsa {
                    // Q-tile 1 (`t ∈ [8..16)`) has zero bits (skipped by Warp 8); KV block 1 (`w >= 4`) is all empty.
                    if (8..16).contains(&t) {
                        continue;
                    }
                    for w in 0..4usize {
                        let mut m = 0u32;
                        for bit in 0..32usize {
                            let ki = w * 32 + bit;
                            if (ki + t + b) % 5 != 0 || ki == t {
                                m |= 1u32 << bit;
                            }
                        }
                        bits_qsa[(b * words_qsa + w) * sq_qsa + t] = m as i32;
                    }
                }
            }
            let sc_qsa = 1.0f64 / (hd_p as f64).sqrt();
            let sparse_bits_bwd_ref = |b_n: usize,
                                       sq: usize,
                                       skv: usize,
                                       hq: usize,
                                       q_buf: &[f32],
                                       k_buf: &[f32],
                                       v_buf: &[f32],
                                       do_buf: &[f32],
                                       bits_buf: &[i32]| {
                let words = skv / 32;
                let mut lse = vec![0.0f32; b_n * hq * sq];
                let mut d_row = vec![0.0f32; b_n * hq * sq];
                let mut ref_dq = vec![0.0f64; b_n * sq * hq * hd_p];
                let mut ref_dk = vec![0.0f64; b_n * skv * hd_p];
                let mut ref_dv = vec![0.0f64; b_n * skv * hd_p];
                for b in 0..b_n {
                    for h in 0..hq {
                        for t in 0..sq {
                            let q_off = ((b * sq + t) * hq + h) * hd_p;
                            let st_off = (b * hq + h) * sq + t;
                            let live: Vec<usize> = (0..skv)
                                .filter(|&ki| (((bits_buf[(b * words + ki / 32) * sq + t] as u32) >> (ki & 31)) & 1) != 0)
                                .collect();
                            if live.is_empty() {
                                lse[st_off] = f32::NEG_INFINITY;
                                continue;
                            }
                            let scores: Vec<f64> = live
                                .iter()
                                .map(|&ki| {
                                    let k_off = (b * skv + ki) * hd_p;
                                    (0..hd_p).map(|j| f64::from(q_buf[q_off + j]) * f64::from(k_buf[k_off + j])).sum::<f64>() * sc_qsa
                                })
                                .collect();
                            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let exps: Vec<f64> = scores.iter().map(|&x| (x - mx).exp()).collect();
                            let denom: f64 = exps.iter().sum();
                            lse[st_off] = ((mx + denom.ln()) * log2e) as f32;
                            let probs: Vec<f64> = exps.iter().map(|&e| e / denom).collect();
                            let mut out_row = vec![0.0f64; hd_p];
                            for (li, &ki) in live.iter().enumerate() {
                                let v_off = (b * skv + ki) * hd_p;
                                for j in 0..hd_p {
                                    out_row[j] += probs[li] * f64::from(v_buf[v_off + j]);
                                }
                            }
                            let d_val: f64 = (0..hd_p).map(|j| out_row[j] * f64::from(do_buf[q_off + j])).sum();
                            d_row[st_off] = d_val as f32;
                            for (li, &ki) in live.iter().enumerate() {
                                let k_off = (b * skv + ki) * hd_p;
                                let dp: f64 = (0..hd_p).map(|j| f64::from(do_buf[q_off + j]) * f64::from(v_buf[k_off + j])).sum();
                                let ds = probs[li] * (dp - d_val) * sc_qsa;
                                for j in 0..hd_p {
                                    ref_dv[k_off + j] += probs[li] * f64::from(do_buf[q_off + j]);
                                    ref_dk[k_off + j] += ds * f64::from(q_buf[q_off + j]);
                                    ref_dq[q_off + j] += ds * f64::from(k_buf[k_off + j]);
                                }
                            }
                        }
                    }
                }
                (lse, d_row, ref_dq, ref_dk, ref_dv)
            };
            let (lse_qsa, d_qsa, mut ref_dq_qsa, mut ref_dk_qsa, ref_dv_qsa) =
                sparse_bits_bwd_ref(b_qsa, sq_qsa, skv_qsa, hq_qsa, &q_qsa, &k_qsa, &v_qsa, &do_qsa, &bits_qsa);
            let apply_inv_rope = |buf: &mut [f64], cos: &[f32], sin: &[f32], b_n: usize, seq: usize, heads: usize| {
                for b in 0..b_n {
                    for t in 0..seq {
                        let cs_off = (b * seq + t) * rot_half;
                        for h in 0..heads {
                            let r_off = ((b * seq + t) * heads + h) * hd_p;
                            for p in 0..rot_half {
                                let (a, b_v) = (buf[r_off + p], buf[r_off + rot_half + p]);
                                let (c, s) = (f64::from(cos[cs_off + p]), f64::from(sin[cs_off + p]));
                                buf[r_off + p] = c * a + s * b_v;
                                buf[r_off + rot_half + p] = c * b_v - s * a;
                            }
                        }
                    }
                }
            };
            apply_inv_rope(&mut ref_dq_qsa, &q_cos, &q_sin, b_qsa, sq_qsa, hq_qsa);
            apply_inv_rope(&mut ref_dk_qsa, &k_cos, &k_sin, b_qsa, skv_qsa, 1);
            let (lse_hi_qsa, lse_tail_qsa) = split_lse_tail(&lse_qsa);
            let qsa_surf = AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: hq_qsa as u32,
                separate_dq: true,
                spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                rope_pullback: Some(RopePullback {
                    rope: Rope { rotary_dim: rot_dim as u32, interleaved: false, trailing: false, rows: true },
                    query: true,
                    key: true,
                }),
                ..AttentionSurface::default()
            };
            let pk64_qsa_spec = AttentionCodegenSpec {
                gqa_ratio: hq_qsa as u32,
                packed_heads: hq_qsa as u32,
                ..mk_c7(
                    "rime_c7_pk64_d256_sparse_pk8_rope".into(),
                    AttentionDirection::BackwardDkvDq,
                    (64, 128, hd_p as u32, 2),
                    true,
                    AttentionMask::Full,
                    false,
                    qsa_surf,
                )
            };
            let k_pk64_qsa = emit_attention_ptx(&pk64_qsa_spec).expect("pk64 sparse pk8 rope emit");
            assert_eq!((k_pk64_qsa.threads_per_block, k_pk64_qsa.tmem_columns, k_pk64_qsa.smem_bytes), (384, 512, 231_424));
            let tma_qsa_q = |buf: usize, box_rows: u32| {
                ParamVal::BoxHeads(
                    Box::new(ParamVal::Tma4d {
                        buf, batches: b_qsa as u32, rows: sq_qsa as u32, heads: hq_qsa as u32, cols: hd_p as u32,
                        box_rows, box_cols: 64, elem_bytes: 2,
                    }),
                    hq_qsa as u32,
                )
            };
            let tma_qsa_kv = |buf: usize| ParamVal::Tma4d {
                buf, batches: b_qsa as u32, rows: skv_qsa as u32, heads: 1, cols: hd_p as u32,
                box_rows: 64, box_cols: 64, elem_bytes: 2,
            };
            let res_pk64_qsa = run_ptx_grid_3d(
                &k_pk64_qsa.ptx_text,
                [4, b_qsa as u32, 1],
                k_pk64_qsa.threads_per_block,
                k_pk64_qsa.smem_bytes,
                &[
                    ("tmap_q", tma_qsa_q(0, 4)), ("tmap_k", tma_qsa_kv(1)),
                    ("tmap_v", tma_qsa_kv(2)), ("tmap_do", tma_qsa_q(3, 4)),
                    ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dk", ParamVal::Buf(7)), ("ptr_dv", ParamVal::Buf(8)),
                    ("ptr_span_start", ParamVal::Buf(9)), ("ptr_span_end", ParamVal::Buf(10)), ("ptr_key_bits", ParamVal::Buf(11)),
                    ("ptr_query_cos", ParamVal::Buf(12)), ("ptr_query_sin", ParamVal::Buf(13)),
                    ("ptr_key_cos", ParamVal::Buf(14)), ("ptr_key_sin", ParamVal::Buf(15)),
                    ("seq_q", ParamVal::U32(sq_qsa as u32)), ("seq_kv", ParamVal::U32(skv_qsa as u32)),
                    ("key_words", ParamVal::U32(words_qsa as u32)),
                    ("scale_log2e", ParamVal::F32((sc_qsa * log2e) as f32)),
                ],
                vec![
                    bf16_bytes(&q_qsa), bf16_bytes(&k_qsa), bf16_bytes(&v_qsa), bf16_bytes(&do_qsa),
                    f32_bytes(&lse_hi_qsa), f32_bytes(&lse_tail_qsa), f32_bytes(&d_qsa),
                    nan_bytes(b_qsa * skv_qsa * hd_p), nan_bytes(b_qsa * skv_qsa * hd_p),
                    s32_bytes(&s0_qsa), s32_bytes(&s1_qsa), s32_bytes(&bits_qsa),
                    f32_bytes(&q_cos), f32_bytes(&q_sin), f32_bytes(&k_cos), f32_bytes(&k_sin),
                ],
            );
            check_dkv("pk64 d256 sparse pk8 rope", &res_pk64_qsa.buffers, [&ref_dk_qsa, &ref_dv_qsa], None);
            let got_dk_qsa = read_f32s(&res_pk64_qsa.buffers[7]);
            let got_dv_qsa = read_f32s(&res_pk64_qsa.buffers[8]);
            for b in 0..b_qsa {
                let act_lo = b * skv_qsa * hd_p;
                let act_hi = (b * skv_qsa + 128) * hd_p;
                let empty_hi = (b * skv_qsa + skv_qsa) * hd_p;
                assert_rel_l2(&format!("pk64 sparse dK b={b}"), &got_dk_qsa[act_lo..act_hi], &ref_dk_qsa[act_lo..act_hi], 2.5e-2);
                assert_rel_l2(&format!("pk64 sparse dV b={b}"), &got_dv_qsa[act_lo..act_hi], &ref_dv_qsa[act_lo..act_hi], 2.5e-2);
                let (mut g_rot, mut r_rot, mut g_plain, mut r_plain) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for ki in 0..128usize {
                    let off = (b * skv_qsa + ki) * hd_p;
                    g_rot.extend_from_slice(&got_dk_qsa[off..off + rot_dim]);
                    r_rot.extend_from_slice(&ref_dk_qsa[off..off + rot_dim]);
                    g_plain.extend_from_slice(&got_dk_qsa[off + rot_dim..off + hd_p]);
                    r_plain.extend_from_slice(&ref_dk_qsa[off + rot_dim..off + hd_p]);
                }
                assert_rel_l2(&format!("pk64 sparse dK rotary b={b}"), &g_rot, &r_rot, 2.5e-2);
                assert_rel_l2(&format!("pk64 sparse dK non-rotary b={b}"), &g_plain, &r_plain, 2.5e-2);
                assert!(got_dk_qsa[act_hi..empty_hi].iter().all(|&x| x == 0.0), "pk64 sparse empty KV (b={b}) dK must be exact zero");
                assert!(got_dv_qsa[act_hi..empty_hi].iter().all(|&x| x == 0.0), "pk64 sparse empty KV (b={b}) dV must be exact zero");
            }
            let dq_qsa_spec = AttentionCodegenSpec {
                gqa_ratio: hq_qsa as u32,
                packed_heads: hq_qsa as u32,
                ..mk_c7(
                    "rime_c7_dq_d256_sparse_pk8_rope".into(),
                    AttentionDirection::BackwardDq,
                    (128, 64, hd_p as u32, 1),
                    false,
                    AttentionMask::Full,
                    false,
                    qsa_surf,
                )
            };
            let k_dq_qsa = emit_attention_ptx(&dq_qsa_spec).expect("dq sparse pk8 rope emit");
            let res_dq_qsa = run_ptx_grid_3d(
                &k_dq_qsa.ptx_text,
                [2, b_qsa as u32, 1],
                k_dq_qsa.threads_per_block,
                k_dq_qsa.smem_bytes,
                &[
                    ("tmap_q", tma_qsa_q(0, 16)), ("tmap_k", tma_qsa_kv(1)),
                    ("tmap_v", tma_qsa_kv(2)), ("tmap_do", tma_qsa_q(3, 16)),
                    ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dq", ParamVal::Buf(7)),
                    ("ptr_span_start", ParamVal::Buf(8)), ("ptr_span_end", ParamVal::Buf(9)), ("ptr_key_bits", ParamVal::Buf(10)),
                    ("ptr_query_cos", ParamVal::Buf(11)), ("ptr_query_sin", ParamVal::Buf(12)),
                    ("ptr_key_cos", ParamVal::Buf(13)), ("ptr_key_sin", ParamVal::Buf(14)),
                    ("seq_q", ParamVal::U32(sq_qsa as u32)), ("seq_kv", ParamVal::U32(skv_qsa as u32)),
                    ("key_words", ParamVal::U32(words_qsa as u32)),
                    ("scale_log2e", ParamVal::F32((sc_qsa * log2e) as f32)),
                ],
                vec![
                    bf16_bytes(&q_qsa), bf16_bytes(&k_qsa), bf16_bytes(&v_qsa), bf16_bytes(&do_qsa),
                    f32_bytes(&lse_hi_qsa), f32_bytes(&lse_tail_qsa), f32_bytes(&d_qsa),
                    nan_bytes(b_qsa * sq_qsa * hq_qsa * hd_p),
                    s32_bytes(&s0_qsa), s32_bytes(&s1_qsa), s32_bytes(&bits_qsa),
                    f32_bytes(&q_cos), f32_bytes(&q_sin), f32_bytes(&k_cos), f32_bytes(&k_sin),
                ],
            );
            let got_dq_qsa = read_f32s(&res_dq_qsa.buffers[7]);
            for (i, (&g, &w)) in got_dq_qsa.iter().zip(ref_dq_qsa.iter()).enumerate() {
                assert!(
                    g.is_finite() && (f64::from(g) - w).abs() < 3.5e-2 * w.abs().max(1.0),
                    "BackwardDq d256 sparse pk8 rope dQ[{i}] got={g} ref={w}",
                );
            }
            for b in 0..b_qsa {
                for h in 0..hq_qsa {
                    let (mut g_rot, mut r_rot, mut g_plain, mut r_plain) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    for t in 0..sq_qsa {
                        let off = ((b * sq_qsa + t) * hq_qsa + h) * hd_p;
                        if (8..16).contains(&t) {
                            assert!(
                                got_dq_qsa[off..off + hd_p].iter().all(|&x| x == 0.0),
                                "BackwardDq skipped query (b={b}, h={h}, t={t}) dQ must be exact zero",
                            );
                        } else {
                            g_rot.extend_from_slice(&got_dq_qsa[off..off + rot_dim]);
                            r_rot.extend_from_slice(&ref_dq_qsa[off..off + rot_dim]);
                            g_plain.extend_from_slice(&got_dq_qsa[off + rot_dim..off + hd_p]);
                            r_plain.extend_from_slice(&ref_dq_qsa[off + rot_dim..off + hd_p]);
                        }
                    }
                    assert_rel_l2(&format!("BackwardDq sparse dQ rotary b={b} h={h}"), &g_rot, &r_rot, 2.5e-2);
                    assert_rel_l2(&format!("BackwardDq sparse dQ non-rotary b={b} h={h}"), &g_plain, &r_plain, 2.5e-2);
                }
            }
            // `packed_heads = 1` sparse-bits `Tcgen05PairedKeys64` (`tile_tokens = 64`, `q_iters = 2`, rolled `L_PK64_SV`, `232,448 B`).
            let (sq_p1, skv_p1) = (128usize, 128usize);
            let mut bits_p1 = vec![0i32; 4 * sq_p1];
            for t in 0..sq_p1 {
                for w in 0..4usize {
                    let mut m = 0u32;
                    for bit in 0..32usize {
                        let ki = w * 32 + bit;
                        if ki <= t && ((ki + t) % 3 != 1 || ki == t) {
                            m |= 1u32 << bit;
                        }
                    }
                    bits_p1[w * sq_p1 + t] = m as i32;
                }
            }
            let (lse_p1, d_p1, _, ref_dk_p1, ref_dv_p1) = sparse_bits_bwd_ref(
                1,
                sq_p1,
                skv_p1,
                1,
                &q_p[..sq_p1 * hd_p],
                &k_p[..skv_p1 * hd_p],
                &v_p[..skv_p1 * hd_p],
                &do_p[..sq_p1 * hd_p],
                &bits_p1,
            );
            let (lse_hi_p1, lse_tail_p1) = split_lse_tail(&lse_p1);
            let pk64_p1_spec = mk_c7(
                "rime_c7_pk64_d256_sparse_pk1".into(),
                AttentionDirection::BackwardDkvDq,
                (64, 128, hd_p as u32, 2),
                true,
                AttentionMask::Causal,
                false,
                AttentionSurface {
                    separate_dq: true,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                    ..surf7
                },
            );
            let k_pk64_p1 = emit_attention_ptx(&pk64_p1_spec).expect("pk64 sparse pk1 emit");
            assert_eq!(k_pk64_p1.smem_bytes, 232_448);
            let res_pk64_p1 = run_ptx_grid_3d(
                &k_pk64_p1.ptx_text,
                [2, 1, 1],
                k_pk64_p1.threads_per_block,
                k_pk64_p1.smem_bytes,
                &[
                    ("tmap_q", tma_pk_q(0, sq_p1)), ("tmap_k", tma_pk_kv(1, skv_p1)),
                    ("tmap_v", tma_pk_kv(2, skv_p1)), ("tmap_do", tma_pk_q(3, sq_p1)),
                    ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dk", ParamVal::Buf(7)), ("ptr_dv", ParamVal::Buf(8)),
                    ("ptr_span_start", ParamVal::Buf(9)), ("ptr_span_end", ParamVal::Buf(10)), ("ptr_key_bits", ParamVal::Buf(11)),
                    ("seq_q", ParamVal::U32(sq_p1 as u32)), ("seq_kv", ParamVal::U32(skv_p1 as u32)),
                    ("key_words", ParamVal::U32(4)),
                    ("scale_log2e", ParamVal::F32((sc_qsa * log2e) as f32)),
                ],
                vec![
                    bf16_bytes(&q_p[..sq_p1 * hd_p]), bf16_bytes(&k_p[..skv_p1 * hd_p]),
                    bf16_bytes(&v_p[..skv_p1 * hd_p]), bf16_bytes(&do_p[..sq_p1 * hd_p]),
                    f32_bytes(&lse_hi_p1), f32_bytes(&lse_tail_p1), f32_bytes(&d_p1),
                    nan_bytes(skv_p1 * hd_p), nan_bytes(skv_p1 * hd_p),
                    s32_bytes(&vec![0i32; sq_p1]), s32_bytes(&vec![skv_p1 as i32; sq_p1]), s32_bytes(&bits_p1),
                ],
            );
            check_dkv("pk64 d256 sparse pk1", &res_pk64_p1.buffers, [&ref_dk_p1, &ref_dv_p1], None);

            // Packed-head BSHD causal forward with global longest-first remap:
            // (a) `packed_heads = 8` (`groups = 1`) bitmask + doc-ID sparse QSA (`fwd_sparse_meta`),
            // (b) `packed_heads = 4` (`groups = 2`, `inner_x = 2`) combined `(q_tile, group, batch, kv_head)` remap.
            let (bp, sp, hqp, hkvp, hdp) = (2usize, 96usize, 16usize, 2usize, 64usize);
            let q_pk = hash_bf16(601, bp * sp * hqp * hdp, 1.0);
            let k_pk = hash_bf16(607, bp * sp * hkvp * hdp, 1.0);
            let v_pk = hash_bf16(613, bp * sp * hkvp * hdp, 1.0);
            let sc_pk = 1.0f64 / (hdp as f64).sqrt();
            let s0_pk = vec![0i32; bp * sp];
            let s1_pk = vec![sp as i32; bp * sp];
            let words_pk = sp.div_ceil(32);
            let mut qids_pk = vec![0i32; bp * sp];
            let mut kids_pk = vec![0i32; bp * sp];
            let mut bits_pk = vec![0i32; bp * words_pk * sp];
            for b in 0..bp {
                for t in 0..sp {
                    qids_pk[b * sp + t] = if t < 48 { b as i32 * 2 } else { b as i32 * 2 + 1 };
                    kids_pk[b * sp + t] = qids_pk[b * sp + t];
                    for w in 0..words_pk {
                        let mut mask = 0u32;
                        for bit in 0..32 {
                            let k = w * 32 + bit;
                            if k <= t && ((k + b) % 3 != 1 || k == t) {
                                mask |= 1u32 << bit;
                            }
                        }
                        bits_pk[(b * words_pk + w) * sp + t] = mask as i32;
                    }
                }
            }
            for (tag, pk, with_spans) in [("pk8_qsa_remap", 8u32, true), ("pk4_g2_remap", 4u32, false)] {
                let groups = 8u32 / pk;
                let tile_toks = 128u32 / pk;
                let surf_pk = AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: hqp as u32,
                    spans: with_spans.then_some(KeySpans { runs: 1, ids: true, bits: true }),
                    ..AttentionSurface::default()
                };
                let spec_pk = AttentionCodegenSpec {
                    gqa_ratio: 8,
                    packed_heads: pk,
                    ..mk_c7(
                        format!("rime_c7_{tag}"),
                        AttentionDirection::Forward,
                        (128, 64, hdp as u32, 2),
                        false,
                        AttentionMask::Causal,
                        false,
                        surf_pk,
                    )
                };
                let k_pk_em = emit_attention_ptx(&spec_pk).unwrap();
                let gx = (sp as u32).div_ceil(tile_toks) * groups;
                let tmap_q_pk = ParamVal::BoxHeads(
                    Box::new(ParamVal::Tma4d {
                        buf: 0, batches: bp as u32, rows: sp as u32, heads: hqp as u32, cols: hdp as u32,
                        box_rows: tile_toks, box_cols: hdp as u32, elem_bytes: 2,
                    }),
                    pk,
                );
                let tmap_kv_pk = |buf: usize| ParamVal::Tma4d {
                    buf, batches: bp as u32, rows: sp as u32, heads: hkvp as u32, cols: hdp as u32,
                    box_rows: 64, box_cols: hdp as u32, elem_bytes: 2,
                };
                let mut params: Vec<(&str, ParamVal)> = vec![
                    ("tmap_q", tmap_q_pk), ("tmap_k", tmap_kv_pk(1)), ("tmap_v", tmap_kv_pk(2)),
                    ("ptr_o", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                ];
                let mut bufs = vec![
                    bf16_bytes(&q_pk), bf16_bytes(&k_pk), bf16_bytes(&v_pk),
                    nan_bytes(bp * sp * hqp * hdp), nan_bytes(bp * hqp * sp), vec![0u8; bp * hqp * sp * 4],
                ];
                if with_spans {
                    params.extend([
                        ("ptr_span_start", ParamVal::Buf(6)), ("ptr_span_end", ParamVal::Buf(7)),
                        ("ptr_query_ids", ParamVal::Buf(8)), ("ptr_key_ids", ParamVal::Buf(9)),
                        ("ptr_key_bits", ParamVal::Buf(10)),
                    ]);
                    bufs.extend([
                        s32_bytes(&s0_pk), s32_bytes(&s1_pk), s32_bytes(&qids_pk), s32_bytes(&kids_pk), s32_bytes(&bits_pk),
                    ]);
                }
                params.extend([
                    ("seq_q", ParamVal::U32(sp as u32)), ("seq_kv", ParamVal::U32(sp as u32)),
                    ("scale_log2e", ParamVal::F32((sc_pk * log2e) as f32)),
                ]);
                if with_spans {
                    params.push(("key_words", ParamVal::U32(words_pk as u32)));
                }
                let res_pk = run_ptx_grid_3d(&k_pk_em.ptx_text, [gx, bp as u32, hkvp as u32], k_pk_em.threads_per_block, k_pk_em.smem_bytes, &params, bufs);
                // Behavioral scheduling witness: verify physical CTA launch order writes the longest (last)
                // causal query tile first across all `(batch, kv_head, packed_group)` before earlier query tiles,
                // keeping sibling head groups adjacent for L2 KV sharing when `groups > 1`.
                let want_out_range = |b: usize, q0: usize, h0: usize| -> (usize, usize) {
                    let lo = ((b * sp + q0) * hqp + h0) * hdp * 4;
                    let hi = (((b * sp + q0 + tile_toks as usize - 1) * hqp + h0 + pk as usize - 1) * hdp + hdp) * 4;
                    (lo, hi)
                };
                type ScheduledBlock = ([u32; 3], (usize, usize, usize));
                let expected_blocks: &[ScheduledBlock] = if pk == 8 {
                    &[([0, 0, 0], (0, 80, 0)), ([1, 0, 0], (0, 80, 8)), ([2, 0, 0], (1, 80, 0)), ([4, 0, 0], (0, 64, 0))]
                } else {
                    &[
                        ([0, 0, 0], (0, 64, 0)),
                        ([1, 0, 0], (0, 64, 4)),
                        ([2, 0, 0], (0, 64, 8)),
                        ([4, 0, 0], (1, 64, 0)),
                        ([2, 1, 0], (0, 32, 0)),
                    ]
                };
                for &(origin, (b, q0, h0)) in expected_blocks {
                    assert_eq!(
                        res_pk.block_store_ranges.get(&(origin, 3)).copied(),
                        Some(want_out_range(b, q0, h0)),
                        "{tag} physical CTA {origin:?} must write remapped tile (b={b}, q0={q0}, h0={h0})",
                    );
                }
                let got_o = read_f32s(&res_pk.buffers[3]);
                let mut max_err = 0.0f64;
                for b in 0..bp {
                    for h in 0..hqp {
                        let kh = h / 8;
                        for qi in 0..sp {
                            let mut scores = vec![f64::NEG_INFINITY; sp];
                            let mut mx = f64::NEG_INFINITY;
                            for ki in 0..=qi {
                                if with_spans {
                                    let bit = ((bits_pk[b * words_pk * sp + (ki / 32) * sp + qi] as u32) >> (ki % 32)) & 1;
                                    if bit == 0 || qids_pk[b * sp + qi] != kids_pk[b * sp + ki] { continue; }
                                }
                                let mut dot = 0.0f64;
                                for c in 0..hdp {
                                    let qv = f64::from(q_pk[((b * sp + qi) * hqp + h) * hdp + c]);
                                    let kv = f64::from(k_pk[((b * sp + ki) * hkvp + kh) * hdp + c]);
                                    dot += qv * kv;
                                }
                                let s = dot * sc_pk;
                                scores[ki] = s;
                                mx = mx.max(s);
                            }
                            let mut sum = 0.0f64;
                            let mut ws = vec![0.0f64; sp];
                            for ki in 0..=qi {
                                if scores[ki].is_finite() {
                                    ws[ki] = (scores[ki] - mx).exp();
                                    sum += ws[ki];
                                }
                            }
                            for c in 0..hdp {
                                let mut acc = 0.0f64;
                                for ki in 0..=qi {
                                    if ws[ki] > 0.0 {
                                        acc += (ws[ki] / sum) * f64::from(v_pk[((b * sp + ki) * hkvp + kh) * hdp + c]);
                                    }
                                }
                                let got = got_o[((b * sp + qi) * hqp + h) * hdp + c];
                                assert!(got.is_finite(), "{tag} non-finite at b={b} h={h} q={qi} c={c}");
                                max_err = max_err.max((f64::from(got) - acc).abs());
                            }
                        }
                    }
                }
                assert!(max_err < 2.5e-2, "{tag} packed causal remap O max_err={max_err}");
            }

            // Ampere `sm_80` / `sm_86` unified peak witnesses:
            // - 1-frag split K-then-V forward at `D=256` (`Sm80` `128x64 st=1` 256t & `Sm86` `64x64 st=1` 128t),
            // - `q_2frag` backward with `output_only: true` (`Sm80` `64x128 D=128 st=2` & `Sm86` `64x64 D=128 st=1`),
            //   verifying both FP64 gradient parity and exact-zero causal row-0 singleton gradients.
            let causal_fwd_o_ref = |s: usize, hd: usize, sc: f64, q: &[f32], k: &[f32], v: &[f32]| -> Vec<f64> {
                let mut out = vec![0.0f64; s * hd];
                for qi in 0..s {
                    let dots: Vec<f64> = (0..=qi)
                        .map(|ki| {
                            (0..hd).map(|c| f64::from(q[qi * hd + c]) * f64::from(k[ki * hd + c])).sum::<f64>() * sc
                        })
                        .collect();
                    let mx = dots.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = dots.iter().map(|&x| (x - mx).exp()).collect();
                    let inv = 1.0 / exps.iter().sum::<f64>();
                    for (ki, &e) in exps.iter().enumerate() {
                        let w = e * inv;
                        for c in 0..hd {
                            out[qi * hd + c] += w * f64::from(v[ki * hd + c]);
                        }
                    }
                }
                out
            };
            let (s_a, hd_a256) = (128usize, 256usize);
            let q_a256 = hash_bf16(701, s_a * hd_a256, 0.9);
            let k_a256 = hash_bf16(709, s_a * hd_a256, 0.9);
            let v_a256 = hash_bf16(719, s_a * hd_a256, 0.9);
            let sc_a256 = 1.0f64 / (hd_a256 as f64).sqrt();
            let ref_o_a256 = causal_fwd_o_ref(s_a, hd_a256, sc_a256, &q_a256, &k_a256, &v_a256);
            for (tag, sm, bq, bkv, want_t) in [
                ("sm80_d256_128x96", TargetSm::Sm80, 128u32, 96u32, 256u32),
                ("sm86_d256_64x64", TargetSm::Sm86, 64, 64, 128),
            ] {
                let sp_f = AttentionCodegenSpec {
                    target_sm: sm,
                    swizzle: SwizzleMode::None,
                    ..mk_c7(
                        format!("rime_c7_{tag}"),
                        AttentionDirection::Forward,
                        (bq, bkv, 256, 1),
                        false,
                        AttentionMask::Causal,
                        false,
                        AttentionSurface { narrow_output: true, ..surf7 },
                    )
                };
                let kf = emit_attention_ptx(&sp_f).unwrap();
                assert_eq!(kf.threads_per_block, want_t, "{tag} threads");
                let res_f = run_ptx_grid_3d(
                    &kf.ptx_text,
                    [(s_a as u32) / bq, 1, 1],
                    kf.threads_per_block,
                    kf.smem_bytes,
                    &[
                        ("ptr_q", ParamVal::Buf(0)), ("ptr_k", ParamVal::Buf(1)), ("ptr_v", ParamVal::Buf(2)),
                        ("ptr_o", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                        ("seq_q", ParamVal::U32(s_a as u32)), ("seq_kv", ParamVal::U32(s_a as u32)),
                        ("scale_log2e", ParamVal::F32((sc_a256 * log2e) as f32)),
                    ],
                    vec![
                        bf16_bytes(&q_a256), bf16_bytes(&k_a256), bf16_bytes(&v_a256),
                        vec![0xFFu8; s_a * hd_a256 * 2], nan_bytes(s_a), vec![0u8; s_a * 4],
                    ],
                );
                let got_o = read_bf16s(&res_f.buffers[3]);
                for i in 0..ref_o_a256.len() {
                    assert!(
                        got_o[i].is_finite() && (f64::from(got_o[i]) - ref_o_a256[i]).abs() < 3.5e-2,
                        "{tag} O[{i}] got={} ref={}",
                        got_o[i], ref_o_a256[i],
                    );
                }
            }

            let (s_ab, hd_ab) = (128usize, 128usize);
            let (q_ab, k_ab, v_ab, do_ab) = (
                hash_bf16(733, s_ab * hd_ab, 0.9), hash_bf16(739, s_ab * hd_ab, 0.9),
                hash_bf16(743, s_ab * hd_ab, 0.9), hash_bf16(751, s_ab * hd_ab, 0.9),
            );
            let (sc_ab, ref_lse_ab, ref_d_ab, ref_dq_ab, ref_dk_ab, ref_dv_ab) =
                causal_bwd_ref(s_ab, s_ab, hd_ab, None, &q_ab, &k_ab, &v_ab, &do_ab);
            for (tag, sm, bkv, st, want_t) in [
                ("sm80_q2f_outonly_64x128", TargetSm::Sm80, 128u32, 2u32, 256u32),
                ("sm86_q2f_st1_outonly_64x64", TargetSm::Sm86, 64, 1, 128),
            ] {
                let sp_b = AttentionCodegenSpec {
                    target_sm: sm,
                    swizzle: SwizzleMode::None,
                    ..mk_c7(
                        format!("rime_c7_{tag}"),
                        AttentionDirection::BackwardDkvDq,
                        (64, bkv, 128, st),
                        false,
                        AttentionMask::Causal,
                        false,
                        AttentionSurface { output_only: true, ..surf7 },
                    )
                };
                let kb = emit_attention_ptx(&sp_b).unwrap();
                assert_eq!(kb.threads_per_block, want_t, "{tag} threads");
                let res_b = run_ptx_grid_3d(
                    &kb.ptx_text,
                    [(s_ab as u32) / bkv, 1, 1],
                    kb.threads_per_block,
                    kb.smem_bytes,
                    &[
                        ("ptr_q", ParamVal::Buf(0)), ("ptr_k", ParamVal::Buf(1)),
                        ("ptr_v", ParamVal::Buf(2)), ("ptr_do", ParamVal::Buf(3)),
                        ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                        ("ptr_dq", ParamVal::Buf(7)), ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                        ("seq_q", ParamVal::U32(s_ab as u32)), ("seq_kv", ParamVal::U32(s_ab as u32)),
                        ("scale_log2e", ParamVal::F32((sc_ab * log2e) as f32)),
                    ],
                    vec![
                        bf16_bytes(&q_ab), bf16_bytes(&k_ab), bf16_bytes(&v_ab), bf16_bytes(&do_ab),
                        f32_bytes(&ref_lse_ab), vec![0u8; s_ab * 4], f32_bytes(&ref_d_ab),
                        vec![0u8; s_ab * hd_ab * 4], nan_bytes(s_ab * hd_ab), nan_bytes(s_ab * hd_ab),
                    ],
                );
                check_grads(tag, &res_b.buffers, [&ref_dq_ab, &ref_dk_ab, &ref_dv_ab]);
                assert!(
                    read_f32s(&res_b.buffers[7])[..hd_ab].iter().all(|&x| x == 0.0),
                    "{tag} output_only causal row 0 dQ must be exact zero",
                );
            }
            // Sm86 `64x64 st=1 D=128` 1-frag split-KV forward (49 KiB, 2 CTAs/SM) + `64x64 st=2 D=64` 4-warp
            // `q_2frag` backward (49 KiB, 2 CTAs/SM, generalized `grid.cols=2` split `dQ` + 4 rows/k-step).
            let sp_f128 = AttentionCodegenSpec {
                target_sm: TargetSm::Sm86,
                swizzle: SwizzleMode::None,
                ..mk_c7(
                    "rime_c7_sm86_split_kv_64x64_d128".into(),
                    AttentionDirection::Forward,
                    (64, 64, 128, 1),
                    false,
                    AttentionMask::Causal,
                    false,
                    AttentionSurface { narrow_output: true, ..surf7 },
                )
            };
            assert_eq!(sp_f128.mma_sync_split_kv_frags(NvidiaIsaFamily::AmpereAdaMmaSync), Some(1));
            let kf128 = emit_attention_ptx(&sp_f128).unwrap();
            assert_eq!(kf128.threads_per_block, 128);
            let res_f128 = run_ptx_grid_3d(
                &kf128.ptx_text,
                [(s_ab as u32) / 64, 1, 1],
                kf128.threads_per_block,
                kf128.smem_bytes,
                &[
                    ("ptr_q", ParamVal::Buf(0)), ("ptr_k", ParamVal::Buf(1)), ("ptr_v", ParamVal::Buf(2)),
                    ("ptr_o", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("seq_q", ParamVal::U32(s_ab as u32)), ("seq_kv", ParamVal::U32(s_ab as u32)),
                    ("scale_log2e", ParamVal::F32((sc_ab * log2e) as f32)),
                ],
                vec![
                    bf16_bytes(&q_ab), bf16_bytes(&k_ab), bf16_bytes(&v_ab),
                    vec![0xFFu8; s_ab * hd_ab * 2], nan_bytes(s_ab), vec![0u8; s_ab * 4],
                ],
            );
            let ref_o_ab = causal_fwd_o_ref(s_ab, hd_ab, sc_ab, &q_ab, &k_ab, &v_ab);
            let got_o_f128 = read_bf16s(&res_f128.buffers[3]);
            for i in 0..ref_o_ab.len() {
                assert!(
                    got_o_f128[i].is_finite() && (f64::from(got_o_f128[i]) - ref_o_ab[i]).abs() < 3.5e-2,
                    "sm86_split_kv_64x64_d128 O[{i}] got={} ref={}",
                    got_o_f128[i], ref_o_ab[i],
                );
            }
            let got_lse_f128 = read_f32s(&res_f128.buffers[4]);
            for i in 0..s_ab {
                assert!(
                    (got_lse_f128[i] - ref_lse_ab[i]).abs() < 2e-2,
                    "sm86_split_kv_64x64_d128 lse[{i}] got={} ref={}",
                    got_lse_f128[i], ref_lse_ab[i],
                );
            }

            let hd_a64 = 64usize;
            let (q_a64, k_a64, v_a64, do_a64) = (
                hash_bf16(757, s_ab * hd_a64, 0.9), hash_bf16(761, s_ab * hd_a64, 0.9),
                hash_bf16(769, s_ab * hd_a64, 0.9), hash_bf16(773, s_ab * hd_a64, 0.9),
            );
            let (sc_a64, ref_lse_a64, ref_d_a64, ref_dq_a64, ref_dk_a64, ref_dv_a64) =
                causal_bwd_ref(s_ab, s_ab, hd_a64, None, &q_a64, &k_a64, &v_a64, &do_a64);
            for (tag, bkv, st, want_t) in [
                ("sm86_q2f_64x64_st2_d64", 64u32, 2u32, 128u32),
                ("sm86_q2f_64x128_st2_d64", 128, 2, 256),
            ] {
                let sp_b64 = AttentionCodegenSpec {
                    target_sm: TargetSm::Sm86,
                    swizzle: SwizzleMode::None,
                    ..mk_c7(
                        format!("rime_c7_{tag}"),
                        AttentionDirection::BackwardDkvDq,
                        (64, bkv, 64, st),
                        false,
                        AttentionMask::Causal,
                        false,
                        AttentionSurface { output_only: true, ..surf7 },
                    )
                };
                let kb64 = emit_attention_ptx(&sp_b64).unwrap();
                assert_eq!(kb64.threads_per_block, want_t, "{tag} threads");
                let res_b64 = run_ptx_grid_3d(
                    &kb64.ptx_text,
                    [(s_ab as u32) / bkv, 1, 1],
                    kb64.threads_per_block,
                    kb64.smem_bytes,
                    &[
                        ("ptr_q", ParamVal::Buf(0)), ("ptr_k", ParamVal::Buf(1)),
                        ("ptr_v", ParamVal::Buf(2)), ("ptr_do", ParamVal::Buf(3)),
                        ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)), ("ptr_d_row", ParamVal::Buf(6)),
                        ("ptr_dq", ParamVal::Buf(7)), ("ptr_dk", ParamVal::Buf(8)), ("ptr_dv", ParamVal::Buf(9)),
                        ("seq_q", ParamVal::U32(s_ab as u32)), ("seq_kv", ParamVal::U32(s_ab as u32)),
                        ("scale_log2e", ParamVal::F32((sc_a64 * log2e) as f32)),
                    ],
                    vec![
                        bf16_bytes(&q_a64), bf16_bytes(&k_a64), bf16_bytes(&v_a64), bf16_bytes(&do_a64),
                        f32_bytes(&ref_lse_a64), vec![0u8; s_ab * 4], f32_bytes(&ref_d_a64),
                        vec![0u8; s_ab * hd_a64 * 4], nan_bytes(s_ab * hd_a64), nan_bytes(s_ab * hd_a64),
                    ],
                );
                check_grads(tag, &res_b64.buffers, [&ref_dq_a64, &ref_dk_a64, &ref_dv_a64]);
                assert!(
                    read_f32s(&res_b64.buffers[7])[..hd_a64].iter().all(|&x| x == 0.0),
                    "{tag} output_only causal row 0 dQ must be exact zero",
                );
            }
        }
    }

    /// A delta call's plan holds what it makes, so that what it emits is what it planned: a walk's tiles of queries and no
    /// `P` or `dS`, as many stages as those leave room for (two on an SM103 square of 128 keys at heads 128, and on SM120's
    /// 99 KiB at 64, where a full backward's tiles leave one), and the output's own kernel, smaller than any walk, of one
    /// stage on a forward's grid. Neither form takes 8-bit types, which its passes do not.
    fn base_plan_req() -> AttentionPlanRequest {
        AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward, dtype: MmaDType::Bf16, batch: 1, seq_q: 256, seq_kv: 256,
            num_q_heads: 8, num_kv_heads: 4, head_dim: 64, value_dim: 64, page_size: 0, mask: AttentionMask::Full,
            softcap: false, has_sinks: false, has_doc_ids: false, accurate: false, uses_pdl: false,
            requested_block_q: 0, requested_block_kv: 0, requested_stages: 0, requested_splits: 0,
            keeps_probabilities: false, staged_key_bytes: 0, values_in_key: false, makes: GRADIENTS_MADE, split_grads: false,
        }
    }

    #[test]
    fn a_delta_call_plans_what_it_makes() {
        let request = |head: u32, block: u32, makes: BackwardMakes| AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            seq_q: 512,
            seq_kv: 512,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: head,
            value_dim: head,
            requested_block_q: block,
            requested_block_kv: block,
            makes,
            ..base_plan_req()
        };
        let walk = BackwardMakes { key_grads: false, query_grads: false, bias_grads: false, delta_of_output: false, adds_query_grads: false, ordered_band: false };
        let of_output = BackwardMakes { delta_of_output: true, ..walk };
        // Deterministic walks over column groups of warps (`mma.sync`'s two of 32 rows and four of heads wider than 128,
        // Hopper's two warpgroups of such heads) add the groups' sums in order through shared memory the plan holds
        // (`bwd::emit_ordered_rows`).
        for (sm, head, block, makes, deterministic) in [
            (TargetSm::Sm103a, 128, 128, walk, false),
            (TargetSm::Sm120a, 128, 64, walk, false),
            (TargetSm::Sm120a, 128, 64, of_output, false),
            (TargetSm::Sm80, 128, 32, walk, true),
            (TargetSm::Sm86, 256, 32, walk, true),
            // Hopper's warpgroups each a column group of a wide head's 64 rows, in one walk of a delta call's queries.
            (TargetSm::Sm90a, 256, 64, walk, true),
        ] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let plan = derive_attention_plan(request(head, block, makes), facts).unwrap_or_else(|e| panic!("{sm:?} {head}: {e:?}"));
            if makes == walk {
                assert!(plan.uses_tensor_core, "{sm:?} {head}: product-walk delta uses tensor cores");
                assert_eq!(plan.stages, 2, "{sm:?} {head}: a delta walk's stages");
            } else {
                let own = output_delta_resources(facts.family, MmaDType::Bf16, plan.block_q, plan.block_kv, head, false, false).unwrap();
                assert!(!plan.uses_tensor_core, "{sm:?} {head}: default zero-SMEM output delta does not use tensor cores");
                assert_eq!(own.smem_bytes, 0, "{sm:?} {head}: default output delta uses zero SMEM");
                assert_eq!(plan.smem_bytes, own.smem_bytes, "{sm:?} {head}: the output delta's own kernel");
                assert_eq!(plan.stages, 1, "{sm:?} {head}: the output delta's kernel has no ring");
                let acc_req = AttentionPlanRequest { accurate: true, ..request(head, block, makes) };
                let acc_plan = derive_attention_plan(acc_req, facts).unwrap();
                assert!(acc_plan.uses_tensor_core, "{sm:?} {head}: accurate output delta uses tensor cores");
                let acc = output_delta_resources(facts.family, MmaDType::Bf16, plan.block_q, plan.block_kv, head, false, true).unwrap();
                assert!(acc.smem_bytes > 0, "{sm:?} {head}: accurate output delta keeps tile SMEM");
            }
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_delta_{head}"),
                target_sm: sm,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: plan.block_q,
                block_kv: plan.block_kv,
                head_dim: head,
                value_dim: head,
                stages: plan.stages,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle: plan.swizzle,
                surface: AttentionSurface { delta: true, delta_products: makes == walk, dq_only: true, deterministic, ..AttentionSurface::default() },
                kv_splits: 1,
                packed_heads: 1,
            };
            let kernel = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("{sm:?} {head}: {e}"));
            assert_eq!(kernel.smem_bytes, plan.smem_bytes, "{sm:?} {head}: the shared memory planned is what it takes");
        }
        // 1024 batch rows of 64 query heads pass the 65535 rows of the forward's grid that the output delta takes, though
        // those of their 8 key heads would fit a backward's; 1023 rows fit.
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let wide = AttentionPlanRequest { batch: 1024, num_q_heads: 64, num_kv_heads: 8, seq_q: 64, seq_kv: 64, ..request(64, 64, of_output) };
        assert_eq!(derive_attention_plan(wide, b200).unwrap_err(), AttentionPlanError::InvalidDimensions);
        assert!(derive_attention_plan(AttentionPlanRequest { batch: 1023, ..wide }, b200).is_ok());
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for makes in [walk, of_output] {
            let fp8 = AttentionPlanRequest { dtype: MmaDType::F8E4M3, ..request(128, 128, makes) };
            assert_eq!(derive_attention_plan(fp8, b300).unwrap_err(), AttentionPlanError::UnsupportedDTypeOnTarget);
        }
        // Two-pass key walks (`query_grads = false`, making `key_grads` or `bias_grads`) are gradient passes, not deltas:
        // they must remain legal at `F8E4M3` on `sm_103a`.
        for makes in [
            BackwardMakes { key_grads: true, ..walk },
            BackwardMakes { bias_grads: true, ..walk },
        ] {
            let fp8 = AttentionPlanRequest { dtype: MmaDType::F8E4M3, ..request(128, 128, makes) };
            assert!(
                derive_attention_plan(fp8, b300).is_ok(),
                "two-pass key walk {makes:?} must accept F8E4M3 on sm_103a"
            );
        }
    }

    #[test]
    fn short_windows_emit_on_every_family() {
        use crate::codegen::reduction::ReductionIoDType;

        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for window_size in [1, 40, 64, 100] {
                let request = |kind, num_kv_heads, seq_q| AttentionPlanRequest {
                    kind,
                    seq_q,
                    num_kv_heads,
                    mask: AttentionMask::SlidingWindow { window_size },
                    ..base_plan_req()
                };
                let emitted = |what: &str, kernel: Result<GeneratedKernel, EmitError<AttentionPlanError>>| {
                    kernel.unwrap_or_else(|e| panic!("{what} with a window of {window_size} on {sm}: {e}"));
                };
                for (kind, direction) in [
                    (AttentionScheduleKind::PrefillForward, AttentionDirection::Forward),
                    (AttentionScheduleKind::PrefillBackward, AttentionDirection::BackwardDkvDq),
                ] {
                    let plan = derive_attention_plan(request(kind, 8, 256), facts).unwrap();
                    let spec = AttentionCodegenSpec {
                        symbol: format!("rime_attn_window_{window_size}"),
                        target_sm: sm,
                        direction,
                        dtype: MmaDType::Bf16,
                        block_q: plan.block_q,
                        block_kv: plan.block_kv,
                        head_dim: plan.head_dim,
                        value_dim: plan.head_dim,
                        stages: plan.stages,
                        cluster_ctas: plan.cluster_ctas,
                        allow_nonportable_cluster: false,
                        uses_cta_group_2: plan.uses_cta_group_2,
                        uses_pdl: false,
                        mask: AttentionMask::SlidingWindow { window_size },
                        softcap: false,
                        gqa_ratio: plan.gqa_ratio,
                        swizzle: plan.swizzle,
                        surface: Default::default(),
                        kv_splits: 1,
                        packed_heads: 1,
                    };
                    emitted(kind.tag(), emit_attention_ptx(&spec));
                    if window_size <= 40 && sm == TargetSm::Sm100a && direction == AttentionDirection::BackwardDkvDq {
                        // Match the available storage. Narrow heads
                        // have room for two independent K/V slots,
                        // wide heads for two K slots and a single V.
                        for (head_dim, block_q, stages) in [(64, 64, 2), (128, 128, 2), (256, 128, 1)] {
                            let mut pass = AttentionCodegenSpec {
                                head_dim, value_dim: head_dim, block_q, block_kv: 64, stages,
                                surface: AttentionSurface { deterministic: true, output_only: true, ..spec.surface },
                                ..spec.clone()
                            };
                            for pass_kind in [AttentionDirection::BackwardDq, AttentionDirection::BackwardDkvDq] {
                                pass.direction = pass_kind;
                                emitted(&format!("{pass_kind:?} d={head_dim}"), emit_attention_ptx(&pass));
                            }
                        }
                    }
                }
                // Tiles that a window leaves fewer tiles of keys than their stages, their scores ahead or two.
                let tiles: &[[u32; 3]] = match sm {
                    TargetSm::Sm100a => &[[128, 128, 2], [256, 128, 2], [128, 64, 3], [256, 64, 4]],
                    TargetSm::Sm90a => &[[128, 128, 2], [128, 64, 3]],
                    _ => &[],
                };
                for &[block_q, block_kv, stages] in tiles {
                    let spec = AttentionCodegenSpec {
                        symbol: format!("rime_attn_window_{window_size}_{block_q}_{block_kv}_{stages}"),
                        target_sm: sm,
                        direction: AttentionDirection::Forward,
                        dtype: MmaDType::Bf16,
                        block_q,
                        block_kv,
                        head_dim: 64,
                        value_dim: 64,
                        stages,
                        cluster_ctas: 1,
                        allow_nonportable_cluster: false,
                        uses_cta_group_2: false,
                        uses_pdl: false,
                        mask: AttentionMask::SlidingWindow { window_size },
                        softcap: false,
                        gqa_ratio: 1,
                        swizzle: SwizzleMode::B128,
                        surface: Default::default(),
                        kv_splits: 1,
                        packed_heads: 1,
                    };
                    emitted("prefill_fwd", emit_attention_ptx(&spec));
                }
                let io_dtype = ReductionIoDType::Bf16;
                let decode = |kind| FlashDecodeSpec {
                    target_sm: sm,
                    io_dtype,
                    req: request(kind, 1, 1),
                    kv_head_major_pages: false,
                    has_spans: false,
                };
                emitted("direct decode", emit_flash_decode_direct_ptx(decode(AttentionScheduleKind::DecodeDirect)));
                emitted("split decode", emit_flash_decode_split_kv_ptx(decode(AttentionScheduleKind::DecodeSplitKv)));
            }
        }
    }

    /// Absorbed MLA on Hopper: a CTA scores each 64 queries once and takes both parts of the values, a warpgroup each beside
    /// the loader, the first part's also scoring (384 threads), on a grid of the heads alone; a tile of 128 rows, whose five
    /// warpgroups' registers would not hold a part's output, keeps a CTA for each part.
    #[test]
    fn hopper_mla_scores_once_for_every_part_of_its_values() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let req = AttentionPlanRequest {
            seq_q: 1024,
            seq_kv: 1024,
            num_q_heads: 16,
            num_kv_heads: 1,
            head_dim: 576,
            value_dim: 512,
            mask: AttentionMask::Causal,
            values_in_key: true,
            ..base_plan_req()
        };
        let plan = derive_attention_plan(req, h100).unwrap();
        assert_eq!((plan.block_q, plan.threads_per_block), (64, 384));
        let spec = |block_q: u32, block_kv: u32, stages: u32| AttentionCodegenSpec {
            symbol: "hopper_mla".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q,
            block_kv,
            head_dim: 576,
            value_dim: 512,
            stages,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 16,
            swizzle: plan.swizzle,
            surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: 16, values_in_key: true, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        };
        let one = emit_attention_ptx(&spec(plan.block_q, plan.block_kv, plan.stages)).unwrap();
        assert_eq!(one.threads_per_block, 384);
        assert_eq!(one.formal_abi.grid_rules[2], crate::codegen::abi::GridDimRule::Fixed(16));
        let rows = derive_attention_plan(AttentionPlanRequest { requested_block_q: 128, ..req }, h100).unwrap();
        let parted = emit_attention_ptx(&spec(rows.block_q, rows.block_kv, rows.stages)).unwrap();
        assert_eq!(parted.formal_abi.grid_rules[2], crate::codegen::abi::GridDimRule::Fixed(32));
    }

    #[test]
    fn backward_attention_rejects_clusters() {
        let clustered = AttentionCodegenSpec {
            symbol: "hopper_attn_bwd_cluster".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        assert!(emit_attention_ptx(&clustered).is_err());
    }

    #[test]
    fn stage4_attention_planner_decode_paged_split_merge_emit_cleanly() {
        use crate::codegen::reduction::ReductionIoDType;

        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let dec_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeSplitKv,
            batch: 2,
            seq_q: 1,
            seq_kv: 8192,
            num_q_heads: 32,
            num_kv_heads: 4,
            head_dim: 192, // MLA asymmetric D_qk != D_v
            value_dim: 128,
            page_size: 16,
            mask: AttentionMask::SlidingWindow { window_size: 4096 },
            softcap: true,
            uses_pdl: true,
            ..base_plan_req()
        };
        let p_dec = derive_attention_plan(dec_req, b300).unwrap();
        // A split call's sinks join at its merge, on the forward and the vector kernels alike.
        for planned in [derive_attention_plan, derive_vector_decode_plan] {
            assert_eq!(planned(AttentionPlanRequest { has_sinks: true, ..dec_req }, b300).unwrap_err(), AttentionPlanError::InvalidSplitCount);
        }
        assert_eq!(p_dec.gqa_ratio, 8);
        assert!(p_dec.gqa_packed_q);
        assert!(p_dec.kv_splits >= 8);
        assert_eq!(p_dec.page_size, 16);

        // Unaligned page size must reject cleanly.
        assert_eq!(
            validate_paged_kv_alignment(24, 32).unwrap_err(),
            AttentionPlanError::InvalidPageAlignment
        );
        // Invalid GQA ratio and u16 overflow must reject cleanly.
        assert_eq!(
            derive_attention_gqa_ratio(30, 8).unwrap_err(),
            AttentionPlanError::InvalidGqaRatio
        );
        assert_eq!(
            derive_attention_gqa_ratio(65536, 8).unwrap_err(),
            AttentionPlanError::InvalidGqaRatio
        );
        // Unsupported overrides and feature/kind mismatches must reject instead of silently dropping.
        assert_eq!(
            derive_attention_plan(AttentionPlanRequest { has_doc_ids: true, ..dec_req }, b300).unwrap_err(),
            AttentionPlanError::TileUnsupportedOnFamily
        );
        // The vector kernels' ring is their own; the forward takes the stages asked for.
        assert_eq!(
            derive_vector_decode_plan(AttentionPlanRequest { requested_stages: 2, ..dec_req }, b300).unwrap_err(),
            AttentionPlanError::TileUnsupportedOnFamily
        );
        assert_eq!(derive_attention_plan(AttentionPlanRequest { requested_stages: 2, ..dec_req }, b300).unwrap().stages, 2);
        // A prefill backward of heads 256 wide gives each tile of keys two CTAs, `dV` in one and `dK` with `dQ` in the
        // other, as the 768 columns of all three pass a CTA's 512; its queries and output gradients then fit shared memory
        // one stage at a time.
        let wide = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            head_dim: 256,
            value_dim: 256,
            mask: AttentionMask::Causal,
            requested_block_q: 64,
            requested_block_kv: 128,
            requested_stages: 1,
            ..base_plan_req()
        };
        let wide_plan = derive_attention_plan(wide, b300).unwrap();
        assert_eq!((wide_plan.tmem_columns, wide_plan.stages), (512, 1));
        assert_eq!(
            derive_attention_plan(AttentionPlanRequest { requested_stages: 2, ..wide }, b300).unwrap_err(),
            AttentionPlanError::SmemBudgetExceeded
        );
        // IO/request dtype mismatch must reject cleanly.
        assert_eq!(
            emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::F16,
                req: dec_req, // req.dtype is Bf16
                kv_head_major_pages: false,
                has_spans: false,
            })
            .unwrap_err(),
            AttentionPlanError::UnsupportedDTypeOnTarget.into()
        );

        // Exact planner-to-emitter parity across ALL 4 NVIDIA families for Prefill Forward/Backward,
        // Decode Split/Merge, and QSA Forward/Backward.
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let pdl = !matches!(sm, TargetSm::Sm80);
            let hw = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (kind, dir) in [
                (AttentionScheduleKind::PrefillForward, AttentionDirection::Forward),
                (AttentionScheduleKind::PrefillBackward, AttentionDirection::BackwardDkvDq),
            ] {
                let pre_req = AttentionPlanRequest {
                    kind,
                    mask: AttentionMask::Causal,
                    uses_pdl: pdl,
                    ..base_plan_req()
                };
                let pre_plan = derive_attention_plan(pre_req, hw).unwrap();
                let pre_spec = AttentionCodegenSpec {
                    symbol: format!("rime_pre_{}_{}", kind.tag(), sm.ptx_arch_name().unwrap()),
                    target_sm: sm,
                    direction: dir,
                    dtype: pre_req.dtype,
                    block_q: pre_plan.block_q,
                    block_kv: pre_plan.block_kv,
                    head_dim: pre_plan.head_dim,
                    value_dim: pre_plan.head_dim,
                    stages: pre_plan.stages,
                    cluster_ctas: pre_plan.cluster_ctas,
                    allow_nonportable_cluster: false,
                    uses_cta_group_2: pre_plan.uses_cta_group_2,
                    uses_pdl: pre_req.uses_pdl,
                    mask: pre_req.mask,
                    softcap: pre_req.softcap,
                    gqa_ratio: pre_plan.gqa_ratio,
                    swizzle: pre_plan.swizzle,
                    surface: Default::default(),
                    kv_splits: 1,
                    packed_heads: 1,
                };
                let pre_gen = emit_attention_ptx(&pre_spec).unwrap();
                let (expected_smem, expected_tmem, expected_threads) = if dir == AttentionDirection::BackwardDkvDq {
                    if let Some(kf_smem) = bwd::blackwell_bwd_keys_first_for(&pre_spec, hw.max_smem_bytes) {
                        (kf_smem, 512, 512)
                    } else {
                        let tmem = blackwell_bwd_wide_tmem(
                            pre_plan.family,
                            false,
                            pre_plan.uses_cta_group_2,
                            pre_plan.block_kv,
                            pre_plan.head_dim,
                            pre_plan.value_dim,
                            true,
                            false,
                            false,
                            false,
                            true,
                            pre_plan.tmem_columns,
                            pre_plan.smem_bytes,
                            hw.max_smem_bytes,
                        );
                        let smem = blackwell_bwd_asym_q_ring(
                            pre_plan.family,
                            false,
                            pre_plan.uses_cta_group_2,
                            pre_req.dtype,
                            pre_plan.block_q,
                            pre_plan.block_kv,
                            pre_plan.head_dim,
                            pre_plan.value_dim,
                            pre_plan.stages,
                            true,
                            true,
                            false,
                            false,
                            false,
                            false,
                            true,
                            tmem,
                            pre_plan.smem_bytes,
                            hw.max_smem_bytes,
                        )
                        .unwrap_or(pre_plan.smem_bytes);
                        (smem, tmem, pre_plan.threads_per_block)
                    }
                } else {
                    let choice = blackwell_fwd_choice(pre_spec.blackwell_fwd_input(
                        pre_plan.family,
                        1,
                        pre_plan.threads_per_block,
                        hw,
                    ));
                    (
                        choice.map_or(pre_plan.smem_bytes, |c| c.smem_bytes),
                        pre_plan.tmem_columns,
                        choice.map_or(pre_plan.threads_per_block, |c| c.threads_per_block),
                    )
                };
                assert_eq!(pre_gen.smem_bytes, expected_smem);
                assert_eq!(pre_gen.tmem_columns, expected_tmem);
                assert_eq!(pre_gen.threads_per_block, expected_threads);
            }
            let split_req = AttentionPlanRequest { uses_pdl: pdl, ..dec_req };
            let split_plan = derive_vector_decode_plan(split_req, hw).unwrap();
            let split_k = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: split_req,
                kv_head_major_pages: false,
                has_spans: false,
            })
            .unwrap();
            assert_eq!(split_k.smem_bytes, split_plan.smem_bytes);
            assert_eq!(
                split_k.formal_abi.arg_specs[0].dims[2],
                crate::codegen::abi::DimConstraint::Fixed(32)
            );
            assert_eq!(
                split_k.formal_abi.ret_specs[0].dims[0],
                crate::codegen::abi::DimConstraint::MulDivArgDim { arg: 0, dim: 0, mul: 32, div: 1 }
            );

            let merge_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeMerge,
                uses_pdl: pdl,
                ..dec_req
            };
            let merge_k = emit_decode_merge_ptx(merge_of(sm, ReductionIoDType::Bf16, merge_req)).unwrap();
            assert_eq!(
                merge_k.formal_abi.arg_specs[0].dims[3],
                crate::codegen::abi::DimConstraint::Fixed(128)
            );
        }

        // Distinct masks, head dims, KV heads, and accurate modes must produce distinct symbols.
        let sym_a = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            req: dec_req,
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap()
        .module
        .kernels[0]
        .name
        .clone();
        let sym_b = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest { mask: AttentionMask::Causal, ..dec_req },
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap()
        .module
        .kernels[0]
        .name
        .clone();
        let sym_c = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest { accurate: true, ..dec_req },
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap()
        .module
        .kernels[0]
        .name
        .clone();
        assert_ne!(sym_a, sym_b);
        assert_ne!(sym_a, sym_c);

        // CUDA grid-legality for large B=1024, Hq=64, Sq=Skv=8, D=64 on Decode.
        let big_dec = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeSplitKv,
                batch: 1024,
                seq_q: 8,
                seq_kv: 8,
                num_q_heads: 64,
                num_kv_heads: 64,
                mask: AttentionMask::Causal,
                ..base_plan_req()
            },
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        // Grid = (B*Hkv=65536, splits=1, Sq=8) -> large product lives on grid.x (<= 2^31 - 1).
        assert_eq!(
            big_dec.formal_abi.grid_rules,
            [
                crate::codegen::abi::GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: 64 },
                crate::codegen::abi::GridDimRule::Fixed(1),
                crate::codegen::abi::GridDimRule::EqArgDim { arg: 0, dim: 1 },
            ]
        );

        // Absorbed MLA `Dqk=576 (512+64), Dv=512` on sm_103a decodes on the forward's tensor cores, each CTA a part of
        // 256 of the values (`value_parts`) read from its keys' tile, within shared memory; the vector kernel's KV-once
        // GQA packing stages all 8 query heads in SMEM (`128 + 8 * (576 + 512) * 4 = 34944 B`).
        let mla = AttentionPlanRequest { head_dim: 576, value_dim: 512, values_in_key: true, ..dec_req };
        let mla576_fwd = derive_attention_plan(mla, b300).unwrap();
        assert!(mla576_fwd.uses_tensor_core);
        assert_eq!(value_parts(false, mla576_fwd.value_dim), 2);
        assert!(mla576_fwd.smem_bytes <= b300.max_smem_bytes);
        let mla576_dec = derive_vector_decode_plan(mla, b300).unwrap();
        assert_eq!(mla576_dec.gqa_group_tile, 8);
        assert!(!mla576_dec.uses_tensor_core);
        assert_eq!(mla576_dec.smem_bytes, 34_944);
        // A forward's parts of the value head sit beside its heads on the grid's third axis, and `[BH, S, D]`'s rows are
        // the batch rows' heads: 512 rows of 64 heads, two parts each, plan; values in the keys are no wider than them.
        let wide = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            batch: 512,
            seq_q: 16,
            seq_kv: 16,
            num_q_heads: 64,
            num_kv_heads: 64,
            page_size: 0,
            mask: AttentionMask::Full,
            uses_pdl: false,
            ..mla
        };
        assert!(derive_attention_plan(wide, b300).is_ok());
        let narrow_keys = AttentionPlanRequest { head_dim: 128, ..wide };
        assert!(matches!(derive_attention_plan(narrow_keys, b300), Err(AttentionPlanError::InvalidDimensions)));
        // Heads 640 wide (512 and 128 of rope), values 512, whose queries leave no tile of keys room in 99 KiB (sm_86),
        // decode on the vector kernels; Hopper's 227 KiB hold a tile of the forward.
        let mla640 = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeDirect,
            batch: 1,
            num_q_heads: 8,
            num_kv_heads: 1,
            head_dim: 640,
            value_dim: 512,
            page_size: 0,
            mask: AttentionMask::Full,
            softcap: false,
            uses_pdl: false,
            ..dec_req
        };
        // Keys asked for 16 at a time route alike, the vector kernels taking them as asked.
        for (sm, on_forward) in [(TargetSm::Sm86, false), (TargetSm::Sm90a, true)] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for requested_block_kv in [0, 16] {
                let req = AttentionPlanRequest { requested_block_kv, ..mla640 };
                assert_eq!(decode_runs_on_forward(req, facts, 8), on_forward, "{sm:?} {requested_block_kv}");
                assert_eq!(derive_attention_plan(req, facts).unwrap().uses_tensor_core, on_forward, "{sm:?} {requested_block_kv}");
            }
        }

        // Auto prefill tile/stage selection on tight-SMEM sm_89 (L4, 99 KiB) for D=192 BF16:
        // auto picks (64, 32, 2) = 74752 B; explicit block_kv=64 auto-falls back to stages=1;
        // explicit (64, 64, 2) rejects SmemBudgetExceeded without silently overriding.
        let l4 = NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap();
        let l4_base = AttentionPlanRequest {
            batch: 2,
            head_dim: 192,
            value_dim: 192,
            mask: AttentionMask::Causal,
            ..base_plan_req()
        };
        let l4_auto = derive_attention_plan(l4_base, l4).unwrap();
        assert_eq!((l4_auto.block_q, l4_auto.block_kv, l4_auto.stages), (64, 32, 2));
        assert_eq!(l4_auto.smem_bytes, 74_752);
        let l4_emitted = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "rime_l4_d192_auto".into(),
            target_sm: TargetSm::Sm89,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: l4_auto.block_q,
            block_kv: l4_auto.block_kv,
            head_dim: l4_auto.head_dim,
            value_dim: l4_auto.head_dim,
            stages: l4_auto.stages,
            cluster_ctas: l4_auto.cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: l4_auto.uses_cta_group_2,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: l4_auto.gqa_ratio,
            swizzle: l4_auto.swizzle,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        })
        .unwrap();
        assert_eq!(l4_emitted.smem_bytes, l4_auto.smem_bytes);
        let l4_pin_kv = derive_attention_plan(
            AttentionPlanRequest { requested_block_kv: 64, ..l4_base },
            l4,
        )
        .unwrap();
        assert_eq!((l4_pin_kv.block_q, l4_pin_kv.block_kv, l4_pin_kv.stages), (64, 64, 1));
        assert_eq!(
            derive_attention_plan(
                AttentionPlanRequest { requested_block_kv: 64, requested_stages: 2, ..l4_base },
                l4,
            )
            .unwrap_err(),
            AttentionPlanError::SmemBudgetExceeded
        );

        // Default-mode 16-bit softcap (`accurate=false`) keeps fast `tanh.approx.f32` (zero `div.rn.f32`),
        // while FP32 decode and FP32 `precision="highest"` prefill use exact hybrid `tanhf` (no `tanh.approx.f32`),
        // and prefill backward softcap uses the shared `4*e/(1+e)^2` derivative (no `1 - tanh^2`).
        let fast_dec = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest { accurate: false, softcap: true, ..dec_req },
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        assert!(
            fast_dec.ptx_text.contains("tanh.approx.f32") && !fast_dec.ptx_text.contains("div.rn.f32"),
            "fast default BF16 decode must keep tanh.approx.f32 and avoid div.rn.f32"
        );
        let f32_dec = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm80,
            io_dtype: ReductionIoDType::F32,
            req: AttentionPlanRequest { dtype: MmaDType::Tf32, accurate: false, softcap: true, uses_pdl: false, ..dec_req },
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        assert!(
            !f32_dec.ptx_text.contains("tanh.approx.f32") && f32_dec.ptx_text.contains("div.rn.f32"),
            "FP32 decode softcap must use exact hybrid tanhf (no tanh.approx.f32)"
        );
        let f32_high_fwd = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "rime_fwd_f32_highest_softcap".into(),
            target_sm: TargetSm::Sm80,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Tf32,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface { highest: true, ..Default::default() },
            kv_splits: 1,
            packed_heads: 1,
        })
        .unwrap();
        assert!(
            !f32_high_fwd.ptx_text.contains("tanh.approx.f32") && f32_high_fwd.ptx_text.contains("div.rn.f32"),
            "FP32 highest prefill forward softcap must use exact hybrid tanhf"
        );
        let bwd_cap = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "rime_bwd_softcap_sech2".into(),
            target_sm: TargetSm::Sm100a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        })
        .unwrap();
        assert!(bwd_cap.ptx_text.contains("0fc038aa3b") && !bwd_cap.ptx_text.contains("sub.f32 %f_dcap, 0f3f800000"));
    }

    /// Behavioral float64 `ptx_eval` proof for Blackwell `D=256` attention backward:
    /// (a) `split_bf16_128` `dK` zero-bubble `buf_q <-> buf_do` ping-pong + `dV` mid-softmax TMEM
    ///     double-buffered `S_0`/`S_1` across `tiles = 1, 2, 3`, GQA=2, asymmetric `(D=256, Dv=208)`,
    ///     and multi-chunk `skip_bits` (`even -> empty -> odd -> single` chunks) + `spans.ids`
    ///     (uniform-doc tile + mixed-doc edge tile) + nonzero `lse_tail`,
    /// (b) `BackwardDq` `D=256` `stages=2` TMEM `dS` (`64x64`, both BF16 `dO` and FP32 `split_grads` `dO`,
    ///     plus multi-chunk `skip_bits` + `spans.ids` + nonzero `lse_tail`) and `128x64` `dq_asym_staged`,
    /// (c) `cost.rs` default selection of `128x64` `split_bf16_128` and `BackwardDq` `stages=2`/`dq_asym`,
    /// (d) `ptxas` zero-spill (`0 B` frame/stack) certification on `sm_103a` under `DEW_PTXAS`.
    #[test]
    fn behavioral_witness_blackwell_d256_split_128_pingpong_and_dq_tmem_ds_vs_f64() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid_3d, s32_bytes,
        };

        let rbf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let log2e = std::f64::consts::LOG2_E;
        let fill = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|i| rbf16((((i * 17 + seed * 13 + 3) % 23) as f32 - 11.0) * scale)).collect()
        };
        let tma_16 = |buf: usize, batches: usize, rows: usize, cols: usize, box_rows: u32| {
            let swz = effective_local_swizzle(MmaDType::Bf16, cols as u32, SwizzleMode::B128);
            let box_cols = crate::codegen::tma::tma_atom_bytes(MmaDType::Bf16, swz, cols as u32) / 2;
            ParamVal::Tma3d {
                buf,
                batches: batches as u32,
                rows: rows as u32,
                cols: cols as u32,
                box_rows,
                box_cols,
                elem_bytes: 2,
            }
        };
        let tma_32 = |buf: usize, batches: usize, rows: usize, cols: usize, box_rows: u32| {
            let swz = effective_local_swizzle(MmaDType::Tf32, cols as u32, SwizzleMode::B128);
            let box_cols = crate::codegen::tma::tma_atom_bytes(MmaDType::Tf32, swz, cols as u32) / 4;
            ParamVal::Tma3d {
                buf,
                batches: batches as u32,
                rows: rows as u32,
                cols: cols as u32,
                box_rows,
                box_cols,
                elem_bytes: 4,
            }
        };

        // --- (a) `split_bf16_128` dK ping-pong + dV TMEM double-buf S across tiles=1, 2, 3 & GQA/asym ---
        for &(sq, skv, hq, hkv, hd, vd, mask) in &[
            (100usize, 64usize, 1usize, 1usize, 256usize, 256usize, AttentionMask::Full),
            (200, 64, 1, 1, 256, 256, AttentionMask::Causal),
            (300, 64, 1, 1, 256, 256, AttentionMask::Full),
            (300, 64, 2, 1, 256, 208, AttentionMask::Causal),
        ] {
            let gqa = hq / hkv;
            let scale = 1.0 / (hd as f64).sqrt();
            let scale_log2e = (scale * log2e) as f32;
            let q = fill(hq * sq * hd, 1, 0.04);
            let k = fill(hkv * skv * hd, 2, 0.04);
            let v = fill(hkv * skv * vd, 3, 0.05);
            let d_o = fill(hq * sq * vd, 4, 0.05);

            let mut lse = vec![0.0f32; hq * sq];
            let mut lse_tail = vec![0.0f32; hq * sq];
            let mut d_row = vec![0.0f32; hq * sq];
            let mut ref_dk = vec![0.0f64; hkv * skv * hd];
            let mut ref_dv = vec![0.0f64; hkv * skv * vd];
            for h in 0..hq {
                let kh = h / gqa;
                for qi in 0..sq {
                    let mut logits = vec![f64::NEG_INFINITY; skv];
                    let mut peak = f64::NEG_INFINITY;
                    for ki in 0..skv {
                        if matches!(mask, AttentionMask::Causal) && ki > qi {
                            continue;
                        }
                        let mut acc = 0.0f64;
                        for d in 0..hd {
                            acc += f64::from(q[(h * sq + qi) * hd + d]) * f64::from(k[(kh * skv + ki) * hd + d]);
                        }
                        let s = acc * scale;
                        logits[ki] = s;
                        peak = peak.max(s);
                    }
                    let sum_e: f64 = logits.iter().map(|&s| if s.is_finite() { (s - peak).exp() } else { 0.0 }).sum();
                    let lse2 = (peak + sum_e.ln()) * log2e;
                    let tail = 0.0625 * ((qi % 5) as f64 - 2.0);
                    lse[h * sq + qi] = (lse2 - tail) as f32;
                    lse_tail[h * sq + qi] = tail as f32;
                    let mut out_row = vec![0.0f64; vd];
                    let mut probs = vec![0.0f64; skv];
                    for ki in 0..skv {
                        if logits[ki].is_finite() {
                            let p = (logits[ki] - peak).exp() / sum_e;
                            probs[ki] = p;
                            for d in 0..vd {
                                out_row[d] += p * f64::from(v[(kh * skv + ki) * vd + d]);
                            }
                        }
                    }
                    let mut d_val = 0.0f64;
                    for d in 0..vd {
                        d_val += out_row[d] * f64::from(d_o[(h * sq + qi) * vd + d]);
                    }
                    d_row[h * sq + qi] = d_val as f32;
                    for ki in 0..skv {
                        let p = probs[ki];
                        if p == 0.0 {
                            continue;
                        }
                        let mut dp = 0.0f64;
                        for d in 0..vd {
                            dp += f64::from(d_o[(h * sq + qi) * vd + d]) * f64::from(v[(kh * skv + ki) * vd + d]);
                        }
                        let ds = p * (dp - d_val) * scale;
                        for d in 0..hd {
                            ref_dk[(kh * skv + ki) * hd + d] += ds * f64::from(q[(h * sq + qi) * hd + d]);
                        }
                        for d in 0..vd {
                            ref_dv[(kh * skv + ki) * vd + d] += p * f64::from(d_o[(h * sq + qi) * vd + d]);
                        }
                    }
                }
            }

            let dkv_spec = AttentionCodegenSpec {
                symbol: format!("rime_test_s128_sq{sq}_dv{vd}"),
                target_sm: TargetSm::Sm103a,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 128,
                block_kv: 64,
                head_dim: hd as u32,
                value_dim: vd as u32,
                stages: 1,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask,
                softcap: false,
                gqa_ratio: gqa as u32,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface { heads: hq as u32, deterministic: true, ..AttentionSurface::default() },
                kv_splits: 1,
                packed_heads: 1,
            };
            let dkv_k = emit_attention_ptx(&dkv_spec).unwrap_or_else(|e| panic!("emit s128 sq={sq}: {e}"));
            assert!(dkv_k.smem_bytes <= 230_400, "s128 smem {}", dkv_k.smem_bytes);
            assert_eq!(dkv_k.tmem_columns, 512);
            let dkv_res = run_ptx_grid_3d(
                &dkv_k.ptx_text,
                [2 * skv.div_ceil(64) as u32, hkv as u32, 1],
                dkv_k.threads_per_block,
                dkv_k.smem_bytes,
                &[
                    ("tmap_q", tma_16(0, hq, sq, hd, 128)),
                    ("tmap_k", tma_16(1, hkv, skv, hd, 64)),
                    ("tmap_v", tma_16(2, hkv, skv, vd, 64)),
                    ("tmap_do", tma_16(3, hq, sq, vd, 128)),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dk", ParamVal::Buf(7)),
                    ("ptr_dv", ParamVal::Buf(8)),
                    ("seq_q", ParamVal::U32(sq as u32)),
                    ("seq_kv", ParamVal::U32(skv as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                ],
                vec![
                    bf16_bytes(&q),
                    bf16_bytes(&k),
                    bf16_bytes(&v),
                    bf16_bytes(&d_o),
                    f32_bytes(&lse),
                    f32_bytes(&lse_tail),
                    f32_bytes(&d_row),
                    vec![0xAAu8; hkv * skv * hd * 4],
                    vec![0xAAu8; hkv * skv * vd * 4],
                ],
            );
            let got_dk = read_f32s(&dkv_res.buffers[7]);
            let got_dv = read_f32s(&dkv_res.buffers[8]);
            for (name, got, want) in [("dK", &got_dk, &ref_dk), ("dV", &got_dv, &ref_dv)] {
                for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    let err = (f64::from(g) - w).abs();
                    assert!(
                        err < 2e-2 * w.abs().max(1.0),
                        "s128 sq={sq} dv={vd} {name}[{i}] got={g} ref={w} err={err}"
                    );
                }
            }
        }

        // --- (a2) `split_bf16_128` multi-chunk `skip_bits` (chunks: 2 -> 0 -> 3 -> 1) + `spans.ids` + `lse_tail` ---
        {
            let (sq, skv, d) = (12_800usize, 128usize, 256usize);
            let key_words = skv.div_ceil(32);
            let active_tiles: &[usize] = &[0, 3, 64, 67, 70, 97];
            let scale = 1.0 / (d as f64).sqrt();
            let scale_log2e = (scale * log2e) as f32;
            let mut q = vec![0.0f32; sq * d];
            let mut d_o = vec![0.0f32; sq * d];
            let k = fill(skv * d, 5, 0.04);
            let v = fill(skv * d, 6, 0.05);
            let span_start = vec![0i32; sq];
            let span_end = vec![skv as i32; sq];
            let key_ids: Vec<i32> = (0..skv).map(|ki| if ki < 96 { 1 } else { 2 }).collect();
            let mut query_ids = vec![1i32; sq];
            let mut key_bits = vec![0i32; key_words * sq];
            let mut lse = vec![0.0f32; sq];
            let mut lse_tail = vec![0.0f32; sq];
            let mut d_row = vec![0.0f32; sq];
            let mut ref_dk = vec![0.0f64; skv * d];
            let mut ref_dv = vec![0.0f64; skv * d];

            for (t_idx, &tile) in active_tiles.iter().enumerate() {
                for row in 0..128usize {
                    let qi = tile * 128 + row;
                    query_ids[qi] = if (row + t_idx) % 3 == 0 { 2 } else { 1 };
                    for j in 0..d {
                        q[qi * d + j] = rbf16((((qi * 11 + j * 7 + 1) % 19) as f32 - 9.0) * 0.04);
                        d_o[qi * d + j] = rbf16((((qi * 13 + j * 5 + 3) % 17) as f32 - 8.0) * 0.05);
                    }
                    let m0 = 0x55AA_33CCu32.rotate_left((row as u32) % 13) as i32;
                    let m1 = 0x3C69_F00Fu32.rotate_left((row as u32) % 11) as i32;
                    let m2 = 0xA55A_0FF0u32.rotate_left((row as u32) % 7) as i32;
                    let m3 = 0xF0F0_5555u32.rotate_left((row as u32) % 5) as i32;
                    for (w, bits) in [m0, m1, m2, m3].into_iter().enumerate() {
                        key_bits[w * sq + qi] = bits;
                    }
                    let mut logits = vec![f64::NEG_INFINITY; skv];
                    let mut peak = f64::NEG_INFINITY;
                    for ki in 0..skv {
                        let bit_on = ((key_bits[(ki / 32) * sq + qi] as u32) >> (ki % 32)) & 1 != 0;
                        if !bit_on || key_ids[ki] != query_ids[qi] {
                            continue;
                        }
                        let mut acc = 0.0f64;
                        for j in 0..d {
                            acc += f64::from(q[qi * d + j]) * f64::from(k[ki * d + j]);
                        }
                        let s = acc * scale;
                        logits[ki] = s;
                        peak = peak.max(s);
                    }
                    if !peak.is_finite() {
                        continue;
                    }
                    let sum_e: f64 = logits.iter().map(|&s| if s.is_finite() { (s - peak).exp() } else { 0.0 }).sum();
                    let lse2 = (peak + sum_e.ln()) * log2e;
                    let tail = 0.09375 * ((t_idx as f64) - 2.0);
                    lse[qi] = (lse2 - tail) as f32;
                    lse_tail[qi] = tail as f32;
                    let mut out_row = vec![0.0f64; d];
                    let mut probs = vec![0.0f64; skv];
                    for ki in 0..skv {
                        if logits[ki].is_finite() {
                            let p = (logits[ki] - peak).exp() / sum_e;
                            probs[ki] = p;
                            for j in 0..d {
                                out_row[j] += p * f64::from(v[ki * d + j]);
                            }
                        }
                    }
                    let mut d_val = 0.0f64;
                    for j in 0..d {
                        d_val += out_row[j] * f64::from(d_o[qi * d + j]);
                    }
                    d_row[qi] = d_val as f32;
                    for ki in 0..skv {
                        let p = probs[ki];
                        if p == 0.0 {
                            continue;
                        }
                        let mut dp = 0.0f64;
                        for j in 0..d {
                            dp += f64::from(d_o[qi * d + j]) * f64::from(v[ki * d + j]);
                        }
                        let ds = p * (dp - d_val) * scale;
                        for j in 0..d {
                            ref_dk[ki * d + j] += ds * f64::from(q[qi * d + j]);
                            ref_dv[ki * d + j] += p * f64::from(d_o[qi * d + j]);
                        }
                    }
                }
            }

            let dkv_spec = AttentionCodegenSpec {
                symbol: "rime_test_s128_multichunk_bits_ids".into(),
                target_sm: TargetSm::Sm103a,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 128,
                block_kv: 64,
                head_dim: d as u32,
                value_dim: d as u32,
                stages: 1,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface {
                    heads: 1,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                    deterministic: true,
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 1,
            };
            let dkv_k = emit_attention_ptx(&dkv_spec).expect("emit multi-chunk s128");
            let dkv_res = run_ptx_grid_3d(
                &dkv_k.ptx_text,
                [2 * skv.div_ceil(64) as u32, 1, 1],
                dkv_k.threads_per_block,
                dkv_k.smem_bytes,
                &[
                    ("tmap_q", tma_16(0, 1, sq, d, 128)),
                    ("tmap_k", tma_16(1, 1, skv, d, 64)),
                    ("tmap_v", tma_16(2, 1, skv, d, 64)),
                    ("tmap_do", tma_16(3, 1, sq, d, 128)),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dk", ParamVal::Buf(7)),
                    ("ptr_dv", ParamVal::Buf(8)),
                    ("ptr_span_start", ParamVal::Buf(9)),
                    ("ptr_span_end", ParamVal::Buf(10)),
                    ("ptr_query_ids", ParamVal::Buf(11)),
                    ("ptr_key_ids", ParamVal::Buf(12)),
                    ("ptr_key_bits", ParamVal::Buf(13)),
                    ("seq_q", ParamVal::U32(sq as u32)),
                    ("seq_kv", ParamVal::U32(skv as u32)),
                    ("key_words", ParamVal::U32(key_words as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                ],
                vec![
                    bf16_bytes(&q),
                    bf16_bytes(&k),
                    bf16_bytes(&v),
                    bf16_bytes(&d_o),
                    f32_bytes(&lse),
                    f32_bytes(&lse_tail),
                    f32_bytes(&d_row),
                    vec![0xAAu8; skv * d * 4],
                    vec![0xAAu8; skv * d * 4],
                    s32_bytes(&span_start),
                    s32_bytes(&span_end),
                    s32_bytes(&query_ids),
                    s32_bytes(&key_ids),
                    s32_bytes(&key_bits),
                ],
            );
            let got_dk = read_f32s(&dkv_res.buffers[7]);
            let got_dv = read_f32s(&dkv_res.buffers[8]);
            for (name, got, want) in [("dK", &got_dk, &ref_dk), ("dV", &got_dv, &ref_dv)] {
                for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    let err = (f64::from(g) - w).abs();
                    assert!(
                        err < 2e-2 * w.abs().max(1.0),
                        "s128 multi-chunk skip_bits {name}[{i}] got={g} ref={w} err={err}"
                    );
                }
            }
        }

        // --- (b) `BackwardDq` `D=256`: `64x64 stages=2` (BF16 & FP32 `split_grads` dO) + `128x64 dq_asym`
        //     multi-chunk (`skv = 4224`, live tiles `0, 64, 65`, skipped tiles `1..63` poisoned with NaN) ---
        for &(bq, stages, split_grads, sq, skv, sparse_multi) in &[
            (64u32, 2u32, false, 64usize, 192usize, false),
            (64, 2, true, 64, 192, false),
            (128, 1, false, 140, 66 * 64, true),
        ] {
            let d = 256usize;
            let key_words = skv.div_ceil(32);
            let scale = 1.0 / (d as f64).sqrt();
            let scale_log2e = (scale * log2e) as f32;
            let q = fill(sq * d, 7, 0.04);
            let mut k = fill(skv * d, 8, 0.04);
            let mut v = fill(skv * d, 9, 0.05);
            let d_o: Vec<f32> = if split_grads {
                (0..sq * d).map(|i| (((i * 19 + 5) % 29) as f32 - 14.0) * 0.037).collect()
            } else {
                fill(sq * d, 10, 0.05)
            };
            let span_start = vec![0i32; sq];
            let span_end = vec![skv as i32; sq];
            let key_ids: Vec<i32> = if sparse_multi {
                (0..skv).map(|ki| if !(64..65 * 64).contains(&ki) { 1 } else { 2 }).collect()
            } else {
                (0..skv).map(|ki| if ki < 96 { 1 } else { 2 }).collect()
            };
            let query_ids: Vec<i32> = (0..sq).map(|qi| if qi % 3 == 0 { 2 } else { 1 }).collect();
            let mut key_bits = vec![0i32; key_words * sq];
            if sparse_multi {
                // Poison skipped tiles `1..63` (`64..4096`) in both `K` and `V` (`dQ = dS @ K` reads `K` directly
                // even when `dS = 0`), so failing to skip any tile turns `dQ` to NaN.
                for val in &mut k[64 * d..64 * 64 * d] {
                    *val = f32::NAN;
                }
                for val in &mut v[64 * d..64 * 64 * d] {
                    *val = f32::NAN;
                }
            }
            let live_keys: Vec<usize> = if sparse_multi {
                (0..64).chain(64 * 64..66 * 64).collect()
            } else {
                (0..skv).collect()
            };
            let mut lse = vec![0.0f32; sq];
            let mut lse_tail = vec![0.0f32; sq];
            let mut d_row = vec![0.0f32; sq];
            let mut ref_dq = vec![0.0f64; sq * d];
            let mask = AttentionMask::Full;
            for qi in 0..sq {
                if sparse_multi {
                    for w in [0usize, 1, 128, 129, 130, 131] {
                        key_bits[w * sq + qi] = 0xF5A3_C69Du32.rotate_left((qi + w * 3) as u32 % 17) as i32;
                    }
                } else {
                    for w in 0..key_words {
                        key_bits[w * sq + qi] = 0xF5A3_C69Du32.rotate_left((qi + w * 3) as u32 % 17) as i32;
                    }
                }
                let mut logits = vec![f64::NEG_INFINITY; live_keys.len()];
                let mut peak = f64::NEG_INFINITY;
                for (li, &ki) in live_keys.iter().enumerate() {
                    let bit_on = ((key_bits[(ki / 32) * sq + qi] as u32) >> (ki % 32)) & 1 != 0;
                    if !bit_on || key_ids[ki] != query_ids[qi] {
                        continue;
                    }
                    let mut acc = 0.0f64;
                    for j in 0..d {
                        acc += f64::from(q[qi * d + j]) * f64::from(k[ki * d + j]);
                    }
                    let s = acc * scale;
                    logits[li] = s;
                    peak = peak.max(s);
                }
                if !peak.is_finite() {
                    continue;
                }
                let sum_e: f64 = logits.iter().map(|&s| if s.is_finite() { (s - peak).exp() } else { 0.0 }).sum();
                let lse2 = (peak + sum_e.ln()) * log2e;
                let tail = 0.03125 * ((qi % 7) as f64 - 3.0);
                lse[qi] = (lse2 - tail) as f32;
                lse_tail[qi] = tail as f32;
                let mut out_row = vec![0.0f64; d];
                let mut probs = vec![0.0f64; live_keys.len()];
                for (li, &ki) in live_keys.iter().enumerate() {
                    if logits[li].is_finite() {
                        let p = (logits[li] - peak).exp() / sum_e;
                        probs[li] = p;
                        for j in 0..d {
                            out_row[j] += p * f64::from(v[ki * d + j]);
                        }
                    }
                }
                let mut d_val = 0.0f64;
                for j in 0..d {
                    d_val += out_row[j] * f64::from(d_o[qi * d + j]);
                }
                d_row[qi] = d_val as f32;
                for (li, &ki) in live_keys.iter().enumerate() {
                    let p = probs[li];
                    if p == 0.0 {
                        continue;
                    }
                    let mut dp = 0.0f64;
                    for j in 0..d {
                        dp += f64::from(d_o[qi * d + j]) * f64::from(v[ki * d + j]);
                    }
                    let ds = p * (dp - d_val) * scale;
                    for j in 0..d {
                        ref_dq[qi * d + j] += ds * f64::from(k[ki * d + j]);
                    }
                }
            }
            let dq_spec = AttentionCodegenSpec {
                symbol: format!("rime_test_dq_d256_bq{bq}_st{stages}_sg{}", u8::from(split_grads)),
                target_sm: TargetSm::Sm103a,
                direction: AttentionDirection::BackwardDq,
                dtype: MmaDType::Bf16,
                block_q: bq,
                block_kv: 64,
                head_dim: d as u32,
                value_dim: d as u32,
                stages,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface {
                    heads: 1,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                    deterministic: true,
                    split_grads,
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 1,
            };
            let dq_k = emit_attention_ptx(&dq_spec)
                .unwrap_or_else(|e| panic!("emit dq bq={bq} st={stages} sg={split_grads}: {e}"));
            assert!(dq_k.smem_bytes <= 230_400, "dq bq={bq} st={stages} sg={split_grads} smem {}", dq_k.smem_bytes);
            assert_eq!(dq_k.tmem_columns, 512);
            let do_tma = if split_grads { tma_32(3, 1, sq, d, bq) } else { tma_16(3, 1, sq, d, bq) };
            let do_bytes = if split_grads { f32_bytes(&d_o) } else { bf16_bytes(&d_o) };
            let dq_res = run_ptx_grid_3d(
                &dq_k.ptx_text,
                [sq.div_ceil(bq as usize) as u32, 1, 1],
                dq_k.threads_per_block,
                dq_k.smem_bytes,
                &[
                    ("tmap_q", tma_16(0, 1, sq, d, bq)),
                    ("tmap_k", tma_16(1, 1, skv, d, 64)),
                    ("tmap_v", tma_16(2, 1, skv, d, 64)),
                    ("tmap_do", do_tma),
                    ("ptr_lse", ParamVal::Buf(4)),
                    ("ptr_lse_tail", ParamVal::Buf(5)),
                    ("ptr_d_row", ParamVal::Buf(6)),
                    ("ptr_dq", ParamVal::Buf(7)),
                    ("ptr_span_start", ParamVal::Buf(8)),
                    ("ptr_span_end", ParamVal::Buf(9)),
                    ("ptr_query_ids", ParamVal::Buf(10)),
                    ("ptr_key_ids", ParamVal::Buf(11)),
                    ("ptr_key_bits", ParamVal::Buf(12)),
                    ("seq_q", ParamVal::U32(sq as u32)),
                    ("seq_kv", ParamVal::U32(skv as u32)),
                    ("key_words", ParamVal::U32(key_words as u32)),
                    ("scale_log2e", ParamVal::F32(scale_log2e)),
                ],
                vec![
                    bf16_bytes(&q),
                    bf16_bytes(&k),
                    bf16_bytes(&v),
                    do_bytes,
                    f32_bytes(&lse),
                    f32_bytes(&lse_tail),
                    f32_bytes(&d_row),
                    f32_bytes(&vec![f32::NAN; sq * d]),
                    s32_bytes(&span_start),
                    s32_bytes(&span_end),
                    s32_bytes(&query_ids),
                    s32_bytes(&key_ids),
                    s32_bytes(&key_bits),
                ],
            );
            let got_dq = read_f32s(&dq_res.buffers[7]);
            for (i, (&g, &w)) in got_dq.iter().zip(ref_dq.iter()).enumerate() {
                let err = (f64::from(g) - w).abs();
                assert!(
                    err < 2e-2 * w.abs().max(1.0),
                    "BackwardDq D256 bq={bq} st={stages} sg={split_grads} dQ[{i}] got={g} ref={w} err={err}"
                );
            }
        }

        // --- (c) `cost.rs` ranking selects `128x64` `split_bf16_128` and `BackwardDq` `stages=2`/`dq_asym` ---
        for sm in [TargetSm::Sm100a, TargetSm::Sm103a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let base_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillBackward,
                batch: 2,
                seq_q: 4096,
                seq_kv: 4096,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 256,
                value_dim: 256,
                mask: AttentionMask::Causal,
                makes: BackwardMakes {
                    key_grads: true,
                    query_grads: false,
                    bias_grads: false,
                    delta_of_output: false,
                    adds_query_grads: false,
                    ordered_band: false,
                },
                requested_splits: 1,
                ..base_plan_req()
            };
            let (_, dkv_plan) =
                crate::codegen::cost::cheapest_attention_request_with_admit(base_req, (1, 1), &facts, |_| Ok(()))
                    .unwrap();
            assert_eq!(
                (dkv_plan.block_q, dkv_plan.block_kv, dkv_plan.stages),
                (128, 64, 1),
                "{sm:?}: expected split_bf16_128 (128x64, stages=1) ranked first, got {dkv_plan:?}"
            );
            let dq_makes = BackwardMakes {
                key_grads: false,
                query_grads: true,
                bias_grads: false,
                delta_of_output: false,
                adds_query_grads: false,
                ordered_band: false,
            };
            let (_, dq_sg_plan) = crate::codegen::cost::cheapest_attention_request_with_admit(
                AttentionPlanRequest { makes: dq_makes, split_grads: true, ..base_req },
                (1, 1),
                &facts,
                |_| Ok(()),
            )
            .unwrap();
            assert_eq!(
                (dq_sg_plan.block_q, dq_sg_plan.block_kv, dq_sg_plan.stages),
                (64, 64, 2),
                "{sm:?}: expected BackwardDq split_grads D256 (64x64, stages=2), got {dq_sg_plan:?}"
            );
            let (_, dq_asym_plan) = crate::codegen::cost::cheapest_attention_request_with_admit(
                AttentionPlanRequest { makes: dq_makes, split_grads: false, ..base_req },
                (1, 1),
                &facts,
                |_| Ok(()),
            )
            .unwrap();
            assert_eq!(
                (dq_asym_plan.block_q, dq_asym_plan.block_kv, dq_asym_plan.stages),
                (128, 64, 1),
                "{sm:?}: expected BackwardDq D256 (128x64, stages=1 dq_asym), got {dq_asym_plan:?}"
            );
        }

        // --- (d) `ptxas` zero-spill (`0 B` frame/stack) certification on `sm_103a` under `DEW_PTXAS` ---
        if let Some(ptxas) = crate::ptxas::resolve_ptxas_from_env().expect("resolve ptxas") {
            let version = crate::ptxas::fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas").version;
            if crate::ptxas::ptxas_supports_target(version, TargetSm::Sm103a) {
                let scratch_base = std::env::var_os("CARGO_TARGET_DIR")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| std::env::current_dir().expect("cwd").join("target"));
                let scratch = crate::ptxas::ptxas_scratch_dir(&scratch_base).expect("ptxas scratch dir");
                let cert_cases = [
                    (
                        "s128_d256_plain",
                        AttentionCodegenSpec {
                            symbol: "rime_cert_s128_d256_plain".into(),
                            target_sm: TargetSm::Sm103a,
                            direction: AttentionDirection::BackwardDkvDq,
                            dtype: MmaDType::Bf16,
                            block_q: 128,
                            block_kv: 64,
                            head_dim: 256,
                            value_dim: 256,
                            stages: 1,
                            cluster_ctas: 1,
                            allow_nonportable_cluster: false,
                            uses_cta_group_2: false,
                            uses_pdl: true,
                            mask: AttentionMask::Causal,
                            softcap: false,
                            gqa_ratio: 4,
                            swizzle: SwizzleMode::B128,
                            surface: AttentionSurface { heads: 16, deterministic: true, ..AttentionSurface::default() },
                            kv_splits: 1,
                            packed_heads: 1,
                        },
                    ),
                    (
                        "s128_d256_spans_rope",
                        AttentionCodegenSpec {
                            symbol: "rime_cert_s128_d256_spans_rope".into(),
                            target_sm: TargetSm::Sm103a,
                            direction: AttentionDirection::BackwardDkvDq,
                            dtype: MmaDType::Bf16,
                            block_q: 128,
                            block_kv: 64,
                            head_dim: 256,
                            value_dim: 256,
                            stages: 1,
                            cluster_ctas: 1,
                            allow_nonportable_cluster: false,
                            uses_cta_group_2: false,
                            uses_pdl: true,
                            mask: AttentionMask::Full,
                            softcap: false,
                            gqa_ratio: 4,
                            swizzle: SwizzleMode::B128,
                            surface: AttentionSurface {
                                layout: AttentionLayout::Bshd,
                                heads: 16,
                                spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                                rope_pullback: Some(RopePullback {
                                    rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true },
                                    query: true,
                                    key: true,
                                }),
                                deterministic: true,
                                ..AttentionSurface::default()
                            },
                            kv_splits: 1,
                            packed_heads: 1,
                        },
                    ),
                    (
                        "dq_d256_64x64_st2_sg",
                        AttentionCodegenSpec {
                            symbol: "rime_cert_dq_d256_64x64_st2_sg".into(),
                            target_sm: TargetSm::Sm103a,
                            direction: AttentionDirection::BackwardDq,
                            dtype: MmaDType::Bf16,
                            block_q: 64,
                            block_kv: 64,
                            head_dim: 256,
                            value_dim: 256,
                            stages: 2,
                            cluster_ctas: 1,
                            allow_nonportable_cluster: false,
                            uses_cta_group_2: false,
                            uses_pdl: true,
                            mask: AttentionMask::Full,
                            softcap: false,
                            gqa_ratio: 4,
                            swizzle: SwizzleMode::B128,
                            surface: AttentionSurface {
                                layout: AttentionLayout::Bshd,
                                heads: 16,
                                spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                                rope_pullback: Some(RopePullback {
                                    rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true },
                                    query: true,
                                    key: true,
                                }),
                                deterministic: true,
                                split_grads: true,
                                ..AttentionSurface::default()
                            },
                            kv_splits: 1,
                            packed_heads: 1,
                        },
                    ),
                    (
                        "dq_d256_128x64_asym",
                        AttentionCodegenSpec {
                            symbol: "rime_cert_dq_d256_128x64_asym".into(),
                            target_sm: TargetSm::Sm103a,
                            direction: AttentionDirection::BackwardDq,
                            dtype: MmaDType::Bf16,
                            block_q: 128,
                            block_kv: 64,
                            head_dim: 256,
                            value_dim: 256,
                            stages: 1,
                            cluster_ctas: 1,
                            allow_nonportable_cluster: false,
                            uses_cta_group_2: false,
                            uses_pdl: true,
                            mask: AttentionMask::Causal,
                            softcap: false,
                            gqa_ratio: 4,
                            swizzle: SwizzleMode::B128,
                            surface: AttentionSurface {
                                layout: AttentionLayout::Bshd,
                                heads: 16,
                                spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                                rope_pullback: Some(RopePullback {
                                    rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true },
                                    query: true,
                                    key: true,
                                }),
                                deterministic: true,
                                ..AttentionSurface::default()
                            },
                            kv_splits: 1,
                            packed_heads: 1,
                        },
                    ),
                ];
                for (tag, spec) in cert_cases {
                    let kernel = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {tag}: {e}"));
                    let assembled = crate::ptxas::assemble_ptx(&kernel.ptx_text, TargetSm::Sm103a, &ptxas, &scratch, &[])
                        .unwrap_or_else(|e| panic!("ptxas {tag}: {e}"));
                    let entry = assembled
                        .info
                        .kernels
                        .iter()
                        .find(|k| k.name == spec.symbol)
                        .unwrap_or_else(|| panic!("{tag}: missing kernel entry"));
                    assert_eq!(
                        (entry.frame_bytes, entry.min_stack_bytes),
                        (0, 0),
                        "{tag} (sm_103a): register spill frame={}B stack={}B regs={}",
                        entry.frame_bytes,
                        entry.min_stack_bytes,
                        entry.registers
                    );
                }
            }
        }
    }

    /// End-to-end multi-thread PTX behavioral witness for FlashDecoding Split-KV + Merge
    /// (GQA 2:1, paged KV with shuffled pages + invalid `-1` sentinel page, sliding window,
    /// softcap, learned attention sinks, asymmetric MLA `Dqk=16, Dv=8`, and empty-row zero-NaN)
    #[test]
    fn behavioral_witness_flash_decode_paged_split_merge_vs_f64() {
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::machine::launch::{
            ParamVal, f32_bytes, read_f32s, run_ptx_grid, run_ptx_grid_3d, s32_bytes,
        };

        let log2e = std::f64::consts::LOG2_E;

        // 1. FlashDecoding Split-KV + Merge (F32 accurate, GQA 2:1, Sq=2 exercising nonzero ctaid.z,
        // paged KV page_size=4, MLA 16/8).
        let batch = 2usize;
        let sq = 2usize;
        let hq = 2usize;
        let hkv = 1usize;
        let dqk = 16usize;
        let dv = 8usize;
        let page_size = 4usize;
        let num_pages = 2usize;
        let max_pages = 3usize;
        let splits = 2usize;
        let cap = 20.0f64;
        let scale = (dqk as f64).sqrt().recip();
        let scale_log2e = (scale * log2e) as f32;

        let dec_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeSplitKv,
            dtype: MmaDType::Tf32,
            batch: batch as u32,
            seq_q: sq as u32,
            seq_kv: (page_size * num_pages) as u32,
            num_q_heads: hq as u32,
            num_kv_heads: hkv as u32,
            head_dim: dqk as u32,
            value_dim: dv as u32,
            page_size: page_size as u32,
            mask: AttentionMask::SlidingWindow { window_size: 6 },
            softcap: true,
            accurate: true,
            requested_block_kv: 4,
            requested_splits: splits as u32,
            ..base_plan_req()
        };
        let split_k = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            req: dec_req,
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        // The merge folds the heads' sinks after the parts.
        let merge_k = emit_decode_merge_ptx(DecodeMergeSpec {
            sinks: Some(Sinks::Head),
            ..merge_of(TargetSm::Sm100a, ReductionIoDType::F32, AttentionPlanRequest { kind: AttentionScheduleKind::DecodeMerge, ..dec_req })
        })
        .unwrap();

        let q: Vec<f32> = (0..batch * sq * hq * dqk)
            .map(|i| ((i as f32) * 0.23).sin() * 0.7)
            .collect();
        let k_pages: Vec<f32> = (0..num_pages * page_size * hkv * dqk)
            .map(|i| ((i as f32) * 0.31 + 0.1).cos() * 0.6)
            .collect();
        let v_pages: Vec<f32> = (0..num_pages * page_size * hkv * dv)
            .map(|i| ((i as f32) * 0.41 - 0.3).sin() * 0.9)
            .collect();
        // Batch 0 has kv_len=10 (qi=0 -> qpos=9 window [3..9), qi=1 -> qpos=10 window [4..10);
        // positions 8..10 hit sentinel page `-1` and MUST be skipped safely without OOB!);
        // Batch 1 has kv_len=0 (sink-only).
        let kv_lens = vec![10i32, 0i32];
        let page_table = vec![
            1i32, 0, -1, // batch 0: page 0 -> phys 1, page 1 -> phys 0, page 2 -> invalid sentinel
            0, 99, -5,   // batch 1: unused
        ];
        let sinks = vec![0.4f32, -0.3f32];

        let split_res = run_ptx_grid_3d(
            &split_k.ptx_text,
            [(batch * hkv) as u32, splits as u32, sq as u32],
            split_k.threads_per_block,
            split_k.smem_bytes,
            &[
                ("p_q", ParamVal::Buf(0)),
                ("p_k", ParamVal::Buf(1)),
                ("p_v", ParamVal::Buf(2)),
                ("p_kv_lens", ParamVal::Buf(3)),
                ("p_page_table", ParamVal::Buf(4)),
                ("p_po", ParamVal::Buf(5)),
                ("p_plse", ParamVal::Buf(6)),
                ("p_batch", ParamVal::U32(batch as u32)),
                ("p_seq_q", ParamVal::U32(sq as u32)),
                ("p_kv_stride", ParamVal::U32(page_size as u32)),
                ("p_max_pages", ParamVal::U32(max_pages as u32)),
                ("p_num_pages", ParamVal::U32(num_pages as u32)),
                ("p_scale_log2e", ParamVal::F32(scale_log2e)),
                ("p_softcap", ParamVal::F32(cap as f32)),
            ],
            vec![
                f32_bytes(&q),
                f32_bytes(&k_pages),
                f32_bytes(&v_pages),
                s32_bytes(&kv_lens),
                s32_bytes(&page_table),
                vec![0u8; batch * hq * sq * splits * dv * 4],
                vec![0u8; batch * hq * sq * splits * 4],
            ],
        );

        let merge_res = run_ptx_grid(
            &merge_k.ptx_text,
            [(batch * hq) as u32, sq as u32],
            merge_k.threads_per_block,
            merge_k.smem_bytes,
            &[
                ("p_po", ParamVal::Buf(0)),
                ("p_plse", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_lse", ParamVal::Buf(3)),
                ("p_sinks", ParamVal::Buf(4)),
                ("p_bh", ParamVal::U32((batch * hq) as u32)),
                ("p_seq_q", ParamVal::U32(sq as u32)),
            ],
            vec![
                split_res.buffers[5].clone(),
                split_res.buffers[6].clone(),
                vec![0u8; batch * hq * sq * dv * 4],
                vec![0u8; batch * hq * sq * 4],
                f32_bytes(&sinks),
            ],
        );
        let dec_out = read_f32s(&merge_res.buffers[2]);
        let dec_lse = read_f32s(&merge_res.buffers[3]);

        for b in 0..batch {
            for (h, &sink) in sinks.iter().enumerate().take(hq) {
                let bh = b * hq + h;
                for qi in 0..sq {
                    let q_row = (b * sq + qi) * hq + h;
                    let out_row = bh * sq + qi;
                    let mut logits = vec![sink as f64];
                    let mut vs: Vec<Vec<f64>> = vec![vec![0.0; dv]];
                    if b == 0 {
                        let qpos = 10usize - (sq - 1 - qi);
                        let klo = qpos.saturating_sub(6);
                        for pos in klo..qpos.min(8) {
                            let pg = page_table[pos / page_size] as usize;
                            let off = pos % page_size;
                            let kv_row = pg * page_size + off;
                            let mut dot = 0.0f64;
                            for d in 0..dqk {
                                dot += (q[q_row * dqk + d] as f64) * (k_pages[kv_row * dqk + d] as f64);
                            }
                            let s = cap * ((dot * scale) / cap).tanh();
                            logits.push(s);
                            vs.push((0..dv).map(|d| v_pages[kv_row * dv + d] as f64).collect());
                        }
                    }
                    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = logits.iter().map(|&l| (l - m).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    let ref_lse = (m + sum.ln()) * log2e;
                    assert!(
                        ((dec_lse[out_row] as f64) - ref_lse).abs() < 2e-4,
                        "decode b={b} h={h} qi={qi} lse={}, ref={ref_lse}",
                        dec_lse[out_row]
                    );
                    for d in 0..dv {
                        let ref_o: f64 = exps
                            .iter()
                            .zip(&vs)
                            .map(|(&e, v)| (e / sum) * v[d])
                            .sum();
                        let got = dec_out[out_row * dv + d] as f64;
                        assert!(
                            (got - ref_o).abs() < 2e-4,
                            "decode b={b} h={h} qi={qi} d={d} out={got}, ref={ref_o}"
                        );
                    }
                }
            }
        }

        // A merge of more splits than it loads at once, over columns in fours and one by one. A split without any keys has
        // weight 0, whatever else it holds.
        for dv in [8usize, 6] {
            let (rows, splits) = (2usize, 67usize);
            let merge = emit_decode_merge_ptx(merge_of(TargetSm::Sm100a, ReductionIoDType::F32, AttentionPlanRequest {
                    kind: AttentionScheduleKind::DecodeMerge,
                    value_dim: dv as u32,
                    requested_splits: splits as u32,
                    ..dec_req
                }))
            .unwrap();
            let sums: Vec<f32> = (0..rows * splits)
                .map(|i| if i % 5 == 3 { f32::NEG_INFINITY } else { (i * 37 % 11) as f32 * 0.25 - 1.0 })
                .collect();
            let parts: Vec<f32> = (0..rows * splits * dv)
                .map(|i| if sums[i / dv].is_finite() { (i * 13 % 23) as f32 * 0.125 - 1.0 } else { f32::NAN })
                .collect();
            let merged = run_ptx_grid(
                &merge.ptx_text,
                [1, rows as u32],
                merge.threads_per_block,
                merge.smem_bytes,
                &[
                    ("p_po", ParamVal::Buf(0)),
                    ("p_plse", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_lse", ParamVal::Buf(3)),
                    ("p_bh", ParamVal::U32(1)),
                    ("p_seq_q", ParamVal::U32(rows as u32)),
                ],
                vec![f32_bytes(&parts), f32_bytes(&sums), vec![0u8; rows * dv * 4], vec![0u8; rows * 4]],
            );
            let (out, sum_out) = (read_f32s(&merged.buffers[2]), read_f32s(&merged.buffers[3]));
            for row in 0..rows {
                let weight = |split: usize| f64::from(sums[row * splits + split]).exp2();
                let sum: f64 = (0..splits).map(weight).sum();
                assert!((f64::from(sum_out[row]) - sum.log2()).abs() < 2e-4, "row {row}: {}", sum_out[row]);
                for d in 0..dv {
                    let want: f64 = (0..splits)
                        .filter(|&split| weight(split) > 0.0)
                        .map(|split| weight(split) / sum * f64::from(parts[(row * splits + split) * dv + d]))
                        .sum();
                    let got = f64::from(out[row * dv + d]);
                    assert!((got - want).abs() < 2e-4, "row {row} column {d} of {dv}: {got}, not {want}");
                }
            }
        }

        // DecodeMerge with an empty split (`partial_lse = -inf`) whose `partial_o` holds NaN must not pollute output,
        // and a row whose splits are all `-inf` with NaN partials must output zero and `-inf` LSE.
        let mut nan_po = vec![f32::NAN; batch * hq * sq * splits * dv];
        for (d, slot) in nan_po.iter_mut().take(dv).enumerate() {
            *slot = 2.5 + (d as f32);
        }
        let mut nan_plse = vec![f32::NEG_INFINITY; batch * hq * sq * splits];
        nan_plse[0] = 1.0;
        let plain = emit_decode_merge_ptx(merge_of(TargetSm::Sm100a, ReductionIoDType::F32, AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeMerge,
            ..dec_req
        }))
        .unwrap();
        let nan_mrg = run_ptx_grid(
            &plain.ptx_text,
            [(batch * hq) as u32, sq as u32],
            plain.threads_per_block,
            plain.smem_bytes,
            &[
                ("p_po", ParamVal::Buf(0)),
                ("p_plse", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_lse", ParamVal::Buf(3)),
                ("p_bh", ParamVal::U32((batch * hq) as u32)),
                ("p_seq_q", ParamVal::U32(sq as u32)),
            ],
            vec![
                f32_bytes(&nan_po),
                f32_bytes(&nan_plse),
                vec![0u8; batch * hq * sq * dv * 4],
                vec![0u8; batch * hq * sq * 4],
            ],
        );
        let nan_out = read_f32s(&nan_mrg.buffers[2]);
        let nan_lse = read_f32s(&nan_mrg.buffers[3]);
        for (d, &val) in nan_out.iter().enumerate().take(dv) {
            assert!((val - (2.5 + d as f32)).abs() < 1e-5, "NaN leaked from empty split: {val}");
        }
        assert!((nan_lse[0] - 1.0).abs() < 1e-5, "active row LSE mismatch: {}", nan_lse[0]);
        for row in 1..(batch * hq * sq) {
            assert!(nan_lse[row].is_infinite() && nan_lse[row].is_sign_negative(), "empty row {row} LSE must be -inf, got {}", nan_lse[row]);
            for d in 0..dv {
                assert_eq!(nan_out[row * dv + d], 0.0, "empty row {row} col {d} must be 0.0, got {}", nan_out[row * dv + d]);
            }
        }
    }

    #[test]
    fn behavioral_witness_stage4_theme7_tc_gqa_decode_direct_vs_f64() {
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s,
            run_ptx_grid_3d, s32_bytes,
        };

        let rbf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let log2e = std::f64::consts::LOG2_E;

        // 2. Vectorized `LDG.E.128` KV-Once GQA-Packed `DecodeDirect` for asymmetric MLA (`Dqk=32, Dv=16, GQA=4`).
        let (mla_hq, mla_hkv, mla_dqk, mla_dv, mla_skv) = (4usize, 1usize, 32usize, 16usize, 19usize);
        let mla_scale = 1.0f64 / (mla_dqk as f64).sqrt();
        let mla_q: Vec<f32> = (0..mla_hq * mla_dqk)
            .map(|i| rbf16((((i * 11 + 5) % 13) as f32 - 6.0) * 0.1))
            .collect();
        let mla_k: Vec<f32> = (0..mla_skv * mla_dqk)
            .map(|i| rbf16((((i * 7 + 2) % 11) as f32 - 5.0) * 0.12))
            .collect();
        let mla_v: Vec<f32> = (0..mla_skv * mla_dv)
            .map(|i| rbf16((((i * 5 + 3) % 9) as f32 - 4.0) * 0.15))
            .collect();
        let mla_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeDirect,
            seq_q: 1,
            seq_kv: mla_skv as u32,
            num_q_heads: mla_hq as u32,
            num_kv_heads: mla_hkv as u32,
            head_dim: mla_dqk as u32,
            value_dim: mla_dv as u32,
            mask: AttentionMask::Causal,
            accurate: true,
            ..base_plan_req()
        };
        let mla_k_gen = emit_flash_decode_direct_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: mla_req,
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        let mla_res = run_ptx_grid_3d(
            &mla_k_gen.ptx_text,
            [1, 1, 1],
            mla_k_gen.threads_per_block,
            mla_k_gen.smem_bytes,
            &[
                ("p_q", ParamVal::Buf(0)),
                ("p_k", ParamVal::Buf(1)),
                ("p_v", ParamVal::Buf(2)),
                ("p_kv_lens", ParamVal::Buf(3)),
                ("p_po", ParamVal::Buf(4)),
                ("p_plse", ParamVal::Buf(5)),
                ("p_batch", ParamVal::U32(1)),
                ("p_seq_q", ParamVal::U32(1)),
                ("p_kv_stride", ParamVal::U32(mla_skv as u32)),
                ("p_max_pages", ParamVal::U32(0)),
                ("p_num_pages", ParamVal::U32(1)),
                ("p_scale_log2e", ParamVal::F32((mla_scale * log2e) as f32)),
                ("p_softcap", ParamVal::F32(0.0)),
            ],
            vec![
                bf16_bytes(&mla_q),
                bf16_bytes(&mla_k),
                bf16_bytes(&mla_v),
                s32_bytes(&[mla_skv as i32]),
                vec![0u8; mla_hq * mla_dv * 2],
                vec![0u8; mla_hq * 4],
            ],
        );
        let got_mla_o = read_bf16s(&mla_res.buffers[4]);
        for h in 0..mla_hq {
            let logits: Vec<f64> = (0..mla_skv)
                .map(|kt| {
                    let dot: f64 = (0..mla_dqk)
                        .map(|j| (mla_q[h * mla_dqk + j] as f64) * (mla_k[kt * mla_dqk + j] as f64))
                        .sum();
                    dot * mla_scale
                })
                .collect();
            let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|&l| (l - m).exp()).collect();
            let lsum: f64 = exps.iter().sum();
            for j in 0..mla_dv {
                let ref_v: f64 = (0..mla_skv)
                    .map(|kt| (exps[kt] / lsum) * (mla_v[kt * mla_dv + j] as f64))
                    .sum();
                assert!(
                    ((got_mla_o[h * mla_dv + j] as f64) - ref_v).abs() < 2e-2,
                    "LDG128 MLA DecodeDirect [{h},{j}] got={} ref={ref_v}",
                    got_mla_o[h * mla_dv + j]
                );
            }
        }

        // 4. Planner witnesses: `page_size=96` lines up with key tiles of 32 on the forward, whose merge walks no keys and
        //    takes the split's parts whatever its tile; tight `max_smem=49,152` BF16 D=192 finds a legal `64x16` tensor-core QSA tile, auto and at `block_q=64`.
        {
            let facts103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            for kind in [
                AttentionScheduleKind::DecodeSplitKv,
                AttentionScheduleKind::DecodeDirect,
                AttentionScheduleKind::DecodeMerge,
            ] {
                let request = decode_plan_req(kind, 1, 1, 384, 32, 4, 128, 96, AttentionMask::Full, 0);
                let p = derive_attention_plan(request, facts103).unwrap();
                if kind == AttentionScheduleKind::DecodeMerge {
                    let split = derive_attention_plan(AttentionPlanRequest { kind: AttentionScheduleKind::DecodeSplitKv, ..request }, facts103).unwrap();
                    assert_eq!((p.block_kv, p.kv_splits), (1, split.kv_splits));
                } else {
                    assert_eq!(p.block_kv, 32, "page_size=96 must select legal block_kv=32 for {kind:?}");
                }
            }
        }
    }

    #[test]
    fn behavioral_witness_kv_head_major_paged_decode_matches_page_major_bit_for_bit() {
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, read_bf16s, read_f32s, run_ptx_grid_3d, s32_bytes,
        };

        // Test BOTH vector decode (`GQA=2`) AND tensor-core decode (`GQA=8`) on `sm_103a`:
        // head-major `[Hkv, num_pages, page_size, D]` must produce BIT-FOR-BIT identical
        // `out` and `lse` as page-major `[num_pages, page_size, Hkv, D]`.
        let (batch, h_kv, num_pages, page_size, d) = (2usize, 2usize, 6usize, 8usize, 64usize);
        let max_pages = 3usize;
        let page_table = vec![2i32, 0, 5, 4, 1, 3];
        let kv_lens = vec![19i32, 13i32];
        let k_pm: Vec<f32> = (0..num_pages * page_size * h_kv * d)
            .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.0625)
            .collect();
        let v_pm: Vec<f32> = (0..num_pages * page_size * h_kv * d)
            .map(|i| (((i * 7 + 5) % 17) as f32 - 8.0) * 0.0625)
            .collect();
        let mut k_hm = vec![0.0f32; h_kv * num_pages * page_size * d];
        let mut v_hm = vec![0.0f32; h_kv * num_pages * page_size * d];
        for p in 0..num_pages {
            for t in 0..page_size {
                for h in 0..h_kv {
                    let src = ((p * page_size + t) * h_kv + h) * d;
                    let dst = ((h * num_pages + p) * page_size + t) * d;
                    k_hm[dst..dst + d].copy_from_slice(&k_pm[src..src + d]);
                    v_hm[dst..dst + d].copy_from_slice(&v_pm[src..src + d]);
                }
            }
        }

        for h_q in [4u32, 16u32] {
            let q: Vec<f32> = (0..batch * (h_q as usize) * d)
                .map(|i| (((i * 13 + 1) % 23) as f32 - 11.0) * 0.0625)
                .collect();
            let req = decode_plan_req(
                AttentionScheduleKind::DecodeDirect,
                batch as u32,
                1,
                (max_pages * page_size) as u32,
                h_q,
                h_kv as u32,
                d as u32,
                page_size as u32,
                AttentionMask::Full,
                1,
            );
            let scale_log2e = (1.0f32 / (d as f32).sqrt()) * std::f32::consts::LOG2_E;
            let k_pm_gen = emit_flash_decode_direct_ptx(FlashDecodeSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req,
                kv_head_major_pages: false,
                has_spans: false,
            })
            .unwrap();
            let k_hm_gen = emit_flash_decode_direct_ptx(FlashDecodeSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req,
                kv_head_major_pages: true,
                has_spans: false,
            })
            .unwrap();
            let run_one = |k: &GeneratedKernel, kv_k: &[f32], kv_v: &[f32]| {
                run_ptx_grid_3d(
                    &k.ptx_text,
                    [(batch * h_kv) as u32, 1, 1],
                    k.threads_per_block,
                    k.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_v", ParamVal::Buf(2)),
                        ("p_kv_lens", ParamVal::Buf(3)),
                        ("p_page_table", ParamVal::Buf(4)),
                        ("p_po", ParamVal::Buf(5)),
                        ("p_plse", ParamVal::Buf(6)),
                        ("p_batch", ParamVal::U32(batch as u32)),
                        ("p_seq_q", ParamVal::U32(1)),
                        ("p_kv_stride", ParamVal::U32(page_size as u32)),
                        ("p_max_pages", ParamVal::U32(max_pages as u32)),
                        ("p_num_pages", ParamVal::U32(num_pages as u32)),
                        ("p_scale_log2e", ParamVal::F32(scale_log2e)),
                        ("p_softcap", ParamVal::F32(0.0)),
                    ],
                    vec![
                        bf16_bytes(&q),
                        bf16_bytes(kv_k),
                        bf16_bytes(kv_v),
                        s32_bytes(&kv_lens),
                        s32_bytes(&page_table),
                        vec![0u8; batch * (h_q as usize) * d * 2],
                        vec![0u8; batch * (h_q as usize) * 4],
                    ],
                )
            };
            let r_pm = run_one(&k_pm_gen, &k_pm, &v_pm);
            let r_hm = run_one(&k_hm_gen, &k_hm, &v_hm);
            assert_eq!(read_bf16s(&r_hm.buffers[5]), read_bf16s(&r_pm.buffers[5]), "h_q={h_q} out mismatch");
            assert_eq!(read_f32s(&r_hm.buffers[6]), read_f32s(&r_pm.buffers[6]), "h_q={h_q} lse mismatch");
        }
        // Contiguous decode rejects `kv_head_major_pages=true`.
        assert!(emit_flash_decode_direct_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect,
                seq_q: 1,
                seq_kv: 64,
                num_q_heads: 4,
                num_kv_heads: 2,
                requested_splits: 1,
                ..base_plan_req()
            },
            kv_head_major_pages: true,
            has_spans: false,
        }).is_err());
    }

    /// A backward spec of `bias`, deterministic, on `[B, S, H, D]` operands of 4 query heads over 2 of the keys, heads of
    /// 64 and tiles of 64.
    fn deterministic_of(target_sm: TargetSm, direction: AttentionDirection, bias: Bias) -> AttentionCodegenSpec {
        let family = NvidiaTargetFacts::for_sm(target_sm).unwrap().family;
        AttentionCodegenSpec {
            symbol: "gathers".into(),
            target_sm,
            direction,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 2,
            swizzle: crate::codegen::gemm::derive_gemm_swizzle(family, MmaDType::Bf16, 64),
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 4,
                bias: Some(bias),
                bias_grads: true,
                deterministic: true,
                ..AttentionSurface::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        }
    }

    /// A deterministic backward of a bias that batch rows or heads share gathers each one's part of its gradient in its
    /// launch's scratch, a row of the bias's terms for each batch row and query head (`AttentionSurface::
    /// gathers_bias_grads`), in both passes, and takes no result of it; a band that the queries share still adds the
    /// rows of a CTA into one place in no order.
    #[test]
    fn a_deterministic_backward_gathers_a_shared_bias_gradient() {
        use crate::codegen::abi::FormalParamRole;
        use crate::codegen::tma::{BufferContract, BufferDType};

        let (batch, seq_q, seq_kv) = (3u64, 96u64, 80u64);
        let rows = |seq: u64, heads: u64| BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [batch, seq, heads, 64, 0] };
        // The queries and keys, then the band's terms in every other argument's place, whose width the band's span reads.
        let band = BufferContract { dtype: BufferDType::F32, rank: 4, dims: [1, 4, seq_q, 48, 0] };
        let operands = |args: usize| [vec![rows(seq_q, 4), rows(seq_kv, 2)], vec![band; args - 2]].concat();
        let forms = [
            (Bias::Key { rows: false, heads: true }, seq_kv),
            (Bias::Key { rows: true, heads: false }, seq_kv),
            (Bias::Dense { rows: false, heads: false }, seq_q * seq_kv),
            (Bias::Band { width: 48, rows: false, heads: true, queries: true, origin_rows: false, bf16: false }, seq_q * 48),
        ];
        for target_sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            for (bias, terms) in forms {
                for (direction, results) in [(AttentionDirection::BackwardDq, 1), (AttentionDirection::BackwardDkvDq, 2)] {
                    let spec = deterministic_of(target_sm, direction, bias);
                    let what = format!("{target_sm:?} {direction:?} {bias:?}");
                    let kernel = emit_attention_ptx(&spec).unwrap_or_else(|why| panic!("{what}: {why:?}"));
                    let abi = &kernel.formal_abi;
                    assert_eq!(abi.ret_specs.len(), results, "{what}");
                    assert_eq!(abi.param_roles.iter().filter(|role| **role == FormalParamRole::Scratch(0)).count(), 1, "{what}");
                    let span = abi.scratch_specs[0].eval_size_bytes(&operands(abi.arg_specs.len()), &[], [1, 1, 1]);
                    assert_eq!(span, Ok(4 * batch * 4 * terms), "{what}");
                }
            }
            let band = Bias::Band { width: 48, rows: true, heads: true, queries: false, origin_rows: false, bf16: false };
            for (direction, results) in [(AttentionDirection::BackwardDq, 1), (AttentionDirection::BackwardDkvDq, 2)] {
                let spec = deterministic_of(target_sm, direction, band);
                let kv_tiles = seq_kv.div_ceil(u64::from(spec.block_kv));
                let kernel = emit_attention_ptx(&spec).unwrap_or_else(|why| panic!("{target_sm:?} {direction:?} {band:?}: {why:?}"));
                let abi = &kernel.formal_abi;
                assert_eq!(abi.ret_specs.len(), results, "{target_sm:?} {direction:?} band");
                assert_eq!(abi.param_roles.iter().filter(|role| **role == FormalParamRole::Scratch(0)).count(), 1);
                let span = abi.scratch_specs[0].eval_size_bytes(&operands(abi.arg_specs.len()), &[], [1, 1, 1]);
                assert_eq!(span, Ok(4 * batch * 4 * kv_tiles * 48), "{target_sm:?} {direction:?} band");
            }
        }
    }

    /// The launch after a gathering backward adds each term of the gathered rows into the gradient's zeros: those of the
    /// batch rows and heads that share the term, in their order (`emit_gathered_bias_sum`).
    #[test]
    fn a_gathered_bias_gradient_sums_the_rows_that_share_each_term() {
        use crate::codegen::numbers::{self, Argument};

        let (batch, heads, terms) = (3usize, 2usize, 5usize);
        let gathered: Vec<f32> = (0..batch * heads * terms).map(|n| ((n * 13) % 17) as f32 * 0.375 - 2.5).collect();
        let bytes = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
        for (rows, by_head) in [(false, true), (true, false), (false, false)] {
            let (own_rows, own_heads) = (if rows { batch } else { 1 }, if by_head { heads } else { 1 });
            let zeros: Vec<f32> = (0..own_rows * own_heads * terms).map(|n| n as f32 * 0.25).collect();
            let want: Vec<f32> = (0..zeros.len())
                .map(|at| {
                    let (row, head, term) = (at / (own_heads * terms), at / terms % own_heads, at % terms);
                    let shares = |b: usize, h: usize| (!rows || b == row) && (!by_head || h == head);
                    let pairs = (0..batch).flat_map(|b| (0..heads).map(move |h| (b, h)));
                    let sum = pairs.filter(|(b, h)| shares(*b, *h)).fold(0f32, |sum, (b, h)| sum + gathered[(b * heads + h) * terms + term]);
                    zeros[at] + sum
                })
                .collect();
            let bias = Bias::Key { rows, heads: by_head };
            let dims = [own_rows, own_heads, terms].map(|extent| extent as u64);
            let kernel = emit_gathered_bias_sum(bias, (batch as u32, heads as u32), (1, 1, terms as u32), &dims, TargetSm::Sm90a).unwrap();
            let arguments = [
                ("ptr_gathered", Argument::Buffer { buffer: 0, first: 0 }),
                ("ptr_init", Argument::Buffer { buffer: 1, first: 0 }),
                ("ptr_out", Argument::Buffer { buffer: 1, first: 0 }),
            ];
            let run = numbers::launch(&kernel, &arguments, vec![bytes(&gathered), bytes(&zeros)]).unwrap();
            let got: Vec<f32> = run.buffers[1].as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect();
            assert_eq!(got, want, "rows {rows}, heads {by_head}");
        }
        // Per-key-tile slices (`Band { queries: false }`, `slices > 1`), including `(rows, by_head) = (true, true)`.
        let slices = 3usize;
        let sliced: Vec<f32> = (0..batch * heads * slices * terms).map(|n| ((n * 11 + 3) % 19) as f32 * 0.25 - 2.0).collect();
        for (rows, by_head) in [(true, true), (false, false)] {
            let (own_rows, own_heads) = (if rows { batch } else { 1 }, if by_head { heads } else { 1 });
            let zeros: Vec<f32> = (0..own_rows * own_heads * terms).map(|n| n as f32 * 0.125).collect();
            let want: Vec<f32> = (0..zeros.len())
                .map(|at| {
                    let (row, head, term) = (at / (own_heads * terms), at / terms % own_heads, at % terms);
                    let shares = |b: usize, h: usize| (!rows || b == row) && (!by_head || h == head);
                    let mut sum = 0f32;
                    for b in 0..batch {
                        for h in 0..heads {
                            if shares(b, h) {
                                for s in 0..slices {
                                    sum += sliced[((b * heads + h) * slices + s) * terms + term];
                                }
                            }
                        }
                    }
                    zeros[at] + sum
                })
                .collect();
            let bias = Bias::Band { width: terms as u32, rows, heads: by_head, queries: false, origin_rows: false, bf16: false };
            let dims = [own_rows, own_heads, terms].map(|extent| extent as u64);
            let kernel = emit_gathered_bias_sum(bias, (batch as u32, heads as u32), (1, slices as u32, terms as u32), &dims, TargetSm::Sm90a).unwrap();
            let arguments = [
                ("ptr_gathered", Argument::Buffer { buffer: 0, first: 0 }),
                ("ptr_init", Argument::Buffer { buffer: 1, first: 0 }),
                ("ptr_out", Argument::Buffer { buffer: 1, first: 0 }),
            ];
            let run = numbers::launch(&kernel, &arguments, vec![bytes(&sliced), bytes(&zeros)]).unwrap();
            let got: Vec<f32> = run.buffers[1].as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect();
            assert_eq!(got, want, "sliced band rows {rows}, heads {by_head}");
        }
    }

    /// Behavioral interpreter witness for Hopper asymmetric F16 deterministic `dKV` (`D=256, Dv=64`,
    /// `v_parts = [(0, 64), (64, 0)]`, `d_parts = [(0, 128), (128, 128)]`): tile 1's warp-local `dS` scale growth
    /// rescales `%f_dk` across both consumer warpgroups, and WG1 (which skips `dV`) must still execute an
    /// unconditional `wgmma.fence.sync.aligned` before its `dK` WGMMA (enforced by the PTX machine interpreter).
    #[test]
    fn hopper_asymmetric_f16_dkv_fences_wg1_after_ds_growth() {
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, f32_to_f16, read_f32s, run_ptx_grid_3d};
        let f16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
        };
        let (sq, skv, hd, vd) = (128usize, 64usize, 256usize, 64usize);
        let scale = 1.0f64 / (hd as f64).sqrt();
        let scale_log2e = (scale * std::f64::consts::LOG2_E) as f32;
        let mut q = vec![0.0f32; sq * hd];
        for qi in 0..sq {
            for c in 0..hd {
                q[qi * hd + c] = if c < 128 { 1.0 } else { 0.5 };
            }
        }
        let k = vec![0.0f32; skv * hd];
        let v = vec![64.0f32; skv * vd];
        // Baseline `dO = 128` keeps tile 0 below growth (`dS = 512 <= 32768`) while giving tile 0
        // a 2.96% share of `sum_do` (above the 1% tolerance if tile-0 rescaling were lost).
        let mut d_o = vec![128.0f32; sq * vd];
        for qi in 112..128 {
            for c in 0..vd {
                d_o[qi * vd + c] = 16384.0;
            }
        }
        let lse = vec![6.0f32; sq];
        let lse_tail = vec![0.0f32; sq];
        let d_row = vec![0.0f32; sq];
        let spec = AttentionCodegenSpec {
            symbol: "rime_test_hopper_asym_f16_dkv_fence".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::F16,
            block_q: 64,
            block_kv: 64,
            head_dim: hd as u32,
            value_dim: vd as u32,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface { deterministic: true, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        };
        let kernel = emit_attention_ptx(&spec).unwrap();
        let res = run_ptx_grid_3d(
            &kernel.ptx_text,
            [1, 1, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                ("tmap_q", ParamVal::Tma3d { buf: 0, batches: 1, rows: sq as u32, cols: hd as u32, box_rows: 64, box_cols: 64, elem_bytes: 2 }),
                ("tmap_k", ParamVal::Tma3d { buf: 1, batches: 1, rows: skv as u32, cols: hd as u32, box_rows: 64, box_cols: 64, elem_bytes: 2 }),
                ("tmap_v", ParamVal::Tma3d { buf: 2, batches: 1, rows: skv as u32, cols: vd as u32, box_rows: 64, box_cols: 64, elem_bytes: 2 }),
                ("tmap_do", ParamVal::Tma3d { buf: 3, batches: 1, rows: sq as u32, cols: vd as u32, box_rows: 64, box_cols: 64, elem_bytes: 2 }),
                ("ptr_lse", ParamVal::Buf(4)),
                ("ptr_lse_tail", ParamVal::Buf(5)),
                ("ptr_d_row", ParamVal::Buf(6)),
                ("ptr_dk", ParamVal::Buf(7)),
                ("ptr_dv", ParamVal::Buf(8)),
                ("seq_q", ParamVal::U32(sq as u32)),
                ("seq_kv", ParamVal::U32(skv as u32)),
                ("scale_log2e", ParamVal::F32(scale_log2e)),
            ],
            vec![
                f16_bytes(&q),
                f16_bytes(&k),
                f16_bytes(&v),
                f16_bytes(&d_o),
                f32_bytes(&lse),
                f32_bytes(&lse_tail),
                f32_bytes(&d_row),
                vec![0u8; skv * hd * 4],
                vec![0u8; skv * vd * 4],
            ],
        );
        let got_dk = read_f32s(&res.buffers[7]);
        let got_dv = read_f32s(&res.buffers[8]);
        let p = 1.0f64 / (skv as f64);
        let sum_do = 112.0f64 * 128.0 + 16.0f64 * 16384.0;
        let sum_ds = p * (vd as f64) * 64.0 * scale * sum_do;
        for ki in 0..skv {
            for c in 0..hd {
                let want = (sum_ds * if c < 128 { 1.0 } else { 0.5 }) as f32;
                let got = got_dk[ki * hd + c];
                assert!(
                    got.is_finite() && (got - want).abs() <= 1e-2 * want.abs().max(1.0),
                    "dK[{ki},{c}] got={got} want={want}"
                );
            }
            for c in 0..vd {
                let want = (p * sum_do) as f32;
                let got = got_dv[ki * vd + c];
                assert!(
                    got.is_finite() && (got - want).abs() <= 1e-2 * want.abs().max(1.0),
                    "dV[{ki},{c}] got={got} want={want}"
                );
            }
        }
    }

    /// Regression witness: `mma.sync` (`sm_80` 32x32, `D=Dv=64`, 2 column groups of 32 cols with granule 8)
    /// cannot apply non-interleaved `rotary_dim=64` key RoPE in registers because pairs cross the 32-col
    /// partition boundary; `supports_gqa_splits` must reject `gqa_splits > 1` (preventing an inter-CTA race
    /// during post-store global RoPE pullback), while `gqa_splits = 1` remains accepted.
    #[test]
    fn gqa_splits_rejects_cross_part_mma_sync_key_rope() {
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let mut base_rope = AttentionCodegenSpec {
            symbol: "rime_test_sm80_cross_part_rope".into(),
            target_sm: TargetSm::Sm80,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 32,
            block_kv: 32,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 4,
            swizzle: SwizzleMode::None,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 8,
                rope_pullback: Some(RopePullback {
                    rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: false },
                    query: false,
                    key: true,
                }),
                gqa_splits: 2,
                ..AttentionSurface::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        };
        for swizzle in [SwizzleMode::None, SwizzleMode::B128] {
            base_rope.swizzle = swizzle;
            assert!(
                matches!(plan_attention_with_facts(&base_rope, sm80), Err(EmitError::Plan(AttentionPlanError::TileUnsupportedOnFamily))),
                "sm_80 cross-part key RoPE with gqa_splits=2 (swizzle={swizzle:?}) must be rejected"
            );
            let unsplit = AttentionCodegenSpec {
                surface: AttentionSurface { gqa_splits: 0, ..base_rope.surface },
                ..base_rope.clone()
            };
            assert!(
                plan_attention_with_facts(&unsplit, sm80).is_ok(),
                "sm_80 cross-part key RoPE unsplit (swizzle={swizzle:?}) must remain accepted"
            );
        }
        // On rectangular `64x128` `sm_80` backward (256 threads), Q grid is `4x2` (two 32-col parts)
        // whereas key RoPE disables `kv_2frag` so KV grid is `8x1` (full 64-col part); admission must
        // check KV ownership and accept `gqa_splits=2` with key-only non-interleaved `rotary_dim=64`.
        let rect_kv_rope = AttentionCodegenSpec {
            symbol: "rime_test_sm80_rect_kv_rope_split2".into(),
            block_q: 64,
            block_kv: 128,
            swizzle: SwizzleMode::None,
            ..base_rope
        };
        assert!(
            plan_attention_with_facts(&rect_kv_rope, sm80).is_ok(),
            "sm_80 64x128 key-only RoPE with gqa_splits=2 fits KV 8x1 grid and must be accepted"
        );
        emit_attention_ptx(&rect_kv_rope).expect("sm_80 64x128 key-only RoPE split2 must emit cleanly");
        // Sliding-window `window=1` with `gqa_ratio=4, gqa_splits=4` walks only 1 tile per CTA (not 4),
        // so `most_tiles()` and `plan_attention_with_facts` must cap stages to 1.
        let win1_split = AttentionCodegenSpec {
            symbol: "rime_test_win1_gqa_split4".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::SlidingWindow { window_size: 1 },
            softcap: false,
            gqa_ratio: 4,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: 8, gqa_splits: 4, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        };
        assert_eq!(win1_split.most_tiles(), 1);
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let planned = plan_attention_with_facts(&win1_split, h100).unwrap();
        assert_eq!(planned.normalized_spec.stages, 1);
        // Output-delta calls must reject `gqa_splits > 1` before the delta early-return path.
        let delta_split = AttentionCodegenSpec {
            symbol: "rime_test_delta_gqa_split2".into(),
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 8,
                dq_only: true,
                delta: true,
                delta_products: false,
                gqa_splits: 2,
                ..AttentionSurface::default()
            },
            ..win1_split
        };
        assert!(
            matches!(plan_attention_with_facts(&delta_split, h100), Err(EmitError::Plan(AttentionPlanError::TileUnsupportedOnFamily))),
            "output-delta spec with gqa_splits=2 must be rejected"
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_plan_req(
        kind: AttentionScheduleKind,
        batch: u32,
        seq_q: u32,
        seq_kv: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        page_size: u32,
        mask: AttentionMask,
        requested_splits: u32,
    ) -> AttentionPlanRequest {
        AttentionPlanRequest {
            kind,
            batch,
            seq_q,
            seq_kv,
            num_q_heads,
            num_kv_heads,
            head_dim,
            value_dim: head_dim,
            page_size,
            mask,
            requested_splits,
            ..base_plan_req()
        }
    }

    /// Behavioral witness covering:
    /// 1. `rime_cute::ComposedLayout` (`cute_tile_layout`) agrees bit-for-bit with TMA swizzled atom addressing;
    /// 2. 64-row Blackwell decode planning when `seq_q * gqa_ratio <= 64`;
    /// 3. Hopper/Blackwell forward kernels with `narrow_output`, empty-CTA fast exit, warp-active skip, and
    ///    vectorized `Bias::Band` pass emission and protocol audit cleanly.
    #[test]
    fn cute_layout_narrow_output_band_and_serving_fast_paths_certify() {
        for swz in [SwizzleMode::None, SwizzleMode::B32, SwizzleMode::B64, SwizzleMode::B128] {
            let row_bytes = 256u32;
            let atom_bytes = if swz == SwizzleMode::None { 256 } else { swz.bytes() };
            let pitch = 64u32;
            let lay = cute_tile_layout(row_bytes, swz, atom_bytes, pitch, true);
            assert_eq!(composed_row_bytes(&lay), row_bytes);
            assert_eq!(composed_atom_bytes(&lay), atom_bytes);
            for row in [0u32, 1, 7, 15, 63] {
                for col in (0..row_bytes).step_by(16) {
                    let got = lay.crd2idx(u64::from(row * row_bytes + col)).unwrap() as u32;
                    let atom = col / atom_bytes;
                    let inner = col % atom_bytes;
                    let want = atom * pitch * atom_bytes + swz.apply(row * atom_bytes + inner);
                    assert_eq!(got, want, "swz={swz:?} row={row} col={col}");
                }
            }
        }
        // Non-TMA row-major `cute_tile_layout(..., false)` uses exact `Swizzle<B, 4, S>` (`row_bank_swizzle`)
        // so `ComposedLayout::crd2idx` and `emit_composed_place` agree bit-for-bit across all row widths
        // (including pitch=256, row=1, col=0 -> 272) with zero 8-row bank conflicts and per-row bijectivity.
        for row_bytes in [32u32, 48, 64, 96, 128, 192, 256, 384, 512] {
            let lay = cute_tile_layout(row_bytes, SwizzleMode::None, row_bytes, 64, false);
            assert_eq!(composed_row_bytes(&lay), row_bytes);
            if row_bytes == 256 {
                assert_eq!(lay.crd2idx(256).unwrap(), 272, "pitch=256 row=1 col=0 must swizzle to 272");
            }
            for row in [0u32, 1, 3, 7, 15, 63] {
                let mut seen = std::collections::BTreeSet::new();
                for col in (0..row_bytes).step_by(16) {
                    let off = lay.crd2idx(u64::from(row * row_bytes + col)).unwrap() as u32;
                    assert!(
                        off >= row * row_bytes && off < (row + 1) * row_bytes,
                        "row_bytes={row_bytes} row={row} col={col} escaped row: {off}"
                    );
                    assert!(seen.insert(off), "row_bytes={row_bytes} row={row} duplicate offset {off}");
                }
            }
            if row_bytes.is_multiple_of(32) {
                for col in (0..row_bytes).step_by(16) {
                    let mut banks = 0u8;
                    for row in 0..8u32 {
                        let off = lay.crd2idx(u64::from(row * row_bytes + col)).unwrap() as u32;
                        banks |= 1u8 << ((off / 16) % 8);
                    }
                    assert_eq!(banks, 0xFF, "row_bytes={row_bytes} col={col} must hit all 8 bank groups");
                }
            }
            // Verify emitted PTX from `emit_composed_place` matches `ComposedLayout::crd2idx` at runtime.
            let mut probe_body = vec![
                "ld.param.u64 %rd_out, [ptr_out];".into(),
                "mov.u32 %r_base, 1024;".into(),
            ];
            let pairs = [(0u32, 0u32), (1, 0), (1, 16), (3, row_bytes - 16), (7, 16)];
            for (i, &(r, c)) in pairs.iter().enumerate() {
                probe_body.push(format!("mov.u32 %r_row, {r};"));
                probe_body.push(format!("mov.u32 %r_col, {c};"));
                emit_composed_place(&mut probe_body, &lay, ("%r_dst", "%r_base"), ("%r_row", "%r_col", "%r_tmp"));
                probe_body.push(format!("st.global.u32 [%rd_out + {}], %r_dst;", i * 4));
            }
            probe_body.push("ret;".into());
            let probe_body: crate::codegen::inst::PtxBody = probe_body.into();
            let run = crate::codegen::numbers::run(
                probe_body.stmts().unwrap(),
                None,
                crate::codegen::numbers::Shape { grid: [1, 1, 1], block: [1, 1, 1], cluster: [1, 1, 1], shared_bytes: 0, turns: 0 },
                &[("ptr_out", crate::codegen::numbers::Argument::Buffer { buffer: 0, first: 0 })],
                vec![vec![0u8; pairs.len() * 4]],
            )
            .unwrap();
            let got: Vec<u32> = run.buffers[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            for (i, &(r, c)) in pairs.iter().enumerate() {
                let want = 1024 + lay.crd2idx(u64::from(r * row_bytes + c)).unwrap() as u32;
                assert_eq!(got[i], want, "emit_composed_place mismatch row_bytes={row_bytes} row={r} col={c}");
            }
        }
        // Blackwell decode with `seq_q * gqa_ratio = 4 <= 64` picks 64 rows; `seq_q * gqa_ratio = 128 > 64` picks 128.
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let decode_req = |seq_q: u32| {
            decode_plan_req(AttentionScheduleKind::DecodeDirect, 32, seq_q, 1280, 32, 8, 128, 64, AttentionMask::Full, 1)
        };
        let p_b200_1 = crate::codegen::attention::plan::derive_attention_plan(decode_req(1), b200).unwrap();
        let p_b200_32 = crate::codegen::attention::plan::derive_attention_plan(decode_req(32), b200).unwrap();
        let p_b200_64 = crate::codegen::attention::plan::derive_attention_plan(decode_req(64), b200).unwrap();
        assert_eq!((p_b200_1.block_q, p_b200_1.block_kv, p_b200_1.stages), (64, 64, 3));
        assert!(p_b200_1.smem_bytes <= b200.max_smem_bytes / 2, "B200 Sq=1 page64 decode must fit 2 CTAs/SM at st=3");
        assert_eq!((p_b200_32.block_q, p_b200_32.block_kv, p_b200_32.stages), (128, 64, 2));
        assert!(p_b200_32.smem_bytes <= b200.max_smem_bytes / 2, "B200 Sq=32 page64 decode must fit 2 CTAs/SM");
        assert_eq!((p_b200_64.block_q, p_b200_64.block_kv), (256, 64));
        assert!(p_b200_64.stages >= 3, "B200 Sq=64 admission must keep 3+ stages on 256x64");

        let h100_f = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let p_h100_1 = crate::codegen::attention::plan::derive_attention_plan(decode_req(1), h100_f).unwrap();
        let p_h100_32 = crate::codegen::attention::plan::derive_attention_plan(decode_req(32), h100_f).unwrap();
        assert_eq!((p_h100_1.block_q, p_h100_1.block_kv), (64, 64));
        assert!(p_h100_1.smem_bytes <= h100_f.max_smem_bytes / 2, "H100 Sq=1 page64 decode must fit 2 CTAs/SM");
        assert_eq!((p_h100_32.block_q, p_h100_32.block_kv, p_h100_32.stages), (128, 64, 2));
        assert!(p_h100_32.smem_bytes <= h100_f.max_smem_bytes / 2, "H100 Sq=32 page64 decode must fit 2 CTAs/SM");

        // Emit & protocol-audit narrow prefill forward, narrow-O delta, serving mixed spans, and vectorized Blackwell Bias::Band.
        let bshd_fwd = |symbol: String, target_sm: TargetSm, block_q: u32, mask: AttentionMask, surface: AttentionSurface| {
            AttentionCodegenSpec {
                symbol,
                block_q,
                head_dim: 128,
                value_dim: 128,
                mask,
                gqa_ratio: 4,
                swizzle: SwizzleMode::B128,
                surface,
                ..deterministic_of(target_sm, AttentionDirection::Forward, Bias::Separable)
            }
        };
        for sm in [TargetSm::Sm90a, TargetSm::Sm100a] {
            let narrow = bshd_fwd(
                format!("rime_test_narrow_fwd_{sm:?}"),
                sm,
                64,
                AttentionMask::Causal,
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 32,
                    narrow_output: true,
                    ..AttentionSurface::default()
                },
            );
            let emitted = emit_attention_ptx(&narrow).unwrap_or_else(|e| panic!("narrow {sm:?}: {e}"));
            assert_eq!(emitted.formal_abi.ret_specs[0].dtype_mask, 1u16 << (crate::codegen::tma::BufferDType::Bf16 as u16));

            for accurate in [false, true] {
                let narrow_delta = AttentionCodegenSpec {
                    symbol: format!("rime_test_narrow_delta_{sm:?}_{accurate}"),
                    direction: AttentionDirection::BackwardDkvDq,
                    stages: 1,
                    surface: AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 32,
                        delta: true,
                        dq_only: true,
                        accurate,
                        narrow_output: true,
                        ..AttentionSurface::default()
                    },
                    ..narrow.clone()
                };
                let emitted_d = emit_attention_ptx(&narrow_delta)
                    .unwrap_or_else(|e| panic!("narrow delta {sm:?} accurate={accurate}: {e}"));
                // Operands: Q(0), K(1), V(2), dO(3), LSE(4), tail(5), O(6), D_init(7).
                assert_eq!(
                    emitted_d.formal_abi.arg_specs[6].dtype_mask,
                    1u16 << (crate::codegen::tma::BufferDType::Bf16 as u16)
                );
            }

            let mixed = AttentionCodegenSpec {
                symbol: format!("rime_test_serving_mixed_{sm:?}"),
                block_q: 128,
                mask: AttentionMask::Full,
                surface: AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 32,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                    cache: Some(KeyCache {
                        pages: Some(Pages { size: 64, head_major: true }),
                        sources: false,
                        partials: false,
                        codes: None,
                    }),
                    ..AttentionSurface::default()
                },
                packed_heads: 4,
                ..narrow.clone()
            };
            emit_attention_ptx(&mixed).unwrap_or_else(|e| panic!("mixed {sm:?}: {e}"));
        }
        let bw_band = bshd_fwd(
            "rime_test_bw_vec_band".into(),
            TargetSm::Sm100a,
            128,
            AttentionMask::Full,
            AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 8,
                bias: Some(Bias::Band { width: 128, rows: true, heads: true, queries: true, origin_rows: true, bf16: false }),
                ..AttentionSurface::default()
            },
        );
        emit_attention_ptx(&bw_band).expect("Blackwell vectorized Bias::Band forward must certify");

        // Behavioral float64 witness for BF16 `Bias::Band` across all 8 two-byte pointer alignments
        // (both 8B-aligned convergent `v2.b32 + shf.r.clamp.b32` at `band_w = 80` and odd-row fallback
        // at `band_w = 82`), partial-band boundaries, and fully out-of-band tiles.
        {
            use crate::codegen::abi::dtype_bit;
            use crate::codegen::machine::launch::{
                ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid_3d,
                s32_bytes,
            };
            use crate::codegen::tma::BufferDType;
            let (sq, skv, hd) = (16usize, 64usize, 64usize);
            let scale = 1.0f64 / (hd as f64).sqrt();
            let scale_log2e = (scale * std::f64::consts::LOG2_E) as f32;
            let bf16_round = |x: f32| bf16_to_f32(f32_to_bf16(x));
            let q: Vec<f32> = (0..sq * hd)
                .map(|i| bf16_round((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625))
                .collect();
            let k: Vec<f32> = (0..skv * hd)
                .map(|i| bf16_round((((i * 11 + 5) % 17) as f32 - 8.0) * 0.0625))
                .collect();
            let v: Vec<f32> = (0..skv * hd)
                .map(|i| bf16_round((((i * 5 + 1) % 19) as f32 - 9.0) * 0.0625))
                .collect();
            let origins: Vec<i32> = vec![
                0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -15, 3, -20, 60, -100, 100,
            ];
            for band_w in [80usize, 82usize] {
                let band: Vec<f32> = (0..sq * band_w)
                    .map(|i| bf16_round((((i * 13 + 7) % 29) as f32 - 14.0) * 0.0625))
                    .collect();
                let bf16_spec = AttentionCodegenSpec {
                    symbol: format!("rime_test_bw_bf16_band_w{band_w}"), target_sm: TargetSm::Sm103a,
                    direction: AttentionDirection::Forward, dtype: MmaDType::Bf16, block_q: 64, block_kv: 64,
                    head_dim: hd as u32, value_dim: hd as u32, stages: 2, cluster_ctas: 1,
                    allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
                    mask: AttentionMask::Full, softcap: false, gqa_ratio: 1, swizzle: SwizzleMode::B128,
                    surface: AttentionSurface {
                        layout: AttentionLayout::Bhsd, heads: 1,
                        bias: Some(Bias::Band { width: band_w as u32, rows: true, heads: true, queries: true, origin_rows: true, bf16: true }),
                        ..AttentionSurface::default()
                    },
                    kv_splits: 1, packed_heads: 1,
                };
                let emitted = emit_attention_ptx(&bf16_spec)
                    .expect("Blackwell BF16 Bias::Band forward must certify");
                assert_eq!(emitted.formal_abi.arg_specs[3].dtype_mask, dtype_bit(BufferDType::Bf16));
                let tma_qkv = |buf: usize, rows: usize| ParamVal::Tma3d {
                    buf, batches: 1, rows: rows as u32, cols: hd as u32, box_rows: 64, box_cols: hd as u32, elem_bytes: 2,
                };
                let res = run_ptx_grid_3d(
                    &emitted.ptx_text, [1, 1, 1], emitted.threads_per_block, emitted.smem_bytes,
                    &[
                        ("tmap_q", tma_qkv(0, sq)), ("tmap_k", tma_qkv(1, skv)), ("tmap_v", tma_qkv(2, skv)),
                        ("ptr_o", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                        ("ptr_bias", ParamVal::Buf(6)), ("ptr_band_origins", ParamVal::Buf(7)),
                        ("seq_q", ParamVal::U32(sq as u32)), ("seq_kv", ParamVal::U32(skv as u32)),
                        ("scale_log2e", ParamVal::F32(scale_log2e)),
                    ],
                    vec![
                        bf16_bytes(&q), bf16_bytes(&k), bf16_bytes(&v),
                        vec![0xAAu8; sq * hd * 4], vec![0xAAu8; sq * 4], vec![0xAAu8; sq * 4],
                        bf16_bytes(&band), s32_bytes(&origins),
                    ],
                );
                let got = read_f32s(&res.buffers[3]);
                for qi in 0..sq {
                    let orig = origins[qi];
                    let mut scores = Vec::with_capacity(skv);
                    let mut max_s = f64::NEG_INFINITY;
                    for ki in 0..skv {
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += f64::from(q[qi * hd + d]) * f64::from(k[ki * hd + d]);
                        }
                        let mut s = dot * scale;
                        let col = (ki as i32) - orig;
                        if col >= 0 && (col as usize) < band_w {
                            s += f64::from(band[qi * band_w + (col as usize)]);
                        }
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for d in 0..hd {
                        let mut want = 0.0f64;
                        for ki in 0..skv {
                            want += (exps[ki] / denom) * f64::from(v[ki * hd + d]);
                        }
                        let g = f64::from(got[qi * hd + d]);
                        assert!(
                            (g - want).abs() < 5e-3 * want.abs().max(1.0),
                            "BF16 BandBias w={band_w} mismatch q={qi} orig={orig} d={d}: got={g} want={want}"
                        );
                    }
                }
            }

            // Carried values (`Carried { values: true }`) with empty spans `[0, 0)` on `Sq = 1` must never
            // be skipped by `skip_dead_warps` across both double-buffered (`D=128 st=3`) and single-buffer
            // (`D=64 st=2`, `two_cta_resident`) Blackwell TMEM epilogues.
            for (c_tag, c_hd, c_st) in [("double_buf", 128usize, 3u32), ("single_buf", 64usize, 2u32)] {
                let c_spec = AttentionCodegenSpec {
                    symbol: format!("rime_test_bw_carry_empty_span_{c_tag}"), target_sm: TargetSm::Sm103a,
                    direction: AttentionDirection::Forward, dtype: MmaDType::Bf16, block_q: 64, block_kv: 64,
                    head_dim: c_hd as u32, value_dim: c_hd as u32, stages: c_st, cluster_ctas: 1,
                    allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
                    mask: AttentionMask::Full, softcap: false, gqa_ratio: 1, swizzle: SwizzleMode::B128,
                    surface: AttentionSurface {
                        layout: AttentionLayout::Bhsd, heads: 1,
                        spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                        carried: Some(Carried { values: true }),
                        ..AttentionSurface::default()
                    },
                    kv_splits: 1, packed_heads: 1,
                };
                let c_emitted = emit_attention_ptx(&c_spec).expect("Blackwell carried empty-span emit");
                let init_m = vec![0.0f32];
                let init_l = vec![2.0f32];
                let init_acc: Vec<f32> = (0..c_hd).map(|d| ((d as f32) + 1.0) * 0.25).collect();
                let tma_c = |buf: usize, rows: usize| ParamVal::Tma3d {
                    buf, batches: 1, rows: rows as u32, cols: c_hd as u32,
                    box_rows: 64, box_cols: (c_hd as u32).min(64), elem_bytes: 2,
                };
                let c_res = run_ptx_grid_3d(
                    &c_emitted.ptx_text, [1, 1, 1], c_emitted.threads_per_block, c_emitted.smem_bytes,
                    &[
                        ("tmap_q", tma_c(0, 1)), ("tmap_k", tma_c(1, 64)), ("tmap_v", tma_c(2, 64)),
                        ("ptr_o", ParamVal::Buf(3)), ("ptr_lse", ParamVal::Buf(4)), ("ptr_lse_tail", ParamVal::Buf(5)),
                        ("ptr_span_start", ParamVal::Buf(6)), ("ptr_span_end", ParamVal::Buf(7)),
                        ("ptr_initial_m", ParamVal::Buf(8)), ("ptr_initial_l", ParamVal::Buf(9)),
                        ("ptr_initial_acc", ParamVal::Buf(10)),
                        ("seq_q", ParamVal::U32(1)), ("seq_kv", ParamVal::U32(64)),
                        ("scale_log2e", ParamVal::F32(scale_log2e)),
                    ],
                    vec![
                        bf16_bytes(&vec![0.1f32; c_hd]), bf16_bytes(&vec![0.1f32; 64 * c_hd]),
                        bf16_bytes(&vec![0.1f32; 64 * c_hd]), vec![0xAAu8; c_hd * 4], vec![0xAAu8; 4],
                        vec![0xAAu8; 4], s32_bytes(&[0]), s32_bytes(&[0]), f32_bytes(&init_m),
                        f32_bytes(&init_l), f32_bytes(&init_acc),
                    ],
                );
                let c_got = read_f32s(&c_res.buffers[3]);
                assert_eq!(c_got.len(), c_hd);
                for (d, (&g, &acc)) in c_got.iter().zip(&init_acc).enumerate() {
                    let want = f64::from(acc) / 2.0;
                    assert!(
                        g.is_finite() && (f64::from(g) - want).abs() < 1e-3 * want.abs().max(1.0),
                        "carried empty-span {c_tag} col={d}: got={g} want={want}"
                    );
                }
            }
        }

        // Persistent Blackwell `tcgen05` decode (paged single/multi/carry/16-page, sourced & unpaged, Full & Causal)
        // certifies multi-item prefetch and handoff cleanly.
        for (tag, bkv, pages, sources, mask, heads, gqa, hd, stages) in [
            ("paged_full", 64u32, Some(Pages { size: 64, head_major: true }), false, AttentionMask::Full, 32u32, 4u32, 128u32, 3u32),
            ("paged128_carry", 64, Some(Pages { size: 128, head_major: true }), false, AttentionMask::Full, 32, 4, 128, 3),
            ("paged16_batch", 64, Some(Pages { size: 16, head_major: true }), false, AttentionMask::Full, 32, 4, 128, 3),
            ("paged8_bkv128_16pg", 128, Some(Pages { size: 8, head_major: true }), false, AttentionMask::Full, 32, 4, 128, 3),
            ("paged_causal", 64, Some(Pages { size: 64, head_major: true }), false, AttentionMask::Causal, 32, 4, 128, 3),
            ("sourced_full", 64, None, true, AttentionMask::Full, 32, 4, 128, 3),
            ("unpaged_full", 64, None, false, AttentionMask::Full, 32, 4, 128, 3),
            ("win1_pack64", 64, None, false, AttentionMask::SlidingWindow { window_size: 1 }, 64, 64, 128, 3),
            ("st32_d16", 64, None, false, AttentionMask::Full, 32, 4, 16, 32),
        ] {
            let pdec = AttentionCodegenSpec {
                block_kv: bkv,
                head_dim: hd,
                value_dim: hd,
                gqa_ratio: gqa,
                stages,
                swizzle: if hd >= 64 { SwizzleMode::B128 } else { SwizzleMode::B32 },
                packed_heads: gqa,
                ..bshd_fwd(
                    format!("rime_test_bw_persistent_decode_{tag}"),
                    TargetSm::Sm100a,
                    64,
                    mask,
                    AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads,
                        cache: Some(KeyCache { pages, sources, partials: false, codes: None }),
                        persistent_batch_ctas: 2,
                        ..AttentionSurface::default()
                    },
                )
            };
            let emitted = emit_attention_ptx(&pdec).unwrap_or_else(|e| panic!("persistent decode {tag}: {e}"));
            if tag == "paged8_bkv128_16pg" {
                let prod_regs = blackwell_fwd_setmaxnreg(true, false, 1, emitted.threads_per_block).unwrap().0;
                let KeyPagePrefetch::MultiPage { prefetched: max_bank } = key_tile_page_prefetch(
                    &pdec,
                    128,
                    prod_regs,
                    loader_live_regs(true, false, false, false),
                    false,
                ) else {
                    panic!("expected MultiPage prefetch on persistent 16-page tile");
                };
                assert!(
                    (1..16).contains(&max_bank),
                    "SM100 persistent 16-page decode must partition hoisted pages inside the 63-UR budget (got {max_bank})"
                );
                assert_partitioned_paged_tma(&emitted.module.kernels[0], 16, 4, max_bank, "persistent 16-page");
            }
            if tag == "paged16_batch" {
                let two_cta = emitted.module.kernels[0].directives.minnctapersm == Some(2);
                let prod_regs = blackwell_fwd_setmaxnreg(true, two_cta, 1, emitted.threads_per_block).unwrap().0;
                let KeyPagePrefetch::MultiPage { prefetched: max_bank } = key_tile_page_prefetch(
                    &pdec,
                    64,
                    prod_regs,
                    loader_live_regs(true, false, false, false),
                    false,
                ) else {
                    panic!("expected MultiPage prefetch on persistent 4-page tile");
                };
                assert_eq!(max_bank, 4, "SM100 persistent 4-page decode fits inside the 63-UR budget without tail streaming");
                assert_partitioned_paged_tma(&emitted.module.kernels[0], 4, 4, max_bank, "persistent 4-page");
            }
            if tag == "st32_d16" {
                assert!(emitted.smem_bytes >= 135_168, "st=32 persistent header must reserve >=2 KiB");
            }
            if tag == "unpaged_full" {
                assert_eq!(emitted.module.kernels[0].directives.minnctapersm, Some(2));
                let tight_smem = NvidiaTargetFacts { smem_per_sm: 150 * 1024, ..b200 };
                let tight_smem_em = emit_attention_ptx_with_facts(&pdec, tight_smem).unwrap();
                assert_eq!(
                    tight_smem_em.module.kernels[0].directives.minnctapersm,
                    Some(1),
                    "tighter supplied smem_per_sm must drop persistent decode to .minnctapersm 1"
                );
                let tight_tmem = NvidiaTargetFacts { max_tmem_columns: emitted.tmem_columns, ..b200 };
                let tight_tmem_em = emit_attention_ptx_with_facts(&pdec, tight_tmem).unwrap();
                assert_eq!(
                    tight_tmem_em.module.kernels[0].directives.minnctapersm,
                    Some(1),
                    "tighter supplied max_tmem_columns must drop persistent decode to .minnctapersm 1"
                );
            }
            assert!(matches!(
                emitted.formal_abi.grid_rules[1],
                crate::codegen::abi::GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, max: 2, .. }
            ));
        }

        // Hopper 256-row BF16 paged tile (`D=64, Dv=64, page_size=8`: 32 pages > 15-reg shared K+V producer
        // bank on `setmaxnreg 40`) partitions cleanly into 15 hoisted pages + a rolled `[15..32)` `.pragma "nounroll"`
        // tail loop while serializing score/PV overlap to stay spill-free inside 255 consumer registers.
        {
            let h_stream = AttentionCodegenSpec {
                block_kv: 256,
                head_dim: 64,
                value_dim: 64,
                gqa_ratio: 4,
                stages: 2,
                swizzle: SwizzleMode::B128,
                packed_heads: 4,
                ..bshd_fwd(
                    "rime_test_hopper_paged8_bkv256_32pg".into(),
                    TargetSm::Sm90a,
                    64,
                    AttentionMask::Full,
                    AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 16,
                        cache: Some(KeyCache {
                            pages: Some(Pages { size: 8, head_major: true }),
                            sources: false,
                            partials: false,
                            codes: None,
                        }),
                        ..AttentionSurface::default()
                    },
                )
            };
            let h_em = emit_attention_ptx(&h_stream).expect("Hopper 32-page partitioned prefetch must certify");
            let prod_regs = hopper_setmaxnreg_budgets(h_em.threads_per_block / 128, 1).0;
            let values_ring = hopper_values_ring(NvidiaIsaFamily::HopperWgmmaTma, 64, 0, 2);
            let KeyPagePrefetch::MultiPage { prefetched: max_bank } = key_tile_page_prefetch(
                &h_stream,
                256,
                prod_regs,
                loader_live_regs(false, values_ring, false, false),
                true,
            ) else {
                panic!("expected MultiPage prefetch on Hopper 32-page tile");
            };
            assert!(max_bank > 8 && max_bank < 32, "Hopper 32-page tile must exercise partitioned prefetch + tail stream");
            assert_partitioned_paged_tma(&h_em.module.kernels[0], 32, 2, max_bank, "Hopper 32-page");
        }

        // Blackwell `cta_group::2` Layout B (`M=128`) 128x128 single-pass backward certifies for D=128 and D=256
        // (including `output_only`), and weakening `fence.proxy.async.shared::cluster` -> `shared::cta` fails certification.
        for (tag, hd, dv, stages, mask, softcap, gqa, layout, output_only) in [
            ("d256_causal", 256u32, 256u32, 1u32, AttentionMask::Causal, false, 1u32, AttentionLayout::Bhsd, false),
            ("d128_gqa4_bshd_softcap", 128, 128, 2, AttentionMask::SlidingWindow { window_size: 96 }, true, 4, AttentionLayout::Bshd, false),
            ("d128_output_only", 128, 128, 2, AttentionMask::Causal, false, 1, AttentionLayout::Bhsd, true),
        ] {
            let pair_bwd = AttentionCodegenSpec {
                symbol: format!("rime_test_bw_pair_bwd_{tag}"),
                target_sm: TargetSm::Sm100a,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 128,
                block_kv: 128,
                head_dim: hd,
                value_dim: dv,
                stages,
                cluster_ctas: 2,
                allow_nonportable_cluster: false,
                uses_cta_group_2: true,
                uses_pdl: false,
                mask,
                softcap,
                gqa_ratio: gqa,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface {
                    layout,
                    heads: 8,
                    output_only,
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 1,
            };
            let emitted = emit_attention_ptx(&pair_bwd).unwrap_or_else(|e| panic!("pair bwd {tag}: {e}"));
            assert_eq!(emitted.tmem_columns, 512);
            assert_eq!(emitted.formal_abi.required_cluster, [2, 1, 1]);
            let pair_stmts = emitted.module.kernels[0].body.stmts().unwrap();
            assert!(
                pair_stmts.iter().any(|s| matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::Tcgen05Mma { group: 2, .. },
                        ..
                    }
                )),
                "pair bwd {tag}: expected cta_group::2 tcgen05.mma"
            );
            assert_paired_tma_direct(&emitted.module.kernels[0], &format!("pair bwd {tag}"));
            assert!(
                pair_stmts.iter().any(|s| matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::Store {
                            space: crate::codegen::inst::Space::SharedCluster,
                            src,
                            ..
                        },
                        ..
                    } if src.len() == 4
                )),
                "pair bwd {tag}: expected v4 shared::cluster peer store"
            );
            if tag == "d256_causal" {
                let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
                let planned = plan_attention_with_facts(&pair_bwd, facts).unwrap();
                let pt = planned.tiled_exec.as_ref().expect("pair bwd lowers through lower_tiled_schedule");
                let iface = crate::codegen::cute::schedule::PtxLaunchInterface {
                    params: attention_params(&planned.normalized_spec, planned.uses_tma, false),
                    formal_abi: planned.formal_abi.clone(),
                    samples: planned.samples.clone(),
                    view_bindings: pt.view_bindings.clone(),
                    attention: Some(&planned.normalized_spec),
                    smem_symbol: Some("smem_buf"),
                    minnctapersm: pt.minnctapersm,
                    aux_smem_view: pt.aux_smem_view,
                };
                let mut mutated = crate::codegen::cute::schedule::lower_tiled_schedule(
                    &pt.program,
                    crate::codegen::cute::schedule::NvidiaLowerTarget {
                        sm: planned.normalized_spec.target_sm,
                        interface: Some(iface),
                    },
                )
                .unwrap()
                .kernel;
                let mut stmts = mutated.body.stmts().unwrap().to_vec();
                let mut weakened = 0usize;
                for stmt in &mut stmts {
                    if let crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::ProxyFence { cluster },
                        ..
                    } = stmt
                        && *cluster
                    {
                        *cluster = false;
                        weakened += 1;
                    }
                }
                assert!(weakened >= 2);
                let rings = mutated.body.rings().to_vec();
                mutated.body = crate::codegen::inst::PtxBody::from(stmts).with_rings(&rings);
                mutated.body.samples = planned.samples;
                assert!(
                    certify_kernel::<AttentionPlanError>(
                        Emitter::AttentionBackward,
                        facts,
                        planned.isa_plan,
                        planned.tmem_columns,
                        mutated,
                        planned.formal_abi,
                    )
                    .is_err(),
                    "weakening fence.proxy.async.shared::cluster to shared::cta after peer stores must fail certification"
                );
            }
        }

        // Deep-stage Blackwell backward header (`D=16 st=20 spans.bits + Key bias_grads`) reserves `k_off=2048` cleanly.
        {
            let deep_bwd = AttentionCodegenSpec {
                symbol: "rime_test_bw_bwd_d16_st20_hdr".into(),
                target_sm: TargetSm::Sm100a,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 64,
                block_kv: 128,
                head_dim: 16,
                value_dim: 16,
                stages: 20,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B32,
                surface: AttentionSurface {
                    heads: 4,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                    bias: Some(Bias::Key { rows: false, heads: true }),
                    bias_grads: true,
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 1,
            };
            let emitted = emit_attention_ptx(&deep_bwd).expect("deep-stage bwd header must fit and certify");
            assert!(emitted.smem_bytes > 40 * 1024);
        }

        // Blackwell `split_kv_d256` (`3xK + 2xV`, `lookahead=2`) and `fwd_sparse_meta` (`v_bits`/`v_kids`/`v_uni`
        // published into `v_empty`-bound SMEM + 64-bit visibility mask) certify across dense and sparse shapes.
        for (tag, hd, stages, mask, surface, want_smem) in [
            (
                "d256_split_dense",
                256u32,
                2u32,
                AttentionMask::Causal,
                AttentionSurface { heads: 16, ..AttentionSurface::default() },
                225 * 1024,
            ),
            (
                "d256_split_sparse_ids",
                256,
                2,
                AttentionMask::Causal,
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 16,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                    sinks: Some(Sinks::Head),
                    ..AttentionSurface::default()
                },
                227 * 1024,
            ),
            (
                "d256_split_prologue_sparse_bits",
                256,
                2,
                AttentionMask::Causal,
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 16,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                    gate: Some(Gate {
                        act: GateAct::Sigmoid,
                        per_head: false,
                        scale: 1.0f32.to_bits(),
                        keeps_ungated: false,
                        dtype: crate::codegen::reduction::ReductionIoDType::Bf16,
                    }),
                    query_prologue: Some(QueryPrologue {
                        norm_eps: Some(1e-6f32.to_bits()),
                        rope: Some(Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true }),
                        rope_first: false,
                        keeps: false,
                    }),
                    ..AttentionSurface::default()
                },
                227 * 1024,
            ),
            (
                "d128_combined_sparse_ids",
                128,
                3,
                AttentionMask::SlidingWindow { window_size: 256 },
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 16,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                    ..AttentionSurface::default()
                },
                132 * 1024,
            ),
            (
                "d128_st5_sparse_ids",
                128,
                5,
                AttentionMask::Causal,
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 16,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                    ..AttentionSurface::default()
                },
                199 * 1024,
            ),
        ] {
            let fwd_spec = AttentionCodegenSpec {
                symbol: format!("rime_test_bw_qsa_fwd_{tag}"),
                target_sm: TargetSm::Sm103a,
                direction: AttentionDirection::Forward,
                dtype: MmaDType::Bf16,
                block_q: 128,
                block_kv: 64,
                head_dim: hd,
                value_dim: hd,
                stages,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask,
                softcap: false,
                gqa_ratio: 4,
                swizzle: SwizzleMode::B128,
                surface,
                kv_splits: 1,
                packed_heads: 1,
            };
            let emitted = emit_attention_ptx(&fwd_spec).unwrap_or_else(|e| panic!("qsa fwd {tag}: {e}"));
            let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let smem_cfg = BlackwellFwdSmem::of(
                &fwd_spec,
                NvidiaIsaFamily::BlackwellTcgen05Tmem,
                1,
                emitted.threads_per_block,
                sm103,
            );
            assert_eq!(emitted.smem_bytes, want_smem, "{tag}: unexpected SMEM bytes");
            assert_eq!(smem_cfg.total_smem, want_smem, "{tag}: BlackwellFwdSmem parity");
            assert_eq!(smem_cfg.lookahead, 2, "{tag}: expected lookahead=2");
            if surface.spans.is_some() {
                assert!(smem_cfg.fwd_sparse_meta, "{tag}: expected SMEM sparse metadata path");
                if surface.spans.is_some_and(|s| s.ids) {
                    let fwd_stmts = emitted.module.kernels[0].body.stmts().unwrap();
                    assert!(
                        fwd_stmts.iter().any(|s| matches!(
                            s,
                            crate::codegen::inst::PtxStmt::Op {
                                inst: crate::codegen::inst::PtxInst::Load {
                                    space: crate::codegen::inst::Space::Shared,
                                    dst,
                                    ..
                                },
                                ..
                            } if dst.len() == 4
                        )),
                        "{tag}: expected 16B v4 shared loads for mixed-doc key IDs"
                    );
                }
            }
        }

        // Precomputed per-row `at_most_one` support kernel (`emit_attention_row_support_ptx`) + `O(1)` consumer
        // backward across Ampere, Hopper, and Blackwell (`runs>1`, `bits`, `ids`, `[B, Hq, K]`, `SlidingWindow`).
        for (mask, spans, kid_heads, heads) in [
            (AttentionMask::Causal, KeySpans { runs: 2, ids: false, bits: false }, None, 4u32),
            (AttentionMask::Full, KeySpans { runs: 1, ids: false, bits: true }, None, 4),
            (AttentionMask::Causal, KeySpans { runs: 2, ids: false, bits: true }, None, 4),
            (AttentionMask::SlidingWindow { window_size: 64 }, KeySpans { runs: 1, ids: false, bits: true }, None, 4),
            (AttentionMask::Causal, KeySpans { runs: 1, ids: true, bits: false }, None, 4),
            (AttentionMask::SlidingWindow { window_size: 64 }, KeySpans { runs: 1, ids: true, bits: true }, Some(1), 4),
            (AttentionMask::Causal, KeySpans { runs: 2, ids: true, bits: true }, Some(4), 4),
            (AttentionMask::Causal, KeySpans { runs: 1, ids: true, bits: true }, Some(16), 16),
        ] {
            let scan = emit_attention_row_support_ptx(mask, spans, kid_heads, heads, TargetSm::Sm100a)
                .unwrap_or_else(|e| panic!("row_support {mask:?} {spans:?} {kid_heads:?}: {e}"));
            assert_eq!(scan.formal_abi.scratch_specs.len(), 1);
            assert!(scan.formal_abi.scratch_specs[0].needs_initialized);
            assert!(scan.formal_abi.scratch_specs[0].writes_output);
        }
        // Reject invalid `key_id_heads` directly on `emit_attention_row_support_ptx` (same contract as `plan_attention_with_facts`).
        for (spans, kid_heads, heads) in [
            (KeySpans { runs: 1, ids: true, bits: false }, Some(2), 4),
            (KeySpans { runs: 1, ids: true, bits: false }, Some(0), 4),
            (KeySpans { runs: 1, ids: true, bits: false }, None, 0),
            (KeySpans { runs: 1, ids: false, bits: true }, Some(4), 4),
            (KeySpans { runs: 1, ids: false, bits: true }, Some(1), 4),
        ] {
            assert!(
                matches!(
                    emit_attention_row_support_ptx(AttentionMask::Causal, spans, kid_heads, heads, TargetSm::Sm100a),
                    Err(EmitError::Plan(AttentionPlanError::InvalidGqaRatio))
                ),
                "expected InvalidGqaRatio for {spans:?} kid_heads={kid_heads:?} heads={heads}"
            );
        }
        for (sm, dir, layout, kid_heads, bq, bkv) in [
            (TargetSm::Sm80, AttentionDirection::BackwardDkvDq, AttentionLayout::Bshd, Some(4), 64u32, 64u32),
            (TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, AttentionLayout::Bshd, Some(4), 64, 64),
            (TargetSm::Sm100a, AttentionDirection::BackwardDkvDq, AttentionLayout::Bshd, Some(4), 64, 64),
            (TargetSm::Sm100a, AttentionDirection::BackwardDq, AttentionLayout::Bshd, Some(4), 64, 64),
            (TargetSm::Sm100a, AttentionDirection::BackwardDkvDq, AttentionLayout::Bhsd, None, 64, 64),
            (TargetSm::Sm100a, AttentionDirection::BackwardDkvDq, AttentionLayout::Bhsd, Some(4), 64, 64),
        ] {
            let bwd_sup = AttentionCodegenSpec {
                symbol: format!("rime_test_row_support_{sm:?}_{dir:?}_{layout:?}_{}", kid_heads.unwrap_or(1)),
                target_sm: sm,
                direction: dir,
                block_q: bq,
                block_kv: bkv,
                head_dim: 64,
                value_dim: 64,
                stages: 2,
                gqa_ratio: 2,
                surface: AttentionSurface {
                    layout,
                    heads: 4,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                    key_id_heads: kid_heads,
                    output_only: true,
                    precomputed_support: true,
                    ..AttentionSurface::default()
                },
                ..bshd_fwd("".into(), sm, bq, AttentionMask::Causal, AttentionSurface::default())
            };
            let emitted = emit_attention_ptx(&bwd_sup).unwrap_or_else(|e| panic!("bwd precomputed_support {sm:?} {dir:?}: {e}"));
            assert_eq!(emitted.formal_abi.scratch_specs.len(), 1);
            assert!(emitted.formal_abi.scratch_specs[0].needs_initialized);
            assert!(!emitted.formal_abi.scratch_specs[0].writes_output);
            assert!(emitted.formal_abi.param_roles.contains(&crate::codegen::abi::FormalParamRole::Scratch(0)));
        }
        // Behavioral PTX-machine witness for interval-only (`runs=2`) and bits-only (`runs=1` & `runs=2`)
        // `emit_attention_row_support_ptx` producers, including overlapping singleton runs and a second
        // visible bit across the 32-word (`1024`-key) loop boundary.
        {
            use crate::codegen::numbers::{self, Argument, Shape};
            let u32_bytes = |vals: &[u32]| vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            let read_u32s = |buf: &[u8]| buf.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect::<Vec<u32>>();
            let shape = Shape { grid: [1, 1, 1], block: [128, 1, 1], cluster: [1, 1, 1], shared_bytes: 0, turns: 0 };

            // 1. Interval-only (`Causal`, `runs=2`, `seq_q=4`, `seq_kv=16`):
            //    q=0: [0,16) U [0,16) -> causal [0,1) singleton (0)
            //    q=1: [1,2)  U [1,2)  -> overlapping singleton (0)
            //    q=2: [0,1)  U [2,3)  -> 2 distinct keys (1)
            //    q=3: [5,10) U [8,12) -> empty after causal clip (0)
            let k_int = emit_attention_row_support_ptx(
                AttentionMask::Causal,
                KeySpans { runs: 2, ids: false, bits: false },
                None,
                1,
                TargetSm::Sm100a,
            )
            .unwrap();
            let args_int = [
                ("ptr_span_start", Argument::Buffer { buffer: 0, first: 0 }),
                ("ptr_span_end", Argument::Buffer { buffer: 1, first: 0 }),
                ("ptr_row_support", Argument::Buffer { buffer: 2, first: 0 }),
                ("seq_q", Argument::Word(4)),
                ("seq_kv", Argument::Word(16)),
            ];
            let out_int = numbers::run(
                k_int.module.kernels[0].body.stmts().unwrap(),
                None,
                shape,
                &args_int,
                vec![
                    u32_bytes(&[0, 0, 1, 1, 0, 2, 5, 8]),
                    u32_bytes(&[16, 16, 2, 2, 1, 3, 10, 12]),
                    vec![0u8; 4 * 4],
                ],
            )
            .unwrap();
            assert_eq!(read_u32s(&out_int.buffers[2]), vec![0, 0, 1, 0], "interval-only runs=2 support flags");

            // 2. Bits-only (`Full`, `runs=1` & `runs=2`, `seq_q=4`, `seq_kv=1056`, `words=33`):
            //    q=0: only bit 5 (word 0), overlapped across both runs -> singleton (0)
            //    q=1: bit 5 (word 0) + bit 0 of word 32 (key 1024, across 32-word boundary) -> 2 keys (1)
            //    q=2: only bit 0 of word 32 (words 0..31 empty) -> singleton (0)
            //    q=3: bits 0 & 1 of word 32 (keys 1024, 1025) -> 2 keys (1)
            let mut bits = vec![0u32; 33 * 4];
            bits[0] = 1 << 5;
            bits[1] = 1 << 5;
            bits[32 * 4 + 1] = 1;
            bits[32 * 4 + 2] = 1;
            bits[32 * 4 + 3] = 0b11;
            for runs in [1u32, 2u32] {
                let k_bits = emit_attention_row_support_ptx(
                    AttentionMask::Full,
                    KeySpans { runs, ids: false, bits: true },
                    None,
                    1,
                    TargetSm::Sm100a,
                )
                .unwrap();
                let args_bits = [
                    ("ptr_span_start", Argument::Buffer { buffer: 0, first: 0 }),
                    ("ptr_span_end", Argument::Buffer { buffer: 1, first: 0 }),
                    ("ptr_key_bits", Argument::Buffer { buffer: 2, first: 0 }),
                    ("ptr_row_support", Argument::Buffer { buffer: 3, first: 0 }),
                    ("seq_q", Argument::Word(4)),
                    ("seq_kv", Argument::Word(1056)),
                    ("key_words", Argument::Word(33)),
                ];
                let out_bits = numbers::run(
                    k_bits.module.kernels[0].body.stmts().unwrap(),
                    None,
                    shape,
                    &args_bits,
                    vec![
                        u32_bytes(&vec![0u32; 4 * runs as usize]),
                        u32_bytes(&vec![1056u32; 4 * runs as usize]),
                        u32_bytes(&bits),
                        vec![0u8; 4 * 4],
                    ],
                )
                .unwrap();
                assert_eq!(read_u32s(&out_bits.buffers[3]), vec![0, 1, 0, 1], "bits-only runs={runs} across 32-word boundary");
            }
        }
    }

    #[test]
    fn tiled_program_structural_mutations_affect_emitted_ptx_across_all_five_bwd_families() {
        use rime_schedule::ir::ScheduleOp;
        use rime_schedule::tile_graph::{LoopWalkOrder, TileOpAttachment};

        let make_spec = |symbol: &str,
                         sm: TargetSm,
                         dir: AttentionDirection,
                         bq: u32,
                         bkv: u32,
                         d: u32,
                         st: u32,
                         ctas: u32,
                         cg2: bool,
                         surface: AttentionSurface| AttentionCodegenSpec {
            symbol: symbol.into(),
            target_sm: sm,
            direction: dir,
            dtype: MmaDType::Bf16,
            block_q: bq,
            block_kv: bkv,
            head_dim: d,
            value_dim: d,
            stages: st,
            cluster_ctas: ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: cg2,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface,
            kv_splits: 1,
            packed_heads: 1,
        };
        let dense = AttentionSurface { heads: 4, ..AttentionSurface::default() };
        let two_pass_dkv = AttentionSurface { heads: 4, query_grads: false, ..AttentionSurface::default() };
        let sparse_dkv = AttentionSurface {
            heads: 4,
            query_grads: false,
            spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
            ..AttentionSurface::default()
        };

        let cases = [
            ("bw_ws_dq_d256", make_spec("mut_ws_dq", TargetSm::Sm103a, AttentionDirection::BackwardDq, 128, 64, 256, 2, 1, false, dense)),
            ("bw_128x128_d128", make_spec("mut_128", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, 128, 128, 128, 2, 1, false, dense)),
            ("bw_pair64q_d128", make_spec("mut_pair64q", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, 64, 128, 128, 2, 2, true, dense)),
            ("bw_pk64_dense_d256", make_spec("mut_pk64_d", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, 64, 128, 256, 2, 2, true, two_pass_dkv)),
            ("bw_pk64_sparse_d256", make_spec("mut_pk64_s", TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, 64, 128, 256, 2, 2, true, sparse_dkv)),
            ("hopper_fa3_d128", make_spec("mut_h_d128", TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, 64, 128, 128, 2, 1, false, dense)),
            ("hopper_fa3_d256", make_spec("mut_h_d256", TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, 64, 64, 256, 2, 1, false, dense)),
        ];

        for (tag, spec) in cases {
            let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
            let planned = plan_attention_with_facts(&spec, facts).unwrap_or_else(|e| panic!("{tag}: plan failed: {e}"));
            let pt = planned
                .tiled_exec
                .as_ref()
                .unwrap_or_else(|| panic!("{tag}: must lower through executable PlannedTiledSchedule"));
            let tma_dq = pt.view_bindings.values().any(|b| b.is_tma && b.param_name == "tmap_dq");
            let lower_prog = |prog: &rime_schedule::tile_graph::TiledProgram| {
                let iface = crate::codegen::cute::schedule::PtxLaunchInterface {
                    params: attention_params(&planned.normalized_spec, planned.uses_tma, tma_dq),
                    formal_abi: planned.formal_abi.clone(),
                    samples: planned.samples.clone(),
                    view_bindings: pt.view_bindings.clone(),
                    attention: Some(&planned.normalized_spec),
                    smem_symbol: Some("smem_buf"),
                    minnctapersm: pt.minnctapersm,
                    aux_smem_view: pt.aux_smem_view,
                };
                crate::codegen::cute::schedule::lower_tiled_schedule(
                    prog,
                    crate::codegen::cute::schedule::NvidiaLowerTarget {
                        sm: planned.normalized_spec.target_sm,
                        interface: Some(iface),
                    },
                )
                .map(|out| out.kernel.body.lines().unwrap().join("\n"))
            };
            let base_ptx = lower_prog(&pt.program).unwrap_or_else(|e| panic!("{tag}: baseline lower failed: {e}"));

            // Mutation 1: drop the last `Product` op (and its attachment) -> must change PTX or fail verification.
            let mut drop_prod = pt.program.clone();
            let prod_idx = drop_prod
                .schedule
                .ops
                .iter()
                .rposition(|op| matches!(op, ScheduleOp::Product { .. }))
                .unwrap_or_else(|| panic!("{tag}: expected at least one Product op"));
            drop_prod.schedule.ops.remove(prod_idx);
            drop_prod.op_attachments = drop_prod
                .op_attachments
                .into_iter()
                .filter_map(|(k, v)| match k.cmp(&prod_idx) {
                    std::cmp::Ordering::Less => Some((k, v)),
                    std::cmp::Ordering::Equal => None,
                    std::cmp::Ordering::Greater => Some((k - 1, v)),
                })
                .collect();
            match lower_prog(&drop_prod) {
                Ok(mut_ptx) => assert_ne!(mut_ptx, base_ptx, "{tag}: removing Product must change emitted PTX"),
                Err(_) => {}
            }

            // Mutation 2: flip `LoopDomain.walk_order` -> must change emitted PTX (except sparse scan on batch>1).
            let mut flip_walk = pt.program.clone();
            let mut flipped = false;
            for att in flip_walk.op_attachments.values_mut() {
                if let TileOpAttachment::LoopDomain(dom) = att {
                    dom.walk_order = match dom.walk_order {
                        LoopWalkOrder::Forward => LoopWalkOrder::ReverseCausal,
                        LoopWalkOrder::ReverseCausal | LoopWalkOrder::CyclicFull => LoopWalkOrder::Forward,
                    };
                    flipped = true;
                }
            }
            assert!(flipped, "{tag}: expected LoopDomain attachment");
            let walk_ptx = lower_prog(&flip_walk).unwrap_or_else(|e| panic!("{tag}: walk_order mutation failed: {e}"));
            if tag != "bw_ws_dq_d256" {
                assert_ne!(walk_ptx, base_ptx, "{tag}: flipping LoopDomain.walk_order must change emitted PTX");
            }

            // Mutation 3: drop a `BarrierArrive` -> verification must reject broken barrier balance.
            let mut drop_bar = pt.program.clone();
            let bar_idx = drop_bar
                .schedule
                .ops
                .iter()
                .rposition(|op| matches!(op, ScheduleOp::BarrierArrive { .. }))
                .unwrap_or_else(|| panic!("{tag}: expected BarrierArrive"));
            drop_bar.schedule.ops.remove(bar_idx);
            drop_bar.op_attachments = drop_bar
                .op_attachments
                .into_iter()
                .filter_map(|(k, v)| match k.cmp(&bar_idx) {
                    std::cmp::Ordering::Less => Some((k, v)),
                    std::cmp::Ordering::Equal => None,
                    std::cmp::Ordering::Greater => Some((k - 1, v)),
                })
                .collect();
            assert!(
                lower_prog(&drop_bar).is_err(),
                "{tag}: dropping BarrierArrive must fail TiledProgram verification"
            );
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::codegen::legalize::{
        kani_any_nvidia_target_and_facts, legalize_nvidia_request_with_facts,
    };

    fn check_attention_spec_to_isa_request_and_legalizer(
        direction: AttentionDirection,
        blackwell_dc: bool,
    ) {
        let (target_sm, dtype, swizzle, facts) = kani_any_nvidia_target_and_facts();
        kani::assume(matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) == blackwell_dc);
        let mask = match kani::any::<u8>() % 3 {
            0 => AttentionMask::Full,
            1 => AttentionMask::Causal,
            _ => AttentionMask::SlidingWindow {
                window_size: kani::any(),
            },
        };
        let spec = AttentionCodegenSpec {
            symbol: String::new(),
            target_sm,
            direction,
            dtype,
            block_q: kani::any(),
            block_kv: kani::any(),
            head_dim: kani::any(),
            value_dim: kani::any(),
            stages: kani::any(),
            cluster_ctas: kani::any(),
            allow_nonportable_cluster: kani::any(),
            uses_cta_group_2: kani::any(),
            uses_pdl: kani::any(),
            mask,
            softcap: kani::any(),
            gqa_ratio: kani::any(),
            swizzle,
            // A backward's output gradient in fp32 beside 16-bit operands, or in the call's type.
            surface: AttentionSurface {
                split_grads: direction == AttentionDirection::BackwardDkvDq && passes_take(dtype) && kani::any(),
                ..Default::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        };
        let facts = products_facts(facts, dtype);
        let legalized = spec
            .to_isa_request_with_facts(facts)
            .and_then(|(req, smem, tmem, threads, _)| {
                legalize_nvidia_request_with_facts(req, facts)
                    .map(|plan| (plan, smem, tmem, threads))
            });
        if let Ok((plan, smem, tmem, threads)) = legalized {
            assert!(smem <= plan.max_smem_bytes);
            assert!(tmem <= plan.max_tmem_columns);
            assert!(threads >= 32 && threads <= 1024 && threads % 32 == 0);
            if matches!(direction, AttentionDirection::BackwardDkvDq) {
                assert!(
                    !spec.uses_cta_group_2
                        || (matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                            && spec.supports_blackwell_pair_bwd())
                );
                if matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma) {
                    assert!(spec.head_dim <= 256);
                    assert!(spec.block_kv == 64 || spec.block_kv == 128);
                } else if !matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                    assert!(spec.head_dim <= 256);
                    assert!(
                        spec.block_kv == spec.block_q || (spec.block_q == 64 && spec.block_kv == 128),
                        "mma.sync backward tile must be square or 64x128"
                    );
                }
            }
            if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                assert!(!spec.dtype.is_block_scaled_fp4());
                assert!(tmem >= 32 && tmem.is_power_of_two());
            } else {
                assert_eq!(tmem, 0);
                // `wgmma` multiplies 16-bit types here, `mma.sync` TF32 too, on every target (`products_family`).
                assert!(
                    matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16)
                        || spec.dtype == MmaDType::Tf32
                            && matches!(plan.family, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma)
                );
            }
        } else if target_sm == TargetSm::Sm100a
            && direction == AttentionDirection::Forward
            && dtype == MmaDType::Bf16
            && spec.block_q == 256
            && spec.block_kv == 64
            && spec.head_dim == 128
            && spec.value_dim == 128
            && spec.stages == 2
            && spec.cluster_ctas == 2
            && !spec.allow_nonportable_cluster
            && spec.uses_cta_group_2
            && spec.uses_pdl
            && swizzle == SwizzleMode::B128
        {
            panic!("valid Blackwell 2-CTA BF16 FlashAttention spec must legalize (non-vacuity witness)");
        } else if target_sm == TargetSm::Sm100a
            && direction == AttentionDirection::BackwardDkvDq
            && dtype == MmaDType::Bf16
            && spec.block_q == 128
            && spec.block_kv == 64
            && spec.head_dim == 128
            && spec.value_dim == 128
            && spec.stages == 2
            && spec.cluster_ctas == 1
            && !spec.allow_nonportable_cluster
            && !spec.uses_cta_group_2
            && !spec.uses_pdl
            && swizzle == SwizzleMode::B128
            // Its output gradient in its own type: an fp32 one's words and halves pass the shared memory of this tile.
            && !spec.surface.split_grads
        {
            panic!("valid Blackwell 1-CTA BF16 FlashAttention backward spec must legalize (non-vacuity witness)");
        } else if target_sm == TargetSm::Sm80
            && dtype == MmaDType::Bf16
            && spec.block_q == 64
            && spec.block_kv == 128
            && spec.head_dim == 128
            && spec.value_dim == 128
            && spec.stages == 2
            && spec.cluster_ctas == 1
            && !spec.allow_nonportable_cluster
            && !spec.uses_cta_group_2
            && !spec.uses_pdl
            && swizzle == SwizzleMode::None
            && !spec.surface.split_grads
        {
            panic!("valid Ampere 64x128 BF16 FlashAttention spec must legalize (non-vacuity witness)");
        }
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_attention_fwd_mma_and_hopper_to_isa_request_and_legalizer() {
        check_attention_spec_to_isa_request_and_legalizer(AttentionDirection::Forward, false);
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_attention_fwd_blackwell_to_isa_request_and_legalizer() {
        check_attention_spec_to_isa_request_and_legalizer(AttentionDirection::Forward, true);
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_attention_bwd_mma_and_hopper_to_isa_request_and_legalizer() {
        check_attention_spec_to_isa_request_and_legalizer(AttentionDirection::BackwardDkvDq, false);
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_attention_bwd_blackwell_to_isa_request_and_legalizer() {
        check_attention_spec_to_isa_request_and_legalizer(AttentionDirection::BackwardDkvDq, true);
    }
}
