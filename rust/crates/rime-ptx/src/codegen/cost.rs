//! Prices GEMM, prefill attention, and `rows` launch plans: `rime_facts::work` at the target's catalogued rates and
//! latencies is the analytic price, which `rime_facts::quote` calibrates on GPU receipts and bounds below by physics
//! (`#![forbid(unsafe_code)]`).
//!
//! The planner decides in integers, and Lean proves it. Its default tiles and warp counts come from measured policies;
//! a quote ranks the candidates a caller compares.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use rime_facts::catalog::target_for_sm;
use rime_facts::gbdt::LaunchFeatureInput;
use rime_facts::quote::{Finalist, PlanningContext, finalist, quote, rank_key, pricing_sku};
use rime_facts::work::{
    Chain, PricedTarget, Work, launch_seconds, launch_seconds_with_slots, mode_work_field,
    multiplied, nvfp4_product_depths, units,
};

use crate::codegen::attention::{
    AttentionMask, CausalBandPartition, derive_attention_plan, max_walked_tiles_for_mask,
    normalize_prefill_swizzle,
};
use crate::codegen::attention::plan::{
    AttentionLaunchPlan, AttentionPlanError, AttentionPlanRequest, AttentionScheduleKind,
    blackwell_prefill_consumers, blackwell_prefill_lookahead, forward_part_ctas, prefill_pv_k,
    value_part, value_parts,
    values_share_keys,
};
use crate::codegen::certify::EmitError;
#[cfg(test)]
use crate::codegen::gemm::epilogue::{derive_gemm_plan_for_layout, derive_gemm_plan_for_layout_cluster};
use crate::codegen::gemm::epilogue::{DenseDestination, derive_gemm_plan_for_destination};
use crate::codegen::gemm::grouped::{TgmmLoads, tgmm_mn_copy_vectorizes};
use crate::codegen::gemm::hooked::{Hooked, Hooks, Read, Role, Stored};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmKernelKind, GemmLaunchPlan, GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmReads, GemmScaleMode,
    RawOperand, gemm_stage_trailer_bytes, stages_rows,
    gemv_registers, gemv_resident, weight_only_codes, weight_only_warps, weight_only_cta_occupancy,
};
use crate::codegen::gemm::staging::{
    fragment_read_group_hoist, fragment_read_is_fixed, fragment_read_scaled_e2m1,
    settle_packed_items, settle_packed_plan, settle_threads_for, stage_atom_bytes,
};
use crate::codegen::hooks::emit::Run;
use crate::codegen::hooks::{Axis, Binary, Coordinate, Dtype as HookDtype, Node, Unary};
use crate::codegen::ir::{MmaDType, SwizzleMode};
use crate::codegen::legalize::{IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::gated_read::{
    GatedReadHooks, GatedReadPriceOpts, GatedReadSpec, gated_read_launch_plan,
    gated_read_runtime_vec_elems, gated_read_target_regs,
};
use crate::codegen::rows::hooked::CollapsedHookOut;
use crate::codegen::rows::norm::{
    ROW_NORM_BWD_STREAMING_TARGET_REGS, RowNormOperands, RowNormPriceOpts, derive_row_norm_bwd_plan,
    derive_row_norm_fwd_plan, row_norm_bwd_uses_streaming_reg_target, row_norm_fwd_warp_per_row,
};
use crate::codegen::rows::plan::{
    BLOCK_QUANT_DUAL_SMEM_BYTES, BlockQuantFormat, BlockQuantizeSpec, ChunkedPrefixScanSpec, GatherRowKind,
    GatherRowSpec, MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesSpec, ROW_CONTROL_REGISTERS,
    ResidualMode, RouterSpec, RowCacheTier, RowChainReduce, RowChainSpec, RowNormEpilogue, RowNormKind,
    RowNormSpec, RowSpecError, SINKHORN_WORKING_MATRICES, SinkhornSpec, StreamMixKind, SwigluSpec,
    TopKMaskSpec, derive_persistent_ctas, derive_row_launch_plan,
    sinkhorn_replay_rounds, validate_block_quant_spec, validate_chunked_prefix_scan_spec,
    validate_gather_row_spec,
    validate_mhc_collapsed_spec,
    validate_row_chain_spec, validate_sinkhorn_spec,
    validate_swiglu_spec, validate_top_k_mask_spec,
};
use crate::codegen::rows::pointwise::{
    MhcCollapsedOptions, MhcStreamMixOptions, MixedSourcesOptions, mhc_collapsed_vec_elems,
    mhc_stream_mix_vec_elems_with_options, plan_mhc_stream_mix_launch,
    mixed_sources_est_regs,
    validate_mixed_sources_plan_with_options,
};
use crate::codegen::rows::quantize::{
    BlockQuantizeOptions, RouterGroupScore, RouterOptions, RouterScore,
    block_quantize_per_row_46_legal, block_quantize_untransposed_vec_elems_params,
    block_quantize_uses_tiled_transpose_params, router_uses_cta_histogram, router_warp_grouped,
    router_warp_grouped_eligible, validate_router_plan_with_options,
};
use crate::codegen::rows::row_map::{
    RowMapPriceOpts, RowMapSpec, row_map_smem_bytes, row_map_vec_width_and_regs,
};

/// The device `facts` describes, at its catalogued rates and its own multiprocessor count,
/// cached per `(target_sm, multiprocessors)` so tile ranking never rebuilds `PricedTarget` per candidate.
#[cfg(not(miri))]
pub fn priced_target(facts: &NvidiaTargetFacts) -> Result<std::sync::Arc<PricedTarget>, IsaLegalityError> {
    static TARGETS: std::sync::LazyLock<
        crate::codegen::cache::Cache<(rime_facts::TargetSm, u32), std::sync::Arc<PricedTarget>, ()>,
    > = std::sync::LazyLock::new(crate::codegen::cache::Cache::default);
    TARGETS.get_or_try_build((facts.target_sm, facts.multiprocessors), || {
        let unavailable = |_| IsaLegalityError::CatalogFactUnavailable;
        let mut spec = target_for_sm(facts.target_sm).map_err(unavailable)?;
        spec.multiprocessors = NonZeroU32::new(facts.multiprocessors);
        PricedTarget::new(spec).map(std::sync::Arc::new).map_err(unavailable)
    })
}

#[cfg(miri)]
pub fn priced_target(facts: &NvidiaTargetFacts) -> Result<std::sync::Arc<PricedTarget>, IsaLegalityError> {
    let unavailable = |_| IsaLegalityError::CatalogFactUnavailable;
    let mut spec = target_for_sm(facts.target_sm).map_err(unavailable)?;
    spec.multiprocessors = NonZeroU32::new(facts.multiprocessors);
    PricedTarget::new(spec).map(std::sync::Arc::new).map_err(unavailable)
}

type LaunchGeometry = (i64, i64, u32, u32);
type ScoredLaunchEntry = (Work, LaunchGeometry, u32, i64, Option<rime_facts::work::Serial>, f64);

/// Chip-wide simultaneous CTA slots when Blackwell cluster GPC limits sit below `sms * resident`
/// (e.g. 33 4-CTA clusters = 132 CTAs on a 148-SM B200/B300); `None` when all SMs are available.
fn blackwell_wave_ctas(
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    resident: i64,
) -> Option<i64> {
    if plan.cluster_ctas > 1 && matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        let slots = i64::from(
            crate::codegen::gemm::plan::blackwell_max_active_clusters(
                facts.multiprocessors,
                plan.cluster_ctas,
            )
            .saturating_mul(plan.cluster_ctas),
        );
        let full = i64::from(facts.multiprocessors.max(1)).saturating_mul(resident.max(1));
        if slots > 0 && slots < full {
            return Some(slots);
        }
    }
    None
}

/// Simultaneous CTA wave capacity for `plan`: `blackwell_wave_ctas` or `sms * resident`, capped
/// by `plan.active_ctas` only for persistent non-CLC launches (which cap grid occupancy at one
/// wave of `active_ctas`, whereas non-persistent / CLC launches store total grid tiles there).
fn gemm_wave_ctas(plan: &GemmLaunchPlan, facts: &NvidiaTargetFacts, resident: i64) -> i64 {
    let sms = facts.multiprocessors.max(1);
    let cap = blackwell_wave_ctas(plan, facts, resident)
        .unwrap_or_else(|| i64::from(sms).saturating_mul(resident.max(1)).max(1));
    if plan.persistent && !plan.uses_clc {
        cap.min(i64::from(plan.active_ctas.max(1)))
    } else {
        cap
    }
}

/// Simultaneous whole-cluster wave capacity for `plan`.
fn gemm_wave_clusters(plan: &GemmLaunchPlan, facts: &NvidiaTargetFacts, resident: i64) -> u64 {
    let cluster_ctas = u64::from(plan.cluster_ctas.max(1));
    let wave_ctas = u64::try_from(gemm_wave_ctas(plan, facts, resident).max(1)).unwrap_or(1);
    (wave_ctas / cluster_ctas).max(1)
}

type LaunchScoreEntry = (
    Work,
    LaunchGeometry,
    u32,
    i64,
    Option<rime_facts::work::Serial>,
    f64,
    Option<i64>,
);

fn score_launches_with_slots<F, E, R>(
    facts: &NvidiaTargetFacts,
    family: &str,
    entries: &[LaunchScoreEntry],
    scorer: F,
) -> Result<R, IsaLegalityError>
where
    F: FnOnce(&str, &str, &[LaunchFeatureInput], f64) -> Result<R, E>,
{
    let target = priced_target(facts)?;
    let sku = pricing_sku(facts.target_sm).ok_or(IsaLegalityError::CatalogFactUnavailable)?;
    let mut analytic = 0.0;
    let mut launches = Vec::with_capacity(entries.len());
    for (work, (programs, resident, threads, shared), live_regs, feature_programs, serial, issue_ilp, wave_slots) in entries {
        let warps = f64::from(*threads) / 32.0;
        analytic += launch_seconds_with_slots(work, *programs, &target, *resident, warps * *issue_ilp, *serial, *wave_slots);
        let (programs, resident) = (feature_programs.unsigned_abs(), resident.unsigned_abs());
        launches.push(LaunchFeatureInput {
            work: work.clone(),
            programs,
            resident,
            warps,
            live_regs: f64::from(*live_regs),
            shared_bytes_cta: (*shared).into(),
            wave_slots: wave_slots.filter(|&s| s > 0).map(i64::unsigned_abs),
        });
    }
    scorer(sku, family, &launches, analytic).map_err(|_| IsaLegalityError::CatalogFactUnavailable)
}

fn score_launches_with_features<F, E, R>(
    facts: &NvidiaTargetFacts,
    family: &str,
    entries: &[ScoredLaunchEntry],
    scorer: F,
) -> Result<R, IsaLegalityError>
where
    F: FnOnce(&str, &str, &[LaunchFeatureInput], f64) -> Result<R, E>,
{
    let expanded: Vec<_> = entries
        .iter()
        .map(|(w, g, regs, fp, ser, ilp)| (w.clone(), *g, *regs, *fp, *ser, *ilp, None))
        .collect();
    score_launches_with_slots(facts, family, &expanded, scorer)
}

fn score_launches<F, E, R>(
    facts: &NvidiaTargetFacts,
    family: &str,
    entries: &[(Work, LaunchGeometry, u32)],
    scorer: F,
) -> Result<R, IsaLegalityError>
where
    F: FnOnce(&str, &str, &[LaunchFeatureInput], f64) -> Result<R, E>,
{
    let expanded: Vec<_> = entries
        .iter()
        .map(|(w, g, regs)| (w.clone(), *g, *regs, g.0, None, 1.0))
        .collect();
    score_launches_with_features(facts, family, &expanded, scorer)
}

fn zero_fill_launch(bytes: f64, facts: &NvidiaTargetFacts) -> (Work, LaunchGeometry, u32) {
    let zero_threads = 256u32.min(facts.max_threads_per_block).max(32);
    let zero_resident = i64::from((facts.resident_threads / zero_threads).max(1));
    let zero_programs = (bytes / f64::from(zero_threads * 16)).ceil().max(1.0) as i64;
    let zero_work = Work {
        device_bytes: bytes,
        l2_bytes: bytes,
        kernels: 1.0,
        ..Work::default()
    };
    (zero_work, (zero_programs, zero_resident, zero_threads, 0), 0)
}

/// Hardware physics runtime quote in seconds for clearing `size_bytes` on `facts`' device,
/// sharing the exact 256-thread / 16-byte clear geometry with [`zero_fill_launch`].
pub fn zero_fill_seconds(size_bytes: u64, facts: &NvidiaTargetFacts, priced: &PricedTarget) -> f64 {
    if size_bytes == 0 {
        return 0.0;
    }
    let (work, (programs, resident, threads, _), _) = zero_fill_launch(size_bytes as f64, facts);
    launch_seconds(&work, programs, priced, resident, f64::from(threads) / 32.0, None)
}

/// CM02 GBDT-calibrated runtime quote in seconds for clearing `size_bytes` on `facts`' device,
/// reusing [`zero_fill_launch`] so calibrated multi-launch plans stay on one clock.
pub fn calibrated_zero_fill_seconds(
    size_bytes: u64,
    facts: &NvidiaTargetFacts,
) -> Result<f64, IsaLegalityError> {
    if size_bytes == 0 {
        return Ok(0.0);
    }
    score_launches(facts, "rows", &[zero_fill_launch(size_bytes as f64, facts)], quote)
}

/// Calibrated CM02 timing for one admitted launch plan, optionally carrying the uncalibrated
/// hardware-physics analytic launch time, auxiliary non-launch time, and a structural schedule
/// fingerprint. When a single-anchor fusion compares `fused` against `bare` on the same
/// `schedule_key`, [`LaunchTiming::delta_seconds`] holds `bare`'s calibrated residual multiplier
/// fixed (`scale * (fused_a - bare_a) + (fused_aux - bare_aux)`), matching
/// [`gemm_product_delta_seconds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchTiming {
    calibrated_bits: u64,
    analytic_bits: u64,
    auxiliary_bits: u64,
    schedule_key: Option<u64>,
}

fn canonical_nonneg_bits(secs: f64) -> Option<u64> {
    (secs.is_finite() && secs >= 0.0).then(|| if secs == 0.0 { 0.0f64 } else { secs }.to_bits())
}

impl LaunchTiming {
    pub fn calibrated_only(seconds: f64) -> Option<Self> {
        let bits = canonical_nonneg_bits(seconds)?;
        Some(Self {
            calibrated_bits: bits,
            analytic_bits: bits,
            auxiliary_bits: 0.0f64.to_bits(),
            schedule_key: None,
        })
    }

    pub fn with_schedule(
        calibrated: f64,
        analytic: f64,
        auxiliary: f64,
        schedule_key: Option<u64>,
    ) -> Option<Self> {
        let calibrated_bits = canonical_nonneg_bits(calibrated)?;
        let analytic_bits = canonical_nonneg_bits(analytic)?;
        if !auxiliary.is_finite() {
            return None;
        }
        let auxiliary_bits = if auxiliary == 0.0 { 0.0f64 } else { auxiliary }.to_bits();
        Some(Self { calibrated_bits, analytic_bits, auxiliary_bits, schedule_key })
    }

    pub const fn calibrated_seconds(self) -> f64 {
        f64::from_bits(self.calibrated_bits)
    }

    pub const fn analytic_seconds(self) -> f64 {
        f64::from_bits(self.analytic_bits)
    }

    pub const fn auxiliary_seconds(self) -> f64 {
        f64::from_bits(self.auxiliary_bits)
    }

    pub const fn schedule_key(self) -> Option<u64> {
        self.schedule_key
    }

    /// Time delta (`fused - bare`, seconds) between two single-anchor launches, holding `bare`'s
    /// calibrated residual ratio fixed when both launches share the exact same schedule key.
    pub fn delta_seconds(bare: Self, fused: Self) -> f64 {
        if bare.schedule_key.is_some()
            && bare.schedule_key == fused.schedule_key
            && bare.analytic_seconds() > 0.0
        {
            let bare_launch_q = (bare.calibrated_seconds() - bare.auxiliary_seconds()).max(0.0);
            let scale = if bare_launch_q.is_finite() {
                bare_launch_q / bare.analytic_seconds()
            } else {
                1.0
            };
            scale * (fused.analytic_seconds() - bare.analytic_seconds())
                + (fused.auxiliary_seconds() - bare.auxiliary_seconds())
        } else {
            fused.calibrated_seconds() - bare.calibrated_seconds()
        }
    }
}

struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl std::hash::Hasher for Fnv64 {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// CM02 GBDT-calibrated runtime quote (seconds) for one launch on `family` (plus any leading
/// zero-fill clears in `clear_bytes`), sharing [`score_launches`] and [`zero_fill_launch`] with
/// [`row_plan_seconds`] so Stage 4/5/6 fusion comparisons live on one calibrated clock.
pub fn calibrated_launch_seconds(
    facts: &NvidiaTargetFacts,
    family: &str,
    work: Work,
    geometry: (i64, i64, u32, u32),
    clear_bytes: &[u64],
) -> Result<f64, IsaLegalityError> {
    let mut entries = Vec::with_capacity(1 + clear_bytes.len());
    for &bytes in clear_bytes {
        if bytes > 0 {
            entries.push(zero_fill_launch(bytes as f64, facts));
        }
    }
    entries.push((work, geometry, 0));
    score_launches(facts, family, &entries, quote)
}

/// Hardware work summary for one generic vectorized pointwise/elementwise launch priced via
/// [`raw_pointwise_seconds`] on the `"rows"` calibrated clock.
#[derive(Debug, Clone, Copy, Default)]
pub struct PointwiseWork {
    pub io_bytes: u64,
    pub out_bytes: u64,
    pub operations: f64,
    pub exponentials: f64,
    pub conversions: f64,
    pub live_regs: u32,
}

/// CM02 GBDT-calibrated standalone runtime quote (seconds) for one vectorized pointwise/elementwise
/// launch (`loops` 16B-vectorized grid), priced on the exact same `"rows"` `quote` clock and
/// `rows_resident` occupancy model as [`row_plan_seconds`].
pub fn raw_pointwise_seconds(
    pw: PointwiseWork,
    facts: &NvidiaTargetFacts,
) -> Result<f64, IsaLegalityError> {
    let threads = 256u32.min(facts.max_threads_per_block).max(32);
    let live_regs = pw.live_regs.max(32);
    let resident = rows_resident(facts, threads, 0, live_regs)?;
    let programs = i64::try_from(pw.out_bytes.max(1).div_ceil(u64::from(threads) * 16).max(1))
        .unwrap_or(i64::MAX);
    let bytes_f = pw.io_bytes as f64;
    let work = Work {
        device_bytes: bytes_f,
        l2_bytes: bytes_f,
        operations: pw.operations,
        exponentials: pw.exponentials,
        conversions: pw.conversions,
        kernels: 1.0,
        ..Work::default()
    };
    score_launches(facts, "rows", &[(work, (programs, resident, threads, 0), live_regs)], quote)
}

fn score_launch<F, E, R>(
    facts: &NvidiaTargetFacts,
    family: &str,
    work: Work,
    geometry: (i64, i64, u32, u32),
    live_regs: u32,
    scorer: F,
) -> Result<R, IsaLegalityError>
where
    F: FnOnce(&str, &str, &[LaunchFeatureInput], f64) -> Result<R, E>,
{
    score_launches(facts, family, &[(work, geometry, live_regs)], scorer)
}

/// The tensor-core work of `flops` products of `dtype`.
pub(crate) fn products_of(dtype: MmaDType, flops: f64) -> Option<Work> {
    let mode = match dtype {
        MmaDType::Bf16 | MmaDType::F16 => "16bit",
        MmaDType::Tf32 => "tf32",
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => "8bit",
        MmaDType::NvFp4 | MmaDType::MxFp4 => return None,
    };
    multiplied(mode_work_field(mode), flops).ok()
}

/// Longest per-CTA K-step walk for one tile (`ring.rs:1788-91` divides dense K tiles across splits;
/// `grouped.rs` divides each group's rows across TGMM splits).
fn gemm_cta_k_steps(req: &GemmPlanRequest, plan: &GemmLaunchPlan) -> u32 {
    match req.kind {
        GemmKernelKind::GroupedTgmm => {
            let m_per_g = req.m.div_ceil(req.groups.max(1));
            let split_rows = m_per_g.div_ceil(plan.splits.max(1));
            split_rows.div_ceil(plan.tile_k)
        }
        GemmKernelKind::Dense => req.k.div_ceil(plan.tile_k).div_ceil(plan.splits.max(1)),
        _ => req.k.div_ceil(plan.tile_k),
    }
}

/// Whether a 2-CTA paired-interior MN-major `GroupedTgmm` executes a terminal partial-tail peer
/// `pfull_bars` relay on any non-empty split slice of a balanced group (checking both the regular
/// split width `sp_sz = ceil(glen / splits)` and the final non-empty split `last_rows`, matching
/// `grouped::emit_tgmm_tile_header`).
fn blackwell_tgmm_has_partial_tail(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    reads: GemmReads,
) -> bool {
    if req.kind != GemmKernelKind::GroupedTgmm
        || !crate::codegen::gemm::ring::blackwell_tgmm_mn_paired_tail(
            *req,
            *plan,
            TgmmLoads::planned(*req, *plan, reads),
        )
    {
        return false;
    }
    let g = req.groups.max(1);
    let splits = plan.splits.max(1);
    let group_has_tail = |glen: u32| -> bool {
        if glen == 0 {
            return false;
        }
        let sp_sz = glen.div_ceil(splits);
        let rem = glen % sp_sz;
        let last_rows = if rem == 0 { sp_sz } else { rem };
        !sp_sz.is_multiple_of(plan.tile_k) || !last_rows.is_multiple_of(plan.tile_k)
    };
    group_has_tail(req.m.div_ceil(g)) || group_has_tail(req.m / g)
}

/// Interior MN-major TMA stages arrive directly on `full_bars` (no aux handoff); only non-TMA
/// software copiers with hooks or unaligned rows serialize through generic shared writes + fence.
fn blackwell_tgmm_handoff(req: &GemmPlanRequest, plan: &GemmLaunchPlan, reads: GemmReads) -> bool {
    if !req.kind.is_tgmm() { return false; }
    let TgmmLoads::MnMajor { a, b } = TgmmLoads::planned(*req, *plan, reads) else { return false };
    let asynchronous = |columns| crate::codegen::gemm::grouped::mn_row_byte_align(req.dtype, columns) >= 4;
    (!a.tma && (reads.a.is_some() || !asynchronous(req.n)))
        || (!b.tma && (reads.b.is_some() || !asynchronous(req.k)))
}

/// Expected M-row tile count across `req.groups` ragged expert groups (shared by `gemm_tiles`,
/// `gemm_work`, and `plan::plan_block_scaled_was_a_gmm`). Balanced groups distribute `req.m` into
/// `rem` groups of `base + 1` rows and `active_g - rem` groups of `base` rows.
fn grouped_m_tiles(req: &GemmPlanRequest, tile_m: u32) -> u64 {
    crate::codegen::gemm::plan::balanced_grouped_m_tiles(req.m, product_groups(req), tile_m)
}

/// Total K-ring iterations one CTA executes across its full persistent tile walk (or one tile
/// when non-persistent). Persistent kernels keep `%r_stage`/`%r_par` live across tile exits, so
/// stage wrap-around depends on `cta_ring_steps > plan.stages`, not one tile's K steps.
fn cta_ring_steps(req: &GemmPlanRequest, plan: &GemmLaunchPlan, k_steps: u32) -> u64 {
    let tiles_per_cta = if plan.persistent {
        let total_tiles = gemm_tiles(req, plan).unwrap_or(1);
        let active_clusters = u64::from((plan.active_ctas / plan.cluster_ctas.max(1)).max(1));
        total_tiles.div_ceil(active_clusters).max(1)
    } else {
        1
    };
    tiles_per_cta.saturating_mul(u64::from(k_steps))
}

/// Buffered ring stages hiding copy latency ahead of the active MMA in `KWalk`.
/// On Blackwell `tcgen05`, when the CTA's full persistent ring walk wraps (`cta_ring_steps > stages`),
/// one stage is actively consumed by the MMA, leaving `(stages - 1)` buffered slots (clamped to
/// `k_steps` so a persistent 1-K-step tile with `stages >= 2` still buffers the next tile in slot 1).
fn ring_eff_stages(req: &GemmPlanRequest, plan: &GemmLaunchPlan, k_steps: u32) -> u32 {
    let cta_wraps = cta_ring_steps(req, plan, k_steps) > u64::from(plan.stages);
    if matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem) && cta_wraps {
        plan.stages.saturating_sub(1).min(k_steps)
    } else {
        plan.stages.min(k_steps)
    }
}

/// Total logical output tiles (including split-K partitions, excluding cluster replicas).
fn gemm_tiles(req: &GemmPlanRequest, plan: &GemmLaunchPlan) -> Option<u64> {
    Some(match req.kind {
        GemmKernelKind::Dense => u64::from(req.m.div_ceil(plan.tile_m))
            * u64::from(req.n.div_ceil(plan.tile_n * plan.blackwell_a_mcast_peers()))
            * u64::from(plan.splits.max(1)),
        GemmKernelKind::GroupedGmm => {
            grouped_m_tiles(req, plan.tile_m) * u64::from(req.n.div_ceil(plan.tile_n))
        }
        GemmKernelKind::GroupedTgmm => u64::from(req.groups.max(1))
            * u64::from(req.n.div_ceil(plan.tile_m))
            * u64::from(req.k.div_ceil(plan.tile_n))
            * u64::from(plan.splits.max(1)),
        _ => return None,
    })
}

/// What one program waits for in turn: each step's products, which add to the last step's, the barrier
/// that ends the step, and its copy. Hopper warp-specialized, Blackwell 3-role `tcgen05` TMA, and
/// `mma.sync` ring loops overlap copies across the multi-stage ring; only serial fallback loops wait
/// on each step's copy in series.
/// Per-launch host/stream overhead for an extra kernel launch (such as split-K finish/zero-fill
/// or a separate consumer kernel eliminated by fusion), priced on one shared catalog clock:
/// `step_seconds` (falling back to `fixed_seconds` then `launch_seconds`/pinned gap) plus
/// back-to-back `handoff_seconds`.
pub fn extra_kernel_launch_seconds(facts: NvidiaTargetFacts) -> f64 {
    let Ok(target) = priced_target(&facts) else {
        return 0.0;
    };
    let spec = target.spec();
    let pinned_gap = pricing_sku(facts.target_sm)
        .and_then(rime_facts::catalog::pinned_facts_for)
        .and_then(|p| p.launch_kernel_gap_ps)
        .map_or(0.0, |ps| (ps as f64) * 1e-12);
    if let Some(p) = PlanningContext::current().profile()
        && pricing_sku(facts.target_sm) == Some(p.sku())
    {
        return p.launch_gap_seconds() + spec.handoff_seconds().unwrap_or_default();
    }
    let launch = spec.launch_seconds().unwrap_or(pinned_gap);
    let fixed = spec.fixed_seconds().unwrap_or(launch);
    let handoff = spec.handoff_seconds().unwrap_or_default();
    let step_launch = spec
        .fixed_seconds()
        .and_then(|_| spec.step_seconds())
        .unwrap_or(fixed)
        .max(launch);
    step_launch + handoff
}

/// Split-K pairing mode for dense GEMM pricing: whole single launch, unordered atomic
/// single-plane scratch `[M, N]` + finish, or ordered partial-plane scratch `[S, M, N]` +
/// fixed-order FP32 finish (bit-exact deterministic, zero atomics, zero memset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PairMode {
    #[default]
    Whole,
    Atomic,
    Ordered,
}

impl PairMode {
    pub const fn is_pair(self) -> bool {
        !matches!(self, Self::Whole)
    }
}

/// Epilogue drain mode carried across tile ranking, cache keys, and quotes so Blackwell TMA vs
/// LSU drain pricing and `mma.sync` coalesced SMEM reduction pricing match emission exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) struct DrainMode {
    /// Distinguish epilogues with the same drain geometry during live timing.
    oracle_epilogue: Option<u64>,
    pub(crate) elem_ops: bool,
    pub(crate) pair: PairMode,
    pub(crate) inline_stores: bool,
    pub(crate) has_b_col_scales: bool,
    pub(crate) has_input_scales: bool,
    pub(crate) blocks_was_a_vec16: bool,
    pub(crate) input_tiled_scales: bool,
    pub(crate) b_tiled_scales: bool,
    pub(crate) b_parted: bool,
    pub(crate) side_f32_count: u8,
    pub(crate) side_f16_count: u8,
}

impl DrainMode {
    pub(crate) const fn is_pair(self) -> bool {
        self.pair.is_pair()
    }

    pub(crate) fn from_epilogue(
        scales: crate::codegen::gemm::GemmEpilogueScales,
        hooks: Hooks<'_>,
        pair: PairMode,
    ) -> Self {
        let whole = !pair.is_pair();
        let (side_f32_count, side_f16_count) = if whole && !scales.has_input_scales() {
            crate::codegen::gemm::ring::blackwell_hooked_2d_side_counts(hooks.epilogue)
        } else {
            (0, 0)
        };
        Self {
            oracle_epilogue: (whole && (scales.any() || hooks.epilogue.is_some()) && PlanningContext::cache_id() != 0)
                .then(|| fingerprint((scales.to_mask(), hooks.epilogue))),
            elem_ops: whole && (scales.has_b_column_scales || hooks.epilogue.is_some()),
            pair,
            inline_stores: whole && hooks.epilogue_has_inline_stores(),
            has_b_col_scales: whole && scales.has_b_column_scales,
            has_input_scales: whole && scales.has_input_scales(),
            blocks_was_a_vec16: whole
                && crate::codegen::gemm::weight_only::hook_blocks_was_a_vec16(hooks.epilogue),
            input_tiled_scales: false,
            b_tiled_scales: false,
            b_parted: false,
            side_f32_count,
            side_f16_count,
        }
    }

    pub(crate) const fn with_tiled_scales(
        self,
        input_tiled_scales: bool,
        b_tiled_scales: bool,
    ) -> Self {
        Self {
            input_tiled_scales,
            b_tiled_scales: b_tiled_scales || input_tiled_scales,
            ..self
        }
    }

    pub(crate) const fn dense_destination(self) -> DenseDestination {
        DenseDestination {
            scratch: self.is_pair(),
            elem_ops: self.elem_ops,
            inline_stores: self.inline_stores,
            side_f32_count: self.side_f32_count,
            side_f16_count: self.side_f16_count,
        }
    }
}

/// Whether a Hopper `wgmma` schedule emits `WsRing::consume_wgmma_read` (`wgmma.wait_group 0` per
/// K-step): true at `stages < 3` (`ring.rs:475`) and for per-step scales (`persistent.rs:1892`,
/// `grouped.rs:1493,5629`) which read accumulators after every K-step.
fn hopper_drains_each_step(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    family: NvidiaIsaFamily,
) -> bool {
    matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
        && (plan.stages < 3 || req.scale_mode.is_per_step())
}

/// Actual Blackwell `tcgen05` Split-K reduction path in `product_price` (`reduced`), derived
/// directly from `persistent::blackwell_smem_epilogue` and `ring.rs`'s SMEM/vector dispatch
/// predicates so emitted `cp.reduce.async.bulk` vs coalesced/quad/scalar reductions stay exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlackwellDrainKind {
    TmaStore(crate::codegen::gemm::ring::BlackwellTmaEpilogue),
    SmemCoalesced { sub_bytes: u32, stage_elem_bytes: u32, vec_bytes: u32 },
    WasATranspose { vec_bytes: u32, full_n_cols: u32, partial_n_cols: u32 },
    DirectVector(u32),
    DirectScalar,
}

fn blackwell_drain_kind(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    family: NvidiaIsaFamily,
    drain: DrainMode,
) -> Option<BlackwellDrainKind> {
    if !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !matches!(
            req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
        )
        || req.output_dtype.is_block_quant()
    {
        return None;
    }
    if crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan)
        || crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan)
    {
        // Shared `weight_only::emit_tcgen05_was_a_epilogue_and_tail` drains TMEM through an FP32
        // SMEM transpose buffer into 16B vectorized stores on full aligned N tiles and scalar
        // stores on partial N tails or ineligible hooks/scales.
        let elem_bytes = req.output_dtype.element_bytes().max(1);
        let is_gated = req.epilogue.is_gated_packed();
        let cta_div = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
        let out_n = if is_gated { req.n / 2 } else { req.n };
        let out_tile_n = (if is_gated { plan.tile_n / 2 } else { plan.tile_n }) / cta_div;
        let can_vec16 = !drain.is_pair()
            && crate::codegen::gemm::weight_only::was_a_epilogue_supports_vec16(
                *req,
                drain.has_b_col_scales,
                drain.blocks_was_a_vec16,
            )
            && (u64::from(out_n) * u64::from(elem_bytes)).is_multiple_of(16);
        let (vec_bytes, full_n_cols, partial_n_cols) = if can_vec16 && out_tile_n > 0 {
            let full = (out_n / out_tile_n).saturating_mul(out_tile_n);
            (16, full, out_n.saturating_sub(full))
        } else {
            (elem_bytes, 0, out_n)
        };
        return Some(BlackwellDrainKind::WasATranspose {
            vec_bytes,
            full_n_cols,
            partial_n_cols,
        });
    }
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    if let Some(ep) = crate::codegen::gemm::persistent::blackwell_smem_epilogue(
        *req,
        *plan,
        family,
        drain.elem_ops,
        drain.is_pair(),
        drain.inline_stores,
    ) {
        return Some(BlackwellDrainKind::TmaStore(ep));
    }
    if crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(*req, *plan) {
        let elem_bytes = req.output_dtype.element_bytes();
        let out_row_bytes = u64::from(req.n).saturating_mul(u64::from(elem_bytes));
        let vec_bytes = if out_row_bytes.is_multiple_of(16) { 16 } else { elem_bytes };
        return Some(BlackwellDrainKind::SmemCoalesced {
            sub_bytes: 128,
            stage_elem_bytes: elem_bytes,
            vec_bytes,
        });
    }
    let base_off = plan
        .stage_stride_bytes
        .saturating_mul(plan.stages)
        .saturating_add(gemm_stage_trailer_bytes(plan.stages));
    let ep_slack = plan.smem_bytes.saturating_sub(base_off);
    let (bw_rb, _, _) = crate::codegen::gemm::ring::blackwell_lsu_epilogue_smem_box(
        *req, *plan, cta_div, drain.elem_ops, ep_slack,
    );
    let dense_split_k = plan.splits > 1 && (req.kind.is_dense() || req.kind.is_tgmm());
    let (chunk, coalesced_acc) = crate::codegen::gemm::ring::blackwell_tcgen05_lsu_drain_chunk(
        *req,
        drain.elem_ops,
        *plan,
        cta_div,
        bw_rb > 0,
        dense_split_k,
        false,
    );
    let elem_bytes = req.output_dtype.element_bytes();
    let sub_bytes = crate::codegen::gemm::ring::blackwell_smem_coalesced_sub_bytes(
        bw_rb,
        chunk,
        plan.tile_m / cta_div,
        req.output_dtype,
        dense_split_k,
        true,
        coalesced_acc,
        false,
    );
    if sub_bytes > 0 {
        let stage_elem_bytes = crate::codegen::gemm::ring::blackwell_smem_coalesced_stage_dtype(
            req.output_dtype,
            coalesced_acc,
        )
        .element_bytes();
        let vec_bytes = crate::codegen::gemm::ring::blackwell_smem_coalesced_vec_bytes(
            req.output_dtype,
            coalesced_acc,
            sub_bytes,
        );
        return Some(BlackwellDrainKind::SmemCoalesced { sub_bytes, stage_elem_bytes, vec_bytes });
    }
    let vec_bytes = crate::codegen::gemm::ring::blackwell_coalesced_vec_bytes(
        req.output_dtype,
        chunk,
        dense_split_k,
        true,
    );
    let out_n = if req.kind.is_tgmm() {
        req.k
    } else if req.epilogue.is_gated_packed() {
        req.n / 2
    } else {
        req.n
    };
    if vec_bytes > 0 && (u64::from(out_n) * u64::from(elem_bytes)).is_multiple_of(u64::from(vec_bytes)) {
        Some(BlackwellDrainKind::DirectVector(vec_bytes))
    } else {
        Some(BlackwellDrainKind::DirectScalar)
    }
}

/// Exposed fraction of one Hopper tile's epilogue drain on a CTA's critical chain:
/// 2-WG ping-pong overlaps WG 0's drain with WG 1's next tile (`1 / tiles_per_cta`),
/// while 1-WG and cooperative 2-WG stall on every tile's drain (`1.0`).
fn hopper_pingpong_drain_share(req: &GemmPlanRequest, plan: &GemmLaunchPlan) -> Option<f64> {
    if !plan.pingpong {
        return Some(1.0);
    }
    let total_tiles = gemm_tiles(req, plan)?;
    let a_m_mult = if crate::codegen::gemm::plan::hopper_mcast_2x1(plan) {
        plan.cluster_ctas
    } else {
        1
    };
    let active_clusters = (plan.active_ctas / a_m_mult).max(1);
    Some(1.0 / (total_tiles.div_ceil(u64::from(active_clusters)).max(1) as f64))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProducerRole {
    /// Warps executing operand copy/settle/hook decode into SMEM (e.g. settle warps or TGMM copy warps).
    Decode,
    /// Separate TMA tail-zeroing/handoff warp running in parallel with copy/decode warps.
    TmaZero,
}

/// Execution chains for one tile launch of `req` under `plan`.
#[cfg(test)]
fn gemm_chains(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    family: NvidiaIsaFamily,
    reads: GemmReads,
    drain: DrainMode,
    store_priced: bool,
) -> Option<Vec<Chain>> {
    gemm_chains_with_decode(req, plan, family, reads, drain, store_priced, None, 0.0, None, 1)
}

/// Execution chains for one tile launch of `req` under `plan`, routing optional producer/inline
/// decode time `(decode_secs, inline_consumer)` by producer role before combining one-stage waits.
#[allow(clippy::too_many_arguments)]
fn gemm_chains_with_decode(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    family: NvidiaIsaFamily,
    reads: GemmReads,
    drain: DrainMode,
    store_priced: bool,
    decode: Option<(f64, bool)>,
    aux_scale_secs: f64,
    wave_clusters: Option<u64>,
    residual_slices: u8,
) -> Option<Vec<Chain>> {
    let slice_ops_mult = f64::from(residual_slices.max(1));
    let slice_mma_mult = if residual_slices == 2 { 3.0 } else { 1.0 };
    let k_steps = gemm_cta_k_steps(req, plan);
    let steps = f64::from(k_steps);
    // Catalog MMA chain latencies (`Clocked.product`, `Clocked.mma`) are calibrated at one 128-byte
    // K-row (`row_k = 64` BF16/F16, `128` FP8, `256` FP4, `32` TF32); scale per-step MMA products
    // and columns by `tile_k / row_k` so wider K tiles pay their real MMA depth instead of looking
    // proportionally faster.
    let row_k = 1024 / req.dtype.element_bits();
    let k_units = f64::from(plan.tile_k) / f64::from(row_k);
    let mma_steps = steps * k_units;
    let hopper_mma_steps = mma_steps;
    let columns = mma_steps * f64::from(plan.tile_n);
    // Hopper `wgmma.m64nNk16` runs at a 64-column minimum full-rate pipeline window; narrower
    // `N < 64` tiles (e.g. `m64n32k16`) execute at half tensor-core throughput.
    let hopper_columns = mma_steps * f64::from(plan.tile_n.max(64));
    // A CTA stages its part of the tile's rows (a cluster pair's half of A; a Hopper or
    // 1-CTA Blackwell dense one-M-tile TMA product's A box is `req.m` rows, while 2-slice residual
    // always stages full `local_m` rows per plane).
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let hopper_mcast = crate::codegen::gemm::plan::hopper_mcast_2x1(plan);
    let a_m_mult = if hopper_mcast { plan.cluster_ctas } else { cta_div };
    let local_a_rows = if residual_slices == 2 {
        plan.tile_m / cta_div
    } else {
        crate::codegen::gemm::persistent::dense_a_box_rows(req, plan)
    };
    let a_rows = local_a_rows * a_m_mult;
    let sf_smem_per_cta = if req.scale_mode.is_block_scaled() {
        f64::from(crate::codegen::gemm::plan::block_scale_smem_bytes_per_stage(
            *req, family, plan.uses_tma, plan.tile_n, plan.tile_k,
        ))
    } else {
        0.0
    };
    let staged = if crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan) {
        let a_row = f64::from(plan.tile_k) * f64::from(req.dtype.element_bits()) / 8.0;
        steps
            * (f64::from(local_a_rows) * a_row
                + f64::from(plan.tile_n) * weight_bytes(req.scale_mode, plan.tile_k))
    } else if crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan) {
        let row_b = f64::from(plan.tile_k) * f64::from(req.dtype.element_bits()) / 8.0;
        let sf_b = f64::from(crate::codegen::gemm::plan::block_scaled_was_a_sf_slots(
            req.dtype,
            plan.tile_k,
        )) * 1024.0;
        steps * (f64::from((plan.tile_m + plan.tile_n) / cta_div) * row_b + sf_b)
    } else {
        steps * (stage_payload(req, plan, a_rows) / f64::from(a_m_mult) + sf_smem_per_cta)
            * slice_ops_mult
    };
    // Price scalarized Hopper epilogue fallback when SMEM-staged/TMA epilogue does not fit, and
    // Hopper's TMA epilogue drain (`fence.proxy.async` + `cp.async.bulk.wait_group`) when it does.
    // In 2-WG ping-pong (`plan.pingpong`), the peer consumer warpgroup runs the next tile's WGMMAs
    // while this tile drains, leaving only `1 / tiles_per_cta` of the drain exposed on the CTA's
    // critical chain; 1-WG and cooperative 2-WG stall on the drain between every tile.
    let (ep_stores, ep_store_bytes, ep_tma_fences, ep_tma_fence_bytes, ep_tma_barriers) =
        if matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
            && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm)
            && !req.output_dtype.is_block_quant()
        {
            // `product_price` replaces dense Hopper Split-K (`splits > 1`) stores/barriers with the
            // calibrated `cp.reduce.async.bulk` drain; omit non-reduced TMA epilogue syncs there so
            // `extra_barriers` is never charged twice.
            let hopper_ep = (!drain.is_pair() && !(plan.splits > 1 && req.kind.is_dense()))
                .then(|| crate::codegen::gemm::persistent::hopper_smem_epilogue(*req, *plan, family))
                .flatten();
            let out_tile_n = if req.epilogue.is_gated_packed() { plan.tile_n / 2 } else { plan.tile_n };
            let local_m = if hopper_mcast { plan.tile_m / plan.cluster_ctas } else { plan.tile_m };
            let out_bytes =
                f64::from(local_m) * f64::from(out_tile_n) * f64::from(req.output_dtype.element_bytes());
            let thr = f64::from((plan.warpgroups * 128).max(1));
            if let Some(ep) = hopper_ep {
                if !store_priced {
                    // Only charge SMEM/TMA epilogue syncs when the target's LSU `store_latency`
                    // is calibrated too; otherwise TMA/SMEM pays drain latency while scalar LSU pays 0.
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    let subtiles = f64::from(ep.subtiles.max(1));
                    if req.kind.is_dense() {
                        // Wide double-buffered swizzled Hopper TMA epilogues (`atom >= 64 B` and
                        // `bufs >= 2`) overlap across subtiles, leaving one exposed drain amortized
                        // by ping-pong; narrow unswizzled boxes (`atom < 64 B`) and single-buffered
                        // multi-subtile epilogues (`bufs == 1 && subtiles > 1`) serialize per batch.
                        let drain_share = hopper_pingpong_drain_share(req, plan)?;
                        if ep.atom_bytes < 64 || (ep.bufs == 1 && ep.subtiles > 1) {
                            let batches = f64::from(ep.batch_count());
                            (
                                0.0,
                                0.0,
                                drain_share * batches,
                                out_bytes * drain_share,
                                2.0 * drain_share * batches,
                            )
                        } else {
                            (0.0, 0.0, drain_share, out_bytes * drain_share, drain_share)
                        }
                    } else {
                        // Grouped SMEM-coalesced epilogue (`grouped.rs:967,1028,1066`): POST + NEXT
                        // WG barriers and 16 B vectorized global LSU stores per subtile (no proxy fence).
                        (out_bytes / (thr * 16.0), out_bytes / thr, 0.0, 0.0, 2.0 * subtiles)
                    }
                }
            } else {
                let elems_per_thr = f64::from(local_m * out_tile_n) / thr;
                let paired = req.kind.is_dense()
                    && !drain.is_pair()
                    && crate::codegen::gemm::epilogue::hopper_plain_acc_pair_eligible(
                        *req,
                        req.epilogue.is_gated_packed(),
                        drain.elem_ops,
                        crate::codegen::gemm::epilogue::GemmEpilogueScales::default(),
                    );
                let stores = if paired { elems_per_thr / 2.0 } else { elems_per_thr };
                (
                    stores,
                    elems_per_thr * f64::from(req.output_dtype.element_bytes()),
                    0.0,
                    0.0,
                    0.0,
                )
            }
        } else if let Some(bw_drain) = blackwell_drain_kind(req, plan, family, drain) {
            let local_m = plan.tile_m / cta_div;
            let out_tile_n = if req.epilogue.is_gated_packed() {
                plan.tile_n / 2
            } else {
                plan.tile_n
            };
            let out_bytes =
                f64::from(local_m) * f64::from(out_tile_n) * f64::from(req.output_dtype.element_bytes());
            match bw_drain {
                BlackwellDrainKind::TmaStore(_) => {
                    if store_priced {
                        let total_tiles = gemm_tiles(req, plan)?;
                        let active_clusters = (plan.active_ctas / plan.cluster_ctas.max(1)).max(1);
                        let tiles_per_cta = total_tiles.div_ceil(u64::from(active_clusters)).max(1) as f64;
                        // Double-buffered TMEM (`tmem_turns > 1`) overlaps epilogue drains across
                        // waves (`1 / tiles_per_cta` exposed); single-turn TMEM (`tmem_turns == 1`,
                        // e.g. wide-N `256×384`/`256×512`) serializes every chunk's fence + barrier
                        // on every wave before the next wave's MMA can start.
                        let drain_share = if plan.tmem_turns > 1 { 1.0 / tiles_per_cta } else { 1.0 };
                        let chunks = if plan.tmem_turns > 1 {
                            1.0
                        } else {
                            (out_bytes / 16_384.0).max(1.0)
                        };
                        (
                            0.0,
                            0.0,
                            drain_share * chunks,
                            out_bytes * drain_share,
                            drain_share * chunks,
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0, 0.0)
                    }
                }
                BlackwellDrainKind::SmemCoalesced { vec_bytes, .. } => {
                    (out_bytes / (128.0 * f64::from(vec_bytes)), out_bytes / 128.0, 0.0, 0.0, 0.0)
                }
                BlackwellDrainKind::WasATranspose { vec_bytes, full_n_cols, partial_n_cols } => {
                    let elem_bytes = f64::from(req.output_dtype.element_bytes().max(1));
                    let total_cols = f64::from((full_n_cols + partial_n_cols).max(1));
                    let avg_stores_per_col = (f64::from(full_n_cols) * elem_bytes / f64::from(vec_bytes)
                        + f64::from(partial_n_cols))
                        / total_cols;
                    (
                        f64::from(local_m * out_tile_n) * avg_stores_per_col / 128.0,
                        out_bytes / 128.0,
                        0.0,
                        0.0,
                        0.0,
                    )
                }
                BlackwellDrainKind::DirectVector(vb) => {
                    (out_bytes / (128.0 * f64::from(vb)), out_bytes / 128.0, 0.0, 0.0, 0.0)
                }
                BlackwellDrainKind::DirectScalar => {
                    (f64::from(local_m * out_tile_n) / 128.0, out_bytes / 128.0, 0.0, 0.0, 0.0)
                }
            }
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };
    let mut producers: Vec<(Chain, ProducerRole)> = Vec::new();
    let placed = f64::from(req.dtype.checked_tile_bytes(plan.tile_k)?);
    let stage_settle = |a_rows_cta: u32, b_rows_cta: u32| -> Option<(f64, bool)> {
        let gather = matches!(req.gather_mode, crate::codegen::gemm::plan::GemmGatherMode::GatheredRows)
            && !crate::codegen::gemm::plan::blackwell_gmm_a_gather4(*req, *plan);
        let direct_wo = crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan)
            || crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan);
        let mut fenced = 0.0;
        let mut settles = false;
        for (is_a, tma, rows, gathered) in [
            (true, plan.uses_tma, a_rows_cta, gather),
            (false, plan.b_uses_tma, b_rows_cta, false),
        ] {
            if direct_wo && is_a {
                // `weight_only.rs` `L_ROLE_X` copies A via `cp.async` (async proxy, zero
                // `fence.proxy.async`); only the W-decoder warps fence their generic SMEM stores.
                continue;
            }
            if !tma {
                settles = true;
                // `clocked.fence` per-byte slope is calibrated per byte stored to SMEM since the
                // prior fence (`st.shared` of `placed` only; `raw` is filled by `cp.async`).
                fenced += steps * f64::from(rows) * placed;
            } else if gathered {
                fenced += steps * f64::from(rows) * placed;
            }
        }
        Some((fenced, settles))
    };
    let (a_tma, b_tma) = blackwell_actual_tma(req, plan, reads);
    let waited = match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            // Aux warps (`L_AUX_K` in `ring.rs`) settle non-TMA staged rows in parallel with
            // Warp 1's `tcgen05.mma` across multi-stage rings, serializing only at `stages == 1`.
            // Plain TMA dense products have `fenced == 0 && !settles`.
            let (fenced, settles) = if req.kind.is_tgmm() {
                (0.0, false)
            } else {
                stage_settle(local_a_rows, plan.tile_n / cta_div)?
            };
            let direct_wasa = crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan);
            let bs_acct = (req.scale_mode.is_block_scaled() && !direct_wasa).then(|| {
                block_scale_staging_accounting(req, plan, reads, 1, 1, drain, residual_slices, None)
            });
            if direct_wasa {
                // `weight_only::build_tcgen05_block_scaled_was_a` runs Warps 4..5 (64 threads:
                // X when gathered + active `sfb` quarters + flat/partial-quartet `sfa`, 2 proxy
                // fences/step) concurrently with Warp 6 (hardware 3D TMA `W`, optional 2D TMA
                // `X` and 1D bulk TMA `sfa` when `drain.b_tiled_scales`).
                let acct = was_a_scale_accounting(req, plan, 1, 1, drain.b_tiled_scales);
                producers.push((
                    Chain {
                        fences: 2.0 * steps,
                        fence_bytes: acct.role1_fenced_bytes_per_tile,
                        barriers: steps,
                        ..Chain::default()
                    },
                    ProducerRole::TmaZero,
                ));
            } else if fenced > 0.0 || settles {
                // Direct weight-only `tcgen05` decodes global loads straight into swizzled SMEM
                // with one release `fence.proxy.async.shared::cta` per step; raw-slot staging
                // issues both an acquire fence (after `cp.async`) and a release fence (after settle).
                let direct_wo = crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan);
                let fences_per_step = if direct_wo { 1.0 } else { 2.0 };
                let prod_copy_bytes = if direct_wo {
                    steps * f64::from(plan.tile_n) * weight_bytes(req.scale_mode, plan.tile_k)
                } else {
                    staged
                };
                let sf_fenced = bs_acct
                    .filter(|acct| !acct.tma_direct)
                    .map_or(0.0, |acct| acct.aux_fenced_bytes_per_tile);
                producers.push((
                    Chain {
                        fences: if fenced > 0.0 || sf_fenced > 0.0 {
                            fences_per_step * steps
                        } else {
                            0.0
                        },
                        fence_bytes: fenced + sf_fenced,
                        barriers: if settles || sf_fenced > 0.0 { steps } else { 0.0 },
                        copy_bytes: prod_copy_bytes,
                        seconds: aux_scale_secs,
                        ..Chain::default()
                    },
                    ProducerRole::Decode,
                ));
            } else if let Some(acct) = bs_acct.filter(|acct| !acct.tma_direct) {
                // `L_ROLE_AUX` (Warps 6..7, 64 threads) stages 512 B block-scale panels (and masks
                // TGMM boundary K-steps after `tmad_bars`) with acquire+release `fence.proxy.async`
                // and `bar.warp.sync`/`mbarrier.arrive` each K-step; eliminated when `tma_direct`.
                producers.push((
                    Chain {
                        fences: 2.0 * steps,
                        fence_bytes: acct.aux_fenced_bytes_per_tile,
                        barriers: steps,
                        copy_bytes: if req.kind.is_tgmm() { staged } else { 0.0 },
                        seconds: aux_scale_secs,
                        ..Chain::default()
                    },
                    ProducerRole::TmaZero,
                ));
            }
            let barriers = if blackwell_relays_2cta_peer(req, plan, reads) {
                // Relayed 2-CTA GroupedGmm/GroupedTgmm peer relays each K-step via cluster `pfull_bars`.
                steps
            } else if blackwell_tgmm_has_partial_tail(req, plan, reads) {
                // Paired-interior 2-CTA MN-major TGMM relays only its terminal partial tail stage.
                1.0
            } else {
                0.0
            };
            // On pipelined multi-stage TMA and weight-only `tcgen05` rings (`!is_per_step && stages > 1`),
            // all K-steps accumulate into the same TMEM turn before one tile-end sync drain
            // (`1 / tiles_per_cta` when double-buffered TMEM overlaps turns, `1.0` otherwise).
            let tcgen05_wo = crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan)
                || direct_wasa;
            let products = if req.scale_mode.is_per_step()
                || (plan.stages <= 1 && k_steps > 1)
                || (!(a_tma || b_tma) && !tcgen05_wo)
            {
                mma_steps
            } else if plan.tmem_turns > 1 {
                let total_tiles = gemm_tiles(req, plan)?;
                let active_clusters = (plan.active_ctas / plan.cluster_ctas.max(1)).max(1);
                1.0 / (total_tiles.div_ceil(u64::from(active_clusters)).max(1) as f64)
            } else {
                1.0
            };
            // `Clocked.product` per-column latency is calibrated at `128` local rows per CTA
            // (`M=128 cta_group::1` / `M=256 cta_group::2`) and Blackwell's 32-column minimum
            // TMEM/MMA datapath width (`single_turn_tmem_cols >= 32`). Tiles executing 64-row
            // `tcgen05.mma` per CTA (`M<=64 cta_group::1` or `M=128 cta_group::2` Layout B) issue
            // half the MACs per CTA, while `N_mma < 32` cannot issue faster than the 32-column
            // TMEM floor. `weight_only_tcgen05` transposes operands (`M_mma = tile_n`, `N_mma = tile_m`).
            let tcgen05_swab = crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(*req, *plan);
            let bw_columns = if tcgen05_wo || tcgen05_swab {
                // Both `weight_only_tcgen05` and `blackwell_dense_swapped_ab` transpose operands
                // into `tcgen05.mma` (`M_mma = tile_n`, `N_mma = tile_m`, local M = `tile_n / cta_div`).
                mma_steps
                    * f64::from(plan.tile_m.max(32))
                    * (f64::from((plan.tile_n / cta_div).clamp(64, 128)) / 128.0)
            } else {
                let bw_m_scale = f64::from((plan.tile_m / cta_div).clamp(64, 128)) / 128.0;
                mma_steps * f64::from(plan.tile_n.max(32)) * bw_m_scale * slice_mma_mult
            };
            Chain {
                products,
                columns: bw_columns,
                fences: ep_tma_fences,
                fence_bytes: ep_tma_fence_bytes,
                barriers: barriers + ep_tma_barriers,
                stores: ep_stores,
                store_bytes: ep_store_bytes,
                ..Chain::default()
            }
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            // Cooperative `128×N` issues `warpgroups` `m64nN` WGMMAs per K-step; ping-pong
            // (`plan.pingpong`) runs 1 consumer warpgroup per `64×N` tile while the peer drains.
            let wgs_per_tile = f64::from(if plan.pingpong { 1 } else { plan.warpgroups.max(1) });
            // Both WsRing::settle_staged and proxied copies acquire
            // and release their slots. Only a raw slot needs a second
            // transfer. TGMM's zeroing and copying warps run in parallel.
            let (fenced, settles) = if req.kind.is_tgmm() {
                let (a_tma, b_tma) = match TgmmLoads::planned(*req, *plan, reads) {
                    TgmmLoads::MnMajor { a, b } => (a.tma, b.tma),
                    TgmmLoads::KMajor | TgmmLoads::Transposed => (false, false),
                };
                let cleared = u32::from(a_tma) * plan.tile_m + u32::from(b_tma) * plan.tile_n;
                let copied = plan.tile_m + plan.tile_n - cleared;
                for (rows, role) in [(cleared, ProducerRole::TmaZero), (copied, ProducerRole::Decode)] {
                    if rows == 0 { continue; }
                    let bytes = steps * f64::from(rows) * placed;
                    producers.push((
                        Chain {
                            barriers: if role == ProducerRole::TmaZero { steps } else { 0.0 },
                            fences: 2.0 * steps,
                            fence_bytes: bytes,
                            copy_bytes: bytes,
                            ..Chain::default()
                        },
                        role,
                    ));
                }
                (0.0, false)
            } else {
                stage_settle(local_a_rows, plan.tile_n)?
            };
            let drain_barriers = if hopper_drains_each_step(req, plan, family) { steps } else { 0.0 };
            let mcast_barriers = if hopper_mcast { steps } else { 0.0 };
            if settles {
                // `WsRing::settle_staged` (`ring.rs:640-685`) runs on the producer settle warps
                // (warps 1..3), executing raw-slot wait (`raw.rows`, plus `empty` when neither
                // operand uses TMA -> `waits_for_slots`) and acquire/release proxy fences serially
                // around `emit_settle_read` in parallel with consumer WGMMA on pipelined rings;
                // 2x1 multicast (`WsRing::acquiring_cluster`) upgrades those barriers to cluster scope.
                let waits_for_slots = !plan.uses_tma && !plan.b_uses_tma;
                producers.push((
                    Chain {
                        fences: if fenced > 0.0 { 2.0 * steps } else { 0.0 },
                        fence_bytes: fenced,
                        barriers: steps
                            + if waits_for_slots { steps } else { 0.0 }
                            + mcast_barriers,
                        copy_bytes: fenced,
                        ..Chain::default()
                    },
                    ProducerRole::Decode,
                ));
            }
            Chain {
                products: hopper_mma_steps * wgs_per_tile,
                columns: hopper_columns * wgs_per_tile,
                fences: (if !settles && fenced > 0.0 { 2.0 * steps } else { 0.0 }) + ep_tma_fences,
                fence_bytes: (if !settles { fenced } else { 0.0 }) + ep_tma_fence_bytes,
                barriers: drain_barriers + mcast_barriers + ep_tma_barriers,
                stores: ep_stores,
                store_bytes: ep_store_bytes,
                ..Chain::default()
            }
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => Chain {
            mma_products: steps,
            mma_columns: columns,
            ..Chain::default()
        },
    };
    // A ring has no more loads in flight than the K-walk makes (`attention_work_with_grid`),
    // and with one stage waits for each step in turn. Non-TMA Ampere `cp.async` holds one slot
    // open for the current MMA (`wait_group (stages - 2)`), so only `stages - 1` copies overlap
    // (`stages == 2` issues `wait_group 0` and exposes full L2 copy latency per K-step).
    if family == NvidiaIsaFamily::BlackwellTcgen05Tmem && blackwell_tgmm_handoff(req, plan, reads) {
        producers.push((
            Chain { barriers: steps, copy_bytes: staged, ..Chain::default() },
            ProducerRole::TmaZero,
        ));
    }
    let ampere_cp_async = !plan.uses_tma
        && !req.scale_mode.is_weight_only()
        && matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync);
    let ring_depth = if ampere_cp_async && plan.stages == 2 {
        1
    } else {
        plan.stages.min(k_steps)
    };
    let pipelined = ring_depth > 1;
    let mut waited = waited;
    let mut standalone_decode: Option<Chain> = None;
    if let Some((decode_secs, inline_consumer)) = decode {
        if inline_consumer {
            // Consumer warps decode inline before each `mma.sync`.
            waited.seconds += decode_secs;
        } else {
            // Route producer decode only to copying/settling warps (`ProducerRole::Decode`),
            // leaving parallel TMA zeroing warps (`ProducerRole::TmaZero`) uncharged both in
            // pipelined rings and before combining one-stage waits.
            let mut routed = false;
            for (path, role) in &mut producers {
                if *role == ProducerRole::Decode {
                    path.seconds += decode_secs;
                    routed = true;
                }
            }
            if routed {
                if pipelined && k_steps > 1 {
                    let tiles_per_cta = if plan.persistent {
                        let total_tiles = gemm_tiles(req, plan).unwrap_or(1);
                        let active_clusters = wave_clusters.unwrap_or_else(|| {
                            u64::from((plan.active_ctas / plan.cluster_ctas.max(1)).max(1))
                        });
                        total_tiles.div_ceil(active_clusters).max(1) as f64
                    } else {
                        1.0
                    };
                    waited.seconds += (decode_secs / f64::from(k_steps)) / tiles_per_cta;
                }
            } else if pipelined {
                standalone_decode = Some(Chain { seconds: decode_secs, ..Chain::default() });
            } else {
                waited.seconds += decode_secs;
            }
        }
    }
    let direct_lsu_ring = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan);
    let mut out: Vec<Chain> = Vec::with_capacity(producers.len() + 2);
    if let Some(stages) = NonZeroU32::new(ring_depth).filter(|s| s.get() > 1) {
        // Each producer overlaps the others and the consumer. Dedicated settle/decode warps
        // (`ProducerRole::Decode`: `L_AUX_K` / `WsRing::settle_staged`) serialize barrier waits,
        // proxy fences, and decode ALU/side loads while the async copy engine fills the next raw
        // stage concurrently (already modeled on the consumer ring chain), whereas TMA zeroing
        // warps (`ProducerRole::TmaZero`) wait directly on TMA arrival before zeroing and fencing
        // when `copy_bytes > 0` (direct LSU rings like W-as-A price their copy traffic separately).
        for (mut path, role) in producers {
            if role == ProducerRole::Decode {
                path.copies = 0.0;
                path.copy_bytes = 0.0;
            } else if path.copy_bytes > 0.0 {
                path.copies = steps;
            }
            path.stages = stages;
            out.push(path);
        }
        let waited_copy = if direct_lsu_ring { 0.0 } else { staged };
        out.push(Chain {
            copies: if waited_copy > 0.0 { steps } else { 0.0 },
            copy_bytes: waited_copy,
            stages,
            ..waited
        });
    } else if producers.is_empty() {
        out.push(Chain {
            whole_copies: steps,
            whole_copy_bytes: staged,
            barriers: waited.barriers + steps,
            ..waited
        });
    } else {
        // A one-stage consumer cannot overlap any of the arrivals; combine each producer's
        // barriers, fences, and own decode latency in series with the consumer. When every
        // producer runs in parallel with A/B TMA (`copy_bytes == 0.0`, e.g. `L_ROLE_AUX`
        // block-scale staging), also preserve the parallel A/B TMA whole-copy -> MMA path.
        let has_copy_producer = producers.iter().any(|(p, _)| p.copy_bytes > 0.0);
        for (path, _) in producers {
            out.push(Chain {
                whole_copies: if path.copy_bytes > 0.0 { steps } else { 0.0 },
                whole_copy_bytes: path.copy_bytes,
                barriers: waited.barriers + path.barriers + steps,
                fences: waited.fences + path.fences,
                fence_bytes: waited.fence_bytes + path.fence_bytes,
                seconds: waited.seconds + path.seconds,
                ..waited
            });
        }
        if !direct_lsu_ring && staged > 0.0 && !has_copy_producer {
            out.push(Chain {
                whole_copies: steps,
                whole_copy_bytes: staged,
                barriers: waited.barriers + steps,
                ..waited
            });
        }
    }
    if let Some(ch) = standalone_decode {
        out.push(ch);
    }
    Some(out)
}

/// Operand read-hook programs (explicitly operand A/B staging only; epilogue hooks do not enter
/// the operand staging cost model).
#[derive(Debug, Clone, Copy, Default)]
pub struct OperandReadHooks<'a> {
    pub a: Option<Read<'a>>,
    pub b: Option<Read<'a>>,
}

impl<'a> OperandReadHooks<'a> {
    pub const NONE: Self = Self { a: None, b: None };

    pub const fn from_hooks(hooks: Hooks<'a>) -> Self {
        Self { a: hooks.a, b: hooks.b }
    }

    pub fn reads(self) -> GemmReads {
        Hooks { epilogue: None, a: self.a, b: self.b }.reads()
    }

    fn cache_key(self) -> (Option<[u8; 8]>, Option<[u8; 8]>) {
        let digest = |r: Read<'_>| {
            let h = blake3::hash(r.program.canonical().as_bytes());
            let mut out = [0u8; 8];
            out.copy_from_slice(&h.as_bytes()[..8]);
            out
        };
        (self.a.map(digest), self.b.map(digest))
    }
}

/// Resolves `side.index` for a `Node::Side` or `Node::Entry(s, at)` using `Axis::at_entry`.
fn resolved_side_axes(side: &crate::codegen::hooks::Side, entry: Option<u16>) -> (Axis, Axis) {
    match entry {
        Some(at) => (side.index.row.at_entry(at), side.index.col.at_entry(at)),
        None => (side.index.row, side.index.col),
    }
}

/// Distinct elements touched along one axis of a side operand across the kernel domain.
fn axis_touched_extent(axis: Axis, total: u32) -> u64 {
    match axis {
        Axis::Broadcast | Axis::Slot { .. } => 1,
        Axis::Slots(count) => u64::from(count),
        Axis::Block(span) | Axis::Member { span, .. } => {
            u64::from(total.div_ceil(u32::from(span)))
        }
        Axis::Periodic(per) => u64::from(u32::from(per).min(total)),
        Axis::Part { .. } => u64::from(total),
        Axis::Parts(count) => u64::from(total) * u64::from(count),
    }
}

/// Number of sectors holding the distinct entries of one aligned
/// column tile. Member entries stride by the width of their record.
fn column_sectors(axis: Axis, columns: u32, bytes: u32) -> u64 {
    let distinct = axis_touched_extent(axis, columns);
    if distinct <= 1 { return distinct; }
    let (first, stride) = match axis {
        Axis::Member { at, count, .. } => (u64::from(at), u64::from(count)),
        _ => (0, 1),
    };
    let sector = |element| element * u64::from(bytes) / crate::codegen::machine::SECTOR_BYTES;
    let last = first + (distinct - 1) * stride;
    distinct.min(sector(last) - sector(first) + 1)
}

/// Distinct 32-byte sectors touched on one row by a single warp LDG across the
/// `lanes_per_row = (columns / hold_piece).clamp(1, 32)` lanes covering that row in
/// `staging.rs:620,634,716,728` (lane `pcol` starts at column `pcol * hold_piece`, loading up to
/// `16 B` when `preloaded_vec` or `elem_bytes` scalar).
fn row_sectors_per_warp_ldg(
    col_ax: Axis,
    columns: u32,
    elem_bytes: u32,
    hold_piece: u32,
    preloaded_vec: bool,
) -> u64 {
    let piece = hold_piece.max(1);
    let lanes_per_row = (columns / piece).clamp(1, 32);
    let eb = u64::from(elem_bytes.max(1));
    let width = if preloaded_vec {
        16u64.min(u64::from(piece).saturating_mul(eb))
    } else {
        eb
    };
    let sector_bytes = crate::codegen::machine::SECTOR_BYTES;
    let mut touched: Vec<u64> = Vec::with_capacity(lanes_per_row as usize);
    for pcol in 0..lanes_per_row {
        let col = u64::from(pcol) * u64::from(piece);
        let elem = match col_ax {
            Axis::Broadcast | Axis::Slot { .. } | Axis::Slots(_) => 0,
            Axis::Block(span) => col / u64::from(span.max(1)),
            Axis::Periodic(per) => col % u64::from(per.max(1)),
            Axis::Member { span, at, count } => {
                (col / u64::from(span.max(1))) * u64::from(count) + u64::from(at)
            }
            Axis::Part { .. } | Axis::Parts(_) => col,
        };
        let byte0 = elem.saturating_mul(eb);
        let byte1 = byte0.saturating_add(width.saturating_sub(1));
        for sec in (byte0 / sector_bytes)..=(byte1 / sector_bytes) {
            if !touched.contains(&sec) {
                touched.push(sec);
            }
        }
    }
    (touched.len() as u64).max(1)
}

/// Derives exact [`GatedReadPriceOpts`] for `hooks` over `[rows, cols]` using the shared
/// [`side_footprint_and_narrow_loads`] footprint model while keeping per-element conversion counts distinct.
pub fn gated_read_price_opts(
    hooks: GatedReadHooks<'_>,
    ways: u32,
    rows: u32,
    cols: u32,
) -> GatedReadPriceOpts {
    let mut opts = hooks.layout_price_opts(ways);
    if let Some((prog, outs)) = hooks.cotangent {
        let mut narrow_convs = 0u32;
        for &out in outs {
            let (lanes, dt) = match out {
                CollapsedHookOut::Row(d) => (1u32, d),
                CollapsedHookOut::Parted(d) => (ways, d),
                CollapsedHookOut::RowSums(d) => (0u32, d),
            };
            if dt.bytes() < 4 {
                narrow_convs = narrow_convs.saturating_add(lanes);
            }
        }
        let (side_bytes, narrow_sides) = side_footprint_and_narrow_loads(prog, [rows, cols], 1);
        opts.cotangent_side_bytes = side_bytes;
        opts.cotangent_narrow_convs_per_elem = narrow_convs.saturating_add(narrow_sides);
    }
    opts
}

/// Derives [`RowNormPriceOpts`] from [`RowNormOperands`] at runtime shape `[rows, cols]`,
/// accounting for cotangent hook side reads, output writes, narrow conversions, and `omit_dx`.
pub fn row_norm_price_opts(ops: RowNormOperands<'_>, rows: u32, cols: u32) -> RowNormPriceOpts {
    let mut opts = ops.price_opts();
    if let Some(prog) = ops.cotangent_hook {
        let mut out_bytes = 0u32;
        let mut narrow_outs = 0u32;
        for out in prog.outputs() {
            let b = out.dtype.bytes();
            out_bytes = out_bytes.saturating_add(b);
            if b < 4 {
                narrow_outs = narrow_outs.saturating_add(1);
            }
        }
        let (side_bytes, narrow_sides) = side_footprint_and_narrow_loads(prog, [rows, cols], 1);
        opts.cotangent_out_bytes_per_elem = out_bytes;
        opts.cotangent_side_bytes = side_bytes;
        opts.cotangent_narrow_convs_per_elem = narrow_outs.saturating_add(narrow_sides);
    }
    opts
}

/// Per-element, batch, slice, and side-traffic pricing summary for [`RowPriceSpec::BlockQuantize`],
/// derived from the hook `Program` via [`block_quantize_price_opts`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BlockQuantizePriceOpts {
    pub prologue_side_bytes: u64,
    pub prologue_fp_ops: u32,
    pub prologue_special_ops: u32,
    pub prologue_int_ops: u32,
    pub prologue_convs: u32,
    /// Batch plane count for `spec.batched` (`0` or `1` means single unbatched plane).
    pub batch: u32,
    /// Multi-slice NVFP4 output copies (`0` or `1` means single output copy).
    pub slice_copies: u32,
    /// Multi-slice NVFP4 quantization passes `max(slices) + 1` (`0` or `1` means single pass).
    pub slice_terms: u32,
    /// Per-row `amax / 1536` + 4/6 minimum-MAE NVFP4 quantization mode.
    pub per_row_46_mae: bool,
    /// Static column hint for `per_row_46_mae` single-pass SMEM row caching (`0` = two-pass).
    pub row_width_hint: u32,
}

impl BlockQuantizePriceOpts {
    pub fn with_batch_and_slices(mut self, batch: u32, slices: &[u8]) -> Self {
        self.batch = batch;
        if !slices.is_empty() {
            self.slice_copies = slices.len() as u32;
            self.slice_terms = slices.iter().copied().max().map_or(1, |m| u32::from(m) + 1);
        }
        self
    }

    pub const fn with_per_row_46(mut self, per_row_46_mae: bool, row_width_hint: u32) -> Self {
        self.per_row_46_mae = per_row_46_mae;
        self.row_width_hint = row_width_hint;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HookNodeWork {
    Fp,
    Special,
    Int,
    Conv,
    None,
}

fn classify_hook_node(node: &Node) -> HookNodeWork {
    match node {
        Node::Unary(
            Unary::Rsqrt
            | Unary::Exp
            | Unary::Exp2
            | Unary::Log
            | Unary::Log2
            | Unary::Tanh
            | Unary::Recip
            | Unary::Sqrt
            | Unary::Sigmoid
            | Unary::Silu
            | Unary::GeluTanh
            | Unary::Erf,
            _,
        )
        | Node::Binary(Binary::Div, _, _) => HookNodeWork::Special,
        Node::Unary(
            Unary::Abs
            | Unary::Neg
            | Unary::Floor
            | Unary::Ceil
            | Unary::RoundEven
            | Unary::Trunc,
            _,
        )
        | Node::Binary(Binary::Add | Binary::Sub | Binary::Mul | Binary::Min | Binary::Max, _, _) => {
            HookNodeWork::Fp
        }
        Node::Round(HookDtype::F32, _) => HookNodeWork::None,
        Node::Round(_, _) | Node::Convert(_, _) => HookNodeWork::Conv,
        Node::Bits(..)
        | Node::Compare(..)
        | Node::Logic(..)
        | Node::Not(_)
        | Node::Select(..)
        | Node::Coordinate(_)
        | Node::Index(_) => HookNodeWork::Int,
        Node::Side(_) | Node::Entry(..) | Node::Lane(_) | Node::Constant(_) | Node::Integer(_) => {
            HookNodeWork::None
        }
    }
}

/// Software widen work `(int_ops, fp_ops, convs)` emitted by `hooks::emit::emit_load_in` for one
/// loaded scalar of `dtype` (`emit_e4m3_byte`, `emit_e8m0_byte`, `emit_e5m2_byte`, `cvt.f32.*`).
const fn emit_load_work(dtype: HookDtype) -> (f64, f64, f64) {
    match dtype {
        HookDtype::F8E4M3 => (16.0, 1.0, 1.0),
        HookDtype::F8E8M0 => (5.0, 0.0, 0.0),
        HookDtype::F8E5M2 => (1.0, 0.0, 2.0),
        HookDtype::Bf16 | HookDtype::F16 => (0.0, 0.0, 1.0),
        HookDtype::Pred => (1.0, 0.0, 0.0),
        HookDtype::F32 | HookDtype::U8 | HookDtype::U32 => (0.0, 0.0, 0.0),
    }
}

/// Per-element paired E2M1 decode + scale-lift work `(int_ops, fp_ops, convs)` emitted by
/// `staging::emit_scaled_e2m1_codes` + `emit_scaled_e2m1_scale` (one scale lift + 2 group-hoisted
/// `selp.b32` per `per_scale` elements, zero per-pair `selp.b32`). `batch_8` marks the interleaved
/// 8-nibble `prmt.b32` decoder used by contiguous `emit_settle_packed` (`23` int + `4*fmas` / 8 elems).
fn scaled_e2m1_elem_work(
    scaled: crate::codegen::gemm::staging::ScaledE2m1,
    per_scale: u32,
    batch_8: bool,
) -> (f64, f64, f64) {
    let fmas = if scaled.raised { 1.0 } else { 2.0 };
    let ps = f64::from(per_scale.max(1));
    let scale_int = 2.0 / ps;
    let scale_fp = f64::from(u8::from(scaled.raised)) / ps;
    let scale_conv = 1.0 / ps;
    if scaled.hw {
        // `cvt.rn.f16x2.e2m1x2` + 4 bit-ops + `fmas` per 2 elements.
        (4.0 / 2.0 + scale_int, fmas / 2.0 + scale_fp, 1.0 / 2.0 + scale_conv)
    } else if batch_8 {
        // Interleaved `(n0,n4),(n1,n5)` + `(n2,n6),(n3,n7)` unpack (19 bit-ops + 4 `prmt.b32`) + `4*fmas` per 8 elements.
        (23.0 / 8.0 + scale_int, fmas / 2.0 + scale_fp, scale_conv)
    } else {
        // Single-pair software nibble-to-BF16x2 unpack (9 int + `fmas`) per 2 elements.
        (9.0 / 2.0 + scale_int, fmas / 2.0 + scale_fp, scale_conv)
    }
}

/// Derives exact [`BlockQuantizePriceOpts`] for an optional `block_quantize` prologue over
/// `[rows, cols]`, sharing [`side_footprint_and_narrow_loads`] and [`classify_hook_node`], and
/// including the final narrow output round emitted by `quantize.rs` when `outputs()[0].dtype < 4 B`.
pub fn block_quantize_price_opts(
    prologue: Option<&crate::codegen::hooks::Program>,
    rows: u32,
    cols: u32,
) -> BlockQuantizePriceOpts {
    let Some(prog) = prologue else {
        return BlockQuantizePriceOpts::default();
    };
    let (side_bytes, narrow_sides) = side_footprint_and_narrow_loads(prog, [rows, cols], 1);
    let final_round = u32::from(
        prog.outputs()
            .first()
            .is_some_and(|out| out.dtype.bytes() < 4),
    );
    let mut opts = BlockQuantizePriceOpts {
        prologue_side_bytes: side_bytes,
        prologue_convs: narrow_sides.saturating_add(final_round),
        ..BlockQuantizePriceOpts::default()
    };
    for node in prog.nodes() {
        match classify_hook_node(node) {
            HookNodeWork::Fp => opts.prologue_fp_ops = opts.prologue_fp_ops.saturating_add(1),
            HookNodeWork::Special => {
                opts.prologue_special_ops = opts.prologue_special_ops.saturating_add(1);
            }
            HookNodeWork::Int => opts.prologue_int_ops = opts.prologue_int_ops.saturating_add(1),
            HookNodeWork::Conv => opts.prologue_convs = opts.prologue_convs.saturating_add(1),
            HookNodeWork::None => {}
        }
    }
    opts
}

/// Visits each distinct `(side, entry)` reference in `program` once.
fn for_each_distinct_side(
    program: &crate::codegen::hooks::Program,
    mut f: impl FnMut(&crate::codegen::hooks::Side, Option<u16>),
) {
    let mut seen: HashSet<(u8, Option<u16>)> = HashSet::new();
    for node in program.nodes() {
        let (s, entry) = match *node {
            Node::Side(s) => (s, None),
            Node::Entry(s, at) => (s, Some(at)),
            _ => continue,
        };
        if !seen.insert((s, entry)) {
            continue;
        }
        if let Some(side) = program.sides().get(usize::from(s)) {
            f(side, entry);
        }
    }
}

/// Single-pass distinct side-operand scan returning `(total_footprint_bytes, narrow_load_count)`
/// across `program`'s domain and groups.
fn side_footprint_and_narrow_loads(
    program: &crate::codegen::hooks::Program,
    total: [u32; 2],
    groups: u32,
) -> (u64, u32) {
    let [total_rows, total_cols] = total;
    let mut bytes: u64 = 0;
    let mut narrow_loads: u32 = 0;
    for_each_distinct_side(program, |side, entry| {
        let (row_ax, col_ax) = resolved_side_axes(side, entry);
        let group_ext = if side.index.group { u64::from(groups.max(1)) } else { 1 };
        let fp = group_ext
            .saturating_mul(axis_touched_extent(row_ax, total_rows))
            .saturating_mul(axis_touched_extent(col_ax, total_cols))
            .saturating_mul(u64::from(side.dtype.bytes()));
        bytes = bytes.saturating_add(fp);
        if side.dtype.bytes() < 4 {
            narrow_loads = narrow_loads.saturating_add(1);
        }
    });
    (bytes, narrow_loads)
}

/// Distinct side-operand bytes touched by a program across its domain and groups.
fn side_footprint_bytes(program: &crate::codegen::hooks::Program, total: [u32; 2], groups: u32) -> u64 {
    side_footprint_and_narrow_loads(program, total, groups).0
}

/// Per-SM side-operand working-set extents touched across `sm_tiles` tiles executed on one SM:
/// each tile touches `[part_rows, part_cols]` (for Dense/GroupedGmm: `[box_rows, k_split]`; for
/// GroupedTgmm: `[group_split_rows, box_cols]`), and `sm_tiles` tiles jointly scale that per-tile
/// footprint up to the full operand domain `side_groups * [full_rows, full_cols]`.
#[derive(Clone, Copy)]
struct SmSideExtent {
    full_rows: u32,
    full_cols: u32,
    part_rows: u32,
    part_cols: u32,
    stage_rows: u32,
    k_steps: u32,
    sm_tiles: u32,
    groups: u32,
    is_tgmm: bool,
}

impl SmSideExtent {
    fn side_bytes(self, side: &crate::codegen::hooks::Side, entry: Option<u16>) -> u64 {
        let (row_ax, col_ax) = resolved_side_axes(side, entry);
        let side_groups = if side.index.group { u64::from(self.groups.max(1)) } else { 1 };
        let tile_elems = axis_touched_extent(row_ax, self.part_rows)
            .saturating_mul(axis_touched_extent(col_ax, self.part_cols));
        let full_elems = side_groups
            .saturating_mul(axis_touched_extent(row_ax, self.full_rows))
            .saturating_mul(axis_touched_extent(col_ax, self.full_cols));
        u64::from(self.sm_tiles)
            .saturating_mul(tile_elems)
            .min(full_elems)
            .saturating_mul(u64::from(side.dtype.bytes()))
    }

    fn compulsory_sector_miss_frac(
        self,
        side: &crate::codegen::hooks::Side,
        entry: Option<u16>,
        stage_sectors: u64,
    ) -> f64 {
        let (row_ax, col_ax) = resolved_side_axes(side, entry);
        let side_groups = if side.index.group { u64::from(self.groups.max(1)) } else { 1 };
        let sectors_for = |rows: u32, cols: u32| {
            let r = axis_touched_extent(row_ax, rows);
            // A column-broadcast side (e.g. per-row `msq[row]` on Dense/GMM) is issued at 4 rows
            // per settle warp (`32 lanes / 8 lanes_per_row = 4 rows`, 16 B per warp LDG for F32);
            // adjacent warps share 32 B sectors concurrently on cold first-touch, incurring one
            // warp LDG miss round per 4 rows rather than sharing a single 32 B fill serially.
            if !self.is_tgmm && matches!(col_ax, crate::codegen::hooks::Axis::Broadcast) {
                r.div_ceil(4)
            } else {
                r.saturating_mul(column_sectors(col_ax, cols, side.dtype.bytes()))
            }
        };
        let tile_sectors = sectors_for(self.part_rows, self.part_cols);
        let full_sectors = side_groups.saturating_mul(sectors_for(self.full_rows, self.full_cols));
        let distinct = u64::from(self.sm_tiles)
            .saturating_mul(tile_sectors)
            .min(full_sectors);
        let requested = u64::from(self.sm_tiles)
            .saturating_mul(u64::from(self.stage_rows.max(1)))
            .saturating_mul(u64::from(self.k_steps.max(1)))
            .saturating_mul(stage_sectors.max(1));
        (distinct as f64 / requested.max(1) as f64).min(1.0)
    }
}

/// Distinct per-SM side-operand bytes touched across all waves on one SM.
fn sm_side_footprint_bytes(program: &crate::codegen::hooks::Program, ext: SmSideExtent) -> u64 {
    let mut bytes: u64 = 0;
    for_each_distinct_side(program, |side, entry| {
        bytes = bytes.saturating_add(ext.side_bytes(side, entry));
    });
    bytes
}

/// Per-element work profile of a GEMM operand read hook (`HookProgram`), derived in a single pass
/// from its exact node graph, column-run hoisting (`Hooked::held`), side-operand address/software
/// decode (`emit_side`), and shared A+B SM L1 compulsory + capacity miss fractions.
#[derive(Debug, Clone, Copy, Default)]
struct HookReadProfile {
    fp_ops: f64,
    special_ops: f64,
    int_ops: f64,
    convs: f64,
    side_bytes: f64,
    l1_stall_ops: f64,
    cold_l2_rounds: f64,
    cap_l2_rounds: f64,
}

impl HookReadProfile {
    #[allow(clippy::too_many_arguments)]
    fn from_read(
        read: Option<Read<'_>>,
        raw: Option<RawOperand>,
        per_piece: u32,
        tile: [u32; 2],
        held_columns: Option<u32>,
        vector_share: f64,
        l2_miss_frac: f64,
    ) -> Self {
        Self::from_read_mode(
            read,
            raw,
            per_piece,
            per_piece,
            false,
            tile,
            held_columns,
            vector_share,
            l2_miss_frac,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_read_mode(
        read: Option<Read<'_>>,
        raw: Option<RawOperand>,
        per_piece: u32,
        hold_piece: u32,
        skip_unheld_ops: bool,
        tile: [u32; 2],
        held_columns: Option<u32>,
        vector_share: f64,
        l2_miss_frac: f64,
        sm_side: Option<SmSideExtent>,
    ) -> Self {
        let [tile_rows, tile_cols] = tile;
        let columns = held_columns.map_or(tile_cols, |n| tile_cols.min(n));
        if let Some(read) = read {
            // The copier computes held nodes once per `hold_piece` (`packing.group` when
            // `reuse_group`, else `per_piece`), before choosing between vector and scalar loads.
            let (held, per_element) = if let Some(columns) = held_columns {
                let held = Hooked::of(read.program, Role::A).held(Run {
                    along: Coordinate::Col,
                    length: hold_piece as u16,
                });
                (held, f64::from(columns.div_ceil(hold_piece)) / f64::from(columns))
            } else {
                (vec![false; read.program.nodes().len()], 1.0)
            };
            let vectors = if vector_share > 0.0 {
                crate::codegen::hooks::emit::col_vector_sides(read.program, per_piece)
            } else {
                Vec::new()
            };
            let mut out = Self::default();
            for (idx, node) in read.program.nodes().iter().enumerate() {
                let w = if held[idx] { per_element } else { 1.0 };
                if !skip_unheld_ops || held[idx] {
                    match classify_hook_node(node) {
                        HookNodeWork::Special => out.special_ops += w,
                        HookNodeWork::Fp => out.fp_ops += w,
                        HookNodeWork::Conv => out.convs += w,
                        HookNodeWork::Int => out.int_ops += w,
                        HookNodeWork::None => {}
                    }
                }
                if let Node::Side(s) | Node::Entry(s, _) = node {
                    let entry = match *node {
                        Node::Entry(_, at) => Some(at),
                        _ => None,
                    };
                    if let Some(side) = read.program.sides().get(usize::from(*s)) {
                        let (row_ax, col_ax) = resolved_side_axes(side, entry);
                        let bytes = f64::from(side.dtype.bytes());
                        // Distinct L2 bytes fetched per CTA tile along each axis.
                        let axis_l2_scale = |axis, extent| axis_touched_extent(axis, extent) as f64 / f64::from(extent);
                        let l2_scale = axis_l2_scale(row_ax, tile_rows) * axis_l2_scale(col_ax, columns);
                        out.side_bytes += bytes * l2_scale;
                        // Vectorized loads (`hooks/emit.rs:240-285,365-374`) issue one 16 B vector
                        // load per `16 / side.dtype.bytes()` elements (e.g. 4 F32, 8 BF16) and
                        // unpack preloaded BF16 lanes with 1 bit-op (`shl.b32`/`and.b32`, 0 `cvt`).
                        let preloaded_vec =
                            entry.is_none() && vectors.iter().any(|w| w.entry.0 == *s);
                        let l1_per_elem = if held[idx] {
                            per_element
                        } else if preloaded_vec {
                            vector_share * bytes / 16.0 + (1.0 - vector_share)
                        } else {
                            1.0
                        };
                        let (si, sf, sc) = if !held[idx]
                            && preloaded_vec
                            && side.dtype == HookDtype::Bf16
                        {
                            let (s_i, s_f, s_c) = emit_load_work(side.dtype);
                            (
                                vector_share + (1.0 - vector_share) * s_i,
                                s_f,
                                (1.0 - vector_share) * s_c,
                            )
                        } else {
                            emit_load_work(side.dtype)
                        };
                        out.int_ops += 4.0 * l1_per_elem + w * si;
                        out.fp_ops += w * sf;
                        out.convs += w * sc;
                        out.l1_stall_ops = out.l1_stall_ops.max(l1_per_elem);
                        let sectors = column_sectors(col_ax, columns, side.dtype.bytes());
                        let compulsory = sm_side.map_or(0.0, |ext| {
                            ext.compulsory_sector_miss_frac(side, entry, sectors)
                        });
                        // Convert CTA-wide 32 B sectors into warp LDG dependency rounds from the
                        // exact `staging.rs:620,634,716,728` settle lane addresses: consecutive
                        // lanes step by `hold_piece` columns, touching `row_sectors_per_ldg`
                        // distinct 32 B sectors per row across `rows_per_warp` rows per warp LDG.
                        let lanes_per_row = u64::from((columns / hold_piece.max(1)).clamp(1, 32));
                        let rows_per_warp = (32 / lanes_per_row).max(1);
                        let row_sectors_per_ldg = row_sectors_per_warp_ldg(
                            col_ax,
                            columns,
                            side.dtype.bytes(),
                            hold_piece,
                            preloaded_vec,
                        )
                        .min(sectors)
                        .max(1);
                        let sectors_per_warp_ldg =
                            if matches!(col_ax, crate::codegen::hooks::Axis::Broadcast) {
                                1.0
                            } else if matches!(row_ax, crate::codegen::hooks::Axis::Broadcast) {
                                row_sectors_per_ldg as f64
                            } else {
                                rows_per_warp.saturating_mul(row_sectors_per_ldg) as f64
                            };
                        let rounds_per_elem =
                            (sectors as f64 / f64::from(columns)) / sectors_per_warp_ldg;
                        let cap_miss = (1.0 - compulsory) * l2_miss_frac;
                        if compulsory > 0.0 {
                            out.cold_l2_rounds += compulsory * rounds_per_elem;
                        }
                        if cap_miss > 0.0 {
                            out.cap_l2_rounds += cap_miss * rounds_per_elem;
                        }
                    }
                }
            }
            out
        } else if raw.is_some() {
            Self {
                fp_ops: 2.0,
                ..Self::default()
            }
        } else {
            Self::default()
        }
    }
}

/// Sourced NVIDIA per-SM unified L1/SMEM SRAM capacity in bytes by compute capability
/// (Ampere `sm_80`: 192 KiB; Ampere consumer `sm_86`/`sm_87` & Ada `sm_89`: 128 KiB;
/// Hopper `sm_90` & Blackwell datacenter `sm_100`/`sm_103`: 256 KiB;
/// Blackwell consumer `sm_120`/`sm_121`: 128 KiB). Returns `None` for unlisted targets.
const fn sm_unified_sram_bytes(target: rime_facts::TargetSm) -> Option<u64> {
    match target.compute_capability() {
        Some((8, 0)) => Some(192 * 1024),
        Some((8, 6 | 7 | 9)) => Some(128 * 1024),
        Some((9, 0) | (10, 0 | 3)) => Some(256 * 1024),
        Some((12, 0 | 1)) => Some(128 * 1024),
        _ => None,
    }
}

/// Remaining SM L1 SRAM capacity in bytes after reserving dynamic + hardware-reserved SMEM for
/// all `resident` CTAs on the SM, derived from sourced unified SRAM capacity and `facts`.
/// Hardware-allocated shared-memory carveout per SM (`NVIDIA Hopper Tuning Guide §1.4.2.4`:
/// `sm_90` quantizes SMEM carveout to discrete steps up to `228 KiB`, so any launch exceeding
/// `196 KiB` occupies the identical `228 KiB` carveout and `28 KiB` L1 budget).
fn sm_allocated_smem_bytes(sm: rime_facts::TargetSm, used_smem: u64, unified_sram: u64) -> u64 {
    if matches!(sm.compute_capability(), Some((9, 0))) {
        const HOPPER_CARVEOUTS_KIB: [u64; 10] = [0, 8, 16, 32, 64, 100, 132, 164, 196, 228];
        HOPPER_CARVEOUTS_KIB
            .iter()
            .map(|&k| k * 1024)
            .find(|&c| c >= used_smem)
            .unwrap_or(unified_sram)
    } else {
        used_smem
    }
}

fn remaining_sm_l1_bytes(
    facts: &NvidiaTargetFacts,
    plan: &GemmLaunchPlan,
    resident: i64,
) -> Option<u64> {
    let unified_sram = sm_unified_sram_bytes(facts.target_sm)?;
    let per_cta = u64::from(plan.smem_bytes).checked_add(u64::from(facts.reserved_smem_per_cta))?;
    let used_smem = u64::try_from(resident.max(1)).ok()?.checked_mul(per_cta)?;
    let allocated_smem = sm_allocated_smem_bytes(facts.target_sm, used_smem, unified_sram);
    Some(unified_sram.saturating_sub(allocated_smem))
}

struct StagedProducerParams {
    cta_threads: u32,
    copier_threads: u32,
    copier_ilp: f64,
    l1_stall_ops: f64,
    cold_l2_rounds: f64,
    cap_l2_rounds: f64,
    inline_consumer: bool,
}

impl StagedProducerParams {
    fn plain(cta_threads: u32, copier_threads: u32, copier_ilp: f64) -> Self {
        Self {
            cta_threads,
            copier_threads,
            copier_ilp,
            l1_stall_ops: 0.0,
            cold_l2_rounds: 0.0,
            cap_l2_rounds: 0.0,
            inline_consumer: false,
        }
    }
}

/// Concurrent software-staging producer chain for warp-specialized tensor-core GEMM/TGMM kernels
/// (`staging.rs::SETTLE` = 64 or 96 threads; `grouped.rs::L_PROD_COPY` = 64 or 128 threads) and
/// inline consumer decode (`weight_only` / Ampere `emit_read_fragment`).
/// Scales per-SMSP pipes by `schedulers / copier_warps` and adds unhidden LSU dependency latency
/// strictly from pinned hardware facts (`mem.smemLatency`, `mem.l2NearHitLatency`, `loaded_clock_hz`).
/// When every warp of the CTA decodes inline (`inline_consumer && copier_threads == cta_threads`),
/// `work.rs` already accounts for `exec_secs` in `throughput`, so return only genuinely exposed
/// L1/L2 dependency latency above `exec_secs`.
fn staged_producer_chain(
    facts: &NvidiaTargetFacts,
    programs: i64,
    resident: i64,
    producer_work: &Work,
    params: StagedProducerParams,
) -> Option<Chain> {
    let StagedProducerParams {
        cta_threads,
        copier_threads,
        copier_ilp,
        l1_stall_ops,
        cold_l2_rounds,
        cap_l2_rounds,
        inline_consumer,
    } = params;
    if copier_threads == 0
        || (producer_work.operations == 0.0
            && producer_work.exponentials == 0.0
            && producer_work.integer_operations == 0.0
            && producer_work.conversions == 0.0
            && producer_work.shared_bytes == 0.0
            && producer_work.l2_bytes == 0.0
            && producer_work.control == 0.0)
    {
        return None;
    }
    let target = priced_target(facts).ok()?;
    let at = target.core_rates();
    let mp = target.spec().architecture().multiprocessor?;
    let schedulers = (mp.issue_per_clock as f64) / 32.0;
    if !(schedulers.is_finite() && schedulers > 0.0) {
        return None;
    }
    let copier_warps = (f64::from(copier_threads) / 32.0).max(1.0);
    let warp_scale = (schedulers / copier_warps).max(1.0);
    let held_copier_warps =
        (1.0 + mp.resident_issue_share * (resident.max(1) - 1) as f64) * copier_warps;
    let cta_programs = programs.max(1) as u64;
    let cta_work = producer_work
        .scaled_per_program(NonZeroU64::new(cta_programs).unwrap_or(NonZeroU64::MIN));
    let pu = units(&cta_work, at).0;
    let lat = rime_facts::work::latency_bound(
        &cta_work,
        at,
        target.spec(),
        held_copier_warps * copier_ilp.max(1.0),
    );
    let exec_secs = (pu.cuda * warp_scale)
        .max(pu.special * warp_scale)
        .max(pu.integer * warp_scale)
        .max(pu.issue * warp_scale)
        .max(lat)
        .max(pu.on_chip)
        .max(pu.device);
    let mut prod_secs = exec_secs;
    if (l1_stall_ops > 0.0 || cold_l2_rounds > 0.0 || cap_l2_rounds > 0.0)
        && let Some(pf) = pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for)
        && let (Some(l1_cyc), Some(l2_cyc), Some(clock_hz)) = (
            pf.smem_latency,
            pf.l2_near_hit_latency,
            target.spec().loaded_clock_hz().filter(|&c| c > 0.0),
        )
    {
        let warps_per_smsp = (copier_warps / schedulers).max(1.0);
        let thread_denom = cta_programs as f64 * f64::from(copier_threads);
        let warp_denom = cta_programs as f64 * copier_warps;
        let l1_secs = ((l1_stall_ops / thread_denom) * f64::from(l1_cyc) / clock_hz) / warps_per_smsp;
        // Each settle iteration issues at most two concurrent side loads (e.g. row stat + col weight);
        // inline consumers overlap cold rounds inside their decode/MMA window (`max`), while
        // dedicated settle warps stall serially on unhidden cold rounds (`+ cold_l2_secs`).
        let cold_mlp = copier_ilp.clamp(1.0, 2.0);
        let cold_l2_secs =
            ((cold_l2_rounds / (warp_denom * cold_mlp)) * f64::from(l2_cyc) / clock_hz)
                / warps_per_smsp;
        let cap_l2_secs =
            ((cap_l2_rounds / warp_denom) * f64::from(l2_cyc) / clock_hz) / warps_per_smsp;
        prod_secs = if inline_consumer {
            prod_secs.max(l1_secs + cold_l2_secs) + cap_l2_secs
        } else {
            prod_secs.max(l1_secs) + cold_l2_secs + cap_l2_secs
        };
    }
    let seconds = if inline_consumer && copier_threads == cta_threads {
        let exposed = (prod_secs - exec_secs).max(0.0);
        if exposed == 0.0 {
            return None;
        }
        exposed
    } else {
        prod_secs
    };
    Some(Chain {
        seconds,
        ..Chain::default()
    })
}

/// GEMV consumes block-scaled formats as weight-only banks.
fn bank_format(mode: GemmScaleMode) -> (u32, u32) {
    weight_only_codes(match mode {
        GemmScaleMode::BlockScaledNvFp4 => GemmScaleMode::WeightOnlyNvFp4,
        GemmScaleMode::BlockScaledMxFp8 => GemmScaleMode::WeightOnlyMxFp8,
        other => other,
    })
}

/// Elements sharing one block scale factor (`16` for NVFP4, `32` for MXFP8 and MXFP4).
fn block_scale_block_size(dtype: MmaDType) -> u32 {
    if matches!(dtype, MmaDType::NvFp4) { 16 } else { 32 }
}

/// Valid code + block-scale bytes along `depth` for a block-scaled operand of `dtype`
/// (`NVFP4`: 4b + 1B/16, `MXFP4`: 4b + 1B/32, `MXFP8`: 8b + 1B/32).
fn block_scaled_row_bytes(dtype: MmaDType, depth: u32) -> f64 {
    f64::from(depth) * f64::from(dtype.element_bits()) / 8.0
        + f64::from(depth.div_ceil(block_scale_block_size(dtype)))
}

/// Shared code and block-scale accounting for Blackwell transposed `W`-as-`A` native block-scaled
/// grouped GEMM (`weight_only::build_tcgen05_block_scaled_was_a`), consumed across aggregate
/// `gemm_work`, Role 1 (`was_a_role1_work`), `gemm_chains_inner` (`fence_bytes`), and
/// `tma_ring_service_slices`.
///
/// - X codes (`!x_is_tma`): split across `cta_div` peers per cluster (`local_m` each -> `tile_m`
///   per cluster, repeated per N-tile). When `x_is_tma` (`plan.uses_tma && !GatheredRows`), Warp 6
///   issues 2D TMA for X (zero Role 1 X-code work).
/// - X scales (`sfb`): every physical CTA loads all `tile_m` X-scale rows per N-tile (`cta_div * tiles_n`),
///   writing only the `q_x_active = ceil(tile_m / 32)` active quarters inside `L_X_K` (static OOB
///   quarters are hoisted before the tile loop).
/// - W scales (`sfa`): split across `cta_div` peers (`local_n` each -> `req.n` per M-tile) when
///   flat; when `b_tiled_scales`, Warp 6 1D bulk TMA loads `full_pan = k_blks / 4` complete 512 B
///   panels per peer CTA while Warps 4..5 synthesize any partial final MXFP8/MXFP4 quartet
///   (`k_blks % 4` valid bytes/row) and unit-fill remaining tail panels.
#[derive(Debug, Clone, Copy)]
struct WasAScaleAccounting {
    role1_smem_bytes: f64,
    role1_l2_bytes: f64,
    role1_fenced_bytes_per_tile: f64,
    total_x_sf_l2_bytes: f64,
    total_w_sf_l2_bytes: f64,
    tma_w_sf_bytes_per_step: u64,
    ring_scale_l2_bytes_per_step: u64,
}

fn was_a_scale_accounting(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    tiles_m: i64,
    tiles_n: i64,
    b_tiled_scales: bool,
) -> WasAScaleAccounting {
    let cta_div = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let x_is_tma = plan.uses_tma
        && !matches!(
            req.gather_mode,
            crate::codegen::gemm::plan::GemmGatherMode::GatheredRows
        );
    let element = f64::from(req.dtype.element_bits()) / 8.0;
    let k_steps_u32 = req.k.div_ceil(plan.tile_k).max(1);
    let sf_slots = crate::codegen::gemm::plan::block_scaled_was_a_sf_slots(req.dtype, plan.tile_k);
    let sf_blk = block_scale_block_size(req.dtype);
    let k_blks = req.k.div_ceil(sf_blk);
    let tile_sf_panels = k_steps_u32.saturating_mul(sf_slots);
    let full_pan = k_blks / 4;
    let tma_w_panels = if b_tiled_scales { full_pan.min(tile_sf_panels) } else { 0 };
    let partial_w_blks = if b_tiled_scales
        && !matches!(req.dtype, MmaDType::NvFp4)
        && full_pan < tile_sf_panels
    {
        k_blks % 4
    } else {
        0
    };
    let role1_w_panels = tile_sf_panels.saturating_sub(tma_w_panels);

    let row_b = f64::from(plan.tile_k) * element;
    let x_smem_per_tile_cluster = if x_is_tma {
        0.0
    } else {
        f64::from(k_steps_u32) * f64::from(plan.tile_m) * row_b
    };
    let x_smem_per_tile_cta = x_smem_per_tile_cluster / f64::from(cta_div);
    let q_x_active = plan.tile_m.div_ceil(32).min(4);
    let sfb_smem_per_tile_cta = f64::from(tile_sf_panels) * f64::from(q_x_active * 128);
    let sfa_smem_per_tile_cta = f64::from(role1_w_panels) * 512.0;
    let role1_fenced_bytes_per_tile =
        x_smem_per_tile_cta + sfb_smem_per_tile_cta + sfa_smem_per_tile_cta;
    let total_tiles = (tiles_m as f64) * (tiles_n as f64);
    let role1_smem_bytes = total_tiles
        * (x_smem_per_tile_cluster
            + f64::from(cta_div) * (sfb_smem_per_tile_cta + sfa_smem_per_tile_cta));

    let x_code_l2 = if x_is_tma {
        0.0
    } else {
        (tiles_n as f64) * f64::from(req.m) * f64::from(req.k) * element
    };
    let total_x_sf_l2_bytes =
        f64::from(cta_div) * (tiles_n as f64) * f64::from(req.m) * f64::from(k_blks);
    let role1_w_sf_l2 = if b_tiled_scales {
        (tiles_m as f64) * f64::from(req.n) * f64::from(partial_w_blks)
    } else {
        (tiles_m as f64) * f64::from(req.n) * f64::from(k_blks)
    };
    let tma_w_sf_l2 =
        total_tiles * f64::from(cta_div) * f64::from(tma_w_panels) * 512.0;
    let total_w_sf_l2_bytes = tma_w_sf_l2 + role1_w_sf_l2;
    let role1_l2_bytes = x_code_l2 + total_x_sf_l2_bytes + role1_w_sf_l2;

    let active_g = req.groups.min(req.m).max(1);
    let valid_x_sf_rows = u64::from(plan.tile_m).min(u64::from(req.m.div_ceil(active_g)));
    let valid_b_rows = u64::from(plan.tile_n / cta_div).min(u64::from(req.n));
    let tma_w_sf_per_tile = u64::from(tma_w_panels).saturating_mul(512);
    let tma_w_sf_bytes_per_step = tma_w_sf_per_tile.div_ceil(u64::from(k_steps_u32));
    let w_sf_l2_per_tile = if b_tiled_scales {
        tma_w_sf_per_tile.saturating_add(valid_b_rows.saturating_mul(u64::from(partial_w_blks)))
    } else {
        valid_b_rows.saturating_mul(u64::from(k_blks))
    };
    let x_sf_l2_per_tile = valid_x_sf_rows.saturating_mul(u64::from(k_blks));
    let ring_scale_l2_bytes_per_step = x_sf_l2_per_tile
        .saturating_add(w_sf_l2_per_tile)
        .div_ceil(u64::from(k_steps_u32));

    WasAScaleAccounting {
        role1_smem_bytes,
        role1_l2_bytes,
        role1_fenced_bytes_per_tile,
        total_x_sf_l2_bytes,
        total_w_sf_l2_bytes,
        tma_w_sf_bytes_per_step,
        ring_scale_l2_bytes_per_step,
    }
}

impl WasAScaleAccounting {
    /// Aggregate Role 1 (Warps 4..5 = 64 threads) SMEM/L2 work across all physical CTAs
    /// (`programs = clusters * cta_div`, which `staged_producer_chain` divides per physical CTA).
    fn role1_work(self) -> Work {
        Work {
            shared_bytes: self.role1_smem_bytes,
            l2_bytes: self.role1_l2_bytes,
            ..Work::default()
        }
    }
}

/// Physical block-scale staging accounting for non-W-as-A Blackwell `tcgen05` block-scaled
/// launches (`Dense`, `GroupedGmm`, `GroupedTgmm`), shared across `gemm_work_slices`,
/// `gemm_chains_with_decode`, and `tma_ring_service_slices`:
/// - When `blackwell_dense_tma_block_scales` holds (`tma_direct == true`), `L_ROLE_TMA` issues
///   `sf_slots * (1 + sfb_chunks)` 512 B 1D `cp.async.bulk.shared::cta` loads per CTA per K-step
///   onto local `full_bars` (`tma_sf_bytes_per_step == ring_sf_l2_bytes_per_step`), eliminating
///   `L_ROLE_AUX` and both `fence.proxy.async.shared::cta` per K-step.
/// - Otherwise `L_ROLE_AUX` (Warps 6..7, 64 threads) executes `emit_stage_block_scale_slots`
///   (plus `emit_tgmm_smem_mask_k_bounds` on boundary TGMM steps) with 2 proxy fences and 1
///   barrier per K-step: 128-aligned tiled 4-kblk panels take `emit_fast_tiled_512b` (1 coalesced
///   16 B `v4.b32` warp load = 512 B L2), unaligned tiled panels fall back to 2-pass `emit_place`
///   with strided `ld.global.u32` (2,048 B L2 sector traffic and 17-op swizzle per pass), and flat
///   panels execute linear `ld.global.u32` loads across valid rows.
#[derive(Debug, Clone, Copy)]
struct BlockScaleAccounting {
    tma_direct: bool,
    tma_sf_bytes_per_step: u64,
    ring_sf_l2_bytes_per_step: u64,
    total_a_sf_l2_bytes: f64,
    total_b_sf_l2_bytes: f64,
    aux_smem_bytes: f64,
    aux_l1_bytes: f64,
    aux_l2_bytes: f64,
    aux_int_ops: f64,
    aux_ctrl_ops: f64,
    aux_fenced_bytes_per_tile: f64,
    #[cfg(test)]
    flat_cold_a_step_bytes: f64,
    #[cfg(test)]
    kmask_frac: f64,
}

#[allow(clippy::too_many_arguments)]
fn block_scale_staging_accounting(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    reads: GemmReads,
    tiles_m: i64,
    tiles_n: i64,
    drain: DrainMode,
    residual_slices: u8,
    l1_ctx: Option<(Option<u64>, i64)>,
) -> BlockScaleAccounting {
    let gcd_u32 = |mut a: u32, mut b: u32| -> u32 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a.max(1)
    };
    let red_k = if req.kind.is_tgmm() {
        req.m.div_ceil(req.groups.max(1))
    } else {
        req.k
    };
    let k_steps_tile = red_k.div_ceil(plan.tile_k).max(1);
    let k_steps_cta = gemm_cta_k_steps(req, plan).max(1);
    let total_steps = (tiles_m.max(1) as f64) * (tiles_n.max(1) as f64) * f64::from(k_steps_tile);
    let cta_div = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let sfb_chunks = crate::codegen::gemm::epilogue::tcgen05_sfb_panel_chunks(plan.tile_n);
    let sf_slots = crate::codegen::gemm::plan::block_scale_sf_slots(*req, plan.tile_k);
    let slice_mult = u32::from(residual_slices.max(1));
    let a_panels_per_step = sf_slots.saturating_mul(slice_mult);
    let b_panels_per_step = sf_slots.saturating_mul(sfb_chunks).saturating_mul(slice_mult);
    let total_panels_per_step = a_panels_per_step.saturating_add(b_panels_per_step);
    let panel_bytes_per_step = u64::from(total_panels_per_step).saturating_mul(512);
    let b_parts = if drain.b_parted { 2u8 } else { 1u8 };
    let tma_direct = reads.a.is_none()
        && reads.b.is_none()
        && crate::codegen::gemm::plan::blackwell_dense_tma_block_scales(
            *req,
            *plan,
            drain.input_tiled_scales,
            b_parts,
            residual_slices,
        );
    if tma_direct {
        let total_a_sf_l2_bytes =
            total_steps * f64::from(cta_div) * f64::from(a_panels_per_step) * 512.0;
        let total_b_sf_l2_bytes =
            total_steps * f64::from(cta_div) * f64::from(b_panels_per_step) * 512.0;
        return BlockScaleAccounting {
            tma_direct: true,
            tma_sf_bytes_per_step: panel_bytes_per_step,
            ring_sf_l2_bytes_per_step: panel_bytes_per_step,
            total_a_sf_l2_bytes,
            total_b_sf_l2_bytes,
            aux_smem_bytes: 0.0,
            aux_l1_bytes: 0.0,
            aux_l2_bytes: 0.0,
            aux_int_ops: 0.0,
            aux_ctrl_ops: 0.0,
            aux_fenced_bytes_per_tile: 0.0,
            #[cfg(test)]
            flat_cold_a_step_bytes: 0.0,
            #[cfg(test)]
            kmask_frac: 0.0,
        };
    }

    let sf_blk = block_scale_block_size(req.dtype);
    let k_blks = red_k.div_ceil(sf_blk);
    let step_k_blks = (plan.tile_k / sf_blk).max(1);
    let total_k_slots = k_steps_tile.saturating_mul(sf_slots).max(1);
    let full_k_slots = if step_k_blks.is_multiple_of(4) {
        (k_blks / 4).min(total_k_slots)
    } else {
        let mut cnt = 0u32;
        let period = 4 / gcd_u32(step_k_blks, 4);
        let full_periods = k_steps_tile / period;
        let rem_steps = k_steps_tile % period;
        for step in 0..period {
            let mult = full_periods + u32::from(step < rem_steps);
            if mult == 0 {
                continue;
            }
            if step.saturating_mul(step_k_blks).is_multiple_of(4) {
                cnt = cnt.saturating_add(mult.saturating_mul(step_k_blks / 4));
            }
        }
        cnt.min(k_blks / 4)
    };
    let kmask_steps = if req.kind.is_tgmm() {
        if req.groups <= 1 {
            u32::from(!req.m.is_multiple_of(plan.tile_k))
        } else {
            2u32.min(k_steps_tile)
        }
    } else {
        0u32
    };
    let kmask_frac = f64::from(kmask_steps) / f64::from(k_steps_tile);
    let k_fast_frac =
        (f64::from(full_k_slots) / f64::from(total_k_slots)) * (1.0 - 0.5 * kmask_frac);

    let aligned_chunk_frac = |extent: u32, step: u32, chunks: u32, tiles: u32| -> f64 {
        let total_chunks = u64::from(tiles.max(1)).saturating_mul(u64::from(chunks.max(1)));
        if extent < 128 || total_chunks == 0 {
            return 0.0;
        }
        let period = 128 / gcd_u32(step, 128);
        let full_stride = u64::from(period).saturating_mul(u64::from(step));
        let limit = u64::from(extent - 128);
        let mut fast = 0u64;
        let max_k = u64::from(tiles.saturating_sub(1)) / u64::from(period);
        for ch in 0..chunks {
            let ch_off = u64::from(ch) * 128;
            if ch_off <= limit {
                let fit_k = (limit - ch_off) / full_stride;
                fast = fast.saturating_add(fit_k.min(max_k) + 1);
            }
        }
        (fast as f64) / (total_chunks as f64)
    };
    let a_tiled = drain.input_tiled_scales;
    let b_tiled = drain.input_tiled_scales || drain.b_tiled_scales;
    let a_ext = if req.kind.is_tgmm() { req.n } else { req.m };
    let b_ext = if req.kind.is_tgmm() { req.k } else { req.n };
    let local_m = (plan.tile_m / cta_div).max(1);
    let local_n = (plan.tile_n / cta_div).max(1);
    let a_tiles_single = a_ext.div_ceil(plan.tile_m).max(1);
    let b_tiles_single = b_ext.div_ceil(plan.tile_n).max(1);
    let a_fast_frac = if a_tiled
        && !matches!(req.gather_mode, crate::codegen::gemm::plan::GemmGatherMode::GatheredRows)
    {
        aligned_chunk_frac(a_ext, local_m, 1, a_tiles_single.saturating_mul(cta_div)) * k_fast_frac
    } else {
        0.0
    };
    let b_fast_frac = if b_tiled && !req.epilogue.is_gated_packed() {
        aligned_chunk_frac(b_ext, plan.tile_n, sfb_chunks, b_tiles_single) * k_fast_frac
    } else {
        0.0
    };

    // Flat `[rows, k_blks]` scale loads (`epilogue.rs:378-415`): each 32-row quarter issues
    // `ld.global.u32` (or 4x `ld.global.u8` when `k_blks` / `step_k_blks` misses 4 B alignment)
    // at row stride `k_blks` bytes, touching up to 32 distinct 32 B L2 sectors per warp
    // (`4,096 B` cold sectors per 128-row panel at `k_blks >= 32` vs `512 B` coalesced tiled).
    // Consecutive K-steps within the same 32 B sector reuse L1 while remaining SM L1 holds the
    // active scale lines (`resident * (a_rows + b_cols) * 32 B`); capacity misses re-fetch cold
    // sectors from L2.
    let a_rows_valid = local_m.min(a_ext);
    let b_cols_valid = plan.tile_n.min(b_ext);
    let flat_step_sector_bytes = |rows: u32| -> f64 {
        let mut bytes = 0u64;
        let mut rem = rows;
        let row_secs = u64::from(step_k_blks.div_ceil(32));
        while rem > 0 {
            let q = rem.min(32);
            let span = u64::from(q - 1) * u64::from(k_blks) + u64::from(step_k_blks);
            let secs = (u64::from(q) * row_secs).min(span.div_ceil(32));
            bytes = bytes.saturating_add(secs.saturating_mul(32));
            rem -= q;
        }
        bytes as f64
    };
    let a_flat_cold_step = flat_step_sector_bytes(a_rows_valid) * f64::from(slice_mult);
    let b_flat_cold_step = flat_step_sector_bytes(b_cols_valid) * f64::from(slice_mult);
    let flat_amort_step = |rows: u32| -> f64 {
        (u64::from(rows).saturating_mul(u64::from(k_blks)).div_ceil(32) as f64 * 32.0
            / f64::from(k_steps_tile))
            * f64::from(slice_mult)
    };
    let scale_l1_miss = match l1_ctx {
        Some((Some(l1_cap), res)) => {
            let sm_scale_l1 = u64::try_from(res.max(1))
                .unwrap_or(1)
                .saturating_mul(u64::from(a_rows_valid.saturating_add(b_cols_valid)))
                .saturating_mul(32);
            if sm_scale_l1 > l1_cap {
                1.0 - (l1_cap as f64 / sm_scale_l1 as f64)
            } else {
                0.0
            }
        }
        _ => 0.0,
    };
    let flat_step_l2 = |cold: f64, amort: f64| -> f64 {
        let base = if k_steps_tile <= 1 { cold } else { amort.min(cold) };
        base + scale_l1_miss * (cold - base).max(0.0)
    };
    let flat_u32_fast = k_blks.is_multiple_of(4) && step_k_blks.is_multiple_of(4) && kmask_steps == 0;
    let (flat_int_p, flat_ctrl_p) = if flat_u32_fast { (1792.0, 384.0) } else { (6144.0, 768.0) };

    let operand_step_metrics =
        |tiled: bool, panels: u32, fast_frac: f64, flat_cold: f64, flat_amort: f64| -> (f64, f64, f64, f64) {
            let p = f64::from(panels);
            if tiled {
                let slow = 1.0 - fast_frac;
                let l2 = p * (fast_frac * 512.0 + slow * 2048.0);
                (
                    l2,
                    l2,
                    p * (fast_frac * 1376.0 + slow * 3712.0),
                    p * (fast_frac * 192.0 + slow * 512.0),
                )
            } else {
                (flat_step_l2(flat_cold, flat_amort), flat_cold, p * flat_int_p, p * flat_ctrl_p)
            }
        };
    let (a_l2_per_step, a_l1_per_step, a_int_per_step, a_ctrl_per_step) = operand_step_metrics(
        a_tiled,
        a_panels_per_step,
        a_fast_frac,
        a_flat_cold_step,
        flat_amort_step(a_rows_valid),
    );
    let (b_l2_per_step, b_l1_per_step, b_int_per_step, b_ctrl_per_step) = operand_step_metrics(
        b_tiled,
        b_panels_per_step,
        b_fast_frac,
        b_flat_cold_step,
        flat_amort_step(b_cols_valid),
    );
    let ring_sf_l2_bytes_per_step = (a_l2_per_step + b_l2_per_step).ceil() as u64;

    let row_bytes = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
    let kmask_chunks =
        f64::from(local_m.saturating_add(local_n)) * f64::from((row_bytes / 16).max(1));
    let kmask_int_per_step = kmask_frac * kmask_chunks * 12.0;
    let kmask_ctrl_per_step = kmask_frac * kmask_chunks;
    let kmask_smem_per_step =
        kmask_frac * 0.5 * f64::from(local_m.saturating_add(local_n)) * f64::from(row_bytes);

    let total_cta_steps = total_steps * f64::from(cta_div);
    let total_a_sf_l2_bytes = total_cta_steps * a_l2_per_step;
    let total_b_sf_l2_bytes = total_cta_steps * b_l2_per_step;
    let aux_smem_bytes =
        total_cta_steps * (panel_bytes_per_step as f64 + kmask_smem_per_step);
    let aux_l1_bytes = aux_smem_bytes + total_cta_steps * (a_l1_per_step + b_l1_per_step);
    let aux_l2_bytes = total_a_sf_l2_bytes + total_b_sf_l2_bytes;
    let aux_int_ops = total_cta_steps * (a_int_per_step + b_int_per_step + kmask_int_per_step);
    let aux_ctrl_ops = total_cta_steps * (a_ctrl_per_step + b_ctrl_per_step + kmask_ctrl_per_step);
    let aux_fenced_bytes_per_tile =
        f64::from(k_steps_cta) * (panel_bytes_per_step as f64 + kmask_smem_per_step);

    BlockScaleAccounting {
        tma_direct: false,
        tma_sf_bytes_per_step: 0,
        ring_sf_l2_bytes_per_step,
        total_a_sf_l2_bytes,
        total_b_sf_l2_bytes,
        aux_smem_bytes,
        aux_l1_bytes,
        aux_l2_bytes,
        aux_int_ops,
        aux_ctrl_ops,
        aux_fenced_bytes_per_tile,
        #[cfg(test)]
        flat_cold_a_step_bytes: a_flat_cold_step,
        #[cfg(test)]
        kmask_frac,
    }
}

impl BlockScaleAccounting {
    fn aux_work(self) -> Work {
        Work {
            shared_bytes: self.aux_l1_bytes,
            l2_bytes: self.aux_l2_bytes,
            integer_operations: self.aux_int_ops,
            control: self.aux_ctrl_ops,
            ..Work::default()
        }
    }
}

/// The weight bank stores a byte scale per block alongside the codes.
/// Shared-memory padding between rows never crosses the device link.
fn weight_bytes(mode: GemmScaleMode, depth: u32) -> f64 {
    let (bits, block) = bank_format(mode);
    f64::from(depth) * f64::from(bits) / 8.0 + f64::from(depth.div_ceil(block))
}

/// The codes and scale bytes a whole output row writes. Tiling a
/// scale plane changes only its ordering.
fn output_row_bytes(dtype: GemmOutputDType, cols: u32) -> f64 {
    match dtype {
        GemmOutputDType::NvFp4 => weight_bytes(GemmScaleMode::WeightOnlyNvFp4, cols),
        GemmOutputDType::MxFp8 => weight_bytes(GemmScaleMode::WeightOnlyMxFp8, cols),
        _ => f64::from(cols) * f64::from(dtype.element_bytes()),
    }
}

fn stage_payload(req: &GemmPlanRequest, plan: &GemmLaunchPlan, a_rows: u32) -> f64 {
    let row = f64::from(plan.tile_k) * f64::from(req.dtype.element_bits()) / 8.0;
    if crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan) {
        let cta_div = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
        let sf_b = f64::from(crate::codegen::gemm::plan::block_scaled_was_a_sf_slots(
            req.dtype,
            plan.tile_k,
        )) * 1024.0;
        return f64::from(plan.tile_m + plan.tile_n) * row + f64::from(cta_div) * sf_b;
    }
    let weight = if req.scale_mode.is_weight_only() && !crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan) {
        weight_bytes(req.scale_mode, plan.tile_k)
    } else {
        row
    };
    // Hopper 2×1 cluster multicast writes the full B tile into each CTA's SMEM from one L2 read.
    let b_copies = if crate::codegen::gemm::plan::hopper_mcast_2x1(plan) {
        f64::from(plan.cluster_ctas)
    } else {
        1.0
    };
    f64::from(a_rows) * row + f64::from(plan.tile_n) * b_copies * weight
}

/// Weight expansion in build_gmm_weight_only and the vector dot loops.
/// The grouped BF16 path expands and scales pairs directly with hardware `cvt.rn.f16x2.e2m1x2`
/// where supported (`facts.supports_hw_e2m1`, matching `grouped.rs`) or software bit-ops + BF16x2 FMAs.
/// The vector path accumulates a block before scaling it.
fn expand_weights(req: &GemmPlanRequest, facts: &NvidiaTargetFacts, codes: f64, work: &mut Work) {
    let (bits, block) = bank_format(req.scale_mode);
    let nv = bits == 4;
    let scales = codes / f64::from(block);
    let vector = req.kind.is_gemv();
    if nv {
        if facts.supports_fp8 {
            work.conversions += 3.0 * scales;
        } else {
            let (e4m3_i, e4m3_f, e4m3_c) = emit_load_work(HookDtype::F8E4M3);
            work.integer_operations += e4m3_i * scales;
            work.operations += e4m3_f * scales;
            work.conversions += e4m3_c * scales;
        }
    } else {
        work.integer_operations += 5.0 * scales;
    }
    if !vector && nv && req.dtype == MmaDType::Bf16 {
        if facts.supports_fp4 {
            work.integer_operations += 3.0 * (codes / 2.0);
            work.operations += 0.5 * codes;
            work.conversions += 0.5 * codes + scales;
        } else {
            work.integer_operations += 9.0 * (codes / 2.0);
            work.operations += codes;
            work.conversions += scales;
        }
        return;
    }
    let hardware = if nv { vector && facts.supports_fp4 } else { facts.supports_fp8 };
    if hardware {
        work.conversions += 1.5 * codes;
    } else {
        // Extract magnitude and sign, position them and apply the
        // bias. E4M3 additionally selects the reserved NaN code.
        work.integer_operations += (if nv { 5.0 } else { 7.0 }) * codes;
        work.operations += codes;
    }
    if vector {
        work.operations += 2.0 * scales;
    } else {
        work.operations += codes;
        work.conversions += codes / 2.0;
    }
}

fn gemv_work(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
    hooks: OperandReadHooks<'_>,
) -> Option<Work> {
    let (m, n, k) = (f64::from(req.m), f64::from(req.n), f64::from(req.k));
    let parts = f64::from(plan.splits);
    let out = if req.epilogue.is_gated_packed() { req.n / 2 } else { req.n };
    let output = m * output_row_bytes(req.output_dtype, out);
    let partials = m * n * parts * 4.0;
    if req.kind.is_gemv_merge() {
        return Some(Work {
            operations: m * n * (parts - 1.0),
            device_bytes: partials + output,
            l2_bytes: partials + output,
            kernels: 1.0,
            ..Work::default()
        });
    }
    let row_tiles = f64::from(req.m.div_ceil(plan.tile_m));
    let columns = f64::from(out.div_ceil(plan.tile_n));
    let scalar = plan.tile_m == 1;
    let mut work = if scalar {
        Work { operations: 2.0 * m * n * k, fused_multiply_adds: m * n * k, ..Work::default() }
    } else {
        let padded_n = columns * f64::from(plan.tile_n) * (n / f64::from(out));
        let padded_k = f64::from(req.k.div_ceil(plan.tile_k)) * f64::from(plan.tile_k);
        products_of(req.dtype, 2.0 * row_tiles * f64::from(plan.tile_m) * padded_n * padded_k)?
    };
    let a_bytes = m * k * f64::from(req.dtype.element_bits()) / 8.0;
    let groups = product_groups(req);
    let written = if plan.splits > 1 { partials } else { output };
    let codes = row_tiles * n * k;
    let weight_row = if req.scale_mode.is_weight_only() || req.scale_mode.is_block_scaled() {
        expand_weights(req, facts, codes, &mut work);
        weight_bytes(req.scale_mode, req.k)
    } else {
        let raw = reads.b.unwrap_or(RawOperand::Elements(req.dtype));
        f64::from(raw.row_bytes(req.k)?)
    };
    work.device_bytes = a_bytes + f64::from(groups) * n * weight_row + written;
    work.l2_bytes = a_bytes * columns + row_tiles * n * weight_row + written;
    if let Some(read) = hooks.b {
        let profile = HookReadProfile::from_read(
            Some(read), reads.b, 1, [plan.tile_n, plan.tile_k], None, 0.0, 0.0,
        );
        work.device_bytes += side_footprint_bytes(read.program, [req.n, req.k], groups) as f64;
        work.l2_bytes += codes * profile.side_bytes;
        work.integer_operations += codes * profile.int_ops;
        work.operations += codes * profile.fp_ops;
        work.exponentials += codes * profile.special_ops;
        work.conversions += codes * profile.convs;
    }
    work.compulsory_l2_bytes = work.l2_bytes.min(work.device_bytes);
    work.kernels = 1.0;
    Some(work)
}

/// Per-SM `(A, B)` side-operand working-set descriptors (`SmSideExtent`) touched in L1 across
/// all waves executed by one active SM.
fn gemm_sm_side_extents(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    tiles_m: i64,
    tiles_n: i64,
    resident: i64,
) -> [SmSideExtent; 2] {
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let bw_a_peers = i64::from(plan.blackwell_a_mcast_peers());
    let splits = plan.splits.max(1);
    let cluster_ctas = u64::from(plan.cluster_ctas.max(1));
    let wave_clusters = gemm_wave_clusters(plan, facts, resident);
    let active_sms = wave_clusters
        .saturating_mul(cluster_ctas)
        .min(u64::from(facts.multiprocessors.max(1)))
        .max(1);
    let total_tiles = u64::try_from(tiles_m.saturating_mul(tiles_n / bw_a_peers))
        .unwrap_or(1)
        .saturating_mul(u64::from(splits));
    let sm_tiles = u32::try_from(
        total_tiles
            .saturating_mul(cluster_ctas)
            .div_ceil(active_sms)
            .max(1),
    )
    .unwrap_or(u32::MAX);
    let groups = product_groups(req);
    let k_steps = gemm_cta_k_steps(req, plan).max(1);
    if req.kind.is_tgmm() {
        let m_per_g = req.m.div_ceil(groups);
        let split_rows = m_per_g.div_ceil(splits);
        [
            SmSideExtent {
                full_rows: req.m,
                full_cols: req.n,
                part_rows: split_rows,
                part_cols: (plan.tile_m / cta_div).min(req.n),
                stage_rows: plan.tile_k,
                k_steps,
                sm_tiles,
                groups,
                is_tgmm: true,
            },
            SmSideExtent {
                full_rows: req.m,
                full_cols: req.k,
                part_rows: split_rows,
                part_cols: (plan.tile_n / cta_div).min(req.k),
                stage_rows: plan.tile_k,
                k_steps,
                sm_tiles,
                groups,
                is_tgmm: true,
            },
        ]
    } else {
        let k_split = k_steps.saturating_mul(plan.tile_k).min(req.k);
        let a_box_rows = crate::codegen::gemm::persistent::dense_a_box_rows(req, plan);
        let b_box_rows = plan.tile_n / cta_div;
        [
            SmSideExtent {
                full_rows: req.m,
                full_cols: req.k,
                part_rows: a_box_rows.min(req.m),
                part_cols: k_split,
                stage_rows: a_box_rows,
                k_steps,
                sm_tiles,
                groups,
                is_tgmm: false,
            },
            SmSideExtent {
                full_rows: req.n,
                full_cols: req.k,
                part_rows: b_box_rows.min(req.n),
                part_cols: k_split,
                stage_rows: b_box_rows,
                k_steps,
                sm_tiles,
                groups,
                is_tgmm: false,
            },
        ]
    }
}

#[cfg(test)]
fn gemm_sm_side_domains(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    tiles_m: i64,
    tiles_n: i64,
    resident: i64,
) -> [[u32; 2]; 2] {
    let [a, b] = gemm_sm_side_extents(req, plan, facts, tiles_m, tiles_n, resident);
    if a.is_tgmm {
        [
            [a.part_rows, a.sm_tiles.saturating_mul(a.part_cols).min(a.full_cols)],
            [b.part_rows, b.sm_tiles.saturating_mul(b.part_cols).min(b.full_cols)],
        ]
    } else {
        [
            [a.sm_tiles.saturating_mul(a.part_rows).min(a.full_rows), a.part_cols],
            [b.sm_tiles.saturating_mul(b.part_rows).min(b.full_rows), b.part_cols],
        ]
    }
}

/// Only nonempty banks launch forward products. A weight gradient
/// writes the full bank, including the empty experts' zeros.
fn product_groups(req: &GemmPlanRequest) -> u32 {
    if req.kind.is_tgmm() { req.groups } else { req.groups.min(req.m) }.max(1)
}

/// A partial tile costs a whole one, and every tile stages its own copy of its rows and columns.
#[cfg(test)]
fn gemm_work(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    (reads, read_hooks): (GemmReads, OperandReadHooks<'_>),
    b_kn: bool,
    drain: DrainMode,
    launch_ctas: [i64; 2],
) -> Option<Work> {
    gemm_work_slices(req, plan, facts, (reads, read_hooks), (b_kn, 1), drain, launch_ctas)
}

fn gemm_work_slices(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    (reads, read_hooks): (GemmReads, OperandReadHooks<'_>),
    (b_kn, residual_slices): (bool, u8),
    drain: DrainMode,
    launch_ctas: [i64; 2],
) -> Option<Work> {
    let [programs, resident] = launch_ctas;
    let slice_ops_mult = f64::from(residual_slices.max(1));
    let slice_mma_mult: i64 = if residual_slices == 2 { 3 } else { 1 };
    let weights = req.scale_mode.is_weight_only();
    let tcgen05_weights = crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan);
    let tcgen05_wasa = crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan);
    let family = if weights && !tcgen05_weights { NvidiaIsaFamily::AmpereAdaMmaSync } else { plan.exec_family() };
    let tiles = |extent: u32, tile: u32| i64::from(extent.div_ceil(tile));
    let element = f64::from(req.dtype.element_bits()) / 8.0;
    let row = |raw: Option<RawOperand>, depth: u32| {
        raw.unwrap_or(RawOperand::Elements(req.dtype)).row_bytes(depth).map(f64::from)
    };
    let bs_in = req.scale_mode.is_block_scaled();
    let a_row = |depth| {
        if bs_in {
            Some(block_scaled_row_bytes(req.dtype, depth))
        } else {
            row(reads.a, depth)
        }
    };
    let b_row = |depth| {
        if bs_in {
            Some(block_scaled_row_bytes(req.dtype, depth))
        } else if weights {
            Some(weight_bytes(req.scale_mode, depth))
        } else {
            row(reads.b, depth)
        }
    };
    let bw_a_peers = i64::from(plan.blackwell_a_mcast_peers());
    let (tiles_m, tiles_n, depth, operands, result) = match req.kind {
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm => {
            let groups = product_groups(req);
            let tm = i64::try_from(grouped_m_tiles(req, plan.tile_m)).ok()?;
            let tn = i64::from(
                req.n
                    .div_ceil(plan.tile_n)
                    .div_ceil(plan.blackwell_a_mcast_peers())
                    .saturating_mul(plan.blackwell_a_mcast_peers()),
            );
            let d = tiles(req.k, plan.tile_k) * i64::from(plan.tile_k);
            let ops = f64::from(req.m) * a_row(req.k)?
                + f64::from(groups) * f64::from(req.n) * b_row(req.k)?;
            let out_n = if req.epilogue.is_gated_packed() { req.n / 2 } else { req.n };
            let res = f64::from(req.m) * output_row_bytes(req.output_dtype, out_n);
            (tm, tn, d, ops, res)
        }
        GemmKernelKind::GroupedTgmm => {
            let g = i64::from(req.groups.max(1));
            let m_per_g = req.m.div_ceil(req.groups.max(1));
            let tm = g.checked_mul(tiles(req.n, plan.tile_m))?;
            let tn = tiles(req.k, plan.tile_n);
            let d = tiles(m_per_g, plan.tile_k) * i64::from(plan.tile_k);
            let ops = if bs_in {
                (f64::from(req.n) + f64::from(req.k)) * block_scaled_row_bytes(req.dtype, req.m)
            } else {
                f64::from(req.m) * (row(reads.a, req.n)? + b_row(req.k)?)
            };
            let res = f64::from(req.groups.max(1))
                * f64::from(req.n)
                * f64::from(req.k)
                * f64::from(req.output_dtype.element_bytes());
            (tm, tn, d, ops, res)
        }
        _ => return None,
    };
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let (rows, columns) = (
        tiles_m.checked_mul(i64::from(plan.tile_m))?,
        tiles_n.checked_mul(i64::from(plan.tile_n))?,
    );
    let area = rows.checked_mul(columns)?;
    let mut tensor = match req.dtype {
        MmaDType::NvFp4 | MmaDType::MxFp4 => {
            let wide = !tcgen05_wasa
                && crate::codegen::gemm::ring::k96_triples(facts.target_sm, *req, *plan, b_kn);
            let extended = if wide {
                // Each split gets floor(steps/splits) steps, plus one
                // for the first remainder splits. Tails cannot combine
                // across independent accumulators.
                let steps = u32::try_from(depth / i64::from(plan.tile_k)).ok()?;
                let splits = if req.kind.is_dense() { plan.splits.max(1) } else { 1 };
                let assignment = rime_schedule::work_domain::SplitSteps::new(steps, splits)?;
                let triples = assignment.complete_groups(std::num::NonZeroU32::new(3)?);
                i64::from(triples) * 3 * i64::from(plan.tile_k)
            } else { 0 };
            nvfp4_product_depths(area.checked_mul(slice_mma_mult)?, depth, extended)
        }
        dtype => products_of(dtype, 2.0 * area as f64 * depth as f64)?,
    };
    let k_steps = (depth / i64::from(plan.tile_k)) as f64;
    let steps = tiles_m as f64 * tiles_n as f64 * k_steps;
    let a_m_mult = if crate::codegen::gemm::plan::hopper_mcast_2x1(plan) { plan.cluster_ctas } else { cta_div };
    let a_rows = if residual_slices == 2 {
        plan.tile_m
    } else {
        crate::codegen::gemm::persistent::dense_a_box_rows(req, plan) * a_m_mult
    };
    // Each operand's rows loaded from L2 across all tiles: Dense TMA and group-masked staging
    // zero-fill out-of-bounds rows without L2 reads, while ungathered GroupedGmm uses a single
    // global `[M, K]` TMA map whose interior group tails spill into the next group's rows and
    // clip only at global `M`.
    let wasa_acct = tcgen05_wasa
        .then(|| was_a_scale_accounting(req, plan, tiles_m, tiles_n, drain.b_tiled_scales));
    let l1_cap_bytes = remaining_sm_l1_bytes(facts, plan, resident);
    let bs_acct = (matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && bs_in && !tcgen05_wasa)
        .then(|| {
            block_scale_staging_accounting(
                req,
                plan,
                reads,
                tiles_m,
                tiles_n,
                drain,
                residual_slices,
                Some((l1_cap_bytes, resident)),
            )
        });
    let (a_lying, b_lying) = match req.kind {
        GemmKernelKind::Dense => {
            if let Some(acct) = bs_acct {
                let code_row = f64::from(req.k) * element;
                (
                    (tiles_n / bw_a_peers) as f64 * f64::from(req.m) * code_row * slice_ops_mult
                        + acct.total_a_sf_l2_bytes,
                    tiles_m as f64 * f64::from(req.n) * code_row * slice_ops_mult
                        + acct.total_b_sf_l2_bytes,
                )
            } else {
                (
                    (tiles_n / bw_a_peers) as f64 * f64::from(req.m) * a_row(req.k)? * slice_ops_mult,
                    tiles_m as f64 * f64::from(req.n) * b_row(req.k)? * slice_ops_mult,
                )
            }
        }
        GemmKernelKind::GroupedGmm => {
            let a_rows_l2 = if plan.uses_tma
                && matches!(req.gather_mode, crate::codegen::gemm::plan::GemmGatherMode::None)
            {
                let full = tiles_m as f64 * f64::from(plan.tile_m);
                let g = product_groups(req);
                let m_avg = f64::from(req.m) / f64::from(g);
                let tm = f64::from(plan.tile_m);
                let rem = m_avg - ((m_avg - 1.0).max(0.0) / tm).floor() * tm;
                let first_clip = (tm - rem).max(0.0);
                if m_avg <= 0.0 {
                    0.0
                } else if first_clip == 0.0 {
                    full
                } else {
                    let n_clipped = ((first_clip / m_avg).floor() + 1.0).min(f64::from(g));
                    let total_clip = n_clipped * (first_clip - 0.5 * (n_clipped - 1.0) * m_avg);
                    (full - total_clip).max(f64::from(req.m))
                }
            } else {
                f64::from(req.m)
            };
            if let Some(acct) = wasa_acct {
                let code_row = f64::from(req.k) * element;
                (
                    (tiles_n as f64 * a_rows_l2 * code_row + acct.total_x_sf_l2_bytes) * slice_ops_mult,
                    (tiles_m as f64 * f64::from(req.n) * code_row + acct.total_w_sf_l2_bytes) * slice_ops_mult,
                )
            } else if let Some(acct) = bs_acct {
                let code_row = f64::from(req.k) * element;
                (
                    tiles_n as f64 * a_rows_l2 * code_row * slice_ops_mult + acct.total_a_sf_l2_bytes,
                    tiles_m as f64 * f64::from(req.n) * code_row * slice_ops_mult + acct.total_b_sf_l2_bytes,
                )
            } else {
                (
                    tiles_n as f64 * a_rows_l2 * a_row(req.k)? * slice_ops_mult,
                    tiles_m as f64 * f64::from(req.n) * b_row(req.k)? * slice_ops_mult,
                )
            }
        }
        _ => {
            if let Some(acct) = bs_acct {
                let code_step = f64::from(plan.tile_k) * element;
                (
                    steps * f64::from(a_rows) * code_step * slice_ops_mult + acct.total_a_sf_l2_bytes,
                    steps * f64::from(plan.tile_n) * code_step * slice_ops_mult + acct.total_b_sf_l2_bytes,
                )
            } else {
                (
                    steps * f64::from(a_rows) * a_row(plan.tile_k)? * slice_ops_mult,
                    steps * f64::from(plan.tile_n) * b_row(plan.tile_k)? * slice_ops_mult,
                )
            }
        }
    };
    let operands = operands * slice_ops_mult;
    let sf_smem = if bs_in && !tcgen05_wasa {
        f64::from(crate::codegen::gemm::plan::block_scale_smem_bytes_per_stage(
            *req, family, plan.uses_tma, plan.tile_n, plan.tile_k,
        )) * f64::from(cta_div)
    } else {
        0.0
    };
    let staged = steps * (stage_payload(req, plan, a_rows) + sf_smem) * slice_ops_mult;
    let per_piece_prod = 128 / req.dtype.element_bits();
    let narrow_conv = if matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) { 0.5 } else { 1.0 };
    let mut moved = 0.0;
    let mut extra_l2_bytes = 0.0;
    let mut extra_l1_bytes = 0.0;
    if matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma) {
        // Consumer warps (`warpgroups * 128` threads) hold `tile_m * tile_n / cons_threads` FP32
        // accumulators plus fragment/stage/loop registers (~60 plain, ~96 hooked/block-scaled);
        // exceeding 255 regs spills to local memory each K-step (8 B/reg/step across L1 and L2).
        let cons_threads = plan.warpgroups.max(1).saturating_mul(128);
        let base_regs = if reads.a.is_some() || reads.b.is_some() || !matches!(req.scale_mode, GemmScaleMode::None) {
            96
        } else {
            60
        };
        let raw_cons_regs = (plan.tile_m.saturating_mul(plan.tile_n) / cons_threads).saturating_add(base_regs);
        if raw_cons_regs > 255 {
            let spill_bytes = steps * f64::from(cons_threads) * f64::from((raw_cons_regs - 255) * 8);
            extra_l2_bytes += spill_bytes;
            extra_l1_bytes += spill_bytes;
        }
    }
    let mut producer_work = Work::default();
    let mut copier_threads = 0u32;
    let mut inline_consumer_decode = false;
    let mut copier_ilp = f64::from(per_piece_prod);
    let mut l1_stall_ops = 0.0;
    let mut cold_l2_rounds = 0.0;
    let mut cap_l2_rounds = 0.0;
    let groups = product_groups(req);
    let [a_full, b_full] = if req.kind.is_tgmm() {
        [[req.m, req.n], [req.m, req.k]]
    } else {
        [[req.m, req.k], [req.n, req.k]]
    };
    let aggregate_side_bytes = read_hooks
        .a
        .map_or(0u64, |r| side_footprint_bytes(r.program, a_full, groups))
        .saturating_add(
            read_hooks
                .b
                .map_or(0u64, |r| side_footprint_bytes(r.program, b_full, groups)),
        );
    let [a_sm_ext, b_sm_ext] = gemm_sm_side_extents(req, plan, facts, tiles_m, tiles_n, resident);
    let sm_side_bytes = read_hooks
        .a
        .map_or(0u64, |r| sm_side_footprint_bytes(r.program, a_sm_ext))
        .saturating_add(
            read_hooks
                .b
                .map_or(0u64, |r| sm_side_footprint_bytes(r.program, b_sm_ext)),
        );
    // Shared LRU capacity-miss fraction across BOTH operands' per-SM side working set against the
    // SM's actual remaining L1 SRAM (`None` when pinned facts are unavailable -> no fabricated stall).
    let l2_miss_frac = match l1_cap_bytes {
        Some(cap) if sm_side_bytes > cap => {
            if cap == 0 {
                1.0
            } else {
                1.0 - (cap as f64 / sm_side_bytes as f64)
            }
        }
        _ => 0.0,
    };

    let mut extra_prod_chains: Vec<Chain> = Vec::new();
    if tcgen05_weights {
        // `weight_only::build_tcgen05_weight_only`: `(threads_per_block - 192)`-thread W loader+decoder
        // decodes directly from global into swizzled BF16/F16 SMEM (no raw-slot round-trip).
        let w_elems = steps * f64::from(plan.tile_n) * f64::from(plan.tile_k);
        copier_threads = plan.threads_per_block.saturating_sub(192);
        if matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4) {
            if req.dtype == MmaDType::Bf16 {
                producer_work.integer_operations = 1.5 * w_elems;
                producer_work.operations = 0.5 * w_elems;
                producer_work.conversions = 0.5 * w_elems;
            } else {
                // F16 path (`weight_only.rs`): `cvt.rn.f16x2.e2m1x2` + `mov.b32` + 2× `cvt.f32.f16`
                // + 2× `mul.f32` + `cvt.rn.f16x2.f32` per pair.
                producer_work.integer_operations = 0.5 * w_elems;
                producer_work.operations = w_elems;
                producer_work.conversions = 2.0 * w_elems;
            }
        } else {
            producer_work.operations = 1.0 * w_elems;
            producer_work.conversions = 2.0 * w_elems;
        }
        producer_work.shared_bytes = w_elems * element;
        producer_work.l2_bytes = b_lying;
    } else if let Some(acct) = wasa_acct {
        // `weight_only::build_tcgen05_block_scaled_was_a`: Warps 4..5 (64 threads) load X (when
        // gathered) + sfb + flat/partial-quartet sfa via vectorized `v4`/`v2` loads while Warp 6
        // issues hardware 3D TMA `W` (+ 2D TMA `X` when ungathered, + 1D bulk TMA `sfa` when
        // `drain.b_tiled_scales`).
        let op_work = acct.role1_work();
        if let Some(ch) = staged_producer_chain(
            facts,
            programs,
            resident,
            &op_work,
            StagedProducerParams::plain(plan.threads_per_block, 64, copier_ilp),
        ) {
            extra_prod_chains.push(ch);
        }
    } else if weights {
        let (warps_m, _, _) = weight_only_warps(plan.tile_m, plan.tile_n);
        let codes = steps * f64::from(plan.tile_n * plan.tile_k * warps_m);
        copier_threads = plan.threads_per_block;
        inline_consumer_decode = true;
        expand_weights(req, facts, codes, &mut producer_work);
    } else if stages_rows(*req, family) {
        // `staging.rs::emit_settle_read` runs on `settle_threads_for(family)` (`96` threads / 3 warps
        // on Hopper, `64` / 2 warps on Blackwell) in the producer role, short-circuiting out-of-bounds
        // padded rows (`row >= M` / `row >= N`) to zero without loading side operands or executing hook
        // ALU; `Along::N` (`b_kn` on B) skips column-run hoisting.
        let a_staged = !plan.uses_tma;
        let b_staged = !plan.b_uses_tma;
        let staged_a_elems = steps * f64::from(a_rows) * f64::from(plan.tile_k);
        let staged_b_elems = steps * f64::from(plan.tile_n) * f64::from(plan.tile_k);
        let raw_a_staged = steps * f64::from(a_rows) * row(reads.a, plan.tile_k)?;
        let raw_b_staged = steps * f64::from(plan.tile_n) * row(reads.b, plan.tile_k)?;
        // Each raw-slot staged operand adds three LSU SMEM transfers on top of the consumer's
        // `staged` read: raw-slot write + raw-slot read (`2 * raw`) + swizzled-slot write (`placed`).
        moved = f64::from(u8::from(a_staged)) * raw_a_staged
            + f64::from(u8::from(b_staged)) * raw_b_staged;
        extra_l1_bytes += f64::from(u8::from(a_staged)) * (staged_a_elems * element)
            + f64::from(u8::from(b_staged)) * (staged_b_elems * element);
        if a_staged || b_staged {
            copier_threads = settle_threads_for(family);
            let elem_bytes = (req.dtype.element_bits() / 8).max(1);
            let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
            let a_local_rows = crate::codegen::gemm::persistent::dense_a_box_rows(req, plan);
            let b_local_rows = plan.tile_n / cta_div;
            let a_row_fill =
                (f64::from(req.m) / (tiles_m as f64 * f64::from(a_rows)).max(1.0)).min(1.0);
            let b_row_fill =
                (f64::from(req.n) / (tiles_n as f64 * f64::from(plan.tile_n)).max(1.0)).min(1.0);
            let active_a_elems = staged_a_elems * a_row_fill;
            let active_b_elems = staged_b_elems * b_row_fill;
            for (is_staged, raw, hook_read, staged_elems, active_elems, raw_staged_bytes, op_rows, allow_hold, sm_ext) in [
                (a_staged, reads.a, read_hooks.a, staged_a_elems, active_a_elems, raw_a_staged, a_local_rows, true, a_sm_ext),
                (b_staged, reads.b, read_hooks.b, staged_b_elems, active_b_elems, raw_b_staged, b_local_rows, !b_kn, b_sm_ext),
            ] {
                if !is_staged {
                    continue;
                }
                // Share `staging::settle_packed_plan` (`reuse_group` + `scaled_e2m1`) so packed
                // reads (`g16` NVFP4) distribute `(row, group)` items across `copier_threads`,
                // reuse held scales across `packing.group`, and use paired `prmt.b32`/HW decode.
                let packed_plan = if allow_hold {
                    hook_read.and_then(|r| match r.stored {
                        Stored::Packed(packing) => Some((
                            packing,
                            settle_packed_plan(
                                r.program,
                                packing,
                                req.dtype,
                                plan.tile_k,
                                facts.supports_fp4,
                            )
                            .0,
                        )),
                        Stored::Elements(_) | Stored::SignedI8 => None,
                    })
                } else {
                    None
                };
                // SIMD lane predication on `copier_threads`:
                // - `Along::N` (`!allow_hold`) assigns `tile_k` rows (`emit_each_row`);
                // - `Along::K` element reads (`emit_settle_read`) distribute `op_rows * (tile_k / per_piece_prod)` 16B pieces;
                // - `Along::K` packed reads (`emit_settle_packed`) use `settle_packed_items` (`(row, group)` when distributed).
                let settle_items = if !allow_hold {
                    plan.tile_k.max(1)
                } else if matches!(raw, Some(RawOperand::Elements(_))) {
                    op_rows.saturating_mul((plan.tile_k / per_piece_prod).max(1)).max(1)
                } else if let Some((packing, pp)) = packed_plan {
                    settle_packed_items(op_rows, plan.tile_k, packing.group, elem_bytes, atom_bytes, pp)
                } else {
                    op_rows.max(1)
                };
                let simd_pad = f64::from(settle_items.div_ceil(copier_threads) * copier_threads)
                    / f64::from(settle_items);
                let eff_staged = staged_elems * simd_pad;
                let eff_elems = active_elems * simd_pad;
                // Base raw-slot stage + settle ALU (`shf.r.clamp` alignment shift + swizzle addr math,
                // ~8 int ops per 16B piece) and SMEM traffic (`raw_staged_bytes` read + `placed` write).
                producer_work.integer_operations += 1.0 * eff_staged;
                producer_work.shared_bytes += raw_staged_bytes + staged_elems * element;
                if let Some(raw_op) = raw {
                    let held_cols = allow_hold.then_some(plan.tile_k);
                    let vec_share = f64::from(u8::from(allow_hold && matches!(raw_op, RawOperand::Elements(_))));
                    let hold_piece = match packed_plan {
                        Some((packing, pp)) if pp.reuse_group => packing.group,
                        _ => per_piece_prod,
                    };
                    let scaled_e2m1 = packed_plan.and_then(|(_, pp)| pp.scaled);
                    let prof = HookReadProfile::from_read_mode(
                        hook_read,
                        Some(raw_op),
                        per_piece_prod,
                        hold_piece,
                        scaled_e2m1.is_some(),
                        [op_rows, plan.tile_k],
                        held_cols,
                        vec_share,
                        l2_miss_frac,
                        Some(sm_ext),
                    );
                    let (widen_int, widen_fp, widen_conv) = if let Some(sc) = scaled_e2m1 {
                        let batch_8 = !sc.hw
                            && packed_plan.is_some_and(|(p, _)| {
                                p.planes().next().is_some_and(|pl| pl.words == 1)
                            });
                        copier_ilp = if batch_8 { 2.0 } else { 1.0 };
                        scaled_e2m1_elem_work(sc, hold_piece, batch_8)
                    } else {
                        // Exact `staging::emit_widen` ops (`staging.rs:1580-1615`).
                        let (wi, wc) = match raw_op {
                            RawOperand::Elements(MmaDType::F8E4M3) => (2.0, 3.0),
                            RawOperand::Elements(MmaDType::F8E5M2) => (3.0, 2.0),
                            RawOperand::Elements(MmaDType::F16) => (1.0, 2.0),
                            RawOperand::Elements(MmaDType::Bf16) => (1.0, 0.0),
                            RawOperand::Elements(_) => (0.0, 0.0),
                            RawOperand::Packed { .. } => (0.0, 1.0),
                        };
                        (wi, 0.0, wc + narrow_conv)
                    };
                    producer_work.integer_operations += (widen_int + prof.int_ops) * eff_elems;
                    producer_work.operations += (widen_fp + prof.fp_ops) * eff_elems;
                    producer_work.exponentials += prof.special_ops * eff_elems;
                    producer_work.conversions += (widen_conv + prof.convs) * eff_elems;
                    extra_l2_bytes += prof.side_bytes * active_elems;
                    l1_stall_ops += prof.l1_stall_ops * eff_elems;
                    cold_l2_rounds += prof.cold_l2_rounds * eff_elems;
                    cap_l2_rounds += prof.cap_l2_rounds * eff_elems;
                }
            }
            producer_work.l2_bytes = moved + extra_l2_bytes;
        }
    } else if !req.kind.is_tgmm() && (reads.a.is_some() || reads.b.is_some()) {
        // `AmpereAdaMmaSync` / `BlackwellConsumerMmaTma` (`!stages_rows`) copy raw operand tiles
        // into SMEM (`emit_issue_read_tile`) and decode each `mma.sync` fragment inline inside the
        // consumer warps (`(wm, wn)` warp grid, `emit_read_fragment`): A once per `(ks, mi)` on
        // each `wn` warp, and B once per `(ks, ni)` on each `wm` warp across `m_passes`.
        let (wm, wn) =
            crate::codegen::gemm::plan::mma_sync_warp_grid(plan.tile_m, plan.tile_n, plan.warpgroups);
        copier_threads = wm * wn * 32;
        inline_consumer_decode = true;
        let per_reg = 32 / req.dtype.element_bits();
        let m_atoms = (plan.tile_m / (wm * 16)).max(1);
        let m_passes = m_atoms.div_ceil(4);
        let a_elems = steps * f64::from(a_rows) * f64::from(plan.tile_k);
        let b_elems = steps * f64::from(plan.tile_n) * f64::from(plan.tile_k);
        for (raw, hook_read, raw_elems, rep, op_rows, sm_ext) in [
            (reads.a, read_hooks.a, a_elems, wn, a_rows, a_sm_ext),
            (reads.b, read_hooks.b, b_elems, wm * m_passes, plan.tile_n, b_sm_ext),
        ] {
            let Some(raw_op) = raw else {
                continue;
            };
            let decoded_elems = raw_elems * f64::from(rep);
            let stored = hook_read.map(|r| r.stored);
            let fixed = stored.is_some_and(|s| fragment_read_is_fixed(s, req.dtype, plan.tile_k));
            let per_piece = if fixed { per_reg } else { 1 };
            let held_cols = fixed.then_some(plan.tile_k);
            let (scaled_e2m1, group_hoist) = if fixed {
                stored
                    .zip(hook_read)
                    .map_or((None, 1u32), |(s, r)| {
                        let hooked = Hooked::of(r.program, Role::A);
                        let held = hooked.held(Run {
                            along: Coordinate::Col,
                            length: per_reg as u16,
                        });
                        let hoist = u32::from(fragment_read_group_hoist(
                            s, req.dtype, true, 2, &hooked, &held,
                        )) + 1;
                        (
                            fragment_read_scaled_e2m1(s, req.dtype, plan.tile_k, r.program, &held),
                            hoist,
                        )
                    })
            } else {
                (None, 1u32)
            };
            let hold_piece = per_piece * group_hoist;
            let prof = HookReadProfile::from_read_mode(
                hook_read,
                Some(raw_op),
                per_piece,
                hold_piece,
                scaled_e2m1.is_some(),
                [op_rows, plan.tile_k],
                held_cols,
                0.0,
                l2_miss_frac,
                Some(sm_ext),
            );
            let (load_int, load_fp, load_conv, load_ctrl) = if let Some(sc) = scaled_e2m1 {
                copier_ilp = 1.0;
                // `emit_read_fragment` (`grouped.rs:2527`, `staging.rs:1864-1915`, `epilogue.rs:1551`)
                // emits per-fragment-row setup (`mad.lo` + `add` + `mad.lo` + `Direct` `add`/`setp`/`selp`
                // + `selp`/`setp` = `8 / (2 * per_reg)`), per-held-group coord/bounds (`5 / hold_piece`),
                // and for its single plane (`staging.rs:1448`) one `shr.u32` (`1 / per_reg`) on the
                // integer pipe plus one `ld.shared.b32` (`1 / per_reg`) on issue via `control`.
                let (si, sf, sc_c) = scaled_e2m1_elem_work(sc, hold_piece, false);
                let frag_int = 8.0 / f64::from(2 * per_reg)
                    + 5.0 / f64::from(hold_piece)
                    + 1.0 / f64::from(per_reg);
                (si + frag_int, sf, sc_c, 1.0 / f64::from(per_reg))
            } else {
                copier_ilp = copier_ilp.min(f64::from(per_piece));
                match (stored, raw_op) {
                    (Some(Stored::Elements(dt)), _) | (None, RawOperand::Elements(dt)) => {
                        let (wi, wf, wc) = match dt {
                            MmaDType::F8E4M3 => emit_load_work(HookDtype::F8E4M3),
                            MmaDType::F8E5M2 => emit_load_work(HookDtype::F8E5M2),
                            MmaDType::Bf16 => emit_load_work(HookDtype::Bf16),
                            MmaDType::F16 => emit_load_work(HookDtype::F16),
                            _ => (0.0, 0.0, 0.0),
                        };
                        // Loop coords + `mad.lo.u32` + `selp.f32` (`emit_read_fragment` scalar path).
                        (wi + 7.0, wf, wc + narrow_conv, 0.0)
                    }
                    (Some(Stored::SignedI8), _) => {
                        // Sign-extending shift (`shl.b32` + `shr.s32`) + `cvt.rn.f32.s32`.
                        (9.0, 0.0, 1.0 + narrow_conv, 0.0)
                    }
                    (Some(Stored::Packed(packing)), _) => {
                        let planes = f64::from(packing.planes().count() as u32);
                        if fixed {
                            (5.0 / f64::from(per_reg) + 2.0 * planes + 1.0, 0.0, narrow_conv, 0.0)
                        } else {
                            (11.0 + 3.0 * planes, 0.0, narrow_conv, 0.0)
                        }
                    }
                    (None, RawOperand::Packed { .. }) => (14.0, 0.0, narrow_conv, 0.0),
                }
            };
            producer_work.integer_operations += (load_int + prof.int_ops) * decoded_elems;
            producer_work.operations += (load_fp + prof.fp_ops) * decoded_elems;
            producer_work.exponentials += prof.special_ops * decoded_elems;
            producer_work.conversions += (load_conv + prof.convs) * decoded_elems;
            producer_work.control += load_ctrl * decoded_elems;
            let sb = prof.side_bytes * raw_elems;
            extra_l2_bytes += sb;
            let raw_elem_bytes = f64::from(raw_op.row_bytes(plan.tile_k)?) / f64::from(plan.tile_k);
            producer_work.shared_bytes += decoded_elems * raw_elem_bytes;
            l1_stall_ops += prof.l1_stall_ops * decoded_elems;
            cold_l2_rounds += prof.cold_l2_rounds * decoded_elems;
            cap_l2_rounds += prof.cap_l2_rounds * decoded_elems;
        }
        producer_work.l2_bytes = extra_l2_bytes;
    } else if req.kind.is_tgmm() {
        let valid_a = f64::from(req.m) * f64::from(req.n) * (tiles_n as f64);
        let valid_b = f64::from(req.m) * f64::from(req.k) * (tiles(req.n, plan.tile_m) as f64);
        let hooked_elems = f64::from(u8::from(reads.a.is_some())) * valid_a
            + f64::from(u8::from(reads.b.is_some())) * valid_b;
        match TgmmLoads::planned(*req, *plan, reads) {
            TgmmLoads::Transposed => {
                let core_matrix = matches!(
                    family,
                    NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
                );
                copier_threads = match family {
                    // Blackwell `ring.rs` runs transpose staging on warps 6..7 (64 threads);
                    // Hopper uses its 128-thread producer warpgroup.
                    NvidiaIsaFamily::BlackwellTcgen05Tmem => 64,
                    NvidiaIsaFamily::HopperWgmmaTma => 128,
                    _ => 0,
                };
                // `emit_tgmm_transpose_stage` computes transpose indices and writes zero/value SMEM on every
                // padded slot (`staged / element`), while hooks execute only on in-bounds elements.
                let staged_elems = staged / element;
                producer_work.integer_operations = if core_matrix { 6.0 } else { 3.0 } * staged_elems;
                producer_work.shared_bytes = staged;
                for (raw, hook_read, valid, op_cols, sm_ext) in [
                    (reads.a, read_hooks.a, valid_a, plan.tile_m, a_sm_ext),
                    (reads.b, read_hooks.b, valid_b, plan.tile_n, b_sm_ext),
                ] {
                    if let Some(raw_op) = raw {
                        let prof = HookReadProfile::from_read_mode(
                            hook_read,
                            Some(raw_op),
                            1,
                            1,
                            false,
                            [plan.tile_k, op_cols],
                            None,
                            0.0,
                            l2_miss_frac,
                            Some(sm_ext),
                        );
                        producer_work.operations += prof.fp_ops * valid;
                        producer_work.exponentials += prof.special_ops * valid;
                        producer_work.integer_operations += prof.int_ops * valid;
                        producer_work.conversions += (2.0 + prof.convs) * valid;
                        extra_l2_bytes += prof.side_bytes * valid;
                        l1_stall_ops += prof.l1_stall_ops * valid;
                        cold_l2_rounds += prof.cold_l2_rounds * valid;
                        cap_l2_rounds += prof.cap_l2_rounds * valid;
                    }
                }
                producer_work.l2_bytes = staged + extra_l2_bytes;
                // Scalar per-element global loads and shared stores cross the L1/SMEM crossbar (zero TMA).
                moved = 0.5 * (staged + extra_l2_bytes);
            }
            TgmmLoads::MnMajor { a, b } if hooked_elems > 0.0 => {
                // On Blackwell (`ring.rs`), warp 6 (32 threads) copies operand A and warp 7 (32 threads)
                // copies operand B independently in parallel, so each hooked operand receives its own
                // 32-thread producer chain (even when the peer is gathered without a hook).
                // On Hopper, the 128-thread producer warpgroup assigns 64 threads when one operand uses TMA
                // and 128 threads when both are copied.
                let bw_per_operand = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
                copier_threads = match family {
                    NvidiaIsaFamily::BlackwellTcgen05Tmem => 0,
                    NvidiaIsaFamily::HopperWgmmaTma => if a.tma || b.tma { 64 } else { 128 },
                    _ => 0,
                };
                let mut copied_op_bytes = 0.0;
                for (raw, hook_read, valid, width, lying_bytes, op_cols, sm_ext) in [
                    (reads.a, read_hooks.a, valid_a, req.n, a_lying, plan.tile_m, a_sm_ext),
                    (reads.b, read_hooks.b, valid_b, req.k, b_lying, plan.tile_n, b_sm_ext),
                ] {
                    if let Some(raw_op) = raw {
                        let (vec_frac, per_piece) = if let RawOperand::Elements(stored_dt) = raw_op
                            && tgmm_mn_copy_vectorizes(req.dtype, raw_op)
                            && width > 0
                        {
                            let elem_b = stored_dt.element_bits() / 8;
                            let per_piece = 16 / elem_b;
                            let row_bytes = width.saturating_mul(elem_b);
                            let align_gcd = row_bytes.isolate_lowest_one().clamp(1, 16);
                            let period = 16 / align_gcd;
                            let row_frac = if matches!(req.gather_mode, crate::codegen::gemm::plan::GemmGatherMode::None)
                                && req.m > 0
                            {
                                f64::from(req.m.div_ceil(period)) / f64::from(req.m)
                            } else {
                                f64::from(align_gcd) / 16.0
                            };
                            let col_frac = f64::from((width / per_piece) * per_piece) / f64::from(width);
                            (row_frac * col_frac, per_piece)
                        } else {
                            (0.0, per_piece_prod)
                        };
                        let vec_elems = valid * vec_frac;
                        let scalar_elems = valid - vec_elems;
                        // MN-major copies skip empty pieces at the physical row boundary.
                        let prof = HookReadProfile::from_read_mode(
                            hook_read,
                            Some(raw_op),
                            per_piece,
                            per_piece,
                            false,
                            [plan.tile_k, op_cols],
                            Some(width),
                            vec_frac,
                            l2_miss_frac,
                            Some(sm_ext),
                        );
                        let (widen_int, unpack_conv) = match raw_op {
                            RawOperand::Elements(MmaDType::Bf16) => (1.0, 0.0),
                            RawOperand::Elements(MmaDType::Tf32) => (0.0, 0.0),
                            _ => (0.0, 1.0),
                        };
                        let op_int = (widen_int + prof.int_ops) * vec_elems + (2.5 + prof.int_ops) * scalar_elems;
                        let op_fp = prof.fp_ops * valid;
                        let op_sp = prof.special_ops * valid;
                        let op_cv = (unpack_conv + narrow_conv + prof.convs) * vec_elems
                            + (2.0 + prof.convs) * scalar_elems;
                        let op_sb = prof.side_bytes * valid;
                        let op_l1 = prof.l1_stall_ops * valid;
                        let op_cold_l2 = prof.cold_l2_rounds * valid;
                        let op_cap_l2 = prof.cap_l2_rounds * valid;
                        producer_work.integer_operations += op_int;
                        producer_work.operations += op_fp;
                        producer_work.exponentials += op_sp;
                        producer_work.conversions += op_cv;
                        extra_l2_bytes += op_sb;
                        copied_op_bytes += lying_bytes;
                        if bw_per_operand {
                            let op_work = Work {
                                integer_operations: op_int,
                                operations: op_fp,
                                exponentials: op_sp,
                                conversions: op_cv,
                                shared_bytes: lying_bytes,
                                l2_bytes: lying_bytes + op_sb,
                                ..Work::default()
                            };
                            if let Some(ch) = staged_producer_chain(
                                facts,
                                programs,
                                resident,
                                &op_work,
                                StagedProducerParams {
                                    cta_threads: plan.threads_per_block,
                                    copier_threads: 32,
                                    copier_ilp: f64::from(per_piece),
                                    l1_stall_ops: op_l1,
                                    cold_l2_rounds: op_cold_l2,
                                    cap_l2_rounds: op_cap_l2,
                                    inline_consumer: false,
                                },
                            ) {
                                extra_prod_chains.push(ch);
                            }
                        } else {
                            l1_stall_ops += op_l1;
                            cold_l2_rounds += op_cold_l2;
                            cap_l2_rounds += op_cap_l2;
                        }
                    }
                }
                producer_work.shared_bytes = copied_op_bytes;
                producer_work.l2_bytes = copied_op_bytes + extra_l2_bytes;
                // Direct `ld.global` operand + hook-side loads cross the unified L1/SMEM
                // crossbar (unlike L1-bypassing TMA), adding one L1 transfer alongside
                // `staged` (`staged + 2 * moved`).
                moved = 0.5 * (copied_op_bytes + extra_l2_bytes);
            }
            _ => {}
        }
    }
    // Non-split Blackwell epilogue SMEM/LSU transfers (split-K reductions are accounted once per
    // issued split in `product_price` using the exact same `blackwell_drain_kind`).
    let reduced = plan.splits > 1 && (req.kind.is_dense() || req.kind.is_tgmm());
    if !reduced
        && let Some(bw_drain) = blackwell_drain_kind(req, plan, family, drain)
    {
        let out_tile_n = if !req.kind.is_tgmm() && req.epilogue.is_gated_packed() {
            plan.tile_n / 2
        } else {
            plan.tile_n
        };
        let ep_elems = (tiles_m * tiles_n) as f64 * f64::from(plan.tile_m) * f64::from(out_tile_n);
        let ep_bytes = ep_elems * f64::from(req.output_dtype.element_bytes());
        match bw_drain {
            BlackwellDrainKind::TmaStore(_) => {
                extra_l1_bytes += ep_bytes;
            }
            BlackwellDrainKind::SmemCoalesced { stage_elem_bytes, vec_bytes, .. } => {
                let staged_bytes = ep_elems * f64::from(stage_elem_bytes);
                extra_l1_bytes += 2.0 * staged_bytes;
                let vecs = ep_bytes / f64::from(vec_bytes);
                tensor.integer_operations += 6.0 * vecs;
                tensor.control += vecs;
            }
            BlackwellDrainKind::WasATranspose { vec_bytes, full_n_cols, partial_n_cols } => {
                // TMEM -> SMEM writes every padded tile row (`area * ep_eb`), while SMEM -> global
                // predicates reads on valid rows (`req.m * req.n * ep_eb`, both halves when gated).
                let ep_eb = if crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan)
                {
                    f64::from(crate::codegen::gemm::plan::block_scaled_was_a_ep_elem_bytes(
                        *req,
                        drain.elem_ops,
                    ))
                } else {
                    4.0
                };
                let write_bytes = area as f64 * ep_eb;
                let read_bytes = f64::from(req.m) * f64::from(req.n) * ep_eb;
                extra_l1_bytes += write_bytes + read_bytes;
                let elem_bytes = f64::from(req.output_dtype.element_bytes().max(1));
                let store_ops = f64::from(req.m)
                    * (f64::from(full_n_cols) * elem_bytes / f64::from(vec_bytes)
                        + f64::from(partial_n_cols));
                tensor.integer_operations += 6.0 * store_ops;
                tensor.control += store_ops;
            }
            BlackwellDrainKind::DirectVector(vb) => {
                let vecs = ep_bytes / f64::from(vb);
                tensor.integer_operations += 6.0 * vecs;
                tensor.control += vecs;
            }
            BlackwellDrainKind::DirectScalar => {
                tensor.integer_operations += 6.0 * ep_elems;
                tensor.control += ep_elems;
            }
        }
    }
    let mut aux_scale_secs = 0.0;
    if let Some(acct) = bs_acct.filter(|acct| !acct.tma_direct) {
        let aux_w = acct.aux_work();
        extra_l1_bytes += acct.aux_smem_bytes;
        producer_work.integer_operations += acct.aux_int_ops;
        producer_work.control += acct.aux_ctrl_ops;
        if let Some(ch) = staged_producer_chain(
            facts,
            programs,
            resident,
            &aux_w,
            StagedProducerParams::plain(plan.threads_per_block, 64, 4.0),
        ) {
            aux_scale_secs = ch.seconds;
        }
    }
    let store_priced = priced_target(facts)
        .ok()
        .is_some_and(|t| t.spec().store_latency().is_some());
    let decode = staged_producer_chain(
        facts,
        programs,
        resident,
        &producer_work,
        StagedProducerParams {
            cta_threads: plan.threads_per_block,
            copier_threads,
            copier_ilp,
            l1_stall_ops,
            cold_l2_rounds,
            cap_l2_rounds,
            inline_consumer: inline_consumer_decode,
        },
    )
    .map(|ch| (ch.seconds, inline_consumer_decode));
    let wave_clusters = gemm_wave_clusters(plan, facts, resident);
    let mut chains = gemm_chains_with_decode(
        req,
        plan,
        family,
        reads,
        drain,
        store_priced,
        decode,
        aux_scale_secs,
        Some(wave_clusters),
        residual_slices,
    )?;
    // When settle warps stall the producer, the final consumer step
    // starts only after the last packed operand has been converted.
    if matches!(decode, Some((_, false))) && plan.stages > 1
        && [reads.a, reads.b].into_iter().any(|raw| matches!(raw, Some(RawOperand::Packed { .. })))
        && let Ok(target) = priced_target(facts)
        && let Some((fixed, per_column)) = target.spec().product_latency()
    {
        let steps = f64::from(gemm_cta_k_steps(req, plan));
        let tiles = gemm_tiles(req, plan)?.div_ceil(wave_clusters.max(1));
        let drain = chains.iter()
            .map(|c| c.products * fixed + c.columns * per_column)
            .fold(0.0, f64::max) / (steps * tiles as f64);
        for ch in &mut chains {
            if ch.products == 0.0 && ch.seconds > 0.0 {
                ch.exposed += drain;
            }
        }
    }
    if matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
        && crate::codegen::gemm::plan::hopper_mcast_2x1(plan)
        && (!plan.uses_tma || !plan.b_uses_tma)
        && let Ok(t) = priced_target(facts)
        && let Some(pf) = pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for)
        && let (Some(cluster_cyc), Some(clock_hz)) = (
            pf.sync_cluster_mbarrier_latency.filter(|&c| c > 0),
            t.spec().loaded_clock_hz().filter(|&c| c > 0.0),
        )
    {
        // `WsRing::settle_staged` with 2x1 multicast (`WsRing::acquiring_cluster`) blocks on
        // cluster-scoped empty barriers each K-step; upgrade the already-counted `mcast_barriers`
        // from CTA barrier latency to the measured cluster mbarrier latency (`sync.clusterMbarrierLatency`).
        let cta_bar = t.spec().barrier_seconds().unwrap_or(0.0);
        let extra = (f64::from(cluster_cyc) / clock_hz - cta_bar).max(0.0)
            * f64::from(gemm_cta_k_steps(req, plan));
        for chain in &mut chains {
            if chain.products == 0.0 && chain.fences > 0.0 {
                chain.exposed += extra;
            }
        }
    }
    if !plan.uses_tma
        && !req.scale_mode.is_weight_only()
        && matches!(family, NvidiaIsaFamily::AmpereAdaMmaSync)
        && plan.stages < 3
        && let cta_steps = gemm_cta_k_steps(req, plan)
        && cta_steps > plan.stages
        && let Ok(t) = priced_target(facts)
        && t.spec().copy_latency().is_none()
        && let Some(pf) = pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for)
        && let (Some(l2_cyc), Some(clock_hz)) =
            (pf.l2_near_hit_latency, t.spec().loaded_clock_hz().filter(|&c| c > 0.0))
    {
        // A 2-stage non-TMA Ampere `cp.async` ring issues `wait_group 0`, exposing full L2 copy
        // latency serially on each K-step whenever `copy_latency` is not separately calibrated.
        let exposed = f64::from(cta_steps) * f64::from(l2_cyc) / clock_hz;
        for chain in &mut chains {
            chain.exposed += exposed;
        }
    }
    if matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
        && crate::codegen::gemm::plan::hopper_mcast_2x1(plan)
        && plan.uses_tma
        && plan.b_uses_tma
        && let Ok(t) = priced_target(facts)
        && let Some(pf) = pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for)
        && let (Some(cluster_cyc), Some(clock_hz)) = (
            pf.sync_cluster_mbarrier_latency.filter(|&c| c > 0),
            t.spec().loaded_clock_hz().filter(|&c| c > 0.0),
        )
    {
        // Pure-TMA Hopper 2x1 cluster multicast still pays one cluster barrier sync at startup/drain.
        let cta_bar = t.spec().barrier_seconds().unwrap_or(0.0);
        let extra = (f64::from(cluster_cyc) / clock_hz - cta_bar).max(0.0);
        if let Some(consumer) = chains.iter_mut().find(|ch| ch.products > 0.0) {
            consumer.exposed += extra;
        }
    }
    if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && plan.blackwell_a_mcast_peers() > 1
        && let Ok(t) = priced_target(facts)
        && let Some(pf) = pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for)
        && let (Some(cluster_cyc), Some(clock_hz)) = (
            pf.sync_cluster_mbarrier_latency.filter(|&c| c > 0),
            t.spec().loaded_clock_hz().filter(|&c| c > 0.0),
        )
    {
        // 4-CTA (`2x2`) Blackwell A-multicast pays cross-pair cluster mbarrier setup/drain sync
        // latency across both CTA pairs (`sync.clusterMbarrierLatency`).
        let cta_bar = t.spec().barrier_seconds().unwrap_or(0.0);
        let extra = 2.0 * (f64::from(cluster_cyc) / clock_hz - cta_bar).max(0.0);
        if let Some(consumer) = chains.iter_mut().find(|ch| ch.products > 0.0) {
            consumer.exposed += extra;
        }
    }
    chains.extend(extra_prod_chains);
    if let Some(ring_svc) = tma_ring_service_slices(
        req,
        plan,
        facts,
        reads,
        (b_kn, drain, residual_slices),
        [programs, resident],
    ) {
        chains.push(Chain { seconds: ring_svc.seconds, ..Chain::default() });
    }
    Some(Work {
        device_bytes: operands + result + aggregate_side_bytes as f64,
        l2_bytes: a_lying + b_lying + result + extra_l2_bytes,
        // Concrete tiled GEMM launches physically fetch every CTA's tiles across L2 (multicast
        // reuse is already divided out of `a_lying`/`b_lying`), so keep `compulsory_l2_bytes`
        // unset (`0.0` -> `compulsory_l2() == l2_bytes`) uniformly for both `quote` and `rank_key`.
        compulsory_l2_bytes: 0.0,
        // `mem.l1BytesPerCycle` (128 B/clk/SM) is the unidirectional LSU SMEM port rate
        // that the shipped GBDT and `staged` counts were calibrated against; raw-slot
        // settle (`moved`) pays two extra LSU transfers (`ld` + `st`), and direct
        // `ld.global` MN-major staging adds one L1 crossbar crossing (`0.5 * load`).
        shared_bytes: staged + 2.0 * moved + extra_l1_bytes,
        integer_operations: tensor.integer_operations + producer_work.integer_operations,
        operations: tensor.operations + producer_work.operations,
        exponentials: tensor.exponentials + producer_work.exponentials,
        conversions: tensor.conversions + producer_work.conversions,
        control: tensor.control + producer_work.control,
        kernels: 1.0,
        chains,
        ..tensor
    })
}

/// Whether a Blackwell 2-CTA `Dense`/`GroupedGmm`/`GroupedTgmm` launch relays each K-step through
/// peer `pfull_bars` (`L_MMA_PEER` -> `mapa.shared::cluster` -> leader `mbarrier.try_wait.cluster`).
fn blackwell_relays_2cta_peer(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    reads: GemmReads,
) -> bool {
    plan.uses_cta_group_2
        && match req.kind {
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm => {
                !crate::codegen::gemm::plan::blackwell_direct_2cta_tma(*req, *plan)
            }
            GemmKernelKind::GroupedTgmm => {
                !crate::codegen::gemm::ring::blackwell_tgmm_direct_2cta_tma(
                    *req,
                    *plan,
                    TgmmLoads::planned(*req, *plan, reads),
                )
            }
            _ => false,
        }
}

/// Actual per-operand TMA issue flags matching `ring.rs` (`GatheredRows` uses `TMA gather4` when
/// `blackwell_gmm_a_gather4` holds, otherwise stages A via the copier) and `TgmmLoads::planned`.
fn blackwell_actual_tma(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    reads: GemmReads,
) -> (bool, bool) {
    match req.kind {
        GemmKernelKind::GroupedTgmm => match TgmmLoads::planned(*req, *plan, reads) {
            TgmmLoads::KMajor => (true, true),
            TgmmLoads::MnMajor { a, b } => (a.tma, b.tma),
            TgmmLoads::Transposed => (false, false),
        },
        GemmKernelKind::GroupedGmm
            if matches!(req.gather_mode, crate::codegen::gemm::plan::GemmGatherMode::GatheredRows) =>
        {
            (crate::codegen::gemm::plan::blackwell_gmm_a_gather4(*req, *plan), plan.b_uses_tma)
        }
        _ => (plan.uses_tma, plan.b_uses_tma),
    }
}

#[derive(Debug, Clone, Copy)]
struct TmaRingService {
    seconds: f64,
    #[cfg(test)]
    load_busy_s: f64,
    #[cfg(test)]
    load_done_s: f64,
    #[cfg(test)]
    tma_bytes: u64,
    #[cfg(test)]
    raw_l2_bytes: u64,
    ring_starved: bool,
}

/// Steady-state TMA ring service lower bound (`Pipeline.lean`: `max(load_busy, mma_busy,
/// (load_done + mma_done) / stages)` per K-step plus exposed tile-end sync drain) for a Blackwell
/// `tcgen05` TMA pipeline, derived from `facts.ring` (`nvgpu-lean` L2/TMA/tensor capacities) and
/// separate L2 boost vs SM loaded clock domains. Uses `blackwell_actual_tma` so `GatheredRows` A
/// and non-TMA operands charge raw L2 bytes without TMA issue throttling, applies the per-SM TMA
/// cap divided by `ctas_per_sm` across all occupancy tiers, separates NVFP4 K96 full triples from
/// K64 remainder steps per split, and amortizes tile-end drain across double-buffered persistent
/// TMEM turns (`plan.tmem_turns > 1`).
#[cfg(test)]
fn tma_ring_service(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
    b_kn: bool,
    programs: i64,
    resident: i64,
) -> Option<TmaRingService> {
    tma_ring_service_slices(req, plan, facts, reads, (b_kn, DrainMode::default(), 1), [programs, resident])
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn tma_ring_service_tiled(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
    b_kn: bool,
    b_tiled_scales: bool,
    programs: i64,
    resident: i64,
) -> Option<TmaRingService> {
    tma_ring_service_slices(
        req,
        plan,
        facts,
        reads,
        (b_kn, DrainMode::default().with_tiled_scales(false, b_tiled_scales), 1),
        [programs, resident],
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn tma_ring_service_mode(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
    b_kn: bool,
    drain: DrainMode,
    programs: i64,
    resident: i64,
) -> Option<TmaRingService> {
    tma_ring_service_slices(req, plan, facts, reads, (b_kn, drain, 1), [programs, resident])
}

fn tma_ring_service_slices(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
    (b_kn, drain, residual_slices): (bool, DrainMode, u8),
    [programs, resident]: [i64; 2],
) -> Option<TmaRingService> {
    let slice_ops_u64 = u64::from(residual_slices.max(1));
    let slice_mma_u64: u64 = if residual_slices == 2 { 3 } else { 1 };
    let exec_family = plan.exec_family();
    if !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !matches!(
            req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
        )
        || req.scale_mode.is_weight_only()
    {
        return None;
    }
    let (a_tma, b_tma) = blackwell_actual_tma(req, plan, reads);
    if !(a_tma || b_tma) {
        return None;
    }
    let ring = facts.ring?;
    let target = priced_target(facts).ok()?;
    let pinned = pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for);
    let boost_clock_hz = pinned
        .and_then(|p| p.clock_mhz)
        .filter(|&m| m > 0.0)
        .map(|m| m * 1e6)
        .or_else(|| target.spec().clock_hz.filter(|&c| c > 0.0))?;
    let loaded_clock_hz = target
        .spec()
        .loaded_clock_hz()
        .filter(|&c| c > 0.0)
        .unwrap_or(boost_clock_hz);
    let sms = facts.multiprocessors.max(1);
    let wave_ctas = gemm_wave_ctas(plan, facts, resident);
    let active_ctas = programs.clamp(1, wave_ctas) as u64;
    let ctas_per_sm = active_ctas.div_ceil(u64::from(sms)).max(1);
    let l2_total_per_kcycle = pinned
        .and_then(|p| p.l2_resource)
        .and_then(|(inst, units, cyc)| {
            (u128::from(inst) * u128::from(units) * 1000).checked_div(u128::from(cyc))
        })
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or_else(|| u64::from(ring.copy_bytes_per_kcycle) * u64::from(sms));
    let l2_per_cta_kcycle = (l2_total_per_kcycle / active_ctas).max(1);
    let tma_per_cta_kcycle = pinned.and_then(|p| match (p.tma_issue_bytes_per_sec, p.clock_mhz) {
        (Some(bps), Some(mhz)) if bps > 0.0 && mhz > 0.0 => {
            let per_sm = (bps / (mhz * 1e3)).floor() as u64;
            (per_sm > 0).then_some((per_sm / ctas_per_sm).max(1))
        }
        _ => None,
    });

    let k_steps = gemm_cta_k_steps(req, plan);
    if k_steps == 0 {
        return None;
    }
    let cta_div = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let local_a_rows = if residual_slices == 2 {
        (plan.tile_m / cta_div) / plan.blackwell_a_mcast_peers()
    } else {
        crate::codegen::gemm::persistent::dense_a_box_rows(req, plan) / plan.blackwell_a_mcast_peers()
    };
    let local_b_rows = plan.tile_n / cta_div;
    let k_steps_u64 = u64::from(k_steps);
    // Average valid code/scale bytes per step across the longest per-CTA walk (`k_steps`), so
    // split-K's longest split bills its actual full steps rather than diluting against a shorter
    // final split, while preserving full `placed_row` for TMA SMEM writes and exact whole-group
    // `RawOperand::row_bytes` rounding on any partial final step.
    let (walk_full_steps, walk_tail_k) = if req.kind.is_tgmm() {
        (k_steps_u64, 0u32)
    } else {
        let walk_k = u64::from(req.k).min(k_steps_u64.saturating_mul(u64::from(plan.tile_k)));
        (walk_k / u64::from(plan.tile_k), (walk_k % u64::from(plan.tile_k)) as u32)
    };
    let placed_row = u64::from(req.dtype.checked_tile_bytes(plan.tile_k)?);
    let placed_tail = if walk_tail_k > 0 {
        u64::from(req.dtype.checked_tile_bytes(walk_tail_k)?)
    } else {
        0
    };
    let valid_placed_row = walk_full_steps
        .saturating_mul(placed_row)
        .saturating_add(placed_tail)
        .div_ceil(k_steps_u64);
    let raw_row_per_step = |raw: Option<RawOperand>, fallback: u64| -> Option<u64> {
        match raw {
            Some(r) => {
                let full_b = u64::from(r.row_bytes(plan.tile_k)?);
                let tail_b = if walk_tail_k > 0 {
                    u64::from(r.row_bytes(walk_tail_k)?)
                } else {
                    0
                };
                Some(
                    walk_full_steps
                        .saturating_mul(full_b)
                        .saturating_add(tail_b)
                        .div_ceil(k_steps_u64),
                )
            }
            None => Some(fallback),
        }
    };
    let b_raw_row = raw_row_per_step(reads.b, valid_placed_row)?;
    let is_wasa = crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan);
    let wasa_acct = is_wasa.then(|| was_a_scale_accounting(req, plan, 1, 1, drain.b_tiled_scales));
    let bs_acct = (req.scale_mode.is_block_scaled() && !is_wasa).then(|| {
        block_scale_staging_accounting(
            req,
            plan,
            reads,
            1,
            1,
            drain,
            residual_slices,
            Some((remaining_sm_l1_bytes(facts, plan, resident), resident)),
        )
    });
    let valid_a_rows = if is_wasa {
        let active_g = req.groups.min(req.m).max(1);
        u64::from(plan.tile_m)
            .min(u64::from(req.m.div_ceil(active_g)))
            .div_ceil(u64::from(cta_div))
    } else {
        u64::from(local_a_rows)
    };
    let valid_b_rows = if matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm) {
        u64::from(local_b_rows).min(u64::from(req.n))
    } else {
        u64::from(local_b_rows)
    };
    let mut tma_bytes = 0u64;
    let mut raw_l2_bytes = 0u64;
    for (uses_tma, rows, l2_rows, raw_b) in [
        (a_tma, u64::from(local_a_rows), valid_a_rows, raw_row_per_step(reads.a, valid_placed_row)?),
        (b_tma, u64::from(local_b_rows), valid_b_rows, b_raw_row),
    ] {
        // Hardware TMA zeroes OOB rows/cols into SMEM without reading them from L2; keep full
        // SMEM destination bytes in `tma_bytes` separate from valid global/L2 reads.
        let l2_bytes = if uses_tma { l2_rows * valid_placed_row } else { l2_rows * raw_b };
        raw_l2_bytes = raw_l2_bytes.saturating_add(l2_bytes);
        if uses_tma {
            tma_bytes = tma_bytes.saturating_add(rows * placed_row);
        }
    }
    tma_bytes = tma_bytes.saturating_mul(slice_ops_u64);
    raw_l2_bytes = raw_l2_bytes.saturating_mul(slice_ops_u64);
    // Charge actual scale-plane L2 & 1D bulk TMA bytes per CTA per K-step from the shared
    // `was_a_scale_accounting` / `block_scale_staging_accounting` models (which already include
    // `residual_slices` when `bs_acct` is active).
    let scale_l2_bytes = if let Some(acct) = wasa_acct {
        tma_bytes = tma_bytes.saturating_add(acct.tma_w_sf_bytes_per_step.saturating_mul(slice_ops_u64));
        acct.ring_scale_l2_bytes_per_step.saturating_mul(slice_ops_u64)
    } else if let Some(acct) = bs_acct {
        tma_bytes = tma_bytes.saturating_add(acct.tma_sf_bytes_per_step);
        acct.ring_sf_l2_bytes_per_step
    } else {
        0
    };
    raw_l2_bytes = raw_l2_bytes.saturating_add(scale_l2_bytes);
    if raw_l2_bytes == 0 {
        return None;
    }

    let l2_busy = crate::codegen::legalize::div_ceil_u64(
        raw_l2_bytes.saturating_mul(1000),
        l2_per_cta_kcycle,
    );
    let tma_busy = match tma_per_cta_kcycle {
        Some(rate) if tma_bytes > 0 => {
            crate::codegen::legalize::div_ceil_u64(tma_bytes.saturating_mul(1000), rate)
        }
        _ => 0,
    };
    let load_busy_cycles = l2_busy.max(tma_busy);
    let load_done_cycles = load_busy_cycles.saturating_add(u64::from(ring.copy_latency_cycles));
    let mut load_busy_s = (load_busy_cycles as f64) / boost_clock_hz;
    let mut load_done_s = (load_done_cycles as f64) / boost_clock_hz;
    let gather4_insts: u64 = match req.kind {
        GemmKernelKind::GroupedGmm if crate::codegen::gemm::plan::blackwell_gmm_a_gather4(*req, *plan) => {
            let row_b = u64::from(req.dtype.checked_tile_bytes(plan.tile_k)?);
            let atom_b = u64::from(crate::codegen::tma::tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k).max(1));
            let atoms = row_b.div_ceil(atom_b).max(1);
            u64::from(local_a_rows / 4) * atoms
        }
        GemmKernelKind::GroupedTgmm => match TgmmLoads::planned(*req, *plan, reads) {
            TgmmLoads::MnMajor { a, b } => {
                let mut n = 0u64;
                for (rows, cols) in [(a, plan.tile_m / cta_div), (b, plan.tile_n / cta_div)] {
                    if rows.gather4 {
                        let col_b = u64::from(req.dtype.checked_tile_bytes(cols)?);
                        let atom_b = u64::from(crate::codegen::tma::tma_atom_bytes(req.dtype, rows.swizzle, cols).max(1));
                        n += u64::from(plan.tile_k / 4) * col_b.div_ceil(atom_b).max(1);
                    }
                }
                n
            }
            _ => 0,
        },
        _ => 0,
    };
    // Bytes issued via `gather4` (priced by `gather_latency` below rather than linear bulk TMA).
    let g4_bytes = match req.kind {
        GemmKernelKind::GroupedGmm if gather4_insts > 0 => {
            u64::from(local_a_rows).saturating_mul(placed_row).saturating_mul(slice_ops_u64)
        }
        GemmKernelKind::GroupedTgmm if gather4_insts > 0 => match TgmmLoads::planned(*req, *plan, reads) {
            TgmmLoads::MnMajor { a, b } => {
                let a_b = if a.gather4 { u64::from(local_a_rows).saturating_mul(placed_row) } else { 0 };
                let b_b = if b.gather4 { u64::from(local_b_rows).saturating_mul(placed_row) } else { 0 };
                a_b.saturating_add(b_b).saturating_mul(slice_ops_u64)
            }
            _ => 0,
        },
        _ => 0,
    };
    let bulk_tma_bytes = tma_bytes.saturating_sub(g4_bytes);
    let bulk_tma_busy_s = match tma_per_cta_kcycle {
        Some(rate) if bulk_tma_bytes > 0 => {
            (crate::codegen::legalize::div_ceil_u64(bulk_tma_bytes.saturating_mul(1000), rate) as f64)
                / boost_clock_hz
        }
        _ => 0.0,
    };
    if gather4_insts > 0
        && let Some((g4_fixed, g4_per_inst)) = target.spec().gather_latency()
    {
        // Documented B200 gather4 HBM-vs-L2 scaling (`catalog.rs`: 7.21 ns HBM-resident vs 4.82 ns
        // L2-resident): when streaming B + C or the whole operand footprint exceeds L2 capacity,
        // the gathered table spills out of L2 into HBM. Serialize `gather4` with bulk TMA on the
        // SM's single TMA engine (`bulk_tma_busy_s + g4_busy`) rather than assuming two TMA units.
        let hbm_scale = if let Some(l2_cap) = target.spec().l2_bytes.filter(|&b| b > 0) {
            let l2_f = l2_cap as f64;
            let in_eb = f64::from(req.dtype.element_bits()) / 8.0;
            let out_eb = f64::from(req.output_dtype.element_bytes());
            let (non_gathered, total_bytes) = match req.kind {
                GemmKernelKind::GroupedTgmm => {
                    let a_tot = f64::from(req.m) * f64::from(req.n) * in_eb;
                    let b_tot = f64::from(req.m) * f64::from(req.k) * in_eb;
                    let c_tot =
                        f64::from(req.groups.max(1)) * f64::from(req.n) * f64::from(req.k) * out_eb;
                    (c_tot, a_tot + b_tot + c_tot)
                }
                _ => {
                    let a_tot = f64::from(req.m) * f64::from(req.k) * in_eb;
                    let b_tot =
                        f64::from(req.groups.max(1)) * f64::from(req.n) * f64::from(req.k) * in_eb;
                    let c_tot = f64::from(req.m) * f64::from(req.n) * out_eb;
                    (b_tot + c_tot, a_tot + b_tot + c_tot)
                }
            };
            let ratio = 7.21 / 4.82;
            if non_gathered > l2_f {
                ratio
            } else if total_bytes > l2_f {
                1.0 + (ratio - 1.0) * (1.0 - l2_f / total_bytes)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let g4_busy = (gather4_insts as f64) * (g4_per_inst * hbm_scale) * (ctas_per_sm as f64);
        let tma_pipe_s = bulk_tma_busy_s + g4_busy;
        let l2_busy_s = (l2_busy as f64) / boost_clock_hz;
        load_busy_s = l2_busy_s.max(tma_pipe_s);
        load_done_s = load_done_s.max(g4_fixed + tma_pipe_s);
    }
    if let Some(relay_cyc) = pinned.and_then(|p| p.sync_cluster_mbarrier_latency) {
        let relay_s = f64::from(relay_cyc) / boost_clock_hz;
        if blackwell_relays_2cta_peer(req, plan, reads) {
            // Peer CTA waits for full stage completion (TMA or gather4) before signaling leader `pfull_bars`.
            load_done_s += relay_s;
        } else if blackwell_tgmm_has_partial_tail(req, plan, reads) {
            // Only the single terminal partial tail stage out of `k_steps` relays via `pfull_bars`.
            load_done_s += relay_s / f64::from(gemm_cta_k_steps(req, plan).max(1));
        }
    }

    let local_m = u64::from(plan.tile_m / cta_div);
    let base_macs = local_m * u64::from(plan.tile_n) * u64::from(plan.tile_k) * slice_mma_u64;
    let bits = u64::from(req.dtype.element_bits());
    let eff_macs_16 = (u64::from(ring.macs_per_cycle_16) / ctas_per_sm).max(1);
    let per_cycle_slots = eff_macs_16 * 16;
    let k_unit = req.dtype.tcgen05_k();
    let k_insts = u64::from((plan.tile_k / k_unit).max(1)) * slice_mma_u64;
    let min_inst_cyc = u64::from(
        pinned.and_then(|p| p.tensor_tcgen05_min_cycles).unwrap_or(0),
    );
    let drain_s = target.spec().product_latency().map_or(0.0, |(fixed, _)| fixed);

    let wraps = cta_ring_steps(req, plan, k_steps) > u64::from(plan.stages);
    let step_timing = |macs: u64, inst_num: u64, inst_den: u64| -> (f64, bool) {
        let mac_cyc =
            crate::codegen::legalize::div_ceil_u64(macs.saturating_mul(bits), per_cycle_slots);
        let min_cyc = min_inst_cyc
            .saturating_mul(ctas_per_sm)
            .saturating_mul(inst_num)
            .div_ceil(inst_den.max(1));
        let mma_busy_s = (mac_cyc.max(min_cyc) as f64) / loaded_clock_hz;
        let busy_s = load_busy_s.max(mma_busy_s);
        let ring_fill_s = (load_done_s + mma_busy_s + drain_s) / f64::from(plan.stages.max(1));
        let step_s = if wraps { busy_s.max(ring_fill_s) } else { busy_s };
        (step_s, wraps && ring_fill_s > busy_s)
    };

    let is_k96 = matches!(req.dtype, MmaDType::NvFp4 | MmaDType::MxFp4)
        && !crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan)
        && crate::codegen::gemm::ring::k96_triples(facts.target_sm, *req, *plan, b_kn);
    let triple_steps = if is_k96 { (k_steps / 3) * 3 } else { 0 };
    let rem_steps = k_steps - triple_steps;
    let (k64_s, k64_starved) = step_timing(base_macs, k_insts, 1);
    let (k96_s, k96_starved) = if triple_steps > 0 {
        step_timing(base_macs.saturating_mul(2).div_ceil(3), k_insts.saturating_mul(2), 3)
    } else {
        (0.0, false)
    };
    let loop_s = f64::from(triple_steps) * k96_s + f64::from(rem_steps) * k64_s;
    let total_tiles = gemm_tiles(req, plan)?;
    let active_clusters = (plan.active_ctas / plan.cluster_ctas.max(1)).max(1);
    let tiles_per_cta = total_tiles.div_ceil(u64::from(active_clusters)).max(1) as f64;
    let drain_share = if plan.tmem_turns > 1 { 1.0 / tiles_per_cta } else { 1.0 };
    // Epilogue fences, copies and barriers belong to gemm_chains_with_decode.
    // This ring is responsible for load and tensor service only.
    let ring_starved = (triple_steps > 0 && k96_starved) || (rem_steps > 0 && k64_starved);
    Some(TmaRingService {
        seconds: loop_s + drain_share * drain_s,
        #[cfg(test)]
        load_busy_s,
        #[cfg(test)]
        load_done_s,
        #[cfg(test)]
        tma_bytes,
        #[cfg(test)]
        raw_l2_bytes,
        ring_starved,
    })
}
/// Register footprint of a software-staged product, counting accumulator
/// fragments on consumers separately from the producer warps.
pub fn staged_product_registers(plan: &GemmLaunchPlan, hooked: bool) -> u32 {
    let consumers = (plan.warpgroups.max(1) * 128).min(plan.threads_per_block);
    let base = if hooked { 96 } else { 60 };
    let per_consumer = (plan.tile_m * plan.tile_n / consumers + base).min(255);
    consumers * per_consumer + (plan.threads_per_block - consumers) * 48
}

fn gemm_resident_ctas(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
) -> i64 {
    let by_threads = facts.resident_threads / plan.threads_per_block.max(1);
    let cta_smem = u64::from(plan.smem_bytes) + u64::from(facts.reserved_smem_per_cta);
    let by_memory = u64::from(facts.smem_per_sm)
        .checked_div(cta_smem)
        .map_or(u32::MAX, |v| v.min(u64::from(u32::MAX)) as u32);
    let (by_regs, by_tmem) = match facts.family {
        _ if req.scale_mode.is_weight_only() => (
            weight_only_cta_occupancy(*facts, plan.smem_bytes, plan.threads_per_block),
            u32::MAX,
        ),
        _ if crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan) => (
            crate::codegen::gemm::plan::block_scaled_was_a_occupancy(
                *facts,
                plan.smem_bytes,
                plan.tmem_columns,
            ),
            u32::MAX,
        ),
        NvidiaIsaFamily::HopperWgmmaTma => {
            let (prod_regs, cons_regs) =
                crate::codegen::gemm::persistent::hopper_gemm_setmaxnreg_budgets(
                    plan.warpgroups,
                    reads.a.is_some() || reads.b.is_some(),
                    req.scale_mode == GemmScaleMode::StepScales1x128,
                    plan.tile_n,
                );
            let cta_regs = 128u32
                .saturating_mul(prod_regs)
                .saturating_add(plan.warpgroups.saturating_mul(128).saturating_mul(cons_regs));
            (facts.block_registers.checked_div(cta_regs).unwrap_or(u32::MAX), u32::MAX)
        }
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            let by_tmem = facts.max_tmem_columns.checked_div(plan.tmem_columns).unwrap_or(u32::MAX);
            (u32::MAX, by_tmem)
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            let cta_regs = staged_product_registers(plan,
                reads.a.is_some() || reads.b.is_some() || !matches!(req.scale_mode, GemmScaleMode::None));
            (facts.block_registers.checked_div(cta_regs).unwrap_or(u32::MAX), u32::MAX)
        }
    };
    // A persistent launch's CTAs are as many as it launches, each walking its tiles in turn: no more of them reside on a
    // multiprocessor than it gives one, though more would fit.
    let launched = if plan.persistent {
        plan.active_ctas.div_ceil(facts.multiprocessors.max(1))
    } else {
        u32::MAX
    };
    i64::from(by_threads.min(by_memory).min(by_regs).min(by_tmem).min(launched).max(1))
}

#[cfg(test)]
fn gemm_launch_geometry_with_hooks(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    (reads, read_hooks): (GemmReads, OperandReadHooks<'_>),
    b_kn: bool,
    drain: DrainMode,
) -> Option<(Work, (i64, i64, u32, u32))> {
    gemm_launch_geometry_slices(req, plan, facts, (reads, read_hooks), (b_kn, 1), drain)
}

fn gemm_launch_geometry_slices(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    (reads, read_hooks): (GemmReads, OperandReadHooks<'_>),
    (b_kn, residual_slices): (bool, u8),
    drain: DrainMode,
) -> Option<(Work, (i64, i64, u32, u32))> {
    if req.kind.is_gemv() {
        let work = gemv_work(req, plan, facts, reads, read_hooks)?;
        let threads = plan.threads_per_block;
        let resident = if req.kind.is_gemv_merge() {
            facts.resident_threads / threads
        } else {
            gemv_resident(*facts, threads, gemv_registers(plan.tile_m, plan.tile_k, req.scale_mode))
        };
        return Some((work, (plan.active_ctas.into(), resident.into(), threads, 0)));
    }
    let clusters = gemm_tiles(req, plan)?;
    let programs = i64::try_from(clusters * u64::from(plan.cluster_ctas)).ok()?;
    let resident = gemm_resident_ctas(req, plan, facts, reads);
    let work = gemm_work_slices(
        req, plan, facts, (reads, read_hooks), (b_kn, residual_slices), drain, [programs, resident],
    )?;
    // On Hopper dense `Whole` TMA launches at `resident == 1`, `hopper_epilogue_tma_box_expanded`
    // (`epilogue.rs:848-861`) expands multi-subtile epilogue staging across legal buffer counts
    // (`HopperTmaEpilogue::smaller_legal_bufs`). When a strictly smaller realizable buffer count
    // and `plan.smem_bytes` (each plus `reserved_smem_per_cta`) land in the exact same hardware
    // SMEM carveout (`sm_allocated_smem_bytes`), those extra buffers cost zero occupancy and zero
    // L1 SRAM — score that smallest same-carveout legal baseline as `shared_bytes_cta`, while
    // retaining exact `plan.smem_bytes` for single-subtile, 2-subtile single-shot, cross-carveout
    // expansion, and `drain.is_pair()` (`Launch::Sums` scratch).
    let feature_smem = if !drain.is_pair()
        && req.kind.is_dense()
        && resident == 1
        && matches!(plan.exec_family(), NvidiaIsaFamily::HopperWgmmaTma)
        && (plan.uses_tma || plan.b_uses_tma)
        && let Some(ep) =
            crate::codegen::gemm::persistent::hopper_smem_epilogue(*req, *plan, plan.exec_family())
        && let Some(unified_sram) = sm_unified_sram_bytes(facts.target_sm)
    {
        let reserved = u64::from(facts.reserved_smem_per_cta);
        let full_alloc = sm_allocated_smem_bytes(
            facts.target_sm,
            u64::from(plan.smem_bytes).saturating_add(reserved),
            unified_sram,
        );
        let bank_bytes = plan.warpgroups.saturating_mul(ep.sub_bytes);
        ep.smaller_legal_bufs()
            .map(|b| ep.base_offset.saturating_add(bank_bytes.saturating_mul(b)))
            .find(|&smem| {
                smem < plan.smem_bytes
                    && sm_allocated_smem_bytes(
                        facts.target_sm,
                        u64::from(smem).saturating_add(reserved),
                        unified_sram,
                    ) == full_alloc
            })
            .unwrap_or(plan.smem_bytes)
    } else {
        plan.smem_bytes
    };
    Some((work, (programs, resident, plan.threads_per_block, feature_smem)))
}

#[cfg(test)]
pub(super) fn gemm_launch_geometry(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
) -> Option<(Work, (i64, i64, u32, u32))> {
    gemm_launch_geometry_with_hooks(req, plan, facts, (reads, OperandReadHooks::NONE), false, DrainMode::default())
}

impl GemmPlanRequest {
    /// Product kernel feeding a separate epilogue from FP32 scratch.
    pub fn fp32_sums(self) -> Self {
        Self {
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            accumulate: false,
            tiled_scales: false,
            ..self
        }
    }
}

/// The product as launched. A split pair either clears its `[M, N]` FP32 scratch and atomically
/// adds each part into it at L2 (`Atomic`), or writes disjoint `[S, M, N]` FP32 planes with no
/// clear or atomics (`Ordered`), then reads the sums once to finish the output.
/// A GEMV exposes its partials and merge as separate composites.
pub fn gemm_product_seconds(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    b_kn: bool,
    hooks: Hooks<'_>,
    pair: bool,
) -> Result<Option<f64>, GemmPlanError> {
    gemm_product_seconds_for(
        req,
        plan,
        facts,
        b_kn,
        hooks,
        crate::codegen::gemm::GemmEpilogueScales::default(),
        pair,
    )
}

/// [`gemm_product_seconds`] carrying `epilogue_scales` so Blackwell epilogue drain and `mma.sync`
/// atomic reduction pricing match emitted PTX on scaled outputs.
pub fn gemm_product_seconds_for(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    b_kn: bool,
    hooks: Hooks<'_>,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
    pair: bool,
) -> Result<Option<f64>, GemmPlanError> {
    let mode = if pair { PairMode::Atomic } else { PairMode::Whole };
    gemm_product_seconds_mode(req, plan, facts, b_kn, hooks, epilogue_scales, mode)
}

/// [`gemm_product_seconds_mode`] with explicit `(input_tiled_scales, b_tiled_scales)` layout
/// flags so direct 1D bulk TMA block-scale pricing and `emit_fast_tiled_512b` panel accounting
/// match emitted PTX.
#[allow(clippy::too_many_arguments)]
pub fn gemm_product_seconds_mode_tiled(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    b_kn: bool,
    hooks: Hooks<'_>,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
    mode: PairMode,
    (input_tiled_scales, b_tiled_scales): (bool, bool),
) -> Result<Option<f64>, GemmPlanError> {
    let launch = GemmQuotedLaunch { req, plan, b_kn, hooks, mode };
    Ok(gemm_product_timing(launch, facts, epilogue_scales, (input_tiled_scales, b_tiled_scales))?
        .map(LaunchTiming::calibrated_seconds))
}

/// [`gemm_product_seconds_for`] with an explicit split-K [`PairMode`] (`Whole`, `Atomic`, or `Ordered`).
pub fn gemm_product_seconds_mode(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    b_kn: bool,
    hooks: Hooks<'_>,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
    mode: PairMode,
) -> Result<Option<f64>, GemmPlanError> {
    gemm_product_seconds_mode_tiled(
        req,
        plan,
        facts,
        b_kn,
        hooks,
        epilogue_scales,
        mode,
        (false, false),
    )
}

/// One planned GEMM launch to compare in [`gemm_product_delta_seconds`].
#[derive(Clone, Copy)]
pub struct GemmQuotedLaunch<'a> {
    pub req: &'a GemmPlanRequest,
    pub plan: &'a GemmLaunchPlan,
    pub b_kn: bool,
    pub hooks: Hooks<'a>,
    pub mode: PairMode,
}

/// Calibrated time delta (`fused - bare`, seconds) between two GEMM launches compared by fusion.
/// When both launches execute the exact same product request (differing only in `output_dtype`,
/// non-gated `epilogue`, `accumulate`, and epilogue hooks), hardware schedule (`plan`, `b_kn`,
/// `mode`, operand `Read`s including `Packing.planes`), and epilogue drain route
/// (`BlackwellDrainKind` box/subtile/coalescing geometry, Hopper SMEM epilogue geometry, or
/// Ampere/SM120 Split-K SMEM reduction chunk), scales the launch analytic delta by the bare
/// launch's calibrated residual multiplier (`bare_launch_q / bare_launch_a`) plus exact auxiliary
/// delta so discrete GBDT tree-boundary jumps never invert a monotone epilogue reduction (such as
/// narrowing `F32 -> Bf16` or fusing in-place `accumulate=true`).
/// Otherwise compares independent calibrated quotes `quote(fused) - quote(bare)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GemmDrainSignature {
    BlackwellTma(u32, u32, u32, u32, u32, crate::codegen::ir::SwizzleMode),
    BlackwellSmem(u32, u32, u32),
    BlackwellWasA(u32, u32, u32),
    BlackwellVec(u32),
    BlackwellScalar,
    BlackwellNone,
    HopperSmem(u32, u32, u32, u32, u32, crate::codegen::ir::SwizzleMode),
    HopperPlain(bool),
    MmaSync(Option<u32>),
}

fn gemm_drain_signature(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    hooks: Hooks<'_>,
    drain: DrainMode,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
) -> GemmDrainSignature {
    let prod = if drain.is_pair() { req.fp32_sums() } else { *req };
    let fam = plan.exec_family();
    match fam {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            match blackwell_drain_kind(&prod, plan, fam, drain) {
                Some(BlackwellDrainKind::TmaStore(b)) => GemmDrainSignature::BlackwellTma(
                    b.box_rows, b.atom_bytes, b.cols, b.bufs, b.sub_bytes, b.swizzle,
                ),
                Some(BlackwellDrainKind::SmemCoalesced { sub_bytes, stage_elem_bytes, vec_bytes }) => {
                    GemmDrainSignature::BlackwellSmem(sub_bytes, stage_elem_bytes, vec_bytes)
                }
                Some(BlackwellDrainKind::WasATranspose { vec_bytes, full_n_cols, partial_n_cols }) => {
                    GemmDrainSignature::BlackwellWasA(vec_bytes, full_n_cols, partial_n_cols)
                }
                Some(BlackwellDrainKind::DirectVector(v)) => GemmDrainSignature::BlackwellVec(v),
                Some(BlackwellDrainKind::DirectScalar) => GemmDrainSignature::BlackwellScalar,
                None => GemmDrainSignature::BlackwellNone,
            }
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            match crate::codegen::gemm::persistent::hopper_smem_epilogue(prod, *plan, fam) {
                Some(b) => GemmDrainSignature::HopperSmem(
                    b.atom_bytes, b.cols, b.subtiles, b.bufs, b.sub_bytes, b.swizzle,
                ),
                None => GemmDrainSignature::HopperPlain(
                    crate::codegen::gemm::epilogue::hopper_plain_acc_pair_eligible(
                        prod,
                        prod.epilogue.is_gated_packed(),
                        drain.elem_ops,
                        epilogue_scales,
                    ),
                ),
            }
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            GemmDrainSignature::MmaSync(
                crate::codegen::gemm::epilogue::mma_sync_smem_atomic_reduce_chunk(
                    prod,
                    *plan,
                    !drain.is_pair() && hooks.epilogue.is_some(),
                    drain.has_input_scales,
                    drain.pair == PairMode::Ordered,
                ),
            )
        }
    }
}

fn fingerprint(value: impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut h = Fnv64::new();
    value.hash(&mut h);
    h.finish()
}

/// The launch actually timed, unlike the fusion key below that deliberately
/// groups epilogue variants. Admission pins are immaterial after selection.
fn product_fingerprint(
    req: &GemmPlanRequest, plan: &GemmLaunchPlan, facts: &NvidiaTargetFacts,
    b_kn: bool, reads: GemmReads, hooks: OperandReadHooks<'_>, drain: DrainMode,
) -> u64 {
    let operation = GemmPlanRequest {
        requested_tile_m: plan.tile_m, requested_tile_n: plan.tile_n, requested_tile_k: plan.tile_k,
        requested_splits: plan.splits, requested_stages: plan.stages, ..*req
    };
    // A grouped epilogue may subsequently reserve more scratch without
    // changing the admitted program or its launch coordinates.
    let geometry = (plan.cluster_ctas, plan.uses_cta_group_2, plan.warpgroups, plan.threads_per_block,
        plan.persistent, plan.uses_clc, plan.uses_tma, plan.b_uses_tma, plan.pingpong, plan.swizzle);
    fingerprint((facts, operation, geometry, b_kn, reads, hooks.cache_key(), drain))
}

fn measured_price(
    facts: &NvidiaTargetFacts, family: &'static str, key: impl FnOnce() -> u64,
) -> Option<f64> {
    let scope = PlanningContext::current();
    scope.profile()?;
    scope.posterior(pricing_sku(facts.target_sm)?, family, key)
}

fn gemm_schedule_key(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    b_kn: bool,
    hooks: Hooks<'_>,
    mode: PairMode,
    drain: DrainMode,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = Fnv64::new();
    b"gemm".hash(&mut h);
    let norm_req = GemmPlanRequest {
        output_dtype: GemmOutputDType::F32,
        epilogue: if req.epilogue.is_gated_packed() { req.epilogue } else { GemmEpilogue::Plain },
        accumulate: false,
        ..*req
    };
    norm_req.hash(&mut h);
    plan.hash(&mut h);
    b_kn.hash(&mut h);
    mode.hash(&mut h);
    (drain.input_tiled_scales, drain.b_tiled_scales).hash(&mut h);
    hooks.a.map(|r| (r.stored, r.program)).hash(&mut h);
    hooks.b.map(|r| (r.stored, r.program)).hash(&mut h);
    gemm_drain_signature(req, plan, hooks, drain, epilogue_scales).hash(&mut h);
    h.finish()
}

/// Quotes one GEMM [`GemmQuotedLaunch`] in a single pricing pass, returning its full
/// [`LaunchTiming`] (calibrated total, uncalibrated analytic launch time, auxiliary time, and
/// structural schedule key matching [`gemm_product_delta_seconds`]).
pub fn gemm_product_timing(
    launch: GemmQuotedLaunch<'_>,
    facts: &NvidiaTargetFacts,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
    (input_tiled_scales, b_tiled_scales): (bool, bool),
) -> Result<Option<LaunchTiming>, GemmPlanError> {
    gemm_product_timing_for_layout(launch, facts, epilogue_scales, (input_tiled_scales, b_tiled_scales), 1)
}

/// Preserve the physical partition of a two-part weight bank when
/// looking up the selected product in the planning scope.
pub fn gemm_product_timing_for_layout(
    launch: GemmQuotedLaunch<'_>,
    facts: &NvidiaTargetFacts,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
    (input_tiled_scales, b_tiled_scales): (bool, bool),
    b_parts: u8,
) -> Result<Option<LaunchTiming>, GemmPlanError> {
    let drain = DrainMode::from_epilogue(epilogue_scales, launch.hooks, launch.mode)
        .with_tiled_scales(input_tiled_scales, b_tiled_scales);
    if let Some(seconds) = measured_price(facts, "gemm", || product_fingerprint(
        launch.req, launch.plan, facts, launch.b_kn, launch.hooks.reads(),
        OperandReadHooks::from_hooks(launch.hooks), DrainMode { b_parted: b_parts == 2, ..drain },
    )) {
        // This is the posterior for the complete launch plus its own
        // extras. Sharing an epilogue residual would discard that evidence.
        return Ok(LaunchTiming::calibrated_only(seconds));
    }
    let (mut launch_a, mut launch_q) = (0.0, 0.0);
    let Some(total_q) = product_price_inner(
        launch.req,
        launch.plan,
        facts,
        launch.b_kn,
        (launch.hooks.reads(), launch.hooks),
        drain,
        false,
        |sku, fam, launches, analytic| {
            launch_a = analytic;
            quote(sku, fam, launches, analytic).inspect(|&q| launch_q = q)
        },
    )? else {
        return Ok(None);
    };
    let auxiliary = total_q - launch_q;
    let key = gemm_schedule_key(
        launch.req,
        launch.plan,
        launch.b_kn,
        launch.hooks,
        launch.mode,
        drain,
        epilogue_scales,
    );
    Ok(LaunchTiming::with_schedule(total_q, launch_a, auxiliary, Some(key)))
}

fn gemm_delta_shares_residual(
    bare: GemmQuotedLaunch<'_>,
    fused: GemmQuotedLaunch<'_>,
    bare_drain: DrainMode,
    fused_drain: DrainMode,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
) -> bool {
    let same_read = |a: Option<Read<'_>>, b: Option<Read<'_>>| {
        a.map(|r| (r.stored, r.program)) == b.map(|r| (r.stored, r.program))
    };
    let same_product = *bare.req
        == GemmPlanRequest {
            output_dtype: bare.req.output_dtype,
            epilogue: bare.req.epilogue,
            accumulate: bare.req.accumulate,
            ..*fused.req
        }
        && (bare.req.epilogue == fused.req.epilogue
            || (!bare.req.epilogue.is_gated_packed() && !fused.req.epilogue.is_gated_packed()));
    same_product
        && bare.plan == fused.plan
        && bare.b_kn == fused.b_kn
        && bare.mode == fused.mode
        && same_read(bare.hooks.a, fused.hooks.a)
        && same_read(bare.hooks.b, fused.hooks.b)
        && gemm_drain_signature(bare.req, bare.plan, bare.hooks, bare_drain, epilogue_scales)
            == gemm_drain_signature(fused.req, fused.plan, fused.hooks, fused_drain, epilogue_scales)
}

pub fn gemm_product_delta_seconds(
    bare: GemmQuotedLaunch<'_>,
    fused: GemmQuotedLaunch<'_>,
    facts: &NvidiaTargetFacts,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
) -> Result<Option<f64>, GemmPlanError> {
    let bare_drain = DrainMode::from_epilogue(epilogue_scales, bare.hooks, bare.mode);
    let fused_drain = DrainMode::from_epilogue(epilogue_scales, fused.hooks, fused.mode);
    if gemm_delta_shares_residual(bare, fused, bare_drain, fused_drain, epilogue_scales) {
        let (mut bare_launch_a, mut bare_launch_q) = (0.0, 0.0);
        let Some(bare_total_q) = product_price_inner(
            bare.req, bare.plan, facts, bare.b_kn, (bare.hooks.reads(), bare.hooks),
            bare_drain, false, |sku, fam, launches, analytic| {
                bare_launch_a = analytic;
                quote(sku, fam, launches, analytic).inspect(|&q| bare_launch_q = q)
            },
        )? else {
            return Ok(None);
        };
        let mut fused_launch_a = 0.0;
        let Some(fused_total_a) = product_price_inner(
            fused.req, fused.plan, facts, fused.b_kn, (fused.hooks.reads(), fused.hooks),
            fused_drain, false, |_: &str, _: &str, _: &[LaunchFeatureInput], analytic: f64| {
                fused_launch_a = analytic;
                Ok::<f64, ()>(analytic)
            },
        )? else {
            return Ok(None);
        };
        let bare_aux = bare_total_q - bare_launch_q;
        let fused_aux = fused_total_a - fused_launch_a;
        let scale = if bare_launch_a > 0.0 && bare_launch_q.is_finite() {
            bare_launch_q / bare_launch_a
        } else {
            1.0
        };
        return Ok(Some(scale * (fused_launch_a - bare_launch_a) + (fused_aux - bare_aux)));
    }
    let Some(fused_q) = product_price_inner(
        fused.req, fused.plan, facts, fused.b_kn, (fused.hooks.reads(), fused.hooks),
        fused_drain, false, quote,
    )? else {
        return Ok(None);
    };
    let Some(bare_q) = product_price_inner(
        bare.req, bare.plan, facts, bare.b_kn, (bare.hooks.reads(), bare.hooks),
        bare_drain, false, quote,
    )? else {
        return Ok(None);
    };
    Ok(Some(fused_q - bare_q))
}

/// Prices a single-kernel fused 2-slice residual NVFP4 Blackwell launch (`A0@B0 + A0@B1 + A1@B0`,
/// `2×` operand+scale reads, `3×` NVFP4 K=64/K=96 tensor ops, `1×` output drain) through CM02.
pub fn gemm_residual2_seconds(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    hooks: Hooks<'_>,
    epilogue_scales: crate::codegen::gemm::GemmEpilogueScales,
) -> Result<Option<f64>, GemmPlanError> {
    let drain = DrainMode::from_epilogue(epilogue_scales, hooks, PairMode::Whole);
    product_price_slices(
        req,
        plan,
        facts,
        (false, 2),
        (hooks.reads(), hooks),
        drain,
        false,
        quote,
    ).map(|quote| quote.map(ProductPrice::total))
}

#[cfg(test)]
fn product_price<E>(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    b_kn: bool,
    reads_hooks: (GemmReads, Hooks<'_>),
    drain: DrainMode,
    scorer: impl FnOnce(&str, &str, &[LaunchFeatureInput], f64) -> Result<f64, E>,
) -> Result<Option<f64>, GemmPlanError> {
    product_price_inner(req, plan, facts, b_kn, reads_hooks, drain, false, scorer)
}

#[allow(clippy::too_many_arguments)]
fn product_price_inner<E>(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    b_kn: bool,
    (reads, hooks): (GemmReads, Hooks<'_>),
    drain: DrainMode,
    is_ranking: bool,
    scorer: impl FnOnce(&str, &str, &[LaunchFeatureInput], f64) -> Result<f64, E>,
) -> Result<Option<f64>, GemmPlanError> {
    product_price_slices(req, plan, facts, (b_kn, 1), (reads, hooks), drain, is_ranking, scorer)
        .map(|quote| quote.map(ProductPrice::total))
}

/// Bytes stored per matrix row. A summed output writes one value per
/// reduction span, including the last incomplete span.
pub fn hook_output_row_bytes(output: &rime_schedule::hook_ir::Output, columns: u32) -> f64 {
    let width = output.summed.map_or(columns, |span| columns.div_ceil(span.into()));
    f64::from(width) * f64::from(output.dtype.bytes())
}

/// The simulator observes setup inside the kernel. Only launches
/// outside the timed product can be added after Bayesian fusion.
struct ProductPrice<T> {
    product: T,
    setup: f64,
    auxiliary: f64,
}

impl ProductPrice<f64> {
    fn total(self) -> f64 {
        self.product + (self.setup + self.auxiliary)
    }
}

#[allow(clippy::too_many_arguments)]
fn product_price_slices<T, E>(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    (b_kn, residual_slices): (bool, u8),
    (reads, hooks): (GemmReads, Hooks<'_>),
    drain: DrainMode,
    is_ranking: bool,
    scorer: impl FnOnce(&str, &str, &[LaunchFeatureInput], f64) -> Result<T, E>,
) -> Result<Option<ProductPrice<T>>, GemmPlanError> {
    let mode = drain.pair;
    let pair = drain.is_pair();
    let product = if pair { req.fp32_sums() } else { *req };
    let Some((mut work, geometry)) = gemm_launch_geometry_slices(
        &product,
        plan,
        facts,
        (reads, OperandReadHooks::from_hooks(hooks)),
        (b_kn, residual_slices),
        drain,
    ) else {
        return Ok(None);
    };
    let (rows, cols, groups) = if req.kind.is_tgmm() {
        (req.n, req.k, req.groups)
    } else {
        (req.m, req.n, 1)
    };
    let elements = f64::from(rows) * f64::from(cols) * f64::from(groups);
    let out_cols = cols / (1 + u32::from(req.epilogue.is_gated_packed()));
    let output = f64::from(rows) * f64::from(groups) * output_row_bytes(req.output_dtype, out_cols);
    let mut extra = 0.0;
    if let Some(program) = hooks.epilogue {
        extra += side_footprint_bytes(program, [rows, out_cols], product_groups(req)) as f64;
        for made in program.outputs().iter().skip(1) {
            extra += f64::from(rows) * f64::from(groups) * hook_output_row_bytes(made, out_cols);
        }
    }
    let reduced = plan.splits > 1 && (req.kind.is_dense() || req.kind.is_tgmm());
    if req.accumulate && (pair || !reduced) {
        extra += output;
    }
    if !pair {
        work.device_bytes += extra;
        work.l2_bytes += extra;
    }
    // Non-split Blackwell `tcgen05` `store_kept` routes kept epilogue outputs through warp-local
    // `smem_ep` (`emit_blackwell_smem_coalesced_stores`) whenever available, else falls back to
    // `emit_coalesced_row_stores`; charge the matching SMEM round-trips, vector ops, and stores.
    if !pair
        && !reduced
        && let Some(program) = hooks.epilogue
        && matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
        && !req.output_dtype.is_block_quant()
        && !crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(*req, *plan)
        && !crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan)
        && !crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(*req, *plan)
    {
        let family = plan.exec_family();
        let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
        let local_m = plan.tile_m / cta_div;
        let out_tile_n = if req.epilogue.is_gated_packed() { plan.tile_n / 2 } else { plan.tile_n };
        let has_tma_ep = crate::codegen::gemm::persistent::blackwell_smem_epilogue(
            *req, *plan, family, drain.elem_ops, false, drain.inline_stores,
        )
        .is_some();
        let bw_rb = if has_tma_ep {
            0
        } else {
            let base_off = plan
                .stage_stride_bytes
                .saturating_mul(plan.stages)
                .saturating_add(gemm_stage_trailer_bytes(plan.stages));
            let ep_slack = plan.smem_bytes.saturating_sub(base_off);
            crate::codegen::gemm::ring::blackwell_lsu_epilogue_smem_box(
                *req, *plan, cta_div, drain.elem_ops, ep_slack,
            )
            .0
        };
        let (chunk, _) = crate::codegen::gemm::ring::blackwell_tcgen05_lsu_drain_chunk(
            *req,
            drain.elem_ops,
            *plan,
            cta_div,
            bw_rb > 0 && !req.scale_mode.is_per_step(),
            false,
            false,
        );
        let tiles_m = grouped_m_tiles(req, plan.tile_m) as f64;
        let tiles_n = req
            .n
            .div_ceil(plan.tile_n)
            .div_ceil(plan.blackwell_a_mcast_peers())
            .saturating_mul(plan.blackwell_a_mcast_peers()) as f64;
        let ep_elems = tiles_m * tiles_n * f64::from(plan.tile_m) * f64::from(out_tile_n);
        for made in program.outputs().iter().skip(1) {
            let (None, Some(kept_dt)) =
                (made.summed, crate::codegen::gemm::hooked::row_stored(made.dtype))
            else {
                continue;
            };
            let kept_eb = kept_dt.element_bytes();
            let kept_bytes = ep_elems * f64::from(kept_eb);
            let tile_kept_bytes =
                f64::from(local_m) * f64::from(out_tile_n) * f64::from(kept_eb);
            let sub_bytes = if bw_rb > 0 {
                crate::codegen::gemm::ring::blackwell_smem_coalesced_sub_bytes(
                    bw_rb, chunk, local_m, kept_dt, false, false, false, false,
                )
            } else {
                0
            };
            let (ops, tile_ops) = if sub_bytes > 0 {
                let vb = f64::from(
                    crate::codegen::gemm::ring::blackwell_smem_coalesced_vec_bytes(
                        kept_dt, false, sub_bytes,
                    ),
                );
                work.shared_bytes += 2.0 * kept_bytes;
                (kept_bytes / vb, tile_kept_bytes / (128.0 * vb))
            } else {
                let vb = crate::codegen::gemm::ring::blackwell_coalesced_vec_bytes(
                    kept_dt, chunk, false, false,
                );
                if vb > 0 && (u64::from(out_cols) * u64::from(kept_eb)).is_multiple_of(u64::from(vb))
                {
                    let vb_f = f64::from(vb);
                    (kept_bytes / vb_f, tile_kept_bytes / (128.0 * vb_f))
                } else {
                    (ep_elems, f64::from(local_m * out_tile_n) / 128.0)
                }
            };
            work.integer_operations += 6.0 * ops;
            work.control += ops;
            for chain in work.chains.iter_mut().filter(|c| c.products > 0.0) {
                chain.stores += tile_ops;
                chain.store_bytes += tile_kept_bytes / 128.0;
            }
        }
    }
    let mut auxiliary = 0.0;
    let mut setup = 0.0;
    if reduced {
        let target = priced_target(facts).map_err(GemmPlanError::Legalize)?;
        let spec = target.spec();
        let has_store_reduce = spec.store_reduce_latency().is_some();
        let scratch = elements * 4.0;
        let updates = scratch * f64::from(plan.splits);
        let rate = spec.memory_rate().ok_or(GemmPlanError::Legalize(IsaLegalityError::CatalogFactUnavailable))?;
        let extra_launch = extra_kernel_launch_seconds(*facts);
        let family = plan.exec_family();
        let hopper = crate::codegen::gemm::persistent::hopper_smem_epilogue(product, *plan, family);
        let tile_ctas = if crate::codegen::gemm::plan::hopper_mcast_2x1(plan) {
            plan.cluster_ctas
        } else if plan.uses_cta_group_2 {
            2
        } else {
            1
        };
        let bytes = f64::from(plan.tile_m * plan.tile_n * 4) / f64::from(tile_ctas);
        let add_hopper_smem_drain = |work: &mut Work, ep: crate::codegen::gemm::persistent::HopperTmaEpilogue, atomic: bool| {
            // Phase A (`emit_hopper_smem_store_subtile`) writes the full padded `tile_m × tile_n`
            // tile to SMEM before Phase B predicates valid `[rows, cols]` 16B global transactions
            // and syncs twice per subtile (`POST` + `NEXT`).
            let padded_elems = f64::from(rows.div_ceil(plan.tile_m).saturating_mul(plan.tile_m))
                * f64::from(cols.div_ceil(plan.tile_n).saturating_mul(plan.tile_n))
                * f64::from(groups);
            let write_u = (padded_elems / elements.max(1.0)) * updates;
            let vecs = updates / 16.0;
            work.shared_bytes += write_u + updates;
            work.control += vecs;
            work.integer_operations += 6.0 * vecs;
            if atomic {
                work.quad_reductions += updates / 512.0;
                work.l2_bytes += 2.0 * updates - scratch;
            }
            (bytes / (128.0 * 16.0), 2.0 * f64::from(ep.subtiles))
        };
        let drain_share = hopper_pingpong_drain_share(&product, plan).unwrap_or(1.0);
        if mode == PairMode::Ordered {
            // Ordered partial-plane split-K: each split writes its disjoint `[M, N]` FP32 plane
            // with plain non-atomic stores (zero memset, zero atomic reductions), and the finish
            // launch reduces all `S` planes in fixed ascending order before running the epilogue.
            // Partial planes stay L2-resident between Sums and Finish to the extent L2 capacity
            // survives operand streaming from later waves (`waves > 1`); in a 1-wave Sums launch
            // every CTA writes its epilogue after all A/B reads finish, so only `updates > l2_cap`
            // spills to HBM.
            let l2_cap = spec.l2_bytes.map_or(0.0, |b| b as f64);
            let operands = (work.device_bytes - scratch).max(0.0);
            let full_slots = i64::from(facts.multiprocessors.max(1)) * geometry.1.max(1);
            let wave_slots = blackwell_wave_ctas(plan, facts, geometry.1)
                .filter(|&s| s > 0)
                .map_or(full_slots, |s| s.min(full_slots));
            let waves = ((geometry.0 as f64) / (wave_slots as f64)).max(1.0);
            let post_write_operands = operands * (1.0 - 1.0 / waves);
            let avail_l2 = (l2_cap - post_write_operands).max(0.0);
            let spill_frac = if avail_l2 > 0.0 {
                (1.0 - avail_l2 / updates.max(1.0)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let l2_bw = spec.l2_rate().or_else(|| {
                pricing_sku(facts.target_sm)
                    .and_then(rime_facts::catalog::pinned_facts_for)
                    .and_then(|pf| {
                        let (inst, units, cyc) = pf.l2_resource?;
                        let clk = spec.loaded_clock_hz().filter(|&c| c > 0.0)?;
                        (cyc > 0).then(|| ((inst as f64) * (units as f64) / (cyc as f64)) * clk)
                    })
            });
            work.device_bytes += updates - scratch;
            work.l2_bytes += updates - scratch;
            if let Some(ep) = hopper.filter(|_| req.kind.is_dense()) {
                let (coal_stores, wg_bars) = add_hopper_smem_drain(&mut work, ep, false);
                for chain in work.chains.iter_mut().filter(|c| c.products > 0.0 || c.mma_products > 0.0) {
                    chain.stores = coal_stores * drain_share;
                    chain.store_bytes = bytes * drain_share;
                    chain.barriers += wg_bars * drain_share;
                }
            }
            let finish_read = match l2_bw {
                Some(bw) if bw > rate => {
                    (updates * (1.0 - spill_frac)) / bw + (updates * spill_frac) / rate
                }
                _ => updates / rate,
            };
            auxiliary += extra_launch + finish_read + (output + extra) / rate;
            // In an underfilled sums grid the finish waits for the longest
            // K partition. A mean amount of tensor work per CTA misses
            // the remainder assigned to the first planes.
            if req.kind.is_dense() && geometry.0 <= wave_slots {
                let steps = req.k.div_ceil(plan.tile_k);
                let split = rime_schedule::work_domain::SplitSteps::new(steps, plan.splits)
                    .ok_or(GemmPlanError::InvalidDimensions)?;
                let longest = split.longest_worker_steps(1, plan.splits) as f64;
                let extra_steps = longest - f64::from(steps) / f64::from(plan.splits);
                if extra_steps > 0.0 {
                    let path = rime_facts::work::path(&work, spec);
                    setup += path * (extra_steps / longest);
                }
            }
        } else {
            let bw_drain = blackwell_drain_kind(&product, plan, family, drain);
            let consumers = if plan.pingpong { 1 } else { plan.warpgroups };
            let add_direct_reduction = |work: &mut Work, u: f64, s: f64, vec_bytes: Option<u32>| {
                if let Some(v) = vec_bytes {
                    let vb = f64::from(v);
                    let vecs = u / vb;
                    if u64::from(cols) * 4 >= 32 {
                        // `tcgen05.ld` maps each warp lane to a distinct row; row-strided 16 B vector
                        // atomics touch separate 32 B L2 sectors per lane instead of coalescing.
                        work.global_reductions += u / 128.0;
                        work.partial_reductions += u / 128.0;
                        work.l2_bytes += 4.0 * u - s;
                    } else {
                        work.quad_reductions += u / 512.0;
                        work.l2_bytes += 2.0 * u - s;
                    }
                    work.control += vecs;
                    work.integer_operations += 6.0 * vecs;
                } else {
                    work.global_reductions += u / 128.0;
                    work.l2_bytes += 4.0 * u - s;
                    work.partial_reductions += u / 128.0;
                    work.control += u / 4.0;
                    work.integer_operations += 8.0 * u / 4.0;
                }
            };
            let (reduced_stores, extra_barriers, extra_fences, extra_fence_bytes) =
                if let Some(ep) = hopper.filter(|_| !pair && req.kind.is_dense()) {
                    let subtiles = f64::from(ep.subtiles * consumers);
                    let batches = f64::from(ep.batch_count() * consumers);
                    work.bulk_reductions += updates;
                    work.shared_bytes += 2.0 * updates;
                    work.l2_bytes += 2.0 * updates - scratch;
                    (subtiles, if has_store_reduce { 2.0 * batches } else { 0.0 }, 0.0, 0.0)
                } else if let Some(BlackwellDrainKind::TmaStore(ep)) =
                    bw_drain.filter(|_| !pair && req.kind.is_dense())
                {
                    let subtiles = f64::from((plan.tile_n / ep.cols.max(1)).max(1));
                    work.bulk_reductions += updates;
                    work.shared_bytes += updates;
                    work.l2_bytes += 2.0 * updates - scratch;
                    if has_store_reduce {
                        (subtiles, 2.0 * subtiles, 0.0, 0.0)
                    } else {
                        // When `store_reduce` is uncalibrated (e.g. Blackwell B200/B300),
                        // `persistent.rs` still executes `fence.proxy.async.shared::cta` +
                        // PRE/POST `cp.async.bulk.wait_group` per subtile around `cp.reduce.async.bulk`.
                        (subtiles, 2.0 * subtiles, subtiles, bytes)
                    }
                } else if let Some(BlackwellDrainKind::SmemCoalesced { sub_bytes, .. }) = bw_drain {
                    // `ring.rs:1468-1470,1649-1667` stages full `sub_bytes / 4` F32 subchunks through SMEM
                    // and falls through to `emit_coalesced_row_stores` for the final partial subchunk.
                    let sub_elems = (sub_bytes / 4).max(1);
                    let coal_cols = (cols / sub_elems) * sub_elems;
                    let rem_cols = cols - coal_cols;
                    let coal_frac = f64::from(coal_cols) / f64::from(cols.max(1));
                    let coal_u = updates * coal_frac;
                    let coal_s = scratch * coal_frac;
                    let coal_vecs = coal_u / 16.0;
                    // Phase A (`ring.rs:1490`) writes all `ceil(rows / tile_m) * tile_m` tile rows to SMEM;
                    // Phase B (`ring.rs:1605-1636`) predicates reads on `row < rows`.
                    let padded_rows = f64::from(rows.div_ceil(plan.tile_m).saturating_mul(plan.tile_m));
                    let write_u = (padded_rows / f64::from(rows.max(1))) * coal_u;
                    work.quad_reductions += coal_u / 512.0;
                    work.shared_bytes += write_u + coal_u;
                    work.control += coal_vecs;
                    work.integer_operations += 6.0 * coal_vecs;
                    work.l2_bytes += 2.0 * coal_u - coal_s;
                    let mut stores = (bytes * coal_frac) / (128.0 * 16.0);
                    if rem_cols > 0 {
                        let rem_frac = 1.0 - coal_frac;
                        let rem_vec = (u64::from(rem_cols) * 4).is_multiple_of(16).then_some(16u32);
                        add_direct_reduction(&mut work, updates * rem_frac, scratch * rem_frac, rem_vec);
                        stores += (bytes * rem_frac) / (128.0 * f64::from(rem_vec.unwrap_or(4)));
                    }
                    (stores, 0.0, 0.0, 0.0)
                } else if let Some(BlackwellDrainKind::DirectVector(v)) = bw_drain {
                    add_direct_reduction(&mut work, updates, scratch, Some(v));
                    (bytes / (128.0 * f64::from(v)), 0.0, 0.0, 0.0)
                } else if let Some(ep) = hopper.filter(|_| req.kind.is_tgmm() || req.kind.is_dense()) {
                    let (st, bar) = add_hopper_smem_drain(&mut work, ep, true);
                    (st, bar, 0.0, 0.0)
                } else if crate::codegen::gemm::epilogue::mma_sync_smem_atomic_reduce_chunk(
                    product,
                    *plan,
                    !pair && hooks.epilogue.is_some(),
                    drain.has_input_scales,
                    false,
                )
                .is_some()
                {
                    // `emit_mma_sync_smem_atomic_reduce_f32`: stages each `16 × {16, 32}` F32
                    // slice through retired mainloop SMEM (XOR-swizzled `st.shared.v2.f32` ->
                    // unconditional `ld.shared.f32`), issues full-sector coalesced
                    // `red.global.add.f32`, and ends with one CTA `bar.sync 0`.
                    let padded_elems = f64::from(rows.div_ceil(plan.tile_m).saturating_mul(plan.tile_m))
                        * f64::from(cols.div_ceil(plan.tile_n).saturating_mul(plan.tile_n))
                        * f64::from(groups);
                    let padded_u = (padded_elems / elements.max(1.0)) * updates;
                    work.shared_bytes += 2.0 * padded_u;
                    work.global_reductions += updates / 128.0;
                    work.l2_bytes += 2.0 * updates - scratch;
                    work.control += updates / 4.0;
                    work.integer_operations += 6.0 * updates / 4.0;
                    (bytes / (128.0 * 4.0), 1.0, 0.0, 0.0)
                } else {
                    work.global_reductions += updates / 128.0;
                    // Each group of four lanes owns eight adjacent columns,
                    // one pair per lane. Its two scalar reductions visit
                    // alternate words of the same sector. Charge both
                    // read-modify-write transactions.
                    work.l2_bytes += 4.0 * updates - scratch;
                    work.partial_reductions += updates / 128.0;
                    // Row/column bounds, the address and the reduction.
                    work.control += updates / 4.0;
                    work.integer_operations += 8.0 * updates / 4.0;
                    (bytes / (128.0 * 4.0), 0.0, 0.0, 0.0)
                };
            for chain in work.chains.iter_mut().filter(|c| c.products > 0.0 || c.mma_products > 0.0) {
                chain.stores = 0.0;
                chain.store_bytes = 0.0;
                chain.reduced_stores = reduced_stores * drain_share;
                chain.reduced_store_bytes = bytes * drain_share;
                chain.barriers += extra_barriers * drain_share;
                chain.fences += extra_fences * drain_share;
                chain.fence_bytes += extra_fence_bytes * drain_share;
            }
            if !product.accumulate {
                auxiliary += extra_launch + scratch / rate;
            }
            if pair {
                auxiliary += extra_launch + (scratch + output + extra) / rate;
            }
        }
    }
    let zero_a_bytes = crate::codegen::gemm::ring::blackwell_dense_a_zero_bytes_per_cta(&product, plan);
    if zero_a_bytes > 0 {
        let target = priced_target(facts).map_err(GemmPlanError::Legalize)?;
        if let Some(shared_rate) = target.core_rates().shared {
            let launched_ctas = if plan.persistent && !plan.uses_clc {
                u64::from(plan.active_ctas)
            } else {
                u64::try_from(geometry.0).unwrap_or(1)
            };
            let waves_per_sm = launched_ctas.div_ceil(u64::from(facts.multiprocessors.max(1)));
            setup += shared_rate.per((waves_per_sm as f64) * f64::from(zero_a_bytes));
        }
    }
    if is_ranking
        && pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for).is_none()
        && let Ok(target) = priced_target(facts)
        && target.spec().l2_rate().is_none()
        && let Some(l2_cap) = target.spec().l2_bytes.map(|b| b as f64)
        && l2_cap > 0.0
        && work.device_bytes > l2_cap
        && work.l2_bytes > work.device_bytes
    {
        // Without an L2 rate compare tiles by exposure to capacity misses.
        // Repeated tile reads are not compulsory traffic for the final
        // product, whose grouping and live set depend on input routing.
        let overflow_frac = 1.0 - l2_cap / work.device_bytes;
        work.device_bytes += (work.l2_bytes - work.device_bytes) * overflow_frac;
    }
    // The steady-state price of a wrapping ring omits its startup on
    // targets without a copy-latency curve. Both split and whole
    // persistent workers wait for their first transfer.
    if plan.persistent && req.kind.is_dense() && (plan.uses_tma || plan.b_uses_tma)
        && gemm_cta_k_steps(&product, plan) > plan.stages
    {
        let target = priced_target(facts).map_err(GemmPlanError::Legalize)?;
        if target.spec().copy_latency().is_none() {
            setup += ring_start_seconds(&product, plan, reads, facts);
        }
    }
    // Software expansion consumes instructions on the very warps that
    // issue mma.sync. A newly expanded register fragment must be ready
    // before its product. Dedicated producers instead run concurrently.
    let inline = req.scale_mode.is_weight_only() && !crate::codegen::gemm::plan::is_weight_only_tcgen05(*req, *plan);
    let serial = inline.then_some(rime_facts::work::Serial::default());
    let live_regs = if inline {
        // Each warp keeps its part of the accumulator tile live while
        // expanding the bank fragments, as in the mma.sync residency model.
        staged_product_registers(plan, true).div_ceil(plan.threads_per_block)
    } else {
        0
    };
    let wave_slots = blackwell_wave_ctas(plan, facts, geometry.1);
    let seconds = score_launches_with_slots(
        facts,
        "gemm",
        &[(work, geometry, live_regs, geometry.0, serial, 1.0, wave_slots)],
        scorer,
    )
    .map_err(GemmPlanError::Legalize)?;
    Ok(Some(ProductPrice { product: seconds, setup, auxiliary }))
}

/// Within-group candidate rank key (lower is better) for a dense launch of `plan`, using exact
/// operand read hooks (`OperandReadHooks`) when present so tile ranking and quoting agree.
pub fn gemm_plan_rank_key_hooked(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    b_kn: bool,
    reads: GemmReads,
    read_hooks: OperandReadHooks<'_>,
) -> Result<Option<f64>, GemmPlanError> {
    // The split count differs by tile. Rank with the same reduction, clear, and CTA L2 demand
    // included in the selected launch's quote (`rank_key == quote` on every pinned SKU).
    let hooks = Hooks { a: read_hooks.a, b: read_hooks.b, epilogue: None };
    product_price_inner(req, plan, facts, b_kn, (reads, hooks), DrainMode::default(), true, rank_key)
}

/// Within-group candidate rank key (lower is better) for a dense launch of `plan`, its operands read as `reads` says.
pub fn gemm_plan_rank_key(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
    reads: GemmReads,
) -> Result<Option<f64>, GemmPlanError> {
    gemm_plan_rank_key_hooked(req, plan, facts, false, reads, OperandReadHooks::NONE)
}

/// Only export admitted alternatives. The caller already ordered them, so
/// without a provider the first successful admission completes the search.
fn finalist_count(facts: &NvidiaTargetFacts) -> usize {
    pricing_sku(facts.target_sm)
        .and_then(|sku| PlanningContext::current().finalist_count(sku))
        .unwrap_or(1)
}

fn select_tile<T: Copy, E>(
    choices: &[T],
    describe: impl FnMut(&T) -> Result<Finalist, E>,
    error: impl FnOnce(rime_facts::bounds::BoundsError) -> E,
) -> Result<Option<(T, Option<f64>)>, E> {
    if choices.len() < 2 {
        return Ok(choices.first().copied().map(|tile| (tile, None)));
    }
    let candidates = choices.iter().map(describe).collect::<Result<Vec<_>, _>>()?;
    let (winner, seconds) = PlanningContext::current().select(&candidates).map_err(error)?;
    Ok(Some((choices[winner], seconds)))
}

type DenseGemmCacheKey = (
    u64,
    GemmPlanRequest,
    Option<(GemmPlanRequest, bool)>,
    NvidiaTargetFacts,
    (bool, u8),
    GemmReads,
    (Option<[u8; 8]>, Option<[u8; 8]>),
    DrainMode,
);
type TileTriple = (u32, u32, u32);
type TileChoice = (u32, u32, u32, u32, u32);

/// Hardware tie breakers when two candidates reach the same price,
/// including the common case where both hit the compulsory service floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct KWalk {
    starved: bool,
    software_gather: bool,
    tiles: u64,
    padded_depth: u32,
    buffered_reuse: std::cmp::Reverse<u32>,
    startup_bits: u64,
    lookahead: std::cmp::Reverse<u32>,
    steps: u32,
}

struct RankedGemmTiles {
    own_err: Option<GemmPlanError>,
    /// Legal `part_rows == false` tile overrides sorted stably by CM02 rank key, then by the
    /// deepest in-flight K depth and the fewer K steps (`None` denotes the planner's own
    /// un-overridden `req`, inserted first so it stands at a full tie).
    tiles: Vec<Option<TileChoice>>,
    /// Whether any `part_rows == true` fallback candidates exist; scored lazily in `part_rows`
    /// only if no tile in `tiles` is admitted.
    has_part_rows: bool,
    part_rows: OnceLock<Result<Vec<Option<TileChoice>>, GemmPlanError>>,
}

const RANK_CACHE_CAPACITY: usize = 4096;

struct RankCacheInner<K, V> {
    entries: HashMap<K, (usize, Arc<V>)>,
    slots: Vec<(K, bool)>,
    hand: usize,
    in_flight: HashSet<K>,
}

/// Bounded clock-eviction cache that deduplicates concurrent misses for the same key.
struct RankCache<K, V> {
    capacity: usize,
    state: Mutex<RankCacheInner<K, V>>,
    ready: Condvar,
}

impl<K: Eq + Hash + Clone, V> RankCache<K, V> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            state: Mutex::new(RankCacheInner {
                entries: HashMap::new(),
                slots: Vec::new(),
                hand: 0,
                in_flight: HashSet::new(),
            }),
            ready: Condvar::new(),
        }
    }

    fn get_or_try_insert_with<E>(
        &self,
        key: K,
        compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if let Some(&(slot_idx, ref val)) = guard.entries.get(&key) {
                    let out = Arc::clone(val);
                    guard.slots[slot_idx].1 = true;
                    return Ok(out);
                }
                if !guard.in_flight.contains(&key) {
                    guard.in_flight.insert(key.clone());
                    break;
                }
                guard = self
                    .ready
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }

        struct InFlightGuard<'a, K: Eq + Hash, V> {
            cache: &'a RankCache<K, V>,
            key: Option<K>,
        }
        impl<K: Eq + Hash, V> Drop for InFlightGuard<'_, K, V> {
            fn drop(&mut self) {
                if let Some(k) = self.key.take() {
                    let mut guard = self
                        .cache
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.in_flight.remove(&k);
                    self.cache.ready.notify_all();
                }
            }
        }

        let mut in_flight_guard = InFlightGuard {
            cache: self,
            key: Some(key.clone()),
        };

        let computed = Arc::new(compute()?);

        {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.in_flight.remove(&key);
            in_flight_guard.key = None;
            if let Some(&(slot_idx, _)) = guard.entries.get(&key) {
                guard.slots[slot_idx].1 = true;
            } else if guard.slots.len() < self.capacity {
                let idx = guard.slots.len();
                guard.slots.push((key.clone(), false));
                guard.entries.insert(key, (idx, Arc::clone(&computed)));
            } else {
                let len = guard.slots.len();
                let mut idx = guard.hand % len;
                while guard.slots[idx].1 {
                    guard.slots[idx].1 = false;
                    idx = (idx + 1) % len;
                }
                let victim = std::mem::replace(&mut guard.slots[idx].0, key.clone());
                guard.slots[idx].1 = false;
                guard.entries.remove(&victim);
                guard.entries.insert(key, (idx, Arc::clone(&computed)));
                guard.hand = (idx + 1) % len;
            }
            self.ready.notify_all();
        }
        Ok(computed)
    }
}

fn dense_gemm_rank_cache() -> &'static RankCache<DenseGemmCacheKey, RankedGemmTiles> {
    static CACHE: OnceLock<RankCache<DenseGemmCacheKey, RankedGemmTiles>> = OnceLock::new();
    CACHE.get_or_init(|| RankCache::new(RANK_CACHE_CAPACITY))
}

/// Rational lower bound `(bits_numerator, elems_denominator)` on one staged operand element.
/// Taking the minimum of `raw` and the MMA dtype bounds both `copy_bytes` (unscaled `mma.sync`)
/// and `placed_stage_bytes` without excluding narrow packed operands such as 4-bit weights.
fn staged_operand_bits_bound(raw: Option<RawOperand>, mma_dtype: MmaDType) -> (u64, u64) {
    let mma_bits = u64::from(mma_dtype.element_bits());
    let (num, den) = match raw {
        None => (mma_bits, 1),
        Some(RawOperand::Elements(dt)) => (u64::from(dt.element_bits()), 1),
        Some(RawOperand::Packed { group, words }) if group > 0 => {
            (u64::from(words) * 32, u64::from(group))
        }
        Some(RawOperand::Packed { .. }) => (mma_bits, 1),
    };
    if num <= mma_bits.saturating_mul(den) {
        (num, den)
    } else {
        (mma_bits, 1)
    }
}

/// The elected producer initializes one full/empty barrier pair per
/// ring slot before the first transfer, plus a peer handoff where needed.
fn ring_start_seconds(req: &GemmPlanRequest, plan: &GemmLaunchPlan, reads: GemmReads, facts: &NvidiaTargetFacts) -> f64 {
    if (plan.uses_tma || plan.b_uses_tma)
        && let Some(ring) = facts.ring
        && let Some(hw) = pricing_sku(facts.target_sm).and_then(rime_facts::catalog::pinned_facts_for)
        && let (Some(mbarrier), Some(mhz)) = (hw.sync_mbarrier_latency, hw.clock_mhz)
    {
        let bars = 2 + u32::from(plan.pingpong || blackwell_relays_2cta_peer(req, plan, reads));
        let init = f64::from(bars * plan.stages) * f64::from(mbarrier);
        // Every receiving CTA's tensor core waits for a complete
        // stage, including the segments multicast by other producers.
        let bytes = f64::from(plan.stage_stride_bytes);
        let fill = bytes * 1e3 / f64::from(ring.copy_bytes_per_kcycle);
        return (init + fill) / (mhz * 1e6);
    }
    0.0
}

type ScoredTile = (f64, KWalk, Option<TileChoice>);

fn k_walk(starved: bool, tiles: u64, depth: u32, steps: u32, k: u32, stages: u32) -> KWalk {
    KWalk {
        starved, tiles, steps,
        software_gather: false,
        padded_depth: steps.saturating_mul(k),
        buffered_reuse: std::cmp::Reverse(0),
        startup_bits: 0,
        lookahead: std::cmp::Reverse(stages.saturating_mul(k).min(depth)),
    }
}

fn tile_order(a: &ScoredTile, b: &ScoredTile) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
}
type RankedPass = (Option<GemmPlanError>, Vec<Option<TileChoice>>, bool);

/// Upper bound on automatic `tile_n` for unpinned narrow-N non-block-quantized GEMMs
/// (`out_n < 64`), shared between CM02 ranking (`part_rows`) and `grouped.rs` narrow-N selection.
pub(crate) fn narrow_n_fit_cap(req: &GemmPlanRequest) -> u32 {
    let out_n = if req.kind.is_tgmm() { req.k } else { req.n };
    let align = if req.epilogue.is_gated_packed() { 16 } else { 8 };
    if req.requested_tile_n == 0 && !req.output_dtype.is_block_quant() && out_n > 0 && out_n < 64 {
        out_n.next_multiple_of(align).max(align)
    } else {
        u32::MAX
    }
}

/// Ordered partial-plane split count for `plan`, priced through `rime-facts`'s `split_parts`
/// with `PARTS_MERGED_AT_ONCE` (covering underfilled `k_tiles >= 2` grids without the `k_tiles >= 8`
/// atomic cliff while preserving explicit `requested_splits > 0`).
pub(crate) fn ordered_split_count(
    req: &GemmPlanRequest,
    facts: &NvidiaTargetFacts,
    plan: &GemmLaunchPlan,
) -> u32 {
    if !req.kind.is_dense()
        || req.requested_splits > 0
        || req.uses_clc
        || req.scale_mode.is_per_step()
    {
        return req.requested_splits;
    }
    let k_tiles = req.k.div_ceil(plan.tile_k);
    if k_tiles < 2 {
        return 1;
    }
    let tiles_n = req.n.div_ceil(plan.tile_n.saturating_mul(plan.blackwell_a_mcast_peers()));
    let outputs = u64::from(req.m.div_ceil(plan.tile_m)) * u64::from(tiles_n);
    let out_steps = crate::codegen::gemm::plan::output_steps(
        req.dtype,
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
    );
    let wave = crate::codegen::gemm::plan::blackwell_max_active_clusters(
        facts.multiprocessors,
        plan.cluster_ctas,
    )
    .max(1);
    rime_facts::work::split_parts(
        outputs,
        k_tiles,
        out_steps,
        crate::codegen::gemm::plan::PARTS_MERGED_AT_ONCE,
        wave,
    )
}

/// Exact stage ceiling for a closed-ABI ordered partial-plane `Sums` launch: never allocate more
/// SMEM stages than the maximum K-steps any single CTA executes across its assigned `(tile, split)`
/// work items (`LiveBuffers`).
fn ordered_sums_stage_cap(req: &GemmPlanRequest, plan: &GemmLaunchPlan) -> Result<u32, GemmPlanError> {
    let k_tiles = req.k.div_ceil(plan.tile_k);
    let splits = plan.splits.max(1);
    let max_steps = k_tiles.div_ceil(splits).max(1);
    if plan.persistent
        && (matches!(
            plan.exec_family(),
            NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem
        ) || (matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellConsumerMmaTma) && plan.uses_tma))
    {
        let tiles_m = req.m.div_ceil(plan.tile_m);
        let tiles_n = req.n.div_ceil(plan.tile_n.saturating_mul(plan.blackwell_a_mcast_peers()));
        let tiles = tiles_m.checked_mul(tiles_n).ok_or(GemmPlanError::InvalidDimensions)?;
        let workers = plan.active_ctas / plan.cluster_ctas;
        let walk = rime_schedule::work_domain::SplitSteps::new(k_tiles, splits)
            .ok_or(GemmPlanError::InvalidDimensions)?;
        u32::try_from(walk.longest_worker_steps(tiles, workers)).map_err(|_| GemmPlanError::InvalidDimensions)
    } else {
        Ok(max_steps)
    }
}

/// Derives `(asked, plan, b_swizzle)` for `asked` under `drain`, applying both ordered split
/// selection and closed-ABI ordered stage capping before ranking so pricing matches emitted code.
fn derive_gemm_tile_for_mode(
    mut asked: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
    b_layout: (bool, u8),
    reads: GemmReads,
    drain: DrainMode,
    requested_cluster: u32,
) -> Result<(GemmPlanRequest, GemmLaunchPlan, Option<SwizzleMode>), GemmPlanError> {
    let dest = drain.dense_destination();
    let (mut plan, mut swz) =
        derive_gemm_plan_for_destination(asked, *facts, b_layout, reads, dest, requested_cluster)?;
    if drain.pair == PairMode::Ordered {
        if asked.requested_splits == 0 {
            let s = ordered_split_count(&asked, facts, &plan);
            if s > 1 && s != plan.splits {
                let split_asked = GemmPlanRequest { requested_splits: s, ..asked };
                if let Ok((splan, sswz)) = derive_gemm_plan_for_destination(
                    split_asked, *facts, b_layout, reads, dest, requested_cluster,
                ) {
                    asked = split_asked;
                    plan = splan;
                    swz = sswz;
                }
            }
        }
        if plan.splits > 1 {
            let cap = ordered_sums_stage_cap(&asked, &plan)?;
            if asked.requested_stages > cap {
                return Err(GemmPlanError::SmemBudgetExceeded);
            }
            if asked.requested_stages == 0 && plan.stages > cap {
                let stage_asked = GemmPlanRequest { requested_stages: cap, ..asked };
                if let Ok((splan, sswz)) = derive_gemm_plan_for_destination(
                    stage_asked, *facts, b_layout, reads, dest, requested_cluster,
                ) {
                    asked = stage_asked;
                    plan = splan;
                    swz = sswz;
                }
            }
        }
    }
    Ok((asked, plan, swz))
}

fn rank_dense_gemm_tiles_pass(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
    b_layout: (bool, u8),
    (reads, read_hooks): (GemmReads, OperandReadHooks<'_>),
    drain: DrainMode,
    finish: Option<(GemmPlanRequest, bool)>,
    part_rows_only: bool,
) -> Result<RankedPass, GemmPlanError> {
    // Prefer full 128B swizzle rows (`red_k >= row_k`) and >= 64B N-minor B rows before narrower swizzles.
    let row_k = 1024 / req.dtype.element_bits();
    let red_k = if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        req.m.div_ceil(req.groups.max(1))
    } else {
        req.k
    };
    let is_mn_tgmm = matches!(req.kind, GemmKernelKind::GroupedTgmm) && !req.scale_mode.is_block_scaled();
    let hopper_or_blackwell = !req.scale_mode.is_weight_only()
        && matches!(
            facts.family,
            NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem
        );
    let dtype = req.dtype;
    let step_k = match facts.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => dtype.tcgen05_k(),
        NvidiaIsaFamily::HopperWgmmaTma => dtype.wgmma_k(),
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            dtype.mma_sync_k()
        }
    };
    let out_n = if req.kind.is_tgmm() { req.k } else { req.n };
    let n_fit_cap = if req.requested_tile_n == 0 && !req.output_dtype.is_block_quant() && out_n > 0 {
        if out_n < 64 {
            narrow_n_fit_cap(&req)
        } else {
            out_n.checked_next_multiple_of(row_k).unwrap_or(u32::MAX)
        }
    } else {
        u32::MAX
    };
    let k_fit_cap = if req.requested_tile_k == 0 && red_k > 0 {
        let min_k = if is_mn_tgmm || red_k < row_k { step_k } else { row_k };
        red_k.checked_next_multiple_of(step_k).unwrap_or(u32::MAX).max(min_k)
    } else {
        u32::MAX
    };
    let tile_rows = crate::codegen::gemm::plan::hopper_tile_rows(req);
    let underfilled_bw_2cta = req.requested_tile_m == 0
        && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedTgmm)
        && tile_rows <= 128;
    // A single-CTA 2-stage TMA ring (or a software `cp.async`-copied gathered-A ring) buffers only
    // 1 stage ahead of the executing MMA once the K loop wraps (`k_steps > stages`). Defer unpinned
    // 2-stage plans into `part_rows` so deeper `>= 3`-stage rings stay ahead while explicit pins
    // remain admitted in pass 2.
    let bw_c1_ring_starved = |plan: &GemmLaunchPlan| {
        let gathered_copied = matches!(req.kind, GemmKernelKind::GroupedGmm)
            && matches!(req.gather_mode, crate::codegen::gemm::plan::GemmGatherMode::GatheredRows)
            && !crate::codegen::gemm::plan::blackwell_gmm_a_gather4(req, *plan);
        matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
            && (plan.cluster_ctas == 1 || gathered_copied)
            && (plan.uses_tma || plan.b_uses_tma)
            && plan.stages < 3
            && cta_ring_steps(&req, plan, gemm_cta_k_steps(&req, plan)) > u64::from(plan.stages)
    };
    let ampere_clean = !req.scale_mode.is_weight_only()
        && matches!(facts.family, NvidiaIsaFamily::AmpereAdaMmaSync)
        && matches!(
            req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
        )
        && !matches!(req.scale_mode, GemmScaleMode::StepScales1x128)
        && !req.dtype.is_block_scaled_fp4();
    let ampere_dense_clean = ampere_clean && req.kind.is_dense();
    let b_seg_n = if !req.kind.is_tgmm() && req.epilogue.is_gated_packed() {
        out_n / 2
    } else {
        out_n
    };
    let n_row_bytes = req.dtype.checked_tile_bytes(b_seg_n).unwrap_or(0);
    let k_row_bytes = req.dtype.checked_tile_bytes(red_k).unwrap_or(0);
    let base_b_swz = if n_row_bytes >= SwizzleMode::B32.bytes() && k_row_bytes >= SwizzleMode::B32.bytes() {
        SwizzleMode::B64.bytes().min(n_row_bytes).min(k_row_bytes)
    } else {
        0
    };
    let min_b_swz_for = |plan: &GemmLaunchPlan| {
        let m_tiles = if req.kind.is_tgmm() {
            u64::from(req.groups.max(1)).saturating_mul(u64::from(req.n.div_ceil(plan.tile_m)))
        } else {
            grouped_m_tiles(&req, plan.tile_m)
        };
        let cta_group = if plan.uses_cta_group_2 { 2 } else { 1 };
        let b128_n_tiles = u64::from(b_seg_n.div_ceil(row_k.saturating_mul(cta_group).max(1)));
        let peers = u64::from(plan.blackwell_a_mcast_peers().max(1));
        let b128_ctas = m_tiles
            .saturating_mul(b128_n_tiles.div_ceil(peers))
            .saturating_mul(u64::from(plan.splits.max(1)))
            .saturating_mul(u64::from(plan.cluster_ctas.max(1)));
        // On Blackwell 64-row `Tcgen05Rings64`, `derive_gemm_swizzle_for_tile` caps both A and B
        // swizzle by `derive_tcgen05_halves_swizzle(dtype, tile_k)` (e.g. `B64` at `tile_k = 64`);
        // on Hopper 1-wave `GroupedTgmm` (`tiles <= active_ctas`, `tile_n >= row_k`), 64B-swizzled
        // tiles (e.g. `tile_n = 96` on `K = 768`: 96 tiles vs 72 for `tile_n = 128`) fill more SMs
        // in one wave without bank conflicts.
        let local_m = if plan.uses_cta_group_2 { plan.tile_m / 2 } else { plan.tile_m };
        let swz_cap = if matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
            && local_m == 64
        {
            let k_for_cap = if red_k >= row_k { plan.tile_k.max(row_k) } else { plan.tile_k };
            crate::codegen::gemm::plan::derive_tcgen05_halves_swizzle(req.dtype, k_for_cap).bytes()
        } else if req.kind.is_tgmm()
            && matches!(plan.exec_family(), NvidiaIsaFamily::HopperWgmmaTma)
            && plan.tile_n >= row_k
            && gemm_tiles(&req, plan)
                .is_some_and(|t| t <= u64::try_from(gemm_wave_ctas(plan, facts, 1)).unwrap_or(1))
        {
            SwizzleMode::B64.bytes()
        } else {
            SwizzleMode::B128.bytes()
        };
        if !req.kind.is_dense()
            && n_row_bytes >= SwizzleMode::B128.bytes()
            && k_row_bytes >= SwizzleMode::B128.bytes()
            && b128_ctas >= u64::from(facts.multiprocessors.max(1))
        {
            SwizzleMode::B128.bytes().min(swz_cap)
        } else {
            base_b_swz.min(swz_cap)
        }
    };
    let hopper_ring_starved = |plan: &GemmLaunchPlan| {
        matches!(plan.exec_family(), NvidiaIsaFamily::HopperWgmmaTma)
            && !req.scale_mode.is_per_step()
            && plan.stages < 3
            && gemm_cta_k_steps(&req, plan) > plan.stages
    };
    let ampere_ring_starved_fn = |plan: &GemmLaunchPlan| {
        !plan.uses_tma
            && !req.scale_mode.is_weight_only()
            && !req.kind.is_tgmm()
            && matches!(plan.exec_family(), NvidiaIsaFamily::AmpereAdaMmaSync)
            && plan.stages < 3
            && gemm_cta_k_steps(&req, plan) > plan.stages
    };
    let wo_prefer_n64 = req.scale_mode.is_weight_only()
        && req.requested_tile_n == 0
        && (req.n >= 64 || req.epilogue.is_gated_packed());
    // Only dense products can assume one continuous grid. A grouped
    // product rounds up its M tile count per group and needs the full
    // range of N widths to fill a wave. The grouped test below accounts
    // for both its group boundaries and the number of SMs.
    let clean_dense_n64 = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(req.kind, GemmKernelKind::Dense)
        && req.requested_tile_n == 0
        && reads.a.is_none()
        && reads.b.is_none()
        && !drain.elem_ops
        && !drain.has_input_scales
        && matches!(req.scale_mode, GemmScaleMode::None)
        && !req.epilogue.is_gated_packed()
        && out_n >= 128
        && out_n.is_multiple_of(64);
    let k64_ampere = (512 / req.dtype.element_bits()).max(step_k);
    let part_rows = |plan: &GemmLaunchPlan, b_swizzle: Option<SwizzleMode>| {
        if crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(req, *plan) {
            return false;
        }
        if !hopper_or_blackwell {
            if req.scale_mode.is_weight_only() {
                let narrow_n = wo_prefer_n64 && plan.tile_n < 64;
                let dead_m = req.requested_tile_m == 0
                    && plan.tile_m > 16
                    && tile_rows <= 16
                    && grouped_m_tiles(&req, plan.tile_m) >= grouped_m_tiles(&req, 16);
                // On non-tcgen05 (`mma.sync`) weight-only kernels, `tile_n = 128` doubles threads/CTA
                // and SMEM while halving independent CTAs/SM; defer it to pass 2 when `tiles < SMs`
                // or when skinny `tile_m <= 16` rows are L2-resident and need higher CTA concurrency
                // to hide DRAM weight latency.
                let underfilled_wide_n = req.requested_tile_n == 0
                    && plan.tile_n > 64
                    && req.n >= 64
                    && !crate::codegen::gemm::plan::is_weight_only_tcgen05(req, *plan)
                    && (plan.tile_m <= 16
                        || gemm_tiles(&req, plan).is_some_and(|t| t < u64::from(facts.multiprocessors)));
                // Non-tcgen05 weight-only `tile_k = 32` doubles K-steps and disables 8B async
                // scale staging (`async_scales`); defer to pass 2 when `K >= 64` fits `tile_k = 64`.
                let shallow_k = req.requested_tile_k == 0
                    && req.k >= 64
                    && !crate::codegen::gemm::plan::is_weight_only_tcgen05(req, *plan)
                    && plan.tile_k < 64;
                // Weight-only legal tile widths are `{32, 64, 128}` (`plan.rs:3884`): defer wider
                // unpinned tiles only when they strictly increase padded column extent over `32`
                // (`N <= 32` keeps exact-fit `32` over 2x-padded `64`, `N = 48` lets both `2x32`
                // and `1x64` = 64 padded columns compete on merit, and `N = 16` keeps `32` in pass 1).
                let wo_min_padded_n = req.n.div_ceil(32).saturating_mul(32).max(32);
                let wo_over_padded_n = req.requested_tile_n == 0
                    && !req.epilogue.is_gated_packed()
                    && req.n > 0
                    && req.n < 64
                    && req.n.div_ceil(plan.tile_n).saturating_mul(plan.tile_n) > wo_min_padded_n;
                return narrow_n || dead_m || underfilled_wide_n || shallow_k || wo_over_padded_n;
            }
            if ampere_clean && !plan.uses_tma {
                let row_b = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
                // `build_tgmm_mma_sync` uses unswizzled 1-stage SMEM (`row_bytes = tile_k * elem_bytes`),
                // so `row_bytes >= 128` hits 16-way `ldmatrix` bank conflicts, starves L1 cache for
                // transposed loads, and unrolls 8-24x K subtiles; prefer 64 B rows (`tile_k = 32` BF16).
                let clean_k = if req.kind.is_tgmm() {
                    row_b == 64
                } else {
                    row_b >= 64 && row_b.is_power_of_two()
                };
                return (req.requested_tile_k == 0 && red_k >= k64_ampere && !clean_k)
                    || (req.requested_tile_n == 0
                        && b_layout.0
                        && out_n >= 64
                        && !plan.tile_n.is_multiple_of(64))
                    || (req.requested_stages == 0 && ampere_ring_starved_fn(plan));
            }
            return false;
        }
        // Hopper epilogue TMA/SMEM atoms (`hopper_epilogue_tma_box`) drop below 64 B (to 32/16 B)
        // when `out_tile_bytes` is not a multiple of 64 (e.g. BF16 `tile_n = 72` -> 144 B); defer
        // such unaligned tiles to pass 2 when the output row is at least 64 B wide.
        let out_elem = req.output_dtype.element_bytes();
        let out_row_bytes = u64::from(b_seg_n).saturating_mul(u64::from(out_elem));
        let out_tile_n = if !req.kind.is_tgmm() && req.epilogue.is_gated_packed() {
            plan.tile_n / 2
        } else {
            plan.tile_n
        };
        let out_tile_bytes = u64::from(out_tile_n).saturating_mul(u64::from(out_elem));
        // On Hopper, wide dense tiles (`> 384 B`, e.g. BF16 `tile_n = 224` on `N % 256 == 0`)
        // that drop from `B128` (`stmatrix.x4`) to `B64` while losing exact 256-col divisibility
        // defer to pass 2; narrower/TGMM/underfilled tiles keep 64 B alignment so 1-wave SM fill
        // (`64×96` TGMM, `256×160` N=2048) is preserved.
        let hopper_ep_align = if matches!(req.kind, GemmKernelKind::Dense)
            && out_row_bytes >= 512
            && out_row_bytes.is_multiple_of(512)
            && out_tile_bytes > 384
        {
            128
        } else {
            64
        };
        let hopper_unaligned_ep_n = matches!(plan.exec_family(), NvidiaIsaFamily::HopperWgmmaTma)
            && !req.output_dtype.is_block_quant()
            && out_row_bytes >= 64
            && !out_tile_bytes.is_multiple_of(hopper_ep_align);
        // On saturated Hopper/Blackwell `GroupedGmm` (`tile_n = 128` already fills every SM),
        // `tile_n < 128` adds zero SM occupancy while doubling per-tile software A-gathers,
        // group-table walks, and epilogue drains (and halving WGMMA/`tcgen05` N-width).
        let gmm_narrow_n = req.requested_tile_n == 0
            && req.kind == GemmKernelKind::GroupedGmm
            && out_n >= 128
            && plan.tile_n < 128
            && grouped_m_tiles(&req, plan.tile_m)
                .saturating_mul(u64::from(out_n.div_ceil(128)))
                .saturating_mul(u64::from(plan.cluster_ctas.max(1)))
                >= u64::from(facts.multiprocessors.max(1));
        if (req.requested_tile_m == 0
            && crate::codegen::gemm::plan::hopper_mcast_2x1(plan)
            && plan.tile_m > tile_rows)
            || (req.requested_tile_m == 0
                && plan.pingpong
                && gemm_tiles(&req, plan).is_some_and(|t| t <= u64::from(plan.active_ctas)))
            || (req.requested_tile_m == 0
                && matches!(
                    req.kind,
                    GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
                )
                && plan.uses_cta_group_2
                && plan.tile_m > tile_rows)
            || (req.requested_tile_m == 0
                && req.kind == GemmKernelKind::GroupedGmm
                && plan.tile_m > 64
                && tile_rows <= 64
                && grouped_m_tiles(&req, plan.tile_m) >= grouped_m_tiles(&req, 64)
                && (!matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
                    || crate::codegen::gemm::plan::derive_tcgen05_halves_swizzle(req.dtype, out_n)
                        != SwizzleMode::None))
            || (req.requested_stages == 0 && (bw_c1_ring_starved(plan) || hopper_ring_starved(plan)))
            || (req.requested_tile_n == 0
                && ((out_n >= 32 && plan.tile_n < 32)
                    || (out_n >= 16 && plan.tile_n < 16)
                    || hopper_unaligned_ep_n
                    || gmm_narrow_n
                    || (clean_dense_n64
                        && !plan.tile_n.is_multiple_of(64)
                        && !(out_n > 256 && plan.tile_n.saturating_mul(2) == out_n))))
            || plan.tile_n > n_fit_cap
            || plan.tile_k > k_fit_cap
        {
            return true;
        }
        if is_mn_tgmm {
            let bad_k = if red_k >= row_k {
                !plan.tile_k.is_multiple_of(row_k)
            } else {
                req.requested_tile_k == 0 && plan.tile_k < red_k.next_multiple_of(step_k)
            };
            let bad_swz = match TgmmLoads::planned(req, *plan, reads) {
                TgmmLoads::MnMajor { a, b } if !matches!(req.dtype, MmaDType::Tf32) => {
                    (req.n >= row_k && a.swizzle.bytes() < SwizzleMode::B64.bytes())
                        || (req.k >= row_k && b.swizzle.bytes() < min_b_swz_for(plan))
                }
                _ => false,
            };
            // Single-group relayed 2-CTA MN-major TGMM (`blackwell_relays_2cta_peer == true`)
            // loses to direct 1-CTA `128x256`; defer unpinned `groups <= 1` relayed pairs to pass 2
            // while allowing saturated multi-group MoE TGMM (`groups > 1`) to rank 2-CTA `256x256`
            // honestly in pass 1 (halving B reads/epilogues and deepening the SMEM ring).
            let relayed_2cta = req.requested_tile_m == 0
                && req.groups <= 1
                && blackwell_relays_2cta_peer(&req, plan, reads);
            bad_k || bad_swz || relayed_2cta
        } else {
            (red_k >= row_k && !plan.tile_k.is_multiple_of(row_k))
                || (red_k >= row_k
                    && (plan.uses_tma || plan.b_uses_tma)
                    && tile_rows > 64
                    && plan.swizzle.bytes() < SwizzleMode::B64.bytes())
                || b_swizzle.is_some_and(|swizzle| swizzle.bytes() < min_b_swz_for(plan))
        }
    };
    let pair = match finish {
        None => drain.pair,
        Some((_, false)) => PairMode::Atomic,
        Some((_, true)) => PairMode::Ordered,
    };
    let drain = DrainMode { pair, b_parted: b_layout.1 == 2, ..drain };
    let walk = |plan: &GemmLaunchPlan| -> KWalk {
        let k_steps = gemm_cta_k_steps(&req, plan);
        let clusters = gemm_tiles(&req, plan).unwrap_or(1);
        let progs = i64::try_from(clusters.saturating_mul(u64::from(plan.cluster_ctas)))
            .unwrap_or(i64::MAX);
        let res = gemm_resident_ctas(&req, plan, facts, reads);
        let bw_ring_starved = plan.cluster_ctas == 1
            && (bw_c1_ring_starved(plan)
                || tma_ring_service_slices(
                    &req,
                    plan,
                    facts,
                    reads,
                    (b_layout.0, drain, 1),
                    [progs, res],
                )
                .is_some_and(|svc| svc.ring_starved));
        let ampere_ring_starved = ampere_ring_starved_fn(plan);
        let ring_starved = hopper_drains_each_step(&req, plan, plan.exec_family())
            || bw_ring_starved
            || ampere_ring_starved;
        let eff_stages = ring_eff_stages(&req, plan, k_steps);
        let wave_ctas = u64::try_from(gemm_wave_ctas(plan, facts, res)).unwrap_or(1).max(1);
        let active_clusters = (wave_ctas / u64::from(plan.cluster_ctas.max(1))).max(1);
        // `GroupedGmm` pays per-tile group-prefix walk, gather/index cache, and TMEM/SMEM drain
        // overhead even with Blackwell `gather4`, so keep tile count as the tie-break key.
        let sw_staged_tile =
            !plan.uses_tma || !plan.b_uses_tma || req.kind == GemmKernelKind::GroupedGmm;
        let sw_tile_key = if sw_staged_tile {
            if clusters < active_clusters {
                u64::MAX - clusters
            } else {
                clusters
            }
        } else {
            0
        };
        let mut walk = k_walk(ring_starved, sw_tile_key, red_k, k_steps, plan.tile_k, eff_stages);
        // At the same physical floor prefer a direct gather and then
        // the ring with the shortest setup, before comparing lookahead.
        walk.software_gather = matches!(req.gather_mode, crate::codegen::gemm::plan::GemmGatherMode::GatheredRows)
            && !crate::codegen::gemm::plan::blackwell_gmm_a_gather4(req, *plan);
        if plan.uses_cta_group_2 && !sw_staged_tile {
            // A warp issuing work for its peer benefits from more reuse
            // per tile, as long as the epilogue can still overlap a turn.
            let reuse = plan.tile_m.min(tile_rows) * plan.tile_n.min(out_n) / (plan.tile_m + plan.tile_n);
            walk.buffered_reuse = std::cmp::Reverse(plan.tmem_turns * reuse);
            walk.startup_bits = ring_start_seconds(&req, plan, reads, facts).to_bits();
        }
        walk
    };
    let finish_req = finish.map(|(r, _)| r);
    let hooks = Hooks { a: read_hooks.a, b: read_hooks.b, epilogue: None };
    let price = |tile: &GemmLaunchPlan| product_price_inner(
        finish_req.as_ref().unwrap_or(&req),
        tile,
        facts,
        b_layout.0,
        (reads, hooks),
        drain,
        true,
        rank_key,
    );
    let derive = |asked: GemmPlanRequest, cl: u32| -> Result<(GemmLaunchPlan, Option<SwizzleMode>, u32), GemmPlanError> {
        let (eff, plan, swz) = derive_gemm_tile_for_mode(asked, facts, b_layout, reads, drain, cl)?;
        Ok((plan, swz, eff.requested_splits))
    };
    let mut derived: Vec<(GemmLaunchPlan, Option<TileChoice>)> = Vec::new();
    let mut has_part_rows = false;
    let mut own_priced_key: Option<f64> = None;
    let (own_err, own_tma) = match derive(req, 0) {
        Ok((plan, b_swizzle, own_splits)) => {
            let own_part = part_rows(&plan, b_swizzle);
            let own_tma = (plan.uses_tma, plan.b_uses_tma);
            if !part_rows_only {
                let Some(key) = price(&plan)? else {
                    return Ok((None, vec![None], false));
                };
                if !own_part {
                    own_priced_key = Some(key);
                }
            }
            if own_part == part_rows_only {
                let own_tag = if own_splits != req.requested_splits {
                    Some((req.requested_tile_m, req.requested_tile_n, req.requested_tile_k, 0, own_splits))
                } else {
                    None
                };
                derived.push((plan, own_tag));
            } else if !part_rows_only {
                has_part_rows = true;
            }
            (None, own_tma)
        }
        Err(err) => (Some(err), (false, false)),
    };

    let swapped_ab_eligible = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && reads.a.is_none()
        && reads.b.is_none()
        && !drain.elem_ops
        && crate::codegen::gemm::plan::blackwell_dense_swapped_ab_eligible(req, *facts, b_layout.1)
        && req.m <= 64;
    let wide_n_supported = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && reads.a.is_none()
        && reads.b.is_none()
        && crate::codegen::gemm::plan::blackwell_dense_wide_n_eligible(req, *facts, b_layout.1);
    let wide_n_auto = wide_n_supported && !drain.elem_ops && req.m >= 256 && req.n >= 384;
    let wasa_eligible = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && reads.a.is_none()
        && reads.b.is_none()
        && crate::codegen::gemm::plan::block_scaled_was_a_eligible(
            req, *facts, b_layout.0, b_layout.1,
        );
    let (m_default, n_step, n_cap, area_cap, smem_scale): (
        Vec<u32>,
        u32,
        u32,
        u64,
        u64,
    ) = if req.scale_mode.is_weight_only() {
        let n_step = if !part_rows_only && wo_prefer_n64 {
            has_part_rows = true;
            64
        } else {
            32
        };
        let n_cap = if req.requested_tile_n == 0 && req.n <= 64 && !req.epilogue.is_gated_packed() {
            64
        } else {
            128
        };
        if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
            // Blackwell `tcgen05` weight-only runs native `tcgen05.mma` at `tile_n ∈ {64, 128}`
            // (falling off `tcgen05` to `mma.sync` at `tile_n == 32`) with 32-column minimum TMEM
            // width; cap `tile_m` at the smallest power-of-two covering `m_per_g` so sparse
            // decode never pads 2x-8x zero rows without reducing tile count.
            let active_g = req.groups.min(req.m).max(1);
            let m_per_g = req.m.div_ceil(active_g);
            let ms = if m_per_g <= 16 {
                vec![16]
            } else if m_per_g <= 32 {
                vec![32]
            } else if m_per_g <= 64 {
                vec![32, 64]
            } else {
                vec![32, 64, 128]
            };
            (ms, n_step, n_cap, 128 * 128, 8)
        } else {
            (vec![16, 32, 64], n_step, n_cap, 128 * 128, 8)
        }
    } else {
        match facts.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            let mut ms = if wasa_eligible {
                vec![8, 16, 32, 64, 128]
            } else if swapped_ab_eligible {
                // Cover skinny `M <= 64` in one swapped-AB M-tile (keeping `cl=2` `64x256`
                // reachable at `M=33..64`) without slicing into smaller M-tiles that re-read B.
                let one_m = req.m.next_power_of_two().clamp(8, 64);
                if one_m < 64 { vec![one_m, 64, 128] } else { vec![64, 128] }
            } else {
                vec![64, 128]
            };
            if !underfilled_bw_2cta || part_rows_only {
                ms.push(256);
            } else {
                has_part_rows = true;
            }
            let n_step = if !part_rows_only && clean_dense_n64 {
                has_part_rows = true;
                64
            } else {
                8
            };
            (ms, n_step, 256, 256 * 256, 16)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            let can_cluster =
                crate::codegen::gemm::plan::hopper_cluster_ctas(req, *facts, 256) > 1;
            let mut ms = if matches!(req.kind, GemmKernelKind::Dense)
                && facts.supports_pingpong
                && (req.persistent || req.uses_clc)
                && req.m >= 128
            {
                vec![0, 64, 128]
            } else {
                vec![64, 128]
            };
            if can_cluster && req.requested_tile_m == 0 {
                if tile_rows >= 256 || part_rows_only {
                    ms.push(256);
                } else {
                    has_part_rows = true;
                }
            }
            (ms, 8, 256, 256 * 256, 8)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            let dense_wg2 = ampere_dense_clean;
            let area = if matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
                64 * 64
            } else if dense_wg2 {
                128 * 256
            } else if matches!(facts.family, NvidiaIsaFamily::BlackwellConsumerMmaTma) {
                192 * 128
            } else {
                128 * 128
            };
            let base_n_step = if req.epilogue.is_gated_packed() { 32 } else { 16 };
            let (ms, n_step) = if !part_rows_only && ampere_clean {
                has_part_rows = true;
                let ms = if dense_wg2 && req.m >= 64 && req.n >= 64 {
                    vec![64, 128, 192, 256]
                } else {
                    (32..=256).step_by(32).collect()
                };
                let ns = if req.requested_tile_n == 0 && b_layout.0 && out_n >= 64 {
                    64
                } else {
                    base_n_step
                };
                (ms, ns)
            } else {
                ((32..=256).step_by(32).collect(), base_n_step)
            };
            (ms, n_step, 256, area, 8)
        }
    }
    };
    let (a_num, a_den) = staged_operand_bits_bound(reads.a, dtype);
    let (b_num, b_den) = staged_operand_bits_bound(reads.b, dtype);
    let m_sides = if req.requested_tile_m > 0 { vec![req.requested_tile_m] } else { m_default };
    let sides = |asked: u32, step: u32, most: u64| {
        let (from, to, step) = if asked > 0 {
            (asked, asked, 1)
        } else {
            (step, most.min(u32::MAX.into()) as u32, step)
        };
        (from..=to).step_by(step as usize)
    };
    let deepest = |tile_m: u32, tile_n: u32| -> u64 {
        let den = u128::from(a_den) * u128::from(b_den);
        let bits_num = u128::from(tile_m) * u128::from(a_num) * u128::from(b_den)
            + u128::from(tile_n) * u128::from(b_num) * u128::from(a_den);
        if bits_num == 0 {
            return 0;
        }
        let max_k = (u128::from(facts.max_smem_bytes) * u128::from(smem_scale) * den) / bits_num;
        u64::try_from(max_k).unwrap_or(u64::MAX)
    };
    let ampere_tgmm_k64 = !part_rows_only
        && ampere_clean
        && req.kind.is_tgmm()
        && req.requested_tile_k == 0
        && red_k >= k64_ampere;
    let (k_step, ampere_pow2_k) = if req.scale_mode.is_weight_only() {
        (32, false)
    } else if !part_rows_only
        && hopper_or_blackwell
        && req.requested_tile_k == 0
        && red_k >= row_k
    {
        has_part_rows = true;
        (row_k, false)
    } else if !part_rows_only
        && ampere_clean
        && req.requested_tile_k == 0
        && red_k >= k64_ampere
    {
        has_part_rows = true;
        // Power-of-2 row widths (`>= 64 B`) use shift indexing and bank-conflict-free XOR swizzle;
        // unswizzled 1-stage Ampere TGMM stays at `64 B` (`tile_k = 32` BF16).
        (k64_ampere, !req.kind.is_tgmm())
    } else {
        (step_k, false)
    };
    for tile_m in m_sides {
        let eff_m = if tile_m == 0 { 64 } else { tile_m };
        let local_m = if matches!(facts.family, NvidiaIsaFamily::HopperWgmmaTma) {
            eff_m / crate::codegen::gemm::plan::hopper_cluster_ctas(req, *facts, eff_m)
        } else {
            eff_m
        };
        let wasa_tile = wasa_eligible && matches!(tile_m, 8 | 16 | 32 | 64);
        let wasa_fp4 = wasa_tile && req.dtype.is_block_scaled_fp4();
        let swapped_ab_tile = swapped_ab_eligible && matches!(tile_m, 8 | 16 | 32);
        let swapped_ab_m64 = swapped_ab_eligible && tile_m == 64;
        let clusters: &[u32] = if wasa_fp4 {
            if req.requested_tile_n == 256 { &[2] } else { &[1] }
        } else if wasa_tile {
            if tile_m == 8 { &[1] } else { &[1, 2] }
        } else if swapped_ab_tile {
            if tile_m == 8 {
                &[1]
            } else if tile_m == 16 {
                &[1, 2]
            } else {
                &[1, 2, 4]
            }
        } else if swapped_ab_m64
            || (matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                && tile_m == 128
                && matches!(req.kind, GemmKernelKind::Dense))
        {
            &[0, 2, 4]
        } else if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
            && tile_m == 256
            && matches!(req.kind, GemmKernelKind::Dense)
        {
            &[0, 4]
        } else if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
            && tile_m == 128
            && matches!(req.kind, GemmKernelKind::GroupedGmm)
            && reads.a.is_none()
            && reads.b.is_none()
        {
            &[0, 2]
        } else {
            &[0]
        };
        let wide_n_tile = wide_n_supported && tile_m == 256;
        let max_n = u64::from(n_cap).min(area_cap / u64::from(eff_m.max(1)));
        let req_wide_n = wide_n_tile && matches!(req.requested_tile_n, 384 | 512);
        if req.requested_tile_n > 0 && !req_wide_n && u64::from(req.requested_tile_n) > max_n {
            continue;
        }
        let n_iter: Vec<u32> = if wasa_fp4 {
            if req.requested_tile_n > 0 {
                vec![req.requested_tile_n]
            } else {
                vec![128]
            }
        } else if wasa_tile || swapped_ab_tile {
            if req.requested_tile_n > 0 {
                vec![req.requested_tile_n]
            } else if tile_m == 8 {
                vec![128]
            } else {
                vec![128, 256]
            }
        } else if req_wide_n {
            vec![req.requested_tile_n]
        } else {
            let mut ns: Vec<u32> = sides(req.requested_tile_n, n_step, max_n).collect();
            if wide_n_auto && tile_m == 256 && req.requested_tile_n == 0 {
                ns.push(384);
                if req.n >= 512 {
                    ns.push(512);
                }
            }
            ns
        };
        for tile_n in n_iter {
            for &cl in clusters {
                if (wasa_tile || swapped_ab_tile)
                    && ((cl == 1 && tile_n != 128) || (cl == 2 && tile_n != 256))
                {
                    continue;
                }
                if swapped_ab_m64 && cl == 2 && tile_n != 256 {
                    continue;
                }
                let is_bw_2cta = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                    && (cl >= 2 || eff_m == 256);
                let (smem_m, smem_n) = if is_bw_2cta {
                    (eff_m / 2, tile_n / 2)
                } else {
                    (local_m, tile_n)
                };
                let max_k = if req.scale_mode.is_weight_only() {
                    if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) { 128 } else { 64 }
                } else {
                    deepest(smem_m, smem_n)
                };
                let k_iter: Vec<u32> = if req.scale_mode.is_weight_only()
                    && matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                {
                    // `weight_only_tcgen05_pick_k` jointly selects `(tile_k, stages, ep_rows,
                    // packed_stages)` for SMEM residency; keep `requested_tile_k` verbatim (`0` = auto).
                    vec![req.requested_tile_k]
                } else if wasa_tile {
                    if req.requested_tile_k > 0 {
                        vec![req.requested_tile_k]
                    } else if req.dtype.is_block_scaled_fp4() {
                        vec![128, 256, 512]
                    } else {
                        vec![128, 256]
                    }
                } else if swapped_ab_tile || (swapped_ab_m64 && cl == 2) {
                    if req.requested_tile_k > 0 {
                        vec![req.requested_tile_k]
                    } else if matches!(req.dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2) {
                        vec![0, 256]
                    } else if matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) {
                        vec![0, 128]
                    } else if matches!(req.dtype, MmaDType::Tf32) {
                        vec![0, 64]
                    } else {
                        vec![0]
                    }
                } else if ampere_tgmm_k64 {
                    if u64::from(k_step) <= max_k { vec![k_step] } else { Vec::new() }
                } else if ampere_pow2_k {
                    let mut ks = Vec::new();
                    let mut k = k_step;
                    while u64::from(k) <= max_k && k > 0 {
                        ks.push(k);
                        k = k.saturating_mul(2);
                    }
                    ks
                } else {
                    sides(req.requested_tile_k, k_step, max_k).collect()
                };
                for tile_k in k_iter {
                    let asked = GemmPlanRequest {
                        requested_tile_m: tile_m,
                        requested_tile_n: tile_n,
                        requested_tile_k: tile_k,
                        ..req
                    };
                    let (plan, b_swizzle, chosen_splits) = match derive(asked, cl) {
                        Ok(v) => v,
                        // `raw_stage` strictly increases with `tile_k` for fixed `(tile_m, tile_n)`;
                        // once a `tile_k` exceeds SMEM, no larger `tile_k` can fit.
                        Err(GemmPlanError::SmemBudgetExceeded) if req.requested_tile_k == 0 => break,
                        Err(_) => continue,
                    };
                    if !crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(asked, plan)
                        && ((own_tma.0 && !plan.uses_tma) || (own_tma.1 && !plan.b_uses_tma))
                    {
                        continue;
                    }
                    // `clusters` excludes 2-CTA Layout B on hooked `GroupedGmm` (`reads.a`/`b`);
                    // reject `plan_gemm_rows_cluster`'s SMEM-overflow fallback into `cl = 2`.
                    if cl == 0
                        && tile_m == 128
                        && plan.uses_cta_group_2
                        && matches!(req.kind, GemmKernelKind::GroupedGmm)
                        && (reads.a.is_some() || reads.b.is_some())
                    {
                        continue;
                    }
                    let is_part = part_rows(&plan, b_swizzle);
                    if is_part != part_rows_only {
                        if !part_rows_only {
                            has_part_rows = true;
                        }
                        continue;
                    }
                    derived.push((plan, Some((tile_m, tile_n, tile_k, cl, chosen_splits))));
                    // When dense Split-K activates automatically (`splits > 1`), also compete the
                    // unsplit (`requested_splits = 1`) variant on the same tile so CM02 weighs
                    // zeroing-launch + atomic reduction overhead directly against wave savings.
                    if req.requested_splits == 0
                        && req.kind.is_dense()
                        && finish.is_none()
                        && plan.splits > 1
                    {
                        let unsplit_asked = GemmPlanRequest { requested_splits: 1, ..asked };
                        if let Ok((unsplit, b_swz_u, _)) = derive(unsplit_asked, cl)
                            && (!own_tma.0 || unsplit.uses_tma)
                            && (!own_tma.1 || unsplit.b_uses_tma)
                            && part_rows(&unsplit, b_swz_u) == part_rows_only
                        {
                            derived.push((unsplit, Some((tile_m, tile_n, tile_k, cl, 1))));
                        }
                    }
                }
            }
        }
    }

    // For split-pair searches (`finish.is_some()`), `plan_pair` discards any result with
    // `splits <= 1`. If zero candidates in this pass split K, their relative rank cannot change
    // the outcome (any admitted tile has `splits == 1` -> `plan_pair` returns `None`; if none are
    // admitted, `cheapest_gemm_launch` falls back to `part_rows`), so skip GBDT scoring entirely.
    if finish.is_some() && !derived.iter().any(|(plan, _)| plan.splits > 1) {
        let tiles = derived.into_iter().map(|(_, tile)| tile).collect();
        return Ok((own_err, tiles, has_part_rows));
    }

    let score_slice = |slice: &[(GemmLaunchPlan, Option<TileChoice>)]|
     -> Result<Vec<ScoredTile>, GemmPlanError> {
        let mut local = Vec::with_capacity(slice.len());
        for &(ref plan, tile) in slice {
            let key = if tile.is_none() {
                if let Some(k) = own_priced_key {
                    Some(k)
                } else {
                    price(plan)?
                }
            } else {
                price(plan)?
            };
            if let Some(k) = key {
                local.push((k, walk(plan), tile));
            }
        }
        Ok(local)
    };

    #[cfg(not(miri))]
    let mut scored: Vec<ScoredTile> = {
        use std::sync::atomic::{AtomicBool, Ordering};
        static RANK_PAR_ACTIVE: AtomicBool = AtomicBool::new(false);
        let workers = if derived.len() >= 64 {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(derived.len())
        } else {
            1
        };
        if workers > 1
            && RANK_PAR_ACTIVE
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            struct ResetGuard<'a>(&'a AtomicBool);
            impl Drop for ResetGuard<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _guard = ResetGuard(&RANK_PAR_ACTIVE);
            let chunk_size = derived.len().div_ceil(workers);
            let score_slice_ref = &score_slice;
            let context = PlanningContext::current();
            let context = &context;
            let parts: Vec<Result<Vec<ScoredTile>, GemmPlanError>> =
                std::thread::scope(|scope| {
                    let handles: Vec<_> = derived
                        .chunks(chunk_size)
                        .map(|chunk| scope.spawn(move || context.run(|| score_slice_ref(chunk))))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("rank_dense_gemm_tiles worker panicked"))
                        .collect()
                });
            let mut all = Vec::with_capacity(derived.len());
            for part in parts {
                all.extend(part?);
            }
            all
        } else {
            score_slice(&derived)?
        }
    };
    #[cfg(miri)]
    let mut scored: Vec<ScoredTile> = score_slice(&derived)?;

    scored.sort_by(tile_order);
    let tiles = scored.into_iter().map(|(_, _, tile)| tile).collect();
    Ok((own_err, tiles, has_part_rows))
}

fn rank_dense_gemm_tiles(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
    b_layout: (bool, u8),
    reads_hooks: (GemmReads, OperandReadHooks<'_>),
    drain: DrainMode,
    finish: Option<(GemmPlanRequest, bool)>,
) -> Result<RankedGemmTiles, GemmPlanError> {
    let (own_err, tiles, has_part_rows) =
        rank_dense_gemm_tiles_pass(req, facts, b_layout, reads_hooks, drain, finish, false)?;
    Ok(RankedGemmTiles {
        own_err,
        tiles,
        has_part_rows,
        part_rows: OnceLock::new(),
    })
}

/// `req` with the tile whose plan has the lowest CM02 rank key among legal plans accepted by
/// `derive_gemm_plan_for_layout` and `admit`. Sides that `req` states stay; at the same rank key the
/// deeper ring, then the fewer K steps, then the planner's own tile ranks first (also returned
/// directly when all three tile sides are pinned or when the kind has no CM02 price). The planner's or `admit`'s error stands when no legal
/// admitted tile exists.
pub fn cheapest_gemm_request_for_layout_hooked(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
    b_layout: (bool, u8),
    reads: GemmReads,
    read_hooks: OperandReadHooks<'_>,
    admit: impl Fn(&GemmLaunchPlan, Option<SwizzleMode>) -> Result<(), GemmPlanError>,
) -> Result<(GemmPlanRequest, GemmLaunchPlan, Option<SwizzleMode>), GemmPlanError> {
    cheapest_gemm_launch(req, facts, b_layout, reads, read_hooks, DrainMode::default(), None, admit)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cheapest_gemm_launch(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
    b_layout: (bool, u8),
    reads: GemmReads,
    read_hooks: OperandReadHooks<'_>,
    drain: DrainMode,
    finish: Option<(GemmPlanRequest, bool)>,
    admit: impl Fn(&GemmLaunchPlan, Option<SwizzleMode>) -> Result<(), GemmPlanError>,
) -> Result<(GemmPlanRequest, GemmLaunchPlan, Option<SwizzleMode>), GemmPlanError> {
    let pair = match finish {
        None => drain.pair,
        Some((_, false)) => PairMode::Atomic,
        Some((_, true)) => PairMode::Ordered,
    };
    let drain = DrainMode { pair, b_parted: b_layout.1 == 2, ..drain };
    if !matches!(
        req.kind,
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
    ) || (req.requested_tile_m > 0 && req.requested_tile_n > 0 && req.requested_tile_k > 0)
    {
        let selected = PlanningContext::cluster();
        let tile = |cluster| derive_gemm_tile_for_mode(req, facts, b_layout, reads, drain, cluster);
        let (asked, plan, swz) = match selected {
            None => tile(0)?,
            Some(cluster) => match tile(0) {
                Ok(t) if t.1.cluster_ctas == cluster => t,
                _ => {
                    let exact = tile(cluster)?;
                    if exact.1.cluster_ctas != cluster {
                        return Err(GemmPlanError::TileUnsupportedOnFamily);
                    }
                    exact
                }
            },
        };
        admit(&plan, swz)?;
        return Ok((asked, plan, swz));
    }

    let cache_key: DenseGemmCacheKey =
        (PlanningContext::cache_id(), req, finish, *facts, b_layout, reads, read_hooks.cache_key(), drain);
    let ranked = dense_gemm_rank_cache().get_or_try_insert_with(cache_key, || {
        rank_dense_gemm_tiles(req, facts, b_layout, (reads, read_hooks), drain, finish)
    })?;

    let mut own_admit_err: Option<GemmPlanError> = None;
    let count = finalist_count(facts);
    let mut try_tiles = |tiles: &[Option<TileChoice>]| {
        let mut admitted = Vec::new();
        for &tile in tiles {
            let (asked, cl) = match tile {
                None => (req, 0),
                Some((tm, tn, tk, cl, sp)) => (
                    GemmPlanRequest {
                        requested_tile_m: tm,
                        requested_tile_n: tn,
                        requested_tile_k: tk,
                        requested_splits: if sp > 0 { sp } else { req.requested_splits },
                        ..req
                    },
                    cl,
                ),
            };
            let Ok((eff, plan, swz)) =
                derive_gemm_tile_for_mode(asked, facts, b_layout, reads, drain, cl)
            else {
                continue;
            };
            match admit(&plan, swz) {
                Ok(()) => {
                    if count == 1 {
                        return Ok(Some((eff, plan, swz)));
                    }
                    if !admitted.iter().any(|&(_, p, _)| p == plan) {
                        admitted.push((eff, plan, swz));
                    }
                    if admitted.len() == count {
                        break;
                    }
                }
                Err(err) if tile.is_none() => own_admit_err = Some(err),
                Err(_) => {}
            }
        }
        select_tile(&admitted, |(_, plan, _)| {
            let hooks = Hooks { a: read_hooks.a, b: read_hooks.b, epilogue: None };
            let unable = || GemmPlanError::Legalize(IsaLegalityError::CatalogFactUnavailable);
            let pricing_request = finish.as_ref().map_or(&req, |(r, _)| r);
            let ProductPrice { product: mut item, setup, auxiliary } = product_price_slices(
                pricing_request, plan, facts, (b_layout.0, 1), (reads, hooks), drain, true,
                |sku, _, launches, analytic| finalist(sku, "gemm", launches, analytic,
                    vec![req.groups, req.m, req.n, req.k],
                    vec![plan.tile_m, plan.tile_n, plan.tile_k, plan.cluster_ctas,
                        plan.splits, plan.stages],
                ),
            )?.ok_or_else(unable)?;
            if setup > 0.0 {
                let sigma = item.prior.log_sigma;
                item.prior = rime_facts::bounds::ResidualEstimate::from_lognormal(
                    item.prior.physics_seconds + setup,
                    (item.prior.mu_seconds + setup).ln() - 0.5 * sigma * sigma,
                    sigma,
                ).map_err(|_| unable())?;
            }
            item.auxiliary = auxiliary;
            item.fingerprint = Some(product_fingerprint(pricing_request, plan, facts, b_layout.0, reads, read_hooks, drain));
            Ok(item)
        }, |_| GemmPlanError::Legalize(IsaLegalityError::CatalogFactUnavailable))
        .map(|chosen| chosen.map(|(tile, _)| tile))
    };
    if let Some(found) = try_tiles(&ranked.tiles)? {
        return Ok(found);
    }
    if ranked.has_part_rows {
        let fallback = ranked
            .part_rows
            .get_or_init(|| {
                rank_dense_gemm_tiles_pass(
                    req,
                    facts,
                    b_layout,
                    (reads, read_hooks),
                    drain,
                    finish,
                    true,
                )
                .map(|(_, tiles, _)| tiles)
            })
            .as_ref()
            .map_err(|e| *e)?;
        if let Some(found) = try_tiles(fallback)? {
            return Ok(found);
        }
    }
    Err(own_admit_err
        .or(ranked.own_err)
        .unwrap_or(GemmPlanError::TileUnsupportedOnFamily))
}

pub fn cheapest_gemm_request_for_layout(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
    b_layout: (bool, u8),
    reads: GemmReads,
    admit: impl Fn(&GemmLaunchPlan, Option<SwizzleMode>) -> Result<(), GemmPlanError>,
) -> Result<(GemmPlanRequest, GemmLaunchPlan, Option<SwizzleMode>), GemmPlanError> {
    cheapest_gemm_request_for_layout_hooked(req, facts, b_layout, reads, OperandReadHooks::NONE, admit)
}

/// `req` with the tile whose plan has the lowest rank key, of those the planner allows. Sides that `req` states stay, and
/// ties rank as `cheapest_gemm_request_for_layout` ranks them; the planner's own tile answers for kinds that have no price. The
/// planner's error stands only where no tile is legal.
pub fn cheapest_gemm_request(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
) -> Result<GemmPlanRequest, GemmPlanError> {
    cheapest_gemm_request_for_layout(req, facts, (false, 1), GemmReads::NONE, |plan, _| {
        let cta_group = if plan.uses_cta_group_2 { 2 } else { 1 };
        if crate::codegen::gemm::plan::blackwell_is_layout_b(
            plan.exec_family(),
            plan.tile_m,
            cta_group,
        ) || plan.blackwell_a_mcast_peers() > 1
        {
            Err(GemmPlanError::TileUnsupportedOnFamily)
        } else {
            Ok(())
        }
    })
    .map(|(asked, _, _)| asked)
}

/// The tiles of keys each tile of `block_q` queries of a prefill forward walks, as its kernel bounds them: all keys, those
/// up to its last query, or those of its window.
fn prefill_key_tiles(req: &AttentionPlanRequest, block_q: u32, block_kv: u32) -> Vec<u64> {
    let (seq_q, seq_kv, block_q, block_kv) =
        (u64::from(req.seq_q), u64::from(req.seq_kv), u64::from(block_q), u64::from(block_kv));
    (0..seq_q.div_ceil(block_q))
        .map(|tile| {
            let first = tile * block_q;
            let (start, end) = match req.mask {
                AttentionMask::Full => (0, seq_kv),
                AttentionMask::Causal => (0, seq_kv.min(first + block_q)),
                AttentionMask::SlidingWindow { window_size } => {
                    let start = (first + 1).saturating_sub(u64::from(window_size)) / block_kv * block_kv;
                    (start, seq_kv.min(first + block_q))
                }
            };
            end.saturating_sub(start).div_ceil(block_kv)
        })
        .collect()
}

/// Surface traits that affect emitted attention kernel work and CM02 ranking.
/// Carried in both the work model and the prefill rank cache key so distinct codegen paths
/// (Hopper `two_walk_wide`, FP32 `precision="highest"` 3-part TF32 split products, and backward `gqa_splits`)
/// never share quotes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AttentionCostSurface {
    pub has_spans: bool,
    /// Start/end ranges scanned for each query by a key-stationary CTA.
    pub span_runs: u32,
    /// A deterministic delta takes tickets in the key-stationary walk.
    pub ordered_delta: bool,
    pub has_dropout: bool,
    pub split_products: bool,
    /// Query-walking backward GQA split factor (`0` or `1` = unsplit; `> 1` divides `gqa_ratio`).
    pub gqa_splits: u32,
    /// Forward writes `O` in `req.dtype` (`bf16`/`f16`) instead of `f32` (`AttentionSurface::narrow_output`).
    pub narrow_output: bool,
    /// Direct decode surface permits Blackwell persistent batch-strided execution when tile geometry fits.
    pub persistent_decode: bool,
    /// Forward/backward carries packed `spans.bits` bitmasks.
    pub has_key_bits: bool,
    /// Forward/backward carries per-key document/validity `spans.ids`.
    pub has_key_ids: bool,
    /// Surface satisfies `attention::supports_fwd_sparse_meta_surface` (single-run `spans.bits`, no dropout/bias/fill/etc.).
    pub sparse_meta_surface: bool,
    /// Forward carries a fused query prologue (`surface.query_prologue.is_some()`).
    pub has_query_prologue: bool,
    /// Forward walks keys twice for rounded probability quantization (`surface.rounds.is_some()`).
    pub has_rounds: bool,
    /// Forward carries a fill tail (`surface.fill`).
    pub has_fill: bool,
    /// Backward carries key-side RoPE pullback (`surface.rope_pullback.is_some_and(|b| b.key)`),
    /// enabling Hopper `two_walk_wide` SMEM-staged `dK` (`red.global.add.v4.f32`).
    pub has_key_rope: bool,
    /// Forward carries surface features beyond plain/causal/window/softcap/narrow_output that opt out of
    /// the `sm_80` 4-warp 2-fragment split K-then-V fast path (`attention::mma_sync_fwd_surface_ok`).
    pub has_mma_sync_surface_extras: bool,
    /// Backward carries surface features that opt out of the `sm_80` 2-fragment Q-stationary fast path
    /// (`attention::bwd::mma_sync_bwd_q2f_surface_ok`).
    pub has_mma_sync_bwd_q2f_extras: bool,
    /// Caller-side backward contract omits `dQ_zeros` (`attention::caller_two_passes`), so a one-pass
    /// atomic-`dQ` launch declares `zeroed_ret_indices[0]` and pays a pre-launch `dQ` zero-fill.
    pub caller_two_passes: bool,
    /// Surface carries bias/deterministic/rope/sinks disallowed on `Tcgen05KeysFirst` backward.
    pub has_keys_first_disallowed: bool,
    /// Surface carries single-run `spans.bits` (no `ids`/`fill`/`output_only`) eligible for `Tcgen05PairedKeys64`.
    pub has_pk64_sparse_bits: bool,
    /// Surface carries bias/deterministic/sinks (or `rope_pullback` with `gqa_splits > 1`) disallowed on two-pass `Tcgen05PairedKeys64`.
    pub has_pk64_disallowed: bool,
    /// Backward requests deterministic accumulation (`surface.deterministic`), disabling causal CTA grid remap.
    pub has_deterministic: bool,
    /// Surface carries features disallowed on warp-specialized 2-WG (`256t`, `dO`-in-TMEM `3K+2V`) `BackwardDq`.
    pub has_ws_dq_disallowed: bool,
    /// Query heads packed into each `block_q` tile on prefill (`0` or `1` = unpacked; `> 1` divides `gqa_ratio`).
    pub packed_heads: u32,
}

impl AttentionCostSurface {
    /// Projects an `AttentionSurface` into cost-model flags using the emitter's exact surface eligibility predicates.
    pub fn from_surface(surface: &crate::codegen::attention::AttentionSurface, dtype: MmaDType, gqa_splits: u32) -> Self {
        Self {
            has_spans: surface.spans.is_some(),
            span_runs: surface.spans.map_or(0, |s| s.runs),
            ordered_delta: surface.deterministic && surface.delta,
            has_dropout: surface.dropout.is_some(),
            split_products: surface.highest && dtype == MmaDType::Tf32,
            gqa_splits,
            narrow_output: surface.narrow_output || surface.cache.is_some_and(|c| !c.partials),
            persistent_decode: false,
            has_key_bits: surface.spans.is_some_and(|s| s.bits),
            has_key_ids: surface.spans.is_some_and(|s| s.ids),
            sparse_meta_surface: crate::codegen::attention::supports_fwd_sparse_meta_surface(surface),
            has_query_prologue: surface.query_prologue.is_some(),
            has_rounds: surface.rounds.is_some(),
            has_fill: surface.fill,
            has_key_rope: surface.rope_pullback.is_some_and(|b| b.key),
            has_mma_sync_surface_extras: !crate::codegen::attention::mma_sync_fwd_surface_ok(surface),
            has_mma_sync_bwd_q2f_extras: !crate::codegen::attention::bwd::mma_sync_bwd_q2f_surface_ok(surface),
            caller_two_passes: crate::codegen::attention::caller_two_passes(surface),
            has_keys_first_disallowed: crate::codegen::attention::bwd::blackwell_bwd_keys_first_surface_disallowed(surface),
            has_pk64_sparse_bits: crate::codegen::attention::bwd::blackwell_bwd_paired_keys64_sparse_bits_surface(surface),
            has_pk64_disallowed: crate::codegen::attention::bwd::blackwell_bwd_paired_keys64_surface_disallowed(
                surface,
                gqa_splits.max(1),
            ),
            has_deterministic: surface.deterministic,
            has_ws_dq_disallowed: crate::codegen::attention::bwd::blackwell_ws_dq_surface_disallowed(surface),
            packed_heads: 0,
        }
    }

    /// Sets prefill packed query heads, normalizing `<= 1` to `0` so unpacked surfaces share one rank-cache key.
    pub const fn with_packed_heads(self, packed_heads: u32) -> Self {
        Self { packed_heads: if packed_heads > 1 { packed_heads } else { 0 }, ..self }
    }
}

/// Per-warp Q fragment count (`Some(2)` for `128x128 D64` / `128x64 D128`, `Some(1)` for `128x64`/`64x64 D256`)
/// when `req`/`plan`/`surface` runs the Ampere/Ada single-stage split K-then-V forward kernel.
fn mma_sync_fwd_split_kv_frags(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    surface: AttentionCostSurface,
) -> Option<u32> {
    if !(matches!(req.kind, AttentionScheduleKind::PrefillForward)
        && !req.values_in_key
        && req.staged_key_bytes == 0
        && !surface.has_mma_sync_surface_extras)
    {
        return None;
    }
    crate::codegen::attention::mma_sync_fwd_split_kv_frags(
        plan.family,
        req.dtype,
        plan.block_q,
        plan.block_kv,
        req.head_dim,
        plan.head_dim,
        req.value_dim,
        plan.value_dim,
        plan.stages,
        plan.cluster_ctas,
        plan.uses_cta_group_2,
        plan.gqa_group_tile,
        plan.kv_splits,
        value_parts(false, plan.value_dim),
    )
}

/// Derived peak live registers per thread and 256-reg/warp residency cap for `mma.sync` attention kernels.
fn mma_sync_live_regs_and_cap(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    is_bwd: bool,
    threads: u32,
    facts: &NvidiaTargetFacts,
) -> (u32, u32) {
    if !matches!(plan.family, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma) {
        return (0, u32::MAX);
    }
    let warps = (threads / 32).max(1);
    let raw_live = if is_bwd {
        let walks_keys = crate::codegen::attention::plan::backward_walks_keys(true, req.makes);
        let q_rows = (plan.block_q / 16).max(1);
        let q_cols = (warps / q_rows).max(1);
        let kv_rows = if walks_keys { q_rows } else { (plan.block_kv / 16).max(1) };
        let kv_cols = (warps / kv_rows).max(1);
        let s_one = ((plan.block_kv / q_cols) / 8).max(1) * 4;
        let grads = if walks_keys {
            ((plan.head_dim / q_cols) / 8).max(1) * 4
        } else {
            ((plan.head_dim / kv_cols) / 8).max(1) * 4 + ((plan.value_dim / kv_cols) / 8).max(1) * 4
        };
        let split_sdp = !walks_keys
            && req.makes.key_grads
            && matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16)
            && (grads + 2 * s_one > 128);
        let s_dp = if split_sdp { s_one } else { 2 * s_one };
        s_dp + grads + 48
    } else {
        let m_frags = if plan.block_q == 128 && threads == 128 { 2 } else { 1 };
        let part = value_part(false, plan.value_dim);
        let o_regs = m_frags * (part / 8).max(1) * 4;
        let s_regs = m_frags * (plan.block_kv / 8).max(1) * 4;
        // In 2-frag split-KV (`m_frags == 2`), `%f_s` dies into `%r_p` before `%f_t` runs,
        // so `s_regs` and `p_regs` never overlap at peak live registers.
        let base_overhead = if m_frags == 2 { 32 } else { 40 };
        o_regs + s_regs + base_overhead
    };
    let live = crate::codegen::ir::align_up(raw_live, 8).min(facts.thread_registers);
    let warp_regs = crate::codegen::ir::align_up(live.saturating_mul(32), 256);
    let cta_regs = u64::from(warps).saturating_mul(u64::from(warp_regs));
    let cap = u64::from(facts.block_registers)
        .checked_div(cta_regs)
        .map_or(u32::MAX, |v| v.min(u64::from(u32::MAX)) as u32);
    (live, cap)
}

/// Resident CTAs per SM for an attention launch bounded by threads, shared memory (including hardware reservation),
/// and Blackwell tensor memory columns.
pub fn attention_cta_resident(
    threads_per_block: u32,
    smem_bytes: u32,
    tmem_columns: u32,
    facts: &NvidiaTargetFacts,
) -> u32 {
    let by_threads = facts.resident_threads / threads_per_block.max(1);
    let cta_smem = u64::from(smem_bytes) + u64::from(facts.reserved_smem_per_cta);
    let by_memory = u64::from(facts.smem_per_sm)
        .checked_div(cta_smem)
        .map_or(u32::MAX, |v| v.min(u64::from(u32::MAX)) as u32);
    let by_tmem = facts.max_tmem_columns.checked_div(tmem_columns).unwrap_or(u32::MAX);
    by_threads.min(by_memory).min(by_tmem).max(1)
}

fn forward_most_tiles(req: &AttentionPlanRequest, plan: &AttentionLaunchPlan) -> u32 {
    let is_decode = matches!(req.kind, AttentionScheduleKind::DecodeDirect | AttentionScheduleKind::DecodeSplitKv);
    let packed = plan.gqa_group_tile.max(1);
    let tile_tokens = (plan.block_q / packed).max(1);
    if is_decode {
        crate::codegen::attention::cached_most_tiles(req.mask, tile_tokens, plan.block_kv, plan.kv_splits)
    } else {
        max_walked_tiles_for_mask(true, req.mask, tile_tokens, plan.block_kv, 1)
    }
}

/// Total 32-bit registers consumed by one Hopper `setmaxnreg` warp-specialized CTA
/// (`1` producer WG + `total_wgs - 1` consumer WGs, clamped to `[2, 8]` WGs).
pub(crate) fn hopper_setmaxnreg_cta_regs(total_wgs: u32) -> u64 {
    let n_wgs = total_wgs.clamp(2, 8);
    let (prod_r, cons_r) = crate::codegen::ir::hopper_setmaxnreg_budgets(n_wgs, 1);
    128u64 * (u64::from(prod_r) + u64::from(n_wgs - 1) * u64::from(cons_r))
}

/// Register-file residency cap for Hopper `setmaxnreg` warp-specialized attention CTAs.
fn hopper_setmaxnreg_resident_cap(facts: &NvidiaTargetFacts, threads: u32) -> u32 {
    if !matches!(facts.family, NvidiaIsaFamily::HopperWgmmaTma) {
        return u32::MAX;
    }
    let cta_regs = hopper_setmaxnreg_cta_regs(threads / 128);
    u64::from(facts.block_registers)
        .checked_div(cta_regs)
        .map_or(1, |v| v.min(u64::from(u32::MAX)) as u32)
}

fn blackwell_fwd_reg_resident_cap(
    facts: &NvidiaTargetFacts,
    plan: &AttentionLaunchPlan,
    persistent: bool,
    consumers: u32,
    threads: u32,
    smem_bytes: u32,
) -> u32 {
    if !matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        return u32::MAX;
    }
    // 2-CTA pairs (`uses_cta_group_2`) and unpromoted 192-thread CTAs emit `.minnctapersm 1` (1 CTA/SM). Only `setmaxnreg`-budgeted 256-thread CTAs
    // (`(40, 208)`) sustain 2 CTAs/SM.
    if plan.uses_cta_group_2 {
        return 1;
    }
    let two_cta = crate::codegen::attention::blackwell_fwd_two_cta_resident(
        *facts,
        1,
        persistent,
        plan.block_kv,
        consumers,
        threads,
        plan.tmem_columns,
        smem_bytes,
    );
    let Some((prod_r, cons_r)) =
        crate::codegen::attention::blackwell_fwd_setmaxnreg(persistent, two_cta, consumers, threads)
    else {
        // Unpromoted 192-thread CTAs with `block_kv > 64` hold >=96..128 live score regs + O + scalars
        // (~180-220 regs/thread -> `192 * 180 > 32,768` -> 1 CTA/SM), whereas `block_kv <= 64` 4-CTA-capable
        // tiles (e.g. `128x64 D=64 st=2`, clamped `DecodeSplitKv`) retain their SMEM/TMEM residency.
        return if plan.block_kv > 64 { 1 } else { u32::MAX };
    };
    let cta_regs = 128u64 * (u64::from(prod_r) + u64::from(consumers) * u64::from(cons_r));
    u64::from(facts.block_registers)
        .checked_div(cta_regs)
        .map_or(1, |v| v.min(u64::from(u32::MAX)) as u32)
}

/// Exact greedy min-load (LPT) dispatch of `count` identical jobs of weight `w` onto `loads`
/// without any job-count cutoff: binary-searches the exact water-level `T` where every SM below `T`
/// jumps by `ceil((T - load) / w)` steps of `w` into `[T, T + w)`, then assigns the remaining
/// `count - used` jobs to SMs sitting at `T`. Bit-exact to popping the min-heap `count` times.
fn dispatch_identical_lpt(loads: &mut [u128], w: u128, count: u64) {
    if count == 0 || w == 0 || loads.is_empty() {
        return;
    }
    if count <= 4 {
        for _ in 0..count {
            if let Some(slot) = loads.iter_mut().min() {
                *slot += w;
            }
        }
        return;
    }
    let count128 = u128::from(count);
    let min_l = loads.iter().copied().min().unwrap_or(0);
    let need = |t: u128, loads: &[u128]| -> u128 {
        let mut total = 0u128;
        for &l in loads {
            if l < t {
                total = total.saturating_add((t - l).div_ceil(w));
                if total > count128 {
                    return total;
                }
            }
        }
        total
    };
    let mut lo = min_l;
    let mut hi = min_l.saturating_add(count128.saturating_mul(w)).saturating_add(1);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if need(mid, loads) <= count128 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut used = 0u128;
    for l in loads.iter_mut() {
        if *l < lo {
            let steps = (lo - *l).div_ceil(w);
            *l += steps * w;
            used += steps;
        }
    }
    let mut rem = count128 - used;
    for l in loads.iter_mut() {
        if rem == 0 {
            break;
        }
        if *l == lo {
            *l += w;
            rem -= 1;
        }
    }
    debug_assert_eq!(rem, 0);
}

/// Band width (in head copies) of Ampere's L2-banded causal KV-stationary remap (`bwd.rs:13996-14011`):
/// single global band when `total_ctas <= 256`, else `max(128 / n_kv, 1).min(copies)` heads per band.
fn ampere_bwd_causal_band_heads(n_kv: u64, copies: u64) -> u64 {
    let n = n_kv.max(1);
    let c = copies.max(1);
    if n.saturating_mul(c) <= 256 {
        c
    } else {
        (128 / n).max(1).min(c)
    }
}

/// Derived longest-first causal multi-wave metrics from the actual tile-length distribution `tiles`
/// emitted in head bands `bands` (`CausalBandPartition` matching `emit_causal_tile_outer_remap_banded`
/// or `CausalBandPartition::uniform(ampere_bwd_causal_band_heads(...))`) across `wave_slots = sms * resident`:
/// - `chain_tiles`: mean per-wave maximum `(tile * scale).div_ceil(turns_div)` across hardware waves;
/// - `tail_imbalance`: `Some(peak_sm / mean_sm)` (`>= 1.0`) on remapped non-uniform (`max_t > min_t`)
///   multi-wave launches under exact greedy min-load SM dispatch in emitted band order (no cutoff).
///   Returns `None` for uniform, single-wave, or unremapped launches.
fn causal_wave_schedule(
    tiles: &[u64],
    copies_per_tile: u64,
    bands: CausalBandPartition,
    wave_slots: u64,
    sms: u64,
    scale: u64,
    turns_div: u64,
) -> (f64, Option<f64>) {
    if tiles.is_empty() {
        return (0.0, None);
    }
    let div = turns_div.max(1);
    let max_t = tiles.iter().copied().max().unwrap_or(0);
    let min_t = tiles.iter().copied().min().unwrap_or(0);
    let copies = copies_per_tile.max(1);
    let n_tiles = tiles.len() as u64;
    let total_progs = n_tiles.saturating_mul(copies);
    if max_t == min_t || wave_slots == 0 || total_progs <= wave_slots {
        return (max_t.saturating_mul(scale).div_ceil(div) as f64, None);
    }
    let mut desc: Vec<u64> = tiles.to_vec();
    desc.sort_unstable_by(|a, b| b.cmp(a));
    let hi_w = bands.hi_copies.clamp(1, copies);
    let lo_w = bands.lo_copies.clamp(1, copies);
    let hi_cnt = bands.hi_bands.min(copies / hi_w);
    let split_copies = hi_cnt.saturating_mul(hi_w);
    let hi_band_progs = hi_w.saturating_mul(n_tiles);
    let split_progs = hi_cnt.saturating_mul(hi_band_progs);
    let lo_band_progs = lo_w.saturating_mul(n_tiles);
    let locate = |idx: u64| -> (u64, u64, u64) {
        if idx < split_progs {
            let b = idx / hi_band_progs;
            (b, idx % hi_band_progs, hi_w)
        } else {
            let adj = idx - split_progs;
            let b2 = adj / lo_band_progs;
            let base_c = split_copies.saturating_add(b2.saturating_mul(lo_w));
            let cur_h = lo_w.min(copies.saturating_sub(base_c)).max(1);
            (hi_cnt + b2, adj % lo_band_progs, cur_h)
        }
    };
    let waves = total_progs.div_ceil(wave_slots);
    let mut sum = 0u128;
    for w in 0..waves {
        let start = w.saturating_mul(wave_slots);
        let end = start.saturating_add(wave_slots).min(total_progs);
        let (start_band, in_band, cur_h) = locate(start);
        let (end_band, _, _) = locate(end - 1);
        let wave_max = if start_band == end_band {
            let tile_idx = (in_band / cur_h) as usize;
            desc[tile_idx.min(desc.len() - 1)]
        } else {
            // Crossing a band boundary includes the start of the next band (`desc[0] == max_t`).
            desc[0]
        };
        sum += u128::from(wave_max.saturating_mul(scale).div_ceil(div));
    }
    let chain_tiles = (sum as f64) / (waves as f64);
    let imbalance = if sms > 0 {
        let total_work: u128 = desc.iter().map(|&t| u128::from(t)).sum::<u128>() * u128::from(copies);
        if total_work == 0 {
            None
        } else {
            let mean_sm = total_work as f64 / sms as f64;
            let max_band_w = if hi_cnt > 0 { hi_w.max(lo_w) } else { lo_w };
            let peak = if max_band_w < copies && max_band_w <= 4 {
                use std::cmp::Reverse;
                use std::collections::BinaryHeap;
                let mut heap: BinaryHeap<Reverse<u128>> = (0..sms).map(|_| Reverse(0u128)).collect();
                let mut rem_heads = copies;
                let mut band_idx = 0u64;
                while rem_heads > 0 {
                    let cur_h = (if band_idx < hi_cnt { hi_w } else { lo_w }).min(rem_heads);
                    for &t in &desc {
                        let wt = u128::from(t);
                        for _ in 0..cur_h {
                            if let Some(Reverse(load)) = heap.pop() {
                                heap.push(Reverse(load + wt));
                            }
                        }
                    }
                    rem_heads -= cur_h;
                    band_idx += 1;
                }
                heap.into_iter().map(|Reverse(v)| v).max().unwrap_or(0)
            } else {
                let mut loads = vec![0u128; sms as usize];
                let mut rem_heads = copies;
                let mut band_idx = 0u64;
                while rem_heads > 0 {
                    let cur_h = (if band_idx < hi_cnt { hi_w } else { lo_w }).min(rem_heads);
                    for &t in &desc {
                        dispatch_identical_lpt(&mut loads, u128::from(t), cur_h);
                    }
                    rem_heads -= cur_h;
                    band_idx += 1;
                }
                loads.into_iter().max().unwrap_or(0)
            };
            Some((peak as f64 / mean_sm).max(1.0))
        }
    } else {
        None
    };
    (chain_tiles, imbalance)
}

#[cfg(test)]
fn causal_wave_chain_tiles(
    tiles: &[u64],
    copies_per_tile: u64,
    wave_slots: u64,
    scale: u64,
    turns_div: u64,
) -> f64 {
    causal_wave_schedule(
        tiles,
        copies_per_tile,
        CausalBandPartition::uniform(copies_per_tile),
        wave_slots,
        0,
        scale,
        turns_div,
    )
    .0
}

fn normalized_decode_plan(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    persistent: bool,
    facts: NvidiaTargetFacts,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    let is_decode = matches!(req.kind, AttentionScheduleKind::DecodeDirect | AttentionScheduleKind::DecodeSplitKv);
    if !is_decode || persistent {
        return Ok(*plan);
    }
    let cap = forward_most_tiles(req, plan);
    if plan.stages <= cap {
        return Ok(*plan);
    }
    derive_attention_plan(
        AttentionPlanRequest {
            requested_block_q: plan.block_q,
            requested_block_kv: plan.block_kv,
            requested_stages: cap,
            requested_splits: plan.kv_splits,
            ..*req
        },
        facts,
    )
}

fn blackwell_fwd_choice_for_plan(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    persistent: bool,
    shares: bool,
    surface: AttentionCostSurface,
    facts: NvidiaTargetFacts,
) -> Option<crate::codegen::attention::BlackwellFwdChoice> {
    let is_decode = matches!(req.kind, AttentionScheduleKind::DecodeDirect | AttentionScheduleKind::DecodeSplitKv);
    let gathers = is_decode
        && (req.staged_key_bytes > 0
            || (req.page_size > 0
                && !crate::codegen::attention::plan::decode_pages_line_up(req.page_size, plan.block_kv)));
    crate::codegen::attention::blackwell_fwd_choice(crate::codegen::attention::BlackwellFwdLayoutInput {
        family: plan.family,
        dtype: req.dtype,
        block_q: plan.block_q,
        block_kv: plan.block_kv,
        head_cols: plan.head_dim,
        value_cols: plan.value_dim,
        stages: plan.stages,
        cta_div: if plan.uses_cta_group_2 { 2 } else { 1 },
        threads_per_block: if persistent { 256 } else { plan.threads_per_block },
        multi_tile: forward_most_tiles(req, plan) > 1,
        shares,
        gathers,
        persistent,
        has_prologue: surface.has_query_prologue,
        has_rounds: surface.has_rounds,
        has_codes: req.staged_key_bytes > 0,
        has_fill: surface.has_fill,
        has_key_bits: surface.has_key_bits,
        has_key_ids: surface.has_key_ids,
        sparse_meta_surface: surface.sparse_meta_surface,
        facts,
    })
}

/// Persistent Blackwell decode batch-CTA cap (`0` if ineligible or `req.batch` already fits in one wave).
/// Shared between CM02 decode ranking (`cost.rs`) and Stage 4 XLA decode lowering (`stage4_families.rs`).
pub fn persistent_decode_batch_ctas(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    persistent_surface: bool,
    facts: &NvidiaTargetFacts,
) -> u32 {
    if !persistent_surface
        || !matches!(req.kind, AttentionScheduleKind::DecodeDirect)
        || !crate::codegen::attention::persistent_blackwell_decode_tile_fits(
            plan.family,
            1,
            req.dtype,
            req.page_size,
            req.values_in_key,
            req.staged_key_bytes,
            plan.block_q,
            plan.block_kv,
            plan.head_dim,
            plan.value_dim,
            plan.stages,
            plan.kv_splits,
        )
    {
        return 0;
    }
    let Some(p_choice) =
        blackwell_fwd_choice_for_plan(req, plan, true, false, AttentionCostSurface::default(), *facts)
    else {
        return 0;
    };
    if p_choice.smem_bytes > facts.max_smem_bytes {
        return 0;
    }
    let reg_cap = blackwell_fwd_reg_resident_cap(facts, plan, true, 1, 256, p_choice.smem_bytes);
    let resident = attention_cta_resident(256, p_choice.smem_bytes, plan.tmem_columns, facts)
        .min(reg_cap)
        .max(1);
    let packed = plan.gqa_group_tile.max(1);
    let tile_tokens = (plan.block_q / packed).max(1);
    let groups = if packed > 1 { (plan.gqa_ratio / packed).max(1) } else { 1 };
    let q_blks = req.seq_q.div_ceil(tile_tokens) * groups;
    let z_heads = if packed > 1 { req.num_kv_heads } else { req.num_q_heads };
    let denom = u64::from(q_blks).saturating_mul(u64::from(z_heads)).max(1);
    let max_batch_ctas = ((u64::from(facts.multiprocessors) * u64::from(resident)) / denom)
        .min(u64::from(crate::codegen::attention::plan::CUDA_MAX_GRID_YZ)) as u32;
    if max_batch_ctas >= 1 && req.batch > max_batch_ctas {
        max_batch_ctas
    } else {
        0
    }
}

fn tf32_split_mult(dtype: MmaDType, surface: AttentionCostSurface) -> f64 {
    if surface.split_products && dtype == MmaDType::Tf32 {
        crate::codegen::attention::SPLIT_PRODUCT_TERMS.len() as f64
    } else {
        1.0
    }
}

/// What a prefill forward of `plan` makes the device do. Each part of the value head (`value_parts`, a CTA's, or a
/// warpgroup's of one CTA that takes them all, `forward_part_ctas`, whose scores the first part's finds once) walks the
/// tiles of keys: both products of every softmax warpgroup over the heads' tile columns, the scores' by the query and key
/// heads and `P · V`'s by its part of the values (Lean `forwardMacs`), a probability for each score (masked ones on the
/// tiles a mask cuts), its stage of keys and of its values unless it reads them from the keys' (`values_share_keys`), and
/// per tile of queries its queries. The call reads its queries, keys and values (none past the keys where they are the
/// keys' leading columns) and writes its outputs and both words of each row's statistics once. The program that walks the
/// most tiles is the longest chain.
#[cfg(test)]
fn attention_work(req: &AttentionPlanRequest, plan: &AttentionLaunchPlan) -> Option<Work> {
    let default_facts = NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm100a).unwrap();
    attention_work_with_grid(req, plan, (1, 1), AttentionCostSurface::default(), 0, default_facts).map(|(w, _)| w)
}

/// Total walked KV tiles per query tile for cached decode (`DecodeDirect` / `DecodeSplitKv`),
/// applying the signed right-aligned cache shift `kv_len - seq_q` before clamping and splitting
/// across `kv_splits` (matching `attention::emit_kv_loop_bounds`).
fn decode_key_tiles(req: &AttentionPlanRequest, tile_tokens: u32, block_kv: u32) -> Vec<u64> {
    let (seq_q, seq_kv, block_q, block_kv) =
        (u64::from(req.seq_q), u64::from(req.seq_kv), u64::from(tile_tokens), u64::from(block_kv));
    let q_shift = i128::from(seq_kv) - i128::from(seq_q);
    (0..seq_q.div_ceil(block_q))
        .map(|tile| {
            let q_first = tile * block_q;
            let q_last = (q_first + block_q).min(seq_q).saturating_sub(1);
            let (start, end) = match req.mask {
                AttentionMask::Full => (0, seq_kv),
                AttentionMask::Causal => (0, (i128::from(q_last) + q_shift + 1).clamp(0, i128::from(seq_kv)) as u64),
                AttentionMask::SlidingWindow { window_size } => {
                    let win_hi = (i128::from(q_first) + q_shift).max(0) as u64;
                    let lo = win_hi.saturating_sub(u64::from(window_size).saturating_sub(1)) / block_kv * block_kv;
                    let hi = (i128::from(q_last) + q_shift + 1).clamp(0, i128::from(seq_kv)) as u64;
                    (lo, hi)
                }
            };
            end.saturating_sub(start).div_ceil(block_kv)
        })
        .collect()
}

#[cfg(test)]
fn attention_work_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    persistent_batch_ctas: u32,
    facts: NvidiaTargetFacts,
) -> Option<(Work, Option<u32>)> {
    let (w, smem, _) = attention_work_with_grid_waves(req, plan, grid_z, surface, persistent_batch_ctas, facts, 0, 0)?;
    Some((w, smem))
}

#[allow(clippy::too_many_arguments)]
fn attention_work_with_grid_waves(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    persistent_batch_ctas: u32,
    facts: NvidiaTargetFacts,
    copies_per_tile: u64,
    wave_slots: u64,
) -> Option<(Work, Option<u32>, Option<f64>)> {
    let is_decode = matches!(req.kind, AttentionScheduleKind::DecodeDirect | AttentionScheduleKind::DecodeSplitKv);
    let packed = plan.gqa_group_tile.max(1);
    let tile_tokens = (plan.block_q / packed).max(1);
    let kv_splits = if is_decode { plan.kv_splits.max(1) } else { 1 };
    let groups = if packed > 1 { (effective_gqa(req, grid_z) / packed).max(1) } else { 1 };
    let (tiles, walked, max_tiles_u64) = if is_decode {
        let total = decode_key_tiles(req, tile_tokens, plan.block_kv);
        let walked = total.iter().sum::<u64>() as f64;
        let max_per_split = total
            .iter()
            .copied()
            .map(|t| t.div_ceil(u64::from(kv_splits)))
            .max()
            .unwrap_or(0);
        (total, walked, max_per_split)
    } else {
        let total = prefill_key_tiles(req, tile_tokens, plan.block_kv);
        let walked = total.iter().sum::<u64>() as f64;
        let max_t = total.iter().copied().max().unwrap_or(0);
        (total, walked, max_t)
    };
    let (head_cols, value_cols) = (plan.head_dim, plan.value_dim);
    let (parts, raw_part) = (value_parts(false, value_cols), value_part(false, value_cols));
    let blackwell = plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem;
    let pv_k = prefill_pv_k(blackwell, false, req.dtype, plan.block_kv).ok()?;
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let n_pv_u32 = crate::codegen::attention::plan::pair_value_cols(req.dtype, raw_part, plan.uses_cta_group_2)?;
    let (part_bytes, value_bytes) = (req.dtype.checked_tile_bytes(raw_part)?, req.dtype.checked_tile_bytes(value_cols)?);
    let shares =
        values_share_keys(false, req.values_in_key, req.staged_key_bytes, cta_div, plan.block_kv, pv_k, part_bytes, value_bytes);
    // The CTAs of each tile of queries: each scores its queries and stages its keys, and one that takes every part of the
    // values (`forward_part_ctas`) hands its probabilities to the other parts' warpgroups through shared memory.
    let part_ctas_u32 = forward_part_ctas(plan.family, req.dtype, req.values_in_key, req.staged_key_bytes, plan.block_q, plan.block_kv, value_cols);
    let cta_div_u64 = u64::from(cta_div);
    let logical_copies = (copies_per_tile / cta_div_u64).max(1);
    let fwd_bands = crate::codegen::attention::fwd_causal_l2_bands(
        crate::codegen::attention::fwd_causal_l2_band_params(
            facts.target_sm,
            req.dtype,
            head_cols,
            value_cols,
            shares,
            effective_gqa(req, grid_z),
            packed,
            kv_splits,
            part_ctas_u32,
        ),
        req.seq_kv,
        tiles.len() as u64,
        logical_copies,
    )
    .scaled(cta_div_u64, copies_per_tile);
    let (longest, tail_imbalance) = if is_decode || persistent_batch_ctas > 0 {
        (max_tiles_u64 as f64, None)
    } else {
        causal_wave_schedule(
            &tiles,
            copies_per_tile,
            fwd_bands,
            wave_slots,
            u64::from(facts.multiprocessors),
            1,
            1,
        )
    };
    let q_heads = f64::from(req.batch) * f64::from(req.num_q_heads) * f64::from(grid_z.0.max(1));
    let kv_heads = f64::from(req.batch) * f64::from(req.num_kv_heads) * f64::from(grid_z.1.max(1));
    let heads = if packed > 1 { kv_heads * f64::from(groups) } else { q_heads };
    let (block_q, block_kv) = (f64::from(plan.block_q), f64::from(plan.block_kv));
    let handed = f64::from(u32::from(part_ctas_u32 < parts)) * (f64::from(parts) - 1.0);
    let (head_cols, part, pv_k, parts) = (f64::from(head_cols), f64::from(n_pv_u32), f64::from(pv_k), f64::from(parts));
    let part_ctas = f64::from(part_ctas_u32);
    let element = f64::from(req.dtype.element_bits()) / 8.0;
    let rows = f64::from(req.seq_q) * q_heads;
    let scores = part_ctas * walked * block_q * block_kv * heads;
    // A mask cuts the tiles that hold the diagonal or the end of the keys, which take a compare and a select a score.
    let cut = match req.mask {
        AttentionMask::Full => f64::from(u32::from(!req.seq_kv.is_multiple_of(plan.block_kv))) * tiles.len() as f64,
        _ => (f64::from(tile_tokens) / block_kv).ceil().max(1.0) * tiles.len() as f64,
    }
    .min(walked)
        * part_ctas;
    let split_mult = tf32_split_mult(req.dtype, surface);
    let base_macs = walked * block_q * (part_ctas * block_kv * head_cols + parts * pv_k * part) * heads;
    // Blackwell `tcgen05.mma.cta_group::1` executes on a 128-lane TMEM datapath, so `M = 64` takes
    // the same tensor-core issue cycles as `M = 128` (`2x` tensor work per useful MAC).
    let tcgen05_m_scale = if blackwell && !plan.uses_cta_group_2 && plan.block_q < 128 { 2.0 } else { 1.0 };
    let mut work = products_of(req.dtype, 2.0 * split_mult * tcgen05_m_scale * base_macs)?;
    // Each `m16n8k8` split-product tile adds 4 FP32 accumulator adds (`0.125/MAC`) + B-operand 3-part split
    // (`0.375/MAC`) plus A-operand 3-part split (`6` ops per A element).
    let split_ops = if split_mult > 1.0 {
        0.5 * base_macs + 6.0 * walked * block_q * (part_ctas * head_cols + parts * pv_k) * heads
    } else {
        0.0
    };
    let stage_bytes = (block_kv * head_cols + if shares { 0.0 } else { pv_k * part }) * element;
    let q_staged = if is_decode {
        (tiles.len() as f64) * f64::from(kv_splits) * block_q * head_cols * element * heads
    } else {
        rows * head_cols * element
    };
    let staged = part_ctas * (walked * stage_bytes * heads + q_staged);
    let mma_split_frags = mma_sync_fwd_split_kv_frags(req, plan, surface);
    let mma_split_kv = mma_split_frags.is_some();
    let eff_mma_threads = if matches!(
        plan.family,
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma
    ) && plan.block_q == 128
        && plan.stages == 1
        && mma_split_frags != Some(2)
    {
        256
    } else {
        plan.threads_per_block
    };
    let consumers = f64::from(match plan.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            blackwell_prefill_consumers(plan.block_q / if plan.uses_cta_group_2 { 2 } else { 1 })
        }
        NvidiaIsaFamily::HopperWgmmaTma => (plan.block_q / 64).max(1),
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => (eff_mma_threads / 32).max(1),
    });
    let partials = matches!(req.kind, AttentionScheduleKind::DecodeSplitKv);
    let out_narrow = !partials
        && (surface.narrow_output || matches!(req.kind, AttentionScheduleKind::DecodeDirect))
        && req.dtype != MmaDType::Tf32;
    let out_elem = if out_narrow { element } else { 4.0 };
    let out_splits = if partials { f64::from(kv_splits) } else { 1.0 };
    let outputs = rows * f64::from(req.value_dim) * out_elem * out_splits;
    let values = if req.values_in_key { 0.0 } else { f64::from(req.value_dim) };
    let bw_choice = blackwell_fwd_choice_for_plan(req, plan, persistent_batch_ctas > 0, shares, surface, facts);
    let blackwell_split_3k2v = bw_choice.is_some_and(|c| c.split_kv_3k2v);
    let sparse_meta = bw_choice.is_some_and(|c| c.fwd_sparse_meta);
    let emitted_smem_override = bw_choice.map(|c| c.smem_bytes);
    // Blackwell `fwd_sparse_meta` (`128×64`, `spans.bits`) publishes bitmasks and optional key IDs once in SMEM
    // and evaluates a 64-bit visibility mask; non-meta tiles reload bitmask words (`has_key_bits`) and/or
    // key IDs (`has_key_ids`) per softmax thread in L2 and evaluate per-column predicates across every score.
    let bits_miss = surface.has_key_bits && !sparse_meta;
    let ids_miss = surface.has_key_ids && !sparse_meta;
    let bit_words = (block_kv / 32.0).ceil() + 1.0;
    let sparse_ops = (if bits_miss { 3.0 } else { 0.0 } + if ids_miss { 3.0 } else { 0.0 }) * scores;
    let sparse_row_bytes =
        if bits_miss { bit_words * 4.0 } else { 0.0 } + if ids_miss { block_kv * 4.0 } else { 0.0 };
    let sparse_l2 = part_ctas * walked * block_q * sparse_row_bytes * heads;
    // Blackwell rolled `!in_regs` tiles (`block_kv > 128`) spill scaled FP32 scores back to TMEM and
    // reread them in Pass 2 (+8 B/score), skip the unmasked fast path, pay unfused scaling, and stall on
    // `2 * (block_kv / 16)` serial `tcgen05.wait::{st,ld}` barriers per tile.
    let blackwell_not_in_regs = blackwell && plan.block_kv > 128;
    let eff_cut = if blackwell_not_in_regs { walked * part_ctas } else { cut };
    let not_in_regs_ops = if blackwell_not_in_regs { scores } else { 0.0 };
    let not_in_regs_tmem_bytes = if blackwell_not_in_regs { 8.0 * scores } else { 0.0 };
    work.exponentials = scores + part_ctas * walked * block_q * heads;
    // Per-tile softmax + causal masking + `O` accumulator rescale.
    work.operations = 4.0 * scores
        + 3.0 * eff_cut * block_q * block_kv * heads
        + parts * walked * block_q * part * heads
        + split_ops
        + sparse_ops
        + not_in_regs_ops;
    work.conversions = scores / 2.0 + if out_narrow { rows * f64::from(req.value_dim) / 2.0 } else { 0.0 };
    if matches!(plan.family, NvidiaIsaFamily::AmpereAdaMmaSync) {
        work.shuffles = 8.0 * part_ctas * walked * block_q * heads;
        let bar_mult = if mma_split_kv { 3.0 } else { 2.0 };
        work.control = bar_mult * part_ctas * walked * f64::from(eff_mma_threads) * heads;
    } else if plan.family == NvidiaIsaFamily::HopperWgmmaTma {
        // Charge per-tile WGMMA/mbarrier control so narrow `block_kv = 32` tiles pay their 2–4× higher
        // synchronization overhead relative to `64`/`128`.
        work.control = 2.0 * part_ctas * walked * f64::from(plan.threads_per_block) * heads;
    }
    let stats_bytes = if is_decode { 1.0 } else { 2.0 } * rows * 4.0 * out_splits;
    // Multi-page decode tiles (`block_kv > page_size`) issue `block_kv / page_size` separate page TMA
    // descriptors per step and over-read half a multi-page stride of padded tail tokens on variable-length KV.
    let pages_per_tile = if is_decode && req.page_size > 0 && plan.block_kv > req.page_size {
        f64::from(plan.block_kv / req.page_size)
    } else {
        1.0
    };
    let page_overread = if is_decode && req.page_size > 0 && plan.block_kv > req.page_size {
        f64::from(plan.block_kv - req.page_size) * 0.5
    } else {
        0.0
    };
    work.device_bytes = rows * f64::from(req.head_dim) * element
        + (f64::from(req.seq_kv) + page_overread) * (f64::from(req.head_dim) + values) * element * kv_heads
        + outputs
        + stats_bytes;
    work.l2_bytes = staged + outputs + sparse_l2;
    work.compulsory_l2_bytes = work.l2_bytes.min(work.device_bytes);
    // Each warpgroup's products read its queries, the keys and the values of a tile, and the probabilities each tile
    // hands over are written once and read by each other part.
    work.shared_bytes = staged
        + walked * (part_ctas * (block_q * head_cols + consumers * block_kv * head_cols) + parts * consumers * pv_k * part)
            * element
            * heads
        + if handed > 0.0 { (1.0 + handed) * walked * block_q * block_kv * element * heads } else { 0.0 }
        + not_in_regs_tmem_bytes;
    work.kernels = 1.0;
    // Consumer warpgroups run in parallel (ping-ponging on the same SM), so each consumer's critical-path chain
    // executes `longest` iterations. On Hopper's overlapped pipeline (`stages >= 3` or `values_ring` at `stages >= 2`),
    // `PV_{t-1}` overlaps behind `QK_t` and softmax (leaving one serial `QK` wait per tile plus the tail `PV`),
    // whereas unoverlapped (`stages == 1`) drains `QK` and `PV` serially on every tile.
    let local_dv_u32 = if shares { 0 } else { value_part(false, plan.value_dim) };
    let values_ring = crate::codegen::attention::hopper_values_ring(
        plan.family,
        local_dv_u32,
        req.staged_key_bytes,
        plan.stages,
    );
    let hopper_consumer_wgs = crate::codegen::attention::hopper_value_warpgroups(
        plan.family == NvidiaIsaFamily::HopperWgmmaTma,
        shares,
        req.dtype,
        plan.block_q,
        plan.block_kv,
        value_cols,
    )
    .unwrap_or((plan.block_q / 64).max(1));
    let hopper_overlapped = crate::codegen::attention::hopper_fwd_overlapped(
        plan.family,
        req.dtype,
        plan.block_kv,
        value_cols,
        plan.stages,
        values_ring,
        hopper_consumer_wgs,
    );
    let cta_div_f = f64::from(cta_div);
    let cta_stage_bytes = stage_bytes / cta_div_f;
    let q_cta_bytes = (block_q / cta_div_f) * head_cols * element;
    let o_cta_bytes = (block_q / cta_div_f) * f64::from(req.value_dim) * out_elem;
    let blackwell_consumers = if blackwell { blackwell_prefill_consumers(plan.block_q / cta_div) } else { 1 };
    let blackwell_lookahead = if blackwell {
        let k_stages = if blackwell_split_3k2v { 3 } else { plan.stages };
        blackwell_prefill_lookahead(
            blackwell_consumers,
            plan.block_kv,
            n_pv_u32,
            k_stages,
            512,
        )
    } else {
        1
    };
    // 2 independent softmax WGs on Blackwell (`block_q == 256` 1-CTA) and 3 independent consumer WGs on Hopper
    // (`block_q == 192`) overlap one WG's tensor-core products against peer WGs' softmax even when a single WG
    // does not self-overlap `QK_t` with `PV_{t-1}`.
    let hopper_multi_wg = plan.family == NvidiaIsaFamily::HopperWgmmaTma && plan.block_q >= 192;
    let overlapped =
        (hopper_overlapped || hopper_multi_wg || blackwell_lookahead >= 2 || blackwell_consumers >= 2) && longest >= 1.0;
    let not_in_regs_waits = if blackwell_not_in_regs { 2.0 * (block_kv / 16.0) } else { 0.0 };
    let eff_stages = if values_ring || blackwell_split_3k2v || mma_split_kv { plan.stages + 1 } else { plan.stages };
    if persistent_batch_ctas > 0 {
        let items_u64 = u64::from(req.batch.div_ceil(persistent_batch_ctas));
        let items = items_u64 as f64;
        let cta_tiles = longest * items;
        let waited = Chain {
            products: if overlapped { split_mult * (cta_tiles + 1.0) } else { 2.0 * split_mult * cta_tiles },
            columns: if overlapped { cta_tiles * block_kv + part } else { cta_tiles * (block_kv + part) },
            barriers: cta_tiles * (1.0 + not_in_regs_waits),
            whole_copies: 1.0,
            whole_copy_bytes: q_cta_bytes,
            stores: 1.0,
            store_bytes: o_cta_bytes,
            ..Chain::default()
        };
        let ring = max_tiles_u64.saturating_mul(items_u64).min(u64::from(eff_stages));
        let copy_bytes = cta_tiles * cta_stage_bytes + (items - 1.0).max(0.0) * q_cta_bytes;
        let copies = cta_tiles * pages_per_tile;
        work.chains = vec![match u32::try_from(ring).ok().and_then(NonZeroU32::new) {
            Some(stages) if stages.get() > 1 => Chain { copies, copy_bytes, stages, ..waited },
            _ => Chain {
                whole_copies: waited.whole_copies + copies,
                whole_copy_bytes: waited.whole_copy_bytes + copy_bytes,
                ..waited
            },
        }];
    } else {
        let mut waited = if overlapped {
            Chain {
                products: split_mult * (longest + 1.0),
                columns: longest * block_kv + part,
                barriers: longest * (1.0 + not_in_regs_waits),
                ..Chain::default()
            }
        } else {
            Chain {
                products: 2.0 * split_mult * longest,
                columns: longest * (block_kv + part),
                barriers: if mma_split_kv {
                    3.0 * longest
                } else if matches!(
                    plan.family,
                    NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::AmpereAdaMmaSync
                ) {
                    2.0 * longest
                } else {
                    longest * (1.0 + not_in_regs_waits)
                },
                ..Chain::default()
            }
        };
        if is_decode {
            waited.whole_copies = 1.0;
            waited.whole_copy_bytes = q_cta_bytes;
            waited.stores = 1.0;
            waited.store_bytes = o_cta_bytes;
        }
        // Without `fwd_sparse_meta`, softmax stalls on unoverlapped global bitmask words (`[B, words, seq_q]`
        // strided by `seq_q * 4` bytes -> `ceil(block_kv/32) + 1` separate cache lines) and/or 128 B `key_ids` lines.
        let bit_waves = if bits_miss { bit_words } else { 0.0 };
        let id_waves = if ids_miss { (block_kv / 32.0).ceil() } else { 0.0 };
        if bit_waves + id_waves > 0.0 {
            waited.whole_copies += longest * (bit_waves + id_waves);
            waited.whole_copy_bytes += longest
                * (if bits_miss { bit_waves * 4.0 } else { 0.0 } + if ids_miss { block_kv * 4.0 } else { 0.0 });
        }
        // A ring has no more loads on their way than the walk makes, and with one stage waits for each in turn (`gemm_chain`).
        // Hopper's split K/V ring (`values_ring` at `stages == 2`) releases K immediately after `QK` and V after `PV`,
        // matching the overlap depth of a 3-stage combined ring (emulated H100 `D=256`: `128x64 st=2` beats `128x32 st=3` 1.26x).
        let ring = max_tiles_u64.min(u64::from(eff_stages));
        let copies = longest * pages_per_tile * if mma_split_kv { 2.0 } else { 1.0 };
        work.chains = vec![match u32::try_from(ring).ok().and_then(NonZeroU32::new) {
            Some(stages) if stages.get() > 1 => {
                Chain { copies, copy_bytes: longest * cta_stage_bytes, stages, ..waited }
            }
            _ => Chain {
                whole_copies: waited.whole_copies + copies,
                whole_copy_bytes: waited.whole_copy_bytes + longest * cta_stage_bytes,
                ..waited
            },
        }];
    }
    Some((work, emitted_smem_override, tail_imbalance))
}

/// The tiles of queries each tile of `block_kv` keys of a prefill backward walks, as its kernel bounds them.
fn prefill_query_tiles(req: &AttentionPlanRequest, block_q: u32, block_kv: u32) -> Vec<u64> {
    let (seq_q, seq_kv, block_q, block_kv) =
        (u64::from(req.seq_q), u64::from(req.seq_kv), u64::from(block_q), u64::from(block_kv));
    (0..seq_kv.div_ceil(block_kv))
        .map(|tile| {
            let first = tile * block_kv;
            let (start, end) = match req.mask {
                AttentionMask::Full => (0, seq_q),
                AttentionMask::Causal => (first / block_q * block_q, seq_q),
                AttentionMask::SlidingWindow { window_size } => {
                    let start = first / block_q * block_q;
                    let end = first.saturating_add(block_kv).saturating_add(u64::from(window_size)).saturating_sub(1).min(seq_q);
                    (start, end)
                }
            };
            end.saturating_sub(start).div_ceil(block_q)
        })
        .collect()
}

/// True GQA ratio (`Q` heads per `KV` head), accounting for layouts that place heads on `grid_z` (`Bshd`).
fn effective_gqa(req: &AttentionPlanRequest, grid_z: (u32, u32)) -> u32 {
    let q = u64::from(req.num_q_heads.max(1)) * u64::from(grid_z.0.max(1));
    let kv = u64::from(req.num_kv_heads.max(1)) * u64::from(grid_z.1.max(1));
    (q / kv).max(1) as u32
}

/// Validates `surface.gqa_splits` against `gqa_raw` (returning `Some(1)` for unsplit `0`/`1`, `Some(s)` when `s`
/// divides `gqa_raw`, and `None` for invalid non-divisors so work, grid, and stage capping never disagree).
fn validated_gqa_splits(gqa_raw: u32, surface: AttentionCostSurface) -> Option<u32> {
    let s = surface.gqa_splits;
    if s <= 1 {
        Some(1)
    } else if gqa_raw > 0 && gqa_raw.is_multiple_of(s) {
        Some(s)
    } else {
        None
    }
}

/// Emitted global atomic reduction shape for backward `dQ` and GQA-split `dK`/`dV` writes.
#[derive(Clone, Copy)]
enum BwdGlobalReduction {
    /// TMA `cp.reduce.async.bulk.tensor` (`bulk_reductions` in bytes).
    Bulk,
    /// `red.global.add.v4.f32` (`quad_reductions` in 512 B warp requests + lane `control`).
    Quad,
    /// `red.global.add.v2.f32` (`pair_reductions` in 256 B warp requests).
    Pair,
    /// Scalar `red.global.add.f32` (`global_reductions` in 128 B warp requests).
    Scalar,
}

fn default_bwd_global_reduction(family: NvidiaIsaFamily) -> BwdGlobalReduction {
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => BwdGlobalReduction::Quad,
        NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellConsumerMmaTma => BwdGlobalReduction::Pair,
        NvidiaIsaFamily::AmpereAdaMmaSync => BwdGlobalReduction::Scalar,
    }
}

fn charge_bwd_global_reduction(work: &mut Work, route: BwdGlobalReduction, bytes: f64) {
    if bytes <= 0.0 {
        return;
    }
    match route {
        BwdGlobalReduction::Bulk => work.bulk_reductions += bytes,
        BwdGlobalReduction::Quad => {
            work.quad_reductions += bytes / 512.0;
            work.control += bytes / 16.0;
        }
        BwdGlobalReduction::Pair => work.pair_reductions += bytes / 256.0,
        BwdGlobalReduction::Scalar => work.global_reductions += bytes / 128.0,
    }
}

fn is_hopper_fa3_d256_bwd(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    walks_keys: bool,
    surface: AttentionCostSurface,
) -> bool {
    !walks_keys
        && plan.family == NvidiaIsaFamily::HopperWgmmaTma
        && plan.block_q == 64
        && plan.block_kv == 64
        && plan.head_dim == 256
        && plan.value_dim == 256
        && plan.stages >= 2
        && req.dtype == MmaDType::Bf16
        && plan.swizzle == SwizzleMode::B128
        && req.makes.key_grads
        && !req.makes.delta_of_output
        && !req.split_grads
        && !req.makes.bias_grads
        && !surface.has_spans
        && !surface.has_dropout
        && !surface.has_fill
        && !req.softcap
        && !surface.has_keys_first_disallowed
        && surface.packed_heads <= 1
}

fn bwd_split_bf16_128(req: &AttentionPlanRequest, plan: &AttentionLaunchPlan, walks_keys: bool) -> bool {
    crate::codegen::attention::plan::split_bf16_128_bwd(
        plan.family,
        true,
        walks_keys,
        req.dtype,
        plan.block_q,
        plan.block_kv,
        plan.head_dim,
        plan.value_dim,
        req.makes.key_grads,
        crate::codegen::attention::plan::makes_gradients(req.makes),
        req.makes.adds_query_grads,
        plan.stages,
        req.split_grads,
        req.makes.ordered_band,
    )
}

fn bwd_dq_asym_staged(req: &AttentionPlanRequest, plan: &AttentionLaunchPlan, walks_keys: bool) -> bool {
    crate::codegen::attention::plan::dq_asym_staged(
        plan.family,
        true,
        walks_keys,
        req.dtype,
        plan.block_q,
        plan.block_kv,
        plan.head_dim,
        plan.value_dim,
        plan.stages,
        req.split_grads,
    )
}

/// What a prefill backward of `plan` makes the device do: walks query tiles per key tile (× GQA ratio) issuing up to
/// 5 contractions (`S`, `dP`, `dV`, `dK`, `dQ`), softmax exponentials, `P`/`dS` SMEM staging, and `dQ` reductions.
#[cfg(test)]
fn backward_attention_work_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
) -> Option<(Work, f64)> {
    let (w, z, _) = backward_attention_work_with_grid_waves(
        req, plan, grid_z, surface, 0, (0, 0, rime_facts::TargetSm::Sm90a), false, None, false, false, false, None,
    )?;
    Some((w, z))
}

#[allow(clippy::too_many_arguments)]
fn backward_attention_work_with_grid_waves(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    copies_per_tile: u64,
    (wave_slots, sms, target_sm): (u64, u64, rime_facts::TargetSm),
    asym_q_ring: bool,
    keys_first_stages: Option<u32>,
    pair_ws_3wg: bool,
    bw_pair_keys64: bool,
    bw_ws_dq: bool,
    uncalibrated_l2: Option<(f64, u64)>,
) -> Option<(Work, f64, Option<f64>)> {
    let makes = req.makes;
    let walks_keys = crate::codegen::attention::plan::backward_walks_keys(true, makes);
    let packed = plan.gqa_group_tile.max(1);
    let tile_tokens = (plan.block_q / packed).max(1);
    let tiles = if walks_keys {
        prefill_key_tiles(req, tile_tokens, plan.block_kv)
    } else {
        prefill_query_tiles(req, tile_tokens, plan.block_kv)
    };
    let gqa_raw_u32 = if walks_keys { 1u32 } else { (effective_gqa(req, grid_z) / packed).max(1) };
    let gqa_splits = if walks_keys {
        1u64
    } else {
        u64::from(validated_gqa_splits(gqa_raw_u32, surface)?)
    };
    let gqa_raw = u64::from(gqa_raw_u32);
    let gqa = (gqa_raw / gqa_splits).max(1);
    let walked = (tiles.iter().sum::<u64>() * gqa_raw) as f64;
    let is_bw = plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem;
    let blackwell_split = !walks_keys
        && is_bw
        && !plan.uses_cta_group_2
        && crate::codegen::attention::plan::splits_key_tile(
            plan.block_kv,
            plan.head_dim,
            plan.value_dim,
            makes.key_grads,
        );
    let bwd_group_x: u64 = if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma)
        && !walks_keys
        && (plan.uses_cta_group_2 || blackwell_split)
    {
        2
    } else {
        1
    };
    let bwd_bands = if matches!(
        plan.family,
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma
    ) && !walks_keys
    {
        CausalBandPartition::uniform(ampere_bwd_causal_band_heads(tiles.len() as u64, copies_per_tile))
    } else if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma) {
        if walks_keys {
            crate::codegen::attention::fwd_causal_l2_bands(
                crate::codegen::attention::fwd_causal_l2_band_params(
                    target_sm,
                    req.dtype,
                    plan.head_dim,
                    plan.value_dim,
                    req.values_in_key,
                    effective_gqa(req, grid_z),
                    packed,
                    1,
                    1,
                ),
                req.seq_kv,
                tiles.len() as u64,
                copies_per_tile,
            )
        } else {
            let gx = bwd_group_x as u32;
            let logical_copies = (copies_per_tile / bwd_group_x).max(1);
            crate::codegen::attention::bwd::bwd_causal_l2_bands(
                crate::codegen::attention::bwd::bwd_causal_l2_band_params(
                    target_sm,
                    req.dtype,
                    plan.head_dim,
                    plan.value_dim,
                    req.split_grads,
                    makes.adds_query_grads,
                    gqa as u32,
                    gx,
                ),
                req.seq_q,
                tiles.len() as u64,
                logical_copies,
            )
            .scaled(bwd_group_x, copies_per_tile)
        }
    } else {
        CausalBandPartition::uniform(copies_per_tile)
    };
    let (longest, tail_imbalance) =
        causal_wave_schedule(&tiles, copies_per_tile, bwd_bands, wave_slots, sms, gqa, 1);
    let kv_heads = f64::from(req.batch) * f64::from(req.num_kv_heads) * f64::from(grid_z.1.max(1));
    let q_heads = f64::from(req.batch) * f64::from(req.num_q_heads) * f64::from(grid_z.0.max(1));
    let active_heads = if walks_keys {
        if packed > 1 {
            kv_heads * f64::from((effective_gqa(req, grid_z) / packed).max(1))
        } else {
            q_heads
        }
    } else {
        kv_heads
    };
    let (block_q, block_kv) = (f64::from(plan.block_q), f64::from(plan.block_kv));
    let (head_cols, value_cols) = (f64::from(plan.head_dim), f64::from(plan.value_dim));
    let element = f64::from(req.dtype.element_bits()) / 8.0;
    let grad_elem = if req.split_grads { 4.0 } else { element };
    let bw_keys_first = keys_first_stages.is_some();
    // On Blackwell `tcgen05.mma.cta_group::1`, `M < 128` executes at half tensor-core width and
    // leaves half of the 128 softmax threads idle; `Tcgen05KeysFirst` and `Tcgen05PairedKeys64` run
    // `S^T`/`dP^T`/`dV`/`dK` at full `M = block_kv = 128` with 2×128 active compute threads.
    let q_mma_mult = if is_bw && plan.block_q < 128 && !bw_keys_first && !bw_pair_keys64 { 2.0 } else { 1.0 };
    let kv_mma_mult = if is_bw && plan.block_kv < 128 { 2.0 } else { 1.0 };
    let dq_mma_mult = if bw_keys_first { 1.0 } else { q_mma_mult };
    let q_sfu_mult = if is_bw && plan.block_q < 128 && !bw_keys_first && !bw_pair_keys64 { 2.0 } else { 1.0 };
    let split_bf16_128 = bwd_split_bf16_128(req, plan, walks_keys);
    let dq_tmem_ds = walks_keys
        && crate::codegen::attention::plan::dq_packs_ds_in_tmem(
            plan.family,
            req.dtype,
            plan.block_kv,
            plan.head_dim,
        );
    let dq_asym = bwd_dq_asym_staged(req, plan, walks_keys);
    let hopper_fa3_d256 = is_hopper_fa3_d256_bwd(req, plan, walks_keys, surface);
    let hopper_two_walk = !walks_keys && !hopper_fa3_d256
        && plan.family == NvidiaIsaFamily::HopperWgmmaTma
        && crate::codegen::attention::hopper_bwd_two_walk_wide(
            req.dtype,
            false,
            makes.key_grads,
            makes.delta_of_output,
            plan.block_q,
            plan.block_kv,
            plan.head_dim,
            plan.value_dim,
            surface.has_spans,
            surface.has_dropout,
            makes.bias_grads,
            req.softcap,
            req.split_grads,
        );
    let (emitted_dk_cols, emitted_dv_cols, emitted_dq_cols) =
        crate::codegen::attention::bwd::hopper_bwd_emitted_grad_widths(
            plan.family,
            walks_keys,
            req.dtype,
            plan.swizzle,
            plan.block_q,
            plan.block_kv,
            plan.head_dim,
            plan.value_dim,
        );
    let (eff_dk_cols, eff_dv_cols, eff_dq_cols) = (
        f64::from(emitted_dk_cols),
        f64::from(emitted_dv_cols),
        f64::from(emitted_dq_cols),
    );
    let split_ctas = if blackwell_split || hopper_two_walk { 2.0 } else { 1.0 };
    // Contraction widths per (block_q * block_kv) tile: S (D) + dP (Dv) + dV (eff_Dv) + dK (eff_D) + dQ (eff_Dq).
    // When Blackwell splits a key tile across 2 CTAs (dV CTA vs dK+dQ CTA), the dV CTA skips dP (`bwd.rs`),
    // so only S (`head_cols`), softmax, and staging run on both CTAs.
    let score_widths = split_ctas * head_cols + value_cols * if req.split_grads { 2.0 } else { 1.0 };
    let key_widths = if makes.key_grads {
        eff_dk_cols + eff_dv_cols * if req.split_grads { 2.0 } else { 1.0 }
    } else {
        0.0
    };
    let dq_widths = if makes.query_grads && (walks_keys || makes.adds_query_grads) {
        eff_dq_cols
    } else {
        0.0
    };
    let split_mult = tf32_split_mult(req.dtype, surface);
    let eff_widths = q_mma_mult * score_widths + dq_mma_mult * dq_widths + kv_mma_mult * key_widths;
    let base_macs = walked * block_q * block_kv * eff_widths * active_heads;
    let mut work = products_of(req.dtype, 2.0 * split_mult * base_macs)?;
    let split_ops = if split_mult > 1.0 {
        // `mma.sync` repeats A-operand splitting per nonempty `WarpGrid` column group (`min(grid.cols, N / 8)`).
        let grid_cols = crate::codegen::attention::WarpGrid::of(plan.block_q.max(16), plan.threads_per_block).cols.max(1);
        let cg = |n: u32| f64::from(grid_cols.min((n / 8).max(1)));
        let a_elems = block_q * (split_ctas * head_cols + value_cols) * cg(plan.block_kv)
            + if makes.key_grads {
                block_kv * block_q * (cg(plan.value_dim) + cg(plan.head_dim))
            } else {
                0.0
            }
            + if dq_widths > 0.0 { block_q * block_kv * cg(plan.head_dim) } else { 0.0 };
        0.5 * base_macs + 6.0 * walked * a_elems * active_heads
    } else {
        0.0
    };
    let scores = split_ctas * walked * block_q * block_kv * active_heads;
    let stage_bytes = if walks_keys {
        block_kv * (head_cols + value_cols) * element
    } else {
        block_q * (head_cols * element + value_cols * grad_elem)
    };
    let kv_bytes = f64::from(req.seq_kv) * (head_cols + value_cols) * element * kv_heads;
    let q_bytes = f64::from(req.seq_q) * (head_cols * element + value_cols * grad_elem) * q_heads;
    let dq_tensor_bytes = if makes.query_grads {
        f64::from(req.seq_q) * f64::from(req.head_dim) * 4.0 * q_heads
    } else {
        0.0
    };
    let dq_dram_bytes = if walks_keys {
        // Query-stationary dQ writes each query row once without global atomics or dQ_zeros reads.
        dq_tensor_bytes
    } else if makes.query_grads && makes.adds_query_grads {
        // One-pass atomic dQ reads dQ_zeros and writes final dQ once in DRAM; repeated tile adds hit L2.
        2.0 * dq_tensor_bytes
    } else {
        0.0
    };
    let dq_bulk = !walks_keys
        && makes.query_grads
        && makes.adds_query_grads
        && (bw_keys_first
            || crate::codegen::attention::hopper_reduces_dq(
                plan.family,
                req.dtype,
                plan.block_q,
                plan.head_dim,
                plan.value_dim,
                req.split_grads,
            )
            .unwrap_or(false));
    let dq_kv_split_wgs = if !dq_bulk
        && crate::codegen::attention::hopper_bwd_kv_split(
            plan.family,
            walks_keys,
            req.dtype,
            plan.block_q,
            plan.block_kv,
            plan.head_dim,
            plan.value_dim,
        ) {
        2.0
    } else {
        1.0
    };
    let dq_l2_bytes = if walks_keys {
        dq_tensor_bytes
    } else if makes.query_grads && makes.adds_query_grads {
        // Each walked query tile issues one-way fire-and-forget L2 reductions (`red.global.add` / TMA `ReduceAdd`)
        // of `block_q * head_dim` FP32 words from the SM to L2; Hopper `kv_split` without TMA bulk reduction has
        // both 64-key consumer warpgroups emit the full `block_q * head_dim` atomic `dQ` independently.
        walked * block_q * f64::from(req.head_dim) * 4.0 * kv_heads * dq_kv_split_wgs
    } else {
        0.0
    };
    let dk_writes = if makes.key_grads {
        f64::from(req.seq_kv) * f64::from(req.head_dim) * 4.0 * kv_heads
    } else {
        0.0
    };
    let dv_writes = if makes.key_grads {
        f64::from(req.seq_kv) * f64::from(req.value_dim) * 4.0 * kv_heads
    } else {
        0.0
    };
    let dk_dv_writes = dk_writes + dv_writes;
    let gqa_split_f = gqa_splits as f64;
    // When `gqa_splits > 1`, `attention_launch_geometry_with_grid` emits the pre-zero `dK`/`dV` launch
    // separately, so this backward launch accounts only for its own DRAM reads/writes and L2 atomic epilogue.
    let hardware = pricing_sku(target_sm).and_then(rime_facts::catalog::pinned_facts_for);
    let missed = if gqa_splits > 1 && makes.key_grads
        && let Some(capacity) = hardware.and_then(|gpu| gpu.l2_bytes)
    {
        // Each subsequent group revisits K/V and needs the previous
        // partial gradients. The intervening queries, output gradients
        // and dQ evict lines from that working set. A dirty partial
        // costs a writeback and a read, a clean operand just a read.
        let streamed = (q_bytes + dq_tensor_bytes) / gqa_split_f;
        let retained = (capacity as f64 - streamed).max(0.0);
        (1.0 - retained / (kv_bytes + dk_dv_writes)).max(0.0)
    } else {
        0.0
    };
    let dk_dv_dram = dk_dv_writes + (gqa_split_f - 1.0) * missed * (kv_bytes + 2.0 * dk_dv_writes);
    let dk_l2 = dk_writes * gqa_split_f;
    let dv_l2 = dv_writes * gqa_split_f;
    let dk_dv_l2 = dk_l2 + dv_l2;
    let blackwell_pair = !walks_keys && is_bw && plan.uses_cta_group_2;
    let held_bytes = if walks_keys {
        q_bytes
    } else if blackwell_split || (blackwell_pair && makes.adds_query_grads) {
        // Blackwell split (`dK+dQ` CTA loads `K + V`, `dV` CTA loads `K`) and `cta_group::2` pair backward
        // (loads both K-major `K_s` and MN-major `K_dq` beside `V`) read `2K + V` total.
        f64::from(req.seq_kv) * (2.0 * head_cols + value_cols) * element * kv_heads
    } else {
        // Hopper `two_walk_wide` (`bwd.rs:6696,6781,6951`) holds K + V in SMEM across both walks (loaded once).
        kv_bytes
    };
    let pair_stage_l2_mult = if !blackwell_pair {
        1.0
    } else if plan.stages >= 2 {
        2.0
    } else {
        1.5
    };
    let stat_words = if makes.delta_of_output { 2.0 } else { 3.0 };
    let stats_dram_bytes = stat_words * f64::from(req.seq_q) * q_heads * 4.0;
    let stats_tile_l2 = if bw_pair_keys64 {
        2.0 * block_q * stat_words * 4.0
    } else {
        split_ctas * block_q * stat_words * 4.0
    };
    let stats_l2_bytes = if walks_keys {
        stats_dram_bytes
    } else {
        walked * stats_tile_l2 * active_heads
    };
    work.exponentials = scores * q_sfu_mult;
    work.operations = 7.0 * scores * q_sfu_mult + split_ops;
    work.conversions = 2.0 * scores * q_sfu_mult;
    work.device_bytes = kv_bytes + q_bytes + dk_dv_dram + dq_dram_bytes + stats_dram_bytes;
    work.l2_bytes = split_ctas * pair_stage_l2_mult * walked * stage_bytes * active_heads
        + stats_l2_bytes
        + held_bytes * gqa_split_f
        + dk_dv_l2
        + dq_l2_bytes;
    // Store reductions perform both halves of a read-modify-write.
    // A grouped split reads the previous dK and dV at each update.
    if gqa_splits > 1 {
        work.l2_bytes += dk_dv_l2;
    }
    // emit_query_range scans span endpoints and document IDs once for
    // every key tile and split. Reuse a packed query mask across its
    // heads, including the bit words and the document plane.
    if surface.has_spans && !walks_keys {
        let id = f64::from(surface.has_key_ids);
        let endpoints = 2.0 * f64::from(surface.span_runs);
        let bit_words = if surface.has_key_bits { block_kv / 32.0 } else { 0.0 };
        let scans = if surface.has_fill { 0.0 } else {
            f64::from(req.seq_q) * tiles.len() as f64 * kv_heads * gqa_split_f
        };
        let queries = walked * f64::from(tile_tokens) * active_heads;
        let support = (endpoints + id) * (queries + scans) + bit_words * queries;
        work.l2_bytes += 4.0 * support;
        work.integer_operations += support;
        work.control += support;
    }
    work.compulsory_l2_bytes = work.l2_bytes.min(work.device_bytes);
    if !walks_keys
        && let Some((l2_cap, resident_slots)) = uncalibrated_l2
        && l2_cap > 0.0
    {
        // On unpinned targets without calibrated L2 bandwidth (e.g. A10, 6 MiB L2), concurrent KV-stationary
        // head bands whose active `Q + dO + dQ` working set exceeds `l2_cap` spill repeated stage reads and
        // `dQ` atomics to DRAM; `gqa_splits > 1` shrinks the per-band query working set proportionally to `gqa`.
        let active_l2_heads = if wave_slots > 0 {
            bwd_bands.widest_band_copies().min(wave_slots).div_ceil(bwd_group_x).max(1)
        } else {
            resident_slots
                .max(1)
                .div_ceil(tiles.len().max(1) as u64)
                .min(copies_per_tile.max(1))
                .div_ceil(bwd_group_x)
                .max(1)
        };
        let dq_row_bytes = if makes.query_grads && makes.adds_query_grads {
            f64::from(req.head_dim) * 4.0
        } else {
            0.0
        };
        let band_q_ws = (active_l2_heads as f64)
            * (gqa as f64)
            * f64::from(req.seq_q)
            * (head_cols * element + value_cols * grad_elem + dq_row_bytes);
        if band_q_ws > l2_cap {
            let q_stage_l2 = split_ctas * pair_stage_l2_mult * walked * stage_bytes * active_heads;
            let clean_q_reuse = (q_stage_l2 - q_bytes).max(0.0);
            let dirty_dq_reuse = if makes.query_grads && makes.adds_query_grads {
                2.0 * (dq_l2_bytes - dq_tensor_bytes).max(0.0)
            } else {
                0.0
            };
            let overflow_frac = (1.0 - l2_cap / band_q_ws).clamp(0.0, 1.0);
            work.device_bytes += (clean_q_reuse + dirty_dq_reuse) * overflow_frac;
        }
    }
    let base_red = default_bwd_global_reduction(plan.family);
    if !walks_keys && makes.query_grads && makes.adds_query_grads {
        let dq_route = if dq_bulk { BwdGlobalReduction::Bulk } else { base_red };
        charge_bwd_global_reduction(&mut work, dq_route, dq_l2_bytes);
    }
    if gqa_splits > 1 && dk_dv_l2 > 0.0 {
        let staged_dk_rope = crate::codegen::attention::hopper_bwd_staged_dk_rope_fits(
            walks_keys,
            hopper_two_walk,
            surface.has_key_rope,
        );
        let dk_route = if staged_dk_rope { BwdGlobalReduction::Quad } else { base_red };
        charge_bwd_global_reduction(&mut work, dk_route, dk_l2);
        charge_bwd_global_reduction(&mut work, base_red, dv_l2);
    }
    let p_stage_bytes = if dq_tmem_ds {
        0.0
    } else if blackwell_pair {
        (if makes.adds_query_grads { 3.0 } else { 2.0 }) * block_q * block_kv * element
    } else if walks_keys || split_bf16_128 || bw_keys_first {
        block_q * block_kv * element
    } else if crate::codegen::attention::plan::makes_gradients(makes) {
        2.0 * block_q * block_kv * element
    } else {
        0.0
    };
    if matches!(plan.family, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma) {
        let warps = (plan.threads_per_block / 32).max(1);
        let kv_2frag = crate::codegen::attention::bwd::mma_sync_bwd_kv_2frag_shape(
            !matches!(plan.family, NvidiaIsaFamily::AmpereAdaMmaSync),
            walks_keys,
            makes.key_grads,
            req.dtype,
            req.split_grads,
            surface.has_key_rope,
            plan.threads_per_block,
            plan.block_kv,
            plan.head_dim,
            plan.value_dim,
        );
        let q_2frag = !surface.has_mma_sync_bwd_q2f_extras
            && !surface.has_spans
            && !surface.has_dropout
            && crate::codegen::attention::bwd::mma_sync_bwd_q_2frag_shape(
                kv_2frag,
                makes.adds_query_grads,
                req.dtype,
                plan.stages,
                req.mask,
                req.softcap,
                plan.gqa_group_tile,
                plan.block_q,
                plan.block_kv,
                req.head_dim,
                plan.head_dim,
                req.value_dim,
                plan.value_dim,
            );
        let (q_rows, q_cols) = if q_2frag {
            let qr = (plan.block_q / 32).max(1);
            (f64::from(qr), f64::from((warps / qr).max(1)))
        } else {
            let qr = (plan.block_q / 16).max(1);
            (f64::from(qr), f64::from((warps / qr).max(1)))
        };
        let (kv_rows, kv_cols) = if walks_keys {
            (q_rows, q_cols)
        } else if kv_2frag {
            let kr = (plan.block_kv / 32).max(1);
            (f64::from(kr), f64::from((warps / kr).max(1)))
        } else {
            let kr = (plan.block_kv / 16).max(1);
            (f64::from(kr), f64::from((warps / kr).max(1)))
        };
        let q_tile = block_q * head_cols * element;
        let do_tile = block_q * value_cols * grad_elem;
        let k_tile = block_kv * head_cols * element;
        let v_tile = block_kv * value_cols * element;
        let p_tile = block_q * block_kv * element;
        let s_dp_reads = q_cols * (q_tile + do_tile) + q_rows * (k_tile + v_tile);
        let dkv_reads = if makes.key_grads {
            kv_cols * (2.0 * p_tile) + kv_rows * (do_tile + q_tile)
        } else {
            0.0
        };
        let dq_reads = if makes.query_grads && (walks_keys || makes.adds_query_grads) {
            q_cols * p_tile + q_rows * k_tile
        } else {
            0.0
        };
        work.shared_bytes = split_ctas * walked * (stage_bytes + p_stage_bytes + s_dp_reads + dkv_reads + dq_reads) * active_heads
            + held_bytes * gqa_split_f;
    } else {
        let wide = crate::codegen::attention::plan::wide_heads(req.dtype, plan.head_dim, plan.value_dim);
        let q_stage = block_q * head_cols * element;
        let do_stage = block_q * value_cols * grad_elem;
        let dk_q_read = block_q * eff_dk_cols * element;
        let dv_do_read = block_q * eff_dv_cols * grad_elem;
        let dq_k_read = block_kv * eff_dq_cols * element;
        let v_stage = block_kv * value_cols * element;
        let per_tile_shared = if plan.family == NvidiaIsaFamily::HopperWgmmaTma {
            let consumers = f64::from(crate::codegen::attention::plan::hopper_bwd_consumers(
                walks_keys,
                wide,
                plan.block_q,
                plan.block_kv,
            ));
            if walks_keys {
                // Query-stationary (`BackwardDq`) stages `K + V`: `wide` (`WarpGrid.cols == 2`) partitions
                // `K`/`V` across its 2 WGs (`consumers / 2 = 1`), while `q_split` (`block_q == 128`) reads
                // full `K + V` (plus a second `V` read when `split_grads` fuses `dO_lo`/`dO_hi` in `dP`,
                // and `eff_dq_cols` of `K` for `dQ`) in both WGs (`consumers = 2`).
                let wg_cols = if wide { 2.0 } else { 1.0 };
                let reads = (consumers / wg_cols)
                    * (stage_bytes
                        + if req.split_grads { v_stage } else { 0.0 }
                        + if makes.query_grads { dq_k_read } else { 0.0 });
                stage_bytes + p_stage_bytes + reads
            } else if hopper_two_walk {
                // Hopper `two_walk_wide` runs Pass::Values (`S` in both WGs + `dV` over `eff_dv_cols`, skipping `dP`)
                // then Pass::Keys (`S` + `dP` in both WGs + `dK` over `eff_dk_cols`, skipping `dV`):
                // `2 * stage_bytes` staged, `P + dS = p_stage_bytes` written, `4*Q + dK_Q + 2*dO + dV_dO` read.
                2.0 * stage_bytes + p_stage_bytes + 4.0 * q_stage + dk_q_read + 2.0 * do_stage + dv_do_read
            } else {
                // Key-stationary single-pass (`BackwardDkvDq`): `q_split` (`block_q == 128`) splits query rows
                // across its 2 WGs so `S`/`dP` reads `Q + dO` once total, and Hopper `D=256` FA3 (`64×64 st>=2`)
                // splits `S^T` (WG 1) vs `dP^T` (WG 2) so each reads once total too.
                let s_dp_reads = (if plan.block_q == 128 || hopper_fa3_d256 { 1.0 } else { consumers }) * stage_bytes;
                let dkv_reads = if !makes.key_grads {
                    0.0
                } else if wide {
                    dk_q_read + dv_do_read
                } else {
                    consumers * stage_bytes
                };
                stage_bytes + p_stage_bytes + s_dp_reads + dkv_reads
            }
        } else {
            // Keys-first kernels (`Tcgen05KeysFirst`, `Tcgen05PairedKeys64`, and 5-MMA `pair_ws_3wg`)
            // stage `LSE + D + lse_tail` (`768 B`/CTA) into SMEM and read it back in Compute WGs.
            let kf_stats_shared = if bw_keys_first || bw_pair_keys64 || pair_ws_3wg {
                2.0 * stats_tile_l2
            } else {
                0.0
            };
            split_ctas * (pair_stage_l2_mult * stage_bytes + p_stage_bytes + stage_bytes) + kf_stats_shared
        };
        work.shared_bytes = walked * per_tile_shared * active_heads + held_bytes * gqa_split_f;
    }
    if matches!(
        plan.family,
        NvidiaIsaFamily::AmpereAdaMmaSync
            | NvidiaIsaFamily::BlackwellConsumerMmaTma
            | NvidiaIsaFamily::HopperWgmmaTma
    ) {
        work.control += 2.0 * split_ctas * walked * f64::from(plan.threads_per_block) * active_heads;
    }
    work.kernels = 1.0;
    let mmas_per_step = 2.0
        + if makes.key_grads { if blackwell_split { 1.0 } else { 2.0 } } else { 0.0 }
        + if makes.query_grads && (walks_keys || makes.adds_query_grads) { 1.0 } else { 0.0 }
        + if hopper_two_walk { 1.0 } else { 0.0 };
    // Hopper `two_walk_wide` runs both walks sequentially on the same CTA, doubling barriers and TMA ring copies
    // while adding the repeated `S` contraction's `block_kv` columns to the serial chain.
    let chain_walks = if hopper_two_walk { 2.0 } else { 1.0 };
    let chain_key_widths = if blackwell_split { head_cols } else { key_widths };
    // On Blackwell split, the `dK+dQ` CTA holds `K + V` (while `dV` holds `K`), so the longest CTA
    // prologue copy is `K + V` in both split and unsplit query walks.
    let held_cta_bytes = if walks_keys {
        block_q * (head_cols * element + value_cols * grad_elem)
    } else if blackwell_pair {
        0.5 * block_kv * ((if makes.adds_query_grads { 2.0 } else { 1.0 }) * head_cols + value_cols) * element
    } else {
        block_kv * (head_cols + value_cols) * element
    };
    let epilogue_bytes = if walks_keys {
        block_q * head_cols * 4.0
    } else if makes.key_grads {
        let cta_kv = if blackwell_pair { 0.5 * block_kv } else { block_kv };
        cta_kv * (if blackwell_split { head_cols.max(value_cols) } else { head_cols + value_cols }) * 4.0
    } else {
        0.0
    };
    let (stores, store_bytes, reduced_stores, reduced_store_bytes) = if epilogue_bytes > 0.0 {
        if gqa_splits > 1 {
            (0.0, 0.0, 1.0, epilogue_bytes)
        } else {
            (1.0, epilogue_bytes, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let bwd_bar_mult = if (blackwell_pair && !pair_ws_3wg && !bw_pair_keys64)
        || matches!(plan.family, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma)
    {
        2.0
    } else {
        1.0
    };
    // 1-CTA `128Q × 128K` runs 2 half-Q compute WGs + 1-tile-ahead `S^T` (`TURNS = 1`), while 2-CTA
    // `Tcgen05PairedKeys64` runs 2 ping-pong compute WGs (`TURNS = 2`).
    let (chain_products, chain_columns, chain_barriers) = if bw_keys_first {
        (
            (2.0 * longest + 3.0) * split_mult,
            longest * (1.5 * block_q) + chain_key_widths,
            longest * chain_walks,
        )
    } else if bw_pair_keys64 {
        let pk_turns = causal_wave_schedule(&tiles, copies_per_tile, bwd_bands, wave_slots, 0, gqa, 2).0;
        (
            (2.0 * pk_turns + 2.0) * split_mult,
            pk_turns * (2.0 * block_q) + chain_key_widths,
            pk_turns * chain_walks,
        )
    } else if bw_ws_dq {
        // 2-WG (`256t`) warp-specialized `dO`-in-TMEM `3K+2V` `BackwardDq`: `dQ_t -> S_{t+1} -> dP_{t+1}` runs
        // continuously on the detached MMA warp while WG0 overlaps softmax/dS with `dQ_t`.
        (
            (2.0 * longest + 1.0) * split_mult,
            longest * (2.0 * block_kv) + dq_widths,
            longest * chain_walks,
        )
    } else {
        (
            longest * mmas_per_step * split_mult,
            longest * ((if hopper_two_walk { 3.0 } else { 2.0 }) * block_kv + chain_key_widths + dq_widths),
            longest * chain_walks * bwd_bar_mult,
        )
    };
    // Support lives outside the tensor-copy ring. With keys stationary,
    // every split starts its own walk over the start/end and bit planes.
    // Count distinct 128-byte lines across the query rows once per CTA:
    // later heads on that CTA reuse them. A query-stationary pass walks
    // successive key words and ID lines, as in the forward softmax.
    let support_rounds = if surface.has_spans {
        let ids = f64::from(surface.has_key_ids);
        let words = f64::from(plan.block_kv.div_ceil(32));
        // The extra word aligns a predicate vector whose first key is
        // inside a word (the same load as forward's bit_words).
        let bits = if surface.has_key_bits { words + 1.0 } else { 0.0 };
        if walks_keys {
            longest * (bits + ids * words)
        } else {
            let scans = if surface.has_fill { 0.0 } else {
                // emit_query_range unrolls four independent reads in
                // a lane. IDs precede the start and end planes.
                let scan_lines = f64::from(req.seq_q.div_ceil(32));
                scan_lines * (2.0 * f64::from(surface.span_runs) + ids) / 4.0
            };
            let rows = (longest / gqa as f64 * f64::from(tile_tokens)).min(f64::from(req.seq_q));
            let lines = (rows / 32.0).ceil();
            // The pre-scan must finish before issuing the selected
            // tiles. Its word loads are distinct from masking scores.
            let skip_words = if crate::codegen::attention::bwd::skips_bit_chunks(
                plan.block_kv, surface.has_key_bits, surface.has_fill, surface.ordered_delta,
                surface.has_dropout && plan.family == NvidiaIsaFamily::HopperWgmmaTma,
            ) { words } else { 0.0 };
            scans + lines * (2.0 * f64::from(surface.span_runs) + ids + bits + skip_words)
        }
    } else {
        0.0
    };
    let waiting_on_owners = if missed > 0.0 {
        // A split's terminal dK/dV reductions compete for the same
        // destination sectors. Count one vector per participating lane,
        // using the measured global atomic latency when a device has no
        // more specific store-reduction curve.
        let atomic = hardware.and_then(|hw| hw.sync_atom_relaxed_gpu.zip(hw.clock_mhz));
        let mut seconds = 0.0;
        if let Some((cycles, mhz)) = atomic
            && let Ok(facts) = NvidiaTargetFacts::for_sm(target_sm)
            && let Ok(target) = priced_target(&facts)
            && target.spec().store_reduce_latency().is_none()
        {
            // Each lane addresses a distinct gradient row.
            let lanes = block_kv.min(f64::from(plan.threads_per_block));
            let bytes = match base_red {
                BwdGlobalReduction::Quad => 16.0,
                BwdGlobalReduction::Pair => 8.0,
                BwdGlobalReduction::Scalar => 4.0,
                BwdGlobalReduction::Bulk => epilogue_bytes,
            };
            // A 16-byte row-strided update occupies a 32-byte sector.
            // The next vector of that row updates the other half of
            // the same sector and cannot be merged with this one.
            let sectors = if matches!(base_red, BwdGlobalReduction::Quad) { 32.0 / bytes } else { 1.0 };
            seconds = missed * sectors * epilogue_bytes / (lanes * bytes) * f64::from(cycles) / (mhz * 1e6);
        }
        seconds
    } else {
        0.0
    };
    let waited = Chain {
        seconds: waiting_on_owners,
        products: chain_products,
        columns: chain_columns,
        barriers: chain_barriers,
        whole_copies: 1.0 + support_rounds,
        whole_copy_bytes: held_cta_bytes,
        stores,
        store_bytes,
        reduced_stores,
        reduced_store_bytes,
        ..Chain::default()
    };
    // Ping-pong `split_bf16_128`, asymmetric `dq_asym` (`2*K + 1*V`), asymmetric `asym_q_ring` (`2*Q + 1*dO`),
    // and 5-MMA `pair_ws_3wg` (`2`-stage `Q_row/dO_row` + `stats`, independent `dO_col`/`Q_col` early release)
    // overlap TMA copies with compute despite `plan.stages == 1`; WS `3K+2V` `BackwardDq` runs 3 K stages.
    let eff_stages = if bw_ws_dq {
        3
    } else if keys_first_stages.is_some() || pair_ws_3wg {
        2
    } else if split_bf16_128 || dq_asym || asym_q_ring {
        plan.stages.max(2)
    } else {
        plan.stages
    };
    let ring = (tiles.iter().copied().max().unwrap_or(0) * gqa).min(u64::from(eff_stages));
    let chain_copies = longest * chain_walks;
    let chain_stage_bytes = if blackwell_pair { 0.5 * pair_stage_l2_mult * stage_bytes } else { stage_bytes };
    work.chains = vec![match u32::try_from(ring).ok().and_then(NonZeroU32::new) {
        Some(stages) if stages.get() > 1 => {
            Chain { copies: chain_copies, copy_bytes: chain_copies * chain_stage_bytes, stages, ..waited }
        }
        _ => Chain {
            whole_copies: waited.whole_copies + chain_copies,
            whole_copy_bytes: waited.whole_copy_bytes + chain_copies * chain_stage_bytes,
            ..waited
        },
    }];
    // Mirror `attention/mod.rs:2081-2088` `zeroed_ret_indices`: pre-launch zero-fill for atomic `dQ` when
    // the caller contract omits `dQ_zeros` (`caller_two_passes`) plus split `dK`/`dV` once when `gqa_splits > 1`.
    let zero_dq_bytes = if !walks_keys && makes.query_grads && makes.adds_query_grads && surface.caller_two_passes {
        dq_tensor_bytes
    } else {
        0.0
    };
    let zero_dkv_bytes = if !walks_keys && gqa_splits > 1 { dk_dv_writes } else { 0.0 };
    Some((work, zero_dq_bytes + zero_dkv_bytes, tail_imbalance))
}

#[cfg(test)]
fn attention_launch_geometry_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Option<Vec<(Work, LaunchGeometry, u32)>> {
    let entries = attention_launch_entries_with_grid(req, plan, grid_z, surface, facts).unwrap()?;
    Some(entries.into_iter().map(|(w, g, regs, _, _, _)| (w, g, regs)).collect())
}

type AttentionLaunchEntry = (Work, LaunchGeometry, u32, i64, Option<rime_facts::work::Serial>, f64);

struct AttentionLaunches {
    entries: Vec<AttentionLaunchEntry>,
    tail_imbalance: Option<f64>,
}

#[cfg(test)]
fn attention_launch_entries_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<Option<Vec<AttentionLaunchEntry>>, AttentionPlanError> {
    Ok(attention_launch_entries_with_grid_and_balance(req, plan, grid_z, surface, facts)?.map(|l| l.entries))
}

fn attention_launch_entries_with_grid_and_balance(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<Option<AttentionLaunches>, AttentionPlanError> {
    let (
        work,
        programs,
        feature_programs,
        threads_override,
        smem_bytes,
        resident,
        serial,
        zero_dkv_bytes,
        live_regs,
        issue_ilp,
        tail_imbalance,
    ) =
        match req.kind {
            AttentionScheduleKind::PrefillForward
            | AttentionScheduleKind::DecodeDirect
            | AttentionScheduleKind::DecodeSplitKv
                if plan.uses_tensor_core =>
            {
                let p_ctas = persistent_decode_batch_ctas(req, plan, surface.persistent_decode, facts);
                let eff_plan = normalized_decode_plan(req, plan, p_ctas > 0, *facts)?;
                let is_decode = matches!(req.kind, AttentionScheduleKind::DecodeDirect | AttentionScheduleKind::DecodeSplitKv);
                let packed = eff_plan.gqa_group_tile.max(1);
                let tile_tokens = (eff_plan.block_q / packed).max(1);
                let groups = if packed > 1 { (effective_gqa(req, grid_z) / packed).max(1) } else { 1 };
                let head_programs = if packed > 1 {
                    i64::from(req.num_kv_heads) * i64::from(grid_z.1.max(1)) * i64::from(groups)
                } else {
                    i64::from(req.num_q_heads) * i64::from(grid_z.0.max(1))
                };
                let kv_splits = if is_decode { i64::from(eff_plan.kv_splits.max(1)) } else { 1 };
                let q_tiles_i64 = i64::from(req.seq_q.div_ceil(tile_tokens));
                let part_ctas_i64 = i64::from(forward_part_ctas(
                    eff_plan.family,
                    req.dtype,
                    req.values_in_key,
                    req.staged_key_bytes,
                    eff_plan.block_q,
                    eff_plan.block_kv,
                    eff_plan.value_dim,
                ));
                let base_mult = q_tiles_i64
                    * head_programs
                    * kv_splits
                    * i64::from(eff_plan.cluster_ctas.max(1))
                    * part_ctas_i64;
                let feature_programs = base_mult * i64::from(req.batch);
                let programs = if p_ctas > 0 { base_mult * i64::from(p_ctas) } else { feature_programs };
                let consumers = match eff_plan.family {
                    NvidiaIsaFamily::BlackwellTcgen05Tmem => {
                        blackwell_prefill_consumers(eff_plan.block_q / if eff_plan.uses_cta_group_2 { 2 } else { 1 })
                    }
                    NvidiaIsaFamily::HopperWgmmaTma => (eff_plan.block_q / 64).max(1),
                    _ => 1,
                };
                let blackwell = eff_plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem;
                let cta_div = if eff_plan.uses_cta_group_2 { 2 } else { 1 };
                let raw_part = value_part(false, eff_plan.value_dim);
                let shares = prefill_pv_k(blackwell, false, req.dtype, eff_plan.block_kv)
                    .ok()
                    .and_then(|pv_k| {
                        let pb = req.dtype.checked_tile_bytes(raw_part)?;
                        let vb = req.dtype.checked_tile_bytes(eff_plan.value_dim)?;
                        Some(values_share_keys(
                            false,
                            req.values_in_key,
                            req.staged_key_bytes,
                            cta_div,
                            eff_plan.block_kv,
                            pv_k,
                            pb,
                            vb,
                        ))
                    })
                    .unwrap_or(false);
                let bw_choice = blackwell_fwd_choice_for_plan(
                    req,
                    &eff_plan,
                    p_ctas > 0,
                    shares,
                    surface,
                    *facts,
                );
                let final_smem = bw_choice.map(|c| c.smem_bytes).unwrap_or(eff_plan.smem_bytes);
                let bw_lookahead = if blackwell {
                    let k_stages = if bw_choice.is_some_and(|c| c.split_kv_3k2v) { 3 } else { eff_plan.stages };
                    let n_pv_u32 = crate::codegen::attention::plan::pair_value_cols(
                        req.dtype,
                        raw_part,
                        eff_plan.uses_cta_group_2,
                    )
                    .unwrap_or(raw_part);
                    blackwell_prefill_lookahead(consumers, eff_plan.block_kv, n_pv_u32, k_stages, 512)
                } else {
                    1
                };
                let mma_split_frags = mma_sync_fwd_split_kv_frags(req, &eff_plan, surface);
                let base_threads = if blackwell && !eff_plan.uses_cta_group_2 && consumers == 1 {
                    192
                } else if matches!(
                    eff_plan.family,
                    NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma
                ) && eff_plan.block_q == 128
                    && eff_plan.stages == 1
                    && mma_split_frags != Some(2)
                {
                    256
                } else {
                    eff_plan.threads_per_block
                };
                let threads = if p_ctas > 0 {
                    256
                } else {
                    crate::codegen::attention::plan::blackwell_fwd_promote_2cta_threads(
                        *facts,
                        cta_div,
                        eff_plan.block_kv,
                        base_threads,
                        eff_plan.tmem_columns,
                        final_smem,
                    )
                };
                let (mma_live, mma_cap) = mma_sync_live_regs_and_cap(req, &eff_plan, false, threads, facts);
                let reg_cap = blackwell_fwd_reg_resident_cap(
                    facts,
                    &eff_plan,
                    p_ctas > 0,
                    consumers,
                    threads,
                    final_smem,
                )
                .min(hopper_setmaxnreg_resident_cap(facts, threads))
                .min(mma_cap);
                let resident = i64::from(
                    attention_cta_resident(threads, final_smem, eff_plan.tmem_columns, facts)
                        .min(reg_cap)
                        .max(1),
                );
                let fwd_remaps = (eff_plan.cluster_ctas == 1 || eff_plan.uses_cta_group_2)
                    && !is_decode
                    && p_ctas == 0
                    && req.mask == AttentionMask::Causal
                    && !surface.has_fill
                    && !(matches!(eff_plan.family, NvidiaIsaFamily::AmpereAdaMmaSync) && surface.has_rounds);
                let wave_slots = if fwd_remaps {
                    u64::from(facts.multiprocessors).saturating_mul(resident as u64)
                } else {
                    0
                };
                let copies_per_tile = (programs as u64) / (q_tiles_i64.max(1) as u64);
                let Some((work, smem_override, tail_imbalance)) = attention_work_with_grid_waves(
                    req,
                    &eff_plan,
                    grid_z,
                    surface,
                    p_ctas,
                    *facts,
                    copies_per_tile,
                    wave_slots,
                ) else {
                    return Ok(None);
                };
                debug_assert_eq!(smem_override.unwrap_or(eff_plan.smem_bytes), final_smem);
                // Single-warpgroup decode CTAs (`consumers == 1`) and unoverlapped single-consumer Blackwell
                // prefill CTAs (`lookahead < 2`, e.g. `128x128 st=1` or `256x64 st=2` pair) serialize tensor +
                // softmax issue unless multiple CTAs/SM overlap; `lookahead >= 2` and 2-WG CTAs overlap them.
                let serial = ((is_decode || (blackwell && bw_lookahead < 2)) && consumers == 1)
                    .then_some(rime_facts::work::Serial { consumers: 1, ahead: 0.0 });
                // 4-warp 2-fragment split-KV forward runs two independent 16-row fragments per warp (2x ILP).
                let issue_ilp = if mma_split_frags == Some(2) { 2.0 } else { 1.0 };
                (
                    work,
                    programs,
                    feature_programs,
                    threads,
                    final_smem,
                    resident,
                    serial,
                    0.0,
                    mma_live,
                    issue_ilp,
                    tail_imbalance,
                )
            }
            AttentionScheduleKind::PrefillBackward
                if !crate::codegen::attention::plan::delta_of_output(true, req.makes) =>
            {
                let walks_keys = crate::codegen::attention::plan::backward_walks_keys(true, req.makes);
                let packed = plan.gqa_group_tile.max(1);
                let tile_tokens = (plan.block_q / packed).max(1);
                let group = (effective_gqa(req, grid_z) / packed).max(1);
                let Some(gqa_splits_u32) = (if walks_keys { Some(1) } else { validated_gqa_splits(group, surface) }) else {
                    return Ok(None);
                };
                let heads = if walks_keys { 1 } else { group / gqa_splits_u32 };
                let multi_tile = crate::codegen::attention::mask_may_walk_multiple_tiles(
                    walks_keys,
                    req.mask,
                    tile_tokens,
                    plan.block_kv,
                    heads,
                );
                let single_visit = if plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem
                    && !req.makes.adds_query_grads
                    && req.makes.query_grads
                {
                    crate::codegen::attention::SingleVisit::of(
                        walks_keys,
                        req.makes.key_grads,
                        !multi_tile,
                        req.dtype,
                        plan.block_kv,
                        plan.head_dim,
                        plan.value_dim,
                    )
                } else {
                    None
                };
                let base_tmem = single_visit.as_ref().map_or(plan.tmem_columns, |s| s.columns);
                let bw_cfg = crate::codegen::attention::bwd::BlackwellBwdCfg {
                    family: plan.family,
                    walks_keys,
                    uses_cta_group_2: plan.uses_cta_group_2,
                    dtype: req.dtype,
                    swizzle: plan.swizzle,
                    block_q: plan.block_q,
                    block_kv: plan.block_kv,
                    head_dim: req.head_dim,
                    head_cols: plan.head_dim,
                    value_dim: req.value_dim,
                    value_cols: plan.value_dim,
                    stages: plan.stages,
                    packed_heads: packed,
                    key_grads: req.makes.key_grads,
                    query_grads: crate::codegen::attention::plan::makes_gradients(req.makes),
                    adds_query_grads: req.makes.adds_query_grads,
                    delta: req.makes.delta_of_output,
                    split_grads: req.split_grads,
                    bias_grads: req.makes.bias_grads,
                    has_spans: surface.has_spans,
                    pk64_sparse_bits: surface.has_pk64_sparse_bits,
                    has_dropout: surface.has_dropout,
                    has_fill: surface.has_fill,
                    disallowed_surface: surface.has_keys_first_disallowed || req.has_sinks,
                    pk64_disallowed_surface: surface.has_pk64_disallowed || req.has_sinks,
                    multi_tile,
                };
                let bw_kf_smem = crate::codegen::attention::bwd::blackwell_bwd_keys_first_cfg(bw_cfg)
                    .then(|| {
                        crate::codegen::attention::bwd::blackwell_bwd_keys_first_smem(
                            plan.head_dim,
                            plan.stages,
                            facts.max_smem_bytes,
                        )
                    })
                    .flatten();
                let bw_pk64_smem = crate::codegen::attention::bwd::blackwell_bwd_paired_keys64_cfg(bw_cfg)
                    .then(|| {
                        crate::codegen::attention::bwd::blackwell_bwd_paired_keys64_smem(
                            plan.head_dim,
                            plan.value_dim,
                            plan.stages,
                            bw_cfg.pk64_sparse_bits,
                            tile_tokens,
                            facts.max_smem_bytes,
                        )
                    })
                    .flatten();
                let bw_pair_3wg = bw_pk64_smem.is_none()
                    && plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem
                    && !walks_keys
                    && crate::codegen::attention::bwd::blackwell_pair_bwd_ws_3wg_cfg(
                        plan.uses_cta_group_2,
                        req.makes.adds_query_grads,
                        req.makes.delta_of_output,
                    );
                let bw_ws_dq = crate::codegen::attention::bwd::blackwell_ws_dq_cfg(
                    bw_cfg,
                    req.softcap,
                    surface.has_ws_dq_disallowed || req.has_sinks,
                    || crate::codegen::attention::max_walked_tiles_for_mask(
                        walks_keys,
                        req.mask,
                        tile_tokens,
                        plan.block_kv,
                        1,
                    ),
                    facts.max_smem_bytes,
                );
                let h_fa3_d256_smem = is_hopper_fa3_d256_bwd(req, plan, walks_keys, surface)
                    .then(|| {
                        crate::codegen::attention::bwd::hopper_fa3_d256_smem(
                            req.makes.adds_query_grads,
                            facts.max_smem_bytes,
                        )
                    })
                    .flatten();
                let (final_tmem, final_smem, eff_threads, asym_flag) = if let Some(kf_smem) = bw_kf_smem {
                    (512, kf_smem, 512, false)
                } else if let Some(pk64_smem) = bw_pk64_smem {
                    (base_tmem, pk64_smem, 384, false)
                } else if let Some((ws_smem, ws_tmem)) = bw_ws_dq {
                    (ws_tmem, ws_smem, 256, false)
                } else if bw_pair_3wg {
                    let pair_smem = crate::codegen::attention::bwd::blackwell_pair_64q_smem(
                        plan.head_dim,
                        plan.value_dim,
                        plan.stages,
                        facts.max_smem_bytes,
                    );
                    (pair_smem.map_or(base_tmem, |_| 512), pair_smem.unwrap_or(plan.smem_bytes), 384, false)
                } else if let Some(h256_smem) = h_fa3_d256_smem {
                    (base_tmem, h256_smem, 384, false)
                } else {
                    let ft = crate::codegen::attention::blackwell_bwd_wide_tmem(
                        plan.family,
                        walks_keys,
                        plan.uses_cta_group_2,
                        plan.block_kv,
                        plan.head_dim,
                        plan.value_dim,
                        req.makes.key_grads,
                        req.makes.delta_of_output,
                        req.split_grads,
                        single_visit.is_some(),
                        multi_tile,
                        base_tmem,
                        plan.smem_bytes,
                        facts.max_smem_bytes,
                    );
                    let asym_smem = crate::codegen::attention::blackwell_bwd_asym_q_ring(
                        plan.family,
                        walks_keys,
                        plan.uses_cta_group_2,
                        req.dtype,
                        plan.block_q,
                        plan.block_kv,
                        plan.head_dim,
                        plan.value_dim,
                        plan.stages,
                        req.makes.key_grads,
                        req.makes.adds_query_grads,
                        req.makes.delta_of_output,
                        req.split_grads,
                        req.makes.bias_grads,
                        surface.has_spans,
                        multi_tile,
                        ft,
                        plan.smem_bytes,
                        facts.max_smem_bytes,
                    );
                    (ft, asym_smem.unwrap_or(plan.smem_bytes), plan.threads_per_block, asym_smem.is_some())
                };
                let (tile_axis_n, programs) = if walks_keys {
                    let head_programs = if packed > 1 {
                        i64::from(req.num_kv_heads)
                            * i64::from(grid_z.1.max(1))
                            * i64::from((effective_gqa(req, grid_z) / packed).max(1))
                    } else {
                        i64::from(req.num_q_heads) * i64::from(grid_z.0.max(1))
                    };
                    let n = i64::from(req.seq_q.div_ceil(tile_tokens));
                    (n, n * i64::from(req.batch) * head_programs)
                } else {
                    let split_ctas = if plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem
                        && !plan.uses_cta_group_2
                        && crate::codegen::attention::plan::splits_key_tile(
                            plan.block_kv,
                            plan.head_dim,
                            plan.value_dim,
                            req.makes.key_grads,
                        )
                    {
                        2i64
                    } else {
                        1i64
                    };
                    let kv_heads = i64::from(req.batch) * i64::from(req.num_kv_heads) * i64::from(grid_z.1.max(1));
                    let n = i64::from(req.seq_kv.div_ceil(plan.block_kv));
                    (
                        n,
                        n * split_ctas * i64::from(plan.cluster_ctas.max(1)) * kv_heads * i64::from(gqa_splits_u32),
                    )
                };
                let (mma_live, mma_cap) =
                    mma_sync_live_regs_and_cap(req, plan, true, eff_threads, facts);
                let resident = i64::from(
                    attention_cta_resident(eff_threads, final_smem, final_tmem, facts)
                        .min(hopper_setmaxnreg_resident_cap(facts, eff_threads))
                        .min(mma_cap)
                        .max(1),
                );
                let sms = u64::from(facts.multiprocessors.max(1));
                let bwd_remaps = req.mask == AttentionMask::Causal
                    && !surface.has_fill
                    && !surface.has_spans
                    && if walks_keys {
                        matches!(
                            plan.family,
                            NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
                        )
                    } else {
                        !surface.has_deterministic && !req.makes.ordered_band
                    };
                let resident_slots = sms.saturating_mul(resident as u64);
                let wave_slots = if bwd_remaps { resident_slots } else { 0 };
                let uncalibrated_l2 = if pricing_sku(facts.target_sm)
                    .and_then(rime_facts::catalog::pinned_facts_for)
                    .is_none()
                    && let Ok(target) = priced_target(facts)
                    && target.spec().l2_rate().is_none()
                {
                    target.spec().l2_bytes.map(|b| (b as f64, resident_slots))
                } else {
                    None
                };
                let copies_per_tile = (programs as u64) / (tile_axis_n.max(1) as u64);
                let Some((work, zero_dkv_bytes, tail_imbalance)) = backward_attention_work_with_grid_waves(
                    req,
                    plan,
                    grid_z,
                    surface,
                    copies_per_tile,
                    (wave_slots, sms, facts.target_sm),
                    asym_flag,
                    bw_kf_smem.map(|_| plan.stages),
                    bw_pair_3wg,
                    bw_pk64_smem.is_some(),
                    bw_ws_dq.is_some(),
                    uncalibrated_l2,
                ) else {
                    return Ok(None);
                };
                (
                    work,
                    programs,
                    programs,
                    eff_threads,
                    final_smem,
                    resident,
                    None,
                    zero_dkv_bytes,
                    mma_live,
                    1.0,
                    tail_imbalance,
                )
            }
            _ => return Ok(None),
        };
    let main_launch = (work, (programs, resident, threads_override, smem_bytes), live_regs, feature_programs, serial, issue_ilp);
    let entries = if zero_dkv_bytes > 0.0 {
        let (zero_work, zero_geom, zero_regs) = zero_fill_launch(zero_dkv_bytes, facts);
        vec![(zero_work, zero_geom, zero_regs, zero_geom.0, None, 1.0), main_launch]
    } else {
        vec![main_launch]
    };
    Ok(Some(AttentionLaunches { entries, tail_imbalance }))
}

/// Predicted seconds of a prefill forward or backward launch of `plan` with explicit `grid_z = (q_heads, kv_heads)`
/// and `surface` flags (`has_spans`, `has_dropout`, `split_products`).
pub fn attention_plan_seconds_with_surface(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, AttentionPlanError> {
    attention_plan_rank_key_with_grid(req, plan, grid_z, surface, facts)
}

/// Predicted seconds of a prefill forward or backward launch of `plan` with explicit `grid_z = (q_heads, kv_heads)`.
pub fn attention_plan_seconds_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, AttentionPlanError> {
    attention_plan_seconds_with_surface(req, plan, grid_z, AttentionCostSurface::default(), facts)
}

/// Predicted seconds of a prefill forward or backward launch of `plan`, which `facts`' planner derived for `req`.
/// `None` for the other kinds, which `attention_work` does not describe.
pub fn attention_plan_seconds(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, AttentionPlanError> {
    attention_plan_seconds_with_grid(req, plan, (1, 1), facts)
}

/// Within-group candidate rank key (lower is better) for a prefill forward launch of `plan`.
pub fn attention_plan_rank_key(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, AttentionPlanError> {
    attention_plan_rank_key_with_grid(req, plan, (1, 1), AttentionCostSurface::default(), facts)
}

fn analytic_seconds_of_entries(
    entries: &[AttentionLaunchEntry],
    facts: &NvidiaTargetFacts,
    main_tail_imbalance: Option<f64>,
) -> Result<f64, AttentionPlanError> {
    let target = priced_target(facts).map_err(AttentionPlanError::Legalize)?;
    let sms = u64::from(facts.multiprocessors.max(1));
    let launch_ov = target.spec().launch_seconds().unwrap_or(0.0);
    let mut analytic = 0.0;
    for (idx, (work, (programs, resident, threads, _), _, _, serial, issue_ilp)) in entries.iter().enumerate() {
        let eff_warps = (f64::from(*threads) / 32.0) * *issue_ilp;
        // Only the remapped non-uniform main launch (`idx + 1 == entries.len()`, never a pre-launch
        // zero-fill, uniform grid, or deterministic backward) replaces the uniform-CTA partial-wave
        // charge with the derived `tail_imbalance` from its actual tail tile lengths.
        let is_main = idx + 1 == entries.len();
        analytic += if is_main
            && let Some(imbalance) = main_tail_imbalance
        {
            let wave_slots = sms.saturating_mul((*resident).max(1) as u64);
            let full = (*programs as u64).div_ceil(wave_slots).saturating_mul(wave_slots);
            let eff_programs = i64::try_from(full).unwrap_or(*programs);
            let mut no_chain = work.clone();
            no_chain.chains.clear();
            let throughput_base = launch_seconds(&no_chain, eff_programs, &target, *resident, eff_warps, *serial);
            let scaled_throughput = ((throughput_base - launch_ov).max(0.0) * imbalance) + launch_ov;
            let chain_floor = launch_seconds(work, eff_programs, &target, *resident, eff_warps, *serial);
            scaled_throughput.max(chain_floor)
        } else {
            launch_seconds(work, *programs, &target, *resident, eff_warps, *serial)
        };
    }
    Ok(analytic)
}

/// Single source of truth for whether an attention schedule ranks candidates by pure hardware physics
/// (`attention_analytic_seconds_with_grid`) rather than legacy GBDT residuals: prefill forward on Ampere/Hopper/
/// Blackwell and dense (`!has_spans`) prefill backward on Ampere/Hopper/Blackwell.
pub fn attention_uses_analytic_ranking(
    kind: AttentionScheduleKind,
    family: NvidiaIsaFamily,
    has_spans: bool,
) -> bool {
    matches!(
        family,
        NvidiaIsaFamily::BlackwellTcgen05Tmem
            | NvidiaIsaFamily::HopperWgmmaTma
            | NvidiaIsaFamily::AmpereAdaMmaSync
    ) && (kind == AttentionScheduleKind::PrefillForward
        || (kind == AttentionScheduleKind::PrefillBackward && !has_spans))
}

/// Executable identity within one attention call. BSHD puts heads on Z
/// whereas flattened BHSD incorporates them into the row and head counts.
#[derive(Clone, Copy, PartialEq, Eq)]
struct AttentionGeometry {
    dimensions: [u32; 10],
    tile: [u32; 9],
}

fn attention_geometry(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid: (u32, u32),
    surface: AttentionCostSurface,
) -> AttentionGeometry {
    let backward = req.kind == AttentionScheduleKind::PrefillBackward;
    // Backward output mask: bit 0 dQ, bit 1 dKV, bit 2 dBias, bit 3 delta.
    let pass = if backward {
        u32::from(req.makes.query_grads) | (u32::from(req.makes.key_grads) << 1)
            | (u32::from(req.makes.bias_grads) << 2) | (u32::from(req.makes.delta_of_output) << 3)
    } else {
        0
    };
    AttentionGeometry {
        dimensions: [req.batch, req.seq_q, req.seq_kv, req.num_q_heads * grid.0,
            req.num_kv_heads * grid.1, req.head_dim, req.value_dim, u32::from(backward), grid.0, grid.1],
        tile: [plan.block_q, plan.block_kv, plan.stages, plan.cluster_ctas, plan.kv_splits,
            surface.packed_heads.max(1), surface.gqa_splits.max(1), pass, u32::from(backward && req.makes.adds_query_grads)],
    }
}

/// Prices belong to one operator. Keep them through head-split and pass
/// competition and final launch accounting, never across unrelated calls.
#[derive(Default)]
pub struct AttentionPrices(std::cell::RefCell<Vec<(AttentionGeometry, f64)>>);

impl AttentionPrices {
    pub fn posterior(
        &self, request: &AttentionPlanRequest, plan: &AttentionLaunchPlan,
        grid: (u32, u32), surface: AttentionCostSurface,
    ) -> Option<f64> {
        let identity = attention_geometry(request, plan, grid, surface);
        self.0.borrow().iter().rev().find_map(|&(key, price)| (key == identity).then_some(price))
    }
}

/// An explicit initialization is a separate row launch. Its memory-only
/// work belongs to the clear, not to the attention kernel's graph or
/// its simulator measurement. Charge it once on the same node clock.
fn attention_program<'a>(
    entries: &'a [AttentionLaunchEntry], facts: &NvidiaTargetFacts,
) -> Result<(&'a [AttentionLaunchEntry], f64), AttentionPlanError> {
    let (main, clearing) = entries.split_last().ok_or(AttentionPlanError::TileUnsupportedOnFamily)?;
    let mut extra = 0.0;
    for (work, ..) in clearing {
        extra += calibrated_zero_fill_seconds(work.device_bytes as u64, facts)
            .map_err(AttentionPlanError::Legalize)?;
    }
    Ok((std::slice::from_ref(main), extra))
}

fn attention_finalist(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<Finalist, AttentionPlanError> {
    let AttentionLaunches { entries, tail_imbalance } =
        attention_launch_entries_with_grid_and_balance(req, plan, grid, surface, facts)?
            .ok_or(AttentionPlanError::TileUnsupportedOnFamily)?;
    let (entries, clear) = attention_program(&entries, facts)?;
    let base = analytic_seconds_of_entries(entries, facts, tail_imbalance)?;
    let decode = matches!(req.kind, AttentionScheduleKind::DecodeDirect | AttentionScheduleKind::DecodeSplitKv);
    let family = if decode { "decode" } else { "attention" };
    score_launches_with_features(facts, family, entries, |sku, _, launches, _| {
        let geometry = attention_geometry(req, plan, grid, surface);
        let mut item = finalist(sku, family, launches, base, geometry.dimensions.to_vec(), geometry.tile.to_vec())?;
        item.auxiliary = clear;
        Ok::<_, rime_facts::bounds::BoundsError>(item)
    }).map_err(AttentionPlanError::Legalize)
}

fn attention_plan_rank_pair_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<Option<(f64, f64)>, AttentionPlanError> {
    let Some(AttentionLaunches { entries: launches, tail_imbalance }) =
        attention_launch_entries_with_grid_and_balance(req, plan, grid_z, surface, facts)?
    else {
        return Ok(None);
    };
    let on_chip: f64 = launches.iter().map(|(w, ..)| w.shared_bytes + w.l2_bytes).sum();
    let analytic = attention_uses_analytic_ranking(req.kind, plan.family, surface.has_spans);
    if analytic && PlanningContext::cache_id() == 0 {
        return Ok(Some((analytic_seconds_of_entries(&launches, facts, tail_imbalance)?, on_chip)));
    }
    let (main, clear) = attention_program(&launches, facts)?;
    let base = analytic_seconds_of_entries(main, facts, tail_imbalance)?;
    let key = clear + score_launches_with_features(facts, "attention", main,
        |sku, family, entries, _| rank_key(sku, family, entries, base))
        .map_err(AttentionPlanError::Legalize)?;
    Ok(Some((key, on_chip)))
}

fn attention_plan_rank_key_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, AttentionPlanError> {
    Ok(attention_plan_rank_pair_with_grid(req, plan, grid_z, surface, facts)?.map(|(k, _)| k))
}

type PrefillAttentionCacheKey = (u64, AttentionPlanRequest, NvidiaTargetFacts, (u32, u32), AttentionCostSurface);

struct RankedAttentionTiles {
    own_err: Option<AttentionPlanError>,
    /// Legal `(block_q, block_kv, stages)` overrides sorted stably by CM02 rank key (`None` denotes
    /// the planner's own un-overridden `req`, inserted first so ties preserve the default tile).
    tiles: Vec<Option<TileTriple>>,
}

fn prefill_attention_rank_cache() -> &'static RankCache<PrefillAttentionCacheKey, RankedAttentionTiles> {
    static CACHE: OnceLock<RankCache<PrefillAttentionCacheKey, RankedAttentionTiles>> =
        OnceLock::new();
    CACHE.get_or_init(|| RankCache::new(RANK_CACHE_CAPACITY))
}

/// Derives `req`'s launch plan and applies the same stage-cap (`stages.min(most_tiles)`) and
/// `values_in_key` swizzle normalization as `attention::plan_attention_with_facts`, so CM02
/// ranking, XLA planning, and Python `codegen_plan_attention_launch` share one normalized plan.
fn effective_attention_plan(
    req: AttentionPlanRequest,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: NvidiaTargetFacts,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    let mut norm_req = req;
    let gqa_raw = effective_gqa(&req, grid_z);
    let forward = matches!(req.kind, AttentionScheduleKind::PrefillForward);
    let is_prefill = matches!(
        req.kind,
        AttentionScheduleKind::PrefillForward | AttentionScheduleKind::PrefillBackward
    );
    let walks_keys = forward || crate::codegen::attention::plan::backward_walks_keys(true, req.makes);
    let packed = if is_prefill { surface.packed_heads.max(1) } else { 1 };
    if packed > 1 && !gqa_raw.is_multiple_of(packed) {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    let gqa_after_pack = (gqa_raw / packed).max(1);
    let gqa_splits = if walks_keys {
        1
    } else {
        validated_gqa_splits(gqa_after_pack, surface).ok_or(AttentionPlanError::TileUnsupportedOnFamily)?
    };
    let gqa = (gqa_after_pack / gqa_splits).max(1);
    if is_prefill
        && req.requested_block_q > 0
        && req.requested_block_kv > 0
        && req.requested_stages > 0
        && req.num_kv_heads > 0
        && req.num_q_heads.is_multiple_of(req.num_kv_heads)
    {
        if packed > 1 && req.requested_block_q < packed {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        let tile_tokens = (req.requested_block_q / packed).max(1);
        let cap = max_walked_tiles_for_mask(walks_keys, req.mask, tile_tokens, req.requested_block_kv, gqa);
        if norm_req.requested_stages > cap {
            norm_req.requested_stages = cap;
        }
    }
    let mut plan = derive_attention_plan(norm_req, facts)?;
    if is_prefill {
        if packed > 1 && plan.block_q < packed {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        let tile_tokens = (plan.block_q / packed).max(1);
        let cap = max_walked_tiles_for_mask(walks_keys, req.mask, tile_tokens, plan.block_kv, gqa);
        if plan.stages > cap {
            plan = derive_attention_plan(
                AttentionPlanRequest {
                    requested_block_q: plan.block_q,
                    requested_block_kv: plan.block_kv,
                    requested_stages: cap,
                    ..norm_req
                },
                facts,
            )?;
        }
        if packed > 1 {
            plan.gqa_packed_q = true;
            plan.gqa_group_tile = packed;
        }
        let cta_div = if plan.uses_cta_group_2 && forward { 2 } else { 1 };
        plan.swizzle = normalize_prefill_swizzle(
            req.dtype,
            !forward,
            plan.value_dim,
            cta_div,
            req.values_in_key,
            plan.swizzle,
        );
    }
    Ok(plan)
}

fn rank_prefill_attention_tiles(
    req: AttentionPlanRequest,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<RankedAttentionTiles, AttentionPlanError> {
    let mut scored: Vec<(f64, f64, Option<TileTriple>)> = Vec::new();
    let own_err = match effective_attention_plan(req, grid_z, surface, *facts) {
        Ok(plan) => {
            if let Some((key, on_chip)) = attention_plan_rank_pair_with_grid(&req, &plan, grid_z, surface, facts)? {
                scored.push((key, on_chip, None));
                None
            } else {
                return Ok(RankedAttentionTiles { own_err: None, tiles: vec![None] });
            }
        }
        Err(err) => Some(err),
    };
    let asked = |asked: u32, all: &[u32]| if asked > 0 { vec![asked] } else { all.to_vec() };
    let is_bwd = matches!(req.kind, AttentionScheduleKind::PrefillBackward);
    let q_candidates: &[u32] = if is_bwd { &[32, 64, 128] } else { &[64, 128, 192, 256] };
    let block_kvs: Vec<u32> = if is_bwd { vec![32, 64, 128] } else { (16..=256).step_by(16).collect() };
    // The ranking chooses tiles; each tile's ring is as deep as the planner makes it (`pick_prefill_staged`), or as the
    // request asks. A depth searched here would follow the price's ring wherever shared memory allows: hundreds of stages
    // on a tile of 1 KiB, for a walk of one tile.
    for block_q in asked(req.requested_block_q, q_candidates) {
        for block_kv in asked(req.requested_block_kv, &block_kvs) {
            let tile = AttentionPlanRequest { requested_block_q: block_q, requested_block_kv: block_kv, ..req };
            if let Ok(plan) = effective_attention_plan(tile, grid_z, surface, *facts)
                && let Some((key, on_chip)) = attention_plan_rank_pair_with_grid(&tile, &plan, grid_z, surface, facts)?
            {
                scored.push((key, on_chip, Some((plan.block_q, plan.block_kv, plan.stages))));
            }
            // Also compete the Ampere/Ada single-stage split K-then-V forward candidates
            // (`128x128 D64` 49 KiB, `128x64 D128` 65 KiB, `128x96`/`128x64 D256` 161/129 KiB, `64x64 D256` 97 KiB).
            if !is_bwd
                && req.requested_stages == 0
                && !surface.has_mma_sync_surface_extras
                && matches!(facts.family, NvidiaIsaFamily::AmpereAdaMmaSync)
                && ((block_q == 128 && matches!(block_kv, 64 | 128) && block_kv.saturating_add(req.value_dim) <= 192)
                    || (matches!(block_q, 64 | 128) && matches!(block_kv, 64 | 96) && req.head_dim == 256 && req.value_dim == 256))
            {
                let st1_tile = AttentionPlanRequest { requested_stages: 1, ..tile };
                if let Ok(plan) = effective_attention_plan(st1_tile, grid_z, surface, *facts)
                    && let Some((key, on_chip)) = attention_plan_rank_pair_with_grid(&st1_tile, &plan, grid_z, surface, facts)?
                {
                    scored.push((key, on_chip, Some((plan.block_q, plan.block_kv, plan.stages))));
                }
            }
        }
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let tiles = scored.into_iter().map(|(_, _, tile)| tile).collect();
    Ok(RankedAttentionTiles { own_err, tiles })
}

/// `req` with the prefill forward or backward tile whose normalized plan has the lowest CM02 rank key among
/// legal plans accepted by `effective_attention_plan` and `admit`, carrying `surface` (`has_spans`,
/// `has_dropout`, `split_products`) so Hopper `two_walk_wide` and FP32 `precision="highest"` match codegen.
pub fn cheapest_attention_request_with_surface_admit(
    req: AttentionPlanRequest,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
    admit: impl FnMut(&AttentionLaunchPlan) -> Result<(), EmitError<AttentionPlanError>>,
) -> Result<(AttentionPlanRequest, AttentionLaunchPlan), EmitError<AttentionPlanError>> {
    AttentionPrices::default().prefill(req, grid_z, surface, facts, admit)
}

impl AttentionPrices {
    pub fn prefill(
        &self,
        req: AttentionPlanRequest,
        grid_z: (u32, u32),
        surface: AttentionCostSurface,
        facts: &NvidiaTargetFacts,
        mut admit: impl FnMut(&AttentionLaunchPlan) -> Result<(), EmitError<AttentionPlanError>>,
    ) -> Result<(AttentionPlanRequest, AttentionLaunchPlan), EmitError<AttentionPlanError>> {
        let norm_grid = (grid_z.0.max(1), grid_z.1.max(1));
        if !matches!(
            req.kind,
            AttentionScheduleKind::PrefillForward | AttentionScheduleKind::PrefillBackward
        ) || (req.requested_block_q > 0 && req.requested_block_kv > 0 && req.requested_stages > 0)
        {
            let plan = effective_attention_plan(req, norm_grid, surface, *facts)?;
            admit(&plan)?;
            return Ok((req, plan));
        }

        let cache_key: PrefillAttentionCacheKey = (PlanningContext::cache_id(), req, *facts, norm_grid, surface);
        let ranked = prefill_attention_rank_cache()
            .get_or_try_insert_with(cache_key, || rank_prefill_attention_tiles(req, norm_grid, surface, facts))?;

        let mut own_admit_err: Option<AttentionPlanError> = None;
        let count = finalist_count(facts);
        let mut admitted = Vec::new();
        for &tile in &ranked.tiles {
            let asked = match tile {
                None => req,
                Some((bq, bkv, st)) => AttentionPlanRequest {
                    requested_block_q: bq,
                    requested_block_kv: bkv,
                    requested_stages: st,
                    ..req
                },
            };
            let Ok(plan) = effective_attention_plan(asked, norm_grid, surface, *facts) else {
                continue;
            };
            match admit(&plan) {
                Ok(()) => {
                    if count == 1 {
                        return Ok((asked, plan));
                    }
                    if !admitted.iter().any(|&(_, p)| p == plan) {
                        admitted.push((asked, plan));
                    }
                    if admitted.len() == count {
                        break;
                    }
                }
                Err(EmitError::Internal(msg)) => return Err(EmitError::Internal(msg)),
                Err(EmitError::Plan(err)) if tile.is_none() => own_admit_err = Some(err),
                Err(EmitError::Plan(_)) => {}
            }
        }
        if let Some((winner, price)) = select_tile(&admitted, |(asked, plan)| {
            attention_finalist(asked, plan, norm_grid, surface, facts).map_err(EmitError::Plan)
        }, |err| EmitError::Internal(err.to_string()))? {
            if let Some(seconds) = price {
                self.0.borrow_mut().push((attention_geometry(&winner.0, &winner.1, norm_grid, surface), seconds));
            }
            return Ok(winner);
        }
        Err(EmitError::Plan(
            own_admit_err
                .or(ranked.own_err)
                .unwrap_or(AttentionPlanError::TileUnsupportedOnFamily),
        ))
    }
}

/// `req` with the prefill forward or backward tile whose normalized plan has the lowest CM02 rank key among
/// legal plans accepted by `effective_attention_plan` and `admit`. `grid_z = (q_heads, kv_heads)`
/// scales head counts and launch programs when a caller maps heads onto grid Z (e.g. `Bshd`).
pub fn cheapest_attention_request_with_admit(
    req: AttentionPlanRequest,
    grid_z: (u32, u32),
    facts: &NvidiaTargetFacts,
    admit: impl FnMut(&AttentionLaunchPlan) -> Result<(), EmitError<AttentionPlanError>>,
) -> Result<(AttentionPlanRequest, AttentionLaunchPlan), EmitError<AttentionPlanError>> {
    cheapest_attention_request_with_surface_admit(req, grid_z, AttentionCostSurface::default(), facts, admit)
}

/// Pure physics (`launch_seconds`) runtime estimate for a prefill or decode attention plan,
/// bypassing the 1-CTA prefill GBDT residual where candidates sit outside its training regime
/// (e.g., 2-CTA/SM half-SMEM decode and `cta_group::2` `225 KiB` Blackwell forward pairs).
pub fn attention_analytic_seconds_with_grid(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    grid_z: (u32, u32),
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, AttentionPlanError> {
    let Some(AttentionLaunches { entries, tail_imbalance }) =
        attention_launch_entries_with_grid_and_balance(req, plan, grid_z, surface, facts)?
    else {
        return Ok(None);
    };
    let seconds = analytic_seconds_of_entries(&entries, facts, tail_imbalance)?;
    if let Some(profile) = PlanningContext::current().profile()
        && pricing_sku(facts.target_sm) == Some(profile.sku())
    {
        return score_launches_with_features(facts, "attention", &entries, |_, _, launches, _| {
            rime_facts::quote::analytic_on_node(profile, launches, seconds)
        }).map(Some).map_err(AttentionPlanError::Legalize);
    }
    Ok(Some(seconds))
}

/// Ranks legal tensor-core decode candidates (`block_q ∈ {64, 128, 256}` × page-aligned `block_kv` ×
/// `stages ∈ {2, 3, 4}`) by device-facts physics (`launch_seconds`), honoring any caller-pinned tile extents.
/// (Uses analytic `launch_seconds` directly rather than the prefill-trained attention GBDT residual, which has
/// zero 2-CTA/SM half-SMEM decode receipts and mispenalizes `smem_pressure ~ 0.99` by `+60%`.)
pub fn cheapest_decode_attention_plan(
    req: AttentionPlanRequest,
    surface: AttentionCostSurface,
    facts: &NvidiaTargetFacts,
) -> Result<AttentionLaunchPlan, AttentionPlanError> {
    AttentionPrices::default().decode(req, surface, facts)
}

impl AttentionPrices {
    pub fn decode(
        &self,
        req: AttentionPlanRequest,
        surface: AttentionCostSurface,
        facts: &NvidiaTargetFacts,
    ) -> Result<AttentionLaunchPlan, AttentionPlanError> {
        let base_raw = derive_attention_plan(req, *facts)?;
        let base_p = persistent_decode_batch_ctas(&req, &base_raw, surface.persistent_decode, facts) > 0;
        let base = normalized_decode_plan(&req, &base_raw, base_p, *facts)?;
        if !base.uses_tensor_core
            || !matches!(req.kind, AttentionScheduleKind::DecodeDirect | AttentionScheduleKind::DecodeSplitKv)
            || (req.requested_block_q > 0 && req.requested_block_kv > 0 && req.requested_stages > 0)
        {
            return Ok(base);
        }
        let mut best = (
            attention_analytic_seconds_with_grid(&req, &base, (1, 1), surface, facts)?.unwrap_or(f64::INFINITY),
            base,
        );
        let count = finalist_count(facts);
        let mut shortlist = Vec::new();
        if count > 1 {
            shortlist.push((best.0, (req, base)));
        }
        let q_cands: &[u32] = if req.requested_block_q > 0 {
            std::slice::from_ref(&req.requested_block_q)
        } else {
            &[64, 128, 256]
        };
        let kv_cands: &[u32] = if req.requested_block_kv > 0 {
            std::slice::from_ref(&req.requested_block_kv)
        } else {
            &[16, 32, 64, 128]
        };
        let st_cands: &[u32] = if req.requested_stages > 0 {
            std::slice::from_ref(&req.requested_stages)
        } else {
            &[2, 3, 4]
        };
        let aligned_pages = req.page_size >= 8 && req.page_size.is_multiple_of(8);
        for &bq in q_cands {
            for &bkv in kv_cands {
                if aligned_pages && !crate::codegen::attention::decode_pages_line_up(req.page_size, bkv) {
                    continue;
                }
                for &st in st_cands {
                    let cand = AttentionPlanRequest {
                        requested_block_q: bq,
                        requested_block_kv: bkv,
                        requested_stages: st,
                        // Preserve `DecodeSplitKv`'s composite-bound `kv_splits` (matched to `DecodeMerge` and output shape).
                        requested_splits: if matches!(req.kind, AttentionScheduleKind::DecodeSplitKv) {
                            base.kv_splits
                        } else {
                            req.requested_splits
                        },
                        ..req
                    };
                    let Ok(plan_raw) = derive_attention_plan(cand, *facts) else { continue };
                    if !plan_raw.uses_tensor_core {
                        continue;
                    }
                    let cand_p = persistent_decode_batch_ctas(&cand, &plan_raw, surface.persistent_decode, facts) > 0;
                    let Ok(plan) = normalized_decode_plan(&cand, &plan_raw, cand_p, *facts) else { continue };
                    if let Some(key) = attention_analytic_seconds_with_grid(&cand, &plan, (1, 1), surface, facts)? {
                        if count > 1 && !shortlist.iter().any(|(_, (_, p))| *p == plan) {
                            shortlist.push((key, (cand, plan)));
                        }
                        if key < best.0 {
                            best = (key, plan);
                        }
                    }
                }
            }
        }
        if !shortlist.is_empty() {
            shortlist.sort_by(|a, b| a.0.total_cmp(&b.0));
            shortlist.truncate(count);
            if let Some(((_, (_, winner)), price)) = select_tile(&shortlist, |(_, (request, tile))| {
                attention_finalist(request, tile, (1, 1), surface, facts)
            }, |_| AttentionPlanError::Legalize(IsaLegalityError::CatalogFactUnavailable))? {
                if let Some(seconds) = price {
                    self.0.borrow_mut().push((attention_geometry(&req, &winner, (1, 1), surface), seconds));
                }
                return Ok(winner);
            }
        }
        Ok(best.1)
    }
}

/// `req` with the prefill forward tile whose plan has the lowest rank key, of those the planner allows. What `req` states
/// stays, and at the same rank key so does the planner's own tile, which is also the answer for the kinds that have no
/// price. The planner's error stands only where no tile is legal.
pub fn cheapest_attention_request(
    req: AttentionPlanRequest,
    facts: &NvidiaTargetFacts,
) -> Result<AttentionPlanRequest, AttentionPlanError> {
    cheapest_attention_request_with_admit(req, (1, 1), facts, |_| Ok(()))
        .map(|(asked, _)| asked)
        .map_err(|err| match err {
            EmitError::Plan(p) => p,
            EmitError::Internal(_) => unreachable!("infallible admit never produces EmitError::Internal"),
        })
}

/// One Stage 4 `rows` kernel specification whose launch plan and thread count `cost` prices through
/// Rime's calibrated `"rows"` quote (`rime_facts::quote::quote`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowPriceSpec {
    RowNorm {
        spec: RowNormSpec,
        backward: bool,
        fixed_ctas: Option<u32>,
        opts: RowNormPriceOpts,
    },
    Swiglu(SwigluSpec),
    MhcCollapsedNorm(MhcCollapsedNormSpec, MhcCollapsedOptions),
    MhcStreamMix(MhcStreamMixSpec, MhcStreamMixOptions),
    Sinkhorn(SinkhornSpec),
    MixedSources(MixedSourcesSpec, MixedSourcesOptions),
    GatedRead(GatedReadSpec, GatedReadPriceOpts),
    BlockQuantize {
        spec: BlockQuantizeSpec,
        input_parts: u32,
        decoded_dtype: Option<ReductionIoDType>,
        kept_dtype: Option<ReductionIoDType>,
        scale_group_blocks: u32,
        prologue: BlockQuantizePriceOpts,
    },
    Router(RouterSpec, RouterOptions),
    GatherRow(GatherRowSpec),
    RowChain(RowChainSpec),
    RowMap {
        spec: RowMapSpec,
        opts: RowMapPriceOpts,
    },
    TopKMask(TopKMaskSpec),
    ChunkedPrefixScan(ChunkedPrefixScanSpec),
    ChannelScan {
        spec: ChunkedPrefixScanSpec,
        terms: crate::codegen::rows::scan::ScanTerms,
        channels: u32,
    },
}

impl RowPriceSpec {
    /// Pinned `threads_per_block` requested on this spec (`0` means auto-select).
    pub const fn requested_threads(self) -> u32 {
        match self {
            Self::RowNorm { spec, .. } => spec.threads_per_block,
            Self::Swiglu(spec) => spec.threads_per_block,
            Self::MhcCollapsedNorm(spec, _) => spec.threads_per_block,
            Self::MhcStreamMix(spec, _) => spec.threads_per_block,
            Self::Sinkhorn(spec) => spec.threads_per_block,
            Self::MixedSources(spec, _) => spec.threads_per_block,
            Self::GatedRead(spec, _) => spec.threads_per_block,
            Self::BlockQuantize { spec, .. } => spec.threads_per_block,
            Self::Router(spec, _) => spec.threads_per_block,
            Self::GatherRow(spec) => spec.threads_per_block,
            Self::RowChain(spec) => spec.threads_per_block,
            Self::RowMap { spec, .. } => spec.threads_per_block,
            Self::TopKMask(spec) => spec.threads_per_block,
            Self::ChunkedPrefixScan(spec) | Self::ChannelScan { spec, .. } => spec.threads_per_block,
        }
    }

    /// Copy of this spec with `threads_per_block` set to `threads`.
    pub const fn with_threads(self, threads: u32) -> Self {
        match self {
            Self::RowNorm { spec, backward, fixed_ctas, opts } => Self::RowNorm {
                spec: RowNormSpec { threads_per_block: threads, ..spec },
                backward,
                fixed_ctas,
                opts,
            },
            Self::Swiglu(spec) => Self::Swiglu(SwigluSpec { threads_per_block: threads, ..spec }),
            Self::MhcCollapsedNorm(spec, opts) => {
                Self::MhcCollapsedNorm(MhcCollapsedNormSpec { threads_per_block: threads, ..spec }, opts)
            }
            Self::MhcStreamMix(spec, opts) => {
                Self::MhcStreamMix(MhcStreamMixSpec { threads_per_block: threads, ..spec }, opts)
            }
            Self::Sinkhorn(spec) => Self::Sinkhorn(SinkhornSpec { threads_per_block: threads, ..spec }),
            Self::MixedSources(spec, opts) => {
                Self::MixedSources(MixedSourcesSpec { threads_per_block: threads, ..spec }, opts)
            }
            Self::GatedRead(spec, opts) => {
                Self::GatedRead(GatedReadSpec { threads_per_block: threads, ..spec }, opts)
            }
            Self::BlockQuantize {
                spec,
                input_parts,
                decoded_dtype,
                kept_dtype,
                scale_group_blocks,
                prologue,
            } => Self::BlockQuantize {
                spec: BlockQuantizeSpec { threads_per_block: threads, ..spec },
                input_parts,
                decoded_dtype,
                kept_dtype,
                scale_group_blocks,
                prologue,
            },
            Self::Router(spec, opts) => {
                Self::Router(RouterSpec { threads_per_block: threads, ..spec }, opts)
            }
            Self::GatherRow(spec) => Self::GatherRow(GatherRowSpec { threads_per_block: threads, ..spec }),
            Self::RowChain(spec) => Self::RowChain(RowChainSpec { threads_per_block: threads, ..spec }),
            Self::RowMap { spec, opts } => Self::RowMap {
                spec: RowMapSpec { threads_per_block: threads, ..spec },
                opts,
            },
            Self::TopKMask(spec) => Self::TopKMask(TopKMaskSpec { threads_per_block: threads, ..spec }),
            Self::ChunkedPrefixScan(spec) => {
                Self::ChunkedPrefixScan(ChunkedPrefixScanSpec { threads_per_block: threads, ..spec })
            }
            Self::ChannelScan { spec, terms, channels } => Self::ChannelScan {
                spec: ChunkedPrefixScanSpec { threads_per_block: threads, ..spec },
                terms,
                channels,
            },
        }
    }
}

/// Zero slots means a launch would have to spill at this register demand.
fn row_register_slots(facts: &NvidiaTargetFacts, threads: u32, regs: u32) -> i64 {
    let allocated = crate::codegen::rows::quantize::row_alloc_regs_per_thread(regs);
    u64::from(facts.block_registers)
        .checked_div(u64::from(threads) * u64::from(allocated))
        .map_or(i64::MAX, |n| n as i64)
}

/// Resident CTAs per SM for a row launch bounded by threads, shared memory (including per-CTA
/// hardware reservation), live registers, and the SM resident-block ceiling.
fn rows_resident(
    facts: &NvidiaTargetFacts,
    threads: u32,
    smem_bytes: u32,
    live_regs: u32,
) -> Result<i64, IsaLegalityError> {
    let by_threads = i64::from(facts.resident_threads / threads.max(1));
    let cta_smem = u64::from(smem_bytes) + u64::from(facts.reserved_smem_per_cta);
    let by_memory = u64::from(facts.smem_per_sm)
        .checked_div(cta_smem)
        .map_or(i64::MAX, |v| v as i64);
    let by_regs = row_register_slots(facts, threads, live_regs);
    let by_blocks = i64::from(facts.resident_blocks.max(1));
    Ok(by_threads.min(by_memory).min(by_regs).min(by_blocks).max(1))
}

/// Validates `spec` against `facts` and returns `(Work, programs, threads, shared_bytes, live_regs)` for `(rows, cols)`.
fn row_launch_work(
    spec: RowPriceSpec,
    rows: u32,
    cols: u32,
    facts: &NvidiaTargetFacts,
) -> Result<(Work, i64, u32, u32, u32), RowSpecError> {
    if rows == 0 {
        return Err(RowSpecError::ZeroRows);
    }
    let needs_cols = !matches!(spec, RowPriceSpec::Sinkhorn(_));
    if needs_cols && cols == 0 {
        return Err(RowSpecError::ZeroRows);
    }
    let r = f64::from(rows);
    let c = f64::from(cols);
    let elems = r * c;
    let warp_reduce_shuffles = |ctas: f64, threads: u32, passes: f64| ctas * f64::from(threads) * 5.0 * passes;
    let warp_reduce_smem = |ctas: f64, warps: u32, passes: f64| ctas * f64::from(warps) * 16.0 * passes;

    match spec {
        RowPriceSpec::RowNorm { spec, backward, fixed_ctas, opts } => {
            let elem = f64::from(spec.io_dtype.element_bytes());
            let y_elem = f64::from(opts.out_dtype(spec).element_bytes());
            let w_elem = f64::from(opts.weight_dtype(spec).element_bytes());
            let g_elem = f64::from(opts.gate_dtype(spec).element_bytes());
            let br_elem = f64::from(opts.branch_dtype(spec).element_bytes());
            let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
            let is_gated = spec.gate_form.is_gated();
            let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
            let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
            let red_count = if !backward && opts.has_total {
                0.0
            } else if is_ln {
                2.0
            } else {
                1.0
            } + if !backward && is_fp8 { 1.0 } else { 0.0 };
            if !backward {
                let fwd = derive_row_norm_fwd_plan(spec, opts, *facts)?;
                let base = fwd.launch;
                let warp_per_row = fwd.warp_per_row;
                let reg_resident = fwd.reg_resident_at_cols(spec, cols);
                let out_elem = match spec.epilogue {
                    RowNormEpilogue::Plain => y_elem,
                    RowNormEpilogue::RowQuantizeFp8E4M3 => 1.0,
                    RowNormEpilogue::StatsOnly => 0.0,
                };
                let res_reads = match spec.residual {
                    ResidualMode::None => 0.0,
                    ResidualMode::Add => elems * br_elem,
                    ResidualMode::Injected => {
                        f64::from(rows.div_ceil(spec.inject_group_size.max(1))) * c * br_elem + r * 4.0
                    }
                };
                let reads = elems * elem
                    + res_reads
                    + if spec.has_weight { f64::from(spec.weight_period) * c * w_elem } else { 0.0 }
                    + if spec.has_bias { f64::from(spec.weight_period) * c * w_elem } else { 0.0 }
                    + if is_gated { elems * g_elem } else { 0.0 }
                    + if opts.has_total { r * 4.0 } else { 0.0 };
                let writes = elems * out_elem
                    + if is_fp8 { r * 4.0 } else { 0.0 }
                    + if !matches!(spec.residual, ResidualMode::None) { elems * elem } else { 0.0 }
                    + r * if is_ln || (is_stats_only && opts.emit_msq) { 8.0 } else { 4.0 };
                let device_bytes = reads + writes;
                let smem_staged = fwd.smem_staged_at_cols(spec, cols);
                let cvar_passes = u32::from(!opts.has_total && is_ln && spec.accurate);
                let out_passes = if is_stats_only {
                    0u32
                } else if is_fp8 {
                    2u32
                } else {
                    1u32
                };
                let total_x_passes = u32::from(!opts.has_total) + cvar_passes + out_passes;
                let x_reread_passes = if reg_resident {
                    0u32
                } else {
                    total_x_passes.saturating_sub(1)
                };
                let row_reread_bytes =
                    elems * elem + if spec.gate_form.is_gate_first() { elems * g_elem } else { 0.0 };
                let reread = if smem_staged {
                    0.0
                } else {
                    f64::from(x_reread_passes) * row_reread_bytes
                };
                let aux_l2 = if is_stats_only {
                    0.0
                } else {
                    f64::from(out_passes)
                        * (if spec.has_weight { elems * w_elem } else { 0.0 }
                            + if spec.has_bias { elems * w_elem } else { 0.0 })
                        + f64::from(out_passes.saturating_sub(1))
                            * if is_gated && !spec.gate_form.is_gate_first() {
                                elems * g_elem
                            } else {
                                0.0
                            }
                };
                let l2_bytes = device_bytes + reread + aux_l2;
                let (stage_traffic, smem_bytes, shared_bytes, shuffles, whole_reductions, programs, live_regs) =
                    if warp_per_row {
                        let progs = i64::from(rows.div_ceil(base.warps_per_block));
                        let regs = if is_gated { 40 } else { 32 };
                        (0.0, 0u32, 0.0, r * 32.0 * 5.0 * red_count, 0.0, progs, regs)
                    } else {
                        let stage_elem = if spec.gate_form.is_gate_first() { 4.0 } else { elem };
                        let st = if smem_staged {
                            elems * stage_elem * f64::from(1 + x_reread_passes)
                        } else {
                            0.0
                        };
                        let sm = base.total_smem_bytes;
                        let regs = if is_gated { 44 } else { 36 };
                        let (reduce_smem, whole_red) = if base.warps_per_block > 1 {
                            (warp_reduce_smem(r, base.warps_per_block, red_count), r * red_count)
                        } else {
                            (0.0, 0.0)
                        };
                        (
                            st,
                            sm,
                            reduce_smem + st,
                            warp_reduce_shuffles(r, base.threads_per_block, red_count),
                            whole_red,
                            i64::from(rows),
                            regs,
                        )
                    };
                let _ = stage_traffic;
                let narrow_terms = f64::from(u8::from(elem < 4.0))
                    + f64::from(u8::from(out_elem > 0.0 && out_elem < 4.0))
                    + f64::from(u8::from(is_gated && g_elem < 4.0))
                    + f64::from(u8::from(spec.has_weight && w_elem < 4.0))
                    + f64::from(u8::from(!matches!(spec.residual, ResidualMode::None) && br_elem < 4.0));
                let gate_eval_passes = if !is_gated {
                    0u32
                } else if spec.gate_form.is_gate_first() {
                    if reg_resident || smem_staged {
                        u32::from(!opts.has_total)
                    } else {
                        total_x_passes
                    }
                } else {
                    out_passes
                };
                let work = Work {
                    device_bytes,
                    l2_bytes,
                    shared_bytes,
                    operations: elems
                        * (if opts.has_total {
                            2.0
                        } else if is_ln {
                            7.0
                        } else {
                            4.0
                        } + if cvar_passes > 0 { 2.0 } else { 0.0 }
                            + if is_fp8 { 4.0 } else { 0.0 }
                            + 5.0 * f64::from(gate_eval_passes)
                            + if !matches!(spec.residual, ResidualMode::None) { 2.0 } else { 0.0 }),
                    exponentials: elems * f64::from(gate_eval_passes),
                    conversions: elems * narrow_terms,
                    shuffles,
                    whole_reductions,
                    kernels: 1.0,
                    ..Work::default()
                };
                Ok((work, programs, base.threads_per_block, smem_bytes, live_regs))
            } else {
                if is_fp8 {
                    return Err(RowSpecError::InvalidBlockQuantConfig);
                }
                let bwd = derive_row_norm_bwd_plan(spec, opts, *facts)?;
                let plan = bwd.launch;
                let partial_rows = u32::from(spec.has_weight) + u32::from(spec.has_bias);
                let wpr_fast = bwd.warp_per_row && cols == spec.row_width_hint;
                let wpr_multi = bwd.wpr_multi_elems.is_some();
                let programs = if partial_rows > 0 {
                    if let Some(ctas) = fixed_ctas.filter(|&c| c > 0) {
                        i64::from(ctas)
                    } else {
                        i64::from(derive_persistent_ctas(rows, plan.warps_per_block, spec.weight_period, *facts)?)
                    }
                } else {
                    i64::from(rows)
                };
                let has_inject = matches!(spec.residual, ResidualMode::Injected);
                let reads = elems * elem
                    + if is_stats_only { 0.0 } else { elems * y_elem }
                    + r * if is_ln || is_stats_only { 8.0 } else { 4.0 }
                    + if spec.has_weight { f64::from(spec.weight_period) * c * w_elem } else { 0.0 }
                    + if is_gated { elems * g_elem } else { 0.0 }
                    + if spec.has_stream_cotangent { elems * elem } else { 0.0 }
                    + if has_inject {
                        f64::from(rows.div_ceil(spec.inject_group_size.max(1))) * c * br_elem
                    } else {
                        0.0
                    }
                    + opts.cotangent_side_bytes as f64;
                let partial_f = f64::from(partial_rows);
                let single_reg = bwd.single_reg_at_cols(spec, cols);
                let partial_smem_staged = bwd.partial_smem_at_cols(spec, cols);
                let (partial_gmem, partial_smem) = if partial_rows == 0 {
                    (0.0, 0.0)
                } else if wpr_fast {
                    // One-shot warp-to-CTA flush: `W` warp stores + `W - 1` loads by warp 0.
                    let flush_smem = if plan.warps_per_block > 1 {
                        (programs as f64) * partial_f * f64::from(2 * plan.warps_per_block - 1) * c * 4.0
                    } else {
                        0.0
                    };
                    ((programs as f64) * partial_f * c * 4.0, flush_smem)
                } else if single_reg {
                    // Register-resident persistent `dw`/`db`: one-shot CTA flush to global, zero SMEM traffic.
                    ((programs as f64) * partial_f * c * 4.0, 0.0)
                } else if partial_smem_staged {
                    // SMEM partial accumulation (1 slab for general backward, `warps` slabs for `wpr_multi`):
                    // zero-init + final flush read (`2 * slabs * 4B`) plus per-row SMEM RMW (`8B`),
                    // flushed once per CTA to global (`4B`).
                    let slab_warps = if wpr_multi { plan.warps_per_block } else { 1 };
                    let smem_init_and_flush =
                        (programs as f64) * partial_f * f64::from(2 * slab_warps) * c * 4.0;
                    ((programs as f64) * partial_f * c * 4.0, r * partial_f * c * 8.0 + smem_init_and_flush)
                } else {
                    // GMEM partial accumulation: per-CTA zero-init (`4B`) + per-row GMEM RMW (`8B`).
                    (((programs as f64) * 4.0 + r * 8.0) * partial_f * c, 0.0)
                };
                let writes = if opts.omit_dx { 0.0 } else { elems * elem }
                    + elems * f64::from(opts.cotangent_out_bytes_per_elem)
                    + if is_gated { elems * g_elem } else { 0.0 }
                    + if has_inject { r * 4.0 } else { 0.0 }
                    + partial_gmem;
                let device_bytes = reads + writes;
                let l2_bytes = device_bytes
                    + if is_stats_only || single_reg {
                        0.0
                    } else {
                        elems * (elem + y_elem)
                            + if is_gated { elems * g_elem } else { 0.0 }
                            + if spec.has_weight { elems * w_elem } else { 0.0 }
                    };
                let passes = (if is_stats_only { 0.0 } else { red_count }) + f64::from(u8::from(has_inject));
                let narrow_terms = f64::from(u8::from(elem < 4.0)) * if opts.omit_dx { 1.0 } else { 2.0 }
                    + f64::from(u8::from(!is_stats_only && y_elem < 4.0)) * 2.0
                    + f64::from(u8::from(is_gated && g_elem < 4.0)) * 2.0
                    + f64::from(u8::from(spec.has_weight && w_elem < 4.0))
                    + f64::from(opts.cotangent_narrow_convs_per_elem);
                let (reduce_smem, shuffles, whole_reductions) = if plan.warps_per_block == 1 || wpr_multi {
                    let cta_flushes = if plan.warps_per_block > 1 {
                        programs as f64
                    } else {
                        0.0
                    };
                    (0.0, r * 32.0 * 5.0 * passes, cta_flushes)
                } else {
                    (
                        warp_reduce_smem(r, plan.warps_per_block, passes),
                        warp_reduce_shuffles(r, plan.threads_per_block, passes),
                        r * passes,
                    )
                };
                let work = Work {
                    device_bytes,
                    l2_bytes,
                    shared_bytes: reduce_smem + partial_smem,
                    operations: elems * (if is_ln { 12.0 } else { 8.0 } + if is_gated { 8.0 } else { 0.0 }),
                    exponentials: if is_gated { 2.0 * elems } else { 0.0 },
                    conversions: elems * narrow_terms,
                    shuffles,
                    whole_reductions,
                    kernels: 1.0,
                    ..Work::default()
                };
                let live_regs = if wpr_fast {
                    4 * (spec.row_width_hint / 32) + if is_gated { 64 } else { 48 }
                } else if single_reg || bwd.single_reg_eligible {
                    4 * (16 / spec.io_dtype.element_bytes()) + 32
                } else if row_norm_bwd_uses_streaming_reg_target(
                    spec,
                    opts,
                    bwd.single_reg_eligible,
                    bwd.warp_per_row,
                    plan.threads_per_block,
                ) {
                    ROW_NORM_BWD_STREAMING_TARGET_REGS
                } else {
                    56
                };
                Ok((work, programs, plan.threads_per_block, plan.total_smem_bytes, live_regs))
            }
        }
        RowPriceSpec::Swiglu(spec) => {
            let plan = validate_swiglu_spec(spec, *facts)?;
            let g_elem = f64::from(spec.io_dtype.element_bytes());
            let u_elem = f64::from(spec.up_dtype.element_bytes());
            let y_elem = f64::from(spec.out_dtype().element_bytes());
            let (bytes_per_elem, ops, narrow_tensors) = if spec.backward {
                (
                    2.0 * g_elem + 2.0 * u_elem + y_elem,
                    9.0,
                    f64::from(u8::from(g_elem < 4.0) * 2 + u8::from(u_elem < 4.0) * 2 + u8::from(y_elem < 4.0)),
                )
            } else {
                (
                    g_elem + u_elem + y_elem,
                    5.0,
                    f64::from(u8::from(g_elem < 4.0) + u8::from(u_elem < 4.0) + u8::from(y_elem < 4.0)),
                )
            };
            let device_bytes = bytes_per_elem * elems;
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes,
                operations: ops * elems,
                exponentials: elems,
                conversions: narrow_tensors * elems,
                kernels: 1.0,
                ..Work::default()
            };
            let sw_vlen = if spec.io_dtype == spec.up_dtype { 16 / spec.io_dtype.element_bytes() } else { 1 };
            Ok((work, i64::from(rows), plan.threads_per_block, 0, 3 * sw_vlen + 24))
        }
        RowPriceSpec::MhcCollapsedNorm(spec, opts) => {
            let plan = validate_mhc_collapsed_spec(spec, *facts)?;
            let elem = f64::from(spec.io_dtype.element_bytes());
            let y_elem = f64::from(opts.out_dtype(spec).element_bytes());
            let w_elem = f64::from(opts.weight_dtype(spec).element_bytes());
            let s = f64::from(spec.streams);
            let programs = if spec.backward && spec.has_weight {
                i64::from(derive_persistent_ctas(rows, plan.warps_per_block, 1, *facts)?)
            } else {
                i64::from(rows)
            };
            let (device_bytes, l2_bytes, shared_bytes, ops, passes) = if !spec.backward {
                let db = elems * (elem * (s + 1.0) + y_elem)
                    + r * s * 4.0
                    + r * 4.0
                    + if spec.has_weight { c * w_elem } else { 0.0 };
                let l2 = db + match plan.cache_tier {
                    RowCacheTier::Streaming => elems * elem,
                    RowCacheTier::SmemStaged { .. } => 0.0,
                };
                let sm = warp_reduce_smem(r, plan.warps_per_block, 1.0)
                    + r * s * 4.0 * 2.0
                    + match plan.cache_tier {
                        RowCacheTier::SmemStaged { stage_bytes } => r * f64::from(stage_bytes) * 2.0,
                        RowCacheTier::Streaming => 0.0,
                    };
                (db, l2, sm, elems * (2.0 * s + 4.0), 1.0)
            } else {
                let db = elems * (elem * (2.0 * s + f64::from(u8::from(spec.has_read_cotangent))) + y_elem)
                    + 2.0 * r * s * 4.0
                    + r * 4.0
                    + if spec.has_weight { c * w_elem + (programs as f64) * c * 4.0 } else { 0.0 };
                let l2 = if spec.streams <= 8 {
                    db + elems * (elem * s + y_elem)
                } else {
                    db + elems * elem * (s * (s + 1.0))
                };
                let sm = warp_reduce_smem(r, plan.warps_per_block, 1.0 + s) + r * s * 4.0 * (s + 2.0);
                let bwd_ops = if spec.streams <= 8 {
                    elems * (4.0 * s + 6.0)
                } else {
                    elems * (2.0 * s * (s + 1.0) + 6.0)
                };
                (db, l2, sm, bwd_ops, 1.0 + s)
            };
            let narrow = (if elem < 4.0 { elems * (s + 1.0) } else { 0.0 })
                + (if y_elem < 4.0 { elems } else { 0.0 });
            let work = Work {
                device_bytes,
                l2_bytes,
                shared_bytes,
                operations: ops,
                conversions: narrow,
                shuffles: warp_reduce_shuffles(r, plan.threads_per_block, passes),
                whole_reductions: r * passes,
                kernels: 1.0,
                ..Work::default()
            };
            let vlen = 16 / spec.io_dtype.element_bytes();
            let live_regs = if !spec.backward {
                2 * vlen + 32
            } else if spec.streams <= 8 {
                let vb = if spec.streams <= 4 { vlen } else { 4 };
                spec.streams * vb + 2 * vb + 36
            } else {
                48
            };
            Ok((work, programs, plan.threads_per_block, plan.total_smem_bytes, live_regs))
        }
        RowPriceSpec::MhcStreamMix(spec, opts) => {
            let launch = plan_mhc_stream_mix_launch(spec, opts, *facts)?;
            let plan = launch.plan;
            let elem = f64::from(spec.io_dtype.element_bytes());
            let br_elem = f64::from(spec.branch_dtype.element_bytes());
            let s = f64::from(spec.streams);
            let rates = r * s * 4.0;
            let mix = r * s * s * 4.0;
            let is_blend = matches!(spec.kind, StreamMixKind::MemoryBlend);
            let extra = if is_blend { 2.0 } else { 1.0 };
            let sq_bytes = if opts.emit_squares { r * 4.0 } else { 0.0 };
            let device_bytes = if !spec.backward {
                elems * (elem * 2.0 * s + br_elem) + rates + mix + sq_bytes
            } else if opts.emit_param_grads {
                elems * (elem * 3.0 * s + br_elem * 2.0) + 2.0 * (rates + mix)
            } else {
                elems * (elem * 2.0 * s + br_elem) + rates + mix
            };
            let smem = plan.total_smem_bytes;
            let pg_in_smem = opts.emit_param_grads && spec.streams > 4;
            let warp_red_count = if opts.emit_squares {
                1.0
            } else if opts.emit_param_grads && !pg_in_smem {
                s * (s + 1.0)
            } else {
                0.0
            };
            let shared_bytes = if pg_in_smem {
                let tiles = (f64::from(cols) / f64::from(launch.k_tile.max(1))).ceil();
                let grad_count = s * (s + 1.0);
                // Prologue mix+rate + staged tile writes `(2*S+1)` + SMEM reads across
                // `dbranch` (`2*S`), `dlanes` (`S^2 * (2 + is_blend)` incl. per-(i,j,t) rate
                // reload), `dmix` (`2*S^2`), and `drate` (`2*S + is_blend*2*S^2`), plus
                // per-tile grad accum read-modify-writes and final drain.
                let blend_s2 = if is_blend { 3.0 * s * s } else { 0.0 };
                let stage_and_tile = r * f64::from(plan.stage_smem_bytes)
                    + elems * (2.0 * s + 1.0) * 4.0
                    + elems * (4.0 * s * s + 4.0 * s + blend_s2) * 4.0;
                stage_and_tile + r * (tiles + 1.0) * grad_count * 8.0 + r * grad_count * 4.0
            } else {
                r * f64::from(plan.stage_smem_bytes)
                    + elems * s * (s + 1.0) * 4.0
                    + if warp_red_count > 0.0 {
                        warp_reduce_smem(r, plan.warps_per_block, warp_red_count)
                    } else {
                        0.0
                    }
            };
            let operations = if pg_in_smem {
                // `dbranch`: 2*S; `dlanes`: (2 + 2*blend)*S^2; `dmix`: 2*S^2;
                // `drate`: 2*S + blend*(2*S^2 + S).
                let b = if is_blend { 1.0 } else { 0.0 };
                elems * ((4.0 + 4.0 * b) * s * s + (4.0 + b) * s)
            } else {
                let pg_ops = if opts.emit_param_grads {
                    elems * (2.0 * s * s + (extra + 1.0) * s)
                } else {
                    0.0
                };
                elems
                    * (2.0 * s * s + (extra + 2.0) * s + if opts.emit_squares { 2.0 * s } else { 0.0 })
                    + pg_ops
            };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes,
                shared_bytes,
                operations,
                conversions: (if elem < 4.0 {
                    elems * s * if opts.emit_param_grads { 3.0 } else { 2.0 }
                } else {
                    0.0
                }) + (if br_elem < 4.0 {
                    elems * if opts.emit_param_grads { 2.0 } else { 1.0 }
                } else {
                    0.0
                }),
                shuffles: if warp_red_count > 0.0 {
                    warp_reduce_shuffles(r, plan.threads_per_block, warp_red_count)
                } else {
                    0.0
                },
                whole_reductions: r * warp_red_count,
                kernels: 1.0,
                ..Work::default()
            };
            Ok((work, i64::from(rows), plan.threads_per_block, smem, launch.live_regs))
        }
        RowPriceSpec::Sinkhorn(spec) => {
            let plan = validate_sinkhorn_spec(spec, *facts)?;
            let elem = f64::from(spec.io_dtype.element_bytes());
            let hh = f64::from(spec.dim) * f64::from(spec.dim);
            let mat_elems = r * hh;
            let recompute_rounds = if !spec.backward {
                0u64
            } else {
                sinkhorn_replay_rounds(spec.iters, plan.kept_checkpoints, plan.checkpoint_every)
            };
            let fwd_rounds = f64::from(spec.iters) + (recompute_rounds as f64);
            let bwd_rounds = if spec.backward { f64::from(spec.iters) } else { 0.0 };
            let device_bytes = mat_elems * elem * if spec.backward { 3.0 } else { 2.0 };
            let shared_bytes = if plan.working_in_regs {
                // `pointwise.rs` saves `kept_checkpoints` snapshots in the forward pass and reloads
                // one snapshot per backward round (`iters - 1`), zero when `kept == 0`.
                if spec.backward && plan.kept_checkpoints > 0 && spec.iters > 1 {
                    let transfers = u64::from(plan.kept_checkpoints) + u64::from(spec.iters - 1);
                    mat_elems * 4.0 * (transfers as f64)
                } else {
                    0.0
                }
            } else {
                mat_elems * 4.0 * (4.0 * fwd_rounds + 6.0 * bwd_rounds + 2.0)
            };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes,
                shared_bytes,
                operations: mat_elems * (4.0 * fwd_rounds + 7.0 * bwd_rounds + 3.0),
                exponentials: mat_elems,
                conversions: if elem < 4.0 { mat_elems * if spec.backward { 3.0 } else { 2.0 } } else { 0.0 },
                kernels: 1.0,
                ..Work::default()
            };
            let live_regs = if plan.working_in_regs {
                let hh_u32 = spec.dim.saturating_mul(spec.dim);
                let work_floats = if spec.backward {
                    SINKHORN_WORKING_MATRICES
                        .saturating_mul(hh_u32)
                        .saturating_add(spec.dim.saturating_mul(2))
                } else {
                    hh_u32
                };
                work_floats.saturating_add(ROW_CONTROL_REGISTERS)
            } else {
                ROW_CONTROL_REGISTERS
            };
            let programs = i64::from(rows.div_ceil(plan.threads_per_block));
            Ok((work, programs, plan.threads_per_block, plan.smem_bytes, live_regs))
        }
        RowPriceSpec::MixedSources(spec, opts) => {
            let plan = validate_mixed_sources_plan_with_options(spec, opts, *facts)?;
            let elem = f64::from(spec.io_dtype.element_bytes());
            let s = f64::from(spec.sources);
            let explicit_s = f64::from(spec.sources - u32::from(opts.last_partial));
            let is_anchored = matches!(spec.kind, crate::codegen::rows::plan::MixedSourcesKind::Anchored);
            let out_elem = if spec.shifted { elem } else { 4.0 };
            let has_state = spec.shifted || opts.last_partial;
            let src_io_tensors = explicit_s + f64::from(u8::from(has_state)) + f64::from(u8::from(opts.last_partial));
            let table_folded = opts.is_table_folded();
            let tr = f64::from(opts.table_rows);
            let active_knots = tr.clamp(1.0, 2.0);
            let programs = if opts.backward && table_folded {
                i64::from(derive_persistent_ctas(rows, plan.warps_per_block, 1, *facts)?)
            } else {
                i64::from(rows)
            };
            let base_reads = if !table_folded {
                elems * elem * src_io_tensors
                    + elems * 4.0 // p_query: f32[R, D]
                    + s * 4.0 // p_starts: f32[S]
                    + if is_anchored { elems * 4.0 * s } else { 0.0 } // p_bias: f32[R, S*D]
                    + if spec.has_known { r * s * 4.0 } else { 0.0 }
                    + if spec.has_valid { s * 4.0 } else { 0.0 }
            } else {
                elems * elem * src_io_tensors
                    + r * tr * 4.0 // p_weights: f32[R_w, r]
                    + tr * c * 4.0 // p_query: f32[r, D]
                    + s * 4.0 // p_starts: f32[S]
                    + if is_anchored { tr * c * 4.0 * s } else { 0.0 } // p_bias: f32[r, S*D]
                    + if spec.has_known { tr * s * 4.0 } else { 0.0 }
                    + if spec.has_valid { s * 4.0 } else { 0.0 }
            };
            let (device_bytes, l2_reread, passes, ops, smem_tables, narrow_elems) = if !opts.backward {
                let writes = elems * out_elem * if opts.emit_stream { 2.0 } else { 1.0 };
                let db = base_reads + writes;
                let table_l2 = if table_folded {
                    elems * 4.0 * active_knots * (1.0 + if is_anchored { s } else { 0.0 })
                } else {
                    elems * 4.0 * (s - 1.0).max(0.0)
                };
                let reread = elems * elem * src_io_tensors + table_l2;
                let conv = if elem < 4.0 {
                    elems * (src_io_tensors + if spec.shifted { if opts.emit_stream { 2.0 } else { 1.0 } } else { 0.0 })
                } else {
                    0.0
                };
                let extra_ops = if table_folded {
                    elems * 2.0 * active_knots * (1.0 + if is_anchored { s } else { 0.0 })
                } else {
                    0.0
                };
                (db, reread, 2.0 * s, elems * (4.0 * s + 2.0) + extra_ops, r * (s * 16.0 + tr * 8.0), conv)
            } else {
                let cot_reads = elems * out_elem * if opts.emit_stream { 2.0 } else { 1.0 };
                let writes = if !table_folded {
                    elems * elem * src_io_tensors
                        + elems * 4.0 // d_query
                        + r * s * 4.0 // d_starts_row
                        + if is_anchored { elems * 4.0 * s } else { 0.0 } // d_bias
                        + if spec.has_known { r * s * 4.0 } else { 0.0 } // d_known
                } else {
                    let p_f = programs as f64;
                    elems * elem * src_io_tensors
                        + p_f * tr * c * 4.0 // d_query partials
                        + r * s * 4.0 // d_starts_row
                        + if is_anchored { p_f * tr * c * 4.0 * s } else { 0.0 } // d_bias partials
                        + if spec.has_known { r * s * 4.0 } else { 0.0 } // d_known (d_score)
                        + if opts.want_dweights { r * tr * 4.0 } else { 0.0 }
                };
                let db = base_reads + cot_reads + writes;
                let table_l2 = if table_folded {
                    elems * 4.0 * (active_knots * 2.0 * (1.0 + if is_anchored { s } else { 0.0 })
                        + if opts.want_dweights { tr * (1.0 + if is_anchored { s } else { 0.0 }) } else { 0.0 })
                } else {
                    elems * 4.0 * s + if is_anchored { elems * 4.0 * s } else { 0.0 }
                };
                let reread = elems * elem * src_io_tensors + table_l2 + cot_reads * s;
                let red_per_s = 3.0 + f64::from(u8::from(is_anchored)) + f64::from(u8::from(opts.emit_stream));
                let conv = if elem < 4.0 {
                    elems * (2.0 * src_io_tensors + if spec.shifted { if opts.emit_stream { 2.0 } else { 1.0 } } else { 0.0 })
                } else {
                    0.0
                };
                let extra_ops = if table_folded && opts.want_dweights {
                    elems * 2.0 * tr * (1.0 + if is_anchored { s } else { 0.0 })
                } else {
                    0.0
                };
                (db, reread, red_per_s * s, elems * (9.0 * s + 4.0) + extra_ops, r * (s * 64.0 + tr * 16.0), conv)
            };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes + l2_reread,
                shared_bytes: warp_reduce_smem(r, plan.warps_per_block, passes) + smem_tables,
                operations: ops,
                exponentials: r * s,
                conversions: narrow_elems,
                shuffles: warp_reduce_shuffles(r, plan.threads_per_block, passes),
                whole_reductions: r * passes,
                kernels: 1.0,
                ..Work::default()
            };
            Ok((
                work,
                programs,
                plan.threads_per_block,
                plan.total_smem_bytes,
                mixed_sources_est_regs(opts),
            ))
        }
        RowPriceSpec::GatedRead(spec, opts) => {
            let plan = gated_read_launch_plan(spec, opts, *facts)?;
            let w = f64::from(spec.ways);
            let io_e = f64::from(spec.io_dtype.element_bytes());
            let up_e = f64::from(spec.up_dtype.element_bytes());
            let out_e = f64::from(spec.out_dtype.element_bytes());
            let (device_bytes, ops, exps, narrow) = if !spec.backward {
                let db = elems * (w * (up_e + io_e) + out_e);
                let conv = elems
                    * (w * (f64::from(u8::from(up_e < 4.0)) + f64::from(u8::from(io_e < 4.0)))
                        + f64::from(u8::from(out_e < 4.0)));
                (db, elems * (5.0 * w + 1.0), elems * w, conv)
            } else {
                let d_streams_store = match opts.cotangent_out_bytes_per_elem {
                    Some(b) => elems * f64::from(b),
                    None => elems * w * io_e,
                };
                let cot_side_reads = opts.cotangent_side_bytes as f64;
                let db = elems
                    * (w * (2.0 * up_e + io_e)
                        + out_e
                        + if spec.has_other { w * io_e } else { 0.0 })
                    + d_streams_store
                    + cot_side_reads;
                let hook_extra_conv = f64::from(opts.cotangent_narrow_convs_per_elem);
                let conv = elems
                    * (w * (2.0 * f64::from(u8::from(up_e < 4.0))
                        + (2.0 + f64::from(u8::from(spec.has_other))) * f64::from(u8::from(io_e < 4.0)))
                        + f64::from(u8::from(out_e < 4.0))
                        + hook_extra_conv);
                (
                    db,
                    elems * (9.0 * w + 1.0),
                    elems * w * if spec.accurate { 2.0 } else { 1.0 },
                    conv,
                )
            };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes,
                shared_bytes: 0.0,
                operations: ops,
                exponentials: exps,
                conversions: narrow,
                kernels: 1.0,
                ..Work::default()
            };
            let runtime_v =
                gated_read_runtime_vec_elems(spec, opts, plan.threads_per_block, cols, *facts);
            let cot_packed = if runtime_v > 1
                && let Some(cot_bpe) = opts.cotangent_out_bytes_per_elem
            {
                (spec.ways * spec.io_dtype.element_bytes() + cot_bpe) * runtime_v / 4
            } else {
                0
            };
            let live_regs = if cot_packed > 0 {
                (48 + opts.cotangent_narrow_out_slots + cot_packed).min(facts.thread_registers)
            } else if !opts.has_hooks && plan.threads_per_block <= 512 {
                gated_read_target_regs(spec, *facts)
            } else {
                (spec.ways * 4 + 32).min(128)
            };
            Ok((work, i64::from(rows), plan.threads_per_block, 0, live_regs))
        }
        RowPriceSpec::BlockQuantize {
            spec,
            input_parts,
            decoded_dtype,
            kept_dtype,
            scale_group_blocks,
            prologue,
        } => {
            let group_blocks = if scale_group_blocks == 0 { 1 } else { scale_group_blocks };
            let per_row_46 = prologue.per_row_46_mae;
            let has_slices = prologue.slice_copies > 1 || prologue.slice_terms > 1;
            if per_row_46
                && !block_quantize_per_row_46_legal(
                    spec,
                    group_blocks,
                    decoded_dtype.is_some(),
                    has_slices,
                )
            {
                return Err(RowSpecError::InvalidBlockQuantConfig);
            }
            let base_spec = BlockQuantizeSpec {
                keep_activation: false,
                ..spec
            };
            let threads = validate_block_quant_spec(
                if spec.fused_gated_swiglu { spec } else { base_spec },
                *facts,
            )?;
            if group_blocks == 4 && (threads < 128 || !threads.is_multiple_of(128)) {
                return Err(RowSpecError::InvalidThreadsPerBlock);
            }
            let batch = if spec.batched { prologue.batch.max(1) } else { 1 };
            let total_elems = f64::from(batch) * elems;
            let elem = f64::from(spec.io_dtype.element_bytes());
            let (code_bytes_per_elem, block_sz) = match spec.format {
                BlockQuantFormat::MxFp8 => (1.0, 32.0),
                BlockQuantFormat::NvFp4 => (0.5, 16.0),
            };
            let multi_slice = matches!(spec.format, BlockQuantFormat::NvFp4)
                && !spec.dual_orientation
                && !spec.fused_gated_swiglu
                && decoded_dtype.is_none()
                && !per_row_46;
            let slice_copies = if multi_slice { prologue.slice_copies.max(1) } else { 1 };
            let slice_terms = if multi_slice { prologue.slice_terms.max(1) } else { 1 };
            let copies = if spec.dual_orientation { 2.0 } else { f64::from(slice_copies) };
            let work_copies = if spec.dual_orientation { 2.0 } else { f64::from(slice_terms) };
            let parts = f64::from(if spec.fused_gated_swiglu {
                2
            } else {
                input_parts.max(1)
            });
            let kept_bytes = if spec.keep_activation || kept_dtype.is_some() {
                total_elems * f64::from(kept_dtype.unwrap_or(spec.io_dtype).element_bytes())
            } else {
                0.0
            };
            let out_bytes = if let Some(dec_dt) = decoded_dtype {
                total_elems * f64::from(dec_dt.element_bytes())
            } else {
                copies * (total_elems * code_bytes_per_elem + total_elems / block_sz)
                    + if per_row_46 { r * 4.0 } else { 0.0 }
            };
            let pr_opts = BlockQuantizeOptions {
                per_row_46_mae: per_row_46,
                row_width_hint: prologue.row_width_hint,
                ..Default::default()
            };
            let pr_reg = pr_opts.per_row_46_reg_resident_for_cols(cols, threads);
            let pr_cached =
                per_row_46 && !pr_reg && pr_opts.per_row_46_cache_cols(threads, *facts) >= cols;
            let read_passes = if per_row_46 && !pr_reg && !pr_cached { 2.0 } else { 1.0 };
            let device_bytes = parts * total_elems * elem
                + out_bytes
                + kept_bytes
                + prologue.prologue_side_bytes as f64;
            let l2_bytes = device_bytes
                + (read_passes - 1.0)
                    * (parts * total_elems * elem + prologue.prologue_side_bytes as f64);
            let tiled_tr = block_quantize_uses_tiled_transpose_params(
                spec,
                group_blocks,
                decoded_dtype.is_some(),
                threads,
            );
            let vec_elems = block_quantize_untransposed_vec_elems_params(
                spec,
                group_blocks,
                decoded_dtype.is_some(),
                has_slices,
                per_row_46,
            );
            let grid_b = i64::from(batch.min(65_535));
            let (programs, shared, shared_traffic) = if per_row_46 {
                let sh = pr_opts.per_row_46_smem_bytes(threads, *facts);
                let traf =
                    if pr_cached { elems * 8.0 } else { 0.0 } + r * f64::from(threads / 32) * 8.0;
                (i64::from(rows), sh, traf)
            } else if spec.dual_orientation || tiled_tr {
                let tr = i64::from(rows.div_ceil(32));
                let tc = i64::from(cols.div_ceil(32));
                let tiles = f64::from(batch) * (tr as f64) * (tc as f64);
                let programs = if spec.dual_orientation {
                    grid_b * tr * tc.min(65_535)
                } else {
                    grid_b * tc * tr.min(65_535)
                };
                // Each [32x32] tile writes 4 KiB and reads 4 KiB through padded SMEM.
                (programs, BLOCK_QUANT_DUAL_SMEM_BYTES, tiles * 8192.0)
            } else if spec.transpose {
                let sh = if group_blocks > 1 { (threads / 32) * 4 } else { 0 };
                (
                    grid_b * i64::from(cols) * i64::from(rows.div_ceil(threads)),
                    sh,
                    if group_blocks > 1 { total_elems / 8.0 } else { 0.0 },
                )
            } else {
                let sh = if group_blocks > 1 { (threads / 32) * 4 } else { 0 };
                (
                    grid_b * i64::from(rows) * i64::from(cols.div_ceil(threads * vec_elems)),
                    sh,
                    if group_blocks > 1 { total_elems / 8.0 } else { 0.0 },
                )
            };
            let cand_mult = if per_row_46 { 2.0 } else { 1.0 };
            let pr_ops = if pr_reg {
                3.0 * cand_mult + 2.0
            } else if per_row_46 {
                5.0 * cand_mult + 8.0
            } else {
                5.0 * work_copies
            };
            let pr_shuffles = if per_row_46 {
                let warps = (threads / 32).max(1);
                let w0_steps = if warps > 1 { warps.next_power_of_two().trailing_zeros() } else { 0 };
                let row_red = warp_reduce_shuffles(r, threads, 1.0) + r * 32.0 * f64::from(w0_steps);
                if pr_reg { row_red } else { row_red + total_elems * 14.0 }
            } else if vec_elems > 1 {
                let lanes_per_blk = (block_sz as u32) / vec_elems;
                let steps = lanes_per_blk.trailing_zeros();
                total_elems * (f64::from(steps) / f64::from(vec_elems))
            } else {
                total_elems * 4.0 * work_copies
            };
            let work = Work {
                device_bytes,
                l2_bytes,
                shared_bytes: shared_traffic,
                operations: total_elems
                    * (pr_ops
                        + if spec.fused_gated_swiglu || parts > 1.0 { 5.0 * read_passes } else { 0.0 }
                        + f64::from(prologue.prologue_fp_ops) * read_passes),
                exponentials: total_elems
                    * (if spec.fused_gated_swiglu { read_passes } else { 0.0 }
                        + f64::from(prologue.prologue_special_ops) * read_passes),
                integer_operations: total_elems * f64::from(prologue.prologue_int_ops) * read_passes,
                conversions: total_elems
                    * (2.0 * work_copies * cand_mult
                        + if per_row_46 { if pr_reg { 2.0 } else { 4.0 } } else { 0.0 }
                        + if elem < 4.0 { parts * read_passes } else { 0.0 }
                        + f64::from(prologue.prologue_convs) * read_passes),
                shuffles: pr_shuffles,
                kernels: 1.0,
                ..Work::default()
            };
            // Every `per_row_46_mae` PTX kernel compiles both `L_FAST` and `L_P1`/`L_P2` in one
            // `.entry`, so both runtime branches share one static register allocation (`64`).
            let live_regs = if spec.dual_orientation || tiled_tr || per_row_46 {
                64
            } else if vec_elems > 1 {
                48
            } else {
                40
            };
            Ok((work, programs, threads, shared, live_regs))
        }
        RowPriceSpec::Router(spec, opts) => {
            let (plan, _) = validate_router_plan_with_options(spec, opts, *facts)?;
            let k = f64::from(spec.top_k);
            let has_groups = opts.expert_groups > 1;
            let warp_grp = router_warp_grouped(spec, opts, plan.warps_per_block, cols);
            let multi_row_cta =
                router_warp_grouped_eligible(spec, opts, plan.warps_per_block)
                    && plan.warps_per_block > 1;
            let cta_hist = warp_grp && router_uses_cta_histogram(spec, opts, plan.warps_per_block);
            let programs = if multi_row_cta {
                i64::from(rows.div_ceil(plan.warps_per_block))
            } else {
                i64::from(rows)
            };
            // `L_general` only touches `gs` + `gk` (`8 * G` bytes), excluding any unused CTA-histogram
            // reservation slack in `plan.total_smem_bytes`.
            let group_smem = if has_groups { opts.expert_groups * 8 } else { 0 };
            // Reads `p_logits` (`elems * 4`) + optional bias (`c * 4`), writes `p_scores` (`elems * 4`),
            // `p_weights` & `p_indices` (`r * k * 8`), and optionally updates `p_counts` (atomic multi-row
            // updates read+write `r * k * 8` after a separate `zeroed_ret_indices[3]` clear launch,
            // coalesced to expected unique non-zero bins per full/tail CTA under `cta_hist` where each
            // row selects `K` distinct experts without replacement; non-atomic single-row writes `c * 4`
            // in place plus `r * k * 4`).
            let counts_bytes = if !spec.emit_counts {
                0.0
            } else if cta_hist && cols > 0 {
                let w = plan.warps_per_block;
                let full_ctas = rows / w;
                let tail_rows = rows % w;
                let miss = (1.0 - (k / c).min(1.0)).max(0.0);
                let expected_unique = (full_ctas as f64) * c * (1.0 - miss.powi(w as i32))
                    + if tail_rows > 0 { c * (1.0 - miss.powi(tail_rows as i32)) } else { 0.0 };
                expected_unique * 8.0
            } else if opts.atomic_counts {
                r * k * 8.0
            } else {
                c * 4.0 + r * k * 4.0
            };
            let device_bytes = elems * 8.0
                + if opts.has_bias { c * 4.0 } else { 0.0 }
                + r * k * 8.0
                + counts_bytes;
            let cached = warp_grp || u64::from(cols) <= u64::from(plan.threads_per_block) * 8;
            let l2_reread = if cached {
                0.0
            } else {
                elems * 4.0 * (2.0 + k) + if spec.renormalize { r * k * 4.0 } else { 0.0 }
            };
            let is_softmax = matches!(opts.score_function, RouterScore::Softmax);
            let score_passes = if is_softmax { 2.0 } else { 0.0 };
            let group_passes = if has_groups && !warp_grp { f64::from(opts.expert_groups) } else { 0.0 };
            let passes = k + score_passes + group_passes;
            let shuffles = if warp_grp {
                // Top2 performs two 3-word (key, idx, val) warp reductions per group vs Max's one scalar reduction,
                // and each top-K pass (`emit_warp_argmax_key_idx_val`) shuffles 3 words (key, idx, val) per butterfly.
                let g_shfl_words = match opts.group_score {
                    RouterGroupScore::Top2 => 6.0,
                    RouterGroupScore::Max => 1.0,
                };
                let g_shfl = f64::from(opts.expert_groups) * g_shfl_words * 5.0 * 32.0 * r;
                warp_reduce_shuffles(r, 32, 3.0 * k + score_passes) + g_shfl
            } else {
                warp_reduce_shuffles(r, plan.threads_per_block, passes)
            };
            let shared_bytes = if warp_grp {
                if cta_hist {
                    (programs as f64) * c * 8.0 + r * k * 8.0
                } else {
                    0.0
                }
            } else {
                warp_reduce_smem(r, plan.warps_per_block, passes)
                    + r * k * 8.0
                    + r * f64::from(group_smem) * 2.0
            };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes + l2_reread,
                shared_bytes,
                operations: elems * (k + 4.0),
                exponentials: elems + if spec.renormalize && is_softmax { r * k } else { 0.0 },
                shuffles,
                whole_reductions: r * (k + score_passes),
                kernels: 1.0,
                ..Work::default()
            };
            let live_regs = if warp_grp {
                opts.expert_groups * 2 + 40
            } else if cached {
                64
            } else {
                48
            };
            // Occupancy uses the kernel's actual reserved SMEM (`plan.total_smem_bytes`), keeping
            // dynamic SMEM traffic (`shared_bytes`) separate.
            Ok((work, programs, plan.threads_per_block, plan.total_smem_bytes, live_regs))
        }
        RowPriceSpec::GatherRow(spec) => {
            let plan = validate_gather_row_spec(spec, *facts)?;
            let cfg = crate::codegen::rows::quantize::gather_row_launch_config(spec, plan, *facts);
            let elem = f64::from(spec.io_dtype.element_bytes());
            let out_elem = f64::from(spec.out_dtype.element_bytes());
            let routes = f64::from(spec.routes);
            let table_bytes = r * routes * if spec.has_weights { 8.0 } else { 4.0 };
            let (device_bytes, l2_bytes, shared_bytes, passes) = match spec.kind {
                GatherRowKind::GatherSum => {
                    let dev = elems * elem * routes
                        + elems * out_elem * if spec.has_initial { 2.0 } else { 1.0 }
                        + table_bytes;
                    let smem = if cfg.direct_routes { 0.0 } else { table_bytes * 2.0 };
                    (dev, dev, smem, 0.0)
                }
                GatherRowKind::GatherDot => {
                    let dev = elems * elem * (routes + 1.0) + r * routes * out_elem + table_bytes;
                    if cfg.fused_dot {
                        let smem = if plan.warps_per_block > 1 {
                            r * routes * f64::from(plan.warps_per_block) * 8.0
                        } else {
                            0.0
                        };
                        (dev, dev, smem, routes)
                    } else {
                        let l2 = dev + elems * elem * (routes - 1.0).max(0.0);
                        let smem = table_bytes * 2.0
                            + warp_reduce_smem(r, plan.warps_per_block, routes)
                            + r * routes * 8.0;
                        (dev, l2, smem, routes)
                    }
                }
            };
            let work = Work {
                device_bytes,
                l2_bytes,
                shared_bytes,
                operations: elems * 2.0 * routes,
                conversions: if elem < 4.0 { elems * (routes + 1.0) } else { 0.0 },
                shuffles: warp_reduce_shuffles(r, plan.threads_per_block, passes),
                whole_reductions: r * passes,
                kernels: 1.0,
                ..Work::default()
            };
            let programs = i64::from(rows.min(cfg.max_grid));
            Ok((work, programs, plan.threads_per_block, cfg.smem_bytes, cfg.live_regs))
        }
        RowPriceSpec::RowChain(spec) => {
            let plan = validate_row_chain_spec(spec, *facts)?;
            let elem = f64::from(spec.io_dtype.element_bytes());
            let out_elem = f64::from(spec.out_dtype.element_bytes());
            let sides = f64::from(spec.num_sides);
            let aux = f64::from(spec.num_aux_outs);
            let passes = match spec.reduce {
                RowChainReduce::None => 0.0,
                RowChainReduce::LayerNorm { .. } | RowChainReduce::Softmax => 2.0,
                RowChainReduce::Sum | RowChainReduce::Max | RowChainReduce::Mean | RowChainReduce::RmsNorm { .. } => {
                    1.0
                }
            };
            let device_bytes = elems * ((1.0 + sides) * elem + (1.0 + aux) * out_elem);
            let reread = if passes > 0.0 && matches!(plan.cache_tier, RowCacheTier::Streaming) {
                elems * elem
            } else {
                0.0
            };
            let stage_traffic = match plan.cache_tier {
                RowCacheTier::SmemStaged { stage_bytes } => r * f64::from(stage_bytes) * 2.0,
                RowCacheTier::Streaming => 0.0,
            };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes + reread,
                shared_bytes: warp_reduce_smem(r, plan.warps_per_block, passes) + stage_traffic,
                operations: elems * (3.0 + sides + 3.0 * passes),
                exponentials: if matches!(spec.reduce, RowChainReduce::Softmax) { elems } else { 0.0 },
                conversions: if elem < 4.0 || out_elem < 4.0 { elems * (2.0 + sides + aux) } else { 0.0 },
                shuffles: warp_reduce_shuffles(r, plan.threads_per_block, passes),
                whole_reductions: r * passes,
                kernels: 1.0,
                ..Work::default()
            };
            Ok((work, i64::from(rows), plan.threads_per_block, plan.total_smem_bytes, 48))
        }
        RowPriceSpec::RowMap { spec, opts } => {
            let plan = derive_row_launch_plan(
                ReductionIoDType::Bf16,
                spec.row_width_hint,
                0,
                false,
                spec.threads_per_block,
                *facts,
            )?;
            let (_, live_regs) = row_map_vec_width_and_regs(opts, plan.threads_per_block, *facts);
            let rs = f64::from(opts.row_sums);
            let device_bytes = elems * f64::from(opts.io_bytes.max(4)) + r * rs * 4.0;
            let smem = row_map_smem_bytes(opts.row_sums as usize, plan.warps_per_block, facts.max_smem_bytes)?;
            let multi_warp_red = opts.row_sums > 0 && plan.warps_per_block > 1;
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes,
                shared_bytes: if multi_warp_red { warp_reduce_smem(r, plan.warps_per_block, rs) } else { 0.0 },
                operations: elems * f64::from(opts.ops.max(1)),
                shuffles: if opts.row_sums > 0 { warp_reduce_shuffles(r, plan.threads_per_block, rs) } else { 0.0 },
                whole_reductions: if multi_warp_red { r } else { 0.0 },
                kernels: 1.0,
                ..Work::default()
            };
            Ok((work, i64::from(rows), plan.threads_per_block, smem, live_regs))
        }
        RowPriceSpec::TopKMask(spec) => {
            let plan = validate_top_k_mask_spec(spec, *facts)?;
            let elem = f64::from(spec.io_dtype.element_bytes());
            let out_elem = if spec.mask_output { 1.0 } else { elem };
            let keep_elem = if spec.has_keep { 1.0 } else { 0.0 };
            let k = f64::from(spec.top_k);
            let radix = !spec.emit_indices && !spec.emit_values;
            let passes = if radix { 4.0 } else { k + 1.0 };
            let in_read = elems * (elem + keep_elem);
            let device_bytes = in_read
                + elems * out_elem
                + r * k * (if spec.emit_indices { 4.0 } else { 0.0 } + if spec.emit_values { elem } else { 0.0 });
            // Selection caches `in`/`keep` in registers when `cols <= 8 * threads` (`scan.rs:212-216`),
            // reading once; wider rows scan global memory across all `k` rounds plus Pass 2 (`k + 1` reads).
            let extra_l2_reads = if radix {
                3.0 * in_read
            } else if cols <= 8 * plan.threads_per_block {
                0.0
            } else {
                k * in_read
            };
            let shuffles = if radix {
                let p4_iters = f64::from(cols.div_ceil(4 * plan.threads_per_block));
                let warp_scan_steps = f64::from(plan.warps_per_block.next_power_of_two().trailing_zeros());
                let hist_refine = r * 3.0 * 15.0 * 32.0;
                let tie_scans = r
                    * p4_iters
                    * (5.0 * f64::from(plan.threads_per_block) + 32.0 * warp_scan_steps);
                warp_reduce_shuffles(r, plan.threads_per_block, passes) + hist_refine + tie_scans
            } else {
                warp_reduce_shuffles(r, plan.threads_per_block, passes)
            };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes + extra_l2_reads,
                shared_bytes: warp_reduce_smem(r, plan.warps_per_block, passes)
                    + if radix {
                        r * f64::from(crate::codegen::rows::TOPK_RADIX_WORKSPACE_BYTES) * 3.0
                    } else {
                        0.0
                    },
                operations: elems * (if radix { 10.0 } else { k + 3.0 }),
                conversions: if elem < 4.0 { elems } else { 0.0 },
                shuffles,
                whole_reductions: r * passes,
                kernels: 1.0,
                ..Work::default()
            };
            let live_regs = if radix {
                crate::codegen::rows::scan::topk_radix_launch_config(plan, *facts).1
            } else {
                48
            };
            Ok((work, i64::from(rows), plan.threads_per_block, plan.total_smem_bytes, live_regs))
        }
        RowPriceSpec::ChunkedPrefixScan(spec) => {
            let plan = validate_chunked_prefix_scan_spec(spec, *facts)?;
            let elem_words = if matches!(spec.op, crate::codegen::rows::plan::PrefixScanOp::Affine) {
                2.0
            } else {
                1.0
            };
            let tile_elems = plan.threads_per_block * crate::codegen::rows::scan::SCAN_ITEMS_PER_THREAD;
            let chunks = cols.div_ceil(tile_elems).min(65_535);
            let programs = i64::from(rows) * i64::from(chunks);
            let device_bytes = elems * 4.0 * elem_words * 2.0
                + if spec.emit_chunk_totals { (programs as f64) * 4.0 * elem_words } else { 0.0 }
                + if spec.has_carry_in { (programs as f64) * 4.0 * elem_words } else { 0.0 };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes,
                shared_bytes: (programs as f64) * f64::from(plan.warps_per_block) * 16.0 * elem_words,
                operations: elems * 3.0 * elem_words,
                shuffles: warp_reduce_shuffles(programs as f64, plan.threads_per_block, elem_words),
                whole_reductions: (programs as f64) * elem_words,
                kernels: 1.0,
                ..Work::default()
            };
            let live_regs = if matches!(spec.op, crate::codegen::rows::plan::PrefixScanOp::Affine) { 56 } else { 44 };
            Ok((work, programs, plan.threads_per_block, plan.total_smem_bytes, live_regs))
        }
        RowPriceSpec::ChannelScan { spec, terms, channels } => {
            let warps = crate::codegen::rows::plan::derive_row_warps(0, false, spec.threads_per_block, *facts)?;
            let threads = warps * 32;
            let lanes = u32::from(terms.vec_lanes());
            let tile_elems = threads * crate::codegen::rows::scan::SCAN_ITEMS_PER_THREAD;
            let gx = channels.div_ceil(threads * lanes).max(1);
            let gy = cols.div_ceil(tile_elems).clamp(1, 65_535);
            let gz = rows.clamp(1, 65_535);
            let programs = i64::from(gx) * i64::from(gy) * i64::from(gz);
            let affine = matches!(spec.op, crate::codegen::rows::plan::PrefixScanOp::Affine);
            let elem_words = if affine { 2.0 } else { 1.0 };
            let c = f64::from(channels);
            let total_elems = elems * c;
            let chunks_l = f64::from(cols.div_ceil(tile_elems));
            let boundary_bytes = f64::from(rows) * chunks_l * c * 4.0 * elem_words;
            let mask_bytes = if terms.masked { elems * 4.0 } else { 0.0 };
            let device_bytes = total_elems * 4.0 * elem_words * 2.0
                + if terms.addend { total_elems * 4.0 } else { 0.0 }
                + mask_bytes
                + if spec.emit_chunk_totals { boundary_bytes } else { 0.0 }
                + if spec.has_carry_in { boundary_bytes } else { 0.0 };
            let work = Work {
                device_bytes,
                l2_bytes: device_bytes + mask_bytes * f64::from(gx - 1),
                operations: total_elems
                    * (3.0 * elem_words
                        + if terms.addend { 1.0 } else { 0.0 }
                        + if terms.masked { 1.0 } else { 0.0 }),
                kernels: 1.0,
                ..Work::default()
            };
            let live_regs = if affine { 56 } else { 44 };
            Ok((work, programs, threads, 0, live_regs))
        }
    }
}

fn row_schedule_key(
    resolved: RowPriceSpec,
    rows: u32,
    cols: u32,
    geometry: LaunchGeometry,
    live_regs: u32,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = Fnv64::new();
    b"rows".hash(&mut h);
    (rows, cols, geometry, live_regs).hash(&mut h);
    match resolved {
        RowPriceSpec::RowNorm { spec, backward, opts, .. } => {
            (
                0u8,
                backward,
                spec.kind,
                spec.residual,
                spec.gate_form,
                row_norm_fwd_warp_per_row(spec, opts),
                spec.epilogue,
                spec.accurate,
            )
                .hash(&mut h);
        }
        RowPriceSpec::Swiglu(s) => (1u8, s.backward, s.accurate).hash(&mut h),
        RowPriceSpec::MhcCollapsedNorm(s, _) => (2u8, s.backward, s.streams, s.accurate).hash(&mut h),
        RowPriceSpec::MhcStreamMix(s, _) => {
            (3u8, std::mem::discriminant(&s.kind), s.streams, s.backward).hash(&mut h);
        }
        RowPriceSpec::Sinkhorn(_) => 4u8.hash(&mut h),
        RowPriceSpec::MixedSources(s, _) => {
            (5u8, std::mem::discriminant(&s.kind), s.sources, s.accurate).hash(&mut h);
        }
        RowPriceSpec::GatedRead(s, _) => (6u8, s.backward, s.ways, s.accurate).hash(&mut h),
        RowPriceSpec::BlockQuantize { spec, scale_group_blocks, .. } => {
            (
                7u8,
                spec.format,
                spec.transpose,
                spec.dual_orientation,
                spec.fused_gated_swiglu,
                scale_group_blocks,
            )
                .hash(&mut h);
        }
        RowPriceSpec::Router(..) => 8u8.hash(&mut h),
        RowPriceSpec::GatherRow(s) => (9u8, s.kind, s.routes).hash(&mut h),
        RowPriceSpec::RowChain(_) => 10u8.hash(&mut h),
        RowPriceSpec::RowMap { .. } => 11u8.hash(&mut h),
        RowPriceSpec::TopKMask(_) => 12u8.hash(&mut h),
        RowPriceSpec::ChunkedPrefixScan(_) => 13u8.hash(&mut h),
        RowPriceSpec::ChannelScan { .. } => 14u8.hash(&mut h),
    }
    h.finish()
}

/// Predicted [`LaunchTiming`] of launching `spec` on `(rows, cols)` on `facts`' device, through
/// Rime's calibrated `"rows"` quote (`rime_facts::quote::quote`), sharing one schedule key across
/// single-launch variants that preserve geometry, SMEM, registers, and reduction path.
pub fn row_plan_timing(
    spec: RowPriceSpec,
    rows: u32,
    cols: u32,
    facts: &NvidiaTargetFacts,
) -> Result<LaunchTiming, RowSpecError> {
    let resolved = if spec.requested_threads() > 0 {
        spec
    } else {
        cheapest_row_spec(spec, rows, cols, facts)?
    };
    let (work, programs, threads, shared, live_regs) = row_launch_work(resolved, rows, cols, facts)?;
    let resident = rows_resident(facts, threads, shared, live_regs).map_err(RowSpecError::Legalize)?;
    let geom = (programs, resident, threads, shared);
    let main = (work, geom, live_regs);
    let mut launch_a = 0.0;
    let is_two_launch = matches!(
        resolved,
        RowPriceSpec::Router(router_spec, router_opts)
            if router_spec.emit_counts && router_opts.atomic_counts
    );
    if let Some(seconds) = measured_price(facts, "rows", || fingerprint((facts, resolved, rows, cols))) {
        let clear = if is_two_launch {
            calibrated_zero_fill_seconds(u64::from(cols) * 4, facts).map_err(RowSpecError::Legalize)?
        } else {
            0.0
        };
        return LaunchTiming::calibrated_only(seconds + clear)
            .ok_or(RowSpecError::Legalize(IsaLegalityError::CatalogFactUnavailable));
    }
    let calibrated = if is_two_launch {
        let clear = zero_fill_launch(f64::from(cols) * 4.0, facts);
        score_launches(facts, "rows", &[clear, main], |sku, fam, launches, analytic| {
            launch_a = analytic;
            quote(sku, fam, launches, analytic)
        })
        .map_err(RowSpecError::Legalize)?
    } else {
        score_launches(facts, "rows", &[main], |sku, fam, launches, analytic| {
            launch_a = analytic;
            quote(sku, fam, launches, analytic)
        })
        .map_err(RowSpecError::Legalize)?
    };
    let schedule_key = (!is_two_launch).then(|| row_schedule_key(resolved, rows, cols, geom, live_regs));
    LaunchTiming::with_schedule(calibrated, launch_a, 0.0, schedule_key)
        .ok_or(RowSpecError::Legalize(IsaLegalityError::CatalogFactUnavailable))
}

/// Predicted seconds of launching `spec` on `(rows, cols)` on `facts`' device, through Rime's calibrated
/// `"rows"` quote (`rime_facts::quote::quote`), bounded below by the `nvgpu-lean` physics floor.
/// Unpinned (`threads_per_block == 0`) specs resolve through [`cheapest_row_spec`] first so callers
/// always quote the emitted thread geometry.
pub fn row_plan_seconds(
    spec: RowPriceSpec,
    rows: u32,
    cols: u32,
    facts: &NvidiaTargetFacts,
) -> Result<f64, RowSpecError> {
    row_plan_timing(spec, rows, cols, facts).map(LaunchTiming::calibrated_seconds)
}

/// Resolves any unpinned (`threads_per_block == 0`) row spec to its emitted thread count via
/// [`cheapest_row_spec`] and returns `(resolved_spec, seconds)`.
pub fn resolve_row_plan_seconds(
    spec: RowPriceSpec,
    rows: u32,
    cols: u32,
    facts: &NvidiaTargetFacts,
) -> Result<(RowPriceSpec, f64), RowSpecError> {
    let chosen = cheapest_row_spec(spec, rows, cols, facts)?;
    let seconds = row_plan_seconds(chosen, rows, cols, facts)?;
    Ok((chosen, seconds))
}

/// Within-group candidate rank key for `spec` on `(rows, cols)` on `facts`' device, through
/// `rime_facts::quote::rank_key` (lower is better; use [`row_plan_seconds`] for absolute seconds).
pub fn row_plan_rank_key(
    spec: RowPriceSpec,
    rows: u32,
    cols: u32,
    facts: &NvidiaTargetFacts,
) -> Result<f64, RowSpecError> {
    let (work, programs, threads, shared, live_regs) = row_launch_work(spec, rows, cols, facts)?;
    let resident = rows_resident(facts, threads, shared, live_regs).map_err(RowSpecError::Legalize)?;
    score_launch(facts, "rows", work, (programs, resident, threads, shared), live_regs, rank_key)
        .map_err(RowSpecError::Legalize)
}

/// Legal and active warp-count candidates for one `rows` decision so narrow rows never evaluate
/// dead-thread CTAs (e.g. 1,024 threads on a 128-element row where only 16 threads touch data).
fn row_candidate_warps(
    spec: RowPriceSpec,
    rows: u32,
    cols: u32,
    facts: &NvidiaTargetFacts,
) -> Vec<u32> {
    let max_warps = facts.max_threads_per_block.min(1024) / 32;
    let pow2 = |cap: u32| -> Vec<u32> {
        let limit = max_warps.min(cap.max(1));
        [1u32, 2, 4, 8, 16, 32]
            .into_iter()
            .filter(|&w| w <= limit)
            .collect()
    };
    match spec {
        RowPriceSpec::Sinkhorn(_) => (1..=max_warps).collect(),
        RowPriceSpec::BlockQuantize { spec: bq, .. } if bq.dual_orientation => vec![4],
        RowPriceSpec::BlockQuantize { scale_group_blocks: 4, .. } => [4u32, 8, 16, 32]
            .into_iter()
            .filter(|w| *w <= max_warps)
            .collect(),
        RowPriceSpec::BlockQuantize { spec: bq, scale_group_blocks, decoded_dtype: None, .. }
            if bq.transpose && scale_group_blocks <= 1 =>
        {
            [2u32, 4, 8, 16, 32]
                .into_iter()
                .filter(|&w| w <= max_warps)
                .collect()
        }
        // `ChunkedPrefixScan` restarts its prefix every `4 * threads_per_block`, so changing
        // `threads_per_block` alters the mathematical chunk boundaries; keep its planned tile.
        RowPriceSpec::ChunkedPrefixScan(_) | RowPriceSpec::ChannelScan { .. } => Vec::new(),
        RowPriceSpec::RowNorm { spec: rn, backward: false, opts, .. }
            if row_norm_fwd_warp_per_row(rn, opts) =>
        {
            // Below `min_occ_warps` per CTA, `resident_blocks` caps SM thread occupancy below 100%
            // (1-warp CTAs cap at 50% on sm80/90/100/103 and 33% on sm86/89/120). Order
            // largest-first so equal-price WPR ties minimize CTA count (0 SMEM, 0 barriers).
            let min_occ_warps = (facts.resident_threads / 32)
                .div_ceil(facts.resident_blocks.max(1))
                .min(16)
                .min(max_warps);
            let full_gpu = u64::from(rows)
                >= u64::from(facts.multiprocessors).saturating_mul(u64::from(min_occ_warps));
            [16u32, 8, 4, 2, 1]
                .into_iter()
                .filter(|&w| {
                    w <= max_warps
                        && (w == 1 || rows >= w)
                        && (!full_gpu || w >= min_occ_warps)
                })
                .collect()
        }
        RowPriceSpec::RowNorm { spec: rn, backward: true, fixed_ctas, opts }
            if cols == rn.row_width_hint
                && derive_row_norm_bwd_plan(
                    RowNormSpec { threads_per_block: 64, ..rn },
                    opts,
                    *facts,
                )
                .is_ok_and(|p| p.wpr_multi_elems.is_some()) =>
        {
            let ctas = fixed_ctas.unwrap_or(1).max(1);
            [1u32, 2, 4, 8]
                .into_iter()
                .filter(|&w| {
                    w <= max_warps
                        && (w == 1
                            || (u64::from(rows) >= u64::from(ctas).saturating_mul(u64::from(w))
                                && derive_row_norm_bwd_plan(
                                    RowNormSpec { threads_per_block: w * 32, ..rn },
                                    opts,
                                    *facts,
                                )
                                .is_ok_and(|p| p.wpr_multi_elems.is_some())))
                })
                .collect()
        }
        RowPriceSpec::RowNorm { spec: rn, .. } => {
            let vec_elems = 16 / rn.io_dtype.element_bytes();
            pow2(cols.div_ceil(vec_elems * 32))
        }
        RowPriceSpec::Swiglu(sw) => {
            let vec_elems = if sw.io_dtype == sw.up_dtype {
                16 / sw.io_dtype.element_bytes()
            } else {
                1
            };
            pow2(cols.div_ceil(vec_elems * 32))
        }
        RowPriceSpec::MhcCollapsedNorm(mc, _) => {
            pow2(cols.div_ceil(mhc_collapsed_vec_elems(mc) * 32))
        }
        RowPriceSpec::MhcStreamMix(sm, opts) => {
            pow2(cols.div_ceil(mhc_stream_mix_vec_elems_with_options(sm, opts) * 32))
        }
        RowPriceSpec::GatedRead(gr, opts) => [1u32, 2, 4, 8, 16, 32]
            .into_iter()
            .filter(|&w| {
                let width = gated_read_runtime_vec_elems(gr, opts, w * 32, cols, *facts);
                w <= max_warps && w <= cols.div_ceil(width * 32).max(1)
            })
            .collect(),
        RowPriceSpec::BlockQuantize { prologue, .. } if prologue.per_row_46_mae => {
            pow2(cols.div_ceil(32))
        }
        RowPriceSpec::BlockQuantize {
            spec: bq,
            scale_group_blocks,
            decoded_dtype,
            prologue,
            ..
        } => {
            let gb = if scale_group_blocks == 0 { 1 } else { scale_group_blocks };
            let has_slices = prologue.slice_copies > 1 || prologue.slice_terms > 1;
            let vec_elems = block_quantize_untransposed_vec_elems_params(
                bq,
                gb,
                decoded_dtype.is_some(),
                has_slices,
                false,
            );
            if vec_elems > 1 {
                pow2(cols.div_ceil(vec_elems * 32))
            } else {
                pow2((if bq.transpose { rows } else { cols }).div_ceil(16))
            }
        }
        RowPriceSpec::Router(rt, ro)
            if router_warp_grouped(rt, ro, 1, cols) && !(rt.emit_counts && !ro.atomic_counts) =>
        {
            // Order largest-first (`8, 4, 2, 1`) so multi-warp token packing achieves 100% SM
            // occupancy (`W=8` -> 256t), 8× fewer CTAs, and CTA SMEM histogram coalescing.
            [8u32, 4, 2, 1]
                .into_iter()
                .filter(|&w| w <= max_warps && (w == 1 || rows >= w))
                .collect()
        }
        RowPriceSpec::RowMap { opts, .. } => {
            let (max_vlen, _) = row_map_vec_width_and_regs(opts, 32, *facts);
            let max_runs_vec =
                max_vlen > 1 && (cols.is_multiple_of(max_vlen) || !opts.has_parted_gt1);
            [1u32, 2, 4, 8, 16, 32]
                .into_iter()
                .filter(|&w| {
                    let (vlen, _) = row_map_vec_width_and_regs(opts, w * 32, *facts);
                    let all_vec_rows = vlen > 1
                        && (cols.is_multiple_of(vlen) || (rows <= 1 && !opts.has_parted_gt1));
                    let active = if all_vec_rows { (cols / vlen).max(cols % vlen) } else { cols };
                    w <= max_warps
                        && (w == 1 || !max_runs_vec || vlen == max_vlen)
                        && w <= active.div_ceil(32).max(1)
                })
                .collect()
        }
        RowPriceSpec::GatherRow(g) => {
            let vlen = 16 / g.io_dtype.element_bytes();
            let active = if cols.is_multiple_of(vlen) { cols / vlen } else { cols };
            pow2(active.div_ceil(32).max(1))
        }
        RowPriceSpec::MixedSources(..)
        | RowPriceSpec::Router(..)
        | RowPriceSpec::RowChain(_)
        | RowPriceSpec::TopKMask(_) => pow2(cols.div_ceil(32)),
    }
}

/// `spec` with the legal `threads_per_block` whose `"rows"` [`rank_key`] is lowest. A nonzero
/// `threads_per_block` that `spec` already states stays, and ties keep the integer planner's own choice.
/// The planner's error stands only where no candidate thread count is legal.
pub fn cheapest_row_spec(
    spec: RowPriceSpec,
    rows: u32,
    cols: u32,
    facts: &NvidiaTargetFacts,
) -> Result<RowPriceSpec, RowSpecError> {
    if spec.requested_threads() > 0 {
        let _ = row_plan_rank_key(spec, rows, cols, facts)?;
        return Ok(spec);
    }
    let candidates = row_candidate_warps(spec, rows, cols, facts);
    let prefer_candidate_order = (matches!(
        spec,
        RowPriceSpec::RowNorm { spec: rn, backward: false, opts, .. }
            if row_norm_fwd_warp_per_row(rn, opts)
    ) || matches!(
        spec,
        RowPriceSpec::Router(rt, ro)
            if router_warp_grouped(rt, ro, 1, cols) && !(rt.emit_counts && !ro.atomic_counts)
    )) && !candidates.is_empty();
    // The calibrated runtime assumes all live values fit. A block that
    // exceeds the register file can only launch with extra local traffic.
    // Keep it behind every resident alternative, including for the oracle.
    // Explicit pins remain legal and are certified against their own PTX.
    let mut ranked = Vec::new();
    let mut first_error = None;
    let own = (!prefer_candidate_order).then_some(spec);
    for candidate in own.into_iter().chain(candidates.iter().map(|&w| spec.with_threads(w * 32))) {
        let (work, programs, threads, shared, regs) = match row_launch_work(candidate, rows, cols, facts) {
            Ok(launch) => launch,
            Err(error) => {
                first_error.get_or_insert(error);
                continue;
            }
        };
        if !candidates.is_empty() && !candidates.contains(&(threads / 32)) {
            continue;
        }
        if ranked.iter().any(|&(_, _, n)| n == threads) {
            continue;
        }
        let resident = rows_resident(facts, threads, shared, regs).map_err(RowSpecError::Legalize)?;
        let key = score_launch(facts, "rows", work, (programs, resident, threads, shared), regs, rank_key)
            .map_err(RowSpecError::Legalize)?;
        let spills = row_register_slots(facts, threads, regs) == 0;
        ranked.push((spills, key, threads));
    }
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let Some(&(spill, _, first)) = ranked.first() else {
        return Err(first_error.unwrap_or(RowSpecError::InvalidThreadsPerBlock));
    };
    let count = finalist_count(facts);
    if count == 1 {
        return Ok(spec.with_threads(first));
    }
    let end = ranked.partition_point(|&(over, _, _)| spill == over).min(count);
    let winner = select_tile(&ranked[..end], |&(_, _, threads)| {
        let (work, programs, threads, shared, regs) = row_launch_work(spec.with_threads(threads), rows, cols, facts)?;
        let resident = rows_resident(facts, threads, shared, regs).map_err(RowSpecError::Legalize)?;
        score_launch(facts, "rows", work, (programs, resident, threads, shared), regs,
            |sku, _, launches, analytic| {
                let mut item = finalist(sku, "rows", launches, analytic, vec![rows, cols], vec![threads])?;
                item.fingerprint = Some(fingerprint((facts, spec.with_threads(threads), rows, cols)));
                Ok::<_, rime_facts::bounds::BoundsError>(item)
            })
            .map_err(RowSpecError::Legalize)
    }, |_| RowSpecError::Legalize(IsaLegalityError::CatalogFactUnavailable))?;
    Ok(spec.with_threads(winner.expect("the first schedule is shortlisted").0.2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::gemm::plan::{
        GemmEpilogue, GemmGatherMode, GemmOutputDType, derive_gemm_plan,
    };
    use rime_facts::TargetSm;

    #[test]
    fn specialized_products_pay_the_full_register_ring_and_reduced_hook_rows() {
        use rime_schedule::hook_ir::{Dtype, Output, Value};
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let raw = GemmPlanRequest {
            requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 64, requested_stages: 2,
            ..request(1024, 1024, 1024)
        };
        let launch = derive_gemm_plan(raw, h100).unwrap();
        let registers = crate::codegen::gemm::specialized::product_ring_registers(&launch, &h100).unwrap();
        assert_eq!(registers, 128 * (128 + 256));
        assert_eq!(h100.block_registers / registers, 1);
        let mut output = Output { value: Value(0), dtype: Dtype::F32, summed: Some(64) };
        assert_eq!(hook_output_row_bytes(&output, 129), 3.0 * 4.0);
        output.summed = None;
        assert_eq!(hook_output_row_bytes(&output, 129), 129.0 * 4.0);
    }

    fn request(m: u32, n: u32, k: u32) -> GemmPlanRequest {
        GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m,
            n,
            k,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        }
    }

    fn beats_admitted_tile(
        req: GemmPlanRequest, facts: NvidiaTargetFacts, b_kn: bool, winner: GemmLaunchPlan,
        (m, n, k, stages, cluster): TileChoice,
    ) {
        let baseline = GemmPlanRequest {
            requested_tile_m: m, requested_tile_n: n, requested_tile_k: k, requested_stages: stages,
            ..req
        };
        let (other, _) = derive_gemm_plan_for_destination(
            baseline, facts, (b_kn, 1), GemmReads::NONE, DenseDestination::WHOLE, cluster,
        ).unwrap();
        let cost = |plan| gemm_plan_rank_key_hooked(
            &req, plan, &facts, b_kn, GemmReads::NONE, OperandReadHooks::NONE,
        ).unwrap().unwrap();
        assert!(cost(&winner) <= cost(&other), "{winner:?} lost to the admitted alternative {other:?}");
    }

    #[test]
    fn every_dense_plan_has_a_finite_price() {
        for sm in [TargetSm::Sm80, TargetSm::Sm86, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let price = |m, n, k| {
                let req = request(m, n, k);
                let plan = derive_gemm_plan(req, facts).unwrap();
                gemm_product_seconds(&req, &plan, &facts, false, Hooks::default(), false).unwrap().unwrap()
            };
            let small = price(300, 1000, 256);
            let large = price(4096, 4096, 4096);
            assert!(small.is_finite() && small > 0.0, "{sm:?}: {small}");
            assert!(large.is_finite() && large > small, "{sm:?}: {small} {large}");
        }
    }

    #[test]
    fn no_legal_tile_is_cheaper_than_the_cheapest() {
        for sm in [TargetSm::Sm80, TargetSm::Sm86, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let rank = |req| {
                let (plan, _) =
                    derive_gemm_plan_for_destination(req, facts, (false, 1), GemmReads::NONE, DenseDestination::WHOLE, 0)
                        .ok()?;
                gemm_plan_rank_key(&req, &plan, &facts, GemmReads::NONE).unwrap()
            };
            for (m, n, k) in [(1024, 1024, 64), (300, 1000, 256), (128, 4096, 4096)] {
                let least = rank(cheapest_gemm_request(request(m, n, k), &facts).unwrap()).unwrap();
                for requested_tile_m in [0, 64, 128, 256] {
                    for requested_tile_n in [0, 64, 128, 192, 256] {
                        for requested_tile_k in [0, 32, 64, 128] {
                            let req = GemmPlanRequest {
                                requested_tile_m,
                                requested_tile_n,
                                requested_tile_k,
                                ..request(m, n, k)
                            };
                            assert!(rank(req).is_none_or(|other| other >= least), "{sm:?} {req:?}");
                        }
                    }
                }
            }
            // What is asked for stays.
            let asked = GemmPlanRequest { requested_tile_n: 64, ..request(1024, 1024, 256) };
            assert_eq!(cheapest_gemm_request(asked, &facts).unwrap().requested_tile_n, 64);
        }
    }

    /// An H100's dense products, laid as a framework's kernels lie (B `[K, N]`), take K tiles of whole 128-byte rows:
    /// a prefill's 128 x 256 tiles at 64 or more, which ran at 1.8 times the rate of the 16 a tie of prices kept, and a
    /// decode's 64-row tiles at 64 or more, not 48 (96-byte rows, two thirds of 128's rate). A K tile asked for stays.
    #[test]
    fn an_h100_product_takes_k_tiles_of_whole_swizzle_rows() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let tile_k = |req: GemmPlanRequest| {
            let (_, plan, _) = cheapest_gemm_request_for_layout(req, &h100, (true, 1), GemmReads::NONE, |_, _| Ok(()))
                .unwrap();
            plan.tile_k
        };
        for (m, n, k) in [(4160, 24576, 4096), (2112, 4096, 12288), (64, 24576, 4096), (64, 4096, 4096)] {
            let found = tile_k(GemmPlanRequest { persistent: true, ..request(m, n, k) });
            assert!(found >= 64 && found.is_multiple_of(64), "{m}x{n}x{k}: K tile {found}");
        }
        assert_eq!(tile_k(GemmPlanRequest { persistent: true, requested_tile_k: 16, ..request(4160, 24576, 4096) }), 16);
    }

    /// An H100's products with B `[K, N]` take N tiles whose rows lie in a swizzle of 64 bytes or more: 128 x 208 (a
    /// 32-byte swizzle) ran 2112 x 6144 x 4096 at two thirds of the rate of 128 x 200 with B K-minor.
    #[test]
    fn an_h100_product_takes_n_minor_b_rows_of_64_bytes_or_more() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        for (m, n, k) in [(2112, 6144, 4096), (320, 6144, 4096), (192, 6144, 4096), (64, 6144, 4096)] {
            let req = GemmPlanRequest { persistent: true, ..request(m, n, k) };
            let (_, plan, b_swizzle) =
                cheapest_gemm_request_for_layout(req, &h100, (true, 1), GemmReads::NONE, |_, _| Ok(())).unwrap();
            let bytes = b_swizzle.unwrap().bytes();
            assert!(bytes >= 64, "{m}x{n}x{k}: {}x{}x{} lies in {bytes}-byte rows", plan.tile_m, plan.tile_n, plan.tile_k);
        }
    }

    /// A decode's persistent products price K tiles of 64 and 128 alike on an H100, their steps' waits hidden in the price
    /// under their streaming; at 64 a 64-row 4096 x 4096 product ran 1.24 times as long as at 128 with equal in-flight K
    /// depth, each step a slot handed from producer to consumer and back. At a tie the deepest in-flight K depth, then
    /// the fewer K steps, rank first.
    #[test]
    fn a_tie_of_prices_takes_the_deeper_ring_then_the_fewer_k_steps() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let plan = |req: GemmPlanRequest| {
            let (found, plan, _) =
                cheapest_gemm_request_for_layout(req, &h100, (true, 1), GemmReads::NONE, |_, _| Ok(())).unwrap();
            (gemm_plan_rank_key_hooked(&found, &plan, &h100, true, GemmReads::NONE, OperandReadHooks::NONE).unwrap().unwrap(), plan)
        };
        let mut choices = Vec::new();
        for (m, n, k) in [(8, 4096, 4096), (64, 4096, 4096), (64, 6144, 4096), (64, 24576, 4096), (128, 4096, 12288)] {
            let req = GemmPlanRequest { persistent: true, ..request(m, n, k) };
            let (key, found) = plan(req);
            for depth in [64, 128] {
                let (other_price, other) = plan(GemmPlanRequest { requested_tile_k: depth, ..req });
                assert!(key <= other_price, "{m}x{n}x{k}: {key} over {other_price}");
                if found != other && key == other_price {
                    let depth = |p: GemmLaunchPlan| p.stages.saturating_mul(p.tile_k).min(k);
                    assert!((depth(found), found.tile_k) >= (depth(other), other.tile_k));
                }
            }
        }
        // Equal primary prices must exercise the actual ordering even if
        // the trained model separated all the shapes above.
        for (k, stages) in [(64, 4), (64, 8), (128, 4)] {
            let walk = k_walk(false, 0, 4096, 4096 / k, k, stages);
            choices.push((1.0, walk, Some((128, 128, k, 1, 1))));
        }
        choices.sort_by(tile_order);
        assert_eq!(choices[0].2.unwrap().2, 128);
        assert!(choices[1].1 < choices[2].1);
    }

    /// Staged operands carry their raw storage bytes (`GemmReads`), so packed 4-bit codes price at
    /// 1/4 the traffic of bf16 while staging into the product's MMA dtype.
    #[test]
    fn a_staged_operand_moves_through_its_raw_slot_as_it_lies() {
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let req = GemmPlanRequest { persistent: true, ..request(256, 4096, 4096) };
        let packed = GemmReads { a: None, b: Some(RawOperand::Packed { group: 8, words: 1 }) };
        let stored = GemmReads { a: None, b: Some(RawOperand::Elements(MmaDType::Bf16)) };
        let (plan, _) = derive_gemm_plan_for_layout(req, b200, (false, 1), packed).unwrap();
        assert!(plan.uses_tma && !plan.b_uses_tma, "{plan:?}");
        let work = |reads| gemm_work(&req, &plan, &b200, (reads, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap();
        let (codes, values) = (work(packed), work(stored));
        let steps = f64::from(req.m.div_ceil(plan.tile_m) * req.n.div_ceil(plan.tile_n) * req.k.div_ceil(plan.tile_k));
        let rows = steps * f64::from(plan.tile_n * plan.tile_k);
        let (as_codes, as_values) = (rows / 2.0, rows * 2.0);
        assert_eq!(values.l2_bytes - codes.l2_bytes, as_values - as_codes);
        assert_eq!(values.device_bytes - codes.device_bytes, 1.5 * f64::from(req.n * req.k));
        assert_eq!(values.shared_bytes - codes.shared_bytes, 2.0 * (as_values - as_codes));
    }

    #[test]
    fn hopper_proxy_handoff_distinguishes_direct_gathers_and_raw_slots() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            groups: 4,
            persistent: true,
            gather_mode: GemmGatherMode::GatheredRows,
            ..request(512, 256, 1024)
        };
        let plan = derive_gemm_plan(req, facts).unwrap();
        let chain = |req, plan| gemm_chains(&req, &plan, facts.family, GemmReads::NONE, DrainMode::default(), true).unwrap()[0];
        let gathered = chain(req, plan);
        let direct = chain(GemmPlanRequest { gather_mode: GemmGatherMode::None, ..req }, plan);
        assert_eq!(gathered.fence_bytes - direct.fence_bytes, f64::from(plan.tile_m * req.k * 2));
        assert!(gathered.fences > direct.fences);
        assert_eq!(gathered.barriers, direct.barriers);
        let grad = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm, requested_stages: 2, requested_splits: 1,
            requested_tile_k: 64, n: 64, k: 64, ..req
        };
        let plan = derive_gemm_plan(grad, facts).unwrap();
        let paths = gemm_chains(&grad, &plan, facts.family, GemmReads::NONE, DrainMode::default(), true).unwrap();
        assert_eq!(paths.len(), 3);
        assert!(paths[0].barriers > 0.0 && paths[1].barriers == 0.0);
        let mut work = Work { chains: paths, ..Work::default() };
        let hw = target_for_sm(facts.target_sm).unwrap();
        let duration = rime_facts::work::chained(&work, &hw);
        for path in &mut work.chains { path.barriers = 0.0; }
        assert!(rime_facts::work::chained(&work, &hw) < duration);

        // One-stage split TGMM with both a cleared B and copied A path merges `waited` onto every
        // producer chain; `product_price` must apply `reduced_stores` across all product chains.
        let split_grad = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            output_dtype: GemmOutputDType::F32,
            m: 1024,
            n: 128,
            k: 64,
            groups: 4,
            requested_tile_m: 128,
            requested_tile_n: 64,
            requested_tile_k: 128,
            requested_stages: 1,
            requested_splits: 2,
            ..req
        };
        let split_plan = derive_gemm_plan(split_grad, facts).unwrap();
        product_price(
            &split_grad,
            &split_plan,
            &facts,
            false,
            (GemmReads::NONE, Hooks::default()),
            DrainMode::default(),
            |_, _, launches, _| -> Result<f64, ()> {
                let chains = &launches[0].work.chains;
                assert_eq!(chains.len(), 2);
                assert!(chains.iter().all(|c| c.products > 0.0 && c.stores == 0.0 && c.reduced_stores > 0.0));
                Ok(0.0)
            },
        )
        .unwrap()
        .expect("one-stage split TGMM must be priced");
    }

    #[test]
    fn routed_matrices_transfer_codes_and_block_scales_and_expand_at_the_consumer() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for kind in [GemmKernelKind::GroupedGmm, GemmKernelKind::SplitKGemv] {
            let priced = |scale_mode| {
                let req = GemmPlanRequest {
                    kind, scale_mode, groups: 256, requested_splits: u32::from(kind.is_gemv()),
                    persistent: kind.is_grouped(),
                    gather_mode: GemmGatherMode::GatheredRows, ..request(24, 128, 256)
                };
                let plan = derive_gemm_plan(req, facts).unwrap();
                gemm_launch_geometry(&req, &plan, &facts, GemmReads::NONE).unwrap().0
            };
            let nv = priced(GemmScaleMode::WeightOnlyNvFp4);
            let mx = priced(GemmScaleMode::WeightOnlyMxFp8);
            let activations = 24.0 * (256.0 + 128.0) * 2.0;
            let weights = 24.0 * 128.0 * 256.0;
            assert_eq!(nv.device_bytes, activations + weights * (0.5 + 1.0 / 16.0));
            assert_eq!(mx.device_bytes, activations + weights * (1.0 + 1.0 / 32.0));
            assert!(nv.l2_bytes < mx.l2_bytes && nv.operations > 0.0 && mx.conversions > 0.0);
        }
        let vector = GemmPlanRequest {
            kind: GemmKernelKind::SplitKGemv, requested_splits: 1, ..request(1, 72, 200)
        };
        let issued = |k| {
            let req = GemmPlanRequest { k, ..vector };
            let plan = derive_gemm_plan(req, facts).unwrap();
            gemm_launch_geometry(&req, &plan, &facts, GemmReads::NONE).unwrap().0
        };
        let (tail, full) = (issued(200), issued(256));
        assert_eq!(tail.flops, full.flops);
        assert!(tail.device_bytes < full.device_bytes);
    }

    /// Sides the planner would not pick itself, and asked sides its own choice of the others does not fit, are searched.
    #[test]
    fn the_search_takes_every_legal_side() {
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let price = |req, facts| {
            let plan = derive_gemm_plan(req, facts).unwrap();
            gemm_product_seconds(&req, &plan, &facts, false, Hooks::default(), false).unwrap().unwrap()
        };
        let tf32 = GemmPlanRequest {
            dtype: MmaDType::Tf32,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_stages: 1,
            requested_splits: 1,
            ..request(64, 64, 8)
        };
        let shallow = GemmPlanRequest { requested_tile_k: 8, ..tf32 };
        assert!(price(cheapest_gemm_request(tf32, &b200).unwrap(), b200) <= price(shallow, b200));
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let wide =
            GemmPlanRequest { requested_tile_m: 128, requested_tile_n: 256, requested_stages: 5, ..request(4096, 4096, 4096) };
        assert!(derive_gemm_plan(wide, h100).is_err());
        let found = cheapest_gemm_request(wide, &h100).unwrap();
        assert!(price(found, h100).is_finite());
        assert_eq!((found.requested_tile_m, found.requested_tile_n, found.requested_stages), (128, 256, 5));
        // Only a pair of CTAs, each staging half the tile, holds these sides.
        let paired = GemmPlanRequest {
            requested_tile_n: 256,
            requested_tile_k: 384,
            requested_stages: 1,
            ..request(128, 256, 384)
        };
        assert!(derive_gemm_plan(paired, b200).is_err());
        assert!(price(cheapest_gemm_request(paired, &b200).unwrap(), b200).is_finite());
    }

    #[test]
    fn production_dense_gemm_planner_uses_cm02_ranker() {
        use crate::codegen::gemm::{GemmEpilogueScales, Stage4GemmSpec, plan_stage4_gemm_with_facts};
        let make_spec = |sm, req| Stage4GemmSpec {
            target_sm: sm,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (m, n, k) in [(300, 1000, 256), (1024, 1024, 64), (128, 4096, 4096)] {
                let req = request(m, n, k);
                let (_, expected, _) =
                    cheapest_gemm_request_for_layout(req, &facts, (false, 1), GemmReads::NONE, |_, _| Ok(()))
                        .unwrap();
                let planned = plan_stage4_gemm_with_facts(make_spec(sm, req), facts).unwrap();
                let got = planned.launch_plan.unwrap();
                assert_eq!(
                    (got.tile_m, got.tile_n, got.tile_k, got.cluster_ctas),
                    (expected.tile_m, expected.tile_n, expected.tile_k, expected.cluster_ctas),
                    "{sm:?} {m}x{n}x{k}: production planner must match CM02 cheapest tile"
                );
            }
            // Explicit caller tile pin stays honored in production.
            let pinned = GemmPlanRequest { requested_tile_n: 64, ..request(1024, 1024, 256) };
            let planned = plan_stage4_gemm_with_facts(make_spec(sm, pinned), facts).unwrap();
            assert_eq!(planned.launch_plan.unwrap().tile_n, 64);
        }
        // Legal SM80 rectangular mma.sync tiles (256x64x16 and 32x384x16) stay in the search.
        let a100 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        for (m, n, k, tm, tn, tk) in [(256, 64, 256, 256, 64, 16), (32, 384, 256, 32, 384, 16)] {
            let req = request(m, n, k);
            let explicit = GemmPlanRequest {
                requested_tile_m: tm,
                requested_tile_n: tn,
                requested_tile_k: tk,
                ..req
            };
            let explicit_plan = derive_gemm_plan(explicit, a100).unwrap();
            let explicit_key = gemm_plan_rank_key(&explicit, &explicit_plan, &a100, GemmReads::NONE).unwrap().unwrap();
            let best_req = cheapest_gemm_request(req, &a100).unwrap();
            let best_plan = derive_gemm_plan(best_req, a100).unwrap();
            let best_key = gemm_plan_rank_key(&best_req, &best_plan, &a100, GemmReads::NONE).unwrap().unwrap();
            assert!(best_key <= explicit_key, "SM80 {tm}x{tn}x{tk} missed: {best_key} > {explicit_key}");
        }
        // Rejecting a fully pinned request propagates the admit error rather than returning Ok.
        let pinned_all = GemmPlanRequest {
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 64,
            ..request(256, 256, 256)
        };
        let err = cheapest_gemm_request_for_layout(
            pinned_all,
            &a100,
            (false, 1),
            GemmReads::NONE,
            |_, _| Err(GemmPlanError::ProgramUnfit),
        )
        .unwrap_err();
        assert_eq!(err, GemmPlanError::ProgramUnfit);
        // Gated packed epilogue writes N/2 output columns, not N.
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let plain_req = request(256, 512, 256);
        let gated_req = GemmPlanRequest { epilogue: GemmEpilogue::SwigluPacked, ..plain_req };
        let plain_plan = derive_gemm_plan(plain_req, b200).unwrap();
        let gated_plan = derive_gemm_plan(gated_req, b200).unwrap();
        let plain_work = gemm_work(&plain_req, &plain_plan, &b200, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap();
        let gated_work = gemm_work(&gated_req, &gated_plan, &b200, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap();
        let half_out_bytes = 256.0 * 256.0 * 2.0;
        assert!(
            ((plain_work.device_bytes - gated_work.device_bytes) - half_out_bytes).abs() < 1e-6,
            "gated packed output should write N/2 columns: plain={} gated={}",
            plain_work.device_bytes,
            gated_work.device_bytes
        );
        // Unscaled mma.sync with narrow packed 4-bit B reaches deep K tiles (32x128x640 on SM80).
        let packed_reads = GemmReads {
            a: None,
            b: Some(RawOperand::Packed { group: 32, words: 4 }),
        };
        let deep_base = request(32, 128, 640);
        let (found_req, found_plan, _) = cheapest_gemm_request_for_layout(
            deep_base,
            &a100,
            (false, 1),
            packed_reads,
            |plan, _| {
                if (plan.tile_m, plan.tile_n, plan.tile_k) == (32, 128, 640) {
                    Ok(())
                } else {
                    Err(GemmPlanError::ProgramUnfit)
                }
            },
        )
        .unwrap();
        assert_eq!((found_plan.tile_m, found_plan.tile_n, found_plan.tile_k), (32, 128, 640));
        let deep_key = gemm_plan_rank_key(&found_req, &found_plan, &a100, packed_reads).unwrap().unwrap();
        let (best_packed_req, best_packed_plan, _) = cheapest_gemm_request_for_layout(
            deep_base,
            &a100,
            (false, 1),
            packed_reads,
            |_, _| Ok(()),
        )
        .unwrap();
        let best_packed_key =
            gemm_plan_rank_key(&best_packed_req, &best_packed_plan, &a100, packed_reads).unwrap().unwrap();
        assert!(
            best_packed_key <= deep_key,
            "packed 4-bit B 32x128x640 missed by search: {best_packed_key} > {deep_key}"
        );
        // TMA outer box > 256 is rejected for both explicit and automatic plans (SM120 NK & SM100 KN).
        let sm120 = NvidiaTargetFacts::for_sm(TargetSm::Sm120a).unwrap();
        let bad_sm120_nk = GemmPlanRequest {
            requested_tile_m: 32,
            requested_tile_n: 384,
            requested_tile_k: 64,
            ..request(32, 384, 64)
        };
        assert!(derive_gemm_plan_for_layout(bad_sm120_nk, sm120, (false, 1), GemmReads::NONE).is_err());
        let planned_sm120 = plan_stage4_gemm_with_facts(
            make_spec(TargetSm::Sm120a, request(32, 384, 64)),
            sm120,
        )
        .unwrap();
        for tma in &planned_sm120.formal_abi.tma_expectations {
            assert!(
                tma.box_dim.iter().all(|&d| (1..=256).contains(&d)),
                "SM120 TMA box out of range: {:?}",
                tma.box_dim
            );
        }
        let bad_sm100_kn = GemmPlanRequest {
            requested_tile_m: 128,
            requested_tile_n: 32,
            requested_tile_k: 320,
            ..request(128, 32, 320)
        };
        assert!(derive_gemm_plan_for_layout(bad_sm100_kn, b200, (true, 1), GemmReads::NONE).is_err());
        let planned_sm100_kn = plan_stage4_gemm_with_facts(
            Stage4GemmSpec {
                b_kn: true,
                ..make_spec(TargetSm::Sm100a, request(128, 32, 320))
            },
            b200,
        )
        .unwrap();
        for tma in &planned_sm100_kn.formal_abi.tma_expectations {
            assert!(
                tma.box_dim.iter().all(|&d| (1..=256).contains(&d)),
                "SM100 KN TMA box out of range: {:?}",
                tma.box_dim
            );
        }
    }

    fn prefill(seq: u32, head_dim: u32, mask: AttentionMask) -> AttentionPlanRequest {
        crate::codegen::attention::tests::decode_plan_req(
            AttentionScheduleKind::PrefillForward,
            1,
            seq,
            seq,
            16,
            16,
            head_dim,
            0,
            mask,
            0,
        )
    }

    #[test]
    fn no_legal_attention_tile_is_cheaper_than_the_cheapest() {
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let rank = |req| {
                let plan = derive_attention_plan(req, facts).ok()?;
                attention_plan_rank_key(&req, &plan, &facts).unwrap()
            };
            for (seq, head_dim, mask) in [(4096, 128, AttentionMask::Causal), (1000, 64, AttentionMask::Full)] {
                let req = prefill(seq, head_dim, mask);
                let least = rank(cheapest_attention_request(req, &facts).unwrap()).unwrap();
                for requested_block_q in [0, 64, 128, 256] {
                    for requested_block_kv in [0, 32, 64, 128, 256] {
                        let tile = AttentionPlanRequest { requested_block_q, requested_block_kv, ..req };
                        assert!(rank(tile).is_none_or(|other| other >= least), "{sm:?} {tile:?}");
                    }
                }
                // What is asked for stays.
                let asked = AttentionPlanRequest { requested_block_kv: 32, ..req };
                assert_eq!(cheapest_attention_request(asked, &facts).unwrap().requested_block_kv, 32);
                // fp32 operands are priced on the family their TF32 products run on, Hopper's and Blackwell's too.
                let fp32 = AttentionPlanRequest { dtype: MmaDType::Tf32, ..req };
                assert!(rank(cheapest_attention_request(fp32, &facts).unwrap()).is_some(), "{sm:?} tf32");
            }
        }
    }

    /// Lean's `forwardMacs`: each of `parts` CTAs multiplies every tile's `bq × bkv` scores over `dcols` columns and
    /// `P · V` over `pvk` keys and its part's `vpart` columns.
    #[allow(clippy::too_many_arguments)]
    fn forward_macs(heads: u64, sq: u64, skv: u64, bq: u64, bkv: u64, pvk: u64, dcols: u64, vpart: u64, parts: u64) -> u64 {
        heads * (sq.div_ceil(bq) * skv.div_ceil(bkv)) * (parts * (bq * (bkv * dcols + pvk * vpart)))
    }

    /// Absorbed MLA, keys 576 wide whose leading 400 columns are the values: each of the two parts of 208 columns
    /// multiplies the whole scores again (Lean `forwardMacs`, which `plan_forward_macs` bounds), and the call reads the
    /// values with the keys, once.
    #[test]
    fn value_parts_multiply_the_scores_again_and_values_in_keys_come_once() {
        let req = AttentionPlanRequest {
            num_q_heads: 16,
            num_kv_heads: 1,
            head_dim: 576,
            value_dim: 400,
            values_in_key: true,
            ..prefill(1024, 576, AttentionMask::Full)
        };
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let plan = derive_attention_plan(req, facts).unwrap_or_else(|e| panic!("{sm:?}: {e:?}"));
            let work = attention_work(&req, &plan).unwrap();
            let blackwell = plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem;
            let pv_k = prefill_pv_k(blackwell, false, req.dtype, plan.block_kv).unwrap();
            let (bq, bkv) = (u64::from(plan.block_q), u64::from(plan.block_kv));
            let macs = forward_macs(16, 1024, 1024, bq, bkv, pv_k.into(), 576, 208, 2);
            assert_eq!(work.flops, 2.0 * macs as f64, "{sm:?}");
            let apart = attention_work(&AttentionPlanRequest { values_in_key: false, ..req }, &plan).unwrap();
            assert_eq!(apart.device_bytes - work.device_bytes, 1024.0 * 400.0 * 2.0, "{sm:?}");
        }
    }

    /// Absorbed MLA, values the keys' leading 512 columns: on Hopper one CTA scores each tile once for both parts of 256,
    /// so the call multiplies the scores once and `P · V` over every part; elsewhere each part's CTA scores them again.
    #[test]
    fn a_hopper_cta_of_every_value_part_scores_once() {
        let req = AttentionPlanRequest {
            num_q_heads: 16,
            num_kv_heads: 1,
            head_dim: 576,
            value_dim: 512,
            values_in_key: true,
            ..prefill(1024, 576, AttentionMask::Full)
        };
        for (sm, scored) in [(TargetSm::Sm90a, 1), (TargetSm::Sm103a, 2)] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let plan = derive_attention_plan(req, facts).unwrap_or_else(|e| panic!("{sm:?}: {e:?}"));
            let work = attention_work(&req, &plan).unwrap();
            let blackwell = plan.family == NvidiaIsaFamily::BlackwellTcgen05Tmem;
            let pv_k = u64::from(prefill_pv_k(blackwell, false, req.dtype, plan.block_kv).unwrap());
            let (bq, bkv) = (u64::from(plan.block_q), u64::from(plan.block_kv));
            let tiles = 1024u64.div_ceil(bq) * 1024u64.div_ceil(bkv);
            let macs = 16 * tiles * bq * (scored * bkv * 576 + 2 * pv_k * 256);
            assert_eq!(work.flops, 2.0 * macs as f64, "{sm:?}");
        }
    }

    /// Heads of 256 on Hopper: `128x128` would spill and is excluded, whereas `128x64 st=2` (2-WG ping-pong +
    /// `values_ring`) holds its output in registers at 0 B spill and wins on saturated GPU shapes; `derive_attention_plan`
    /// keeps 64 rows as its safe unranked default, while heads of 128 take 128 rows directly.
    #[test]
    fn a_hopper_tile_holds_its_output_in_its_registers() {
        use crate::codegen::attention::plan::hopper_rows_hold_values;
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let wide = AttentionPlanRequest { num_q_heads: 8, num_kv_heads: 8, ..prefill(4096, 256, AttentionMask::Causal) };
        let (_, plan) = cheapest_attention_request_with_admit(wide, (1, 1), &h100, |_| Ok(())).unwrap();
        assert!(
            hopper_rows_hold_values(plan.block_q, plan.block_kv, 256),
            "ranked Hopper D=256 tile must hold values without spilling, got {plan:?}"
        );
        assert!(
            plan.block_q == 128 && plan.block_kv <= 64 && plan.stages >= 2,
            "saturated Hopper D=256 fwd must pick 2-WG ping-pong 128x{{32,64}} st>=2, got {plan:?}"
        );
        // At 128 CTAs (`2x1024 Hq=8`), `128x64 st=2` (`values_ring`) wins outright over `128x32 st=3` and `64x64 st=3`.
        let qwen = AttentionPlanRequest { batch: 2, num_q_heads: 8, num_kv_heads: 2, ..prefill(1024, 256, AttentionMask::Causal) };
        let (_, qwen_plan) = cheapest_attention_request_with_admit(qwen, (1, 1), &h100, |_| Ok(())).unwrap();
        assert_eq!((qwen_plan.block_q, qwen_plan.block_kv, qwen_plan.stages), (128, 64, 2));
        // Pinning only `block_kv=128` while leaving `block_q` automatic must still exclude spilling `128x128` -> `64x128`.
        let pin_kv128 = AttentionPlanRequest { requested_block_kv: 128, ..wide };
        let (_, pin_plan) = cheapest_attention_request_with_admit(pin_kv128, (1, 1), &h100, |_| Ok(())).unwrap();
        assert_eq!((pin_plan.block_q, pin_plan.block_kv), (64, 128));
        assert_eq!(derive_attention_plan(wide, h100).unwrap().block_q, 64);
        let narrow = AttentionPlanRequest { num_q_heads: 8, num_kv_heads: 8, ..prefill(4096, 128, AttentionMask::Causal) };
        assert_eq!(derive_attention_plan(narrow, h100).unwrap().block_q, 128);
    }

    #[test]
    fn gqa_splits_improves_small_batch_causal_bwd_and_stays_off_when_saturated() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let make = |batch: u32, seq: u32, hq: u32, hkv: u32| AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            batch,
            seq_q: seq,
            seq_kv: seq,
            num_q_heads: hq,
            num_kv_heads: hkv,
            head_dim: 256,
            value_dim: 256,
            mask: AttentionMask::Causal,
            ..prefill(seq, 256, AttentionMask::Causal)
        };
        let small = make(2, 1024, 8, 2);
        let plan_s = derive_attention_plan(small, h100).unwrap();
        let t_s1 = attention_plan_seconds_with_surface(&small, &plan_s, (1, 1), AttentionCostSurface::default(), &h100)
            .unwrap()
            .unwrap();
        let t_s4 = attention_plan_seconds_with_surface(
            &small,
            &plan_s,
            (1, 1),
            AttentionCostSurface { gqa_splits: 4, ..AttentionCostSurface::default() },
            &h100,
        )
        .unwrap()
        .unwrap();
        assert!(t_s4 < t_s1, "small-batch 2x1024 GQA=4 must prefer gqa_splits=4 ({t_s4:.3e}s vs {t_s1:.3e}s)");

        let big = make(33, 4096, 32, 8);
        let plan_b = derive_attention_plan(big, h100).unwrap();
        let t_b1 = attention_plan_seconds_with_surface(&big, &plan_b, (1, 1), AttentionCostSurface::default(), &h100)
            .unwrap()
            .unwrap();
        let t_b4 = attention_plan_seconds_with_surface(
            &big,
            &plan_b,
            (1, 1),
            AttentionCostSurface { gqa_splits: 4, ..AttentionCostSurface::default() },
            &h100,
        )
        .unwrap()
        .unwrap();
        assert!(t_b1 < t_b4, "saturated 33x4096 GQA=4 must keep gqa_splits=1 ({t_b1:.3e}s vs {t_b4:.3e}s)");

        // Controlled Blackwell `red.global.add.v4.f32` issue-delta witness: `gqa_splits = 2` vs `1` keeps
        // identical tile math (`scores`, `operations`, `conversions`, `exponentials`) while adding exactly
        // `dk_dv_l2 / 16.0` lane-issued instructions (`32 lanes * dk_dv_l2 / 512 B`) to `work.issued()`.
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let bw_req = make(2, 1024, 8, 2);
        let bw_plan = derive_attention_plan(bw_req, b200).unwrap();
        let (w_bw1, _) = backward_attention_work_with_grid(&bw_req, &bw_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        let (w_bw2, _) = backward_attention_work_with_grid(
            &bw_req,
            &bw_plan,
            (1, 1),
            AttentionCostSurface { gqa_splits: 2, ..AttentionCostSurface::default() },
        )
        .unwrap();
        // `dK` + `dV` FP32 atomic bytes per split = `seq_kv * (head_dim + value_dim) * 4 * (batch * hkv)`, times `splits = 2`.
        let expected_dk_dv_l2 = 2.0 * 1024.0 * (256.0 + 256.0) * 4.0 * 4.0;
        let expected_issue_delta = expected_dk_dv_l2 / 16.0;
        assert!(
            ((w_bw2.issued() - w_bw1.issued()) - expected_issue_delta).abs() < 1.0,
            "Blackwell gqa_splits=2 must charge red.global.add.v4.f32 in lane-issued units: delta={} expected={}",
            w_bw2.issued() - w_bw1.issued(),
            expected_issue_delta,
        );
        assert!(
            w_bw1.quad_reductions > 0.0
                && ((w_bw2.quad_reductions - w_bw1.quad_reductions) - expected_dk_dv_l2 / 512.0).abs() < 1.0,
            "Blackwell quad_reductions must charge both dQ (base={}) and dKV delta ({} vs expected {})",
            w_bw1.quad_reductions,
            w_bw2.quad_reductions - w_bw1.quad_reductions,
            expected_dk_dv_l2 / 512.0,
        );
    }

    #[test]
    fn cheapest_attention_with_admit_scales_grid_z_and_honors_admit() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let flat = AttentionPlanRequest {
            batch: 2,
            num_q_heads: 32,
            num_kv_heads: 8,
            ..prefill(1024, 128, AttentionMask::Causal)
        };
        let bshd = AttentionPlanRequest {
            batch: 2,
            num_q_heads: 1,
            num_kv_heads: 1,
            ..flat
        };
        let (_, p_flat) = cheapest_attention_request_with_admit(flat, (1, 1), &b300, |_| Ok(())).unwrap();
        let (_, p_bshd) = cheapest_attention_request_with_admit(bshd, (32, 8), &b300, |_| Ok(())).unwrap();
        assert_eq!(
            (p_bshd.block_q, p_bshd.block_kv, p_bshd.stages),
            (p_flat.block_q, p_flat.block_kv, p_flat.stages),
            "grid_z=(32,8) must rank identically to flattened batch=2,q=32,kv=8"
        );
        // Rejecting the top-ranked tile falls back to the next legal admitted tile.
        let (_, p_alt) = cheapest_attention_request_with_admit(flat, (1, 1), &b300, |p| {
            if (p.block_q, p.block_kv, p.stages) == (p_flat.block_q, p_flat.block_kv, p_flat.stages) {
                Err(EmitError::Plan(AttentionPlanError::TileUnsupportedOnFamily))
            } else {
                Ok(())
            }
        })
        .unwrap();
        assert_ne!((p_alt.block_q, p_alt.block_kv, p_alt.stages), (p_flat.block_q, p_flat.block_kv, p_flat.stages));
        // Fatal EmitError::Internal from admit propagates immediately without trying other tiles.
        let fatal = cheapest_attention_request_with_admit(flat, (1, 1), &b300, |_| {
            Err(EmitError::Internal("synthetic fatal defect".into()))
        })
        .unwrap_err();
        assert!(matches!(fatal, EmitError::Internal(_)));
        // Rejecting a fully pinned request propagates the admit error rather than returning Ok.
        let pinned = AttentionPlanRequest {
            requested_block_q: p_flat.block_q,
            requested_block_kv: p_flat.block_kv,
            requested_stages: p_flat.stages,
            ..flat
        };
        let err = cheapest_attention_request_with_admit(pinned, (1, 1), &b300, |_| {
            Err(EmitError::Plan(AttentionPlanError::TmemBudgetExceeded))
        })
        .unwrap_err();
        assert!(matches!(err, EmitError::Plan(AttentionPlanError::TmemBudgetExceeded)));
        // Window=1 caps stages to 1 (`most_tiles() == 1`) for both pinned and auto plans, matching
        // `plan_attention_with_facts`'s SMEM (`25,600 B`, not 3-stage `58,368 B`).
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let win1_pinned = AttentionPlanRequest {
            requested_block_q: 64,
            requested_block_kv: 64,
            requested_stages: 3,
            ..prefill(256, 64, AttentionMask::SlidingWindow { window_size: 1 })
        };
        let (_, p_win1) = cheapest_attention_request_with_admit(win1_pinned, (1, 1), &b200, |_| Ok(())).unwrap();
        assert_eq!(p_win1.stages, 1);
        assert_eq!(p_win1.smem_bytes, 25_600);
        let win1_auto = prefill(256, 64, AttentionMask::SlidingWindow { window_size: 1 });
        let (_, p_win1_auto) = cheapest_attention_request_with_admit(win1_auto, (1, 1), &b200, |_| Ok(())).unwrap();
        let win1_cap = max_walked_tiles_for_mask(
            true,
            win1_auto.mask,
            p_win1_auto.block_q,
            p_win1_auto.block_kv,
            p_win1_auto.gqa_ratio,
        );
        assert!(
            p_win1_auto.stages <= win1_cap,
            "auto stages {} exceeded most_tiles {}",
            p_win1_auto.stages,
            win1_cap
        );
        // `values_in_key` normalizes swizzle to fit value part (Dq=128, Dv=16 BF16: B128 -> B32).
        let vik = AttentionPlanRequest {
            value_dim: 16,
            values_in_key: true,
            ..prefill(256, 128, AttentionMask::Causal)
        };
        let (_, p_vik) = cheapest_attention_request_with_admit(vik, (1, 1), &b200, |_| Ok(())).unwrap();
        assert_eq!(p_vik.swizzle, SwizzleMode::B32);
    }

    #[test]
    fn padding_and_repeated_staging_cost_time() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let req = request(64, 64, 4096);
        let plan = derive_gemm_plan(req, facts).unwrap();
        let padded_n = GemmLaunchPlan { tile_n: 2 * plan.tile_n, ..plan };
        let padded_m = GemmLaunchPlan { tile_m: 2 * plan.tile_m, ..plan };
        let (exact, wide_n, wide_m) = (
            gemm_work(&req, &plan, &facts, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap(),
            gemm_work(&req, &padded_n, &facts, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap(),
            gemm_work(&req, &padded_m, &facts, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap(),
        );
        assert!(wide_n.flops > exact.flops);
        assert!(wide_n.shared_bytes > exact.shared_bytes);
        // Hopper's A-box rule stages only `req.m` rows when `req.m < tile_m`, while tensor flops still pay tile_m.
        assert!(wide_m.flops > exact.flops);
        assert_eq!(wide_m.shared_bytes, exact.shared_bytes);
        // The operands and result cross device memory once whatever the tile.
        assert_eq!(wide_n.device_bytes, exact.device_bytes);
        assert_eq!(wide_m.device_bytes, exact.device_bytes);
    }

    fn rms_norm_spec(sm: TargetSm, cols: u32) -> RowNormSpec {
        RowNormSpec {
            target_sm: sm,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: crate::codegen::rows::plan::GateForm::None,
            gate_activation: crate::codegen::rows::plan::GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: cols,
        }
    }

    fn swiglu_spec(sm: TargetSm, cols: u32, backward: bool) -> SwigluSpec {
        SwigluSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::Bf16,
            layout: crate::codegen::rows::plan::SwigluLayout::Apart,
            backward,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: cols,
        }
    }

    fn block_quantize_spec(sm: TargetSm, threads_per_block: u32) -> BlockQuantizeSpec {
        BlockQuantizeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            format: BlockQuantFormat::MxFp8,
            transpose: false,
            tiled_scales: false,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: false,
            has_live: false,
            rounded_to: None,
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block,
        }
    }

    #[test]
    fn every_rows_family_quotes_above_physics_and_picks_cheapest_threads() {
        for sm in [
            TargetSm::Sm80,
            TargetSm::Sm86,
            TargetSm::Sm89,
            TargetSm::Sm90a,
            TargetSm::Sm100a,
            TargetSm::Sm103a,
            TargetSm::Sm120a,
        ] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let mut cases = vec![
                (
                    RowPriceSpec::RowNorm {
                        spec: rms_norm_spec(sm, 4096),
                        backward: false,
                        fixed_ctas: None,
                        opts: RowNormPriceOpts::default(),
                    },
                    2048,
                    4096,
                ),
                (
                    RowPriceSpec::RowNorm {
                        spec: rms_norm_spec(sm, 4096),
                        backward: true,
                        fixed_ctas: None,
                        opts: RowNormPriceOpts::default(),
                    },
                    2048,
                    4096,
                ),
                (RowPriceSpec::Swiglu(swiglu_spec(sm, 8192, false)), 2048, 8192),
                (RowPriceSpec::Swiglu(swiglu_spec(sm, 8192, true)), 2048, 8192),
                (
                    RowPriceSpec::Sinkhorn(SinkhornSpec {
                        target_sm: sm,
                        io_dtype: ReductionIoDType::F32,
                        dim: 4,
                        iters: 20,
                        backward: true,
                        accurate: false,
                        uses_pdl: false,
                        threads_per_block: 0,
                    }),
                    4096,
                    16,
                ),
                (
                    RowPriceSpec::MhcCollapsedNorm(
                        MhcCollapsedNormSpec {
                            target_sm: sm,
                            io_dtype: ReductionIoDType::Bf16,
                            streams: 4,
                            has_weight: true,
                            weight_offset: false,
                            after_cast: false,
                            backward: false,
                            has_read_cotangent: false,
                            accurate: false,
                            uses_pdl: false,
                            threads_per_block: 0,
                            row_width_hint: 4096,
                        },
                        MhcCollapsedOptions::default(),
                    ),
                    1024,
                    4096,
                ),
                (
                    RowPriceSpec::MhcStreamMix(
                        MhcStreamMixSpec {
                            target_sm: sm,
                            io_dtype: ReductionIoDType::Bf16,
                            branch_dtype: ReductionIoDType::Bf16,
                            kind: StreamMixKind::MhcResidualMix,
                            streams: 4,
                            backward: false,
                            uses_pdl: false,
                            threads_per_block: 0,
                            row_width_hint: 4096,
                        },
                        MhcStreamMixOptions::default(),
                    ),
                    1024,
                    4096,
                ),
                (
                    RowPriceSpec::MixedSources(
                        MixedSourcesSpec {
                            target_sm: sm,
                            io_dtype: ReductionIoDType::Bf16,
                            kind: crate::codegen::rows::plan::MixedSourcesKind::Mixture,
                            sources: 4,
                            scaled: true,
                            has_known: false,
                            has_valid: false,
                            shifted: false,
                            accurate: false,
                            uses_pdl: false,
                            threads_per_block: 0,
                            row_width_hint: 4096,
                        },
                        MixedSourcesOptions::default(),
                    ),
                    1024,
                    4096,
                ),
                (
                    RowPriceSpec::GatedRead(
                        GatedReadSpec {
                            target_sm: sm,
                            io_dtype: ReductionIoDType::Bf16,
                            up_dtype: ReductionIoDType::Bf16,
                            out_dtype: ReductionIoDType::Bf16,
                            ways: 4,
                            run_cols: 16,
                            backward: true,
                            has_other: true,
                            accurate: false,
                            uses_pdl: false,
                            threads_per_block: 0,
                            row_width_hint: 2048,
                        },
                        GatedReadPriceOpts::default(),
                    ),
                    1024,
                    2048,
                ),
                (
                    RowPriceSpec::Router(
                        RouterSpec {
                            target_sm: sm,
                            top_k: 8,
                            renormalize: true,
                            emit_counts: true,
                            accurate: false,
                            uses_pdl: false,
                            threads_per_block: 0,
                        },
                        RouterOptions::default(),
                    ),
                    2048,
                    256,
                ),
                (
                    RowPriceSpec::GatherRow(GatherRowSpec {
                        target_sm: sm,
                        io_dtype: ReductionIoDType::Bf16,
                        out_dtype: ReductionIoDType::Bf16,
                        kind: GatherRowKind::GatherSum,
                        routes: 8,
                        has_weights: true,
                        has_initial: false,
                        uses_pdl: false,
                        threads_per_block: 0,
                        row_width_hint: 4096,
                    }),
                    1024,
                    4096,
                ),
                (
                    RowPriceSpec::RowChain(RowChainSpec {
                        target_sm: sm,
                        io_dtype: ReductionIoDType::Bf16,
                        out_dtype: ReductionIoDType::Bf16,
                        reduce: RowChainReduce::RmsNorm { has_weight: true, weight_offset: false },
                        num_sides: 1,
                        num_aux_outs: 0,
                        eps_bits: 1e-6f32.to_bits(),
                        accurate: false,
                        uses_pdl: false,
                        threads_per_block: 0,
                        row_width_hint: 4096,
                    }),
                    1024,
                    4096,
                ),
                (
                    RowPriceSpec::TopKMask(TopKMaskSpec {
                        target_sm: sm,
                        io_dtype: ReductionIoDType::Bf16,
                        top_k: 32,
                        emit_indices: false,
                        emit_values: false,
                        has_keep: false,
                        mask_output: false,
                        uses_pdl: false,
                        threads_per_block: 0,
                    }),
                    512,
                    4096,
                ),
                (
                    RowPriceSpec::ChunkedPrefixScan(ChunkedPrefixScanSpec {
                        target_sm: sm,
                        op: crate::codegen::rows::plan::PrefixScanOp::Affine,
                        exclusive: false,
                        reverse: false,
                        emit_chunk_totals: true,
                        has_carry_in: false,
                        uses_pdl: false,
                        threads_per_block: 0,
                    }),
                    64,
                    8192,
                ),
            ];
            if facts.supports_fp8 {
                cases.push((
                    RowPriceSpec::BlockQuantize {
                        spec: block_quantize_spec(sm, 0),
                        input_parts: 1,
                        decoded_dtype: None,
                        kept_dtype: None,
                        scale_group_blocks: 1,
                        prologue: BlockQuantizePriceOpts::default(),
                    },
                    1024,
                    4096,
                ));
            }
            for (spec, rows, cols) in cases {
                let best = cheapest_row_spec(spec, rows, cols, &facts).unwrap();
                assert!(best.requested_threads() > 0 && best.requested_threads().is_multiple_of(32));
                let least = row_plan_rank_key(best, rows, cols, &facts).unwrap();
                assert!(least.is_finite() && least > 0.0, "{sm:?} {spec:?}: {least}");
                if matches!(spec, RowPriceSpec::ChunkedPrefixScan(_)) {
                    assert_eq!(best.requested_threads(), 256, "ChunkedPrefixScan must preserve default 256-thread chunk size");
                } else {
                    for warps in row_candidate_warps(spec, rows, cols, &facts) {
                        let cand = spec.with_threads(warps * 32);
                        if let Ok(other) = row_plan_rank_key(cand, rows, cols, &facts) {
                            assert!(other >= least, "{sm:?} {cand:?}: {other} < {least}");
                        }
                    }
                }
                // A pinned thread count stays.
                let pinned = spec.with_threads(64);
                if row_plan_rank_key(pinned, rows, cols, &facts).is_ok() {
                    assert_eq!(cheapest_row_spec(pinned, rows, cols, &facts).unwrap().requested_threads(), 64);
                }
            }
        }
    }

    #[test]
    fn rows_cost_features_match_emitted_geometry_and_prefix_scan_preserves_chunks() {
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        // 1. MhcStreamMix S=128 uses plan.stage_smem_bytes (66,048 B), not 0 SMEM.
        let mix_spec = MhcStreamMixSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::Bf16,
            kind: StreamMixKind::MhcResidualMix,
            streams: 128,
            backward: false,
            uses_pdl: false,
            threads_per_block: 128,
            row_width_hint: 64,
        };
        let mix_plan =
            plan_mhc_stream_mix_launch(mix_spec, MhcStreamMixOptions::default(), sm103)
                .unwrap()
                .plan;
        let (_, _, _, mix_smem, _) = row_launch_work(
            RowPriceSpec::MhcStreamMix(mix_spec, MhcStreamMixOptions::default()),
            64,
            64,
            &sm103,
        )
        .unwrap();
        assert_eq!(mix_smem, mix_plan.stage_smem_bytes);
        assert_eq!(mix_smem, 66_048);

        // 1b. MhcStreamMix `S > 4` `emit_param_grads=true`: single-read tiled SMEM path uses 0
        //     warp shuffles, prices exact single-read device_bytes, and matches Sm89 S=64/S=80
        //     full-layout occupancy.
        let pg_opts = MhcStreamMixOptions {
            emit_squares: false,
            transpose_mix: true,
            emit_param_grads: true,
        };
        let mix_s6_pg = MhcStreamMixSpec {
            streams: 6,
            backward: true,
            row_width_hint: 4096,
            ..mix_spec
        };
        let (s6_work, _, s6_t, s6_smem, s6_regs) =
            row_launch_work(RowPriceSpec::MhcStreamMix(mix_s6_pg, pg_opts), 64, 4096, &sm103)
                .unwrap();
        assert_eq!(s6_work.shuffles, 0.0);
        assert_eq!(s6_work.whole_reductions, 0.0);
        let s6_launch = plan_mhc_stream_mix_launch(mix_s6_pg, pg_opts, sm103).unwrap();
        assert_eq!((s6_t, s6_smem, s6_regs), (s6_launch.plan.threads_per_block, s6_launch.plan.total_smem_bytes, s6_launch.live_regs));
        assert_eq!(s6_launch.mix_stride, 7);
        assert_eq!(s6_launch.live_regs, 72);
        assert!(s6_launch.k_tile >= 32);
        assert_eq!(s6_launch.k_stride, s6_launch.k_tile | 1);
        let s32_256 = MhcStreamMixSpec { streams: 32, threads_per_block: 256, ..mix_s6_pg };
        let s32_launch = plan_mhc_stream_mix_launch(s32_256, pg_opts, sm103).unwrap();
        assert_eq!(s32_launch.mix_stride, 33);
        assert_eq!(s32_launch.live_regs, 72);
        assert_eq!(rows_resident(&sm103, 256, s32_launch.plan.total_smem_bytes, 72).unwrap(), 3);
        let blend_s6_pg = MhcStreamMixSpec { kind: StreamMixKind::MemoryBlend, ..mix_s6_pg };
        let (blend_s6_work, ..) =
            row_launch_work(RowPriceSpec::MhcStreamMix(blend_s6_pg, pg_opts), 64, 4096, &sm103)
                .unwrap();
        assert_eq!(blend_s6_work.operations, (64.0 * 4096.0) * 318.0);
        assert!(blend_s6_work.shared_bytes > s6_work.shared_bytes);
        let sm89 = NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap();
        let mix_s80_sm89 = MhcStreamMixSpec {
            target_sm: TargetSm::Sm89,
            streams: 80,
            backward: true,
            threads_per_block: 0,
            ..mix_spec
        };
        let (_, _, s80_t, s80_smem, s80_regs) =
            row_launch_work(RowPriceSpec::MhcStreamMix(mix_s80_sm89, pg_opts), 16, 512, &sm89)
                .unwrap();
        let s80_launch = plan_mhc_stream_mix_launch(mix_s80_sm89, pg_opts, sm89).unwrap();
        assert_eq!(s80_launch.plan.min_cta_per_sm, 1);
        assert_eq!(rows_resident(&sm89, s80_t, s80_smem, s80_regs).unwrap(), 1);

        // 2. MixedSources anchored+shifted accounts for query, state, bias, and 2 reductions per source.
        let ms_plain = MixedSourcesSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            kind: crate::codegen::rows::plan::MixedSourcesKind::Mixture,
            sources: 4,
            scaled: false,
            has_known: false,
            has_valid: false,
            shifted: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 128,
            row_width_hint: 256,
        };
        let ms_anch = MixedSourcesSpec {
            kind: crate::codegen::rows::plan::MixedSourcesKind::Anchored,
            shifted: true,
            ..ms_plain
        };
        let (w_plain, ..) = row_launch_work(
            RowPriceSpec::MixedSources(ms_plain, MixedSourcesOptions::default()),
            16,
            256,
            &sm103,
        )
        .unwrap();
        let (w_anch, ..) = row_launch_work(
            RowPriceSpec::MixedSources(ms_anch, MixedSourcesOptions::default()),
            16,
            256,
            &sm103,
        )
        .unwrap();
        let (w_bwd, ..) = row_launch_work(
            RowPriceSpec::MixedSources(
                ms_anch,
                MixedSourcesOptions {
                    backward: true,
                    last_partial: true,
                    emit_stream: true,
                    ..Default::default()
                },
            ),
            16,
            256,
            &sm103,
        )
        .unwrap();
        let (w_tbl_fwd, ..) = row_launch_work(
            RowPriceSpec::MixedSources(
                ms_anch,
                MixedSourcesOptions { table_rows: 8, ..Default::default() },
            ),
            1024,
            2560,
            &sm103,
        )
        .unwrap();
        let (w_mat_fwd, ..) = row_launch_work(
            RowPriceSpec::MixedSources(ms_anch, MixedSourcesOptions::default()),
            1024,
            2560,
            &sm103,
        )
        .unwrap();
        assert!(
            w_tbl_fwd.device_bytes < w_mat_fwd.device_bytes,
            "table-folded mixed_sources must cut device traffic vs materialized tables"
        );
        let bq_g4 = cheapest_row_spec(
            RowPriceSpec::BlockQuantize {
                spec: block_quantize_spec(TargetSm::Sm103a, 0),
                input_parts: 1,
                decoded_dtype: None,
                kept_dtype: None,
                scale_group_blocks: 4,
                prologue: BlockQuantizePriceOpts::default(),
            },
            1024,
            2048,
            &sm103,
        )
        .unwrap();
        assert!(bq_g4.requested_threads() >= 128 && bq_g4.requested_threads().is_multiple_of(128));
        let bq_tr_spec = BlockQuantizeSpec {
            format: BlockQuantFormat::NvFp4,
            transpose: true,
            ..block_quantize_spec(TargetSm::Sm103a, 0)
        };
        let bq_tr_narrow = RowPriceSpec::BlockQuantize {
            spec: bq_tr_spec,
            input_parts: 1,
            decoded_dtype: None,
            kept_dtype: None,
            scale_group_blocks: 1,
            prologue: BlockQuantizePriceOpts::default(),
        };
        let chosen_tr = cheapest_row_spec(bq_tr_narrow, 64, 16, &sm103).unwrap();
        assert!(chosen_tr.requested_threads() >= 64, "tiled transpose must not fall back to 32t");
        let (tr_w, tr_progs, _, tr_smem, _) = row_launch_work(chosen_tr, 64, 16, &sm103).unwrap();
        assert_eq!(tr_progs, 2, "64x16 tiled transpose launches 2x1 [32x32] CTAs");
        assert_eq!(tr_smem, BLOCK_QUANT_DUAL_SMEM_BYTES);
        assert_eq!(tr_w.shared_bytes, 2.0 * 8192.0);
        // Per-row 4/6 MAE NVFP4: cached vs uncached L2/SMEM traffic, 1 CTA/row, and warp cap.
        let pr46_base = BlockQuantizeSpec {
            format: BlockQuantFormat::NvFp4,
            transpose: false,
            threads_per_block: 128,
            ..bq_tr_spec
        };
        let mk_pr46 = |spec, hint| RowPriceSpec::BlockQuantize {
            spec,
            input_parts: 1,
            decoded_dtype: None,
            kept_dtype: None,
            scale_group_blocks: 1,
            prologue: BlockQuantizePriceOpts::default().with_per_row_46(true, hint),
        };
        let pr46_cached = mk_pr46(pr46_base, 2304);
        let pr46_uncached = mk_pr46(pr46_base, 0);
        let (pr_wc, pr_pc, _, pr_smc, pr_rc) = row_launch_work(pr46_cached, 32, 2304, &sm103).unwrap();
        let (pr_wu, pr_pu, _, pr_smu, _) = row_launch_work(pr46_uncached, 32, 2304, &sm103).unwrap();
        assert_eq!((pr_pc, pr_pu, pr_rc), (32, 32, 64));
        assert_eq!(pr_smc, 16 + 2304 * 4);
        assert_eq!(pr_smu, 16);
        assert_eq!(pr_wc.l2_bytes, pr_wc.device_bytes);
        assert!(pr_wu.l2_bytes > pr_wc.l2_bytes, "uncached per_row_46_mae must charge Pass-2 reread");
        // Register-resident (`cols <= threads * 16`, `cols % 16 == 0`): 0 SMEM cache, lane-accurate row shuffles.
        let (pr_wr, pr_pr, _, pr_smr, pr_rr) =
            row_launch_work(mk_pr46(pr46_base, 1152), 32, 1152, &sm103).unwrap();
        let row_red_128t = 32.0 * (128.0 * 5.0 + 32.0 * 2.0);
        assert_eq!((pr_pr, pr_smr, pr_rr), (32, 16, 64));
        assert_eq!(pr_wr.l2_bytes, pr_wr.device_bytes);
        assert_eq!(pr_wr.shuffles, row_red_128t);
        assert_eq!(pr_wc.shuffles, row_red_128t + 32.0 * 2304.0 * 14.0);
        // Wide-hint kernel invoked at narrower `cols` retains the kernel's allocated SMEM bytes.
        let (_, _, _, pr_smw, pr_rw) = row_launch_work(pr46_cached, 32, 1152, &sm103).unwrap();
        assert_eq!((pr_smw, pr_rw), (16 + 2304 * 4, 64));
        assert_eq!(row_candidate_warps(pr46_cached, 32, 64, &sm103), vec![1, 2]);
        assert!(
            row_launch_work(mk_pr46(BlockQuantizeSpec { transpose: true, ..pr46_base }, 64), 32, 64, &sm103)
                .is_err(),
            "per_row_46_mae with transpose=true must be rejected by pricing"
        );
        // Batched [2, 16, 32] NVFP4 transpose launches 2 CTAs (1 tile per batch plane), not 1.
        let bq_tr_batched = RowPriceSpec::BlockQuantize {
            spec: BlockQuantizeSpec { batched: true, ..bq_tr_spec },
            input_parts: 1,
            decoded_dtype: None,
            kept_dtype: None,
            scale_group_blocks: 1,
            prologue: BlockQuantizePriceOpts::default().with_batch_and_slices(2, &[]),
        };
        let (b_w, b_progs, _, _, _) = row_launch_work(bq_tr_batched, 16, 32, &sm103).unwrap();
        assert_eq!(b_progs, 2, "batched [2, 16, 32] must price 2 CTAs");
        assert_eq!(b_w.shared_bytes, 2.0 * 8192.0);
        // [48, 40] NVFP4 multi-slice [0, 1, 0] prices 3 output copies and 4 * 8192 B SMEM traffic.
        let bq_tr_sl = RowPriceSpec::BlockQuantize {
            spec: bq_tr_spec,
            input_parts: 1,
            decoded_dtype: None,
            kept_dtype: None,
            scale_group_blocks: 1,
            prologue: BlockQuantizePriceOpts::default().with_batch_and_slices(1, &[0, 1, 0]),
        };
        let (sl_w, sl_progs, _, _, _) = row_launch_work(bq_tr_sl, 48, 40, &sm103).unwrap();
        assert_eq!(sl_progs, 4, "[48, 40] tiled transpose launches 2x2 = 4 CTAs");
        assert_eq!(sl_w.shared_bytes, 4.0 * 8192.0);
        assert_eq!(sl_w.device_bytes, 48.0 * 40.0 * 2.0 + 3.0 * (48.0 * 40.0 * 0.5 + 48.0 * 40.0 / 16.0));
        // Direct witness that `block_quantize_price_opts` bills side bytes, per-element hook work
        // (`rsqrt`, 2x `mul`), narrow side loads, and final narrow BF16 output rounding.
        {
            let mut hb = crate::codegen::hooks::Builder::new(1);
            let s_msq = hb.declare(HookDtype::F32, crate::codegen::hooks::Index::ROW).unwrap();
            let s_w = hb.declare(HookDtype::Bf16, crate::codegen::hooks::Index::COL).unwrap();
            let x = hb.lane(0).unwrap();
            let msq = hb.read(s_msq).unwrap();
            let inv = hb.unary(Unary::Rsqrt, msq).unwrap();
            let w = hb.read(s_w).unwrap();
            let scaled = hb.binary(Binary::Mul, x, inv).unwrap();
            let y = hb.binary(Binary::Mul, scaled, w).unwrap();
            hb.output(y, HookDtype::Bf16).unwrap();
            let prog = hb.finish().unwrap();
            let pro_opts = block_quantize_price_opts(Some(&prog), 512, 1024);
            assert_eq!(pro_opts.prologue_side_bytes, 512 * 4 + 1024 * 2);
            assert_eq!(pro_opts.prologue_fp_ops, 2);
            assert_eq!(pro_opts.prologue_special_ops, 1);
            // 1 narrow BF16 side load (`s_w`) + 1 final BF16 output round.
            assert_eq!(pro_opts.prologue_convs, 2);
            let bq_spec = block_quantize_spec(TargetSm::Sm103a, 128);
            let (w_bare, ..) = row_launch_work(
                RowPriceSpec::BlockQuantize {
                    spec: bq_spec,
                    input_parts: 1,
                    decoded_dtype: None,
                    kept_dtype: None,
                    scale_group_blocks: 1,
                    prologue: BlockQuantizePriceOpts::default(),
                },
                512,
                1024,
                &sm103,
            )
            .unwrap();
            let (w_pro, ..) = row_launch_work(
                RowPriceSpec::BlockQuantize {
                    spec: bq_spec,
                    input_parts: 1,
                    decoded_dtype: None,
                    kept_dtype: None,
                    scale_group_blocks: 1,
                    prologue: pro_opts,
                },
                512,
                1024,
                &sm103,
            )
            .unwrap();
            let elems = 512.0 * 1024.0;
            assert_eq!(w_pro.device_bytes - w_bare.device_bytes, (512 * 4 + 1024 * 2) as f64);
            assert_eq!(w_pro.operations - w_bare.operations, 2.0 * elems);
            assert_eq!(w_pro.exponentials - w_bare.exponentials, elems);
            assert_eq!(w_pro.conversions - w_bare.conversions, 2.0 * elems);
            // Vectorized untransposed BF16 `BlockQuantize` (`v=8`): 256t handles 2048 cols in 1 CTA/row,
            // caps candidate warps at `cols / (8 * 32) = 8`, and bills 2/8 = 0.25 shuffles/elem (MXFP8).
            let bq_256 = RowPriceSpec::BlockQuantize {
                spec: block_quantize_spec(TargetSm::Sm103a, 256),
                input_parts: 1,
                decoded_dtype: None,
                kept_dtype: None,
                scale_group_blocks: 1,
                prologue: BlockQuantizePriceOpts::default(),
            };
            let (w_v, p_v, _, _, r_v) = row_launch_work(bq_256, 1024, 2048, &sm103).unwrap();
            assert_eq!((p_v, r_v), (1024, 48));
            assert_eq!(w_v.shuffles, 1024.0 * 2048.0 * 0.25);
            assert_eq!(row_candidate_warps(bq_256, 1024, 2048, &sm103), vec![1, 2, 4, 8]);
        }
        let rm_spec = |tpb, row_sums| RowPriceSpec::RowMap {
            spec: RowMapSpec {
                target_sm: TargetSm::Sm103a,
                accurate: false,
                uses_pdl: false,
                threads_per_block: tpb,
                row_width_hint: 2560,
            },
            opts: RowMapPriceOpts { io_bytes: 8, row_sums, ops: 6, ..Default::default() },
        };
        let rm_best = cheapest_row_spec(rm_spec(0, 1), 1024, 2560, &sm103).unwrap();
        assert!(rm_best.requested_threads() >= 32);
        let (rm_w32, _, _, rm_sm32, rm_regs32) = row_launch_work(rm_spec(32, 4), 16, 2560, &sm103).unwrap();
        let (rm_w512, _, _, rm_sm512, _) = row_launch_work(rm_spec(512, 4), 16, 2560, &sm103).unwrap();
        assert_eq!((rm_sm32, rm_w32.shared_bytes, rm_w32.whole_reductions, rm_regs32), (0, 0.0, 0.0, 44));
        assert_eq!((rm_sm512, rm_w512.whole_reductions), (256, 16.0));
        assert!(rm_w512.shared_bytes > 0.0);
        // Pointwise BF16 `row_map` shares `row_map_vec_width_and_regs` with pricing: a 256-col
        // 8-wide map has 32 active vector lanes (1 warp max, never 8), while scalar tails and
        // `RowSums` keep full column-level warp candidates and honest register estimates.
        {
            use crate::codegen::hooks::{Builder, Index};
            use crate::codegen::rows::row_map::{RowMapOut, row_map_price_opts};
            let mut b = Builder::new(0);
            let s0 = b.side(HookDtype::Bf16, Index::ELEMENT).unwrap();
            let s1 = b.side(HookDtype::Bf16, Index::ELEMENT).unwrap();
            let y = b.binary(Binary::Mul, s0, s1).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            let prog = b.finish().unwrap();
            let vec_opts = row_map_price_opts(&prog, &[RowMapOut::Row(HookDtype::Bf16)]);
            let rs_opts = row_map_price_opts(&prog, &[RowMapOut::RowSums { count: 1, dtype: HookDtype::Bf16 }]);
            let mut bp = Builder::new(0);
            let ps0 = bp.side(HookDtype::Bf16, Index::ELEMENT).unwrap();
            let ps1 = bp.side(HookDtype::Bf16, Index::ELEMENT).unwrap();
            let pa = bp.binary(Binary::Add, ps0, ps1).unwrap();
            let pb = bp.binary(Binary::Sub, ps0, ps1).unwrap();
            bp.output(pa, HookDtype::Bf16).unwrap();
            bp.output(pb, HookDtype::Bf16).unwrap();
            let pprog = bp.finish().unwrap();
            let parted_opts = row_map_price_opts(&pprog, &[RowMapOut::Parted { parts: 2, dtype: HookDtype::Bf16 }]);
            let make_rm = |cols, opts| RowPriceSpec::RowMap {
                spec: RowMapSpec {
                    target_sm: TargetSm::Sm103a,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: cols,
                },
                opts,
            };
            assert_eq!(row_candidate_warps(make_rm(256, vec_opts), 1024, 256, &sm103), vec![1]);
            assert_eq!(cheapest_row_spec(make_rm(256, vec_opts), 1024, 256, &sm103).unwrap().requested_threads(), 32);
            // Odd rows at 260 cols have 520-byte stride (8 mod 16) and fall back to scalar; row 0 alone vectorizes.
            assert_eq!(row_candidate_warps(make_rm(260, vec_opts), 1024, 260, &sm103), vec![1, 2, 4, 8]);
            assert_eq!(row_candidate_warps(make_rm(260, vec_opts), 1, 260, &sm103), vec![1]);
            // Multi-part `Parted` requires `cols % vlen == 0` even on a single row.
            assert_eq!(row_candidate_warps(make_rm(256, parted_opts), 1024, 256, &sm103), vec![1]);
            assert_eq!(row_candidate_warps(make_rm(260, parted_opts), 1, 260, &sm103), vec![1, 2, 4, 8]);
            assert_eq!(row_candidate_warps(make_rm(264, vec_opts), 1024, 264, &sm103), vec![1, 2]);
            assert_eq!(row_candidate_warps(make_rm(5, vec_opts), 1024, 5, &sm103), vec![1]);
            assert_eq!(row_candidate_warps(make_rm(256, rs_opts), 1024, 256, &sm103), vec![1, 2]);
            assert_eq!(row_candidate_warps(make_rm(2048, vec_opts), 1024, 2048, &sm103), vec![1, 2, 4, 8]);
            // At 512t `target_thread_reg_budget` is 64 < 93 regs required for `v = 8`, capping vectorized warps at 8.
            assert_eq!(row_candidate_warps(make_rm(8192, vec_opts), 1024, 8192, &sm103), vec![1, 2, 4, 8]);
            let (_, _, _, _, vec_regs) =
                row_launch_work(make_rm(256, vec_opts).with_threads(32), 1024, 256, &sm103).unwrap();
            let (_, _, _, _, rs_regs) =
                row_launch_work(make_rm(256, rs_opts).with_threads(32), 1024, 256, &sm103).unwrap();
            assert_eq!(vec_regs, row_map_vec_width_and_regs(vec_opts, 32, sm103).1);
            assert_eq!(rs_regs, row_map_vec_width_and_regs(rs_opts, 32, sm103).1);
            assert!(vec_regs > 40 && rs_regs > 40);
        }
        assert_eq!(w_plain.whole_reductions, 16.0 * 8.0);
        assert_eq!(w_anch.whole_reductions, 16.0 * 8.0);
        assert!(w_anch.device_bytes > w_plain.device_bytes, "anchored+shifted must include bias and state bytes");
        assert!(w_bwd.device_bytes > w_anch.device_bytes, "backward+partial+stream must exceed forward bytes");
        assert!(w_bwd.whole_reductions > w_anch.whole_reductions);

        // 3. Router models p_scores writes, E + optional K exps, and cached vs uncached L2 traffic.
        let rt = RouterSpec {
            target_sm: TargetSm::Sm103a,
            top_k: 8,
            renormalize: true,
            emit_counts: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 128,
        };
        let (w_cached, ..) = row_launch_work(RowPriceSpec::Router(rt, RouterOptions::default()), 1024, 1024, &sm103).unwrap();
        let (w_uncached, ..) = row_launch_work(RowPriceSpec::Router(rt, RouterOptions::default()), 1024, 1025, &sm103).unwrap();
        assert!(w_cached.device_bytes >= 1024.0 * 1024.0 * 8.0);
        assert_eq!(w_cached.exponentials, 1024.0 * (1024.0 + 8.0));
        assert_eq!(w_cached.l2_bytes, w_cached.device_bytes);
        assert!(w_uncached.l2_bytes > w_uncached.device_bytes * 4.0);
        // Atomic router counts (`zeroed_ret_indices=[3]`) charge a separate pre-launch `p_counts` clear
        // launch, unlike single-row in-kernel zeroing (`atomic_counts=false`).
        let rt_cnt = RouterSpec { emit_counts: true, ..rt };
        let rt_in_kernel = RowPriceSpec::Router(rt_cnt, RouterOptions::default());
        let rt_atomic = RowPriceSpec::Router(rt_cnt, RouterOptions { atomic_counts: true, ..RouterOptions::default() });
        let sec_in_kernel = row_plan_seconds(rt_in_kernel, 1, 256, &sm103).unwrap();
        let sec_atomic = row_plan_seconds(rt_atomic, 1, 256, &sm103).unwrap();
        assert!(sec_atomic > sec_in_kernel, "atomic_counts clear launch ({sec_atomic}) must exceed in-kernel ({sec_in_kernel})");
        // Multi-warp packed grouped Router (`E=256, G=8, P=32, K=8, atomic_counts=true`): picks
        // W=8 (256t, 128 CTAs for 1024 rows, 1024 B CTA SMEM histogram, lower global atomic traffic),
        // while `rows=1` stays at 1 warp (32t).
        let rt_grp_opts = RouterOptions {
            score_function: RouterScore::Sigmoid,
            has_bias: true,
            expert_groups: 8,
            groups_per_token: 4,
            group_score: RouterGroupScore::Top2,
            atomic_counts: true,
            ..RouterOptions::default()
        };
        let rt_grp = RowPriceSpec::Router(RouterSpec { threads_per_block: 0, emit_counts: true, ..rt }, rt_grp_opts);
        let rt_grp_best = cheapest_row_spec(rt_grp, 1024, 256, &sm103).unwrap();
        assert_eq!(rt_grp_best.requested_threads(), 256);
        let (w_g8, p_g8, _, sm_g8, _) = row_launch_work(rt_grp_best, 1024, 256, &sm103).unwrap();
        let (w_g1, p_g1, _, _, _) = row_launch_work(rt_grp.with_threads(32), 1024, 256, &sm103).unwrap();
        assert_eq!((p_g8, sm_g8, p_g1), (128, 1024, 1024));
        assert!(w_g8.device_bytes < w_g1.device_bytes, "CTA histogram must reduce global atomic bytes");
        assert_eq!(w_g8.shuffles, w_g1.shuffles, "per-row warp shuffles must stay invariant to CTA warp packing");
        assert_eq!(cheapest_row_spec(rt_grp, 1, 256, &sm103).unwrap().requested_threads(), 32);

        // 4. ChunkedPrefixScan preserves its default 256-thread (1024-elem) chunk boundary on cols=2048,
        //    and ChannelScan models its 3D `(channels, chunks, rows)` grid with 0 SMEM/shuffles + addend/mask.
        let scan_spec = ChunkedPrefixScanSpec {
            target_sm: TargetSm::Sm103a,
            op: crate::codegen::rows::plan::PrefixScanOp::Add,
            exclusive: false,
            reverse: false,
            emit_chunk_totals: false,
            has_carry_in: false,
            uses_pdl: false,
            threads_per_block: 0,
        };
        let scan = RowPriceSpec::ChunkedPrefixScan(scan_spec);
        assert_eq!(cheapest_row_spec(scan, 16, 2048, &sm103).unwrap().requested_threads(), 256);
        let ch_terms = crate::codegen::rows::scan::ScanTerms::new(1.0, true, true).unwrap().for_channels(3072);
        let (ch_work, ch_programs, ch_threads, ch_smem, _) = row_launch_work(
            RowPriceSpec::ChannelScan {
                spec: ChunkedPrefixScanSpec { threads_per_block: 256, ..scan_spec },
                terms: ch_terms,
                channels: 3072,
            },
            64,
            1024,
            &sm103,
        )
        .unwrap();
        assert_eq!((ch_programs, ch_threads, ch_smem), (192, 256, 0));
        assert_eq!((ch_work.shared_bytes, ch_work.shuffles, ch_work.whole_reductions), (0.0, 0.0, 0.0));
        let mask_b = 64.0 * 1024.0 * 4.0;
        assert_eq!(ch_work.device_bytes, 64.0 * 1024.0 * 3072.0 * 12.0 + mask_b);
        assert_eq!(ch_work.l2_bytes, ch_work.device_bytes + 2.0 * mask_b);

        // 4b. TopKMask selection: narrow `emit_values` uses `io_dtype` bytes, register cache reads once when
        //     `cols <= 8 * threads`, and wider rows read `k + 1` passes (uncapped).
        let topk_sel = RowPriceSpec::TopKMask(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            top_k: 8,
            emit_indices: true,
            emit_values: true,
            has_keep: true,
            mask_output: true,
            uses_pdl: false,
            threads_per_block: 256,
        });
        let (w_tk_cached, ..) = row_launch_work(topk_sel, 4, 2048, &sm103).unwrap();
        let (w_tk_wide, ..) = row_launch_work(topk_sel, 4, 2049, &sm103).unwrap();
        assert_eq!(w_tk_cached.device_bytes, 4.0 * 2048.0 * 4.0 + 4.0 * 8.0 * 6.0);
        assert_eq!(w_tk_cached.l2_bytes, w_tk_cached.device_bytes);
        assert_eq!(w_tk_wide.l2_bytes - w_tk_wide.device_bytes, 8.0 * (4.0 * 2049.0 * 3.0));

        // 4c. Attention one-pass `walk_adds_dq && caller_two_passes` charges `dQ` pre-launch zero-fill
        //     (`zeroed_ret_indices[0]`) and sums split `dK`/`dV` clear once when `gqa_splits > 1`.
        let bwd_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            batch: 2,
            num_q_heads: 8,
            num_kv_heads: 2,
            requested_block_q: 64,
            requested_block_kv: 64,
            requested_stages: 2,
            ..prefill(256, 64, AttentionMask::Causal)
        };
        let bwd_plan = derive_attention_plan(bwd_req, sm103).unwrap();
        let dq_bytes = 2.0 * 8.0 * 256.0 * 64.0 * 4.0;
        let dkv_bytes = 2.0 * 2.0 * 256.0 * 128.0 * 4.0;
        let g_plain = attention_launch_geometry_with_grid(&bwd_req, &bwd_plan, (1, 1), AttentionCostSurface::default(), &sm103).unwrap();
        let g_dq_clear = attention_launch_geometry_with_grid(
            &bwd_req,
            &bwd_plan,
            (1, 1),
            AttentionCostSurface { caller_two_passes: true, ..AttentionCostSurface::default() },
            &sm103,
        )
        .unwrap();
        let g_both_clear = attention_launch_geometry_with_grid(
            &bwd_req,
            &bwd_plan,
            (1, 1),
            AttentionCostSurface { caller_two_passes: true, gqa_splits: 2, ..AttentionCostSurface::default() },
            &sm103,
        )
        .unwrap();
        assert_eq!(g_plain.len(), 1);
        assert_eq!(g_dq_clear.len(), 2);
        assert_eq!(g_dq_clear[0].0.device_bytes, dq_bytes);
        assert_eq!(g_both_clear.len(), 2);
        assert_eq!(g_both_clear[0].0.device_bytes, dq_bytes + dkv_bytes);

        // 5. Register-bounded residency: SM103 H12 fwd Sinkhorn t=256 (192 regs -> 1 CTA/SM),
        //    TopK radix (80 regs), and backward RowNorm honors explicit fixed_ctas.
        let sink_h12 = RowPriceSpec::Sinkhorn(SinkhornSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            dim: 12,
            iters: 20,
            backward: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 256,
        });
        let (_, _, s_threads, s_smem, s_regs) = row_launch_work(sink_h12, 1024, 144, &sm103).unwrap();
        assert_eq!(s_regs, 144 + ROW_CONTROL_REGISTERS);
        assert_eq!(rows_resident(&sm103, s_threads, s_smem, s_regs).unwrap(), 1);
        let topk_radix_spec = TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            top_k: 2048,
            emit_indices: false,
            emit_values: false,
            has_keep: true,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 256,
        };
        let (tk_work, _, tk_threads, tk_smem, tk_regs) =
            row_launch_work(RowPriceSpec::TopKMask(topk_radix_spec), 64, 8192, &sm103).unwrap();
        assert_eq!(tk_regs, 64);
        assert_eq!(rows_resident(&sm103, tk_threads, tk_smem, tk_regs).unwrap(), 4);
        assert_eq!(
            tk_work.l2_bytes - tk_work.device_bytes,
            3.0 * (64.0 * 8192.0 * (4.0 + 1.0)),
            "radix TopK L2 reread must include p_keep bytes when has_keep=true"
        );
        assert_eq!(
            tk_work.shuffles,
            64.0 * 17_568.0,
            "radix TopK shuffles must include histogram warp-0 refinement and Pass-4 tie scans"
        );
        let topk_radix_128_spec = TopKMaskSpec {
            has_keep: false,
            threads_per_block: 128,
            ..topk_radix_spec
        };
        let (_, _, t128, s128, r128) =
            row_launch_work(RowPriceSpec::TopKMask(topk_radix_128_spec), 64, 8192, &sm103).unwrap();
        let plan128 = validate_top_k_mask_spec(topk_radix_128_spec, sm103).unwrap();
        let (min_cta128, live128) =
            crate::codegen::rows::scan::topk_radix_launch_config(plan128, sm103);
        assert_eq!((min_cta128, live128, r128), (8, 64, 64));
        assert_eq!(rows_resident(&sm103, t128, s128, r128).unwrap(), i64::from(min_cta128));
        let mk_gdot = |routes: u32, tpb: u32| {
            RowPriceSpec::GatherRow(GatherRowSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::F32,
                kind: GatherRowKind::GatherDot,
                routes,
                has_weights: false,
                has_initial: false,
                uses_pdl: false,
                threads_per_block: tpb,
                row_width_hint: 2048,
            })
        };
        let (gd_1w, _, _, gd_1w_smem, _) = row_launch_work(mk_gdot(8, 32), 10, 2048, &sm103).unwrap();
        assert_eq!(gd_1w_smem, 0);
        assert_eq!(gd_1w.shared_bytes, 0.0, "1-warp fused GatherDot uses zero SMEM");
        assert_eq!(gd_1w.l2_bytes, gd_1w.device_bytes);
        let (gd_2w, _, _, _, _) = row_launch_work(mk_gdot(8, 64), 10, 2048, &sm103).unwrap();
        assert_eq!(gd_2w.shared_bytes, 10.0 * 8.0 * 2.0 * 8.0, "2-warp fused GatherDot stores/reads 1 f32 per warp per route");
        assert_eq!(gd_2w.l2_bytes, gd_2w.device_bytes);
        let (gd_unfused, _, _, _, _) = row_launch_work(mk_gdot(20, 64), 10, 2048, &sm103).unwrap();
        assert_eq!(
            gd_unfused.l2_bytes - gd_unfused.device_bytes,
            10.0 * 2048.0 * 2.0 * 19.0,
            "non-fused GatherDot reloads p_against on every route"
        );
        let bwd_fixed = RowPriceSpec::RowNorm {
            spec: rms_norm_spec(TargetSm::Sm103a, 4096),
            backward: true,
            fixed_ctas: Some(64),
            opts: RowNormPriceOpts::default(),
        };
        let (_, bwd_progs, ..) = row_launch_work(bwd_fixed, 2048, 4096, &sm103).unwrap();
        assert_eq!(bwd_progs, 64);
        let fwd_tot = RowPriceSpec::RowNorm {
            spec: rms_norm_spec(TargetSm::Sm103a, 4096),
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts {
                weight_dtype: Some(ReductionIoDType::F32),
                has_total: true,
                ..Default::default()
            },
        };
        let (w_tot, _, _, smem_tot, _) = row_launch_work(fwd_tot, 2048, 4096, &sm103).unwrap();
        assert_eq!(w_tot.whole_reductions, 0.0);
        assert!(smem_tot <= 512);

        // 6. Single-reg forward pricing (2048 BF16 / 256 threads), dynamic width overflow beyond
        //    staging capacity (520 cols on 384-col staged LayerNorm), and GatedRead scalar vs vec warps.
        let sr_2048 = RowPriceSpec::RowNorm {
            spec: RowNormSpec {
                threads_per_block: 256,
                row_width_hint: 2048,
                ..rms_norm_spec(TargetSm::Sm103a, 2048)
            },
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts::default(),
        };
        let sr_stream = RowPriceSpec::RowNorm {
            spec: RowNormSpec {
                threads_per_block: 256,
                row_width_hint: 0,
                ..rms_norm_spec(TargetSm::Sm103a, 0)
            },
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts::default(),
        };
        let sr_hooked = RowPriceSpec::RowNorm {
            spec: RowNormSpec {
                threads_per_block: 256,
                row_width_hint: 2048,
                ..rms_norm_spec(TargetSm::Sm103a, 2048)
            },
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts { has_epilogue_hook: true, ..Default::default() },
        };
        let (w_sr, _, _, smem_sr, _) = row_launch_work(sr_2048, 64, 2048, &sm103).unwrap();
        let (w_sr_stream, _, _, smem_sr_stream, _) = row_launch_work(sr_stream, 64, 2052, &sm103).unwrap();
        let (w_sr_hooked, _, _, smem_sr_hooked, _) = row_launch_work(sr_hooked, 64, 2048, &sm103).unwrap();
        assert_eq!(smem_sr, 128);
        assert_eq!(smem_sr, smem_sr_stream);
        assert_eq!(smem_sr, smem_sr_hooked);
        assert_eq!(w_sr.shared_bytes, w_sr_stream.shared_bytes);
        assert_eq!(w_sr.l2_bytes, w_sr_hooked.l2_bytes);
        assert!(w_sr.l2_bytes < w_sr_stream.l2_bytes);
        let ln_384_spec = RowNormSpec {
            kind: RowNormKind::LayerNorm,
            accurate: true,
            threads_per_block: 64,
            row_width_hint: 384,
            ..rms_norm_spec(TargetSm::Sm103a, 384)
        };
        let ln_384 = RowPriceSpec::RowNorm {
            spec: ln_384_spec,
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts::default(),
        };
        let ln_stream = RowPriceSpec::RowNorm {
            spec: RowNormSpec { row_width_hint: 0, ..ln_384_spec },
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts::default(),
        };
        let (w_ln384, ..) = row_launch_work(ln_384, 16, 384, &sm103).unwrap();
        let (w_ln520, ..) = row_launch_work(ln_384, 16, 520, &sm103).unwrap();
        let (w_ln520_stream, ..) = row_launch_work(ln_stream, 16, 520, &sm103).unwrap();
        assert!(w_ln384.shared_bytes > w_ln520_stream.shared_bytes);
        assert_eq!(w_ln520.shared_bytes, w_ln520_stream.shared_bytes);
        assert_eq!(w_ln520.l2_bytes, w_ln520_stream.l2_bytes);
        // Accurate LayerNorm adds one centered-variance reread (SMEM when staged, L2 when streaming);
        // FP8 quantization adds an absmax reread (+ weight L2 + extra block reduction).
        let fwd_work = |spec: RowNormSpec, opts: RowNormPriceOpts, cols: u32| {
            row_launch_work(
                RowPriceSpec::RowNorm { spec, backward: false, fixed_ctas: None, opts },
                16,
                cols,
                &sm103,
            )
            .unwrap()
            .0
        };
        let d_opts = RowNormPriceOpts::default();
        let w_ln520_fast = fwd_work(RowNormSpec { accurate: false, row_width_hint: 0, ..ln_384_spec }, d_opts, 520);
        assert_eq!(w_ln520_stream.l2_bytes - w_ln520_fast.l2_bytes, 16.0 * 520.0 * 2.0);
        // Same 64-thread geometry at unaligned width 386 (`386 % 8 != 0`): both accurate and fast
        // LayerNorm stay SMEM-staged, isolating the 1 centered-variance SMEM reread.
        let ln_386_acc = RowNormSpec { row_width_hint: 386, ..ln_384_spec };
        let w_ln386_acc = fwd_work(ln_386_acc, d_opts, 386);
        let w_ln386_fast = fwd_work(RowNormSpec { accurate: false, ..ln_386_acc }, d_opts, 386);
        assert_eq!(w_ln386_acc.shared_bytes - w_ln386_fast.shared_bytes, 16.0 * 386.0 * 2.0);
        // Hooked backward (`cotangent_vec_outs = 1`, `omit_dx = true`) stays register-resident
        // with zero Pass-2 `x`/`dy`/`w` L2 reread and zero partial SMEM RMW (keeping only the
        // 8-warp reduction scratch shared with unhooked single-reg at the same thread geometry).
        let bwd_sr_spec = RowNormSpec {
            threads_per_block: 256,
            row_width_hint: 2048,
            ..rms_norm_spec(TargetSm::Sm103a, 2048)
        };
        let bwd_hk_opts = RowNormPriceOpts {
            has_cotangent_hook: true,
            omit_dx: true,
            cotangent_vec_outs: 1,
            cotangent_out_bytes_per_elem: 2,
            cotangent_side_bytes: 64 * 2048 * 2,
            cotangent_narrow_convs_per_elem: 2,
            ..d_opts
        };
        let (w_bwd_hk, ..) = row_launch_work(
            RowPriceSpec::RowNorm { spec: bwd_sr_spec, backward: true, fixed_ctas: Some(64), opts: bwd_hk_opts },
            64,
            2048,
            &sm103,
        )
        .unwrap();
        let (w_bwd_plain_sr, ..) = row_launch_work(
            RowPriceSpec::RowNorm { spec: bwd_sr_spec, backward: true, fixed_ctas: Some(64), opts: d_opts },
            64,
            2048,
            &sm103,
        )
        .unwrap();
        let (w_bwd_hk_unvec, ..) = row_launch_work(
            RowPriceSpec::RowNorm {
                spec: bwd_sr_spec,
                backward: true,
                fixed_ctas: Some(64),
                opts: RowNormPriceOpts { cotangent_vec_outs: 0, ..bwd_hk_opts },
            },
            64,
            2048,
            &sm103,
        )
        .unwrap();
        assert_eq!(w_bwd_hk.l2_bytes, w_bwd_hk.device_bytes, "hooked bwd single-reg must skip Pass-2 L2 reread");
        assert_eq!(
            w_bwd_hk.shared_bytes,
            w_bwd_plain_sr.shared_bytes,
            "hooked bwd single-reg must match unhooked single-reg reduction-only SMEM"
        );
        assert!(
            w_bwd_hk_unvec.shared_bytes > w_bwd_hk.shared_bytes,
            "non-vectorized hooked bwd must pay partial SMEM RMW"
        );
        let stream_64 = RowNormSpec { threads_per_block: 64, row_width_hint: 0, ..rms_norm_spec(TargetSm::Sm103a, 0) };
        let fp8_64 = RowNormSpec { epilogue: RowNormEpilogue::RowQuantizeFp8E4M3, ..stream_64 };
        let w_fp8_st = fwd_work(fp8_64, d_opts, 520);
        let w_plain_st = fwd_work(stream_64, d_opts, 520);
        assert_eq!(w_fp8_st.whole_reductions, w_plain_st.whole_reductions + 16.0);
        // FP8 rereads X and weight twice (vs once for plain), while writing 1B FP8 + 4B scale vs 2B BF16.
        assert_eq!(
            (w_fp8_st.l2_bytes - w_fp8_st.device_bytes) - (w_plain_st.l2_bytes - w_plain_st.device_bytes),
            16.0 * 520.0 * (2.0 + 2.0)
        );
        // Warp-per-row non-fast width (96 BF16) streams instead of staying register-resident.
        let w_wpr96 = fwd_work(RowNormSpec { row_width_hint: 96, ..rms_norm_spec(TargetSm::Sm103a, 96) }, d_opts, 96);
        let w_wpr128 = fwd_work(RowNormSpec { row_width_hint: 128, ..rms_norm_spec(TargetSm::Sm103a, 128) }, d_opts, 128);
        assert_eq!(w_wpr128.l2_bytes - w_wpr128.device_bytes, 16.0 * 128.0 * 2.0);
        assert_eq!(w_wpr96.l2_bytes - w_wpr96.device_bytes, 16.0 * 96.0 * 4.0);
        // Backward single-reg requires alignment and partial SMEM honors dynamic width:
        // 384 BF16/64t keeps register partials (0 partial SMEM, 0 reread); unaligned 385 BF16/64t
        // falls back to general reread + SMEM partials; 420 exceeds 400-col SMEM staging -> GMEM partials.
        let bwd_400 = RowPriceSpec::RowNorm {
            spec: RowNormSpec { threads_per_block: 64, row_width_hint: 400, ..rms_norm_spec(TargetSm::Sm103a, 400) },
            backward: true,
            fixed_ctas: Some(8),
            opts: d_opts,
        };
        let (w_bwd384, ..) = row_launch_work(bwd_400, 64, 384, &sm103).unwrap();
        let (w_bwd385, ..) = row_launch_work(bwd_400, 64, 385, &sm103).unwrap();
        let (w_bwd420, ..) = row_launch_work(bwd_400, 64, 420, &sm103).unwrap();
        assert_eq!(w_bwd384.l2_bytes, w_bwd384.device_bytes);
        assert!(w_bwd385.l2_bytes > w_bwd385.device_bytes);
        // General backward SMEM partials include 8 * ctas * partials * cols init+flush traffic;
        // GMEM partials include 4 * ctas * partials * cols init traffic.
        let bwd385_part_smem = 64.0 * 385.0 * 8.0 + 8.0 * 385.0 * 8.0;
        assert_eq!(w_bwd385.shared_bytes - w_bwd384.shared_bytes, bwd385_part_smem);
        assert_eq!(w_bwd420.shared_bytes, w_bwd384.shared_bytes);
        let bwd420_expected_part_gmem = (8.0 * 4.0 + 64.0 * 8.0) * 420.0;
        let bwd420_no_part_w = (w_bwd420.device_bytes - bwd420_expected_part_gmem) / (64.0 * 420.0);
        assert!(bwd420_no_part_w > 6.0 && bwd420_no_part_w < 7.0);
        // 1-warp backward & non-WPR forward use warp-only reduction (0 CTA reductions/reduce SMEM).
        let bwd_1w = RowPriceSpec::RowNorm {
            spec: RowNormSpec { threads_per_block: 32, row_width_hint: 128, has_weight: false, ..rms_norm_spec(TargetSm::Sm103a, 128) },
            backward: true,
            fixed_ctas: None,
            opts: d_opts,
        };
        let (w_bwd1w, ..) = row_launch_work(bwd_1w, 16, 96, &sm103).unwrap();
        let w_fwd1w = fwd_work(RowNormSpec { threads_per_block: 32, ..stream_64 }, d_opts, 520);
        for w_1w in [w_bwd1w, w_fwd1w] {
            assert_eq!(w_1w.shared_bytes, 0.0);
            assert_eq!(w_1w.whole_reductions, 0.0);
            assert_eq!(w_1w.shuffles, 16.0 * 32.0 * 5.0);
        }
        // Gate exponentials match actual pass count (3x gate-first streaming FP8, 2x post-gate FP8).
        let w_gf_fp8 = fwd_work(RowNormSpec { gate_form: crate::codegen::rows::GateForm::GateFirst, ..fp8_64 }, d_opts, 520);
        let w_pg_fp8 = fwd_work(RowNormSpec { gate_form: crate::codegen::rows::GateForm::GateAfter, ..fp8_64 }, d_opts, 520);
        assert_eq!(w_gf_fp8.exponentials, 3.0 * 16.0 * 520.0);
        assert_eq!(w_pg_fp8.exponentials, 2.0 * 16.0 * 520.0);
        // StatsOnly emit_msq adds 4B/row write; mixed bias-only periodic LN aligns to 8 cols.
        let stats_base = RowNormSpec { epilogue: RowNormEpilogue::StatsOnly, has_weight: false, ..rms_norm_spec(TargetSm::Sm103a, 520) };
        let w_st_no_msq = fwd_work(stats_base, d_opts, 520);
        let w_st_msq = fwd_work(stats_base, RowNormPriceOpts { emit_msq: true, ..d_opts }, 520);
        assert_eq!(w_st_msq.device_bytes - w_st_no_msq.device_bytes, 16.0 * 4.0);
        // Backward cotangent hook charges side reads + hook outputs, and `omit_dx` drops one full `dx`.
        {
            use crate::codegen::hooks::{Binary as HBin, Builder as HBuilder, Dtype as HDt, Index as HIdx};
            let mut hb = HBuilder::new(1);
            let dx = hb.lane(0).unwrap();
            let s_el = hb.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let s_row = hb.side(HDt::F32, HIdx::ROW).unwrap();
            let o0 = hb.binary(HBin::Add, dx, s_el).unwrap();
            let o1 = hb.binary(HBin::Mul, dx, s_row).unwrap();
            hb.output(o0, HDt::Bf16).unwrap();
            hb.output(o1, HDt::F32).unwrap();
            let cot = hb.finish().unwrap();
            let bwd_spec = RowNormSpec { threads_per_block: 32, ..rms_norm_spec(TargetSm::Sm103a, 520) };
            let (rows, cols) = (16u32, 520u32);
            let elems = f64::from(rows * cols);
            let plain_opts = row_norm_price_opts(RowNormOperands::default(), rows, cols);
            let keep_opts = row_norm_price_opts(
                RowNormOperands { cotangent_hook: Some(&cot), omit_dx: false, ..Default::default() },
                rows,
                cols,
            );
            let omit_opts = row_norm_price_opts(
                RowNormOperands { cotangent_hook: Some(&cot), omit_dx: true, ..Default::default() },
                rows,
                cols,
            );
            let (w_plain, ..) = row_launch_work(
                RowPriceSpec::RowNorm { spec: bwd_spec, backward: true, fixed_ctas: Some(4), opts: plain_opts },
                rows,
                cols,
                &sm103,
            )
            .unwrap();
            let (w_keep, ..) = row_launch_work(
                RowPriceSpec::RowNorm { spec: bwd_spec, backward: true, fixed_ctas: Some(4), opts: keep_opts },
                rows,
                cols,
                &sm103,
            )
            .unwrap();
            let (w_omit, ..) = row_launch_work(
                RowPriceSpec::RowNorm { spec: bwd_spec, backward: true, fixed_ctas: Some(4), opts: omit_opts },
                rows,
                cols,
                &sm103,
            )
            .unwrap();
            assert_eq!(w_keep.device_bytes - w_omit.device_bytes, elems * 2.0);
            assert_eq!(w_keep.l2_bytes - w_omit.l2_bytes, elems * 2.0);
            assert_eq!(w_keep.conversions - w_omit.conversions, elems);
            let expected_hook_bytes = elems * (2.0 + 2.0 + 4.0) + f64::from(rows) * 4.0;
            assert_eq!(w_keep.device_bytes - w_plain.device_bytes, expected_hook_bytes);
            assert!(
                derive_row_norm_bwd_plan(bwd_spec, RowNormPriceOpts { omit_dx: true, ..d_opts }, sm103).is_err()
            );
            assert!(
                derive_row_norm_fwd_plan(bwd_spec, RowNormPriceOpts { omit_dx: true, ..d_opts }, sm103).is_err()
            );
        }
        let bias_only_ln = RowNormSpec {
            kind: RowNormKind::LayerNorm,
            io_dtype: ReductionIoDType::F32,
            has_weight: false,
            has_bias: true,
            weight_period: 2,
            threads_per_block: 64,
            row_width_hint: 132,
            ..rms_norm_spec(TargetSm::Sm103a, 132)
        };
        let bias_opts = RowNormPriceOpts { weight_dtype: Some(ReductionIoDType::Bf16), ..Default::default() };
        let bias_fwd = derive_row_norm_fwd_plan(bias_only_ln, bias_opts, sm103).unwrap();
        assert_eq!(bias_fwd.single_reg_col_align, 4);
        assert!(bias_fwd.single_reg_at_cols(132));
        assert!(!bias_fwd.single_reg_at_cols(130));
        let gr_spec = GatedReadSpec {
            target_sm: TargetSm::Sm103a, io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::Bf16, out_dtype: ReductionIoDType::Bf16,
            ways: 4, run_cols: 0, backward: false, has_other: false,
            accurate: false, uses_pdl: false, threads_per_block: 0, row_width_hint: 0,
        };
        let gr_bwd_spec = GatedReadSpec { backward: true, ..gr_spec };
        let gr_bare_opts = GatedReadPriceOpts::default();
        let gr_hook_opts = GatedReadPriceOpts { has_hooks: true, ..GatedReadPriceOpts::default() };
        let gr_f32_cot_opts = GatedReadPriceOpts {
            has_hooks: true,
            cotangent_out_bytes_per_elem: Some(4),
            cotangent_vec_max_bytes: 4,
            ..GatedReadPriceOpts::default()
        };
        let gr_unvec_opts = GatedReadPriceOpts {
            has_hooks: true,
            cotangent_out_bytes_per_elem: Some(1),
            cotangent_unvectorizable: true,
            ..GatedReadPriceOpts::default()
        };
        assert_eq!(row_candidate_warps(RowPriceSpec::GatedRead(gr_spec, gr_bare_opts), 64, 256, &sm103), vec![1]);
        assert!(row_candidate_warps(RowPriceSpec::GatedRead(gr_spec, gr_bare_opts), 64, 255, &sm103).contains(&8));
        let (gr_bare_chosen, gr_bare_s) =
            resolve_row_plan_seconds(RowPriceSpec::GatedRead(gr_spec, gr_bare_opts), 512, 256, &sm103).unwrap();
        assert_eq!(gr_bare_chosen.requested_threads(), 32);
        assert_eq!(
            row_plan_seconds(RowPriceSpec::GatedRead(gr_spec, gr_bare_opts), 512, 256, &sm103).unwrap(),
            gr_bare_s,
            "unpinned row_plan_seconds must match emitted 1-warp GatedRead geometry"
        );
        // Hooked BF16 `streams_prologue` keeps 8-wide vectorization (`vec![1]`), F32 cotangent uses
        // 4-wide (`vec![1, 2]`), and non-float (`unvectorizable`) falls back to scalar (`contains(&8)`).
        assert_eq!(row_candidate_warps(RowPriceSpec::GatedRead(gr_spec, gr_hook_opts), 512, 256, &sm103), vec![1]);
        assert_eq!(row_candidate_warps(RowPriceSpec::GatedRead(gr_bwd_spec, gr_f32_cot_opts), 512, 256, &sm103), vec![1, 2]);
        let (gr_unvec_chosen, gr_unvec_s) =
            resolve_row_plan_seconds(RowPriceSpec::GatedRead(gr_bwd_spec, gr_unvec_opts), 512, 256, &sm103).unwrap();
        assert!(row_candidate_warps(RowPriceSpec::GatedRead(gr_bwd_spec, gr_unvec_opts), 512, 256, &sm103).contains(&8));
        assert_eq!(
            row_plan_seconds(RowPriceSpec::GatedRead(gr_bwd_spec, gr_unvec_opts), 512, 256, &sm103).unwrap(),
            gr_unvec_s,
            "unpinned scalar hooked GatedRead quote must match its resolved geometry ({gr_unvec_chosen:?})"
        );
        // Non-divisible `cols = 255` takes scalar fallback (`runtime_vec = 1`) and must NOT charge
        // packed cotangent registers, whereas divisible `cols = 256` charges packed registers.
        let (_, _, _, _, regs_256) =
            row_launch_work(RowPriceSpec::GatedRead(gr_bwd_spec, gr_f32_cot_opts), 512, 256, &sm103).unwrap();
        let (_, _, _, _, regs_255) =
            row_launch_work(RowPriceSpec::GatedRead(gr_bwd_spec, gr_f32_cot_opts), 512, 255, &sm103).unwrap();
        assert!(regs_256 > regs_255, "divisible cols must bill packed cotangent regs while scalar fallback does not ({regs_256} vs {regs_255})");
        assert_eq!(regs_255, 48);
        // Independent byte-traffic witness: backward BF16 `[512, 256]` (4 streams) replacing the
        // `[512, 1024]` `d_streams` store with a `[512, 256]` BF16 `Row` cotangent output saves
        // exactly `512 * 256 * (4 - 1) * 2 = 786,432 B`, while adding a `[512, 4, 256]` `Parted`
        // residual side + `Parted` BF16 output charges the exact side read (`+1,048,576 B`).
        let (bare_bwd_work, _, _, _, _) =
            row_launch_work(RowPriceSpec::GatedRead(gr_bwd_spec, gr_bare_opts), 512, 256, &sm103).unwrap();
        let elems = 512.0 * 256.0;
        assert_eq!(bare_bwd_work.device_bytes, elems * (4.0 * (4.0 + 4.0) + 2.0));
        let row_cot_prog = {
            use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype};
            let mut hb = Builder::new(4);
            let (l0, l1, l2, l3) = (
                hb.lane(0).unwrap(),
                hb.lane(1).unwrap(),
                hb.lane(2).unwrap(),
                hb.lane(3).unwrap(),
            );
            let s01 = hb.binary(Binary::Add, l0, l1).unwrap();
            let s23 = hb.binary(Binary::Add, l2, l3).unwrap();
            let sum = hb.binary(Binary::Add, s01, s23).unwrap();
            hb.output(sum, HookDtype::Bf16).unwrap();
            hb.finish().unwrap()
        };
        let row_cot_outs = [crate::codegen::rows::CollapsedHookOut::Row(
            crate::codegen::hooks::Dtype::Bf16,
        )];
        let row_cot_opts = gated_read_price_opts(
            GatedReadHooks { streams_prologue: None, cotangent: Some((&row_cot_prog, &row_cot_outs)) },
            4,
            512,
            256,
        );
        let (row_cot_work, _, _, _, _) =
            row_launch_work(RowPriceSpec::GatedRead(gr_bwd_spec, row_cot_opts), 512, 256, &sm103).unwrap();
        assert_eq!(bare_bwd_work.device_bytes - row_cot_work.device_bytes, 786_432.0);
        let parted_cot_prog = {
            use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};
            let mut hb = Builder::new(4);
            let side = hb
                .declare(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Parts(4) })
                .unwrap();
            for s in 0..4u16 {
                let sv = hb.entry(side, s).unwrap();
                let lv = hb.lane(s as u8).unwrap();
                let sum = hb.binary(Binary::Add, lv, sv).unwrap();
                hb.output(sum, HookDtype::Bf16).unwrap();
            }
            hb.finish().unwrap()
        };
        let parted_cot_outs = [CollapsedHookOut::Parted(crate::codegen::hooks::Dtype::Bf16)];
        let parted_cot_opts = gated_read_price_opts(
            GatedReadHooks {
                streams_prologue: None,
                cotangent: Some((&parted_cot_prog, &parted_cot_outs)),
            },
            4,
            512,
            256,
        );
        let (parted_cot_work, _, _, _, _) =
            row_launch_work(RowPriceSpec::GatedRead(gr_bwd_spec, parted_cot_opts), 512, 256, &sm103).unwrap();
        assert_eq!(parted_cot_work.device_bytes - bare_bwd_work.device_bytes, 1_048_576.0);

        // Blocked (`row=EACH, col=Block(128)` -> 2,048 B), broadcast (`Index::COL` -> 512 B),
        // and single-entry `Parts(4)` (reads only entry 0 -> 262,144 B) side footprint witness,
        // keeping per-element narrow conversions distinct from side footprint.
        let mixed_side_prog = {
            use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};
            let mut hb = Builder::new(4);
            let blk = hb
                .side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Block(128) })
                .unwrap();
            let col_bc = hb
                .side(HookDtype::Bf16, Index { group: false, row: Axis::Broadcast, col: Axis::EACH })
                .unwrap();
            let parts = hb
                .declare(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Parts(4) })
                .unwrap();
            let p0 = hb.entry(parts, 0).unwrap();
            let l0 = hb.lane(0).unwrap();
            let t0 = hb.binary(Binary::Add, l0, blk).unwrap();
            let t1 = hb.binary(Binary::Add, t0, col_bc).unwrap();
            let out = hb.binary(Binary::Add, t1, p0).unwrap();
            hb.output(out, HookDtype::Bf16).unwrap();
            hb.finish().unwrap()
        };
        let mixed_opts = gated_read_price_opts(
            GatedReadHooks {
                streams_prologue: None,
                cotangent: Some((&mixed_side_prog, &row_cot_outs)),
            },
            4,
            512,
            256,
        );
        // Footprint = 512*2*2 (2,048) + 1*256*2 (512) + 512*256*2 (262,144) = 264,704 B.
        assert_eq!(mixed_opts.cotangent_side_bytes, 2_048 + 512 + 262_144);
        // Conversions = 1 Row(Bf16) out + 3 BF16 side/entry reads (distinct from footprint).
        assert_eq!(mixed_opts.cotangent_narrow_convs_per_elem, 4);
        let (mixed_work, _, _, _, _) =
            row_launch_work(RowPriceSpec::GatedRead(gr_bwd_spec, mixed_opts), 512, 256, &sm103).unwrap();
        assert_eq!(mixed_work.device_bytes - row_cot_work.device_bytes, 264_704.0);
        assert_eq!(mixed_work.conversions - row_cot_work.conversions, elems * 3.0);
    }

    #[test]
    fn folded_gradients_rank_only_blocks_with_room_for_their_registers() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let options = MixedSourcesOptions {
            backward: true, last_partial: true, emit_stream: true, table_rows: 8, want_dweights: true,
        };
        let spec = RowPriceSpec::MixedSources(MixedSourcesSpec {
            target_sm: facts.target_sm, io_dtype: ReductionIoDType::Bf16,
            kind: crate::codegen::rows::plan::MixedSourcesKind::Anchored, sources: 4, scaled: true,
            has_known: true, has_valid: true, shifted: true, accurate: false, uses_pdl: true,
            threads_per_block: 0, row_width_hint: 512,
        }, options);
        let selected = cheapest_row_spec(spec, 32, 512, &facts).unwrap();
        let key = row_plan_rank_key(selected, 32, 512, &facts).unwrap();
        let registers = mixed_sources_est_regs(options);
        assert!(selected.requested_threads() * registers <= facts.block_registers);
        for warps in row_candidate_warps(spec, 32, 512, &facts) {
            let threads = warps * 32;
            if registers * threads <= facts.block_registers {
                assert!(key <= row_plan_rank_key(spec.with_threads(threads), 32, 512, &facts).unwrap());
            }
        }
    }

    #[test]
    fn rows_quote_honors_physics_floor_and_sinkhorn_checkpoints_reduce_work() {
        assert!(rime_facts::quote::shipped().gbdt_active_for(Some("gh200"), Some("rows")));
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let swiglu = RowPriceSpec::Swiglu(swiglu_spec(TargetSm::Sm90a, 8192, false));
        let chosen = cheapest_row_spec(swiglu, 4096, 8192, &h100).unwrap();
        let price = row_plan_seconds(chosen, 4096, 8192, &h100).unwrap();
        let (work, programs, threads, shared, live_regs) = row_launch_work(chosen, 4096, 8192, &h100).unwrap();
        let resident = rows_resident(&h100, threads, shared, live_regs).unwrap();
        let launch = LaunchFeatureInput {
            work,
            programs: programs.unsigned_abs(),
            resident: resident.unsigned_abs(),
            warps: f64::from(threads) / 32.0,
            live_regs: f64::from(live_regs),
            shared_bytes_cta: shared.into(),
            wave_slots: None,
        };
        let sku = pricing_sku(TargetSm::Sm90a).unwrap();
        let (physics, _) =
            rime_facts::gbdt::extract_residual_features(sku, std::slice::from_ref(&launch), Some(price), None).unwrap();
        assert!(price >= physics, "quote {price} fell below {sku} physics floor {physics}");
        let (gh200_phys, _) =
            rime_facts::gbdt::extract_residual_features("gh200", std::slice::from_ref(&launch), Some(price), None)
                .unwrap();
        let gh200_quote = quote("gh200", "rows", &[launch], price).unwrap();
        assert!(gh200_quote >= gh200_phys, "gh200 quote {gh200_quote} < {gh200_phys}");

        // Tight SMEM Sinkhorn backward: fewer warps keep more checkpoints and do less recomputation.
        let mut tight = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        tight.max_smem_bytes = 98_304;
        let sink = RowPriceSpec::Sinkhorn(SinkhornSpec {
            target_sm: TargetSm::Sm80,
            io_dtype: ReductionIoDType::F32,
            dim: 8,
            iters: 20,
            backward: true,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
        });
        let (w_one_warp, ..) = row_launch_work(sink.with_threads(32), 1024, 64, &tight).unwrap();
        let (w_two_warps, ..) = row_launch_work(sink.with_threads(64), 1024, 64, &tight).unwrap();
        assert!(w_one_warp.operations < w_two_warps.operations);
        let best_sink = cheapest_row_spec(sink, 1024, 64, &tight).unwrap();
        assert!(row_plan_seconds(best_sink, 1024, 64, &tight).unwrap().is_finite());

        // Shared O(1) `sinkhorn_replay_rounds` matches exact round-by-round replay sums and
        // register-resident backward prices `kept + (iters - 1)` SMEM matrix transfers (e.g. 7 + 19 = 26).
        for &(iters, kept, stride) in &[
            (1u32, 0u32, 1u32),
            (20, 0, 19),
            (20, 1, 19),
            (20, 7, 3),
            (20, 10, 2),
            (20, 19, 1),
            (13, 3, 5),
        ] {
            let expected: u64 = if iters <= 1 {
                0
            } else {
                let s = u64::from(stride.max(1));
                (0..u64::from(iters - 1))
                    .map(|t| if kept == 0 { t } else { t % s })
                    .sum()
            };
            assert_eq!(sinkhorn_replay_rounds(iters, kept, stride), expected);
        }
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let sink_h4_spec = SinkhornSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            dim: 4,
            iters: 20,
            backward: true,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 128,
        };
        let sink_h4_plan = validate_sinkhorn_spec(sink_h4_spec, b200).unwrap();
        assert!(sink_h4_plan.working_in_regs && sink_h4_plan.kept_checkpoints == 7);
        let (w_h4, ..) =
            row_launch_work(RowPriceSpec::Sinkhorn(sink_h4_spec), 1024, 16, &b200).unwrap();
        assert_eq!(w_h4.shared_bytes, 1024.0 * 16.0 * 4.0 * f64::from(7 + 19));
        // B200 with a 64 KiB opt-in per-block cap still has 228 KiB/SM: a 56 KiB CTA fits 3 CTAs/SM.
        let mut b200_opt64 = b200;
        b200_opt64.max_smem_bytes = 65_536;
        let opt64_plan = validate_sinkhorn_spec(sink_h4_spec, b200_opt64).unwrap();
        assert!(opt64_plan.smem_bytes <= 65_536);
        let (_, _, opt64_threads, opt64_smem, opt64_regs) =
            row_launch_work(RowPriceSpec::Sinkhorn(sink_h4_spec), 1024, 16, &b200_opt64).unwrap();
        assert_eq!(rows_resident(&b200_opt64, opt64_threads, opt64_smem, opt64_regs).unwrap(), 3);

        // Narrow head-dim gated RMSNorm (H100 [133120, 128] BF16) must use multi-warp zero-SMEM
        // warp-per-row (2..16 warps/CTA, never 1-warp 50%-occ CTAs or 1024t), and narrow backward
        // must pick multi-warp WPR (2..8 warps/CTA).
        let narrow_gated = RowNormSpec {
            gate_form: crate::codegen::rows::plan::GateForm::GateAfter,
            row_width_hint: 128,
            ..rms_norm_spec(TargetSm::Sm90a, 128)
        };
        let fwd_narrow = cheapest_row_spec(
            RowPriceSpec::RowNorm {
                spec: narrow_gated,
                backward: false,
                fixed_ctas: None,
                opts: RowNormPriceOpts::default(),
            },
            133_120,
            128,
            &h100,
        )
        .unwrap();
        let fwd_threads = fwd_narrow.requested_threads();
        assert!(
            (64..=512).contains(&fwd_threads),
            "narrow 128-col gated RMSNorm must pick multi-warp WPR (2..16 warps/CTA), got {fwd_threads}"
        );
        let (_, fwd_progs, _, fwd_smem, fwd_regs) =
            row_launch_work(fwd_narrow, 133_120, 128, &h100).unwrap();
        assert_eq!(fwd_smem, 0);
        assert!(fwd_regs > 0);
        assert_eq!(fwd_progs, i64::from(133_120u32.div_ceil(fwd_threads / 32)));

        // High-row QK-norm (`q [270336, 128]`, `k [67584, 128]` BF16) must pack 16 warps/CTA
        // (512t, 100% occupancy) on B300/H100/A10 instead of launching 50%-occ 32-thread CTAs,
        // while tiny decode grids (`[32, 128]`) keep 1 warp/CTA to spread across SMs.
        for sm in [TargetSm::Sm103a, TargetSm::Sm90a, TargetSm::Sm86] {
            let sm_facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let qk_spec = RowPriceSpec::RowNorm {
                spec: rms_norm_spec(sm, 128),
                backward: false,
                fixed_ctas: None,
                opts: RowNormPriceOpts::default(),
            };
            for rows in [270_336u32, 67_584] {
                let chosen = cheapest_row_spec(qk_spec, rows, 128, &sm_facts).unwrap();
                let tpb = chosen.requested_threads();
                assert_eq!(tpb, 512, "{sm:?} rows={rows} QK-norm must pack 16 warps/CTA, got {tpb}");
                let (_, progs, _, smem, regs) = row_launch_work(chosen, rows, 128, &sm_facts).unwrap();
                let occ = rows_resident(&sm_facts, tpb, smem, regs).unwrap() * i64::from(tpb);
                assert_eq!(occ, i64::from(sm_facts.resident_threads), "{sm:?} rows={rows} must hit 100% occ");
                assert_eq!(progs, i64::from(rows.div_ceil(16)));
            }
            let decode = cheapest_row_spec(qk_spec, 32, 128, &sm_facts).unwrap();
            assert_eq!(decode.requested_threads(), 32, "{sm:?} 32-row decode must keep 1 warp/CTA");
            // Even when the planner default (`64t` for `cols=256`) is eligible, largest-first tie
            // breaking packs 16 warps/CTA to minimize CTA dispatch count.
            let qk256 = RowPriceSpec::RowNorm {
                spec: rms_norm_spec(sm, 256),
                backward: false,
                fixed_ctas: None,
                opts: RowNormPriceOpts::default(),
            };
            assert_eq!(
                cheapest_row_spec(qk256, 32_768, 256, &sm_facts).unwrap().requested_threads(),
                512,
                "{sm:?} 256-col WPR must break ties toward 512t even when default 64t is eligible"
            );
        }

        let bwd_narrow = cheapest_row_spec(
            RowPriceSpec::RowNorm {
                spec: narrow_gated,
                backward: true,
                fixed_ctas: Some(528),
                opts: RowNormPriceOpts::default(),
            },
            32_768,
            128,
            &h100,
        )
        .unwrap();
        let bwd_threads = bwd_narrow.requested_threads();
        assert!(
            (64..=256).contains(&bwd_threads),
            "narrow 128-col gated RMSNorm bwd on 528 CTAs must pick multi-warp wpr (2..8 warps/CTA), got {bwd_threads}"
        );
    }

    #[test]
    fn rank_cache_evicts_incrementally_and_deduplicates_concurrent_misses() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. Incremental clock eviction retains hot keys instead of flushing the entire cache.
        let cache: RankCache<u32, u32> = RankCache::new(3);
        let calls = AtomicUsize::new(0);
        for k in 0..3 {
            let v = cache
                .get_or_try_insert_with(k, || -> Result<u32, ()> {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(k * 10)
                })
                .unwrap();
            assert_eq!(*v, k * 10);
        }
        // Touch key 0 so it stays hot across eviction; insert key 3 to evict only one cold slot.
        assert_eq!(*cache.get_or_try_insert_with(0, || -> Result<u32, ()> { panic!("should hit") }).unwrap(), 0);
        assert_eq!(
            *cache
                .get_or_try_insert_with(3, || -> Result<u32, ()> {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(30)
                })
                .unwrap(),
            30
        );
        assert_eq!(*cache.get_or_try_insert_with(0, || -> Result<u32, ()> { panic!("hot key 0 evicted") }).unwrap(), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 4);

        // 2. Concurrent misses for the same key run `compute` once and share the result.
        let shared = Arc::new(RankCache::<u32, u32>::new(8));
        let start = Arc::new(Barrier::new(4));
        let compute_calls = Arc::new(AtomicUsize::new(0));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let c = Arc::clone(&shared);
                let b = Arc::clone(&start);
                let n = Arc::clone(&compute_calls);
                std::thread::spawn(move || {
                    b.wait();
                    c.get_or_try_insert_with(7, || -> Result<u32, ()> {
                        n.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        Ok(77)
                    })
                    .unwrap()
                })
            })
            .collect();
        for h in handles {
            assert_eq!(*h.join().unwrap(), 77);
        }
        assert_eq!(compute_calls.load(Ordering::SeqCst), 1);

        // 3. Error releases `in_flight` cleanly so a subsequent caller succeeds.
        assert!(shared.get_or_try_insert_with(9, || Err::<u32, &'static str>("transient")).is_err());
        assert_eq!(*shared.get_or_try_insert_with(9, || Ok::<u32, ()>(99)).unwrap(), 99);
    }

    #[test]
    fn pinned_tile_caps_stages_before_deriving_plan_and_ranks_backward_tiles() {
        let sm100 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let base = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            dtype: MmaDType::Bf16,
            batch: 2,
            seq_q: 2048,
            seq_kv: 2048,
            num_q_heads: 16,
            num_kv_heads: 16,
            head_dim: 128,
            value_dim: 128,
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
            makes: crate::codegen::attention::plan::GRADIENTS_MADE,
            split_grads: false,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 1,
        };

        // Pinned SM100 BF16 128x128 D=192 window=1 requesting 3 stages must cap stages to 1
        // before derive_attention_plan rather than refusing SMEM at 3 stages.
        let win1 = AttentionPlanRequest {
            num_q_heads: 8,
            num_kv_heads: 8,
            head_dim: 192,
            value_dim: 192,
            mask: AttentionMask::SlidingWindow { window_size: 1 },
            requested_block_q: 128,
            requested_block_kv: 128,
            requested_stages: 3,
            ..base
        };
        let (_, win1_plan) = cheapest_attention_request_with_admit(win1, (1, 1), &sm100, |_| Ok(())).unwrap();
        assert_eq!((win1_plan.block_q, win1_plan.block_kv, win1_plan.stages), (128, 128, 1));
        assert!(win1_plan.smem_bytes <= sm100.max_smem_bytes);

        // Hopper backward ranks non-square 64x128 alongside 64x64 and selects a valid plan.
        let h100_bwd = AttentionPlanRequest { kind: AttentionScheduleKind::PrefillBackward, ..base };
        let (h100_chosen, h100_plan) =
            cheapest_attention_request_with_admit(h100_bwd, (1, 1), &sm90, |_| Ok(())).unwrap();
        assert_eq!(h100_plan.block_q, 64);
        assert!(matches!(h100_plan.block_kv, 64 | 128));
        assert!(attention_plan_seconds(&h100_chosen, &h100_plan, &sm90).unwrap().is_some());

        // Hopper wide-head (`D=Dv=256`, 64x64) two-walk pricing agrees with `bwd::hopper_bwd_two_walk_wide`:
        // spans+dropout triggers two sequential walks (`2x S`, `2x` chain barriers/copies), strictly raising
        // work, analytic seconds, and the CM02 quote over bare `(false, false)` (tested on two-pass `dKV`
        // where `dQ` TMA `bulk_reductions` at 11.8 B/clk/SM do not mask the tensor/L2 roofline).
        let wide_h100 = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            head_dim: 256,
            value_dim: 256,
            requested_block_q: 64,
            requested_block_kv: 64,
            makes: crate::codegen::attention::BackwardMakes { query_grads: false, adds_query_grads: false, ..base.makes },
            ..base
        };
        let wide_plan = derive_attention_plan(wide_h100, sm90).unwrap();
        let bare_surf = AttentionCostSurface::default();
        let both_surf = AttentionCostSurface { has_spans: true, has_dropout: true, ..AttentionCostSurface::default() };
        let (w_bare, g_bare, _) =
            attention_launch_geometry_with_grid(&wide_h100, &wide_plan, (1, 1), bare_surf, &sm90).unwrap().remove(0);
        let (w_both, g_both, _) =
            attention_launch_geometry_with_grid(&wide_h100, &wide_plan, (1, 1), both_surf, &sm90).unwrap().remove(0);
        assert!(w_both.flops > w_bare.flops && w_both.operations > w_bare.operations);
        assert_eq!(w_both.exponentials, 2.0 * w_bare.exponentials);
        // Hopper `two_walk_wide` holds K+V in SMEM across both walks and repeats Q+dO ring loads plus LSE/D/tail stats:
        // 528 causal tiles × 32 heads × 64 rows × ((256 + 256) BF16 × 2 B + 3 FP32 × 4 B) = 1,120,272,384 B (zero extra held KV).
        assert_eq!(w_both.l2_bytes - w_bare.l2_bytes, 1_107_296_256.0 + 12_976_128.0);
        // `bare_surf` uses L2-bounded `[11, 11, 10]` causal head-band remap (`194 / 8 = 24.25` barriers/wave
        // across 8 waves on 132 SMs), whereas `both_surf` (`has_spans`) disables causal remap (`2 * 32.0 = 64.0`).
        assert_eq!((w_bare.chains[0].barriers, w_both.chains[0].barriers), (24.25, 64.0));
        let target_sm90 = priced_target(&sm90).unwrap();
        let a_bare = launch_seconds(&w_bare, g_bare.0, &target_sm90, g_bare.1, f64::from(g_bare.2) / 32.0, None);
        let a_both = launch_seconds(&w_both, g_both.0, &target_sm90, g_both.1, f64::from(g_both.2) / 32.0, None);
        assert!(a_both > a_bare, "Hopper two_walk_wide analytic seconds must exceed single-walk ({a_both} vs {a_bare})");
        let t_bare = attention_plan_seconds_with_surface(&wide_h100, &wide_plan, (1, 1), bare_surf, &sm90)
            .unwrap()
            .unwrap();
        let t_both = attention_plan_seconds_with_surface(&wide_h100, &wide_plan, (1, 1), both_surf, &sm90)
            .unwrap()
            .unwrap();
        assert!(t_both != t_bare && t_both > 0.0 && t_bare > 0.0);

        // FP32 `precision="highest"` (`split_products = true`) charges `SPLIT_PRODUCT_TERMS.len()`x MMAs + split/add
        // ALU work across forward, one-pass backward, and stationary-dQ backward (and separates rank cache entries).
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let high_surf = AttentionCostSurface { split_products: true, ..AttentionCostSurface::default() };
        let mult = crate::codegen::attention::SPLIT_PRODUCT_TERMS.len() as f64;
        for (tag, req) in [
            (
                "fwd",
                AttentionPlanRequest {
                    kind: AttentionScheduleKind::PrefillForward,
                    dtype: MmaDType::Tf32,
                    head_dim: 64,
                    value_dim: 64,
                    requested_block_q: 64,
                    requested_block_kv: 64,
                    ..base
                },
            ),
            (
                "bwd_1pass",
                AttentionPlanRequest {
                    kind: AttentionScheduleKind::PrefillBackward,
                    dtype: MmaDType::Tf32,
                    head_dim: 64,
                    value_dim: 64,
                    requested_block_q: 32,
                    requested_block_kv: 32,
                    ..base
                },
            ),
            (
                "bwd_dq",
                AttentionPlanRequest {
                    kind: AttentionScheduleKind::PrefillBackward,
                    dtype: MmaDType::Tf32,
                    head_dim: 64,
                    value_dim: 64,
                    requested_block_q: 32,
                    requested_block_kv: 32,
                    makes: crate::codegen::attention::plan::BackwardMakes {
                        key_grads: false,
                        query_grads: true,
                        bias_grads: false,
                        delta_of_output: false,
                        adds_query_grads: false,
                        ordered_band: false,
                    },
                    ..base
                },
            ),
        ] {
            let plan = derive_attention_plan(req, sm80).unwrap();
            let (w_tf, g_tf, _) = attention_launch_geometry_with_grid(&req, &plan, (1, 1), bare_surf, &sm80).unwrap().remove(0);
            let (w_hi, g_hi, _) = attention_launch_geometry_with_grid(&req, &plan, (1, 1), high_surf, &sm80).unwrap().remove(0);
            assert_eq!(w_hi.flops, mult * w_tf.flops, "{tag}: split_products flops must scale by SPLIT_PRODUCT_TERMS");
            assert_eq!(
                w_hi.chains[0].products,
                mult * w_tf.chains[0].products,
                "{tag}: split_products chain products must scale by SPLIT_PRODUCT_TERMS"
            );
            assert!(w_hi.operations > w_tf.operations, "{tag}: split_products must charge split/add ALU ops");
            let target_sm80 = priced_target(&sm80).unwrap();
            let a_tf = launch_seconds(&w_tf, g_tf.0, &target_sm80, g_tf.1, f64::from(g_tf.2) / 32.0, None);
            let a_hi = launch_seconds(&w_hi, g_hi.0, &target_sm80, g_hi.1, f64::from(g_hi.2) / 32.0, None);
            assert!(a_hi > a_tf, "{tag}: split_products analytic time must exceed default TF32 ({a_hi} vs {a_tf})");
        }

        // Hopper `D=256` forward overlapped schedules (`64x64 st=3` and `128x64 st=2` `values_ring` ping-pong)
        // execute consumer warpgroups in parallel and overlap `PV` behind `QK`+softmax, giving strictly shorter
        // serial chain columns and pipelined ring copies vs unoverlapped `64x128 st=1`.
        let h100_d256_fwd = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            dtype: MmaDType::Bf16,
            mask: AttentionMask::Causal,
            batch: 2,
            seq_q: 1024,
            seq_kv: 1024,
            head_dim: 256,
            value_dim: 256,
            num_q_heads: 8,
            num_kv_heads: 2,
            ..base
        };
        let p_st1 = derive_attention_plan(
            AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 128, requested_stages: 1, ..h100_d256_fwd },
            sm90,
        )
        .unwrap();
        let p_st3 = derive_attention_plan(
            AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 64, requested_stages: 3, ..h100_d256_fwd },
            sm90,
        )
        .unwrap();
        let p_pp2 = derive_attention_plan(
            AttentionPlanRequest { requested_block_q: 128, requested_block_kv: 64, requested_stages: 2, ..h100_d256_fwd },
            sm90,
        )
        .unwrap();
        let (w_st1, _, _) = attention_launch_geometry_with_grid(&h100_d256_fwd, &p_st1, (1, 1), bare_surf, &sm90).unwrap().remove(0);
        let (w_st3, _, _) = attention_launch_geometry_with_grid(&h100_d256_fwd, &p_st3, (1, 1), bare_surf, &sm90).unwrap().remove(0);
        let (w_pp2, _, _) = attention_launch_geometry_with_grid(&h100_d256_fwd, &p_pp2, (1, 1), bare_surf, &sm90).unwrap().remove(0);
        assert!(w_st1.chains[0].whole_copies > 0.0 && w_st3.chains[0].copies > 0.0 && w_pp2.chains[0].copies > 0.0);
        assert!(w_st3.chains[0].columns < w_st1.chains[0].columns);
        // Under global longest-first causal scheduling: `w_pp2` (`128` CTAs on 132 SMs -> 1 wave) has
        // 16 barriers/wave (16 total), while `w_st3` (`256` CTAs -> 2 waves: 16 and 8) averages 12 barriers/wave (24 total).
        assert_eq!(w_pp2.chains[0].barriers, 16.0);
        assert_eq!(w_st3.chains[0].barriers, 12.0);

        // Narrow forward output (`bf16` vs `f32`) halves O output bytes and adds narrow-store conversions.
        let narrow_surf = AttentionCostSurface { narrow_output: true, ..bare_surf };
        let (w_narrow, _, _) =
            attention_launch_geometry_with_grid(&h100_d256_fwd, &p_st3, (1, 1), narrow_surf, &sm90).unwrap().remove(0);
        let saved_o_bytes = 2.0 * 1024.0 * 8.0 * 256.0 * 2.0;
        assert_eq!(w_st3.device_bytes - w_narrow.device_bytes, saved_o_bytes);
        assert_eq!(w_st3.l2_bytes - w_narrow.l2_bytes, saved_o_bytes);
        assert_eq!(w_narrow.conversions - w_st3.conversions, 2.0 * 1024.0 * 8.0 * 256.0 / 2.0);

        // `gqa_splits > 1` returns both `[zero_dkv, bwd]` launches directly from `attention_launch_geometry_with_grid`.
        let gqa_bwd = AttentionPlanRequest { num_q_heads: 8, num_kv_heads: 2, ..wide_h100 };
        let gqa_plan = derive_attention_plan(gqa_bwd, sm90).unwrap();
        let (w_gqa1, _, _) =
            attention_launch_geometry_with_grid(&gqa_bwd, &gqa_plan, (1, 1), bare_surf, &sm90).unwrap().remove(0);
        let split_launches = attention_launch_geometry_with_grid(
            &gqa_bwd,
            &gqa_plan,
            (1, 1),
            AttentionCostSurface { gqa_splits: 2, ..bare_surf },
            &sm90,
        )
        .unwrap();
        assert_eq!(split_launches.len(), 2);
        let expected_zero_bytes = f64::from(gqa_bwd.seq_kv) * f64::from(gqa_bwd.head_dim + gqa_bwd.value_dim)
            * 4.0 * f64::from(gqa_bwd.batch * gqa_bwd.num_kv_heads);
        assert_eq!(split_launches[0].0.device_bytes, expected_zero_bytes);
        assert_eq!(split_launches[1].0.device_bytes, w_gqa1.device_bytes);

        // Blackwell backward ranks 128x128 / 128x64 / 64x128 tiles.
        let b200_bwd = AttentionPlanRequest { kind: AttentionScheduleKind::PrefillBackward, ..base };
        let (b200_chosen, b200_plan) =
            cheapest_attention_request_with_admit(b200_bwd, (1, 1), &sm100, |_| Ok(())).unwrap();
        assert!(matches!(b200_plan.block_q, 64 | 128));
        assert!(matches!(b200_plan.block_kv, 64 | 128));
        assert!(attention_plan_seconds(&b200_chosen, &b200_plan, &sm100).unwrap().is_some());

        // CM02 decode tile/stage ranking picks 2-CTA/SM 64x64 for Sq=1 decode and 256x64 for Sq=64 admission.
        let dec_sq1 = crate::codegen::attention::tests::decode_plan_req(
            AttentionScheduleKind::DecodeDirect,
            256,
            1,
            1280,
            32,
            8,
            128,
            64,
            AttentionMask::Full,
            1,
        );
        let dec_surf = AttentionCostSurface {
            narrow_output: true,
            persistent_decode: true,
            ..AttentionCostSurface::default()
        };
        let p_sq1 = cheapest_decode_attention_plan(dec_sq1, dec_surf, &sm100).unwrap();
        assert_eq!((p_sq1.block_q, p_sq1.block_kv, p_sq1.stages), (64, 64, 3));
        assert!(p_sq1.smem_bytes <= sm100.max_smem_bytes / 2, "decode ranking must keep 2-CTA/SM occupancy on B200");
        let dec_sq64 = AttentionPlanRequest { batch: 64, seq_q: 64, ..dec_sq1 };
        let p_sq64 = cheapest_decode_attention_plan(dec_sq64, dec_surf, &sm100).unwrap();
        assert_eq!(p_sq64.block_q, 256, "dec_sq64 chose {}x{} st={}", p_sq64.block_q, p_sq64.block_kv, p_sq64.stages);
    }

    #[test]
    fn missing_decode_measurements_preserve_analytic_selection() {
        use rime_facts::online_cal::NodeSiliconProfile;
        let device = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let surface = AttentionCostSurface {
            narrow_output: true, persistent_decode: true, ..Default::default()
        };
        let profile = NodeSiliconProfile::catalog("b200").unwrap();
        let calibrated = PlanningContext::new(profile.clone(), None);
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        let unavailable = PlanningContext::new(profile, Some((
            std::num::NonZeroUsize::new(4).unwrap(),
            std::sync::Arc::new(move |choices| {
                seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(vec![None; choices.len()])
            }),
        )));
        for (batch, queries) in [(256, 1), (64, 64), (16, 8)] {
            let req = crate::codegen::attention::tests::decode_plan_req(
                AttentionScheduleKind::DecodeDirect, batch, queries, 1280, 32, 8, 128, 64, AttentionMask::Full, 1,
            );
            let choose = || {
                let prices = AttentionPrices::default();
                let plan = prices.decode(req, surface, &device).unwrap();
                let price = prices.posterior(&req, &plan, (1, 1), surface).unwrap_or_else(||
                    attention_analytic_seconds_with_grid(&req, &plan, (1, 1), surface, &device).unwrap().unwrap());
                (plan, price)
            };
            let expected = calibrated.run(choose);
            let actual = unavailable.run(choose);
            assert_eq!(actual.0, expected.0);
            assert_eq!(actual.1, expected.1);
        }
        assert!(calls.load(std::sync::atomic::Ordering::Relaxed) > 0);
    }

    #[test]
    fn row_posterior_is_scoped_to_the_resolved_operation() {
        use rime_facts::online_cal::{NodeSiliconProfile, OracleTiming};
        let device = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let spec = RowPriceSpec::Swiglu(swiglu_spec(device.target_sm, 2560, false));
        let profile = NodeSiliconProfile::catalog("h100").unwrap();
        let clock = profile.spec_clock_mhz();
        let timed = PlanningContext::new(profile, Some((
            std::num::NonZeroUsize::new(2).unwrap(),
            std::sync::Arc::new(move |options| {
                assert_eq!(options.len(), 2);
                Ok([99_000_000, 1_980_000].map(|cycles| Some(OracleTiming {
                    cycles, sim_clock_mhz: clock, log_sigma: 0.001,
                })).to_vec())
            }),
        )));
        let price = |s| row_plan_seconds(s, 4096, 2560, &device).unwrap();
        let choice = timed.run(|| cheapest_row_spec(spec, 4096, 2560, &device).unwrap());
        let posterior = timed.run(|| price(choice));
        let backward = RowPriceSpec::Swiglu(swiglu_spec(device.target_sm, 2560, true))
            .with_threads(choice.requested_threads());
        assert!((0.0009..0.0011).contains(&posterior), "posterior {posterior}");
        assert!(price(choice) < posterior);
        assert!(timed.run(|| price(backward)) < posterior);
    }

    #[test]
    fn bshd_and_bhsd_backward_quotes_and_walk_direction_agree() {
        use crate::codegen::attention::plan::{BackwardMakes, GRADIENTS_MADE, backward_walks_keys};
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm100 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        // Equivalent 32Q:8KV (B=2) problems in BHSD (batch=16, q=4, kv=1, grid_z=(1,1)) vs
        // BSHD (batch=2, q=1, kv=1, grid_z=(32,8)), across full, sliding-window, one-pass dq_only, and BackwardDq.
        let one_pass_dq_only = BackwardMakes {
            key_grads: false,
            query_grads: true,
            bias_grads: false,
            delta_of_output: false,
            adds_query_grads: true,
            ordered_band: false,
        };
        let stationary_dq = BackwardMakes {
            key_grads: false,
            query_grads: true,
            bias_grads: false,
            delta_of_output: false,
            adds_query_grads: false,
            ordered_band: false,
        };
        assert!(!backward_walks_keys(true, one_pass_dq_only));
        assert!(backward_walks_keys(true, stationary_dq));

        for facts in [sm90, sm100] {
            for (mask, makes) in [
                (AttentionMask::Causal, GRADIENTS_MADE),
                (AttentionMask::SlidingWindow { window_size: 1 }, GRADIENTS_MADE),
                (AttentionMask::Causal, one_pass_dq_only),
                (AttentionMask::Causal, stationary_dq),
            ] {
                let bhsd = AttentionPlanRequest {
                    kind: AttentionScheduleKind::PrefillBackward,
                    dtype: MmaDType::Bf16,
                    batch: 16,
                    seq_q: 2048,
                    seq_kv: 2048,
                    num_q_heads: 4,
                    num_kv_heads: 1,
                    head_dim: 128,
                    value_dim: 128,
                    page_size: 0,
                    mask,
                    softcap: false,
                    has_sinks: false,
                    has_doc_ids: false,
                    accurate: false,
                    uses_pdl: false,
                    requested_block_q: 64,
                    requested_block_kv: 64,
                    requested_stages: 0,
                    requested_splits: 1,
                    keeps_probabilities: false,
                    staged_key_bytes: 0,
                    values_in_key: false,
                    makes,
                    split_grads: false,
                };
                let bshd = AttentionPlanRequest { batch: 2, num_q_heads: 1, num_kv_heads: 1, ..bhsd };
                let p_bhsd = effective_attention_plan(bhsd, (1, 1), AttentionCostSurface::default(), facts).unwrap();
                let p_bshd = effective_attention_plan(bshd, (32, 8), AttentionCostSurface::default(), facts).unwrap();
                assert_eq!(
                    (p_bhsd.block_q, p_bhsd.block_kv, p_bhsd.stages, p_bhsd.threads_per_block, p_bhsd.smem_bytes),
                    (p_bshd.block_q, p_bshd.block_kv, p_bshd.stages, p_bshd.threads_per_block, p_bshd.smem_bytes),
                    "BHSD vs BSHD plan mismatch for {:?} {mask:?} {makes:?}",
                    facts.target_sm
                );
                let k_bhsd = attention_plan_rank_key_with_grid(&bhsd, &p_bhsd, (1, 1), AttentionCostSurface::default(), &facts).unwrap().unwrap();
                let k_bshd = attention_plan_rank_key_with_grid(&bshd, &p_bshd, (32, 8), AttentionCostSurface::default(), &facts).unwrap().unwrap();
                assert_eq!(
                    k_bhsd.to_bits(),
                    k_bshd.to_bits(),
                    "BHSD vs BSHD rank key diverged for {:?} {mask:?} {makes:?}: {k_bhsd} vs {k_bshd}",
                    facts.target_sm
                );
            }
            // Sliding window=1 with 32Q:8KV (gqa=4): backward query-walk sees up to 4 tiles per key block, so BSHD
            // must NOT cap stages to 1 (as gqa=1 would).
            let sw_bshd = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillBackward,
                dtype: MmaDType::Bf16,
                batch: 2,
                seq_q: 2048,
                seq_kv: 2048,
                num_q_heads: 1,
                num_kv_heads: 1,
                head_dim: 128,
                value_dim: 128,
                page_size: 0,
                mask: AttentionMask::SlidingWindow { window_size: 1 },
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 64,
                requested_block_kv: 64,
                requested_stages: 2,
                requested_splits: 1,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            };
            let sw_plan = effective_attention_plan(sw_bshd, (32, 8), AttentionCostSurface::default(), facts).unwrap();
            // Sliding-window `window=1` with `gqa_ratio=4, gqa_splits=4` walks only 1 tile per CTA -> stages capped to 1.
            let sw_split = effective_attention_plan(
                sw_bshd,
                (32, 8),
                AttentionCostSurface { gqa_splits: 4, ..AttentionCostSurface::default() },
                facts,
            )
            .unwrap();
            assert_eq!(sw_split.stages, 1);
            assert_eq!(sw_plan.stages, 2, "BSHD 32:8 window=1 backward must keep 2 stages (gqa=4 -> cap>=4)");
        }

        // Planner sizes stationary BackwardDq (`walks_keys=true`) with its real walk resources:
        // on Hopper 64x128 non-wide, BackwardDq uses 1 consumer WG (256 threads) vs 2 KV-split consumer WGs (384).
        let base_dq = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            dtype: MmaDType::Bf16,
            batch: 1,
            seq_q: 2048,
            seq_kv: 2048,
            num_q_heads: 8,
            num_kv_heads: 8,
            head_dim: 128,
            value_dim: 128,
            page_size: 0,
            mask: AttentionMask::Causal,
            softcap: false,
            has_sinks: false,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: false,
            requested_block_q: 64,
            requested_block_kv: 128,
            requested_stages: 2,
            requested_splits: 1,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: stationary_dq,
            split_grads: false,
        };
        let p_stat = derive_attention_plan(base_dq, sm90).unwrap();
        let p_one = derive_attention_plan(AttentionPlanRequest { makes: one_pass_dq_only, ..base_dq }, sm90).unwrap();
        assert_eq!(p_stat.threads_per_block, 256);
        assert_eq!(p_one.threads_per_block, 384);
        // On Blackwell 64x64 D=256, BackwardDq requires walk_columns = 256 + 2*64 = 384 -> 512 TMEM cols (not 128).
        let bw_dq = derive_attention_plan(
            AttentionPlanRequest {
                head_dim: 256,
                value_dim: 256,
                requested_block_q: 64,
                requested_block_kv: 64,
                requested_stages: 1,
                ..base_dq
            },
            sm100,
        )
        .unwrap();
        assert_eq!(bw_dq.tmem_columns, 512);
    }

    #[test]
    fn non_tma_sm86_prices_nonzero_a_rows_and_chain_bytes() {
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let req = request(256, 256, 512);
        let plan = derive_gemm_plan(req, sm86).unwrap();
        assert!(!plan.uses_tma && !plan.b_uses_tma, "expected non-TMA plan on sm86: {plan:?}");
        assert_eq!(
            crate::codegen::gemm::persistent::dense_a_box_rows(&req, &plan),
            plan.tile_m,
            "non-TMA plan must preserve physical A tile_m rows"
        );
        let work = gemm_work(&req, &plan, &sm86, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap();
        let chain = gemm_chains(&req, &plan, sm86.family, GemmReads::NONE, DrainMode::default(), false).unwrap()[0];
        let tiles_m = f64::from(req.m.div_ceil(plan.tile_m));
        let tiles_n = f64::from(req.n.div_ceil(plan.tile_n));
        let steps = tiles_m * tiles_n * f64::from(req.k / plan.tile_k);
        let result = f64::from(req.m) * f64::from(req.n) * 2.0;
        let b_only_l2 = steps * f64::from(plan.tile_n) * f64::from(plan.tile_k) * 2.0 + result;
        let expected_ab_l2 =
            steps * f64::from(plan.tile_m + plan.tile_n) * f64::from(plan.tile_k) * 2.0 + result;
        assert!(
            (work.l2_bytes - expected_ab_l2).abs() < 1.0 && work.l2_bytes > b_only_l2,
            "non-TMA sm86 must price both A and B L2 traffic: got {}, expected {}",
            work.l2_bytes,
            expected_ab_l2,
        );
        let expected_copy = f64::from(req.k / plan.tile_k)
            * f64::from(plan.tile_m + plan.tile_n)
            * f64::from(plan.tile_k)
            * 2.0;
        assert!(
            (chain.copy_bytes - expected_copy).abs() < 1.0,
            "non-TMA sm86 must price both A and B chain copy bytes: got {}, expected {}",
            chain.copy_bytes,
            expected_copy,
        );

        // Dense split-K divides K tiles across splits per CTA (`ring.rs:1788-91`): 4 splits over
        // 4 K-tiles gives 1 copy/product step per CTA (`whole_copies = 1`, `copies = 0`), while
        // `gemm_work` retains whole-launch work across all 4 K-tiles.
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let split_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            persistent: false,
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 64,
            requested_splits: 4,
            ..request(128, 128, 256)
        };
        let split_plan = derive_gemm_plan(split_req, b200).unwrap();
        assert_eq!(split_plan.splits, 4);
        assert!(split_plan.stages > 1);
        let split_chain = gemm_chains(&split_req, &split_plan, b200.family, GemmReads::NONE, DrainMode::default(), false).unwrap()[0];
        assert_eq!(split_chain.products, 1.0);
        assert_eq!(split_chain.copies, 0.0);
        assert_eq!(split_chain.whole_copies, 1.0);
        let split_work = gemm_work(&split_req, &split_plan, &b200, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [4, 1]).unwrap();
        assert_eq!(split_work.flops, 2.0 * 128.0 * 128.0 * 256.0);
    }

    #[test]
    fn hopper_wide_rms_prologue_prices_dearer_than_bare_tma_plus_rmsnorm() {
        use crate::codegen::gemm::grouped::{GroupedGemmSpec, plan_grouped_tgmm_called};
        use crate::codegen::gemm::hooked::{Hooks, Read, Stored};
        use crate::codegen::gemm::persistent::{Stage4GemmSpec, plan_stage4_gemm_hooked};
        use crate::codegen::gemm::plan::{GemmEpilogue, GemmGatherMode, GemmScaleMode};
        use crate::codegen::gemm::epilogue::GemmEpilogueScales;
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};

        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        // Exact `hk2b10a018d1fc` residual RMS prologue (`scale_offset=True, after_cast=False`,
        // `x: bf16`, `msq: f32[M]`, `weight: f32[K]`).
        let rms_hook = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let msq = b.side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Broadcast }).unwrap();
            let inv = b.unary(Unary::Rsqrt, msq).unwrap();
            let w0 = b.side(HookDtype::F32, Index { group: false, row: Axis::Broadcast, col: Axis::EACH }).unwrap();
            let one = b.constant(1.0).unwrap();
            let wp1 = b.binary(Binary::Add, w0, one).unwrap();
            let w = b.round(HookDtype::F32, wp1).unwrap();
            let xw = b.binary(Binary::Mul, x, inv).unwrap();
            let y = b.binary(Binary::Mul, xw, w).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let cast_hook = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            b.output(x, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let read_rms = Read { stored: Stored::Elements(MmaDType::Bf16), program: &rms_hook };
        let read_cast = Read { stored: Stored::Elements(MmaDType::Bf16), program: &cast_hook };

        // 1. Dense 32768x2560x4096 forward `persist_kn`: hooked RMS > trivial cast > bare TMA,
        // and the hooked staging penalty far exceeds splitting one `[32768, 2560]` RMSNorm.
        let dense_req = GemmPlanRequest { persistent: true, ..request(32768, 4096, 2560) };
        let dense_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req: dense_req,
            b_kn: true,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        // Independently price the standalone `[32768, 2560]` H100 `row_norm_fwd` split savings
        // (Plain vs StatsOnly minus extra `msq` write) instead of asserting arbitrary fixed thresholds.
        let plain_rms_spec = RowNormSpec {
            target_sm: TargetSm::Sm90a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: crate::codegen::rows::GateForm::None,
            gate_activation: crate::codegen::rows::GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_offset: true,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 0,
            has_stream_cotangent: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: 2560,
        };
        let plain_opts = RowNormPriceOpts {
            weight_dtype: Some(ReductionIoDType::F32),
            ..Default::default()
        };
        let plain_chosen = cheapest_row_spec(
            RowPriceSpec::RowNorm {
                spec: plain_rms_spec,
                backward: false,
                fixed_ctas: None,
                opts: plain_opts,
            },
            32768,
            2560,
            &h100,
        )
        .unwrap();
        let stats_chosen = RowPriceSpec::RowNorm {
            spec: RowNormSpec {
                epilogue: RowNormEpilogue::StatsOnly,
                has_weight: false,
                weight_offset: false,
                threads_per_block: plain_chosen.requested_threads(),
                ..plain_rms_spec
            },
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts::default(),
        };
        let rms_plain_s = row_plan_seconds(plain_chosen, 32768, 2560, &h100).unwrap();
        let rms_stats_s = row_plan_seconds(stats_chosen, 32768, 2560, &h100).unwrap();
        let rms_split_saved_s = (rms_plain_s - rms_stats_s).max(0.0);

        let bare_dense = plan_stage4_gemm_hooked(dense_spec, h100, Hooks::default()).unwrap().launch_plan.unwrap();
        let cast_hooks = Hooks { epilogue: None, a: Some(read_cast), b: None };
        let rms_hooks = Hooks { epilogue: None, a: Some(read_rms), b: None };
        let cast_dense = plan_stage4_gemm_hooked(dense_spec, h100, cast_hooks).unwrap().launch_plan.unwrap();
        let rms_dense = plan_stage4_gemm_hooked(dense_spec, h100, rms_hooks).unwrap().launch_plan.unwrap();
        let s_bare = gemm_product_seconds(&dense_req, &bare_dense, &h100, true, Hooks::default(), false).unwrap().unwrap();
        let s_cast = gemm_product_seconds(&dense_req, &cast_dense, &h100, true, cast_hooks, false).unwrap().unwrap();
        let s_rms = gemm_product_seconds(&dense_req, &rms_dense, &h100, true, rms_hooks, false).unwrap().unwrap();
        let s_rms_on_cast =
            gemm_product_seconds(&dense_req, &cast_dense, &h100, true, rms_hooks, false).unwrap().unwrap();
        assert!(
            s_rms_on_cast > s_cast && s_rms > s_bare && s_cast >= s_bare,
            "expected hooked RMS ({s_rms:.6}s, on cast tile {s_rms_on_cast:.6}s) > cast ({s_cast:.6}s) >= bare TMA ({s_bare:.6}s)"
        );
        assert!(
            s_rms - s_bare > rms_split_saved_s,
            "32768x2560x4096 hooked dense delta {:.1} us must exceed standalone RMS split savings {:.1} us (bare={:.1} us {:?}, rms={:.1} us {:?})",
            (s_rms - s_bare) * 1e6,
            rms_split_saved_s * 1e6,
            s_bare * 1e6,
            (bare_dense.tile_m, bare_dense.tile_n, bare_dense.tile_k, bare_dense.stages, bare_dense.warpgroups, bare_dense.uses_tma),
            s_rms * 1e6,
            (rms_dense.tile_m, rms_dense.tile_n, rms_dense.tile_k, rms_dense.stages, rms_dense.warpgroups, rms_dense.uses_tma),
        );

        // 2. GroupedTgmm 32768x2560x4096 backward (`sp1` bf16 and `sp4` f32): hooked A strictly dearer than bare TMA + RMS split savings.
        for (out_dt, req_splits) in [(GemmOutputDType::Bf16, 1u32), (GemmOutputDType::F32, 4u32)] {
            let tgmm_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: out_dt,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 32768,
                n: 2560,
                k: 4096,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: req_splits,
            };
            let tgmm_spec = GroupedGemmSpec {
                target_sm: TargetSm::Sm90a,
                req: tgmm_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let bare_tg = plan_grouped_tgmm_called(tgmm_spec, h100, Hooks::default()).unwrap().launch_plan.unwrap();
            let rms_tg = plan_grouped_tgmm_called(tgmm_spec, h100, rms_hooks).unwrap().launch_plan.unwrap();
            // A row-broadcast reciprocal square root runs once per
            // occupied 16-byte piece, including the scalar tail.
            let hooks = OperandReadHooks::from_hooks(rms_hooks);
            let held = |n| {
                let req = GemmPlanRequest { n, ..tgmm_req };
                let work = gemm_work(&req, &rms_tg, &h100, (hooks.reads(), hooks), false, DrainMode::default(), [1, 1]).unwrap();
                work.exponentials / (f64::from(req.m) * f64::from(req.k.div_ceil(rms_tg.tile_n)))
            };
            let piece = 16 / tgmm_req.dtype.checked_tile_bytes(1).unwrap();
            assert_eq!(held(piece), 1.0);
            assert_eq!(held(piece + 1), held(2 * piece));
            let t_bare = gemm_product_seconds(&tgmm_req, &bare_tg, &h100, false, Hooks::default(), false).unwrap().unwrap();
            let t_rms = gemm_product_seconds(&tgmm_req, &rms_tg, &h100, false, rms_hooks, false).unwrap().unwrap();
            assert!(
                t_rms - t_bare > rms_split_saved_s,
                "tgmm {out_dt:?} sp={req_splits}: expected hooked RMS delta ({:.1} us) > standalone RMS split savings ({:.1} us)",
                (t_rms - t_bare) * 1e6,
                rms_split_saved_s * 1e6,
            );
        }

        // 3. Slot side is coordinate-independent (1 word, not 32768 words) and stays L1-resident.
        let slot_hook = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let s = b.side(HookDtype::F32, Index { group: false, row: Axis::Slot { at: 0, count: 2 }, col: Axis::Broadcast }).unwrap();
            let y = b.binary(Binary::Mul, x, s).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let read_slot = Read { stored: Stored::Elements(MmaDType::Bf16), program: &slot_hook };
        assert_eq!(side_footprint_bytes(read_slot.program, [32768, 2560], 1), 4);
        assert_eq!(side_footprint_bytes(read_rms.program, [32768, 2560], 1), 32768 * 4 + 2560 * 4);

        // Split RMS statistics and repeated weights touch only the sectors containing their
        // distinct words in an aligned `[64, 128]` tile (`16` lanes/row, `2` rows/warp,
        // `hold_piece = 8` columns/lane -> 32 B lane stride on F32 `Axis::EACH`).
        for (col, sectors, warp_sectors) in [
            (Axis::Block(128), 1u64, 2.0f64),
            (Axis::Periodic(16), 2, 4.0),
            (Axis::Member { span: 16, at: 1, count: 4 }, 4, 8.0),
            (Axis::EACH, 16, 32.0),
        ] {
            assert_eq!(column_sectors(col, 128, 4), sectors, "{col:?}");
            let mut builder = Builder::new(1);
            let x = builder.lane(0).unwrap();
            let weight = builder.side(HookDtype::F32, Index { group: false, row: Axis::EACH, col }).unwrap();
            let value = builder.binary(Binary::Mul, x, weight).unwrap();
            builder.output(value, HookDtype::Bf16).unwrap();
            let program = builder.finish().unwrap();
            let read = Read { stored: Stored::Elements(MmaDType::Bf16), program: &program };
            let profile = HookReadProfile::from_read(Some(read), Some(read.stored.raw()), 8, [64, 128], Some(128), 1.0, 1.0);
            assert_eq!(profile.cap_l2_rounds * 128.0 * warp_sectors, sectors as f64, "{col:?}");
        }

        // Cached causal decode (`Sq=1, Skv=4096, Bq=Bkv=64, Hq=4, Hkv=1`) applies `kv_len - seq_q` shift
        // before splitting across `kv_splits`, walking all 64 tiles (`longest=64` unsplit, `longest=16` at splits=4).
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let dec_req = |kind, splits| AttentionPlanRequest {
            kind, dtype: MmaDType::Bf16, batch: 1, seq_q: 1, seq_kv: 4096,
            num_q_heads: 4, num_kv_heads: 1, head_dim: 128, value_dim: 128, page_size: 64,
            mask: AttentionMask::Causal, softcap: false, has_sinks: false, has_doc_ids: false,
            accurate: false, uses_pdl: false, requested_block_q: 64, requested_block_kv: 64,
            requested_stages: 3, requested_splits: splits, keeps_probabilities: false,
            staged_key_bytes: 0, values_in_key: false, makes: crate::codegen::attention::GRADIENTS_MADE, split_grads: false,
        };
        let req1 = dec_req(AttentionScheduleKind::DecodeDirect, 1);
        let plan1 = derive_attention_plan(req1, b200).unwrap();
        let (w1, _) = attention_work_with_grid(&req1, &plan1, (1, 1), AttentionCostSurface::default(), 0, b200).unwrap();
        assert_eq!(w1.chains[0].copies, 64.0, "unsplit causal decode must walk all 64 shifted KV tiles");
        let req4 = dec_req(AttentionScheduleKind::DecodeSplitKv, 4);
        let plan4 = derive_attention_plan(req4, b200).unwrap();
        let (w4, _) = attention_work_with_grid(&req4, &plan4, (1, 1), AttentionCostSurface::default(), 0, b200).unwrap();
        assert_eq!(w4.chains[0].copies, 16.0, "splits=4 causal decode must walk 16 tiles per split chain");
        assert!((w4.exponentials - w1.exponentials).abs() < 1e-3, "total walked tiles stay 64 across splits");

        // Negative cache shift (`Sq=128, Skv=64, Bq=Bkv=64, Hq=Hkv=1, Causal`) walks `[0, 1]` tiles (matching PTX signed shift).
        let neg_req = AttentionPlanRequest {
            seq_q: 128, seq_kv: 64, num_q_heads: 1, num_kv_heads: 1, ..req1
        };
        assert_eq!(decode_key_tiles(&neg_req, 64, 64), vec![0, 1]);

        // Unpacked GQA (`Hq=67, Hkv=1, Bq=64` -> `packed=1`) puts all 67 heads in `grid.z` without multiplying `q_blks`.
        let unpack_req = AttentionPlanRequest {
            batch: 64, seq_q: 1, seq_kv: 256, num_q_heads: 67, num_kv_heads: 1, ..req1
        };
        let unpack_plan = derive_attention_plan(unpack_req, b200).unwrap();
        assert_eq!(unpack_plan.gqa_group_tile, 1);
        assert_eq!(persistent_decode_batch_ctas(&unpack_req, &unpack_plan, true, &b200), (148 * 2) / 67);

        // Blackwell sparse forward layout parity: derive surfaces via `from_surface` and assert exact SMEM parity
        // with `plan_attention_with_facts` across 227 KiB full, 200 KiB tight ceiling (dense 194 KiB + sparse 195 KiB
        // combined+meta), dropout disabling metadata, and bits-only vs bits+ids L2 separation.
        use crate::codegen::attention::{
            AttentionCodegenSpec, AttentionDirection, AttentionLayout, AttentionSurface, Dropout, KeySpans,
            plan_attention_with_facts,
        };
        let sp_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward, dtype: MmaDType::Bf16, batch: 1, seq_q: 1024, seq_kv: 1024,
            num_q_heads: 32, num_kv_heads: 8, head_dim: 256, value_dim: 256, page_size: 0, mask: AttentionMask::Full,
            softcap: false, has_sinks: false, has_doc_ids: true, accurate: false, uses_pdl: false,
            requested_block_q: 128, requested_block_kv: 64, requested_stages: 2, requested_splits: 1,
            keeps_probabilities: false, staged_key_bytes: 0, values_in_key: false,
            makes: crate::codegen::attention::GRADIENTS_MADE, split_grads: false,
        };
        let sp_plan = derive_attention_plan(sp_req, b200).unwrap();
        let make_spec = |surface: AttentionSurface| AttentionCodegenSpec {
            symbol: "rime_test_cost_parity".into(), target_sm: TargetSm::Sm100a,
            direction: AttentionDirection::Forward, dtype: MmaDType::Bf16,
            block_q: 128, block_kv: 64, head_dim: 256, value_dim: 256, stages: 2,
            cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
            mask: AttentionMask::Full, softcap: false, gqa_ratio: 4, swizzle: SwizzleMode::B128,
            surface, kv_splits: 1, packed_heads: 1,
        };
        let dense_surface = AttentionSurface { layout: AttentionLayout::Bshd, heads: 32, ..AttentionSurface::default() };
        let meta_surface = AttentionSurface {
            spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
            ..dense_surface
        };
        let drop_surface = AttentionSurface {
            dropout: Some(Dropout::of_rate(0.1, false, false)),
            ..meta_surface
        };
        let bits_only_drop = AttentionSurface {
            spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
            ..drop_surface
        };
        let b200_200k = NvidiaTargetFacts { max_smem_bytes: 200 * 1024, ..b200 };
        for (tag, surf, facts, want_smem) in [
            ("full_meta", meta_surface, b200, 227 * 1024),
            ("full_drop", drop_surface, b200, 225 * 1024),
            ("tight_200k_dense", dense_surface, b200_200k, 193 * 1024),
            ("tight_200k_sparse", meta_surface, b200_200k, 195 * 1024),
        ] {
            let cost_surf = AttentionCostSurface::from_surface(&surf, MmaDType::Bf16, 1);
            let planned = plan_attention_with_facts(&make_spec(surf), facts)
                .unwrap_or_else(|e| panic!("{tag} must legalize: {e:?}"));
            let geom = attention_launch_geometry_with_grid(&sp_req, &sp_plan, (1, 1), cost_surf, &facts).unwrap();
            assert_eq!(planned.smem_bytes, want_smem, "{tag} planner SMEM");
            assert_eq!(geom[0].1.3, planned.smem_bytes, "{tag} cost vs planner SMEM parity");
        }
        let c_meta = AttentionCostSurface::from_surface(&meta_surface, MmaDType::Bf16, 1);
        let c_drop = AttentionCostSurface::from_surface(&drop_surface, MmaDType::Bf16, 1);
        let c_bits_only_drop = AttentionCostSurface::from_surface(&bits_only_drop, MmaDType::Bf16, 1);
        assert!(c_meta.sparse_meta_surface && !c_drop.sparse_meta_surface && !c_bits_only_drop.has_key_ids);
        let (w_meta, _) = attention_work_with_grid(&sp_req, &sp_plan, (1, 1), c_meta, 0, b200).unwrap();
        let (w_drop, _) = attention_work_with_grid(&sp_req, &sp_plan, (1, 1), c_drop, 0, b200).unwrap();
        let (w_bits_only, _) =
            attention_work_with_grid(&sp_req, &sp_plan, (1, 1), c_bits_only_drop, 0, b200).unwrap();
        assert!(w_drop.l2_bytes > w_meta.l2_bytes, "dropout disables fwd_sparse_meta via from_surface");
        assert!(w_bits_only.l2_bytes < w_drop.l2_bytes, "bits-only without IDs must not charge key-ID L2 traffic");

        // Cached DecodeSplitKv (`Hq/Hkv=4, Bq=128, Bkv=64, D=256, st=2, window=96, splits=4`) clamps via
        // `cached_most_tiles` to `1` stage (`130 KiB` combined ring, not `225 KiB` split st=2), matching planner parity.
        let sw_split_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeSplitKv,
            seq_q: 1,
            seq_kv: 512,
            num_q_heads: 4,
            num_kv_heads: 1,
            head_dim: 256,
            value_dim: 256,
            mask: AttentionMask::SlidingWindow { window_size: 96 },
            requested_block_q: 128,
            requested_block_kv: 64,
            requested_stages: 2,
            requested_splits: 4,
            ..req1
        };
        let sw_split_plan = derive_attention_plan(sw_split_req, b200).unwrap();
        let sw_split_surf = AttentionSurface {
            layout: AttentionLayout::Bshd,
            heads: 4,
            cache: Some(crate::codegen::attention::KeyCache {
                pages: Some(crate::codegen::attention::Pages { size: 64, head_major: true }),
                sources: false,
                partials: true,
                codes: None,
            }),
            ..AttentionSurface::default()
        };
        let sw_split_spec = AttentionCodegenSpec {
            symbol: "rime_test_sw_split_parity".into(),
            mask: AttentionMask::SlidingWindow { window_size: 96 },
            kv_splits: 4,
            packed_heads: 4,
            ..make_spec(sw_split_surf)
        };
        let sw_planned = plan_attention_with_facts(&sw_split_spec, b200).unwrap();
        assert_eq!(sw_planned.normalized_spec.stages, 1);
        let sw_geom = attention_launch_geometry_with_grid(
            &sw_split_req,
            &sw_split_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&sw_split_surf, MmaDType::Bf16, 1),
            &b200,
        )
        .unwrap();
        assert_eq!(sw_geom[0].1.3, sw_planned.smem_bytes, "cached DecodeSplitKv stage clamp + SMEM must match planner");

        // Clamped DecodeSplitKv (`Bq=Bkv=D=Dv=64 st=3 Hq/Hkv=4 window=96 splits=4`, cap=1) drops TMEM 256 -> 128,
        // yielding 4 resident CTAs/SM instead of 2 when pricing the raw unnormalized plan.
        let sw64_req = AttentionPlanRequest {
            head_dim: 64,
            value_dim: 64,
            requested_block_q: 64,
            requested_stages: 3,
            ..sw_split_req
        };
        let sw64_raw_plan = derive_attention_plan(sw64_req, b200).unwrap();
        assert_eq!(sw64_raw_plan.tmem_columns, 256);
        let sw64_spec = AttentionCodegenSpec {
            block_q: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 3,
            ..sw_split_spec
        };
        let sw64_planned = plan_attention_with_facts(&sw64_spec, b200).unwrap();
        assert_eq!(sw64_planned.tmem_columns, 128);
        let sw64_geom = attention_launch_geometry_with_grid(
            &sw64_req,
            &sw64_raw_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&sw_split_surf, MmaDType::Bf16, 1),
            &b200,
        )
        .unwrap();
        assert_eq!(sw64_geom[0].1.1, 4, "clamped DecodeSplitKv TMEM 256->128 must yield 4 resident CTAs/SM");
        assert_eq!(sw64_geom[0].1.3, sw64_planned.smem_bytes);
    }

    /// Behavioral pricing checks for B300 (`sm_103a`) staged-prologue settle chain, hardware L2 &
    /// measured launch bounds, H100 64-row split-pair floor, and `sm_86` accumulator-register cap.
    #[test]
    fn blackwell_staged_settle_l2_split_pair_and_sm86_area_pricing() {
        use crate::codegen::gemm::hooked::{Hooks, Read, Stored};
        use crate::codegen::gemm::{Stage4GemmSpec, plan_stage4_gemm_hooked, plan_stage4_gemm_pair};
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};

        // 1. B200 carries measured launch/fixed/handoff; B300 keeps its native pinned clock
        //    without inferred B200 launch overhead (preserving B300 split-K crossovers).
        let b200_hw = target_for_sm(TargetSm::Sm100a).unwrap();
        assert!(b200_hw.launch_seconds().is_some_and(|s| s > 0.0));
        assert!(b200_hw.fixed_seconds().is_some_and(|s| s > 0.0));
        assert!(b200_hw.handoff_seconds().is_some_and(|s| s > 0.0));
        let b300_hw = target_for_sm(TargetSm::Sm103a).unwrap();
        assert!(b300_hw.launch_seconds().is_none());

        // 2. B300 `tcgen05` charges `settle_staged` barriers & fences when a prologue disables A TMA,
        //    so folding RMSNorm into `256×4096×6144` (qkv) or `8448×4096×24576` (prefill) costs strictly more.
        let mut b = Builder::new(1);
        let x = b.lane(0).unwrap();
        let inv = b.side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Broadcast }).unwrap();
        let w = b.side(HookDtype::Bf16, Index { group: false, row: Axis::Broadcast, col: Axis::EACH }).unwrap();
        let eps = b.constant(1e-6).unwrap();
        let inv_eps = b.binary(Binary::Add, inv, eps).unwrap();
        let rsqrt = b.unary(Unary::Rsqrt, inv_eps).unwrap();
        let x_scaled = b.binary(Binary::Mul, x, rsqrt).unwrap();
        let norm = b.binary(Binary::Mul, x_scaled, w).unwrap();
        b.output(norm, HookDtype::Bf16).unwrap();
        let rms_prog = b.finish().unwrap();
        let rms_hooks = Hooks { a: Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &rms_prog }), ..Hooks::default() };

        let make_spec = |target_sm, m, k, n| Stage4GemmSpec {
            target_sm,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                ..request(m, n, k)
            },
            b_kn: true,
            b_parts: 1,
            epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };

        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for (m, k, n, min_delta_us) in [(256u32, 4096u32, 6144u32, 2.0f64), (8448, 4096, 24576, 15.0)] {
            let spec = make_spec(TargetSm::Sm103a, m, k, n);
            let req = spec.req;
            let bare = plan_stage4_gemm_hooked(spec, b300, Hooks::default()).unwrap().launch_plan.unwrap();
            let fused = plan_stage4_gemm_hooked(spec, b300, rms_hooks).unwrap().launch_plan.unwrap();
            let c_bare = gemm_chains(&req, &bare, b300.family, GemmReads::NONE, DrainMode::default(), false).unwrap();
            let c_fused = gemm_chains(&req, &fused, b300.family, rms_hooks.reads(), DrainMode::default(), false).unwrap();
            // Bare TMA GEMM carries only the consumer chain (with amortized <= 1.0 TMA store drain);
            // staged RMSNorm adds a dedicated producer settle chain charging per-step fences/barriers.
            assert_eq!(c_bare.len(), 1);
            assert!(c_bare[0].fences <= 1.0 && c_bare[0].barriers <= 1.0);
            assert!(c_fused.len() >= 2 && c_fused[0].fences >= 2.0 && c_fused[0].barriers >= 1.0);
            let s_bare = gemm_product_seconds(&req, &bare, &b300, true, Hooks::default(), false).unwrap().unwrap();
            let s_fused = gemm_product_seconds(&req, &fused, &b300, true, rms_hooks, false).unwrap().unwrap();
            assert!(
                (s_fused - s_bare) * 1e6 > min_delta_us,
                "sm103a {m}x{k}x{n}: hooked RMS delta {:.2} us <= {min_delta_us} us (bare={:.2}, fused={:.2})",
                (s_fused - s_bare) * 1e6, s_bare * 1e6, s_fused * 1e6,
            );
        }

        // 3. H100 64-row medium projections: shallow `64x2048x2560 kn` stays unsplit even with
        //    zero-memset ordered SplitPair; deeper `64x9216x2560 kn` (20 tiles on 132 SMs) beats
        //    unsplit only via zero-memset zero-atomic ordered SplitPair (`!zero_scratch`).
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        assert!(
            plan_stage4_gemm_pair(make_spec(TargetSm::Sm90a, 64, 2048, 2560), h100, Hooks::default()).unwrap().is_none(),
            "H100 64x2048x2560 kn must stay unsplit instead of paying finish overhead"
        );
        let h9216 = plan_stage4_gemm_pair(make_spec(TargetSm::Sm90a, 64, 9216, 2560), h100, Hooks::default())
            .unwrap()
            .expect("H100 64x9216x2560 kn (20 tiles on 132 SMs) selects zero-memset ordered SplitPair");
        assert!(!h9216.zero_scratch, "H100 64x9216x2560 kn must skip atomic memset via ordered SplitPair");

        // 4. Legal partially pinned `sm_86` tiles (`128x144`, `stages=4`, auto K) still find `tile_k=32`
        //    (clean 0 B spill on the planned `sm_86` 256x4096x151936 vocab head is verified by ptxas in ptxas_codegen_cert).
        let a10 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let mut pin_spec = make_spec(TargetSm::Sm86, 128, 4096, 144);
        pin_spec.req.requested_tile_m = 128;
        pin_spec.req.requested_tile_n = 144;
        pin_spec.req.requested_stages = 4;
        let pin_plan = plan_stage4_gemm_hooked(pin_spec, a10, Hooks::default())
            .expect("legal partially pinned sm_86 128x144 stages=4 must find tile_k=32")
            .launch_plan
            .unwrap();
        assert_eq!((pin_plan.tile_m, pin_plan.tile_n, pin_plan.tile_k, pin_plan.stages), (128, 144, 32, 4));

        // 5. Hopper MMA K-depth calibration + per-step drain/cluster barriers, and deferred
        //    Hopper TM=256 multicast admissibility across M<=128 and M>128.
        let r64 = GemmPlanRequest {
            persistent: true, uses_pdl: false,
            requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64,
            ..request(256, 4096, 4096)
        };
        let r128 = GemmPlanRequest { requested_tile_k: 128, ..r64 };
        let p64 = crate::codegen::gemm::plan::derive_gemm_plan(r64, h100).unwrap();
        let p128 = crate::codegen::gemm::plan::derive_gemm_plan(r128, h100).unwrap();
        let c64 = gemm_chains(&r64, &p64, h100.family, GemmReads::NONE, DrainMode::default(), false).unwrap()[0];
        let c128 = gemm_chains(&r128, &p128, h100.family, GemmReads::NONE, DrainMode::default(), false).unwrap()[0];
        assert_eq!(c64.products, c128.products);
        assert_eq!(c64.columns, c128.columns);
        let h_st3 = GemmPlanRequest {
            persistent: true, uses_pdl: false,
            requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64, requested_stages: 3,
            ..request(256, 4096, 4096)
        };
        let h_st2 = GemmPlanRequest { requested_stages: 2, ..h_st3 };
        let h_mc = GemmPlanRequest { requested_tile_m: 256, requested_stages: 3, ..h_st3 };
        let p_st3 = crate::codegen::gemm::plan::derive_gemm_plan(h_st3, h100).unwrap();
        let p_st2 = crate::codegen::gemm::plan::derive_gemm_plan(h_st2, h100).unwrap();
        let p_mc = crate::codegen::gemm::plan::derive_gemm_plan(h_mc, h100).unwrap();
        let ch_st3_k = gemm_chains(&h_st3, &p_st3, h100.family, GemmReads::NONE, DrainMode::default(), false).unwrap()[0];
        let ch_st2_k = gemm_chains(&h_st2, &p_st2, h100.family, GemmReads::NONE, DrainMode::default(), false).unwrap()[0];
        let ch_mc_k = gemm_chains(&h_mc, &p_mc, h100.family, GemmReads::NONE, DrainMode::default(), false).unwrap()[0];
        assert_eq!((ch_st2_k.barriers - ch_st3_k.barriers).round(), 64.0);
        assert!(ch_mc_k.barriers - ch_st3_k.barriers >= 64.0);
        // With `store_priced = true`, narrow/single-buffered Hopper TMA epilogues serialize per
        // batch (`h_st2`: `atom=64, subtiles=4, bufs=1` -> 4 batches = 64+8 barriers / 4 fences;
        // `h_st3`: `atom=128, subtiles=2, bufs=1` -> 2 batches = 4 barriers / 2 fences), while
        // wide double-buffered epilogues (`h_st4`: `atom=128, subtiles=2, bufs=2`) overlap to
        // 1 exposed barrier / 1 fence.
        let h_st4 = GemmPlanRequest { requested_stages: 4, ..h_st3 };
        let p_st4 = crate::codegen::gemm::plan::derive_gemm_plan(h_st4, h100).unwrap();
        let ch_st2 = gemm_chains(&h_st2, &p_st2, h100.family, GemmReads::NONE, DrainMode::default(), true).unwrap()[0];
        let ch_st3 = gemm_chains(&h_st3, &p_st3, h100.family, GemmReads::NONE, DrainMode::default(), true).unwrap()[0];
        let ch_st4 = gemm_chains(&h_st4, &p_st4, h100.family, GemmReads::NONE, DrainMode::default(), true).unwrap()[0];
        assert_eq!((ch_st2.barriers.round(), ch_st2.fences.round()), (72.0, 4.0));
        assert_eq!((ch_st3.barriers.round(), ch_st3.fences.round()), (4.0, 2.0));
        assert_eq!((ch_st4.barriers.round(), ch_st4.fences.round()), (1.0, 1.0));
        let fp8_plain = GemmPlanRequest {
            dtype: MmaDType::F8E4M3, persistent: true, uses_pdl: false,
            requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 128, requested_stages: 3,
            ..request(256, 4096, 4096)
        };
        let fp8_step = GemmPlanRequest { scale_mode: GemmScaleMode::StepScales1x128, ..fp8_plain };
        let pf_plain = crate::codegen::gemm::plan::derive_gemm_plan(fp8_plain, h100).unwrap();
        let pf_step = crate::codegen::gemm::plan::derive_gemm_plan(fp8_step, h100).unwrap();
        let cf_plain = gemm_chains(&fp8_plain, &pf_plain, h100.family, GemmReads::NONE, DrainMode::default(), true).unwrap()[0];
        let cf_step = gemm_chains(&fp8_step, &pf_step, h100.family, GemmReads::NONE, DrainMode::default(), true).unwrap()[0];
        assert_eq!((cf_step.barriers - cf_plain.barriers).round(), 32.0);
        let tg_st1 = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm, groups: 1, persistent: true, uses_pdl: false,
            requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 64, requested_stages: 1,
            ..request(256, 64, 64)
        };
        let pt_st1 = crate::codegen::gemm::plan::derive_gemm_plan(tg_st1, h100).unwrap();
        let ct_st1 = gemm_chains(&tg_st1, &pt_st1, h100.family, GemmReads::NONE, DrainMode::default(), true).unwrap();
        assert!(ct_st1[0].barriers >= 12.0, "1-stage producer merge must retain consumer drains: {:?}", ct_st1[0]);
        for m_cl2 in [128u32, 256] {
            let cl2_req = GemmPlanRequest {
                persistent: true, uses_pdl: false, requested_tile_n: 128, requested_tile_k: 64,
                ..request(m_cl2, 4096, 4096)
            };
            let (_, cl2_plan, _) = cheapest_gemm_request_for_layout(
                cl2_req,
                &h100,
                (true, 1),
                GemmReads::NONE,
                |plan, _| if plan.cluster_ctas == 2 { Ok(()) } else { Err(GemmPlanError::TileUnsupportedOnFamily) },
            )
            .expect("deferred Hopper 2x1 mcast must stay admissible when admit requires cluster_ctas == 2");
            assert_eq!((cl2_plan.tile_m, cl2_plan.cluster_ctas), (256, 2));
        }
        // Hopper 2x1 cluster B-multicast (`tile_m = 256`) competes directly in pass 1 for `M >= 256`
        // while staying deferred out of pass 1 on `M = 128 < 256` (no dead Rank-1 CTA).
        let (_, pass1_128, _) = rank_dense_gemm_tiles_pass(
            GemmPlanRequest {
                persistent: true, uses_pdl: false, requested_tile_n: 128, requested_tile_k: 64,
                ..request(128, 4096, 4096)
            },
            &h100, (false, 1), (GemmReads::NONE, OperandReadHooks::NONE), DrainMode::default(), None, false,
        ).unwrap();
        assert!(
            !pass1_128.iter().any(|c| matches!(c, Some((256, ..)))),
            "M=128 Hopper must defer dead-Rank-1 tile_m=256 out of pass 1: {pass1_128:?}"
        );
        let (_, pass1_256, _) = rank_dense_gemm_tiles_pass(
            GemmPlanRequest {
                persistent: true, uses_pdl: false, requested_tile_n: 128, requested_tile_k: 64,
                ..request(16448, 4096, 24576)
            },
            &h100, (false, 1), (GemmReads::NONE, OperandReadHooks::NONE), DrainMode::default(), None, false,
        ).unwrap();
        assert!(
            pass1_256.iter().any(|c| matches!(c, Some((256, ..)))),
            "M>=256 Hopper must include 2x1 mcast tile_m=256 in pass 1 competition: {pass1_256:?}"
        );
        // Unpinned Blackwell TM=256 on M<=128 Dense stays reachable via deferred fallback when
        // `admit` requires `tile_m == 256 && uses_cta_group_2`, while unrestricted ranking skips
        // dead Rank-1 CTAs (`tile_m <= 128`, including live Layout B `128xN cta_group::2`).
        let bw_m128_req = GemmPlanRequest {
            persistent: true, uses_pdl: false, requested_tile_n: 128, requested_tile_k: 64,
            ..request(128, 4096, 4096)
        };
        let (_, bw_m128_auto, _) = cheapest_gemm_request_for_layout(
            bw_m128_req, &b300, (false, 1), GemmReads::NONE, |_, _| Ok(()),
        ).unwrap();
        assert!(bw_m128_auto.tile_m <= 128, "unrestricted M=128 Dense must skip dead-Rank-1 TM=256: {bw_m128_auto:?}");
        let (_, bw_m128_2cta, _) = cheapest_gemm_request_for_layout(
            bw_m128_req,
            &b300,
            (false, 1),
            GemmReads::NONE,
            |plan, _| {
                if plan.tile_m == 256 && plan.uses_cta_group_2 {
                    Ok(())
                } else {
                    Err(GemmPlanError::TileUnsupportedOnFamily)
                }
            },
        )
        .expect("deferred Blackwell M=128 TM=256 2-CTA must stay admissible when admit requires it");
        assert_eq!((bw_m128_2cta.tile_m, bw_m128_2cta.uses_cta_group_2), (256, true));

        // 5b. Ungathered GroupedGmm global TMA `[M, K]` map reads next group's rows on interior
        //     tails (`M=256, G=4, TM=128`: 128+128+128+64 = 448 A rows/N-tile), whereas gathered
        //     group-masked staging loads only the 256 valid rows.
        let gmm_tma_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm, groups: 4, persistent: true, uses_pdl: false,
            requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64, ..request(256, 128, 256)
        };
        let gmm_gath_req = GemmPlanRequest { gather_mode: GemmGatherMode::GatheredRows, ..gmm_tma_req };
        let gmm_tma_p = crate::codegen::gemm::plan::derive_gemm_plan(gmm_tma_req, b300).unwrap();
        let gmm_gath_p = crate::codegen::gemm::plan::derive_gemm_plan(gmm_gath_req, b300).unwrap();
        assert!(gmm_tma_p.uses_tma);
        let w_tma = gemm_work(&gmm_tma_req, &gmm_tma_p, &b300, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap();
        let w_gath = gemm_work(&gmm_gath_req, &gmm_gath_p, &b300, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(), [1, 1]).unwrap();
        assert_eq!(w_tma.l2_bytes, (448.0 * 256.0 + 4.0 * 128.0 * 256.0 + 256.0 * 128.0) * 2.0);
        assert_eq!(w_gath.l2_bytes, (256.0 * 256.0 + 4.0 * 128.0 * 256.0 + 256.0 * 128.0) * 2.0);

        // 6. B300 dense retains wide 2-CTA plans (`16448x4096x4096 kn`, `4096^3 kn`) and
        //    underfilled split-K pairs (`512x8192x2048 kn`, `1024x8192x512 nk`, `64x12288x4096 kn`),
        //    while split-pair scratch carries no TMA fences/barriers.
        for (m, k, n, b_kn) in [
            (16448u32, 4096u32, 4096u32, true),
            (8192, 4096, 6144, true),
            (2048, 4096, 24576, true),
            (4096, 4096, 4096, true),
        ] {
            let spec_b = Stage4GemmSpec { b_kn, ..make_spec(TargetSm::Sm103a, m, k, n) };
            let plan_b = plan_stage4_gemm_hooked(spec_b, b300, Hooks::default())
                .unwrap()
                .launch_plan
                .unwrap();
            assert!(
                plan_b.uses_cta_group_2
                    && plan_b.tile_m == 256
                    && plan_b.tile_n >= 192
                    && plan_b.tile_k >= 64
                    && plan_b.stages.saturating_mul(plan_b.tile_k) >= if plan_b.tile_n >= 384 { 320 } else { 384 }
                    && (m != 16448 || plan_b.cluster_ctas == 2),
                "B300 {m}x{k}x{n} (b_kn={b_kn}) must retain wide 2-CTA tile, got {plan_b:?}",
            );
        }
        for (m, k, n, b_kn) in [
            (1024u32, 8192u32, 512u32, false),
            (512, 8192, 2048, true),
            (256, 4096, 6144, true),
            (128, 4096, 6144, true),
            (64, 12288, 4096, true),
        ] {
            let spec_b = Stage4GemmSpec { b_kn, ..make_spec(TargetSm::Sm103a, m, k, n) };
            let maybe_pair = plan_stage4_gemm_pair(spec_b, b300, Hooks::default()).unwrap();
            let selected = maybe_pair.as_ref().map(|pair| pair.sums.launch_plan.unwrap())
                .unwrap_or_else(|| plan_stage4_gemm_hooked(spec_b, b300, Hooks::default()).unwrap().launch_plan.unwrap());
            let price = |plan: &GemmLaunchPlan, mode| gemm_product_seconds_mode(
                &spec_b.req, plan, &b300, b_kn, Hooks::default(), spec_b.epilogue_scales, mode,
            ).unwrap().unwrap();
            let pinned = Stage4GemmSpec {
                req: GemmPlanRequest { requested_splits: 2, ..spec_b.req }, ..spec_b
            };
            let pinned_pair = plan_stage4_gemm_pair(pinned, b300, Hooks::default()).unwrap()
                .expect("a requested split pair");
            let split = pinned_pair.sums.launch_plan.unwrap();
            let mode = maybe_pair.as_ref().map_or(PairMode::Whole, |pair| pair.pair_mode());
            assert_eq!(split.splits, 2);
            assert!(price(&selected, mode) <= price(&split, pinned_pair.pair_mode()),
                "{m}x{k}x{n}: {selected:?} vs {split:?}");
            assert_eq!(selected.splits > 1, maybe_pair.is_some());
        }
        let priced_work = |req: &GemmPlanRequest, plan: &GemmLaunchPlan, facts: &NvidiaTargetFacts, pair: bool| {
            let mut captured = None;
            product_price(
                req,
                plan,
                facts,
                false,
                (GemmReads::NONE, Hooks::default()),
                DrainMode {
                    pair: if pair { PairMode::Atomic } else { PairMode::Whole },
                    ..DrainMode::default()
                },
                |_, _, launches, _| -> Result<f64, ()> {
                    captured = Some(launches[0].work.clone());
                    Ok(0.0)
                },
            ).unwrap().expect("expected launch price");
            captured.expect("scorer must run")
        };
        let pair_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false,
            requested_splits: 4, ..request(128, 128, 8192)
        };
        for sm_facts in [b300, h100] {
            let (pair_plan, _) = derive_gemm_plan_for_destination(
                pair_req.fp32_sums(),
                sm_facts,
                (false, 1),
                GemmReads::NONE,
                DenseDestination { scratch: true, ..DenseDestination::WHOLE },
                0,
            )
            .unwrap();
            let w = priced_work(&pair_req, &pair_plan, &sm_facts, true);
            let c = w.chains[0];
            let expected_barriers = if sm_facts.target_sm == TargetSm::Sm90a {
                let ep = crate::codegen::gemm::persistent::hopper_smem_epilogue(
                    pair_req.fp32_sums(),
                    pair_plan,
                    sm_facts.family,
                )
                .expect("gemm_tile must retain a single-buffered Hopper sums SMEM box");
                assert_eq!(ep.bufs, 1, "Hopper sums SMEM box must be single-buffered: {ep:?}");
                assert!(w.quad_reductions > 0.0 && w.global_reductions == 0.0);
                // Ordered and atomic Hopper sums keep the same mandatory single-buffered SMEM box
                // (never free-slack TMA expansion), so `shared_bytes_cta` retains exact `smem_bytes`
                // while ordered sums price plain 16B stores instead of atomic reductions.
                let capture_sums = |pair: PairMode| {
                    let mut out = None;
                    product_price(
                        &pair_req, &pair_plan, &sm_facts, false, (GemmReads::NONE, Hooks::default()),
                        DrainMode { pair, ..DrainMode::default() },
                        |_, _, launches, _| -> Result<f64, ()> {
                            out = Some((launches[0].work.clone(), launches[0].shared_bytes_cta));
                            Ok(0.0)
                        },
                    )
                    .unwrap()
                    .expect("Hopper sums price");
                    out.unwrap()
                };
                let (_, atomic_smem) = capture_sums(PairMode::Atomic);
                let (ow, ord_smem) = capture_sums(PairMode::Ordered);
                assert_eq!(
                    (atomic_smem, ord_smem),
                    (u64::from(pair_plan.smem_bytes), u64::from(pair_plan.smem_bytes)),
                    "atomic and ordered Hopper sums must retain exact mandatory scratch shared_bytes_cta",
                );
                let oc = ow.chains[0];
                assert!(
                    ow.quad_reductions == 0.0
                        && ow.global_reductions == 0.0
                        && oc.reduced_stores == 0.0
                        && oc.stores > 0.0
                        && oc.fences == 0.0
                        && (oc.barriers - 2.0 * f64::from(ep.subtiles)).abs() < 1e-9,
                    "ordered Hopper sums must price plain 16B SMEM-coalesced stores + WG barriers: {oc:?}",
                );
                2.0 * f64::from(ep.subtiles)
            } else {
                0.0
            };
            assert!(
                c.fences == 0.0
                    && c.fence_bytes == 0.0
                    && (c.barriers - expected_barriers).abs() < 1e-9
                    && c.reduced_stores > 0.0,
                "split-pair scratch must carry zero TMA fences and exact WG sync barriers ({expected_barriers}) on {:?}: {c:?}",
                sm_facts.target_sm,
            );
        }

        // 6b. Blackwell Split-K reduction accounting still matches actual emitted reduction kind
        //     (`cp.reduce.async.bulk` TmaReduceAdd -> `bulk_reductions` + `updates` SMEM on F32 dW;
        //     4-split tiled TGMM SmemCoalesced -> `2 * splits * output` SMEM).
        let dw_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32, persistent: true, uses_pdl: false,
            requested_splits: 4, ..request(8192, 320, 32768)
        };
        let (_, dw_plan, _) = cheapest_gemm_request_for_layout(dw_req, &b300, (false, 1), GemmReads::NONE, |_, _| Ok(())).unwrap();
        let dw_drain = blackwell_drain_kind(&dw_req, &dw_plan, b300.family, DrainMode::default());
        assert!(
            dw_plan.splits > 1 && matches!(dw_drain, Some(BlackwellDrainKind::TmaStore(_))),
            "F32 split-K dW must keep splits > 1 and TmaStore drain, got plan={dw_plan:?} drain={dw_drain:?}",
        );
        let dw_updates = 8192.0 * 320.0 * 4.0 * f64::from(dw_plan.splits);
        assert_eq!(priced_work(&dw_req, &dw_plan, &b300, false).bulk_reductions, dw_updates);

        let tg_split_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm, output_dtype: GemmOutputDType::F32, groups: 2,
            persistent: true, uses_pdl: false, requested_tile_m: 128, requested_tile_n: 128,
            requested_tile_k: 64, requested_splits: 4, ..request(4096, 128, 128)
        };
        let tg_split_plan = crate::codegen::gemm::plan::derive_gemm_plan(tg_split_req, b300).unwrap();
        assert!(matches!(blackwell_drain_kind(&tg_split_req, &tg_split_plan, b300.family, DrainMode::default()), Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 128, .. })));
        let tg_expected_staged = 2.0 * f64::from((4096u32 / 2) / 64) * f64::from((128 + 128) * 64 * 2);
        let tg_out_bytes = 2.0 * 128.0 * 128.0 * 4.0;
        assert_eq!(priced_work(&tg_split_req, &tg_split_plan, &b300, false).shared_bytes, tg_expected_staged + 8.0 * tg_out_bytes);

        // 7. MN-major TGMM ranks by per-expert reduction depth (`M / G`), clears TMA flags on
        //    Transposed fallback, and prices Blackwell hooked A on 32 threads independently of B.
        use crate::codegen::gemm::grouped::{GroupedGemmSpec, plan_grouped_tgmm_called};
        let make_tgmm_spec = |req| GroupedGemmSpec {
            target_sm: TargetSm::Sm103a, req, b_kn: false, b_parts: 1,
            epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
            input_tiled_scales: false, round_pre_act: false,
        };
        let short_tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm, output_dtype: GemmOutputDType::F32, groups: 64,
            persistent: true, uses_pdl: false, requested_splits: 1, ..request(1024, 512, 2048)
        };
        let short_tgmm_plan = plan_grouped_tgmm_called(make_tgmm_spec(short_tgmm_req), b300, Hooks::default())
            .unwrap().launch_plan.unwrap();
        assert!(short_tgmm_plan.tile_k <= 32, "MN-major TGMM M/G=16 must not inflate tile_k (got {})", short_tgmm_plan.tile_k);
        let unswz_tgmm_req = GemmPlanRequest {
            m: 4096, n: 512, k: 1920, groups: 4,
            requested_tile_m: 128, requested_tile_n: 120, requested_tile_k: 64, requested_splits: 1,
            ..short_tgmm_req
        };
        let unswz_plan = plan_grouped_tgmm_called(make_tgmm_spec(unswz_tgmm_req), b300, Hooks::default())
            .unwrap().launch_plan.unwrap();
        assert!(!unswz_plan.uses_tma && !unswz_plan.b_uses_tma);
        let gath_tgmm_req = GemmPlanRequest {
            gather_mode: GemmGatherMode::GatheredSteps, m: 4096, n: 128, k: 128, groups: 1,
            requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64, requested_splits: 1,
            ..short_tgmm_req
        };
        let nongath_tgmm_req = GemmPlanRequest { gather_mode: GemmGatherMode::None, ..gath_tgmm_req };
        let hooks_a = OperandReadHooks::from_hooks(rms_hooks);
        let p_gath = derive_gemm_plan_for_layout(gath_tgmm_req, b300, (false, 1), hooks_a.reads()).unwrap().0;
        let p_nongath = derive_gemm_plan_for_layout(nongath_tgmm_req, b300, (false, 1), hooks_a.reads()).unwrap().0;
        let w_gath = gemm_work(&gath_tgmm_req, &p_gath, &b300, (hooks_a.reads(), hooks_a), false, DrainMode::default(), [1, 1]).unwrap();
        let w_nongath = gemm_work(&nongath_tgmm_req, &p_nongath, &b300, (hooks_a.reads(), hooks_a), false, DrainMode::default(), [1, 1]).unwrap();
        let prod_gath = w_gath.chains.iter().find(|c| c.seconds > 0.0).unwrap();
        let prod_nongath = w_nongath.chains.iter().find(|c| c.seconds > 0.0).unwrap();
        assert_eq!(prod_gath.seconds, prod_nongath.seconds);

        // 8. Direct `tma_ring_service` witnesses:
        // (a) NVFP4 K96 discounts full triples (K=768) without discounting K=256/512 K64 remainders.
        let fp4_req = |k: u32| GemmPlanRequest {
            dtype: MmaDType::NvFp4, output_dtype: GemmOutputDType::Bf16,
            scale_mode: GemmScaleMode::BlockScaledNvFp4, persistent: true, uses_pdl: false,
            requested_tile_m: 256, requested_tile_n: 256, requested_tile_k: 256,
            ..request(4096, 4096, k)
        };
        let p_k256 = crate::codegen::gemm::plan::derive_gemm_plan(fp4_req(256), b300).unwrap();
        let p_k512 = crate::codegen::gemm::plan::derive_gemm_plan(fp4_req(512), b300).unwrap();
        let p_k768 = crate::codegen::gemm::plan::derive_gemm_plan(fp4_req(768), b300).unwrap();
        let p_k1024 = crate::codegen::gemm::plan::derive_gemm_plan(fp4_req(1024), b300).unwrap();
        let s256 = tma_ring_service(&fp4_req(256), &p_k256, &b300, GemmReads::NONE, false, 512, 1).unwrap().seconds;
        let s512 = tma_ring_service(&fp4_req(512), &p_k512, &b300, GemmReads::NONE, false, 512, 1).unwrap().seconds;
        let s768 = tma_ring_service(&fp4_req(768), &p_k768, &b300, GemmReads::NONE, false, 512, 1).unwrap().seconds;
        let s1024 = tma_ring_service(&fp4_req(1024), &p_k1024, &b300, GemmReads::NONE, false, 512, 1).unwrap().seconds;
        let k64_step = s512 - s256;
        let tail_step = s1024 - s768;
        assert!((tail_step - k64_step).abs() <= 1e-12, "K=1024 tail ({tail_step}) must match K64 step ({k64_step})");
        assert!(s768 - s256 < 2.0 * k64_step,
            "expected a full K96 triple discount, got [{s256:e}, {s512:e}, {s768:e}, {s1024:e}] with {p_k768:?}");

        // (b) Partial resident wave (`persistent: false`, `stages: 3`, actual `gemm_resident_ctas == 2`)
        //     enforces per-SM TMA cap / 2 at 149 CTAs on 148 B300 SMs (252.5 ns/step > 239.7 ns MMA >
        //     231.6 ns L2 share), and an underfilled wave (32 CTAs, actual `gemm_resident_ctas == 1`)
        //     separates Dense TMA (A+B via TMA -> 126.2 ns/step TMA-capped) from hooked non-TMA A
        //     (only B via TMA -> 94.7 ns/step TMA load) and verifies Blackwell `TMA gather4` pricing.
        let pw_req = GemmPlanRequest {
            persistent: false, uses_pdl: false, requested_tile_m: 64, requested_tile_n: 192,
            requested_tile_k: 64, requested_stages: 3, ..request(64, 149 * 192, 4096)
        };
        let pw_plan = crate::codegen::gemm::plan::derive_gemm_plan(pw_req, b300).unwrap();
        let pw_res = gemm_resident_ctas(&pw_req, &pw_plan, &b300, GemmReads::NONE);
        assert_eq!(pw_res, 2, "nonpersistent 3-stage 64x192x64 must actually fit 2 resident CTAs/SM");
        let svc_148 = tma_ring_service(&pw_req, &pw_plan, &b300, GemmReads::NONE, false, 148, pw_res).unwrap();
        let svc_149 = tma_ring_service(&pw_req, &pw_plan, &b300, GemmReads::NONE, false, 149, pw_res).unwrap();
        let l2_only_149 = 32_768.0 / (21_081_600_000_000.0 / 149.0);
        assert!(
            svc_149.load_busy_s > l2_only_149 + 15e-9 && svc_149.load_busy_s > svc_148.load_busy_s + 15e-9,
            "149 CTAs on 148 SMs (2 CTAs on busiest SM) must enforce per-SM TMA cap / 2: 149={svc_149:?}, 148={svc_148:?}, l2_only={l2_only_149}",
        );
        let uf_dense_req = GemmPlanRequest {
            persistent: true, uses_pdl: false, requested_tile_m: 64, requested_tile_n: 192,
            requested_tile_k: 64, ..request(64, 32 * 192, 4096)
        };
        let uf_hook_reads = GemmReads { a: Some(RawOperand::Elements(MmaDType::Bf16)), b: None };
        let uf_gath_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm, groups: 1,
            gather_mode: GemmGatherMode::GatheredRows, ..uf_dense_req
        };
        let uf_dense_plan = crate::codegen::gemm::plan::derive_gemm_plan(uf_dense_req, b300).unwrap();
        let (uf_hook_plan, _) = derive_gemm_plan_for_layout(uf_dense_req, b300, (false, 1), uf_hook_reads).unwrap();
        let uf_gath_plan = crate::codegen::gemm::plan::derive_gemm_plan(uf_gath_req, b300).unwrap();
        assert!(!uf_hook_plan.uses_tma && uf_hook_plan.b_uses_tma);
        assert!(crate::codegen::gemm::plan::blackwell_gmm_a_gather4(uf_gath_req, uf_gath_plan));
        let uf_res = gemm_resident_ctas(&uf_dense_req, &uf_dense_plan, &b300, GemmReads::NONE);
        assert_eq!(uf_res, 1);
        let svc_32_dense = tma_ring_service(&uf_dense_req, &uf_dense_plan, &b300, GemmReads::NONE, false, 32, uf_res).unwrap();
        let svc_32_hook = tma_ring_service(&uf_dense_req, &uf_hook_plan, &b300, uf_hook_reads, false, 32, uf_res).unwrap();
        let svc_32_gath = tma_ring_service(&uf_gath_req, &uf_gath_plan, &b300, GemmReads::NONE, false, 32, uf_res).unwrap();
        assert!(
            svc_32_dense.load_busy_s > svc_32_hook.load_busy_s + 25e-9
                && svc_32_gath.load_busy_s >= svc_32_dense.load_busy_s,
            "underfilled wave must exclude non-TMA A from TMA cap and charge gather4 on gathered GMM: dense={svc_32_dense:?}, hook={svc_32_hook:?}, gath={svc_32_gath:?}",
        );

        // Non-subchunk-aligned N=260 SplitPair splits 256 coalesced columns vs 4 direct remainder columns.
        let rem260_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false,
            requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 128, requested_splits: 4,
            ..request(512, 260, 8192)
        };
        let rem260_plan = crate::codegen::gemm::plan::derive_gemm_plan(rem260_req.fp32_sums(), b300).unwrap();
        assert!(matches!(blackwell_drain_kind(&rem260_req.fp32_sums(), &rem260_plan, b300.family, DrainMode { pair: PairMode::Atomic, ..DrainMode::default() }), Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 128, .. })));
        // Narrow BF16 coalesced accumulate stages FP32 (4 B) in SMEM: `sub_bytes >= 64` batches
        // two 16 B FP32 SMEM loads into 16 B global `v4.b32` vectors (matching plain store counts
        // while doubling staged SMEM bytes); `sub_bytes == 32` (`tile_n = 16`) uses 8 B `v2.b32`,
        // doubling global store counts.
        let bf16_acc_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 1024,
            n: 2048,
            k: 16,
            groups: 1,
            accumulate: true,
            tiled_scales: false,
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 16,
            requested_stages: 2,
            requested_splits: 1,
        };
        let bf16_acc_plan = crate::codegen::gemm::plan::derive_gemm_plan(bf16_acc_req, b300).unwrap();
        assert_eq!(
            blackwell_drain_kind(&bf16_acc_req, &bf16_acc_plan, b300.family, DrainMode::default()),
            Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 128, stage_elem_bytes: 4, vec_bytes: 16 })
        );
        let bf16_plain_req = GemmPlanRequest { accumulate: false, ..bf16_acc_req };
        let bf16_plain_plan = crate::codegen::gemm::plan::derive_gemm_plan(bf16_plain_req, b300).unwrap();
        assert_eq!(
            blackwell_drain_kind(&bf16_plain_req, &bf16_plain_plan, b300.family, DrainMode::default()),
            Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 64, stage_elem_bytes: 2, vec_bytes: 16 })
        );
        let acc_w = priced_work(&bf16_acc_req, &bf16_acc_plan, &b300, false);
        let plain_w = priced_work(&bf16_plain_req, &bf16_plain_plan, &b300, false);
        let acc_stores: f64 = acc_w.chains.iter().map(|c| c.stores).sum();
        let plain_stores: f64 = plain_w.chains.iter().map(|c| c.stores).sum();
        assert!(
            (acc_stores - plain_stores).abs() < 1e-6,
            "16 B batched narrow-acc vectors must match plain store counts: acc={acc_stores} plain={plain_stores}"
        );
        let bf16_acc_narrow_req = GemmPlanRequest { requested_tile_n: 16, ..bf16_acc_req };
        let bf16_acc_narrow_plan =
            crate::codegen::gemm::plan::derive_gemm_plan(bf16_acc_narrow_req, b300).unwrap();
        let bf16_plain_narrow_req = GemmPlanRequest { accumulate: false, ..bf16_acc_narrow_req };
        let bf16_plain_narrow_plan =
            crate::codegen::gemm::plan::derive_gemm_plan(bf16_plain_narrow_req, b300).unwrap();
        assert_eq!(
            blackwell_drain_kind(&bf16_acc_narrow_req, &bf16_acc_narrow_plan, b300.family, DrainMode::default()),
            Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 32, stage_elem_bytes: 4, vec_bytes: 8 })
        );
        let narrow_acc_stores: f64 =
            priced_work(&bf16_acc_narrow_req, &bf16_acc_narrow_plan, &b300, false)
                .chains
                .iter()
                .map(|c| c.stores)
                .sum();
        let narrow_plain_stores: f64 =
            priced_work(&bf16_plain_narrow_req, &bf16_plain_narrow_plan, &b300, false)
                .chains
                .iter()
                .map(|c| c.stores)
                .sum();
        assert!(
            (narrow_acc_stores - 2.0 * narrow_plain_stores).abs() < 1e-6,
            "8 B sub_bytes=32 narrow-acc vectors must double store counts: acc={narrow_acc_stores} plain={narrow_plain_stores}"
        );
        let ep_bytes_2 = f64::from(bf16_acc_req.m) * f64::from(bf16_acc_req.n) * 2.0;
        let smem_delta = acc_w.shared_bytes - plain_w.shared_bytes;
        assert!(
            (smem_delta - 2.0 * ep_bytes_2).abs() < 1.0,
            "FP32-staged BF16 acc must double staged SMEM bytes: delta={smem_delta} vs 2*ep_bytes={}",
            2.0 * ep_bytes_2
        );
        // Hopper dense `accumulate=true` reserves 0 TMA epilogue SMEM in `plan.rs` and prices
        // paired raw stores (`elems_per_thr / 2`), while Hopper `GroupedGmm` keeps SMEM staging.
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let hop_dense_acc = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            m: 1024,
            n: 2048,
            k: 64,
            groups: 1,
            accumulate: true,
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 64,
            requested_stages: 0,
            requested_splits: 1,
            ..bf16_acc_req
        };
        let hop_dense_plan = crate::codegen::gemm::plan::derive_gemm_plan(hop_dense_acc, h100).unwrap();
        let hop_dense_base = hop_dense_plan.stages * hop_dense_plan.stage_stride_bytes
            + gemm_stage_trailer_bytes(hop_dense_plan.stages);
        assert_eq!(
            hop_dense_plan.smem_bytes, hop_dense_base,
            "Hopper dense accumulate must reserve 0 TMA epilogue SMEM"
        );
        let hop_dense_w = priced_work(&hop_dense_acc, &hop_dense_plan, &h100, false);
        let hop_dense_stores: f64 = hop_dense_w.chains.iter().map(|c| c.stores).sum();
        let expected_pair_stores = f64::from(hop_dense_plan.tile_m * hop_dense_plan.tile_n)
            / (f64::from(hop_dense_plan.warpgroups * 128) * 2.0);
        assert!(
            (hop_dense_stores - expected_pair_stores).abs() < 1e-6,
            "Hopper dense accumulate must price paired raw stores: got={hop_dense_stores} want={expected_pair_stores}"
        );
        let hop_gmm_acc = GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 4, ..hop_dense_acc };
        let hop_gmm_plan = crate::codegen::gemm::plan::derive_gemm_plan(hop_gmm_acc, h100).unwrap();
        let hop_gmm_base = hop_gmm_plan.stages * hop_gmm_plan.stage_stride_bytes
            + gemm_stage_trailer_bytes(hop_gmm_plan.stages);
        assert!(
            hop_gmm_plan.smem_bytes > hop_gmm_base,
            "Hopper GroupedGmm accumulate must keep its SMEM coalesced staging"
        );
        let rem260_w = priced_work(&rem260_req, &rem260_plan, &b300, true);
        let rem260_u = 512.0 * 260.0 * 4.0 * 4.0;
        assert!((rem260_w.global_reductions - (rem260_u * (4.0 / 260.0)) / 128.0).abs() < 1e-6);

        // 9. Production `plan_grouped_gmm_called` picks zero-waste N=8 TMA box for narrow LoRA,
        //    falls back to candidate search when an unpinned epilogue `output_summed` rejects the
        //    default tile (M=512 G=4 N=192 K=256 summed span=96 -> TN=96 or 192, not rejected TN=128),
        //    and retains wider padded `tile_n` / `tile_k` in the deferred pass when admission requires it.
        let lora_gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm, groups: 128, output_dtype: GemmOutputDType::Bf16,
            persistent: true, uses_pdl: false, ..request(512, 8, 2048)
        };
        let lora_spec = crate::codegen::gemm::grouped::GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: lora_gmm_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let lora_sel = crate::codegen::gemm::grouped::plan_grouped_gmm_with_facts(lora_spec, b300)
            .unwrap()
            .launch_plan
            .unwrap();
        assert_eq!(lora_sel.tile_n, 8, "production plan_grouped_gmm must pick zero-waste N=8 tile: {lora_sel:?}");
        assert!(lora_sel.uses_tma && lora_sel.b_uses_tma);

        let sum96_prog = {
            let mut b = Builder::new(1);
            let acc = b.lane(0).unwrap();
            b.output(acc, HookDtype::Bf16).unwrap();
            b.output_summed(acc, 96).unwrap();
            b.finish().unwrap()
        };
        let sum96_spec = crate::codegen::gemm::grouped::GroupedGemmSpec {
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm, groups: 4, output_dtype: GemmOutputDType::Bf16,
                persistent: true, uses_pdl: false, ..request(512, 192, 256)
            },
            ..lora_spec
        };
        let sum96_plan = crate::codegen::gemm::grouped::plan_grouped_gmm_called(
            sum96_spec,
            b300,
            crate::codegen::gemm::grouped::GroupedCall {
                hooks: Hooks { epilogue: Some(&sum96_prog), ..Hooks::default() },
                ..crate::codegen::gemm::grouped::GroupedCall::default()
            },
        )
        .expect("unpinned GroupedGmm with output_summed(96) must fall back from default TN=128 to fitting TN=96/192")
        .launch_plan
        .unwrap();
        assert!(
            sum96_plan.tile_n == 96 || sum96_plan.tile_n == 192,
            "expected TN=96 or 192 for output_summed(96), got {sum96_plan:?}",
        );
        let (_, lora_wide, _) = cheapest_gemm_request_for_layout(
            lora_gmm_req,
            &b300,
            (false, 1),
            GemmReads::NONE,
            |p, _| if p.tile_n == 64 { Ok(()) } else { Err(GemmPlanError::TileUnsupportedOnFamily) },
        ).expect("deferred pass must keep wider padded tile_n admissible when admit requires it");
        assert_eq!(lora_wide.tile_n, 64);
        let pinned_2cta_n8 = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false,
            requested_tile_m: 256, requested_tile_k: 128, requested_stages: 6, requested_splits: 1,
            ..request(4096, 8, 4096)
        };
        let (_, p_2cta_n8, _) = cheapest_gemm_request_for_layout(
            pinned_2cta_n8, &b300, (false, 1), GemmReads::NONE, |_, _| Ok(()),
        ).expect("deferred padded-N tier must admit 2-CTA TN=16 when TM=256 forbids TN=8 and TN=64 overflows SMEM");
        assert_eq!((p_2cta_n8.tile_m, p_2cta_n8.tile_n, p_2cta_n8.uses_cta_group_2), (256, 16, true));
        let (_, tgmm_wide_k, _) = cheapest_gemm_request_for_layout(
            short_tgmm_req,
            &b300,
            (false, 1),
            GemmReads::NONE,
            |p, _| if p.tile_k == 64 { Ok(()) } else { Err(GemmPlanError::TileUnsupportedOnFamily) },
        ).expect("deferred pass must keep wider padded tile_k admissible when admit requires it");
        assert_eq!(tgmm_wide_k.tile_k, 64);

        // (e) Multi-stage pipelined Blackwell `tcgen05` weight-only drains TMEM once per tile
        //     (amortized across double-buffered turns), not once per K64 MMA substep.
        let wo_mx_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm, groups: 4, scale_mode: GemmScaleMode::WeightOnlyMxFp8,
            output_dtype: GemmOutputDType::F32, persistent: true, uses_pdl: false,
            ..request(512, 128, 512)
        };
        let wo_mx_plan = crate::codegen::gemm::plan::derive_gemm_plan(wo_mx_req, b300).unwrap();
        assert!(crate::codegen::gemm::plan::is_weight_only_tcgen05(wo_mx_req, wo_mx_plan) && wo_mx_plan.stages > 1);
        let wo_chains = gemm_chains(&wo_mx_req, &wo_mx_plan, b300.family, GemmReads::NONE, DrainMode::default(), false).unwrap();
        let wo_prod = wo_chains.iter().find(|c| c.products > 0.0).unwrap();
        assert!(wo_prod.products <= 1.0, "pipelined tcgen05 weight_only must drain once per tile, got products={}", wo_prod.products);

        // (f) Ampere A10/A100 dense BF16 peak: 8-warp (256 threads) adaptive (4x2)/(2x4) grid
        //     keeps per-thread accumulators <= 128 (zero register spills across 64..4096 rows),
        //     derives 2-CTA/SM 128x128x32 (5 stages on A100, 3 on A10), and admits 128x256x64x3.
        let a100 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let a10 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        for (label, facts, want_stages) in [("A100", a100, 5u32), ("A10", a10, 3u32)] {
            let p_128 = crate::codegen::gemm::plan::derive_gemm_plan(
                GemmPlanRequest {
                    output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false,
                    requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 32,
                    ..request(1024, 4096, 4096)
                },
                facts,
            ).unwrap();
            assert_eq!((p_128.warpgroups, p_128.threads_per_block, p_128.stages), (2, 256, want_stages), "{label}: {p_128:?}");
            let r_128 = gemm_resident_ctas(&GemmPlanRequest { persistent: true, ..request(1024, 4096, 4096) }, &p_128, &facts, GemmReads::NONE);
            assert_eq!(r_128, 2, "{label} 128x128x32x{want_stages} must reside 2 CTAs/SM, got {r_128}");
            for (m, k, n) in [
                (64u32, 4096u32, 4096u32), (128, 4096, 4096), (256, 4096, 4096),
                (512, 4096, 4096), (1024, 4096, 4096), (4096, 4096, 4096), (1024, 4096, 512),
            ] {
                let req = GemmPlanRequest { output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false, ..request(m, n, k) };
                let (_, sel, _) = cheapest_gemm_request_for_layout(req, &facts, (true, 1), GemmReads::NONE, |_, _| Ok(())).unwrap();
                let acc_regs = (sel.tile_m * sel.tile_n) / (sel.warpgroups * 128);
                assert!(
                    sel.warpgroups == 2 && sel.threads_per_block == 256 && acc_regs <= 128 && sel.stages >= 3,
                    "{label} {m}x{k}x{n}: expected 8-warp zero-spill >=3-stage plan, got {sel:?} (acc_regs={acc_regs})",
                );
            }
        }
        let p_a100_wide = crate::codegen::gemm::plan::derive_gemm_plan(
            GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false,
                requested_tile_m: 128, requested_tile_n: 256, requested_tile_k: 64,
                ..request(4096, 4096, 4096)
            },
            a100,
        ).unwrap();
        assert_eq!((p_a100_wide.warpgroups, p_a100_wide.threads_per_block, p_a100_wide.stages), (2, 256, 3));

        // (g) Blackwell cost reconciliation: Layout B M=128 halves per-CTA columns (64 vs 128 local
        //     rows), 4-CTA cluster launches use 33*4 = 132 simultaneous CTA slots across work/GBDT/ring,
        //     and buffered-stage ranking (`(stages - 1) * tile_k`) prefers K64 s6 (320) over K128 s3 (256).
        let req_4k = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false,
            ..request(4096, 4096, 4096)
        };
        let (p_f256_k64, _) = derive_gemm_plan_for_layout_cluster(
            GemmPlanRequest { requested_tile_m: 256, requested_tile_n: 256, requested_tile_k: 64, ..req_4k },
            b300, (true, 1), GemmReads::NONE, 2,
        ).unwrap();
        let (p_f256_k128, _) = derive_gemm_plan_for_layout_cluster(
            GemmPlanRequest { requested_tile_m: 256, requested_tile_n: 256, requested_tile_k: 128, ..req_4k },
            b300, (true, 1), GemmReads::NONE, 2,
        ).unwrap();
        let (p_b128_k64, _) = derive_gemm_plan_for_layout_cluster(
            GemmPlanRequest { requested_tile_m: 128, requested_tile_n: 256, requested_tile_k: 64, ..req_4k },
            b300, (true, 1), GemmReads::NONE, 2,
        ).unwrap();
        let (p_c4_k64, _) = derive_gemm_plan_for_layout_cluster(
            GemmPlanRequest { requested_tile_m: 256, requested_tile_n: 256, requested_tile_k: 64, ..req_4k },
            b300, (true, 1), GemmReads::NONE, 4,
        ).unwrap();
        assert_eq!((p_f256_k64.stages, p_f256_k128.stages, p_b128_k64.stages), (6, 3, 8));
        let cols_of = |p: &GemmLaunchPlan| {
            gemm_chains(&req_4k, p, b300.family, GemmReads::NONE, DrainMode::default(), false)
                .unwrap()
                .into_iter()
                .find(|c| c.columns > 0.0)
                .unwrap()
                .columns
        };
        assert!(
            (cols_of(&p_b128_k64) * 2.0 - cols_of(&p_f256_k64)).abs() < 1e-6,
            "Layout B M=128 must charge half the columns of Layout F M=256: b128={} f256={}",
            cols_of(&p_b128_k64),
            cols_of(&p_f256_k64),
        );
        assert_eq!(blackwell_wave_ctas(&p_f256_k64, &b300, 1), None);
        assert_eq!(blackwell_wave_ctas(&p_c4_k64, &b300, 1), Some(132));
        let target_b300 = priced_target(&b300).unwrap();
        let w_test = Work { flops: 2e12, device_bytes: 1e8, kernels: 1.0, ..Work::default() };
        let s_148 = launch_seconds_with_slots(&w_test, 2080, &target_b300, 1, 8.0, None, None);
        let s_132 = launch_seconds_with_slots(&w_test, 2080, &target_b300, 1, 8.0, None, Some(132));
        assert!(s_132 > s_148, "132-slot c4 (16 waves at 2080 CTAs) must cost more than 148-slot (15 waves): {s_132} vs {s_148}");
        let f_148 = rime_facts::gbdt::extract_residual_features(
            "b300",
            &[LaunchFeatureInput { work: w_test.clone(), programs: 2080, resident: 1, warps: 8.0, live_regs: 0.0, shared_bytes_cta: 220_000, wave_slots: None }],
            None, None,
        ).unwrap().0;
        let f_132 = rime_facts::gbdt::extract_residual_features(
            "b300",
            &[LaunchFeatureInput { work: w_test, programs: 2080, resident: 1, warps: 8.0, live_regs: 0.0, shared_bytes_cta: 220_000, wave_slots: Some(132) }],
            None, None,
        ).unwrap().0;
        assert!(f_132 > f_148, "132-slot c4 (16 waves on 132/148 SMs) physics floor must exceed 148-slot (15 waves): {f_132} vs {f_148}");
        let (_, sel_4k_k, _) = cheapest_gemm_request_for_layout(
            GemmPlanRequest { requested_tile_m: 256, requested_tile_n: 256, ..req_4k },
            &b300, (true, 1), GemmReads::NONE,
            |p, _| if p.cluster_ctas == 2 && matches!(p.tile_k, 64 | 128) { Ok(()) } else { Err(GemmPlanError::TileUnsupportedOnFamily) },
        ).unwrap();
        assert_eq!(
            (sel_4k_k.tile_k, sel_4k_k.stages), (64, 6),
            "buffered-stage tie-break must prefer 256x256x64 s6 (320 buffered K) over K128 s3 (256), got {sel_4k_k:?}"
        );
    }

    #[test]
    fn packed_read_pricing_keeps_weight_only_ahead_across_ampere_hopper_and_blackwell() {
        use crate::codegen::gemm::hooked::Packing;
        use crate::codegen::hooks::{Axis, Builder, Index};

        let a10 = NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm86).unwrap();
        let mxfp8_prog = {
            let mut b = Builder::new(1);
            let s = b
                .declare(
                    HookDtype::F8E8M0,
                    Index { group: true, row: Axis::EACH, col: Axis::Block(32) },
                )
                .unwrap();
            let code = b.lane(0).unwrap();
            let scale = b.read(s).unwrap();
            let y = b.binary(Binary::Mul, code, scale).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let build_nvfp4_prog = |group: u16| {
            crate::codegen::gemm::staging::test_nvfp4_read_program(group, true, None, Some(1.0 / 256.0))
        };
        let nvfp4_prog = build_nvfp4_prog(16);
        let mxfp8_read = Read { stored: Stored::Elements(MmaDType::F8E4M3), program: &mxfp8_prog };
        let nvfp4_packing = Packing::parse("g16 w2 p4.1.0").unwrap();
        let nvfp4_read = Read { stored: Stored::Packed(nvfp4_packing), program: &nvfp4_prog };

        let price_pair = |facts: NvidiaTargetFacts, groups: u32, m: u32, n: u32, k: u32, gathered: bool, nvfp4: bool| {
            let gather_mode = if gathered { GemmGatherMode::GatheredRows } else { GemmGatherMode::None };
            let read = if nvfp4 { nvfp4_read } else { mxfp8_read };
            let hooks = Hooks { a: None, b: Some(read), epilogue: None };
            let pro_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                groups,
                output_dtype: GemmOutputDType::F32,
                gather_mode,
                persistent: true,
                uses_pdl: false,
                ..request(m, n, k)
            };
            let gspec = crate::codegen::gemm::grouped::GroupedGemmSpec {
                target_sm: facts.target_sm,
                req: pro_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let pro_plan = crate::codegen::gemm::grouped::plan_grouped_gmm_called(
                gspec,
                facts,
                crate::codegen::gemm::grouped::GroupedCall {
                    hooks,
                    ..crate::codegen::gemm::grouped::GroupedCall::default()
                },
            )
            .unwrap()
            .launch_plan
            .unwrap();
            let (pro_work, _) = gemm_launch_geometry_with_hooks(
                &pro_req,
                &pro_plan,
                &facts,
                (hooks.reads(), OperandReadHooks::from_hooks(hooks)),
                false,
                DrainMode::default(),
            )
            .unwrap();
            assert!(
                pro_work.integer_operations > 0.0
                    && pro_work.l2_bytes > 0.0
                    && (pro_work.chains.len() >= 2
                        || pro_work.chains.first().is_some_and(|c| c.seconds > 0.0)),
                "{:?} prologue_b must price inline/settle decode work and consumer/producer chain: {pro_work:?}",
                facts.target_sm,
            );
            let pro_s = gemm_product_seconds(&pro_req, &pro_plan, &facts, false, hooks, false)
                .unwrap()
                .unwrap();
            let wo_req = GemmPlanRequest {
                scale_mode: if nvfp4 { GemmScaleMode::WeightOnlyNvFp4 } else { GemmScaleMode::WeightOnlyMxFp8 },
                ..pro_req
            };
            let wo_gspec = crate::codegen::gemm::grouped::GroupedGemmSpec {
                req: wo_req,
                ..gspec
            };
            let wo_plan = crate::codegen::gemm::grouped::plan_grouped_gmm_called(
                wo_gspec,
                facts,
                crate::codegen::gemm::grouped::GroupedCall::default(),
            )
            .unwrap()
            .launch_plan
            .unwrap();
            let wo_s = gemm_product_seconds(&wo_req, &wo_plan, &facts, false, Hooks::default(), false)
                .unwrap()
                .unwrap();
            (pro_plan, pro_s, wo_plan, wo_s)
        };

        let h100 = NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm90a).unwrap();
        let b300 = NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm103a).unwrap();
        // Every packed bank shape that regressed on A10, H100, or B300 silicon when prologue_b
        // underpriced decode work must decisively prefer native weight-only (`mxfp8_w` / `nvfp4_w`).
        for (label, facts, g, m, n, k, gath, nvfp4) in [
            ("A10 mxfp8 128x2048x768 decode", a10, 128u32, 512u32, 768u32, 2048u32, true, false),
            ("A10 mxfp8 32x768x2048 256x8", a10, 32, 2048, 2048, 768, true, false),
            ("A10 mxfp8 32x2048x768 64x8", a10, 32, 512, 768, 2048, true, false),
            ("A10 mxfp8 4x512x128 128/exp", a10, 4, 512, 128, 512, false, false),
            ("A10 nvfp4 32x768x2048 256x8", a10, 32, 2048, 2048, 768, true, true),
            ("A10 nvfp4 4x1024x512 decode", a10, 4, 24, 512, 1024, true, true),
            ("A10 nvfp4 4x512x128 128/exp", a10, 4, 512, 128, 512, false, true),
            ("A10 nvfp4 4x256x32 decode", a10, 4, 24, 32, 256, true, true),
            ("H100 mxfp8 4x1024x512 decode", h100, 4, 24, 512, 1024, true, false),
            ("H100 mxfp8 4x256x32 decode", h100, 4, 24, 32, 256, true, false),
            ("H100 nvfp4 4x256x32 decode", h100, 4, 24, 32, 256, true, true),
            ("B300 mxfp8 4x512x128 128/exp", b300, 4, 512, 128, 512, false, false),
        ] {
            let (pp, ps, wp, ws) = price_pair(facts, g, m, n, k, gath, nvfp4);
            assert!(
                ws < ps,
                "{label}: weight_only ({}x{}x{} st={} cg2={} = {:.3} us) must beat prologue_b ({}x{}x{} st={} cg2={} = {:.3} us)",
                wp.tile_m, wp.tile_n, wp.tile_k, wp.stages, wp.uses_cta_group_2, ws * 1e6,
                pp.tile_m, pp.tile_n, pp.tile_k, pp.stages, pp.uses_cta_group_2, ps * 1e6,
            );
        }

        // Verify staging precision details:
        // (1) F32 column-vectorized side address charges 1 address per 4 elements (not 8).
        let f32_vec_prog = {
            let mut b = Builder::new(1);
            let s = b.side(HookDtype::F32, Index::COL).unwrap();
            let x = b.lane(0).unwrap();
            let y = b.binary(Binary::Mul, x, s).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let f32_vec_prof = HookReadProfile::from_read(
            Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &f32_vec_prog }),
            Some(RawOperand::Elements(MmaDType::Bf16)),
            8,
            [64, 64],
            Some(64),
            1.0,
            0.0,
        );
        assert!((f32_vec_prof.int_ops - 1.0).abs() < 1e-9, "F32 vec4 side must charge 4/4=1.0 addr int/elem, got {}", f32_vec_prof.int_ops);

        // (2) N-minor B (`b_kn=true`) at `N=128, tile_k=32` pads by `64 / tile_k = 2x` (not `tile_n=128`).
        let nmin_hooks = Hooks { b: Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &f32_vec_prog }), ..Hooks::default() };
        let nmin_int_ops = |tile_k: u32| {
            let req = GemmPlanRequest {
                persistent: true, uses_pdl: false, requested_tile_m: 64, requested_tile_n: 128,
                requested_tile_k: tile_k, ..request(64, 128, 64)
            };
            let (plan, _) = derive_gemm_plan_for_layout(req, h100, (true, 1), nmin_hooks.reads()).unwrap();
            gemm_launch_geometry_with_hooks(
                &req, &plan, &h100, (nmin_hooks.reads(), OperandReadHooks::from_hooks(nmin_hooks)), true, DrainMode::default(),
            ).unwrap().0.integer_operations
        };
        let (k32_ops, k64_ops) = (nmin_int_ops(32), nmin_int_ops(64));
        assert!(
            (k32_ops / k64_ops - 2.0).abs() < 1e-6,
            "N-minor B Ktile=32 must incur 2x SETTLE_THREADS predication over Ktile=64: k32={k32_ops} k64={k64_ops}",
        );

        // (3) g16 vs g8 NVFP4 in `stages_rows`: verify exact 1/16 vs 1/8 held-scale reuse delta
        //     (`+1/8` scale convs/elem and `+11/8` int/elem including group-hoisted `selp` on g8 vs g16)
        //     and exact B300 hw vs Hopper `prmt.b32` 96-thread `(row, group)` decode delta (`+7/8` int/elem
        //     before Hopper's 96-thread `simd_pad`, `-0.5` conv/elem).
        let nv_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm, groups: 4, persistent: true, uses_pdl: false,
            requested_tile_m: 64, requested_tile_n: 192, requested_tile_k: 96,
            ..request(24, 576, 1152)
        };
        let nv_ops_per_elem = |facts: NvidiaTargetFacts, group: u16, spec: &str| {
            let prog = build_nvfp4_prog(group);
            let read = Read { stored: Stored::Packed(Packing::parse(spec).unwrap()), program: &prog };
            let hooks = Hooks { b: Some(read), ..Hooks::default() };
            let (plan, _) = derive_gemm_plan_for_layout(nv_req, facts, (false, 1), hooks.reads()).unwrap();
            let (work, _) = gemm_launch_geometry_with_hooks(
                &nv_req, &plan, &facts, (hooks.reads(), OperandReadHooks::from_hooks(hooks)), false, DrainMode::default(),
            ).unwrap();
            let (base, _) = gemm_launch_geometry_with_hooks(
                &nv_req, &plan, &facts, (GemmReads { a: None, b: None }, OperandReadHooks::NONE), false, DrainMode::default(),
            ).unwrap();
            let elems = f64::from(4 * 576u32.div_ceil(plan.tile_n) * plan.tile_n * 1152);
            ((work.integer_operations - base.integer_operations) / elems, (work.conversions - base.conversions) / elems)
        };
        let (b_g16_i, b_g16_c) = nv_ops_per_elem(b300, 16, "g16 w2 p4.1.0");
        let (b_g8_i, b_g8_c) = nv_ops_per_elem(b300, 8, "g8 w2 p4.1.0");
        let (h_g16_i, h_g16_c) = nv_ops_per_elem(h100, 16, "g16 w2 p4.1.0");
        assert!(
            ((b_g8_c - b_g16_c) - 0.125).abs() < 1e-6 && ((b_g8_i - b_g16_i) - 1.375).abs() < 1e-6,
            "g8 vs g16 must differ by +1/8 scale convs and +11/8 int ops/elem: g8=({b_g8_i},{b_g8_c}) g16=({b_g16_i},{b_g16_c})",
        );
        assert!(
            ((h_g16_i - b_g16_i) - 0.875).abs() < 1e-6 && ((b_g16_c - h_g16_c) - 0.5).abs() < 1e-6,
            "Hopper prmt vs B300 hw paired decode must differ by +0.875 int and -0.5 conv/elem: h=({h_g16_i},{h_g16_c}) b=({b_g16_i},{b_g16_c})",
        );

        // (4) Blackwell weight-only keeps `tile_m = 64` for 2-CTA/SM occupancy across both
        //     underfilled (`4x512x128`) and saturated (`8x1024x4096`) prefill, while honoring
        //     explicit `requested_tile_m = 128`.
        let wo_under = crate::codegen::gemm::plan::derive_gemm_plan(
            GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm, groups: 4, scale_mode: GemmScaleMode::WeightOnlyMxFp8,
                persistent: true, uses_pdl: false, ..request(512, 128, 512)
            },
            b300,
        ).unwrap();
        assert_eq!(wo_under.tile_m, 64, "underfilled 4x512x128 weight-only must keep tile_m=64: {wo_under:?}");
        let wo_sat_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm, groups: 8, scale_mode: GemmScaleMode::WeightOnlyMxFp8,
            persistent: true, uses_pdl: false, ..request(1024, 4096, 1024)
        };
        let wo_sat = crate::codegen::gemm::plan::derive_gemm_plan(wo_sat_req, b300).unwrap();
        assert_eq!(wo_sat.tile_m, 64, "saturated prefill weight-only keeps 2-CTA/SM tile_m=64: {wo_sat:?}");
        assert!(wo_sat.active_ctas >= b300.multiprocessors * 2, "wo_sat={wo_sat:?}");
        let wo_pin128 = crate::codegen::gemm::plan::derive_gemm_plan(
            GemmPlanRequest { requested_tile_m: 128, ..wo_sat_req },
            b300,
        ).unwrap();
        assert_eq!(wo_pin128.tile_m, 128, "explicit requested_tile_m=128 must stay honored: {wo_pin128:?}");

        // (5) Blackwell `ring_starved` applies only to single-CTA (`cluster_ctas == 1`) TMA rings
        //     (paired 2-CTA keeps K=256 s2 to avoid doubling cluster relays), underfilled M<=128
        //     defers empty-rank-1 paired tiles while preserving constrained admission, and M<=64
        //     `nk` keeps `64x32` instead of half-empty `128x32` while M>64 prefers `B64+`.
        let b300_spec = |m: u32, k: u32, n: u32, b_kn: bool| crate::codegen::gemm::Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest { persistent: true, uses_pdl: false, ..request(m, n, k) },
            b_kn,
            b_parts: 1,
            epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let plan_b300 = |m: u32, k: u32, n: u32, b_kn: bool| {
            crate::codegen::gemm::plan_stage4_gemm_with_facts(b300_spec(m, k, n, b_kn), b300)
                .unwrap()
                .launch_plan
                .unwrap()
        };
        let p_c1 = plan_b300(128, 4096, 6144, true);
        let req = b300_spec(128, 4096, 6144, true).req;
        beats_admitted_tile(req, b300, true, p_c1, (128, 64, 256, 4, 4));
        assert!(p_c1.uses_cta_group_2);
        let (_, p_c1_single, _) = cheapest_gemm_request_for_layout(
            GemmPlanRequest { persistent: true, uses_pdl: false, ..request(128, 6144, 4096) },
            &b300,
            (true, 1),
            GemmReads::NONE,
            |plan, _| {
                if plan.cluster_ctas == 1 {
                    Ok(())
                } else {
                    Err(GemmPlanError::TileUnsupportedOnFamily)
                }
            },
        )
        .expect("single-CTA B300 128x4096x6144 kn must remain admissible");
        assert_eq!(p_c1_single.cluster_ctas, 1);
        beats_admitted_tile(req, b300, true, p_c1_single, (64, 128, 64, 8, 1));
        let p_c2 = plan_b300(256, 4096, 6144, true);
        assert!(p_c2.uses_cta_group_2 && p_c2.stages >= 2, "p_c2={p_c2:?}");
        let p_m64 = plan_b300(64, 12288, 4096, false);
        assert!(p_m64.tile_m == 64 && p_m64.stages >= 3 && p_m64.cluster_ctas == 1, "p_m64={p_m64:?}");
        let p_m512 = plan_b300(512, 4096, 512, false);
        assert!(
            p_m512.swizzle.bytes() >= SwizzleMode::B64.bytes() && p_m512.stages >= 3,
            "p_m512={p_m512:?}",
        );
        let forced_2cta = cheapest_gemm_request_for_layout(
            GemmPlanRequest { persistent: true, uses_pdl: false, ..request(128, 4096, 4096) },
            &b300,
            (true, 1),
            GemmReads::NONE,
            |plan, _| {
                if plan.uses_cta_group_2 {
                    Ok(())
                } else {
                    Err(GemmPlanError::TileUnsupportedOnFamily)
                }
            },
        )
        .expect("deferred underfilled 2-CTA must stay reachable when admit requires uses_cta_group_2");
        assert!(forced_2cta.1.uses_cta_group_2);

        // (6) Compile-path (`plan_stage4_gemm_pair`) short-M Blackwell SplitPairs price the
        //     serial tail-only `L_ZERO_A` SMEM prologue (`ring::blackwell_dense_a_zero_bytes_per_cta`)
        //     and Phase A padded-row + Phase B valid-row coalesced SMEM, while keeping multi-stage
        //     SplitPairs on short-M `nk`/`kn` shapes and deferred 2-stage pins reachable.
        let pair_b300 = |m: u32, k: u32, n: u32, b_kn: bool| {
            crate::codegen::gemm::persistent::plan_stage4_gemm_pair(b300_spec(m, k, n, b_kn), b300, Hooks::default())
                .unwrap()
                .unwrap_or_else(|| panic!("expected SplitPair for {m}x{k}x{n} kn={b_kn}"))
                .sums
                .launch_plan
                .unwrap()
        };
        let p_nk64 = pair_b300(64, 12288, 2048, false);
        assert!(p_nk64.splits > 1 && p_nk64.stages >= 3, "p_nk64={p_nk64:?}");
        // Verify exact `L_ZERO_A` prologue and Phase A/B coalesced SMEM (`3 * coal_u`) on a pinned
        // `128x200x64` SplitPair where `tile_m > req.m`.
        let nk64_req = GemmPlanRequest {
            persistent: true, uses_pdl: false, requested_tile_m: 128, requested_tile_n: 200,
            requested_tile_k: 64, ..request(64, 4096, 12288)
        };
        let (p_nk64_pin, _) = derive_gemm_plan_for_layout(
            nk64_req.fp32_sums(), b300, (false, 1), GemmReads::NONE,
        ).unwrap();
        assert_eq!(
            (p_nk64_pin.tile_m, p_nk64_pin.tile_n, p_nk64_pin.tile_k, p_nk64_pin.stages, p_nk64_pin.splits),
            (128, 200, 64, 5, 7),
        );
        assert_eq!(
            crate::codegen::gemm::ring::blackwell_dense_a_zero_bytes_per_cta(
                &nk64_req.fp32_sums(),
                &p_nk64_pin,
            ),
            (128 - 64) * 64 * 2 * 5,
        );
        let mut nk64_work = None;
        product_price(
            &nk64_req, &p_nk64_pin, &b300, false, (GemmReads::NONE, Hooks::default()), DrainMode { pair: PairMode::Atomic, ..DrainMode::default() },
            |_, _, launches, _| -> Result<f64, ()> {
                nk64_work = Some(launches[0].work.clone());
                Ok(0.0)
            },
        ).unwrap().unwrap();
        let nk64_u = 64.0 * 4096.0 * 4.0 * 7.0;
        let nk64_staged = 21.0 * f64::from(12288u32 / 64) * f64::from((64 + 200) * 64 * 2);
        assert_eq!(nk64_work.unwrap().shared_bytes, nk64_staged + 3.0 * nk64_u);

        for (m, k, n, kn) in [(64, 4096, 6144, true), (64, 4096, 24576, true), (128, 12288, 6144, true)] {
            let p = pair_b300(m, k, n, kn);
            assert!(p.splits > 1 && p.stages >= 3, "pair ({m},{k},{n},kn={kn})={p:?}");
        }
        let saw_deeper = std::cell::Cell::new(false);
        let deferred_s2 = cheapest_gemm_request_for_layout(
            GemmPlanRequest {
                persistent: true, uses_pdl: false, requested_tile_m: 128, requested_tile_n: 200,
                ..request(64, 4096, 12288).fp32_sums()
            },
            &b300,
            (false, 1),
            GemmReads::NONE,
            |plan, _| {
                if plan.stages >= 3 {
                    saw_deeper.set(true);
                }
                if plan.cluster_ctas == 1 && plan.tile_k == 128 && plan.stages == 2 {
                    Ok(())
                } else {
                    Err(GemmPlanError::TileUnsupportedOnFamily)
                }
            },
        )
        .expect("deferred single-CTA 2-stage ring must stay reachable when pass-1 deeper rings are rejected");
        assert!(saw_deeper.get(), "pass 1 must evaluate and reject deeper >=3-stage candidates before pass 2");
        assert_eq!((deferred_s2.1.tile_k, deferred_s2.1.stages, deferred_s2.1.cluster_ctas), (128, 2, 1));

        // CLC dynamic launches run the full tile grid (`geometry.0`), not static `active_ctas`, so
        // multi-wave CLC short-M prologue pricing scales with full grid waves rather than 1 wave.
        let clc_req = GemmPlanRequest {
            persistent: true, uses_clc: true, uses_pdl: false,
            requested_tile_m: 128, requested_tile_n: 64, requested_tile_k: 64, requested_splits: 1,
            ..request(64, 16384, 1024)
        };
        let stat_req = GemmPlanRequest { uses_clc: false, ..clc_req };
        let clc_plan = crate::codegen::gemm::plan::derive_gemm_plan(clc_req, b300).unwrap();
        let stat_plan = crate::codegen::gemm::plan::derive_gemm_plan(stat_req, b300).unwrap();
        let zero_only = |req: &GemmPlanRequest, plan: &GemmLaunchPlan| {
            product_price(req, plan, &b300, false, (GemmReads::NONE, Hooks::default()), DrainMode::default(), |_, _, _, _| Ok::<f64, ()>(0.0))
                .unwrap()
                .unwrap()
        };
        let clc_z = zero_only(&clc_req, &clc_plan);
        let stat_z = zero_only(&stat_req, &stat_plan);
        assert!(
            clc_z > stat_z * 1.5,
            "CLC full-grid (256 tiles = 2 waves/SM) must charge 2x static persistent (148 CTAs = 1 wave/SM): clc={clc_z:?} stat={stat_z:?}",
        );

        // Compare conversion plus the ordinary product with the direct
        // packed routes on each side of the decode/prefill crossover.
        for (gpu, facts, g, k, n, each, want_decoded) in [
            ("H100", h100, 4u32, 512u32, 128u32, 128u32, false),
            ("H100", h100, 4, 512, 128, 1024, false),
            ("H100", h100, 4, 512, 128, 4096, true),
            ("H100", h100, 4, 2048, 768, 512, false),
            ("H100", h100, 4, 2048, 768, 1024, true),
            ("H100", h100, 4, 2048, 768, 4096, true),
            ("B300", b300, 4, 512, 128, 128, false),
            ("B300", b300, 4, 512, 128, 4096, false),
            ("B300", b300, 32, 2048, 768, 4096, true),
        ] {
            let m = g * each;
            let (_, pb_s, _, wo_s) = price_pair(facts, g, m, n, k, false, true);
            let ord_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm, groups: g, output_dtype: GemmOutputDType::F32,
                persistent: true, uses_pdl: false, ..request(m, n, k)
            };
            let ord_spec = crate::codegen::gemm::GroupedGemmSpec {
                target_sm: facts.target_sm, req: ord_req, b_kn: false, b_parts: 1,
                epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let ord_plan = crate::codegen::gemm::plan_grouped_gmm_called(
                ord_spec, facts, crate::codegen::gemm::GroupedCall::default(),
            )
                .unwrap()
                .launch_plan
                .unwrap();
            let ord_s = gemm_product_seconds(&ord_req, &ord_plan, &facts, false, Hooks::default(), false)
                .unwrap()
                .unwrap();
            let target = priced_target(&facts).unwrap();
            let rate = target.spec().memory_rate().unwrap();
            let launch_s = target.spec().launch_seconds().unwrap_or_default();
            let dec_s = launch_s + (f64::from(g) * f64::from(k) * f64::from(n) * (4.5 / 8.0 + 2.0)) / rate;
            let best_packed = pb_s.min(wo_s);
            let decoded_wins = ord_s + dec_s < best_packed;
            assert!(best_packed.is_finite() && best_packed > 0.0 && ord_s > 0.0 && dec_s > 0.0);
            assert_eq!(
                decoded_wins, want_decoded,
                "{gpu} {g}x{k}x{n} each={each}: wo={:.2}us pb={:.2}us ord+dec={:.2}us",
                wo_s * 1e6, pb_s * 1e6, (ord_s + dec_s) * 1e6,
            );
        }

        // (8) Small-M dense NVFP4 activates Split-K both unpinned on H100 (`64x768x8192`) and
        //     below `k_tiles = 8` on B300 (`64x1536x1536` at `tile_n=64, tile_k=256` -> `k_tiles=6`),
        //     while plain dense BF16 at `k_tiles = 2` (`128x4096x256`) keeps `splits == 1` via
        //     CM02 split-vs-unsplit competition; 1-WG Ampere dense packed-B (`32x64`, 128 threads)
        //     does not double-count inline decode execution in `walked`, while `copies_beside`
        //     grouped decode keeps its serialized consumer chain; A10 NVFP4 grouped prefill crosses
        //     over to decoded BF16 while decode stays in-place.
        let dense_nv_prog = crate::codegen::gemm::staging::test_nvfp4_read_program(16, false, None, Some(1.0 / 256.0));
        let dense_nv_read = Read { stored: Stored::Packed(nvfp4_packing), program: &dense_nv_prog };
        let dense_nv_hooks = Hooks { b: Some(dense_nv_read), ..Hooks::default() };
        for (tgt_facts, m, n, k, tn, tk) in [
            (h100, 64u32, 768u32, 8192u32, 0u32, 0u32),
            (b300, 64, 1536, 1536, 64, 256),
        ] {
            let dreq = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                output_dtype: GemmOutputDType::F32,
                persistent: true,
                uses_pdl: false,
                requested_tile_n: tn,
                requested_tile_k: tk,
                ..request(m, n, k)
            };
            let dspec = crate::codegen::gemm::Stage4GemmSpec {
                target_sm: tgt_facts.target_sm,
                req: dreq,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let dp = crate::codegen::gemm::plan_stage4_gemm_hooked(dspec, tgt_facts, dense_nv_hooks)
                .unwrap()
                .launch_plan
                .unwrap();
            assert!(
                dp.splits > 1 && (tk == 0 || (dp.tile_k == tk && k.div_ceil(dp.tile_k) < 8)),
                "{:?} dense NVFP4 {m}x{n}x{k} (tn={tn}, tk={tk}) must split K: {dp:?}",
                tgt_facts.target_sm,
            );
        }
        // Both 1-WG (128-thread) and 2-WG (256-thread) Ampere dense packed-B kernels execute
        // inline decode across every warp (`copier_threads == cta_threads`), keeping `exec_secs`
        // in `throughput` alone (zero duplicate `chain.seconds` when no L2 spill exposes latency),
        // while `copies_beside` grouped decode (`copier_threads = 128 < 256`) retains its chain.
        let a100 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let dense_ampere_work = |tile_m: u32| {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                output_dtype: GemmOutputDType::F32,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: tile_m,
                requested_tile_n: 64,
                requested_tile_k: 64,
                ..request(tile_m, 64, 256)
            };
            let (plan, _) =
                derive_gemm_plan_for_layout(req, a100, (false, 1), dense_nv_hooks.reads()).unwrap();
            let (work, _) = gemm_launch_geometry_with_hooks(
                &req,
                &plan,
                &a100,
                (dense_nv_hooks.reads(), OperandReadHooks::from_hooks(dense_nv_hooks)),
                false,
                DrainMode::default(),
            )
            .unwrap();
            (plan, work)
        };
        let (dense_1wg_plan, dense_1wg_work) = dense_ampere_work(32);
        assert_eq!(dense_1wg_plan.threads_per_block, 128);
        assert!(
            dense_1wg_work.integer_operations > 0.0
                && dense_1wg_work.chains.iter().all(|c| c.seconds == 0.0),
            "1-WG Ampere dense packed-B must not duplicate inline decode exec_secs in walked: {dense_1wg_work:?}",
        );
        let (dense_2wg_plan, dense_2wg_work) = dense_ampere_work(64);
        assert_eq!(dense_2wg_plan.threads_per_block, 256);
        assert!(
            dense_2wg_work.integer_operations > 0.0
                && dense_2wg_work.chains.iter().all(|c| c.seconds == 0.0),
            "2-WG Ampere dense packed-B (copier_threads == cta_threads) must not double-count inline decode exec_secs in walked: {dense_2wg_work:?}",
        );
        let beside_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            groups: 4,
            output_dtype: GemmOutputDType::F32,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 64,
            ..request(64, 64, 256)
        };
        let (beside_plan, _) =
            derive_gemm_plan_for_layout(beside_req, a100, (false, 1), dense_nv_hooks.reads()).unwrap();
        let (beside_work, _) = gemm_launch_geometry_with_hooks(
            &beside_req,
            &beside_plan,
            &a100,
            (dense_nv_hooks.reads(), OperandReadHooks::from_hooks(dense_nv_hooks)),
            false,
            DrainMode::default(),
        )
        .unwrap();
        assert_eq!(beside_plan.threads_per_block, 256);
        assert!(
            beside_work.chains.first().is_some_and(|c| c.seconds > 0.0),
            "copies_beside grouped packed-B (copier_threads < cta_threads) must retain serialized decode chain: {beside_work:?}",
        );
        // Plain dense BF16 at `k_tiles = 2` (`128x4096x256`) keeps `splits == 1` via CM02
        // split-vs-unsplit competition (avoiding zeroing-launch overhead for 1 K-step).
        let plain_k2_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            output_dtype: GemmOutputDType::F32,
            persistent: true,
            uses_pdl: false,
            ..request(128, 4096, 256)
        };
        let plain_k2_spec = crate::codegen::gemm::Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req: plain_k2_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let plain_k2_plan = crate::codegen::gemm::plan_stage4_gemm_with_facts(plain_k2_spec, h100)
            .unwrap()
            .launch_plan
            .unwrap();
        assert_eq!(plain_k2_plan.splits, 1, "plain BF16 128x4096x256 must keep splits=1: {plain_k2_plan:?}");
        for (g, k, n, each, want_decoded) in [
            (4u32, 2048u32, 768u32, 16u32, false),
            (4, 2048, 768, 4096, true),
            (32, 2048, 768, 16, false),
            (32, 2048, 768, 4096, true),
        ] {
            let m = g * each;
            let (_, pb_s, _, wo_s) = price_pair(a10, g, m, n, k, false, true);
            let ord_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm, groups: g, output_dtype: GemmOutputDType::F32,
                persistent: true, uses_pdl: false, ..request(m, n, k)
            };
            let ord_spec = crate::codegen::gemm::GroupedGemmSpec {
                target_sm: a10.target_sm, req: ord_req, b_kn: false, b_parts: 1,
                epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let ord_plan = crate::codegen::gemm::plan_grouped_gmm_called(
                ord_spec, a10, crate::codegen::gemm::GroupedCall::default(),
            )
                .unwrap()
                .launch_plan
                .unwrap();
            let ord_s = gemm_product_seconds(&ord_req, &ord_plan, &a10, false, Hooks::default(), false)
                .unwrap()
                .unwrap();
            let target = priced_target(&a10).unwrap();
            let rate = target.spec().memory_rate().unwrap();
            let launch_s = target.spec().launch_seconds().unwrap_or_default();
            let dec_s = launch_s + (f64::from(g) * f64::from(k) * f64::from(n) * (4.5 / 8.0 + 2.0)) / rate;
            let decoded_wins = ord_s + dec_s < pb_s.min(wo_s);
            assert_eq!(
                decoded_wins, want_decoded,
                "A10 {g}x{k}x{n} each={each}: wo={:.2}us pb={:.2}us ord+dec={:.2}us",
                wo_s * 1e6, pb_s * 1e6, (ord_s + dec_s) * 1e6,
            );
        }
    }

    #[test]
    fn blackwell_pair_and_hopper_split_grads_bwd_geometry_and_pricing() {
        use crate::codegen::attention::{
            AttentionCodegenSpec, AttentionDirection, AttentionLayout, AttentionSurface, plan_attention_with_facts,
        };
        use crate::codegen::attention::plan::{BackwardMakes, GRADIENTS_MADE};

        let mk_bwd_req = |seq: u32, hd: u32, dv: u32, mask: AttentionMask| AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            num_q_heads: 1, num_kv_heads: 1, value_dim: dv, makes: GRADIENTS_MADE,
            ..prefill(seq, hd, mask)
        };
        let mk_bwd_spec = |symbol: String, target_sm: TargetSm, (bq, bkv, st): (u32, u32, u32), (hd, dv): (u32, u32), cg2: bool, gqa: u32, swz: SwizzleMode, mask: AttentionMask, surface: AttentionSurface| {
            AttentionCodegenSpec {
                symbol, target_sm, direction: AttentionDirection::BackwardDkvDq, dtype: MmaDType::Bf16,
                block_q: bq, block_kv: bkv, head_dim: hd, value_dim: dv, stages: st,
                cluster_ctas: if cg2 { 2 } else { 1 }, allow_nonportable_cluster: false, uses_cta_group_2: cg2,
                uses_pdl: false, mask, softcap: false, gqa_ratio: gqa, swizzle: swz, surface, kv_splits: 1, packed_heads: 1,
            }
        };

        // 1. Blackwell `cta_group::2` 128x128 single-pass backward (`D=128 st=2` and `D=256 st=1`)
        //    prices pair TMA traffic, SMEM writes (including `dS_q`), cluster programs, and overlapped
        //    ring stages, beating 1-CTA split and two-pass schedules at `D=256`.
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let grid_z = (32u32, 8u32);
        let stationary_dq = BackwardMakes { key_grads: false, adds_query_grads: false, ..GRADIENTS_MADE };
        let two_pass_dkv = BackwardMakes { query_grads: false, adds_query_grads: false, ..GRADIENTS_MADE };
        for (hd, st, want_mult) in [(128u32, 2u32, 2.0f64), (256u32, 1u32, 1.5f64)] {
            let bshd32 = AttentionSurface { layout: AttentionLayout::Bshd, heads: 32, ..AttentionSurface::default() };
            let pair_spec = mk_bwd_spec(format!("pair_bwd_d{hd}"), TargetSm::Sm103a, (128, 128, st), (hd, hd), true, 4, SwizzleMode::B128, AttentionMask::Causal, bshd32);
            let planned = plan_attention_with_facts(&pair_spec, sm103).expect("pair bwd must plan");
            let pair_plan = planned.to_launch_plan();
            assert_eq!((pair_plan.cluster_ctas, pair_plan.uses_cta_group_2, pair_plan.stages), (2, true, st));
            let base_req = AttentionPlanRequest { batch: 2, ..mk_bwd_req(2048, hd, hd, AttentionMask::Causal) };
            let pair_req = AttentionPlanRequest { requested_block_q: 128, requested_block_kv: 128, requested_stages: st, ..base_req };
            let surface = AttentionCostSurface::default();
            let launches = attention_launch_geometry_with_grid(&pair_req, &pair_plan, grid_z, surface, &sm103)
                .expect("pair bwd geometry");
            assert_eq!(launches.len(), 1);
            let (work, (programs, _, threads, smem), _) = &launches[0];
            assert_eq!(*programs, i64::from(2048u32 / 128) * 2 * 2 * 8);
            assert_eq!((*threads, *smem), (384, planned.smem_bytes));
            assert_eq!(planned.threads_per_block, 384);
            let stage_bytes = 128.0 * f64::from(2 * hd) * 2.0;
            let chain = &work.chains[0];
            // Q-row and stats have two independent turns even with one
            // column slot. The single-slot schedule reloads both half columns.
            assert_eq!(chain.stages.get(), 2);
            assert_eq!(chain.whole_copies, 1.0);
            assert_eq!(chain.whole_copy_bytes, 0.5 * 128.0 * (3.0 * f64::from(hd)) * 2.0);
            assert!(chain.copies > 0.0);
            assert!((chain.copy_bytes / chain.copies - 0.5 * want_mult * stage_bytes).abs() < 1.0);
            let quote = |r: &AttentionPlanRequest, p: &AttentionLaunchPlan| {
                attention_plan_seconds_with_surface(r, p, grid_z, surface, &sm103).unwrap().unwrap()
            };
            let t_pair = quote(&pair_req, &pair_plan);
            let (req_one, plan_one) = cheapest_attention_request_with_surface_admit(base_req, grid_z, surface, &sm103, |_| Ok(())).unwrap();
            let t_one = quote(&req_one, &plan_one);
            let (req_dq, plan_dq) = cheapest_attention_request_with_surface_admit(
                AttentionPlanRequest { makes: stationary_dq, ..base_req }, grid_z, surface, &sm103, |_| Ok(()),
            ).unwrap();
            let (req_dkv, plan_dkv) = cheapest_attention_request_with_surface_admit(
                AttentionPlanRequest { makes: two_pass_dkv, ..base_req }, grid_z, surface, &sm103, |_| Ok(()),
            ).unwrap();
            let t_two = quote(&req_dq, &plan_dq) + quote(&req_dkv, &plan_dkv);
            if hd == 256 {
                // At D=256, 2-pass (`BackwardDq` + 2-CTA `Tcgen05PairedKeys64` `64x128 st=2`) beats 1-CTA
                // 2-pass (`128x64 st=1`), 1-pass `pair_bwd` (`128x128 st=1`), and 1-CTA split 1-pass.
                let pk64_spec = mk_bwd_spec(
                    "pk64_d256".into(),
                    TargetSm::Sm103a,
                    (64, 128, 2),
                    (256, 256),
                    true,
                    4,
                    SwizzleMode::B128,
                    AttentionMask::Causal,
                    AttentionSurface { separate_dq: true, ..bshd32 },
                );
                let pk64_plan = plan_attention_with_facts(&pk64_spec, sm103).expect("pk64 bwd must plan").to_launch_plan();
                assert_eq!((pk64_plan.cluster_ctas, pk64_plan.uses_cta_group_2, pk64_plan.stages), (2, true, 2));
                let pk64_req = AttentionPlanRequest {
                    makes: two_pass_dkv,
                    requested_block_q: 64,
                    requested_block_kv: 128,
                    requested_stages: 2,
                    ..base_req
                };
                let t_two_pk64 = quote(&req_dq, &plan_dq) + quote(&pk64_req, &pk64_plan);
                assert!(
                    t_two_pk64 < t_two && t_two_pk64 < t_pair && t_pair < t_one,
                    "sm103a D=256 expected 2-pass pk64 ({:.1} us) < 1-CTA 2-pass ({:.1} us) & pair st=1 ({:.1} us) < 1-CTA split ({:.1} us)",
                    t_two_pk64 * 1e6, t_two * 1e6, t_pair * 1e6, t_one * 1e6,
                );
            } else {
                // At D=128, 1-CTA `Tcgen05KeysFirst` (`64x128 st=3`, `1x` Q/dO L2, zero `P` SMEM, TMA bulk `dQ`)
                // beats both 2-CTA pair (`2x` Q/dO L2) and 2-pass (`dQ` + `dKV`).
                assert!(
                    t_one < t_pair && t_one < t_two,
                    "sm103a D=128 expected 1-CTA KeysFirst ({:.1} us) < pair ({:.1} us) and 2-pass ({:.1} us)",
                    t_one * 1e6, t_pair * 1e6, t_two * 1e6,
                );
            }
        }

        // 2. Exact `dQ` and `dKV` global reduction accounting across all routes:
        //    - Full 128x128 D=128 Blackwell pair (`gqa_splits=1`): 65,536 B -> 128 quad_reductions + 4096 control lanes.
        //    - Hopper `reduces_dq` (`D=Dv=128`): TMA `bulk_reductions == dq_l2`, zero `pair_reductions`.
        //    - Hopper non-TMA fallback (`D=128, Dv=64, !split_grads`): `pair_reductions == dq_l2 / 256`, zero `bulk_reductions`.
        //    - Hopper `kv_split` (`64x128 st=2`, `D=128 Dv=64 !split_grads`): 2 consumer WGs -> `64 KiB` L2, `256` pairs.
        //    - Hopper `D=128 Dv=64 64x128 st=2 split_grads=true`: TMA bulk + dedicated `dQ` (`177 KiB`).
        //    - Hopper `two_walk_wide` + `has_key_rope` + `gqa_splits=2`: `dK` `v4` (`quad`+`control`), `dV` `v2` (`pair`).
        //    - Ampere `sm_80`: scalar `global_reductions == dq_l2 / 128`.
        let unit_pair_spec = mk_bwd_spec("pair_unit_128".into(), TargetSm::Sm103a, (128, 128, 1), (128, 128), true, 1, SwizzleMode::B128, AttentionMask::Full, AttentionSurface::default());
        let unit_pair_plan = plan_attention_with_facts(&unit_pair_spec, sm103).unwrap().to_launch_plan();
        let unit_bwd_req = AttentionPlanRequest {
            requested_block_q: 128, requested_block_kv: 128, requested_stages: 1,
            ..mk_bwd_req(128, 128, 128, AttentionMask::Full)
        };
        let (unit_pair_w, _) =
            backward_attention_work_with_grid(&unit_bwd_req, &unit_pair_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        assert_eq!((unit_pair_w.quad_reductions, unit_pair_w.control), (128.0, 4096.0));

        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let h_bulk_req = AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 64, ..unit_bwd_req };
        let h_bulk_plan = derive_attention_plan(h_bulk_req, sm90).unwrap();
        let (h_bulk_w, _) =
            backward_attention_work_with_grid(&h_bulk_req, &h_bulk_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        let h_dq_bytes = 4.0 * 64.0 * 128.0 * 4.0;
        assert_eq!((h_bulk_w.bulk_reductions, h_bulk_w.pair_reductions), (h_dq_bytes, 0.0));

        let h_pair_req = AttentionPlanRequest { value_dim: 64, ..h_bulk_req };
        let h_pair_plan = derive_attention_plan(h_pair_req, sm90).unwrap();
        let (h_pair_w, _) =
            backward_attention_work_with_grid(&h_pair_req, &h_pair_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        assert_eq!((h_pair_w.bulk_reductions, h_pair_w.pair_reductions), (0.0, h_dq_bytes / 256.0));

        let h_kv_split_req = AttentionPlanRequest {
            seq_q: 64, seq_kv: 128, head_dim: 128, value_dim: 64,
            requested_block_q: 64, requested_block_kv: 128, requested_stages: 2,
            ..unit_bwd_req
        };
        let h_kv_split_plan = derive_attention_plan(h_kv_split_req, sm90).unwrap();
        let (h_kv_w, _) =
            backward_attention_work_with_grid(&h_kv_split_req, &h_kv_split_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        let (h_kv_dkv_w, _) = backward_attention_work_with_grid(
            &AttentionPlanRequest { makes: two_pass_dkv, ..h_kv_split_req },
            &h_kv_split_plan, (1, 1), AttentionCostSurface::default(),
        ).unwrap();
        assert_eq!((h_kv_w.bulk_reductions, h_kv_w.pair_reductions, h_kv_w.l2_bytes - h_kv_dkv_w.l2_bytes), (0.0, 256.0, 65_536.0));
        let h_kv_bulk_req = AttentionPlanRequest { value_dim: 128, ..h_kv_split_req };
        let h_kv_bulk_plan = derive_attention_plan(h_kv_bulk_req, sm90).unwrap();
        let (h_kv_bulk_w, _) =
            backward_attention_work_with_grid(&h_kv_bulk_req, &h_kv_bulk_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        assert_eq!((h_kv_bulk_w.bulk_reductions, h_kv_bulk_w.pair_reductions), (32_768.0, 0.0));

        let h_kv_sg_req = AttentionPlanRequest { split_grads: true, ..h_kv_split_req };
        let h_kv_sg_plan = derive_attention_plan(h_kv_sg_req, sm90).unwrap();
        assert_eq!(h_kv_sg_plan.smem_bytes, 177 * 1024);
        let (h_kv_sg_w, _) =
            backward_attention_work_with_grid(&h_kv_sg_req, &h_kv_sg_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        assert_eq!((h_kv_sg_w.bulk_reductions, h_kv_sg_w.pair_reductions), (32_768.0, 0.0));
        let sg_surf = AttentionSurface { split_grads: true, ..AttentionSurface::default() };
        let h_kv_sg_spec = mk_bwd_spec("hopper_d128_dv64_sg_ded_dq".into(), TargetSm::Sm90a, (64, 128, 2), (128, 64), false, 1, SwizzleMode::B128, AttentionMask::Full, sg_surf);
        let h_kv_sg_gen = crate::codegen::attention::emit_attention_ptx_with_facts(&h_kv_sg_spec, sm90)
            .expect("Hopper D=128 Dv=64 64x128 st=2 split_grads must emit dedicated dQ cleanly");
        assert_eq!(h_kv_sg_gen.smem_bytes, 177 * 1024);

        let h_rope_req = AttentionPlanRequest {
            seq_q: 64, seq_kv: 64, num_q_heads: 2, num_kv_heads: 1, head_dim: 256, value_dim: 256,
            requested_block_q: 64, requested_block_kv: 64, requested_stages: 1,
            ..unit_bwd_req
        };
        let h_rope_plan = derive_attention_plan(h_rope_req, sm90).unwrap();
        let h_rope_surf = AttentionCostSurface {
            has_spans: true, has_dropout: true, has_key_rope: true, gqa_splits: 2,
            ..AttentionCostSurface::default()
        };
        let (h_rope_w, _) = backward_attention_work_with_grid(&h_rope_req, &h_rope_plan, (1, 1), h_rope_surf).unwrap();
        let (h_no_rope_w, _) = backward_attention_work_with_grid(
            &h_rope_req,
            &h_rope_plan,
            (1, 1),
            AttentionCostSurface { has_key_rope: false, ..h_rope_surf },
        )
        .unwrap();
        let dk_or_dv_l2 = 64.0 * 256.0 * 4.0 * 2.0;
        let loop_ctrl = 2.0 * 2.0 * 2.0 * f64::from(h_rope_plan.threads_per_block);
        assert_eq!(
            (h_rope_w.quad_reductions, h_rope_w.control, h_no_rope_w.control, h_rope_w.pair_reductions),
            (dk_or_dv_l2 / 512.0, loop_ctrl + dk_or_dv_l2 / 16.0, loop_ctrl, dk_or_dv_l2 / 256.0)
        );
        // Hopper `two_walk_wide` (`64x64 D=256`): Pass::Values skips `dP` and Pass::Keys skips `dV`,
        // so per-tile SMEM is `2*stage + P/dS + 5*Q + 3*dO` (not `2x` full single-pass).
        let stage64_256 = 64.0 * 256.0 * 2.0;
        let p64_64 = 2.0 * 64.0 * 64.0 * 2.0;
        let want_two_walk_shared =
            2.0 * (2.0 * (2.0 * stage64_256) + p64_64 + 5.0 * stage64_256 + 3.0 * stage64_256)
                + 2.0 * (2.0 * stage64_256);
        assert_eq!(h_rope_w.shared_bytes, want_two_walk_shared, "Hopper two_walk_wide must charge exact per-pass SMEM reads");

        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let a_plan = derive_attention_plan(h_bulk_req, sm80).unwrap();
        let (a_w, _) =
            backward_attention_work_with_grid(&h_bulk_req, &a_plan, (1, 1), AttentionCostSurface::default()).unwrap();
        assert_eq!(a_w.global_reductions, h_dq_bytes / 128.0);

        // 3. Hopper `sm_90a` optional dedicated `dQ` staging fits when room remains (`64x128 D=128 st=2 split_grads`:
        //    225 KiB = 193 base + 32 dQ) and falls back to stage-`t` reuse when tight pins leave no room
        //    (`64x128 D=Dv=96 st=4 split_grads B64`: 225 KiB, NOT 249 KiB).
        let hopper_sg = AttentionPlanRequest {
            batch: 2, num_q_heads: 16, num_kv_heads: 4,
            requested_block_q: 64, requested_block_kv: 128, requested_stages: 2, split_grads: true,
            ..mk_bwd_req(2048, 128, 128, AttentionMask::Causal)
        };
        let h_plan = derive_attention_plan(hopper_sg, sm90).expect("Hopper 64x128 st=2 split_grads must fit");
        assert_eq!((h_plan.block_q, h_plan.block_kv, h_plan.stages, h_plan.threads_per_block, h_plan.smem_bytes), (64, 128, 2, 384, 225 * 1024));

        let tight_req = AttentionPlanRequest { head_dim: 96, value_dim: 96, mask: AttentionMask::Full, requested_stages: 4, ..hopper_sg };
        let tight_plan = derive_attention_plan(tight_req, sm90)
            .expect("Hopper 64x128 D=96 st=4 split_grads must stay admissible via stage reuse");
        assert_eq!(tight_plan.smem_bytes, 225 * 1024);
        let tight_spec = mk_bwd_spec("hopper_d96_st4_stage_reuse".into(), TargetSm::Sm90a, (64, 128, 4), (96, 96), false, 4, SwizzleMode::B64, AttentionMask::Full, sg_surf);
        let tight_gen = crate::codegen::attention::emit_attention_ptx_with_facts(&tight_spec, sm90)
            .expect("Hopper 64x128 D=96 st=4 split_grads B64 must emit and audit cleanly");
        assert_eq!(tight_gen.smem_bytes, 225 * 1024);

        // 4. `PlannedAttentionKernel::to_launch_plan` matches output-form delta (1 stage, vector when `!accurate`).
        for accurate in [false, true] {
            let delta_surf = AttentionSurface { delta: true, dq_only: true, accurate, ..AttentionSurface::default() };
            let delta_spec = mk_bwd_spec("delta_to_plan".into(), TargetSm::Sm103a, (64, 128, 2), (128, 128), false, 1, SwizzleMode::B128, AttentionMask::Causal, delta_surf);
            let lp = plan_attention_with_facts(&delta_spec, sm103).unwrap().to_launch_plan();
            assert_eq!((lp.uses_tensor_core, lp.stages, lp.block_kv), (accurate, 1, 64));
        }

        // 5. Blackwell forward 2-CTA promotion and register residency cap:
        //    - 4-CTA-capable `128x64 D=Dv=64 st=2` (49 KiB, TMEM 128) stays 192 threads -> 4 CTAs/SM.
        //    - Exact 2-CTA `128x64 D=128 Dv=64 st=2` (81 KiB, TMEM 128) promotes to 256 threads -> 2 CTAs/SM.
        //    - Persistent decode `64x64 D=Dv=64 st=2` (TMEM 128, 4-CTA SMEM) runs 256 threads with
        //      `setmaxnreg (40, 208)` (31,744 regs/CTA) -> capped at 2 CTAs/SM, not 4.
        //    - `block_kv = 128` stays 192 threads.
        let quad_req = AttentionPlanRequest {
            batch: 2,
            num_q_heads: 16,
            num_kv_heads: 16,
            requested_block_q: 128,
            requested_block_kv: 64,
            requested_stages: 2,
            ..prefill(1024, 64, AttentionMask::Causal)
        };
        let quad_plan = derive_attention_plan(quad_req, sm103).unwrap();
        let quad_entries = attention_launch_entries_with_grid(
            &quad_req,
            &quad_plan,
            (1, 1),
            AttentionCostSurface::default(),
            &sm103,
        )
        .unwrap()
        .unwrap();
        assert_eq!(quad_entries[0].1.2, 192, "4-CTA-capable 128x64 D=64 st=2 must stay 192 threads");
        assert_eq!(quad_entries[0].1.1, 4, "4-CTA-capable 128x64 D=64 st=2 must retain 4 CTAs/SM");
        let promo_req = AttentionPlanRequest { head_dim: 128, ..quad_req };
        let promo_plan = derive_attention_plan(promo_req, sm103).unwrap();
        let promo_entries = attention_launch_entries_with_grid(
            &promo_req,
            &promo_plan,
            (1, 1),
            AttentionCostSurface::default(),
            &sm103,
        )
        .unwrap()
        .unwrap();
        assert_eq!(promo_entries[0].1.2, 256, "exact 2-CTA 128x64 D=128 Dv=64 st=2 must promote to 256 threads");
        assert_eq!(promo_entries[0].1.1, 2, "promoted 256-thread CTA must sustain 2 CTAs/SM");
        let pdec_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeDirect,
            batch: 1024,
            seq_q: 1,
            seq_kv: 512,
            num_q_heads: 4,
            num_kv_heads: 1,
            head_dim: 32,
            value_dim: 64,
            mask: AttentionMask::Full,
            requested_block_q: 64,
            requested_block_kv: 32,
            requested_stages: 3,
            ..quad_req
        };
        let pdec_plan = derive_attention_plan(pdec_req, sm103).unwrap();
        let pdec_entries = attention_launch_entries_with_grid(
            &pdec_req,
            &pdec_plan,
            (1, 1),
            AttentionCostSurface { persistent_decode: true, ..AttentionCostSurface::default() },
            &sm103,
        )
        .unwrap()
        .unwrap();
        assert_eq!(pdec_entries[0].1.2, 256, "persistent decode must run 256 threads");
        assert_eq!(pdec_entries[0].1.1, 2, "persistent setmaxnreg (40, 208) = 31,744 regs/CTA caps residency at 2 CTAs/SM, not 4");
        let wide_kv_req = AttentionPlanRequest { requested_block_kv: 128, ..promo_req };
        let wide_kv_plan = derive_attention_plan(wide_kv_req, sm103).unwrap();
        assert_eq!(wide_kv_plan.threads_per_block, 192, "block_kv=128 score bank must stay 192 threads to avoid spills");

        // 6. Packed prefill cost vs emitted grid parity (`B=1, Hq=32, Hkv=4, S=16, block_q=128, pk=8`):
        //    Forward and `BackwardDq` launch 4 CTAs (not 32), `BackwardDkvDq` runs group=1 (no 8x GQA loop),
        //    and `SingleVisit` shrinks TMEM using `tile_tokens = 16` + packed group=1 under `window=1`.
        let pk_surf = AttentionSurface {
            layout: crate::codegen::attention::AttentionLayout::Bshd,
            heads: 32,
            separate_dq: true,
            ..AttentionSurface::default()
        };
        let pk_fwd_spec = AttentionCodegenSpec {
            direction: AttentionDirection::Forward,
            packed_heads: 8,
            ..mk_bwd_spec(
                "packed_prefill_fwd_cost".into(),
                TargetSm::Sm103a,
                (128, 64, 2),
                (128, 128),
                false,
                8,
                SwizzleMode::B128,
                AttentionMask::Causal,
                AttentionSurface { separate_dq: false, ..pk_surf },
            )
        };
        let grid_ctas = |abi: &crate::codegen::abi::FormalKernelAbi, arg0_dims: &[u64]| -> i64 {
            abi.grid_rules
                .iter()
                .map(|r| match *r {
                    crate::codegen::abi::GridDimRule::Fixed(n) => i64::from(n),
                    crate::codegen::abi::GridDimRule::EqArgDim { dim, .. } => arg0_dims[dim as usize] as i64,
                    crate::codegen::abi::GridDimRule::CeilDivArgDim { dim, div, mul, .. } => {
                        ((arg0_dims[dim as usize]).div_ceil(u64::from(div)) * u64::from(mul)) as i64
                    }
                    other => panic!("unexpected grid rule {other:?}"),
                })
                .product()
        };
        let pk_fwd_planned = plan_attention_with_facts(&pk_fwd_spec, sm103).unwrap();
        let pk_fwd_plan = pk_fwd_planned.to_launch_plan();
        let pk_fwd_req = AttentionPlanRequest {
            batch: 1,
            num_q_heads: 32,
            num_kv_heads: 4,
            seq_q: 16,
            seq_kv: 16,
            head_dim: 128,
            value_dim: 128,
            ..promo_req
        };
        let pk_fwd_entries = attention_launch_entries_with_grid(
            &pk_fwd_req,
            &pk_fwd_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&pk_fwd_spec.surface, MmaDType::Bf16, 1),
            &sm103,
        )
        .unwrap()
        .unwrap();
        let fwd_ctas = grid_ctas(&pk_fwd_planned.formal_abi, &[1, 16, 32, 128]);
        assert_eq!((pk_fwd_entries[0].1.0, fwd_ctas), (4, 4), "packed Fwd B=1 Hq=32 Hkv=4 S=16 bq=128 pk=8 must price 4 CTAs");
        // Packed causal forward (`packed_heads=8` and `packed_heads=4` `groups=2`) receives exact derived
        // global longest-first wave-tail barriers matching `can_causal_fwd_grid_remap`.
        for pk in [8u32, 4u32] {
            let pk_long_plan = AttentionLaunchPlan { gqa_packed_q: true, gqa_group_tile: pk, ..pk_fwd_plan };
            let pk_long_req = AttentionPlanRequest {
                batch: 2,
                seq_q: 4096,
                seq_kv: 4096,
                mask: AttentionMask::Causal,
                ..pk_fwd_req
            };
            let pk_long_entries = attention_launch_entries_with_grid(
                &pk_long_req,
                &pk_long_plan,
                (1, 1),
                AttentionCostSurface::from_surface(&pk_fwd_spec.surface, MmaDType::Bf16, 1),
                &sm103,
            )
            .unwrap()
            .unwrap();
            let (programs, resident, ..) = pk_long_entries[0].1;
            let tile_toks = pk_long_plan.block_q / pk;
            let tiles = prefill_key_tiles(&pk_long_req, tile_toks, pk_long_plan.block_kv);
            let copies = (programs as u64) / (tiles.len() as u64);
            let slots = u64::from(sm103.multiprocessors) * (resident as u64);
            let expected_barriers = causal_wave_chain_tiles(&tiles, copies, slots, 1, 1);
            let max_tiles = f64::from(4096u32 / pk_long_plan.block_kv);
            assert!(
                expected_barriers < max_tiles && (pk_long_entries[0].0.chains[0].barriers - expected_barriers).abs() < 1e-9,
                "packed causal fwd pk={pk} barriers {} must equal derived wave average {expected_barriers} (< {max_tiles})",
                pk_long_entries[0].0.chains[0].barriers,
            );
        }
        // 2-turn wave scheduling (`Tcgen05PairedKeys64`) applies `div_ceil(2)` to each integral wave maximum:
        assert_eq!(causal_wave_chain_tiles(&[3], 1, 1, 1, 2), 2.0);
        assert_eq!(causal_wave_chain_tiles(&[5, 3], 1, 1, 1, 2), 2.5);
        let odd_kf_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            batch: 1,
            seq_q: 384,
            seq_kv: 128,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 128,
            value_dim: 128,
            mask: AttentionMask::Full,
            requested_block_q: 128,
            requested_block_kv: 128,
            requested_stages: 1,
            ..pk_fwd_req
        };
        let odd_kf_plan = derive_attention_plan(odd_kf_req, sm103).unwrap();
        let (odd_kf_w, _, odd_kf_imb) = backward_attention_work_with_grid_waves(
            &odd_kf_req,
            &odd_kf_plan,
            (1, 1),
            AttentionCostSurface::default(),
            1,
            (148, 148, TargetSm::Sm103a),
            false,
            Some(2),
            false,
            false,
            false,
            None,
        )
        .unwrap();
        assert_eq!(odd_kf_w.chains[0].barriers, 3.0, "3-tile GQA=1 128x128 walk must charge 3 single-turn steps");
        assert_eq!(odd_kf_imb, None, "single-wave uniform walk must carry no partial-wave imbalance override");

        // 7. Ampere A100 (`sm_80`) and A10 (`sm_86`) pure-physics prefill forward & `output_only` backward ranking
        //    plus causal partial-wave scoping (uniform grid, deterministic backward, and zero-fill stay unrounded).
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let out_only_bshd = AttentionSurface { layout: AttentionLayout::Bshd, heads: 32, output_only: true, ..AttentionSurface::default() };
        let out_only_cost = AttentionCostSurface::from_surface(&out_only_bshd, MmaDType::Bf16, 1);
        assert!(!out_only_cost.has_mma_sync_bwd_q2f_extras, "output_only must admit q_2frag backward on Ampere");
        let assert_is_q2f = |b_req: AttentionPlanRequest, plan: &AttentionLaunchPlan, label: &str| {
            let walks_keys = crate::codegen::attention::plan::backward_walks_keys(true, b_req.makes);
            let kv_2f = crate::codegen::attention::bwd::mma_sync_bwd_kv_2frag_shape(
                false, walks_keys, b_req.makes.key_grads, b_req.dtype, b_req.split_grads, false,
                plan.threads_per_block, plan.block_kv, plan.head_dim, plan.value_dim,
            );
            assert!(
                crate::codegen::attention::bwd::mma_sync_bwd_q_2frag_shape(
                    kv_2f, b_req.makes.adds_query_grads, b_req.dtype, plan.stages, b_req.mask, b_req.softcap,
                    plan.gqa_group_tile, plan.block_q, plan.block_kv,
                    b_req.head_dim, plan.head_dim, b_req.value_dim, plan.value_dim,
                ),
                "{label} must execute q_2frag schedule",
            );
        };
        for (gpu, hw, batch, seq, hd, mask, (split_fwd, exact_fwd), want_bwd) in [
            ("A100", sm80, 1u32, 4096u32, 64u32, AttentionMask::Causal, ((128u32, 64u32, 1u32), true), Some(((128u32, 128u32, 2u32), true))),
            ("A100", sm80, 1, 4096, 128, AttentionMask::Causal, ((128, 64, 1), true), Some(((64, 128, 2), true))),
            ("A100", sm80, 1, 4096, 256, AttentionMask::Causal, ((128, 96, 1), true), None),
            // A10 (`sm_86`) has no pinned L2/atomic/clocked catalog facts yet (`l2_rate == None`): `B=9 S=1024 Full`
            // (exact 72-SM waves) selects split-KV fwd & `q_2frag` bwd directly, while `1x4096 Causal` compares the
            // selector winner against both admitted split-KV/`q_2frag` and narrow-diagonal contenders.
            ("A10", sm86, 9, 1024, 64, AttentionMask::Full, ((128, 128, 1), true), Some(((64, 128, 2), true))),
            ("A10", sm86, 9, 1024, 128, AttentionMask::Full, ((128, 64, 1), true), Some(((64, 64, 1), true))),
            ("A10", sm86, 1, 4096, 64, AttentionMask::Causal, ((128, 128, 1), false), Some(((64, 128, 2), false))),
            ("A10", sm86, 1, 4096, 128, AttentionMask::Causal, ((128, 64, 1), false), Some(((64, 64, 1), false))),
            ("A10", sm86, 1, 4096, 256, AttentionMask::Causal, ((64, 64, 1), true), None),
        ] {
            let f_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                batch,
                seq_q: seq,
                seq_kv: seq,
                num_q_heads: 32,
                num_kv_heads: 8,
                head_dim: hd,
                value_dim: hd,
                mask,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 0,
                ..mk_bwd_req(seq, hd, hd, mask)
            };
            let (_, f_plan) = cheapest_attention_request_with_surface_admit(
                f_req, (1, 1), AttentionCostSurface::default(), &hw, |_| Ok(()),
            ).unwrap();
            let got_fwd = (f_plan.block_q, f_plan.block_kv, f_plan.stages);
            if exact_fwd {
                assert_eq!(
                    got_fwd, split_fwd,
                    "{gpu} D={hd} {mask:?} fwd must select split-KV tile {split_fwd:?}, got {got_fwd:?}",
                );
                assert!(
                    mma_sync_fwd_split_kv_frags(&f_req, &f_plan, AttentionCostSurface::default()).is_some(),
                    "{gpu} D={hd} {mask:?} winning forward plan must execute split-KV schedule",
                );
            } else {
                // A10 D=64/128 Causal trades 1.5% causal diagonal overshoot on `128x{128,64} st=1` split-KV against
                // 2-stage `64x64 st=2`: verify both contenders are admitted and the selector picks the faster one.
                let surf = AttentionCostSurface::default();
                let p_split = derive_attention_plan(
                    AttentionPlanRequest {
                        requested_block_q: split_fwd.0,
                        requested_block_kv: split_fwd.1,
                        requested_stages: split_fwd.2,
                        ..f_req
                    },
                    hw,
                ).unwrap();
                assert!(
                    mma_sync_fwd_split_kv_frags(&f_req, &p_split, surf).is_some(),
                    "{gpu} D={hd} {split_fwd:?} contender must execute split-KV schedule",
                );
                let p_64_st1 = derive_attention_plan(
                    AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 64, requested_stages: 1, ..f_req },
                    hw,
                ).unwrap();
                assert!(
                    mma_sync_fwd_split_kv_frags(&f_req, &p_64_st1, surf).is_some(),
                    "{gpu} D={hd} (64, 64, 1) contender must execute split-KV schedule",
                );
                let p_st2 = derive_attention_plan(
                    AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 64, requested_stages: 2, ..f_req },
                    hw,
                ).unwrap();
                let t_split = attention_analytic_seconds_with_grid(&f_req, &p_split, (1, 1), surf, &hw).unwrap().unwrap();
                let t_64_st1 = attention_analytic_seconds_with_grid(&f_req, &p_64_st1, (1, 1), surf, &hw).unwrap().unwrap();
                let t_st2 = attention_analytic_seconds_with_grid(&f_req, &p_st2, (1, 1), surf, &hw).unwrap().unwrap();
                let t_win = attention_analytic_seconds_with_grid(&f_req, &f_plan, (1, 1), surf, &hw).unwrap().unwrap();
                let best_t = t_split.min(t_64_st1).min(t_st2);
                assert!(
                    got_fwd == split_fwd || got_fwd == (64, 64, 1) || got_fwd == (64, 64, 2),
                    "{gpu} D={hd} Causal got unexpected fwd tile {got_fwd:?}",
                );
                assert!(t_win <= best_t + 1e-12, "{gpu} D={hd} Causal winner {t_win:.6e}s > best {best_t:.6e}s");
            }
            if let Some((q2f_tile, exact)) = want_bwd {
                let b_req = AttentionPlanRequest { kind: AttentionScheduleKind::PrefillBackward, ..f_req };
                let (_, b_plan) = cheapest_attention_request_with_surface_admit(
                    b_req, (1, 1), out_only_cost, &hw, |_| Ok(()),
                ).unwrap();
                let got_bwd = (b_plan.block_q, b_plan.block_kv, b_plan.stages);
                if exact {
                    assert!(
                        got_bwd == q2f_tile || (hd == 64 && got_bwd == (64, 64, 2)),
                        "{gpu} D={hd} {mask:?} output_only bwd must select q_2frag tile {q2f_tile:?} (or 64x64 st=2 at D=64), got {got_bwd:?}",
                    );
                    assert_is_q2f(b_req, &b_plan, &format!("{gpu} D={hd} {mask:?} winning bwd"));
                } else {
                    let p_q2f = derive_attention_plan(
                        AttentionPlanRequest {
                            requested_block_q: q2f_tile.0,
                            requested_block_kv: q2f_tile.1,
                            requested_stages: q2f_tile.2,
                            ..b_req
                        },
                        hw,
                    ).unwrap();
                    assert_is_q2f(b_req, &p_q2f, &format!("{gpu} D={hd} {mask:?} q_2frag contender"));
                    let p_32 = derive_attention_plan(
                        AttentionPlanRequest { requested_block_q: 32, requested_block_kv: 32, requested_stages: 2, ..b_req },
                        hw,
                    ).unwrap();
                    let t_q2f = attention_analytic_seconds_with_grid(&b_req, &p_q2f, (1, 1), out_only_cost, &hw).unwrap().unwrap();
                    let t_32 = attention_analytic_seconds_with_grid(&b_req, &p_32, (1, 1), out_only_cost, &hw).unwrap().unwrap();
                    let t_win = attention_analytic_seconds_with_grid(&b_req, &b_plan, (1, 1), out_only_cost, &hw).unwrap().unwrap();
                    let mut best_t = t_q2f.min(t_32);
                    let mut ok_tile = got_bwd == q2f_tile || got_bwd == (32, 32, 2);
                    if hd == 64 {
                        let p_64_q2f = derive_attention_plan(
                            AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 64, requested_stages: 2, ..b_req },
                            hw,
                        ).unwrap();
                        assert_is_q2f(b_req, &p_64_q2f, &format!("{gpu} D=64 64x64 st=2 q_2frag contender"));
                        let t_64_q2f = attention_analytic_seconds_with_grid(&b_req, &p_64_q2f, (1, 1), out_only_cost, &hw).unwrap().unwrap();
                        best_t = best_t.min(t_64_q2f);
                        ok_tile = ok_tile || got_bwd == (64, 64, 2);
                    }
                    assert!(
                        ok_tile,
                        "{gpu} D={hd} {mask:?} bwd got unexpected tile {got_bwd:?}",
                    );
                    assert!(t_win <= best_t + 1e-12, "{gpu} D={hd} {mask:?} bwd winner {t_win:.6e}s > best {best_t:.6e}s");
                }
            }
        }
        // Uniform single-query-tile causal grid (`A10 B=3 H=32 S=128 bq=128 bkv=64 D=128 st=1`: 96 identical
        // 2-tile CTAs on 72 1-CTA/SM slots) must keep full uniform wave-tail cost (no 1/3 discount).
        let unif_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            batch: 3, seq_q: 128, seq_kv: 128, num_q_heads: 32, num_kv_heads: 8,
            head_dim: 128, value_dim: 128, mask: AttentionMask::Causal,
            requested_block_q: 128, requested_block_kv: 64, requested_stages: 1, requested_splits: 0,
            ..mk_bwd_req(128, 128, 128, AttentionMask::Causal)
        };
        let unif_plan = derive_attention_plan(unif_req, sm86).unwrap();
        let AttentionLaunches { entries: unif_entries, tail_imbalance: unif_imb } =
            attention_launch_entries_with_grid_and_balance(
                &unif_req, &unif_plan, (1, 1), AttentionCostSurface::default(), &sm86,
            ).unwrap().unwrap();
        assert_eq!((unif_entries[0].1.0, unif_entries[0].1.1, unif_imb), (96, 1, None));
        let unif_raw = analytic_seconds_of_entries(&unif_entries, &sm86, None).unwrap();
        let unif_got = attention_analytic_seconds_with_grid(&unif_req, &unif_plan, (1, 1), AttentionCostSurface::default(), &sm86).unwrap().unwrap();
        assert_eq!(unif_got, unif_raw, "uniform causal launch must keep unmodified launch_seconds");

        // Deterministic KV-stationary causal backward disables remap (`bwd.rs:118`), as does Ampere
        // `mma.sync` query-stationary `BackwardDq` (`bwd.rs:13993`, `walks_keys == true`); non-deterministic
        // split-GQA causal backward emits `[zero_fill, main]` and applies its LPT tail imbalance only to `main`.
        let det_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            batch: 1, seq_q: 4096, seq_kv: 4096, num_q_heads: 32, num_kv_heads: 8,
            head_dim: 128, value_dim: 128, mask: AttentionMask::Causal,
            requested_block_q: 64, requested_block_kv: 128, requested_stages: 3, requested_splits: 0,
            ..mk_bwd_req(4096, 128, 128, AttentionMask::Causal)
        };
        let det_plan = derive_attention_plan(det_req, sm103).unwrap();
        let det_surf = AttentionCostSurface::from_surface(
            &AttentionSurface { layout: AttentionLayout::Bshd, heads: 32, deterministic: true, ..AttentionSurface::default() },
            MmaDType::Bf16,
            1,
        );
        assert!(det_surf.has_deterministic && det_surf.has_keys_first_disallowed);
        let det_imb = attention_launch_entries_with_grid_and_balance(&det_req, &det_plan, (1, 1), det_surf, &sm103)
            .unwrap().unwrap().tail_imbalance;
        assert_eq!(det_imb, None, "deterministic KV-stationary backward disables causal remap");
        let amp_dq_req = AttentionPlanRequest {
            requested_block_q: 64,
            requested_block_kv: 64,
            requested_stages: 2,
            makes: BackwardMakes { key_grads: false, adds_query_grads: false, ..det_req.makes },
            ..det_req
        };
        let amp_dq_plan = derive_attention_plan(amp_dq_req, sm80).unwrap();
        let amp_dq_imb = attention_launch_entries_with_grid_and_balance(
            &amp_dq_req, &amp_dq_plan, (1, 1), out_only_cost, &sm80,
        ).unwrap().unwrap().tail_imbalance;
        assert_eq!(amp_dq_imb, None, "Ampere mma.sync BackwardDq (walks_keys) does not emit causal grid remap");
        let split_surf = AttentionCostSurface::from_surface(
            &AttentionSurface { layout: AttentionLayout::Bshd, heads: 32, ..AttentionSurface::default() },
            MmaDType::Bf16,
            2,
        );
        let AttentionLaunches { entries: split_entries, tail_imbalance: split_imb } =
            attention_launch_entries_with_grid_and_balance(&det_req, &det_plan, (1, 1), split_surf, &sm103)
                .unwrap().unwrap();
        assert_eq!(split_entries.len(), 2, "gqa_splits=2 emits zero-fill + main");
        // 32 KV tiles × 16 copies = 512 programs on 148 SMs, L2-banded into [6, 5, 5] copies (<= 48 MiB/band,
        // >= 148 CTAs/band): exact greedy SM dispatch matches `bwd_causal_l2_bands`.
        let split_tiles = prefill_query_tiles(&det_req, 64, 128);
        let want_split_imb = causal_wave_schedule(
            &split_tiles, 16, CausalBandPartition { hi_bands: 1, hi_copies: 6, lo_copies: 5 }, 148, 148, 2, 1,
        ).1.unwrap();
        assert!(
            split_imb.is_some_and(|v| (v - want_split_imb).abs() < 1e-6),
            "L2-banded split bwd LPT tail imbalance must match derived {want_split_imb:.6}, got {split_imb:?}",
        );
        let zero_only = analytic_seconds_of_entries(&split_entries[..1], &sm103, None).unwrap();
        let main_only = analytic_seconds_of_entries(&split_entries[1..], &sm103, split_imb).unwrap();
        let both_got = analytic_seconds_of_entries(&split_entries, &sm103, split_imb).unwrap();
        assert!((both_got - (zero_only + main_only)).abs() < 1e-12, "zero-fill entry must remain unrounded");

        // Exact water-filling LPT equalization witness (`H100 132 SMs`, `B=5, Hq=32, S=384, bq=bkv=128, D=128, st=2`):
        // `[3, 2, 1] × 160` -> after 3s+2s `[5×48, 6×28, 7×56]`, then 160 ones equalize to `[7×96, 8×36]` (peak 8, NOT 9).
        let eq_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            batch: 5, seq_q: 384, seq_kv: 384, num_q_heads: 32, num_kv_heads: 8,
            head_dim: 128, value_dim: 128, mask: AttentionMask::Causal,
            requested_block_q: 128, requested_block_kv: 128, requested_stages: 2, requested_splits: 0,
            ..mk_bwd_req(384, 128, 128, AttentionMask::Causal)
        };
        let eq_plan = derive_attention_plan(eq_req, sm90).unwrap();
        let eq_imb = attention_launch_entries_with_grid_and_balance(
            &eq_req, &eq_plan, (1, 1), AttentionCostSurface::default(), &sm90,
        ).unwrap().unwrap().tail_imbalance;
        let want_eq_imb = 8.0 / (960.0 / 132.0);
        assert!(
            eq_imb.is_some_and(|v| (v - want_eq_imb).abs() < 1e-9),
            "H100 [3,2,1]x160 LPT peak must be 8 (imbalance={want_eq_imb:.6}), got {eq_imb:?}",
        );

        // Ampere banded causal backward witness (`bwd.rs:13985-14021`): 64 KV tiles × 8 heads = 512 CTAs
        // emits four 2-head bands of 128 CTAs (not a global 8-head sort), raising per-wave chain from 32.5 to 50.5
        // and matching exact step-by-step greedy SM dispatch in emitted band order.
        let band64: Vec<u64> = (1..=64).collect();
        let bh = ampere_bwd_causal_band_heads(64, 8);
        assert_eq!(bh, 2, "64 KV tiles × 8 heads emits 2-head bands");
        let (banded_chain, banded_imb) = causal_wave_schedule(&band64, 8, CausalBandPartition::uniform(bh), 72, 72, 1, 1);
        let (global_chain, _) = causal_wave_schedule(&band64, 8, CausalBandPartition::uniform(8), 72, 72, 1, 1);
        assert!((banded_chain - 50.5).abs() < 1e-9, "banded chain={banded_chain}, global={global_chain}");
        assert!((global_chain - 32.5).abs() < 1e-9);
        let mut ref_loads = vec![0u64; 72];
        for _band in 0..4 {
            for t in (1u64..=64).rev() {
                for _h in 0..2 {
                    *ref_loads.iter_mut().min().unwrap() += t;
                }
            }
        }
        let want_banded_imb = (*ref_loads.iter().max().unwrap() as f64) / ((64.0 * 65.0 / 2.0 * 8.0) / 72.0);
        assert!(
            banded_imb.is_some_and(|v| (v - want_banded_imb).abs() < 1e-9),
            "banded LPT imbalance must match emitted band order {want_banded_imb:.6}, got {banded_imb:?}",
        );
        // Verify the real A10 `64x64 D=128 st=1` backward launch carries that exact banded imbalance.
        let a10_band_req = AttentionPlanRequest {
            requested_block_q: 64, requested_block_kv: 64, requested_stages: 1, ..det_req
        };
        let a10_band_plan = derive_attention_plan(a10_band_req, sm86).unwrap();
        let a10_band_imb = attention_launch_entries_with_grid_and_balance(
            &a10_band_req, &a10_band_plan, (1, 1), out_only_cost, &sm86,
        ).unwrap().unwrap().tail_imbalance;
        assert!(
            a10_band_imb.is_some_and(|v| (v - want_banded_imb).abs() < 1e-9),
            "A10 64x64 D=128 causal bwd must price emitted 2-head band order {want_banded_imb:.6}, got {a10_band_imb:?}",
        );

        let pk_dq_spec = AttentionCodegenSpec {
            symbol: "packed_prefill_dq_cost".into(),
            direction: AttentionDirection::BackwardDq,
            surface: pk_surf,
            ..pk_fwd_spec.clone()
        };
        let pk_dq_planned = plan_attention_with_facts(&pk_dq_spec, sm103).unwrap();
        let pk_dq_plan = pk_dq_planned.to_launch_plan();
        let pk_dq_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            makes: stationary_dq,
            ..pk_fwd_req
        };
        let pk_dq_entries = attention_launch_entries_with_grid(
            &pk_dq_req,
            &pk_dq_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&pk_surf, MmaDType::Bf16, 1),
            &sm103,
        )
        .unwrap()
        .unwrap();
        let dq_ctas = grid_ctas(&pk_dq_planned.formal_abi, &[1, 16, 32, 128]);
        assert_eq!((pk_dq_entries[0].1.0, dq_ctas), (4, 4), "packed BackwardDq B=1 Hq=32 Hkv=4 S=16 bq=128 pk=8 must price 4 CTAs");

        let pk_dkv_spec = AttentionCodegenSpec {
            symbol: "packed_prefill_dkv_cost".into(),
            direction: AttentionDirection::BackwardDkvDq,
            mask: AttentionMask::SlidingWindow { window_size: 1 },
            surface: pk_surf,
            ..pk_fwd_spec
        };
        let pk_dkv_planned = plan_attention_with_facts(&pk_dkv_spec, sm103).unwrap();
        let pk_dkv_plan = pk_dkv_planned.to_launch_plan();
        let pk_dkv_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            mask: AttentionMask::SlidingWindow { window_size: 1 },
            makes: two_pass_dkv,
            ..pk_fwd_req
        };
        let (pk_dkv_w, _) = backward_attention_work_with_grid(
            &pk_dkv_req,
            &pk_dkv_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&pk_surf, MmaDType::Bf16, 1),
        )
        .unwrap();
        let unpk_dkv_plan = AttentionLaunchPlan { gqa_packed_q: false, gqa_group_tile: 1, ..pk_dkv_plan };
        let (unpk_dkv_w, _) = backward_attention_work_with_grid(
            &pk_dkv_req,
            &unpk_dkv_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&pk_surf, MmaDType::Bf16, 1),
        )
        .unwrap();
        assert!(
            pk_dkv_w.flops < unpk_dkv_w.flops / 4.0,
            "packed dKV at S=16 must walk 1 tile (group=1), not 8 sequential GQA heads"
        );
        // At causal `S=4096, D=256` with real `spans.bits`+`spans.ids`, packing 8 shared-mask GQA heads
        // eliminates 8x K/V reloads and 8x dK/dV atomics without discounting dense FLOPs.
        let bits_surf = AttentionSurface {
            spans: Some(crate::codegen::attention::KeySpans { runs: 1, ids: true, bits: true }),
            ..pk_surf
        };
        let long_pk_spec = AttentionCodegenSpec {
            symbol: "packed_causal_bits_dkv".into(),
            head_dim: 256,
            value_dim: 256,
            stages: 1,
            mask: AttentionMask::Causal,
            surface: bits_surf,
            ..pk_dkv_spec.clone()
        };
        let long_pk_plan = plan_attention_with_facts(&long_pk_spec, sm103).unwrap().to_launch_plan();
        let long_unpk_spec = AttentionCodegenSpec {
            symbol: "unpacked_causal_bits_dkv".into(),
            packed_heads: 1,
            surface: AttentionSurface { gqa_splits: 8, ..bits_surf },
            ..long_pk_spec
        };
        let long_unpk_plan = plan_attention_with_facts(&long_unpk_spec, sm103).unwrap().to_launch_plan();
        let long_req = AttentionPlanRequest {
            seq_q: 4096,
            seq_kv: 4096,
            head_dim: 256,
            value_dim: 256,
            requested_stages: 1,
            mask: AttentionMask::Causal,
            ..pk_dkv_req
        };
        let long_pk_cs = AttentionCostSurface::from_surface(&bits_surf, MmaDType::Bf16, 1);
        let long_unpk_cs = AttentionCostSurface::from_surface(&bits_surf, MmaDType::Bf16, 8);
        assert!(long_pk_cs.has_key_bits && long_pk_cs.has_key_ids);
        let (long_pk_w, _) = backward_attention_work_with_grid(&long_req, &long_pk_plan, (1, 1), long_pk_cs).unwrap();
        let (long_unpk_w, _) = backward_attention_work_with_grid(&long_req, &long_unpk_plan, (1, 1), long_unpk_cs).unwrap();
        assert!(
            long_pk_w.l2_bytes < long_unpk_w.l2_bytes,
            "packed causal bitmask dKV L2 ({}) must stay below unpacked split-8 L2 ({})",
            long_pk_w.l2_bytes,
            long_unpk_w.l2_bytes
        );
        let measure = |plan, surface| {
            let seconds = attention_plan_seconds_with_surface(&long_req, plan, (1, 1), surface, &sm103).unwrap().unwrap();
            let key = attention_plan_rank_key_with_grid(&long_req, plan, (1, 1), surface, &sm103).unwrap().unwrap();
            assert_eq!(seconds, key);
            let entries = attention_launch_entries_with_grid(&long_req, plan, (1, 1), surface, &sm103)
                .unwrap().unwrap();
            let mut floor = 0.0;
            let (main, clearing) = entries.split_last().unwrap();
            let clear = clearing.iter().map(|entry| calibrated_zero_fill_seconds(entry.0.device_bytes as u64, &sm103).unwrap()).sum::<f64>();
            let measured = clear + score_launches_with_features(&sm103, "attention", std::slice::from_ref(main), |sku, family, launches, analytic| {
                floor = rime_facts::gbdt::extract_residual_features(sku, launches, Some(analytic), None)?.0;
                quote(sku, family, launches, analytic)
            }).unwrap();
            assert_eq!(seconds, measured);
            assert!(seconds >= floor + clear && floor > 0.0);
            seconds
        };
        let packed = measure(&long_pk_plan, long_pk_cs);
        let unpacked = measure(&long_unpk_plan, long_unpk_cs);
        assert!(packed < unpacked, "packed dKV {packed} must beat unpacked split-8 dKV {unpacked}");
        let pk_dkv_entries = attention_launch_entries_with_grid(
            &pk_dkv_req,
            &pk_dkv_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&pk_surf, MmaDType::Bf16, 1),
            &sm103,
        )
        .unwrap()
        .unwrap();
        let dkv_ctas = grid_ctas(&pk_dkv_planned.formal_abi, &[1, 16, 4, 128]);
        assert_eq!((pk_dkv_entries[0].1.0, dkv_ctas), (4, 4), "packed dKV B=1 Hkv=4 Skv=16 bkv=64 must launch 4 CTAs");
        // SingleVisit under `window=1`: packed `block_q=128, block_kv=64, pk=2, gqa=2` has `tile_tokens=64`,
        // `group=1` -> `visits=1`, shrinking TMEM to `SingleVisit` (`128` cols -> 2 CTAs/SM at 97 KiB), whereas
        // unpacked `gqa=2` has `visits=2` (`tmem=256`, 1-2 CTAs) — verify packed `SingleVisit` matches planner TMEM.
        let sv_surf = AttentionSurface { heads: 8, ..pk_surf };
        let sv_spec = AttentionCodegenSpec {
            symbol: "packed_sv_dkv".into(),
            direction: AttentionDirection::BackwardDkvDq,
            block_q: 128,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 1,
            gqa_ratio: 2,
            packed_heads: 2,
            mask: AttentionMask::SlidingWindow { window_size: 1 },
            surface: sv_surf,
            ..pk_dkv_spec
        };
        let sv_planned = plan_attention_with_facts(&sv_spec, sm103).unwrap();
        let sv_raw_plan = AttentionLaunchPlan { tmem_columns: 256, ..sv_planned.to_launch_plan() };
        let sv_req = AttentionPlanRequest {
            num_q_heads: 8,
            num_kv_heads: 4,
            head_dim: 64,
            value_dim: 64,
            requested_stages: 1,
            ..pk_dkv_req
        };
        let sv_entries = attention_launch_entries_with_grid(
            &sv_req,
            &sv_raw_plan,
            (1, 1),
            AttentionCostSurface::from_surface(&sv_surf, MmaDType::Bf16, 1),
            &sm103,
        )
        .unwrap()
        .unwrap();
        let sv_want_res = i64::from(attention_cta_resident(
            sv_planned.threads_per_block,
            sv_planned.smem_bytes,
            sv_planned.tmem_columns,
            &sm103,
        ));
        assert_eq!(sv_planned.tmem_columns, 128, "packed pk=2 gqa=2 window=1 dKV must trigger SingleVisit 128 TMEM");
        assert_eq!(sv_entries[0].1.1, sv_want_res, "cost SingleVisit must match planned TMEM residency");

        // 7. Ampere (`sm_80`) attention tile ranking selects FA2-scale tiles (`128x{64,128}` forward and
        //    `{64,128}x128` backward, never `64x32` or `32x32`) across D=64 & D=128 BF16 shapes.
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        for (tag, batch, seq, hq, hkv, d, mask) in [
            ("32x256_d64_full", 32u32, 256u32, 12u32, 12u32, 64u32, AttentionMask::Full),
            ("16x512_d64_causal", 16, 512, 12, 12, 64, AttentionMask::Causal),
            ("4x1024_d64_causal", 4, 1024, 16, 16, 64, AttentionMask::Causal),
            ("4x1024_d128_gqa_causal", 4, 1024, 16, 8, 128, AttentionMask::Causal),
        ] {
            let fwd_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                batch,
                seq_q: seq,
                seq_kv: seq,
                num_q_heads: hq,
                num_kv_heads: hkv,
                head_dim: d,
                value_dim: d,
                mask,
                ..prefill(seq, d, mask)
            };
            let (_, fwd_plan) = cheapest_attention_request_with_admit(fwd_req, (1, 1), &sm80, |_| Ok(())).unwrap();
            let got_fwd = (fwd_plan.block_q, fwd_plan.block_kv, fwd_plan.stages);
            let surf = AttentionCostSurface::default();
            if d == 64 && mask == AttentionMask::Causal {
                let p_64 = derive_attention_plan(
                    AttentionPlanRequest { requested_block_q: 128, requested_block_kv: 64, requested_stages: 1, ..fwd_req },
                    sm80,
                ).unwrap();
                let p_128 = derive_attention_plan(
                    AttentionPlanRequest { requested_block_q: 128, requested_block_kv: 128, requested_stages: 1, ..fwd_req },
                    sm80,
                ).unwrap();
                assert!(mma_sync_fwd_split_kv_frags(&fwd_req, &p_64, surf).is_some());
                assert!(mma_sync_fwd_split_kv_frags(&fwd_req, &p_128, surf).is_some());
                let t_64 = attention_analytic_seconds_with_grid(&fwd_req, &p_64, (1, 1), surf, &sm80).unwrap().unwrap();
                let t_128 = attention_analytic_seconds_with_grid(&fwd_req, &p_128, (1, 1), surf, &sm80).unwrap().unwrap();
                let t_win = attention_analytic_seconds_with_grid(&fwd_req, &fwd_plan, (1, 1), surf, &sm80).unwrap().unwrap();
                let expected = if t_64 <= t_128 { (128, 64, 1) } else { (128, 128, 1) };
                assert_eq!(got_fwd, expected, "{tag} sm80 fwd must pick faster split-KV contender (64={t_64:.6e}s vs 128={t_128:.6e}s)");
                assert!(t_win <= t_64.min(t_128) + 1e-12);
            } else {
                let want_bkv = if d == 64 { 128 } else { 64 };
                assert_eq!(
                    got_fwd,
                    (128, want_bkv, 1),
                    "{tag} sm80 fwd must pick FA2 128x{want_bkv} st=1 (got {fwd_plan:?})"
                );
                assert!(mma_sync_fwd_split_kv_frags(&fwd_req, &fwd_plan, surf).is_some());
            }
            let bwd_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillBackward,
                ..fwd_req
            };
            let (_, bwd_plan) = cheapest_attention_request_with_admit(bwd_req, (1, 1), &sm80, |_| Ok(())).unwrap();
            if d == 128 {
                assert_eq!(
                    (bwd_plan.block_q, bwd_plan.block_kv, bwd_plan.stages),
                    (64, 128, 2),
                    "{tag} sm80 bwd must pick FA2 64x128 st=2 (got {bwd_plan:?})"
                );
            } else {
                assert!(
                    matches!((bwd_plan.block_q, bwd_plan.block_kv), (128, 128) | (64, 64)) && bwd_plan.stages == 2,
                    "{tag} sm80 D=64 bwd must pick 128x128 or 64x64 st=2 (got {bwd_plan:?})"
                );
            }
        }

        // 8. Hopper WGMMA forward cost chain matches emitter `hopper_fwd_overlapped`: multi-tile `64x128 D=64 st=2`
        //    overlaps QK/PV (`products = longest + 1`, `barriers = longest`) while register-bound `64x256 D=64 st=2`
        //    serializes QK -> softmax -> PV (`products = 2 * longest`, `barriers = 2 * longest`).
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let h_req = |bkv: u32| AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            batch: 1,
            seq_q: 64,
            seq_kv: 1024,
            num_q_heads: 4,
            num_kv_heads: 4,
            head_dim: 64,
            value_dim: 64,
            mask: AttentionMask::Full,
            requested_block_q: 64,
            requested_block_kv: bkv,
            requested_stages: 2,
            ..prefill(1024, 64, AttentionMask::Full)
        };
        let h128_req = h_req(128);
        let h128_plan = derive_attention_plan(h128_req, sm90).unwrap();
        let h128_work = attention_work(&h128_req, &h128_plan).unwrap();
        assert_eq!(h128_work.chains[0].products, 9.0, "Hopper 64x128 st=2 must price overlapped longest+1 products");
        assert_eq!(h128_work.chains[0].barriers, 8.0, "Hopper 64x128 st=2 must price overlapped longest barriers");

        let h256_req = h_req(256);
        let h256_plan = derive_attention_plan(h256_req, sm90).unwrap();
        let h256_work = attention_work(&h256_req, &h256_plan).unwrap();
        assert_eq!(h256_work.chains[0].products, 8.0, "Hopper 64x256 st=2 must price serialized 2*longest products");
        assert_eq!(h256_work.chains[0].barriers, 8.0, "Hopper 64x256 st=2 must price serialized 2*longest barriers");

        // 9. Hopper FA3 3-consumer-WG (`192x128 D=64`) forward, `q_split` (`128x128 D=64`) & `kv_split`
        //    (`64x128 D=128`) pure-physics backward, Ampere `sm_80` `64x64 D=256` BF16 backward vs `sm_86`/TF32
        //    `32x32` fallback, and Blackwell `pick_decode_tile_occupancy` exact `reserved_smem_per_cta` `half_smem`.
        let h_fa3_fwd_d64_full = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward, batch: 4, seq_q: 3072, seq_kv: 3072,
            num_q_heads: 32, num_kv_heads: 8, head_dim: 64, value_dim: 64, mask: AttentionMask::Full,
            ..prefill(3072, 64, AttentionMask::Full)
        };
        let (_, p_h_fwd64_full) = cheapest_attention_request_with_admit(h_fa3_fwd_d64_full, (1, 1), &sm90, |_| Ok(())).unwrap();
        assert_eq!((p_h_fwd64_full.block_q, p_h_fwd64_full.block_kv, p_h_fwd64_full.threads_per_block), (192, 128, 512), "H100 D=64 full fwd must select 192x128 3-consumer-WG");
        let h_fa3_fwd_d64 = AttentionPlanRequest {
            seq_q: 4096, seq_kv: 4096, mask: AttentionMask::Causal,
            ..h_fa3_fwd_d64_full
        };
        let (r_h_fwd64, p_h_fwd64) = cheapest_attention_request_with_admit(h_fa3_fwd_d64, (1, 1), &sm90, |_| Ok(())).unwrap();
        let h_fwd64_win = attention_analytic_seconds_with_grid(&r_h_fwd64, &p_h_fwd64, (1, 1), AttentionCostSurface::default(), &sm90).unwrap().unwrap();
        for bq in [128u32, 192u32] {
            let cand = AttentionPlanRequest { requested_block_q: bq, requested_block_kv: 128, ..h_fa3_fwd_d64 };
            let cplan = derive_attention_plan(cand, sm90).unwrap();
            let csecs = attention_analytic_seconds_with_grid(&cand, &cplan, (1, 1), AttentionCostSurface::default(), &sm90).unwrap().unwrap();
            assert!(h_fwd64_win <= csecs + 1e-12, "H100 D=64 causal winner ({}x{}, {h_fwd64_win}) must not lose to {bq}x128 ({csecs})", p_h_fwd64.block_q, p_h_fwd64.block_kv);
        }
        let h_fa3_fwd_d128 = AttentionPlanRequest { head_dim: 128, value_dim: 128, ..h_fa3_fwd_d64 };
        let (_, p_h_fwd128) = cheapest_attention_request_with_admit(h_fa3_fwd_d128, (1, 1), &sm90, |_| Ok(())).unwrap();
        assert_eq!((p_h_fwd128.block_q, p_h_fwd128.threads_per_block), (128, 384), "H100 D=128 fwd must keep 128-row 2-WG (never spilling 192)");
        // Shared per-consumer register budget governs both pinned admissibility and overlapped schedules:
        // - `64x256 Dv=256` (128 S + 128 O + 42 > 255), `128x128 Dv=256` (64+128+42 > 232), and
        //   `192x128 Dv=256` (64+128+42 > 152) are all rejected even when explicitly pinned.
        // - `192x64 Dv=80` (32 S + 40 O + 16 P + 42 = 130 <= 152) is admitted AND overlapped.
        // - `192x128 Dv=64` (64 S + 32 O + 42 = 138 <= 152, +32 P = 170 > 152) is admitted, non-overlapped.
        for (bq, bkv, dq, dv) in [(64u32, 256u32, 64u32, 256u32), (128, 128, 256, 256), (192, 128, 256, 256)] {
            let pinned_spill = AttentionPlanRequest {
                head_dim: dq, value_dim: dv, requested_block_q: bq, requested_block_kv: bkv, requested_stages: 1,
                ..h_fa3_fwd_d64
            };
            assert!(derive_attention_plan(pinned_spill, sm90).is_err(), "pinned H100 {bq}x{bkv} D={dq}/{dv} must be rejected");
        }
        let pin_192_d80 = AttentionPlanRequest {
            head_dim: 80, value_dim: 80, requested_block_q: 192, requested_block_kv: 64, requested_stages: 3,
            ..h_fa3_fwd_d64
        };
        let p_192_d80 = derive_attention_plan(pin_192_d80, sm90).expect("pinned H100 192x64 Dv=80 must be admitted");
        assert_eq!((p_192_d80.block_q, p_192_d80.block_kv, p_192_d80.threads_per_block), (192, 64, 512));
        assert!(crate::codegen::attention::hopper_fwd_overlapped(NvidiaIsaFamily::HopperWgmmaTma, MmaDType::Bf16, 64, 80, 3, false, 3));
        assert!(!crate::codegen::attention::hopper_fwd_overlapped(NvidiaIsaFamily::HopperWgmmaTma, MmaDType::Bf16, 128, 64, 3, false, 3));
        assert_eq!(crate::codegen::attention::hopper_value_warpgroups(true, true, MmaDType::Bf16, 64, 128, 512), None, "64x128 Dv=512 shared-KV must keep separate part CTAs (266 > 232)");
        assert_eq!(crate::codegen::attention::hopper_value_warpgroups(true, true, MmaDType::Bf16, 64, 64, 512), Some(2), "64x64 Dv=512 shared-KV fits 2 value WGs (218 <= 232)");

        let h_fa3_bwd_d64 = AttentionPlanRequest { kind: AttentionScheduleKind::PrefillBackward, ..h_fa3_fwd_d64 };
        let (_, p_h_bwd64) = cheapest_attention_request_with_admit(h_fa3_bwd_d64, (1, 1), &sm90, |_| Ok(())).unwrap();
        assert_eq!((p_h_bwd64.block_q, p_h_bwd64.block_kv, p_h_bwd64.threads_per_block), (128, 128, 384), "H100 D=64 bwd must select 128x128 q_split");
        // Verify phase-derived Hopper backward SMEM stage reads across query-stationary (`walks_keys`
        // including `wide` `WarpGrid.cols == 2`), key-stationary `q_split` with/without `key_grads`, and `kv_split`.
        let bwd_work = |r: &AttentionPlanRequest| {
            let p = derive_attention_plan(*r, sm90).unwrap();
            backward_attention_work_with_grid(r, &p, (1, 1), AttentionCostSurface::default()).unwrap().0
        };
        let h_bwd64_128_req = AttentionPlanRequest { requested_block_q: 128, requested_block_kv: 128, ..h_fa3_bwd_d64 };
        let h_bwd64_64_req = AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 128, ..h_fa3_bwd_d64 };
        let w_qs_dkv = bwd_work(&h_bwd64_128_req);
        let w_kv_dkv = bwd_work(&h_bwd64_64_req);
        assert!(w_qs_dkv.shared_bytes < w_kv_dkv.shared_bytes, "key-stationary q_split must read less Q/dO SMEM than kv_split (3x vs 4x)");
        let h_bwd64_dq_only_req = AttentionPlanRequest {
            makes: BackwardMakes { key_grads: false, ..GRADIENTS_MADE },
            ..h_bwd64_128_req
        };
        let w_qs_dq_only = bwd_work(&h_bwd64_dq_only_req);
        assert!(w_qs_dq_only.shared_bytes < w_qs_dkv.shared_bytes, "q_split without key_grads must drop dK/dV Q/dO stage reads");
        let h_bwd64_wk_req = AttentionPlanRequest { makes: stationary_dq, ..h_bwd64_128_req };
        let h_bwd64_wk64_req = AttentionPlanRequest { requested_block_q: 64, requested_block_kv: 64, ..h_bwd64_wk_req };
        let w_wk128 = bwd_work(&h_bwd64_wk_req);
        let w_wk64 = bwd_work(&h_bwd64_wk64_req);
        assert!(w_wk128.shared_bytes > w_qs_dq_only.shared_bytes, "query-stationary walks_keys 128x128 reads K/V in both WGs without Q/dO discount");
        assert!(w_wk128.shared_bytes < w_wk64.shared_bytes, "query-stationary 128x128 still beats 64x64 on half walked tiles");
        let h_wk_wide_req = AttentionPlanRequest {
            batch: 1, seq_q: 64, seq_kv: 64, num_q_heads: 1, num_kv_heads: 1,
            head_dim: 256, value_dim: 256, requested_block_q: 64, requested_block_kv: 64, requested_stages: 1,
            mask: AttentionMask::Full,
            ..h_bwd64_wk_req
        };
        let w_wk_wide = bwd_work(&h_wk_wide_req);
        let k256 = 64.0 * 256.0 * 2.0;
        let want_wk_wide = (2.0 * k256) + (64.0 * 64.0 * 2.0) + (3.0 * k256) + (2.0 * k256);
        assert_eq!(w_wk_wide.shared_bytes, want_wk_wide, "wide walks_keys 64x64 D=256 splits K/V/K across 2 WGs (1x total, not 2x)");
        let h_wk_wide_2kv = AttentionPlanRequest { seq_kv: 128, ..h_wk_wide_req };
        let w_wk_unsplit = bwd_work(&h_wk_wide_2kv);
        let w_wk_split = bwd_work(&AttentionPlanRequest { split_grads: true, ..h_wk_wide_2kv });
        assert_eq!(
            w_wk_split.shared_bytes - w_wk_unsplit.shared_bytes,
            3.0 * k256,
            "split_grads BackwardDq adds 1 held dO half plus 1 extra V read per walked key tile (2 tiles)"
        );
        // Asymmetric MLA Hopper `col_split` overlap (`192 -> [(0,128),(128,64)]` emits `256` cols across 2 WGs):
        // `192/128` overlaps `dK`/`dQ` (`256` cols), `128/192` overlaps `dV` (`256` cols), while `S`/`dP`/stage stay `192`.
        let h_asym_192_128 = AttentionPlanRequest {
            head_dim: 192, value_dim: 128, makes: GRADIENTS_MADE, ..h_wk_wide_req
        };
        let h_asym_128_192 = AttentionPlanRequest { head_dim: 128, value_dim: 192, ..h_asym_192_128 };
        let w_192_128 = bwd_work(&h_asym_192_128);
        let w_128_192 = bwd_work(&h_asym_128_192);
        let tile_mac = 2.0 * 64.0 * 64.0;
        assert_eq!(w_192_128.flops, tile_mac * (192.0 + 128.0 + 256.0 + 128.0 + 256.0), "192/128 overlaps dK+dQ to 256 cols");
        assert_eq!(w_128_192.flops, tile_mac * (128.0 + 192.0 + 128.0 + 256.0 + 128.0), "128/192 overlaps dV to 256 cols");
        let st_asym = 64.0 * (192.0 + 128.0) * 2.0;
        let p_asym = 2.0 * 64.0 * 64.0 * 2.0;
        let q256 = 64.0 * 256.0 * 2.0;
        let q128 = 64.0 * 128.0 * 2.0;
        assert_eq!(w_192_128.shared_bytes, st_asym + p_asym + 2.0 * st_asym + (q256 + q128) + st_asym);
        assert_eq!(w_128_192.shared_bytes, st_asym + p_asym + 2.0 * st_asym + (q128 + q256) + st_asym);
        let w_wk_192_128 = bwd_work(&AttentionPlanRequest { makes: stationary_dq, ..h_asym_192_128 });
        assert_eq!(w_wk_192_128.flops, tile_mac * (192.0 + 128.0 + 256.0), "walks_keys 192/128 overlaps dQ to 256 cols");
        assert_eq!(w_wk_192_128.shared_bytes, st_asym + (64.0 * 64.0 * 2.0) + (st_asym + q256) + st_asym);

        let h_fa3_bwd_d128 = AttentionPlanRequest { head_dim: 128, value_dim: 128, ..h_fa3_bwd_d64 };
        let (_, p_h_bwd128) = cheapest_attention_request_with_admit(h_fa3_bwd_d128, (1, 1), &sm90, |_| Ok(())).unwrap();
        assert_eq!((p_h_bwd128.block_q, p_h_bwd128.block_kv, p_h_bwd128.threads_per_block), (64, 128, 384), "H100 D=128 bwd must select 64x128 kv_split");

        let a_bwd_d256 = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward, batch: 2, seq_q: 1024, seq_kv: 1024,
            num_q_heads: 8, num_kv_heads: 2, head_dim: 256, value_dim: 256, mask: AttentionMask::Causal,
            ..prefill(1024, 256, AttentionMask::Causal)
        };
        let (_, p_a80_d256) = cheapest_attention_request_with_admit(a_bwd_d256, (1, 1), &sm80, |_| Ok(())).unwrap();
        assert_eq!((p_a80_d256.block_q, p_a80_d256.block_kv, p_a80_d256.stages, p_a80_d256.threads_per_block), (64, 64, 1, 256), "A100 sm_80 D=256 BF16 bwd must select 64x64 st=1");
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let (_, p_a86_d256) = cheapest_attention_request_with_admit(a_bwd_d256, (1, 1), &sm86, |_| Ok(())).unwrap();
        assert_eq!((p_a86_d256.block_q, p_a86_d256.block_kv), (32, 32), "A10 sm_86 99 KiB D=256 bwd must keep 32x32");
        let (_, p_a80_tf32) = cheapest_attention_request_with_admit(AttentionPlanRequest { dtype: MmaDType::Tf32, ..a_bwd_d256 }, (1, 1), &sm80, |_| Ok(())).unwrap();
        assert_eq!((p_a80_tf32.block_q, p_a80_tf32.block_kv), (32, 32), "A100 sm_80 D=256 TF32 bwd must keep 32x32");

        // 10. A10 (`sm_86`, 6 MiB L2) per-band L2 capacity overflow: verify exact physical byte deltas
        //     (0 B on a 1-KV-tile no-reuse walk; `clean_q_reuse + 2 * (dq_l2 - dq_tensor)` scaled by
        //     `1 - l2_cap / band_q_ws` on a 2-KV-tile full walk), verify `gqa_splits = 4` beats `1` on
        //     `1x4096` `Hq=32, Hkv=8` causal backward (`D=64` & `D=256`), and verify Blackwell `Q512xKV128`
        //     2-CTA pair forward admits and prices cleanly at 512 threads/CTA (`D=64` & `D=128`).
        {
            let mk_full_a10 = |seq_kv: u32| AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillBackward,
                batch: 1,
                seq_q: 4096,
                seq_kv,
                num_q_heads: 32,
                num_kv_heads: 8,
                head_dim: 256,
                value_dim: 256,
                mask: AttentionMask::Full,
                requested_block_q: 32,
                requested_block_kv: 32,
                requested_stages: 1,
                ..prefill(4096, 256, AttentionMask::Full)
            };
            let s1_a10 = AttentionCostSurface::default();
            let l2_cap = 6.0 * 1024.0 * 1024.0;
            // 1 KV tile (`seq_kv = 32`): zero stage/dQ reuse -> exact 0 B capacity-overflow delta.
            let r_1kv = mk_full_a10(32);
            let p_1kv = derive_attention_plan(r_1kv, sm86).unwrap();
            let (w_1kv_raw, _, _) = backward_attention_work_with_grid_waves(&r_1kv, &p_1kv, (1, 1), s1_a10, 8, (0, 72, TargetSm::Sm86), false, None, false, false, false, None).unwrap();
            let (w_1kv_l2, _, _) = backward_attention_work_with_grid_waves(&r_1kv, &p_1kv, (1, 1), s1_a10, 8, (0, 72, TargetSm::Sm86), false, None, false, false, false, Some((l2_cap, 72))).unwrap();
            assert_eq!(w_1kv_l2.device_bytes, w_1kv_raw.device_bytes, "1-KV-tile walk has zero Q/dO/dQ reuse and must add 0 B L2 spill");
            // 2 KV tiles (`seq_kv = 64`, `active_l2_heads = 8`, `gqa = 4`): `clean_q_reuse = q_bytes` + `dirty_dq_reuse = 2 * dq_tensor_bytes`.
            let r_2kv = mk_full_a10(64);
            let p_2kv = derive_attention_plan(r_2kv, sm86).unwrap();
            let (w_2kv_raw, _, _) = backward_attention_work_with_grid_waves(&r_2kv, &p_2kv, (1, 1), s1_a10, 8, (0, 72, TargetSm::Sm86), false, None, false, false, false, None).unwrap();
            let (w_2kv_l2, _, _) = backward_attention_work_with_grid_waves(&r_2kv, &p_2kv, (1, 1), s1_a10, 8, (0, 72, TargetSm::Sm86), false, None, false, false, false, Some((l2_cap, 72))).unwrap();
            let q_bytes = 4096.0 * (256.0 + 256.0) * 2.0 * 32.0;
            let dq_tensor = 4096.0 * 256.0 * 4.0 * 32.0;
            let band_ws = 8.0 * 4.0 * 4096.0 * (256.0 * 2.0 + 256.0 * 2.0 + 256.0 * 4.0);
            let want_delta = (q_bytes + 2.0 * dq_tensor) * (1.0 - l2_cap / band_ws);
            let got_delta = w_2kv_l2.device_bytes - w_2kv_raw.device_bytes;
            assert!(
                (got_delta - want_delta).abs() <= 1.0,
                "2-KV-tile full walk L2 overflow delta got={got_delta:.1} want={want_delta:.1}"
            );
        }
        for hd in [64u32, 256u32] {
            let a10_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillBackward,
                batch: 1,
                seq_q: 4096,
                seq_kv: 4096,
                num_q_heads: 32,
                num_kv_heads: 8,
                head_dim: hd,
                value_dim: hd,
                mask: AttentionMask::Causal,
                ..prefill(4096, hd, AttentionMask::Causal)
            };
            let s1 = AttentionCostSurface::from_surface(
                &AttentionSurface { layout: crate::codegen::attention::AttentionLayout::Bshd, heads: 32, output_only: true, ..AttentionSurface::default() },
                MmaDType::Bf16,
                1,
            );
            let s4 = AttentionCostSurface { gqa_splits: 4, ..s1 };
            let (r1, p1) = cheapest_attention_request_with_surface_admit(a10_req, (1, 1), s1, &sm86, |_| Ok(())).unwrap();
            let (r4, p4) = cheapest_attention_request_with_surface_admit(a10_req, (1, 1), s4, &sm86, |_| Ok(())).unwrap();
            let t1 = attention_analytic_seconds_with_grid(&r1, &p1, (1, 1), s1, &sm86).unwrap().unwrap();
            let t4 = attention_analytic_seconds_with_grid(&r4, &p4, (1, 1), s4, &sm86).unwrap().unwrap();
            assert!(
                t4 < t1,
                "A10 6 MiB L2 1x4096 D={hd} causal bwd must prefer gqa_splits=4 ({t4:.4e}s) over gqa_splits=1 ({t1:.4e}s)"
            );
        }
        // Verify B300 forward half-L2 KV-head banding (`l2_bytes / 2`): paired `2x8192x256`
        // (`128` physical copies = `64` logical) bands as `[48, 40, 40]`, 1-CTA `2x8192x256` (`64`
        // logical copies) bands as `[24, 20, 20]`, and `2x8192x128` bands as `[32, 32]`.
        for (seq, hd, tiles_n, total, want_band) in [
            (4096u32, 256u32, 32u64, 32u64, CausalBandPartition::uniform(32)),
            (8192, 256, 64, 64, CausalBandPartition { hi_bands: 1, hi_copies: 24, lo_copies: 20 }),
            (8192, 128, 64, 64, CausalBandPartition::uniform(32)),
        ] {
            let bp = crate::codegen::attention::fwd_causal_l2_band_params(
                TargetSm::Sm103a, MmaDType::Bf16, hd, hd, false, 4, 1, 1, 1,
            );
            assert_eq!(
                crate::codegen::attention::fwd_causal_l2_bands(bp, seq, tiles_n, total),
                want_band,
                "B300 causal fwd S={seq} D={hd} total={total} must band to {want_band:?}"
            );
        }
        {
            let b300_gz_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                batch: 2,
                seq_q: 8192,
                seq_kv: 8192,
                num_q_heads: 1,
                num_kv_heads: 1,
                head_dim: 256,
                value_dim: 256,
                mask: AttentionMask::Causal,
                requested_block_q: 256,
                requested_block_kv: 128,
                requested_stages: 2,
                requested_splits: 0,
                ..prefill(8192, 256, AttentionMask::Causal)
            };
            let pair256_spec = AttentionCodegenSpec {
                symbol: "bw_pair_256x128_d256".into(),
                block_q: 256,
                block_kv: 128,
                head_dim: 256,
                value_dim: 256,
                stages: 2,
                cluster_ctas: 2,
                uses_cta_group_2: true,
                uses_pdl: true,
                gqa_ratio: 1,
                packed_heads: 1,
                surface: AttentionSurface {
                    layout: crate::codegen::attention::AttentionLayout::Bshd,
                    heads: 32,
                    narrow_output: true,
                    ..AttentionSurface::default()
                },
                ..pk_fwd_spec.clone()
            };
            let p_pair = plan_attention_with_facts(&pair256_spec, sm103).unwrap().to_launch_plan();
            let pair_launch = attention_launch_entries_with_grid_and_balance(
                &b300_gz_req, &p_pair, (32, 8), AttentionCostSurface::default(), &sm103,
            ).unwrap().unwrap();
            let pair_tiles = prefill_key_tiles(&b300_gz_req, 256, 128);
            let (want_pair_chain, want_pair_imb) = causal_wave_schedule(
                &pair_tiles, 128, CausalBandPartition { hi_bands: 1, hi_copies: 48, lo_copies: 40 }, 148, 148, 1, 1,
            );
            assert_eq!(pair_launch.entries[0].0.chains[0].barriers, want_pair_chain, "paired 2x8192x256 chain must match [48,40,40]");
            assert_eq!(pair_launch.tail_imbalance, want_pair_imb, "paired 2x8192x256 must price [48,40,40] physical bands");
            let single_req = AttentionPlanRequest { requested_block_q: 128, requested_block_kv: 64, ..b300_gz_req };
            let p_single = derive_attention_plan(single_req, sm103).unwrap();
            let single_launch = attention_launch_entries_with_grid_and_balance(
                &single_req, &p_single, (32, 8), AttentionCostSurface::default(), &sm103,
            ).unwrap().unwrap();
            let single_tiles = prefill_key_tiles(&single_req, 128, 64);
            let (want_single_chain, want_single_imb) = causal_wave_schedule(
                &single_tiles, 64, CausalBandPartition { hi_bands: 1, hi_copies: 24, lo_copies: 20 }, 148, 148, 1, 1,
            );
            assert_eq!(single_launch.entries[0].0.chains[0].barriers, want_single_chain, "1-CTA grid_z=(32,8) 2x8192x256 chain must match [24,20,20]");
            assert_eq!(single_launch.tail_imbalance, want_single_imb, "1-CTA BSHD grid_z=(32,8) 2x8192x256 must price [24,20,20] bands");
            for hd in [64u32, 128u32] {
                let pair512_spec = AttentionCodegenSpec {
                    symbol: format!("bw_pair_512x128_d{hd}"),
                    block_q: 512,
                    head_dim: hd,
                    value_dim: hd,
                    stages: 3,
                    gqa_ratio: 4,
                    ..pair256_spec.clone()
                };
                let pair512_plan = plan_attention_with_facts(&pair512_spec, sm103).expect("Q512xKV128 pair fwd must plan").to_launch_plan();
                assert_eq!((pair512_plan.block_q, pair512_plan.block_kv, pair512_plan.threads_per_block), (512, 128, 384));
                let pair512_req = AttentionPlanRequest {
                    num_q_heads: 32,
                    num_kv_heads: 8,
                    head_dim: hd,
                    value_dim: hd,
                    requested_block_q: 512,
                    requested_stages: 3,
                    ..b300_gz_req
                };
                let pair512_secs = attention_analytic_seconds_with_grid(
                    &pair512_req,
                    &pair512_plan,
                    (1, 1),
                    AttentionCostSurface::from_surface(&pair512_spec.surface, MmaDType::Bf16, 1),
                    &sm103,
                )
                .unwrap()
                .expect("Q512xKV128 pair fwd must price");
                assert!(pair512_secs > 0.0 && pair512_secs.is_finite());
            }
            // Verify B300 `2x8192x256` two-pass (`BackwardDq` `128x64` + `Tcgen05PairedKeys64` `64x128 st=2`)
            // beats `st=1` one-pass `pair_bwd`, and L2-banded KV-stationary backward bounds `2x8192x256` to
            // 2 logical KV heads (4 physical CTAs) per band instead of 16.
            let pk64_b_surf = AttentionSurface {
                layout: crate::codegen::attention::AttentionLayout::Bshd,
                heads: 32,
                separate_dq: true,
                output_only: true,
                ..AttentionSurface::default()
            };
            let pk64_spec = AttentionCodegenSpec {
                symbol: "bw_pk64_256".into(),
                direction: AttentionDirection::BackwardDkvDq,
                block_q: 64,
                block_kv: 128,
                head_dim: 256,
                value_dim: 256,
                stages: 2,
                gqa_ratio: 4,
                surface: pk64_b_surf,
                ..pair256_spec.clone()
            };
            let pk64_plan = plan_attention_with_facts(&pk64_spec, sm103).expect("Tcgen05PairedKeys64 D=256 must plan").to_launch_plan();
            assert_eq!((pk64_plan.threads_per_block, pk64_plan.tmem_columns), (384, 512));
            let pair1_spec = AttentionCodegenSpec {
                symbol: "bw_pair1_256".into(),
                block_q: 128,
                stages: 1,
                surface: AttentionSurface { separate_dq: false, ..pk64_b_surf },
                ..pk64_spec.clone()
            };
            let pair1_plan = plan_attention_with_facts(&pair1_spec, sm103).unwrap().to_launch_plan();
            let d256_b_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillBackward,
                num_q_heads: 32,
                num_kv_heads: 8,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                ..b300_gz_req
            };
            let dq_req = AttentionPlanRequest { makes: stationary_dq, ..d256_b_req };
            let (dq_r, dq_p) = cheapest_attention_request_with_surface_admit(
                dq_req, (1, 1), AttentionCostSurface::from_surface(&pk64_b_surf, MmaDType::Bf16, 1), &sm103, |_| Ok(()),
            ).unwrap();
            let dkv_req = AttentionPlanRequest {
                makes: two_pass_dkv,
                requested_block_q: 64,
                requested_block_kv: 128,
                requested_stages: 2,
                ..d256_b_req
            };
            let b_surf_cost = AttentionCostSurface::from_surface(&pk64_b_surf, MmaDType::Bf16, 1);
            let t_dq = attention_analytic_seconds_with_grid(&dq_r, &dq_p, (1, 1), b_surf_cost, &sm103).unwrap().unwrap();
            let t_pk64 = attention_analytic_seconds_with_grid(&dkv_req, &pk64_plan, (1, 1), b_surf_cost, &sm103).unwrap().unwrap();
            let t_pair1 = attention_analytic_seconds_with_grid(
                &AttentionPlanRequest { requested_block_q: 128, requested_block_kv: 128, requested_stages: 1, ..d256_b_req },
                &pair1_plan,
                (1, 1),
                b_surf_cost,
                &sm103,
            ).unwrap().unwrap();
            assert!(
                t_dq + t_pk64 < t_pair1,
                "B300 2x8192x256 two-pass (dQ={t_dq:.4e}s + pk64={t_pk64:.4e}s) must beat st=1 pair_bwd ({t_pair1:.4e}s)"
            );
            let b_band = crate::codegen::attention::bwd::bwd_causal_l2_band_params(
                TargetSm::Sm103a, MmaDType::Bf16, 256, 256, false, true, 4, 2,
            );
            assert_eq!(
                crate::codegen::attention::bwd::bwd_causal_l2_bands(b_band, 8192, 64, 16),
                CausalBandPartition::uniform(2),
            );
            // Wave-floor witness: `16` copies, `32` tiles, floor `148` -> `min_k = 5`, `num_bands = min(4, 3) = 3`
            // -> balanced `[6, 5, 5]` (every band `>= 5` copies = `160 >= 148` CTAs, never `4`).
            assert_eq!(
                crate::codegen::attention::bwd::bwd_causal_l2_bands(Some((20_480, 148)), 4096, 32, 16),
                CausalBandPartition { hi_bands: 1, hi_copies: 6, lo_copies: 5 },
            );
            // Verify `Tcgen05PairedKeys64` prices 3 FP32 stats (`LSE + D + lse_tail`) in DRAM,
            // per-CTA L2 reads (`2 * 768 B` per walked tile), and SMEM write+read (`4 * 768 B`).
            let pk_stats_req = AttentionPlanRequest {
                batch: 1, seq_q: 64, seq_kv: 128, num_q_heads: 1, num_kv_heads: 1,
                mask: AttentionMask::Full,
                ..dkv_req
            };
            let (w_pk64, _, _) = backward_attention_work_with_grid_waves(
                &pk_stats_req, &pk64_plan, (1, 1), b_surf_cost, 2, (148, 148, TargetSm::Sm103a),
                false, None, false, true, false, None,
            ).unwrap();
            let q_b = 64.0 * 512.0 * 2.0;
            let kv_b = 128.0 * 512.0 * 2.0;
            let dkv_b = 128.0 * 512.0 * 4.0;
            let stats_dram = 3.0 * 64.0 * 4.0;
            let stats_pair_tile = 2.0 * 3.0 * 64.0 * 4.0;
            assert_eq!(w_pk64.device_bytes, kv_b + q_b + dkv_b + stats_dram);
            assert_eq!(w_pk64.l2_bytes, 2.0 * q_b + stats_pair_tile + kv_b + dkv_b);
            assert_eq!(w_pk64.shared_bytes, 2.0 * q_b + 2.0 * 64.0 * 128.0 * 2.0 + q_b + 2.0 * stats_pair_tile + kv_b);
        }
    }

    /// CM02 ranking witnesses covering Hopper dead-WG ping-pong deferral, Hopper ring-starved
    /// `stages < 3` deferral, `GroupedGmm` `m_per_g` tile sizing, full-wave `b_kn` `B128` swizzle,
    /// Ampere clean `GroupedGmm` tiles, and 8-warp weight-only inline-decode parity.
    #[test]
    fn cm02_banks_and_hopper_nk_avoid_narrow_starved_and_dead_pingpong_tiles() {
        use crate::codegen::gemm::{
            GemmEpilogueScales, GroupedCall, GroupedGemmSpec, Stage4GemmSpec,
            plan_grouped_gmm_called, plan_stage4_gemm_with_facts,
        };
        use crate::codegen::gemm::plan::GemmGatherMode;

        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let a10 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();

        // 1. H100 dense `nk` single-wave shapes (`total_tiles <= 132`) must never pick dead-WG
        //    ping-pong (`pp = true`) or odd unswizzled `tile_n = 72` (`144 B` -> 16B epilogue).
        for (m, k, n, want_tn) in [
            (1024u32, 8192u32, 512u32, Some(64u32)),
            (512, 4096, 512, None),
            (128, 8192, 2048, None),
            (256, 12288, 4096, None),
        ] {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                ..request(m, n, k)
            };
            let lp = plan_stage4_gemm_with_facts(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm90a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                h100,
            )
            .unwrap()
            .launch_plan
            .unwrap();
            assert!(!lp.pingpong, "H100 {m}x{k}x{n} nk must not select dead-WG ping-pong: {lp:?}");
            assert!(lp.stages >= 3, "H100 {m}x{k}x{n} nk must stay pipelined: {lp:?}");
            if let Some(tn) = want_tn {
                assert_eq!(lp.tile_n, tn, "H100 {m}x{k}x{n} nk must pick clean TMA-epilogue tile_n={tn}: {lp:?}");
            }
        }

        // 2. BF16 gathered `b_kn` banks: B300/H100 keep `tile_m=64` + `B128` (`tile_n >= 64`) on
        //    sparse `m_per_g=4` (`G=128`) while preserving wide tiles on `m_per_g=512` (`G=32`);
        //    A10 keeps clean pow2 `tile_k`, `stages>=3`, and wide `128x128` on `G=32 M=16384`.
        let gmm_plan = |facts: NvidiaTargetFacts, g: u32, k: u32, n: u32, m: u32, scale: GemmScaleMode, b_kn: bool, hooks: Hooks<'_>| {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                groups: g,
                scale_mode: scale,
                gather_mode: GemmGatherMode::GatheredRows,
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                ..request(m, n, k)
            };
            let planned = plan_grouped_gmm_called(
                GroupedGemmSpec {
                    target_sm: facts.target_sm,
                    req,
                    b_kn,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
                GroupedCall { hooks, ..GroupedCall::default() },
            )
            .unwrap();
            (planned.launch_plan.unwrap(), planned.b_kn_swz)
        };

        for (tag, facts) in [("B300", b300), ("H100", h100)] {
            let (p_sparse, swz_sparse) = gmm_plan(facts, 128, 2048, 768, 512, GemmScaleMode::None, true, Hooks::default());
            assert_eq!(p_sparse.tile_m, 64, "{tag} sparse G=128 m_per_g=4 must keep tile_m=64: {p_sparse:?}");
            assert!(p_sparse.tile_n >= 128, "{tag} sparse G=128 must prefer wide tile_n>=128 over 2x-tile 64x64: {p_sparse:?}");
            assert_eq!(swz_sparse, Some(p_sparse.swizzle), "{tag} full-wave b_kn bank must keep full stage swizzle: {p_sparse:?}");
            if tag == "B300" {
                assert!(
                    p_sparse.tile_n == 256 && p_sparse.tile_k == 64 && p_sparse.stages >= 5,
                    "B300 sparse G=128 must keep wide 3-wave tile_n=256, tile_k=64, st>=5: {p_sparse:?}",
                );
            }
            let (p_wide, _) = gmm_plan(facts, 32, 768, 2048, 16384, GemmScaleMode::None, true, Hooks::default());
            assert!(p_wide.tile_m >= 128 && p_wide.tile_n == 256, "{tag} dense G=32 must keep wide tile: {p_wide:?}");
        }
        for (m, k, n) in [(128u32, 4096u32, 4096u32), (256, 4096, 4096)] {
            let kn_req = GemmPlanRequest { output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false, ..request(m, n, k) };
            let lp = plan_stage4_gemm_with_facts(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm90a, req: kn_req, b_kn: true, b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false,
                },
                h100,
            ).unwrap().launch_plan.unwrap();
            assert!(!lp.pingpong, "H100 {m}x{k}x{n} kn (128 <= 132 CTAs) must avoid dead-WG ping-pong: {lp:?}");
            assert!(k.is_multiple_of(lp.tile_k), "H100 {m}x{k}x{n} kn must avoid padded-K tile_k (e.g. 192 on K=4096): {lp:?}");
        }
        for (m, k, n) in [(512u32, 4096u32, 512u32), (128, 8192, 2048)] {
            let nk_req = GemmPlanRequest { output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false, ..request(m, n, k) };
            let lp = plan_stage4_gemm_with_facts(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm90a, req: nk_req, b_kn: false, b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false,
                },
                h100,
            ).unwrap().launch_plan.unwrap();
            assert_eq!((lp.tile_k, lp.stages), (128, 9), "H100 {m}x{k}x{n} nk must keep exact-K 64x32x128 s9 (no padded K=384): {lp:?}");
        }

        let (a10_sparse, _) = gmm_plan(a10, 128, 2048, 768, 512, GemmScaleMode::None, true, Hooks::default());
        assert!(
            a10_sparse.tile_n >= 64 && a10_sparse.tile_n.is_multiple_of(64) && a10_sparse.stages >= 3,
            "A10 sparse G=128 must use clean b_kn tile_n>=64 and stages>=3: {a10_sparse:?}",
        );
        let (a10_dense, _) = gmm_plan(a10, 32, 768, 2048, 16384, GemmScaleMode::None, true, Hooks::default());
        assert_eq!(
            (a10_dense.tile_m, a10_dense.tile_n),
            (128, 128),
            "A10 G=32 M=16384 must keep wide 128x128 tile (no L2-thrashing 32x16 collapse): {a10_dense:?}",
        );
        assert!(a10_dense.stages >= 3 && a10_dense.tile_k.is_power_of_two(), "A10 G=32 must stay pipelined with pow2 K: {a10_dense:?}");

        // 3. Weight-only (`mxfp8_w`/`nvfp4_w`) and Hopper packed-B (`nvfp4_pb`) banks avoid
        //    over-padded M on `m_per_g<=16`, `32x32` collapse on `m_per_g=64`, and Hopper `st<3`.
        let (h_mx_16, _) = gmm_plan(h100, 32, 2048, 768, 512, GemmScaleMode::WeightOnlyMxFp8, false, Hooks::default());
        assert!(h_mx_16.tile_m == 16 && h_mx_16.tile_n >= 64 && h_mx_16.tile_k == 64, "H100 mxfp8_w m_per_g=16 must keep 16x(>=64)x64: {h_mx_16:?}");
        let (h_nv_6, _) = gmm_plan(h100, 4, 1024, 512, 24, GemmScaleMode::WeightOnlyNvFp4, false, Hooks::default());
        assert_eq!((h_nv_6.tile_m, h_nv_6.tile_n, h_nv_6.tile_k), (16, 64, 64), "H100 nvfp4_w G=4 underfilled decode must keep 16x64x64 (32 CTAs): {h_nv_6:?}");
        let (a_mx_16, _) = gmm_plan(a10, 32, 2048, 768, 512, GemmScaleMode::WeightOnlyMxFp8, false, Hooks::default());
        assert_eq!(a_mx_16.tile_k, 64, "A10 mxfp8_w G=32 must keep tile_k=64 (async scales, no 2x-step tile_k=32): {a_mx_16:?}");
        let (h_nv_64, _) = gmm_plan(h100, 32, 768, 2048, 2048, GemmScaleMode::WeightOnlyNvFp4, false, Hooks::default());
        assert!(h_nv_64.tile_n >= 64 && h_nv_64.tile_m <= 64, "avoid narrow or padded banks: {h_nv_64:?}");
        let (a_mx_64, _) = gmm_plan(a10, 32, 768, 2048, 2048, GemmScaleMode::WeightOnlyMxFp8, false, Hooks::default());
        assert_eq!((a_mx_64.tile_m, a_mx_64.tile_n), (64, 128), "A10 mxfp8_w m_per_g=64 must pick 64x128: {a_mx_64:?}");
        // Verify final quote (H100) and rank key (A10) price the wide winner strictly below 32x32.
        for (tag, facts, scale, (wtm, wtn), check_quote) in [
            ("H100 nvfp4_w", h100, GemmScaleMode::WeightOnlyNvFp4, (32u32, 64u32), true),
            ("A10 mxfp8_w", a10, GemmScaleMode::WeightOnlyMxFp8, (64u32, 128u32), false),
        ] {
            let base = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                groups: 32,
                scale_mode: scale,
                gather_mode: GemmGatherMode::GatheredRows,
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                requested_tile_k: 64,
                ..request(2048, 2048, 768)
            };
            let score_of = |tm: u32, tn: u32| {
                let r = GemmPlanRequest { requested_tile_m: tm, requested_tile_n: tn, ..base };
                let (p, _) = derive_gemm_plan_for_layout(r, facts, (false, 1), GemmReads::NONE).unwrap();
                if check_quote {
                    gemm_product_seconds(&r, &p, &facts, false, Hooks::default(), false).unwrap().unwrap()
                } else {
                    gemm_plan_rank_key_hooked(&r, &p, &facts, false, GemmReads::NONE, OperandReadHooks::default())
                        .unwrap()
                        .unwrap()
                }
            };
            let winner = if check_quote { h_nv_64 } else { a_mx_64 };
            let q_wide = score_of(winner.tile_m, winner.tile_n);
            assert!(q_wide <= score_of(wtm, wtn), "{tag}: winner lost to {wtm}x{wtn}");
            let q_narrow = score_of(32, 32);
            assert!(
                q_wide < q_narrow,
                "{tag} score must price {wtm}x{wtn} ({:.2}us) below 32x32 ({:.2}us)",
                q_wide * 1e6,
                q_narrow * 1e6,
            );
        }

        let nvfp4_packing = crate::codegen::gemm::hooked::Packing::parse("g16 w2 p4.1.0").unwrap();
        let nv_prog = crate::codegen::gemm::staging::test_nvfp4_read_program(16, false, None, Some(1.0 / 256.0));
        let nv_hooks = Hooks { b: Some(Read { stored: Stored::Packed(nvfp4_packing), program: &nv_prog }), ..Hooks::default() };
        let (h_pb_64, _) = gmm_plan(h100, 32, 768, 2048, 2048, GemmScaleMode::None, false, nv_hooks);
        assert!(h_pb_64.stages >= 3, "H100 nvfp4_pb G=32 must stay pipelined (stages>=3, no wait_group 0 drain): {h_pb_64:?}");

        // 4. Deferred weight-only `tile_n = 32` stays reachable on pass 2 when pinned stages forbid
        //    `tile_n = 64` (Sm86 WeightOnlyMxFp8 `M=256, G=4, N=64, K=512, tm=64, tk=64, st=8`),
        //    and `grouped_m_tiles` distributes remainders smoothly (`M=8193, G=128, tm=64 -> 129`).
        let narrow_wo_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            groups: 4,
            scale_mode: GemmScaleMode::WeightOnlyMxFp8,
            output_dtype: GemmOutputDType::Bf16,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_k: 64,
            requested_stages: 8,
            ..request(256, 64, 512)
        };
        let narrow_wo_plan = plan_grouped_gmm_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm86,
                req: narrow_wo_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            a10,
            GroupedCall::default(),
        )
        .expect("Sm86 weight-only pass 2 must still admit legal tile_n=32 when tile_n=64 exceeds SMEM")
        .launch_plan
        .unwrap();
        assert_eq!((narrow_wo_plan.tile_m, narrow_wo_plan.tile_n, narrow_wo_plan.tile_k, narrow_wo_plan.stages), (64, 32, 64, 8));

        let pinned_wide_wo = plan_grouped_gmm_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm86,
                req: GemmPlanRequest { requested_tile_n: 128, requested_tile_k: 0, ..narrow_wo_req },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            a10,
            GroupedCall::default(),
        )
        .expect("Sm86 weight-only pinned tile_n=128 on N=64 must still admit legal tk=32")
        .launch_plan
        .unwrap();
        assert_eq!((pinned_wide_wo.tile_m, pinned_wide_wo.tile_n, pinned_wide_wo.tile_k, pinned_wide_wo.stages), (64, 128, 32, 8));

        let rem_req = GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 128, ..request(8193, 64, 64) };
        assert_eq!(grouped_m_tiles(&rem_req, 64), 129);

        // 5. Blackwell & Ampere `GroupedTgmm` keep full-row K tiles, B128 B-swizzle, relay barrier
        //    accounting, and 17 KiB Ampere SMEM (`128x128x32 st=1`), while 1-SM Blackwell rejects
        //    illegal 2-CTA clusters.
        use crate::codegen::gemm::plan_grouped_tgmm_called;
        let tgmm_plan = |facts: NvidiaTargetFacts, m: u32, n: u32, k: u32| {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                groups: 1,
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                ..request(m, n, k)
            };
            let lp = plan_grouped_tgmm_called(
                GroupedGemmSpec {
                    target_sm: facts.target_sm,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
                Hooks::default(),
            )
            .unwrap()
            .launch_plan
            .unwrap();
            (req, lp)
        };
        for (m, n, k) in [(8192u32, 3072u32, 768u32), (4404, 1536, 13824), (4096, 2816, 1024)] {
            let (req, lp) = tgmm_plan(b300, m, n, k);
            assert!(lp.tile_k >= 64, "B300 TGMM {m}x{n}x{k} must keep tile_k>=64: {lp:?}");
            assert!(
                matches!(
                    TgmmLoads::planned(req, lp, GemmReads::NONE),
                    TgmmLoads::MnMajor { b, .. } if b.swizzle == SwizzleMode::B128
                ),
                "B300 TGMM {m}x{n}x{k} must keep B128 B-swizzle: {lp:?}",
            );
            let pinned_2cta = GemmPlanRequest { requested_tile_m: 256, ..req };
            let (p2, _) = derive_gemm_plan_for_layout(pinned_2cta, b300, (false, 1), GemmReads::NONE).unwrap();
            assert!(
                !blackwell_relays_2cta_peer(&pinned_2cta, &p2, GemmReads::NONE),
                "plain MN-major 2-CTA TGMM now uses direct paired interior TMA (zero per-step relay)",
            );
            let chains_plain = gemm_chains(&pinned_2cta, &p2, p2.exec_family(), GemmReads::NONE, DrainMode::default(), true).unwrap();
            let want_tail_bar = if m.is_multiple_of(p2.tile_k) { 0.0 } else { 1.0 };
            assert_eq!(
                chains_plain[0].barriers, want_tail_bar,
                "paired-interior 2-CTA TGMM {m}x{n}x{k} must charge 0 aligned / 1 partial-tail barrier: {chains_plain:?}",
            );
            let hooked_reads = GemmReads { a: Some(RawOperand::Elements(MmaDType::Bf16)), b: None };
            let (p2_hook, _) = derive_gemm_plan_for_layout(pinned_2cta, b300, (false, 1), hooked_reads).unwrap();
            assert!(blackwell_relays_2cta_peer(&pinned_2cta, &p2_hook, hooked_reads));
            let chains = gemm_chains(&pinned_2cta, &p2_hook, p2_hook.exec_family(), hooked_reads, DrainMode::default(), true).unwrap();
            let steps = f64::from(gemm_cta_k_steps(&pinned_2cta, &p2_hook));
            assert!(chains[0].barriers >= steps, "relayed hooked 2-CTA TGMM must bill peer relay barriers: {chains:?}");
        }
        // Uneven final split witness (`M=255` vs `M=256`, `G=1`, `splits=2`, `tile_k=64`, F32):
        // `M=255` splits into `128 + 127` rows (final split has a 63-row tail -> 1 peer relay),
        // while `M=256` splits into `128 + 128` rows (0 relays).
        let split_req = |m: u32| GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            groups: 1,
            output_dtype: GemmOutputDType::F32,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 256,
            requested_tile_n: 128,
            requested_tile_k: 64,
            requested_splits: 2,
            ..request(m, 256, 128)
        };
        let (req_255, req_256) = (split_req(255), split_req(256));
        let (p_255, _) = derive_gemm_plan_for_layout(req_255, b300, (false, 1), GemmReads::NONE).unwrap();
        let (p_256, _) = derive_gemm_plan_for_layout(req_256, b300, (false, 1), GemmReads::NONE).unwrap();
        assert_eq!((p_255.splits, p_255.tile_k, p_256.splits, p_256.tile_k), (2, 64, 2, 64));
        let ch_255 = gemm_chains(&req_255, &p_255, p_255.exec_family(), GemmReads::NONE, DrainMode::default(), true).unwrap();
        let ch_256 = gemm_chains(&req_256, &p_256, p_256.exec_family(), GemmReads::NONE, DrainMode::default(), true).unwrap();
        assert_eq!(ch_255[0].barriers, 1.0, "uneven final split 128+127 must bill 1 tail relay barrier: {ch_255:?}");
        assert_eq!(ch_256[0].barriers, 0.0, "aligned split 128+128 must bill 0 tail relay barriers: {ch_256:?}");
        let progs_255 = i64::try_from(gemm_tiles(&req_255, &p_255).unwrap() * u64::from(p_255.cluster_ctas)).unwrap();
        let res_255 = gemm_resident_ctas(&req_255, &p_255, &b300, GemmReads::NONE);
        let svc_255 = tma_ring_service(&req_255, &p_255, &b300, GemmReads::NONE, false, progs_255, res_255).unwrap();
        let svc_256 = tma_ring_service(&req_256, &p_256, &b300, GemmReads::NONE, false, progs_255, res_255).unwrap();
        assert!(
            svc_255.load_done_s > svc_256.load_done_s,
            "uneven final split 128+127 must add amortized tail relay latency to tma_ring_service: 255={svc_255:?} 256={svc_256:?}",
        );
        let (_, b300_m32) = tgmm_plan(b300, 32, 768, 4608);
        assert_eq!(b300_m32.tile_k, 32, "B300 M=32 TGMM must complete in one K=32 step: {b300_m32:?}");
        let (_, h100_768) = tgmm_plan(h100, 4096, 768, 768);
        assert_eq!(
            (h100_768.tile_m, h100_768.tile_n),
            (64, 96),
            "H100 1-wave 4096x768x768 TGMM must retain 96-tile 64x96 (not 72-tile 64x128): {h100_768:?}",
        );
        // Non-persistent A10 dense `[256, 256] K=4096`: `active_ctas` equals total grid tiles,
        // so `gemm_wave_ctas` must report full SM capacity (`>= 72`), favoring 16 CTAs over 4 CTAs.
        let a10_np_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16,
            persistent: false,
            uses_pdl: false,
            ..request(256, 256, 4096)
        };
        let a10_np_lp = plan_stage4_gemm_with_facts(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm86, req: a10_np_req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            },
            a10,
        )
        .unwrap()
        .launch_plan
        .unwrap();
        assert!(
            gemm_wave_ctas(&a10_np_lp, &a10, gemm_resident_ctas(&a10_np_req, &a10_np_lp, &a10, GemmReads::NONE))
                >= i64::from(a10.multiprocessors),
            "non-persistent A10 wave capacity must not collapse to active_ctas={}: {a10_np_lp:?}",
            a10_np_lp.active_ctas,
        );
        assert!(
            gemm_tiles(&a10_np_req, &a10_np_lp).unwrap() >= 16,
            "non-persistent A10 256x256x4096 must fill >=16 CTAs rather than starving at 4 CTAs: {a10_np_lp:?}",
        );
        // H100 gated-packed (`SwiGLU`) BF16 N=48 has 24 output cols = 48 B/row (< 64 B); pass 1
        // must use halved `b_seg_n` and admit fitting tiles without false `<64B` deferral.
        let h100_swiglu48_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::SwigluPacked,
            persistent: true,
            uses_pdl: false,
            ..request(128, 48, 256)
        };
        let (_, h100_swiglu48_pass1, _) = rank_dense_gemm_tiles_pass(
            h100_swiglu48_req,
            &h100,
            (false, 1),
            (GemmReads::NONE, OperandReadHooks::default()),
            DrainMode::default(),
            None,
            false,
        )
        .unwrap();
        assert!(
            !h100_swiglu48_pass1.is_empty(),
            "H100 gated-packed BF16 N=48 (48 B output row) must admit fitting tiles in pass 1",
        );
        // Hooked Blackwell dense `1024x8192x320 kn` (`256x128x64 st=8 cl=4`): `gemm_tile` must
        // trim `smem_bytes` to the actual 64 B hooked TMA epilogue (`16 KiB` vs unhooked `32 KiB`)
        // and stay an exact fixed point of `blackwell_smem_epilogue` (zero unused `live-buffers` tail).
        let bw_hook_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 256,
            requested_tile_n: 128,
            requested_tile_k: 64,
            requested_splits: 1,
            ..request(1024, 8192, 320)
        };
        let bw_hook_dest = DenseDestination { elem_ops: true, ..DenseDestination::WHOLE };
        let (bw_hook_plan, _) =
            derive_gemm_plan_for_destination(bw_hook_req, b300, (true, 1), GemmReads::NONE, bw_hook_dest, 4).unwrap();
        let bw_hook_ep = crate::codegen::gemm::persistent::blackwell_smem_epilogue(
            bw_hook_req,
            bw_hook_plan,
            bw_hook_plan.exec_family(),
            true,
            false,
            false,
        )
        .expect("hooked 256x128x64 cl=4 must retain 64 B double-buffered TMA epilogue");
        let bw_hook_base = bw_hook_plan.stages * bw_hook_plan.stage_stride_bytes
            + gemm_stage_trailer_bytes(bw_hook_plan.stages);
        assert_eq!(
            bw_hook_plan.smem_bytes,
            bw_hook_base + bw_hook_ep.bufs * bw_hook_ep.sub_bytes,
            "gemm_tile must trim Blackwell hooked TMA epilogue SMEM to exact used bytes: {bw_hook_plan:?} {bw_hook_ep:?}",
        );
        for (m, n, k) in [(8192u32, 3072u32, 768u32), (4404, 6144, 1536)] {
            let (_, lp) = tgmm_plan(a10, m, n, k);
            assert_eq!(
                (lp.tile_m, lp.tile_n, lp.tile_k, lp.stages, lp.smem_bytes),
                (128, 128, 32, 1, 17408),
                "A10 TGMM {m}x{n}x{k} must keep 17 KiB 128x128x32 st=1: {lp:?}",
            );
        }
        let mut sm100_1sm = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        sm100_1sm.multiprocessors = 1;
        let sm1_req = GemmPlanRequest {
            requested_tile_m: 128,
            requested_tile_n: 64,
            requested_tile_k: 64,
            persistent: true,
            uses_pdl: false,
            ..request(128, 128, 64)
        };
        assert_eq!(
            crate::codegen::gemm::plan::derive_gemm_plan_for_b_cluster(
                sm1_req,
                sm100_1sm,
                false,
                GemmReads::NONE,
                2,
            ),
            Err(GemmPlanError::TileUnsupportedOnFamily),
            "1-SM Blackwell target must reject requested_cluster=2",
        );
        let sm1_pinned_256 = GemmPlanRequest {
            requested_tile_m: 256,
            requested_tile_n: 64,
            requested_tile_k: 64,
            persistent: true,
            uses_pdl: false,
            ..request(256, 128, 64)
        };
        assert_eq!(
            crate::codegen::gemm::plan::derive_gemm_plan(sm1_pinned_256, sm100_1sm),
            Err(GemmPlanError::TileUnsupportedOnFamily),
            "1-SM Blackwell target must reject pinned tm=256 (resolved 2-CTA cluster)",
        );
        let sm1_auto = crate::codegen::gemm::plan::derive_gemm_plan(
            GemmPlanRequest { persistent: true, uses_pdl: false, ..request(512, 512, 256) },
            sm100_1sm,
        )
        .expect("1-SM Blackwell unpinned auto plan must select a legal single-CTA tile");
        // Shallow K=256 fits 2 resident CTAs on 1 SM via `blackwell_shallow_2cta_fits`.
        assert_eq!((sm1_auto.cluster_ctas, sm1_auto.uses_cta_group_2, sm1_auto.active_ctas), (1, false, 2));

        // 6. Full-domain side DRAM accounting vs per-SM tile-aligned L1 slice: a dense K=8192 FP32
        //    column side at splits=4 still bills all 32768 B to `work.device_bytes`, while a
        //    non-divisible K=144, tk=64, splits=2 launch touches 128 columns (2 tiles), not 72.
        let side_mul_prog = |index: crate::codegen::hooks::Index| {
            use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype};
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let s = b.side(HookDtype::F32, index).unwrap();
            let y = b.binary(Binary::Mul, x, s).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let col_side_prog = side_mul_prog(crate::codegen::hooks::Index {
            group: false,
            row: crate::codegen::hooks::Axis::Broadcast,
            col: crate::codegen::hooks::Axis::EACH,
        });
        let col_read = Read { stored: Stored::Elements(MmaDType::Bf16), program: &col_side_prog };
        let col_hooks = Hooks { a: Some(col_read), b: None, epilogue: None };
        let split_dram_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32, persistent: true, uses_pdl: false,
            requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64, requested_splits: 4,
            ..request(256, 256, 8192)
        };
        let (split_dram_plan, _) =
            derive_gemm_plan_for_layout(split_dram_req, b300, (false, 1), col_hooks.reads()).unwrap();
        let side_work = |req: &GemmPlanRequest, plan: &GemmLaunchPlan, hooks: Hooks<'_>, grid: [i64; 2]| {
            gemm_work(req, plan, &b300, (hooks.reads(), OperandReadHooks::from_hooks(hooks)), false, DrainMode::default(), grid).unwrap()
        };
        let w_bare_dram = side_work(&split_dram_req, &split_dram_plan, Hooks::default(), [16, 1]);
        let w_side_dram = side_work(&split_dram_req, &split_dram_plan, col_hooks, [16, 1]);
        assert_eq!(
            w_side_dram.device_bytes - w_bare_dram.device_bytes,
            8192.0 * 4.0,
            "splits=4 dense K=8192 FP32 column side must bill full 32768 B to device_bytes",
        );
        let k144_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32, persistent: true, uses_pdl: false,
            requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64, requested_splits: 2,
            ..request(128, 128, 144)
        };
        let (k144_plan, _) =
            derive_gemm_plan_for_layout(k144_req, b300, (false, 1), GemmReads::NONE).unwrap();
        assert_eq!(
            gemm_sm_side_domains(&k144_req, &k144_plan, &b300, 1, 1, 1)[0][1],
            128,
            "K=144 tk=64 splits=2 longest tile partition must cover 128 columns, not ceil(144/2)=72",
        );
        // Single-tile-per-SM `m=384, n=256, k=144, tk=64, splits=2` (12 tiles across 148 B300 SMs
        // -> `sm_tiles = 1`) touches at most `128 × 128 × 4 = 64 KiB` of a 2D F32 side per SM and
        // stays L1-resident (zero spurious spill), and two-wave `384x4096` (`sm_tiles = 2` ->
        // `128 KiB`) still fits remaining L1.
        let side2d_prog = side_mul_prog(crate::codegen::hooks::Index {
            group: false,
            row: crate::codegen::hooks::Axis::EACH,
            col: crate::codegen::hooks::Axis::EACH,
        });
        let side2d_read = Read { stored: Stored::Elements(MmaDType::Bf16), program: &side2d_prog };
        let side2d_hooks = Hooks { a: Some(side2d_read), b: None, epilogue: None };
        let fit_req = GemmPlanRequest { m: 384, n: 256, requested_stages: 2, ..k144_req };
        let (fit_plan, _) =
            derive_gemm_plan_for_layout(fit_req, b300, (false, 1), side2d_hooks.reads()).unwrap();
        assert_eq!(
            gemm_sm_side_domains(&fit_req, &fit_plan, &b300, 3, 2, 1)[0],
            [128, 128],
            "single-tile-per-SM 384x256 launch must bound per-SM L1 slice to [128, 128], not [384, 128]",
        );
        let fit_wide_req = GemmPlanRequest { m: 384, n: 4096, requested_stages: 2, ..k144_req };
        let (fit_wide_plan, _) =
            derive_gemm_plan_for_layout(fit_wide_req, b300, (false, 1), side2d_hooks.reads()).unwrap();
        assert_eq!(
            gemm_sm_side_domains(&fit_wide_req, &fit_wide_plan, &b300, 3, 32, 1)[0],
            [256, 128],
            "two-wave 384x4096 launch (192 tiles on 148 SMs -> sm_tiles=2) must bound per-SM L1 slice to [256, 128], not [384, 128]",
        );
        let fit_l1 = remaining_sm_l1_bytes(&b300, &fit_plan, 1).unwrap();
        assert!(256 * 128 * 4 < fit_l1, "128 KiB two-wave side must fit in remaining L1 ({fit_l1} B)");
        let prod_sec = |w: &Work| w.chains.iter().map(|c| c.seconds).fold(0.0f64, f64::max);
        let fit_same_req = GemmPlanRequest { m: 128, n: 128, requested_stages: 2, ..k144_req };
        let (fit_same_plan, _) =
            derive_gemm_plan_for_layout(fit_same_req, b300, (false, 1), side2d_hooks.reads()).unwrap();
        let w_fit_384 = side_work(&fit_req, &fit_plan, side2d_hooks, [12, 1]);
        let w_fit_wide = side_work(&fit_wide_req, &fit_wide_plan, side2d_hooks, [192, 1]);
        let w_fit_128 = side_work(&fit_same_req, &fit_same_plan, side2d_hooks, [2, 1]);
        assert!(
            (prod_sec(&w_fit_384) - prod_sec(&w_fit_128)).abs() < 1e-12
                && (prod_sec(&w_fit_wide) - prod_sec(&w_fit_128)).abs() < 1e-12,
            "1-wave 384x256 and 2-wave 384x4096 must match 128x128 producer chain (zero spurious L2 capacity spill): 384={:.3}us wide={:.3}us 128={:.3}us",
            prod_sec(&w_fit_384) * 1e6,
            prod_sec(&w_fit_wide) * 1e6,
            prod_sec(&w_fit_128) * 1e6,
        );
        // Non-persistent multi-wave Dense must derive `sm_tiles` from `gemm_wave_ctas` / active
        // SMs rather than collapsing to 1 wave against `plan.active_ctas == grid`.
        let np_req = GemmPlanRequest {
            persistent: false, uses_pdl: false, requested_tile_m: 64, requested_tile_n: 64,
            requested_tile_k: 64, ..request(1024, 1024, 128)
        };
        let (np_plan, _) =
            derive_gemm_plan_for_layout(np_req, a10, (false, 1), GemmReads::NONE).unwrap();
        assert!(!np_plan.persistent && np_plan.active_ctas == 256);
        let [np_a, _] = gemm_sm_side_extents(&np_req, &np_plan, &a10, 16, 16, 1);
        assert_eq!(
            np_a.sm_tiles,
            256u32.div_ceil(a10.multiprocessors),
            "non-persistent 256-tile Dense must compute multi-wave sm_tiles from SMs, not active_ctas",
        );
        let [np_small_a, _] = gemm_sm_side_extents(&np_req, &np_plan, &a10, 1, 2, 2);
        assert_eq!(np_small_a.sm_tiles, 1, "2-CTA launch on 72 SMs with resident=2 puts at most 1 CTA on an SM");
        // TGMM bounds each tile by balanced per-group rows (`M / G`) and scales touched cells/sectors
        // linearly in `sm_tiles` without double-counting `sm_tiles` on grouped sides.
        let tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm, groups: 64, output_dtype: GemmOutputDType::F32,
            persistent: true, uses_pdl: false, requested_tile_m: 128, requested_tile_n: 128,
            requested_tile_k: 64, requested_splits: 1, ..request(8192, 128, 128)
        };
        let (tgmm_plan, _) =
            derive_gemm_plan_for_layout(tgmm_req, b300, (false, 1), side2d_hooks.reads()).unwrap();
        let [tg_a, _] = gemm_sm_side_extents(&tgmm_req, &tgmm_plan, &b300, 64, 1, 1);
        assert_eq!(tg_a.sm_tiles, 1);
        assert_eq!(
            sm_side_footprint_bytes(&side2d_prog, tg_a),
            128 * 128 * 4,
            "TGMM M=8192 G=64 1-tile/SM 2D FP32 A side must touch 64 KiB, not 4 MiB",
        );
        let grouped_col_prog = side_mul_prog(crate::codegen::hooks::Index {
            group: true,
            row: crate::codegen::hooks::Axis::Broadcast,
            col: crate::codegen::hooks::Axis::EACH,
        });
        let tgmm_wide = GemmPlanRequest { n: 256, k: 256, ..tgmm_req };
        let (tgmm_wide_plan, _) =
            derive_gemm_plan_for_layout(tgmm_wide, b300, (false, 1), side2d_hooks.reads()).unwrap();
        let [tg_w_a, _] = gemm_sm_side_extents(&tgmm_wide, &tgmm_wide_plan, &b300, 128, 2, 1);
        assert_eq!(tg_w_a.sm_tiles, 2);
        assert_eq!(
            sm_side_footprint_bytes(&grouped_col_prog, tg_w_a),
            2 * 128 * 4,
            "multi-wave grouped TGMM side footprint must scale linearly in sm_tiles",
        );
        let g_side = &grouped_col_prog.sides()[0];
        let g_comp = tg_w_a.compulsory_sector_miss_frac(g_side, None, 16);
        let want_comp = (2.0 * 16.0) / (2.0 * 64.0 * 2.0 * 16.0);
        assert!(
            (g_comp - want_comp).abs() < 1e-12,
            "multi-wave grouped TGMM compulsory fraction must scale linearly in sm_tiles: got {g_comp} want {want_comp}",
        );
        // Fixed-work L1 capacity spill witness: hold `m=128, n=128, k=448, tk=64, splits=1`
        // (`Block(2)` F32 side = 112 KiB) identical and vary ONLY `requested_stages` (`2` fits L1,
        // `3` shrinks remaining L1 below 112 KiB and exposes capacity stalls).
        let side_blk2_prog = side_mul_prog(crate::codegen::hooks::Index {
            group: false,
            row: crate::codegen::hooks::Axis::Block(2),
            col: crate::codegen::hooks::Axis::EACH,
        });
        let blk2_read = Read { stored: Stored::Elements(MmaDType::Bf16), program: &side_blk2_prog };
        let blk2_hooks = Hooks { a: Some(blk2_read), b: None, epilogue: None };
        let spill_base = GemmPlanRequest {
            m: 128,
            n: 128,
            k: 448,
            requested_splits: 1,
            ..k144_req
        };
        let st2_req = GemmPlanRequest { requested_stages: 2, ..spill_base };
        let st3_req = GemmPlanRequest { requested_stages: 3, ..spill_base };
        let (st2_plan, _) =
            derive_gemm_plan_for_layout(st2_req, b300, (false, 1), blk2_hooks.reads()).unwrap();
        let (st3_plan, _) =
            derive_gemm_plan_for_layout(st3_req, b300, (false, 1), blk2_hooks.reads()).unwrap();
        let side_bytes = 64 * 448 * 4;
        let st2_l1 = remaining_sm_l1_bytes(&b300, &st2_plan, 1).unwrap();
        let st3_l1 = remaining_sm_l1_bytes(&b300, &st3_plan, 1).unwrap();
        assert!(
            st3_l1 < side_bytes && side_bytes < st2_l1,
            "expected st3 L1 ({st3_l1} B) < 112 KiB side ({side_bytes} B) < st2 L1 ({st2_l1} B)",
        );
        let w_st2 = gemm_work(
            &st2_req,
            &st2_plan,
            &b300,
            (blk2_hooks.reads(), OperandReadHooks::from_hooks(blk2_hooks)),
            false,
            DrainMode::default(),
            [1, 1],
        )
        .unwrap();
        let w_st3 = gemm_work(
            &st3_req,
            &st3_plan,
            &b300,
            (blk2_hooks.reads(), OperandReadHooks::from_hooks(blk2_hooks)),
            false,
            DrainMode::default(),
            [1, 1],
        )
        .unwrap();
        assert_eq!(w_st3.integer_operations, w_st2.integer_operations);
        assert_eq!(w_st3.operations, w_st2.operations);
        assert_eq!(w_st3.conversions, w_st2.conversions);
        assert!(
            prod_sec(&w_st3) > prod_sec(&w_st2),
            "shrinking remaining L1 below 112 KiB at identical work must expose capacity stalls: st3={:.3}us st2={:.3}us",
            prod_sec(&w_st3) * 1e6,
            prod_sec(&w_st2) * 1e6,
        );
        // Hopper TGMM with A hooked and B TMA routes decode only to copy warps 2..3, leaving
        // warp 1's TMA zeroing path uncharged on both pipelined (`stages=3`) and 1-stage rings.
        for stages in [3u32, 1] {
            let htg_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                groups: 1,
                m: 256,
                n: 64,
                k: 64,
                output_dtype: GemmOutputDType::F32,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 64,
                requested_tile_k: 64,
                requested_stages: stages,
                requested_splits: 1,
                ..request(256, 64, 64)
            };
            let (htg_plan, _) =
                derive_gemm_plan_for_layout(htg_req, h100, (false, 1), side2d_hooks.reads()).unwrap();
            let htg_w = gemm_work(
                &htg_req,
                &htg_plan,
                &h100,
                (side2d_hooks.reads(), OperandReadHooks::from_hooks(side2d_hooks)),
                false,
                DrainMode::default(),
                [1, 1],
            )
            .unwrap();
            let mut fenced: Vec<&Chain> = htg_w.chains.iter().filter(|c| c.fences > 0.0).collect();
            assert_eq!(
                fenced.len(),
                2,
                "Hopper TGMM (A hooked, B TMA, stages={stages}) must produce 2 fenced producer paths: {:?}",
                htg_w.chains,
            );
            fenced.sort_by(|x, y| x.barriers.total_cmp(&y.barriers));
            let (copy_path, zero_path) = (fenced[0], fenced[1]);
            assert!(
                zero_path.barriers > copy_path.barriers
                    && zero_path.seconds == 0.0
                    && copy_path.seconds > 0.0,
                "Hopper TGMM (stages={stages}) must charge decode only to copy path, not warp 1 zeroing: copy={copy_path:?} zero={zero_path:?}",
            );
        }

        // 7. Paired block-scaled Dense relays via `pfull_bars` (`blackwell_relays_2cta_peer == true`),
        //    and near-`u32::MAX` `N` never panics in `n_fit_cap` rounding.
        let bs_dense_req = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::BlockScaledMxFp8,
            output_dtype: GemmOutputDType::Bf16,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 256,
            requested_tile_n: 128,
            requested_tile_k: 128,
            ..request(512, 512, 512)
        };
        let bs_dense_plan = crate::codegen::gemm::plan::derive_gemm_plan(bs_dense_req, b300).unwrap();
        assert!(bs_dense_plan.uses_cta_group_2);
        assert!(blackwell_relays_2cta_peer(&bs_dense_req, &bs_dense_plan, GemmReads::NONE));
        let bs_chains = gemm_chains(&bs_dense_req, &bs_dense_plan, bs_dense_plan.exec_family(), GemmReads::NONE, DrainMode::default(), true).unwrap();
        assert!(bs_chains[0].barriers >= f64::from(gemm_cta_k_steps(&bs_dense_req, &bs_dense_plan)));
        let near_max_n = GemmPlanRequest {
            persistent: true,
            uses_pdl: false,
            ..request(128, u32::MAX - 15, 128)
        };
        let _ = cheapest_gemm_request_for_layout(near_max_n, &b300, (false, 1), GemmReads::NONE, |_, _| Ok(()));

        // 8. Grouped bank tile selection on skinny M/G=4 (`128` experts, `512` gathered rows):
        //    - B300 BF16 KN (`gather4` + TMA W) keeps wide 3-wave `(64, 256, 64, s5)` over 6-wave
        //      `(64, 128, 64, s9)` to halve per-tile gather4/index/group-walk/epilogue overhead;
        //    - B300 narrow `N=32` weight-only (`4x256x32`, `M=24`) stays on `tile_n=32` (`mma.sync`)
        //      instead of padding 2x into `tcgen05` `tile_n=64`;
        //    - H100 WeightOnlyMxFp8 defers wide `N=128` at `tile_m=16`, keeping high-occupancy
        //      `(16, 64, 64)` (128 threads, 528 active CTAs);
        //    - H100 NVFP4 `4x1024x512` (`M=24, F32`) keeps `_weight_only` ahead of `_read_bank`.
        {
            use crate::codegen::gemm::epilogue::GemmEpilogueScales;
            use crate::codegen::gemm::grouped::{GroupedCall, GroupedGemmSpec, plan_grouped_gmm_called};
            let gmm_base = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                gather_mode: GemmGatherMode::GatheredRows,
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: true,
                groups: 128,
                ..request(512, 768, 2048)
            };
            let plan_gmm = |facts: NvidiaTargetFacts, req: GemmPlanRequest, b_kn: bool| {
                plan_grouped_gmm_called(
                    GroupedGemmSpec {
                        target_sm: facts.target_sm, req, b_kn, b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false, round_pre_act: false,
                    },
                    facts,
                    GroupedCall::default(),
                )
                .unwrap()
                .launch_plan
                .unwrap()
            };
            let b300_bf16 = plan_gmm(b300, gmm_base, true);
            assert_eq!(
                (b300_bf16.tile_m, b300_bf16.tile_n, b300_bf16.tile_k, b300_bf16.stages),
                (64, 256, 64, 5),
                "B300 gathered BF16 128-expert bank must keep wide 3-wave (64,256,64,s5) ring"
            );
            for (tag, sm_mode) in [
                ("mxfp8_w", GemmScaleMode::WeightOnlyMxFp8),
                ("nvfp4_w", GemmScaleMode::WeightOnlyNvFp4),
            ] {
                let pass1_tile_ns = |n_val: u32| -> Vec<u32> {
                    let req = GemmPlanRequest {
                        scale_mode: sm_mode, groups: 4, ..GemmPlanRequest { m: 24, n: n_val, k: 256, ..gmm_base }
                    };
                    let (_, choices, _) = rank_dense_gemm_tiles_pass(
                        req, &b300, (false, 1), (GemmReads::NONE, OperandReadHooks::NONE),
                        DrainMode::default(), None, false,
                    ).unwrap();
                    choices.into_iter().filter_map(|c| match c {
                        Some((_, tn, ..)) => Some(tn),
                        None => derive_gemm_tile_for_mode(
                            req, &b300, (false, 1), GemmReads::NONE, DrainMode::default(), 0,
                        ).ok().map(|(_, p, _)| p.tile_n),
                    }).collect()
                };
                for n_narrow in [16u32, 32] {
                    let ns = pass1_tile_ns(n_narrow);
                    assert!(ns.contains(&32) && !ns.contains(&64), "N={n_narrow} {tag} pass 1 must admit 32 and defer 64: {ns:?}");
                    let b300_narrow = plan_gmm(
                        b300,
                        GemmPlanRequest {
                            scale_mode: sm_mode, groups: 4, ..GemmPlanRequest { m: 24, n: n_narrow, k: 256, ..gmm_base }
                        },
                        false,
                    );
                    assert_eq!(
                        (b300_narrow.tile_m, b300_narrow.tile_n, b300_narrow.tile_k, b300_narrow.tmem_columns),
                        (16, 32, 64, 0),
                        "B300 narrow N={n_narrow} {tag} must stay on mma.sync (16,32,64): {b300_narrow:?}"
                    );
                }
                let n48_pass1 = pass1_tile_ns(48);
                assert!(
                    n48_pass1.contains(&32) && n48_pass1.contains(&64),
                    "B300 N=48 {tag} pass 1 must admit BOTH 2x32 and 1x64 (=64 padded cols): {n48_pass1:?}"
                );
                let b300_pinned64 = plan_gmm(
                    b300,
                    GemmPlanRequest {
                        scale_mode: sm_mode, groups: 4, requested_tile_n: 64,
                        ..GemmPlanRequest { m: 24, n: 32, k: 256, ..gmm_base }
                    },
                    false,
                );
                assert_eq!(b300_pinned64.tile_n, 64, "explicit requested_tile_n=64 must be preserved");
            }
            // Paired `gemm_product_delta_seconds`: same-schedule/same-drain F32->Bf16 narrowing
            // stays non-positive on B300 nvfp4_w 32x2048x768 (avoiding raw GBDT tree-jump
            // inversion), while a drain-route downgrade (WasATranspose vec16 -> scalar via
            // `output_summed` hook) falls back to independent quotes.
            let wo_bare_req = GemmPlanRequest {
                scale_mode: GemmScaleMode::WeightOnlyNvFp4, output_dtype: GemmOutputDType::F32,
                groups: 32, uses_pdl: false, ..gmm_base
            };
            let wo_lp = plan_gmm(b300, wo_bare_req, false);
            let wo_fused_req = GemmPlanRequest { output_dtype: GemmOutputDType::Bf16, ..wo_bare_req };
            let no_scales = GemmEpilogueScales::default();
            let narrow_delta = gemm_product_delta_seconds(
                GemmQuotedLaunch { req: &wo_bare_req, plan: &wo_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole },
                GemmQuotedLaunch { req: &wo_fused_req, plan: &wo_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole },
                &b300, no_scales,
            ).unwrap().unwrap();
            let bare_ind = gemm_product_seconds_mode(&wo_bare_req, &wo_lp, &b300, false, Hooks::default(), no_scales, PairMode::Whole).unwrap().unwrap();
            let narrow_ind = gemm_product_seconds_mode(&wo_fused_req, &wo_lp, &b300, false, Hooks::default(), no_scales, PairMode::Whole).unwrap().unwrap();
            assert!(
                narrow_delta <= 0.0 && narrow_delta < narrow_ind - bare_ind,
                "same-schedule F32->Bf16 narrowing must stay non-positive and beat raw GBDT inversion: delta={narrow_delta} raw={}",
                narrow_ind - bare_ind,
            );
            let mut hb = crate::codegen::hooks::Builder::new(1);
            let x = hb.lane(0).unwrap();
            hb.output(x, HookDtype::Bf16).unwrap();
            hb.output_summed(x, 32).unwrap();
            let sum_hook = hb.finish().unwrap();
            let sum_hooks = Hooks { epilogue: Some(&sum_hook), a: None, b: None };
            let degraded_delta = gemm_product_delta_seconds(
                GemmQuotedLaunch { req: &wo_bare_req, plan: &wo_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole },
                GemmQuotedLaunch { req: &wo_fused_req, plan: &wo_lp, b_kn: false, hooks: sum_hooks, mode: PairMode::Whole },
                &b300, no_scales,
            ).unwrap().unwrap();
            let fused_ind = gemm_product_seconds_mode(&wo_fused_req, &wo_lp, &b300, false, sum_hooks, no_scales, PairMode::Whole).unwrap().unwrap();
            assert!((degraded_delta - (fused_ind - bare_ind)).abs() <= 1e-12, "degraded drain must use independent quotes");
            // 256x192x128 (`56 KiB` stage) on B300 reserves 32 KiB double-buffered TMA epilogue
            // at 3 stages instead of letting a 4th stage leave 2 KiB slack and drop TmaStore.
            // Plain drains 64 cols/B128 while Bias or an elementwise hook drains 32 cols/B64, so
            // residual sharing must fall back to independent quotes on TMA geometry, SmemCoalesced
            // sub_bytes, Hopper TMA geometry, and SwigluPacked <-> GegluPacked switches.
            let tma_192_req = GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16, persistent: true, uses_clc: true, uses_pdl: false,
                requested_tile_m: 256, requested_tile_n: 192, requested_tile_k: 128,
                ..request(4096, 4096, 4096)
            };
            let tma_192_lp = crate::codegen::gemm::plan::derive_gemm_plan(tma_192_req, b300).unwrap();
            assert_eq!(tma_192_lp.stages, 3);
            let Some(BlackwellDrainKind::TmaStore(plain_tma)) =
                blackwell_drain_kind(&tma_192_req, &tma_192_lp, b300.family, DrainMode::default())
            else {
                panic!("expected Blackwell TmaStore on 256x192x128 Plain BF16");
            };
            assert_eq!((plain_tma.cols, plain_tma.atom_bytes, plain_tma.swizzle), (64, 128, SwizzleMode::B128));
            let tma_192_bias = GemmPlanRequest { epilogue: GemmEpilogue::Bias, ..tma_192_req };
            assert_eq!(crate::codegen::gemm::plan::derive_gemm_plan(tma_192_bias, b300).unwrap(), tma_192_lp);
            let Some(BlackwellDrainKind::TmaStore(bias_tma)) =
                blackwell_drain_kind(&tma_192_bias, &tma_192_lp, b300.family, DrainMode::default())
            else {
                panic!("expected Blackwell TmaStore on 256x192x128 Bias BF16");
            };
            assert_eq!((bias_tma.cols, bias_tma.atom_bytes, bias_tma.swizzle), (32, 64, SwizzleMode::B64));
            let mut ehb = crate::codegen::hooks::Builder::new(1);
            let ex = ehb.lane(0).unwrap();
            let ex2 = ehb.binary(crate::codegen::hooks::Binary::Mul, ex, ex).unwrap();
            ehb.output(ex2, HookDtype::Bf16).unwrap();
            let elem_hook = ehb.finish().unwrap();
            let elem_hooks = Hooks { epilogue: Some(&elem_hook), a: None, b: None };
            let plain_q = GemmQuotedLaunch { req: &tma_192_req, plan: &tma_192_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole };
            let plain_ind = gemm_product_seconds_mode(&tma_192_req, &tma_192_lp, &b300, false, Hooks::default(), no_scales, PairMode::Whole).unwrap().unwrap();
            for (tag, req_f, hooks_f) in [
                ("Bias 32/B64", &tma_192_bias, Hooks::default()),
                ("elem hook 32/B64", &tma_192_req, elem_hooks),
            ] {
                let fused_q = GemmQuotedLaunch { req: req_f, plan: &tma_192_lp, b_kn: false, hooks: hooks_f, mode: PairMode::Whole };
                let d_bare = DrainMode::from_epilogue(no_scales, Hooks::default(), PairMode::Whole);
                let d_fused = DrainMode::from_epilogue(no_scales, hooks_f, PairMode::Whole);
                assert!(!gemm_delta_shares_residual(plain_q, fused_q, d_bare, d_fused, no_scales), "{tag}: must not share B128 residual");
                let got = gemm_product_delta_seconds(plain_q, fused_q, &b300, no_scales).unwrap().unwrap();
                let want = gemm_product_seconds_mode(req_f, &tma_192_lp, &b300, false, hooks_f, no_scales, PairMode::Whole).unwrap().unwrap() - plain_ind;
                assert!((got - want).abs() <= 1e-12, "{tag}: delta {got} != independent {want}");
            }
            let swiglu_req = GemmPlanRequest { epilogue: GemmEpilogue::SwigluPacked, ..tma_192_req };
            let geglu_req = GemmPlanRequest { epilogue: GemmEpilogue::GegluPacked, ..tma_192_req };
            let gated_lp = crate::codegen::gemm::plan::derive_gemm_plan(swiglu_req, b300).unwrap();
            assert_eq!(crate::codegen::gemm::plan::derive_gemm_plan(geglu_req, b300).unwrap(), gated_lp);
            assert!(!gemm_delta_shares_residual(
                GemmQuotedLaunch { req: &swiglu_req, plan: &gated_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole },
                GemmQuotedLaunch { req: &geglu_req, plan: &gated_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole },
                DrainMode::default(), DrainMode::default(), no_scales,
            ));
            let gmm_d_elem = DrainMode::from_epilogue(no_scales, elem_hooks, PairMode::Whole);
            let gmm_res = GemmPlanRequest { epilogue: GemmEpilogue::ResidualAdd, ..gmm_base };
            let mut ehb2 = crate::codegen::hooks::Builder::new(1);
            let ex_a = ehb2.lane(0).unwrap();
            let ex_b = ehb2.binary(crate::codegen::hooks::Binary::Add, ex_a, ex_a).unwrap();
            ehb2.output(ex_b, HookDtype::Bf16).unwrap();
            let elem_hook2 = ehb2.finish().unwrap();
            let elem_hooks2 = Hooks { epilogue: Some(&elem_hook2), a: None, b: None };
            let gmm_d_elem2 = DrainMode::from_epilogue(no_scales, elem_hooks2, PairMode::Whole);
            assert!(matches!(
                (
                    blackwell_drain_kind(&gmm_base, &b300_bf16, b300.family, DrainMode::default()),
                    blackwell_drain_kind(&gmm_base, &b300_bf16, b300.family, gmm_d_elem),
                    blackwell_drain_kind(&gmm_res, &b300_bf16, b300.family, DrainMode::default()),
                ),
                (
                    Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 128, stage_elem_bytes: 2, vec_bytes: 16 }),
                    Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 64, stage_elem_bytes: 2, vec_bytes: 16 }),
                    Some(BlackwellDrainKind::SmemCoalesced { sub_bytes: 64, stage_elem_bytes: 4, vec_bytes: 16 }),
                )
            ));
            assert!(!gemm_delta_shares_residual(
                GemmQuotedLaunch { req: &gmm_base, plan: &b300_bf16, b_kn: true, hooks: Hooks::default(), mode: PairMode::Whole },
                GemmQuotedLaunch { req: &gmm_base, plan: &b300_bf16, b_kn: true, hooks: elem_hooks, mode: PairMode::Whole },
                DrainMode::default(), gmm_d_elem, no_scales,
            ));
            assert!(gemm_delta_shares_residual(
                GemmQuotedLaunch { req: &gmm_base, plan: &b300_bf16, b_kn: true, hooks: elem_hooks, mode: PairMode::Whole },
                GemmQuotedLaunch { req: &gmm_base, plan: &b300_bf16, b_kn: true, hooks: elem_hooks2, mode: PairMode::Whole },
                gmm_d_elem, gmm_d_elem2, no_scales,
            ));
            assert!(!gemm_delta_shares_residual(
                GemmQuotedLaunch { req: &gmm_base, plan: &b300_bf16, b_kn: true, hooks: Hooks::default(), mode: PairMode::Whole },
                GemmQuotedLaunch { req: &gmm_res, plan: &b300_bf16, b_kn: true, hooks: Hooks::default(), mode: PairMode::Whole },
                DrainMode::default(), DrainMode::default(), no_scales,
            ));
            let hop_bf16 = GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16, persistent: true,
                requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64, requested_stages: 4,
                ..request(4096, 4096, 4096)
            };
            let hop_f32 = GemmPlanRequest { output_dtype: GemmOutputDType::F32, ..hop_bf16 };
            let hop_lp = crate::codegen::gemm::plan::derive_gemm_plan(hop_bf16, h100).unwrap();
            assert_eq!(crate::codegen::gemm::plan::derive_gemm_plan(hop_f32, h100).unwrap(), hop_lp);
            let hop_ep_f32 = crate::codegen::gemm::persistent::hopper_smem_epilogue(hop_f32, hop_lp, h100.family).unwrap();
            let hop_ep_bf16 = crate::codegen::gemm::persistent::hopper_smem_epilogue(hop_bf16, hop_lp, h100.family).unwrap();
            assert_eq!((hop_ep_f32.cols, hop_ep_f32.subtiles), (32, 4));
            assert_eq!((hop_ep_bf16.cols, hop_ep_bf16.subtiles), (64, 2));
            assert!(!gemm_delta_shares_residual(
                GemmQuotedLaunch { req: &hop_f32, plan: &hop_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole },
                GemmQuotedLaunch { req: &hop_bf16, plan: &hop_lp, b_kn: false, hooks: Hooks::default(), mode: PairMode::Whole },
                DrainMode::default(), DrainMode::default(), no_scales,
            ));
            // B300 BF16 dW 8192x320x32768 (`A+B = 532 MiB >> 126 MiB` L2, exact half-N `160`):
            // Ordered SplitPair must not falsely assume 0% L2 spill and beat single-launch
            // TmaReduceAdd Whole (`tma_expectations.len() == 3`).
            let dw_spec = crate::codegen::gemm::Stage4GemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    output_dtype: GemmOutputDType::F32, persistent: true,
                    requested_tile_m: 256, ..request(8192, 320, 32768)
                },
                b_kn: false, b_parts: 1, epilogue_scales: no_scales,
                input_tiled_scales: false, round_pre_act: false,
            };
            assert!(
                crate::codegen::gemm::plan_stage4_gemm_pair_for(dw_spec, b300, Hooks::default(), false)
                    .unwrap()
                    .is_none(),
                "B300 8192x320x32768 F32 dW must stay on single-launch Whole TmaReduceAdd"
            );
            let dw_whole = crate::codegen::gemm::plan_stage4_gemm_hooked(dw_spec, b300, Hooks::default()).unwrap();
            assert_eq!(dw_whole.formal_abi.tma_expectations.len(), 3);
            // H100 BF16 dense shapes where Ordered SplitPair only led by < 3 us before billing
            // the finish launch at `step_seconds` (`4.93 us`, matching atomic zero-fill) instead
            // of `fixed` (`1.87 us`) must stay on single-launch Whole WGMMA.
            for (m, n, k) in [(64, 6144, 4096), (128, 4096, 4096), (256, 6144, 4096)] {
                let spec = crate::codegen::gemm::Stage4GemmSpec {
                    target_sm: TargetSm::Sm90a,
                    req: GemmPlanRequest {
                        output_dtype: GemmOutputDType::Bf16,
                        persistent: true,
                        ..request(m, n, k)
                    },
                    b_kn: true,
                    b_parts: 1,
                    epilogue_scales: no_scales,
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                let whole = crate::codegen::gemm::plan_stage4_gemm_hooked(spec, h100, Hooks::default())
                    .unwrap();
                assert_eq!(
                    whole.launch_plan.unwrap().exec_family(),
                    NvidiaIsaFamily::HopperWgmmaTma,
                    "H100 {m}x{n}x{k} BF16 kn must plan on Hopper WGMMA"
                );
                assert!(
                    crate::codegen::gemm::plan_stage4_gemm_pair_for(spec, h100, Hooks::default(), false)
                        .unwrap()
                        .is_none(),
                    "H100 {m}x{n}x{k} BF16 kn must stay on single-launch Whole WGMMA under step_launch Ordered billing"
                );
            }
            let h100_mx = plan_grouped_gmm_called(
                GroupedGemmSpec {
                    target_sm: TargetSm::Sm90a,
                    req: GemmPlanRequest { scale_mode: GemmScaleMode::WeightOnlyMxFp8, ..gmm_base },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                h100,
                GroupedCall::default(),
            )
            .unwrap()
            .launch_plan
            .unwrap();
            assert_eq!(
                (h100_mx.tile_m, h100_mx.tile_n, h100_mx.tile_k, h100_mx.threads_per_block),
                (16, 64, 64, 128),
                "H100 WeightOnlyMxFp8 128-expert bank must keep 128-thread (16,64,64) occupancy"
            );
            let nv_req = GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                groups: 4,
                ..request(24, 512, 1024)
            };
            let nv_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                gather_mode: GemmGatherMode::GatheredRows,
                persistent: true,
                uses_pdl: true,
                ..nv_req
            };
            let wo_spec = GroupedGemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest { scale_mode: GemmScaleMode::WeightOnlyNvFp4, ..nv_req },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let nv_prog =
                crate::codegen::gemm::staging::test_nvfp4_read_program(16, true, None, Some(1.0 / 256.0));
            let nv_pack = crate::codegen::gemm::hooked::Packing::parse("g16 w2 p4.1.0").unwrap();
            let nv_hooks = Hooks {
                a: None,
                b: Some(Read { stored: Stored::Packed(nv_pack), program: &nv_prog }),
                epilogue: None,
            };
            let rb_spec = GroupedGemmSpec { req: nv_req, ..wo_spec };
            let wo_p = plan_grouped_gmm_called(wo_spec, h100, GroupedCall::default())
                .unwrap()
                .launch_plan
                .unwrap();
            let rb_p = plan_grouped_gmm_called(
                rb_spec,
                h100,
                GroupedCall { hooks: nv_hooks, ..GroupedCall::default() },
            )
            .unwrap()
            .launch_plan
            .unwrap();
            let wo_q = gemm_product_seconds(&wo_spec.req, &wo_p, &h100, false, Hooks::default(), false)
                .unwrap()
                .unwrap();
            let rb_q = gemm_product_seconds(&rb_spec.req, &rb_p, &h100, false, nv_hooks, false)
                .unwrap()
                .unwrap();
            assert!(
                wo_q < rb_q,
                "H100 NVFP4 4x1024x512 _weight_only ({:.3} us) must beat _read_bank ({:.3} us)",
                wo_q * 1e6,
                rb_q * 1e6,
            );
        }

        // 10. W-as-A planner & pricing witnesses:
        // (a) Persistent multi-tile stage carry wraps across tiles even when one tile's k_steps == stages.
        // (b) Balanced grouped M-tiles (`G=128, M=2176, tm=16`) counts 256 tiles (multi-wave), not 136.
        // (c) Valid L2 scale/X bytes shrink with valid rows rather than charging padded 512B SMEM panels.
        // (d) MXFP4 block-scaled rows price 1B/32 elements (`68 B` per K=128), not NVFP4's 1B/16 (`72 B`).
        {
            let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let base_wasa = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::NvFp4,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::BlockScaledNvFp4,
                gather_mode: GemmGatherMode::GatheredRows,
                groups: 128,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 16,
                requested_tile_n: 128,
                requested_tile_k: 256,
                requested_stages: 2,
                requested_splits: 1,
                ..request(512, 2304, 512)
            };
            let wrap_plan =
                crate::codegen::gemm::plan::derive_gemm_plan(base_wasa, b300).unwrap();
            assert_eq!(gemm_cta_k_steps(&base_wasa, &wrap_plan), 2);
            assert!(
                cta_ring_steps(&base_wasa, &wrap_plan, 2) > u64::from(wrap_plan.stages),
                "persistent multi-tile W-as-A (2304 tiles on <=444 CTAs) must wrap across tiles",
            );
            let single_req = GemmPlanRequest {
                m: 8,
                k: 2304,
                requested_stages: 0,
                ..base_wasa
            };
            let single_plan =
                crate::codegen::gemm::plan::derive_gemm_plan(single_req, b300).unwrap();
            assert_eq!(single_plan.stages, 9);
            assert!(
                cta_ring_steps(&single_req, &single_plan, 9) <= u64::from(single_plan.stages),
                "single-wave M=8 K=2304 W-as-A must not wrap when stages == k_steps == 9",
            );
            let k1_wrap_req = GemmPlanRequest { k: 256, ..base_wasa };
            let k1_wrap_plan = crate::codegen::gemm::plan::derive_gemm_plan(k1_wrap_req, b300).unwrap();
            assert_eq!(
                ring_eff_stages(&k1_wrap_req, &k1_wrap_plan, 1),
                1,
                "persistent K=256 tk=256 st=2 across many tiles still buffers 1 slot for the next tile",
            );

            // (b) Balanced M-tiles shared between plan.rs and cost.rs: G=128, M=2176, tm=16 => 256.
            assert_eq!(
                crate::codegen::gemm::plan::balanced_grouped_m_tiles(2176, 128, 16),
                256,
            );
            let bal_req = GemmPlanRequest {
                m: 2176,
                n: 128,
                k: 2304,
                requested_stages: 0,
                ..base_wasa
            };
            let bal_plan = crate::codegen::gemm::plan::derive_gemm_plan(bal_req, b300).unwrap();
            assert!(
                bal_plan.active_ctas > b300.multiprocessors,
                "G=128 M=2176 N=128 tm=16 has 256 tiles (>148 SMs) and must claim multi-CTA occupancy, got {bal_plan:?}",
            );

            // (c) Valid L2 bytes on skinny W-as-A shrink both when valid X rows drop (16 -> 1) and
            //     when valid W rows drop (N=128 -> N=64, TMA zeroes OOB rows without L2 reads).
            let full_x_req = GemmPlanRequest { m: 2048, n: 128, k: 1152, requested_stages: 0, ..base_wasa };
            let full_x_plan = crate::codegen::gemm::plan::derive_gemm_plan(full_x_req, b300).unwrap();
            let skinny_x_req = GemmPlanRequest { m: 128, ..full_x_req };
            let narrow_n_req = GemmPlanRequest { n: 64, ..full_x_req };
            let svc_full = tma_ring_service(
                &full_x_req, &full_x_plan, &b300, GemmReads::NONE, false, 148, 1,
            ).unwrap();
            let svc_skinny = tma_ring_service(
                &skinny_x_req, &full_x_plan, &b300, GemmReads::NONE, false, 148, 1,
            ).unwrap();
            let svc_narrow_n = tma_ring_service(
                &narrow_n_req, &full_x_plan, &b300, GemmReads::NONE, false, 148, 1,
            ).unwrap();
            assert!(
                svc_skinny.load_busy_s < svc_full.load_busy_s,
                "zero-filled W-as-A X/sfa rows must not bill L2 reads: skinny={:.3e} full={:.3e}",
                svc_skinny.load_busy_s,
                svc_full.load_busy_s,
            );
            assert!(
                svc_narrow_n.load_busy_s < svc_full.load_busy_s,
                "zero-filled W-as-A TMA N=64 rows must not bill 128-row L2 reads: n64={:.3e} n128={:.3e}",
                svc_narrow_n.load_busy_s,
                svc_full.load_busy_s,
            );
            let narrow_n_plan = crate::codegen::gemm::plan::derive_gemm_plan(narrow_n_req, b300).unwrap();
            let (narrow_w_work, (progs, res, _, _)) =
                gemm_launch_geometry(&narrow_n_req, &narrow_n_plan, &b300, GemmReads::NONE).unwrap();
            // Verify Role 1's actual producer work and chain directly against valid `64 * 72`
            // W-scale bytes per M-tile (`128` M-tiles × `64` valid cols × `72` NVFP4 K-blocks),
            // NOT padded `128 * 80` (`128` tile_n × `5 * 16` padded K-blocks).
            let a_lying_n64 = f64::from(narrow_n_req.m) * block_scaled_row_bytes(MmaDType::NvFp4, narrow_n_req.k);
            let role1_n64 = was_a_scale_accounting(&narrow_n_req, &narrow_n_plan, 128, 1, false).role1_work();
            let expected_valid_w_sf = 128.0 * 64.0 * 72.0;
            assert!(
                (role1_n64.l2_bytes - (a_lying_n64 + expected_valid_w_sf)).abs() < 1e-6,
                "Role 1 N=64 K=1152 must read exact 64x72 valid W scales/M-tile: got {} want {}",
                role1_n64.l2_bytes - a_lying_n64,
                expected_valid_w_sf,
            );
            let expected_ch = staged_producer_chain(
                &b300,
                progs,
                res,
                &role1_n64,
                StagedProducerParams::plain(
                    narrow_n_plan.threads_per_block,
                    64,
                    f64::from(128 / narrow_n_req.dtype.element_bits()),
                ),
            )
            .unwrap();
            assert!(
                narrow_w_work.chains.iter().any(|c| (c.seconds - expected_ch.seconds).abs() < 1e-12),
                "gemm_launch_geometry must emit the exact Role 1 chain for valid 64x72 W scales: expected={:.6e} chains={:?}",
                expected_ch.seconds,
                narrow_w_work.chains,
            );

            // (d) MXFP4 block-scaled rows use /32 scale factor cadence, not NVFP4's /16.
            assert_eq!(block_scaled_row_bytes(MmaDType::MxFp4, 128), 68.0);
            assert_eq!(block_scaled_row_bytes(MmaDType::NvFp4, 128), 72.0);
            let mxf4_req = GemmPlanRequest {
                dtype: MmaDType::MxFp4,
                requested_tile_k: 128,
                requested_stages: 2,
                ..base_wasa
            };
            let nvf4_req = GemmPlanRequest { dtype: MmaDType::NvFp4, ..mxf4_req };
            let mxf4_plan = crate::codegen::gemm::plan::derive_gemm_plan(mxf4_req, b300).unwrap();
            let nvf4_plan = crate::codegen::gemm::plan::derive_gemm_plan(nvf4_req, b300).unwrap();
            let (mxf4_work, _) = gemm_launch_geometry(&mxf4_req, &mxf4_plan, &b300, GemmReads::NONE).unwrap();
            let (nvf4_work, _) = gemm_launch_geometry(&nvf4_req, &nvf4_plan, &b300, GemmReads::NONE).unwrap();
            assert!(
                mxf4_work.device_bytes < nvf4_work.device_bytes,
                "MXFP4 (/32 scales) must price fewer device_bytes than NVFP4 (/16): mxf4={} nvf4={}",
                mxf4_work.device_bytes,
                nvf4_work.device_bytes,
            );
        }

        // 2. Ampere `mma.sync` atomic Split-K coalesced SMEM staging (`emit_mma_sync_smem_atomic_reduce_f32`)
        //    shares `DrainMode::from_epilogue` across ranking and quoting: `64x64` plain (`ep_chunk_n=32`)
        //    charges full-sector L2 (`2*updates - scratch`), zero `partial_reductions`, `2*updates` SMEM,
        //    and +1 CTA barrier, whereas tensor-scale-only (`has_ab_tensor_scale`), column-scale-only
        //    (`has_b_column_scales`), and narrow `64x16` (`None`) charge scattered `4*updates - scratch`
        //    and `partial_reductions > 0` identically through `DrainMode::from_epilogue` and
        //    `gemm_product_seconds_mode`.
        {
            use crate::codegen::gemm::GemmEpilogueScales;
            let a100 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
            let req64 = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32, epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::None,
                m: 64, n: 64, k: 512, groups: 1, accumulate: false, tiled_scales: false,
                persistent: true, uses_pdl: false, uses_clc: false, accurate: false,
                requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 32,
                requested_stages: 0, requested_splits: 4,
            };
            let plan64 = crate::codegen::gemm::plan::derive_gemm_plan(req64, a100).unwrap();
            assert_eq!(
                crate::codegen::gemm::epilogue::mma_sync_smem_atomic_reduce_chunk(
                    req64, plan64, false, false, false
                ),
                Some(32)
            );
            let price_work = |scales: GemmEpilogueScales| {
                let mut w = None;
                let drain = DrainMode::from_epilogue(scales, Hooks::default(), PairMode::Whole);
                product_price(
                    &req64,
                    &plan64,
                    &a100,
                    false,
                    (GemmReads::NONE, Hooks::default()),
                    drain,
                    |_, _, launches, _| -> Result<f64, ()> {
                        w = Some(launches[0].work.clone());
                        Ok(0.0)
                    },
                )
                .unwrap();
                w.unwrap()
            };
            let plain_sc = GemmEpilogueScales::default();
            let a_tensor_sc = GemmEpilogueScales { has_a_tensor_scale: true, ..plain_sc };
            let b_tensor_sc = GemmEpilogueScales { has_b_tensor_scale: true, ..plain_sc };
            let col_sc = GemmEpilogueScales { has_b_column_scales: true, ..plain_sc };
            // Verify W-as-A `has_b_col_scales` stays false when only tensor scale is set.
            for sc in [a_tensor_sc, b_tensor_sc] {
                let d = DrainMode::from_epilogue(sc, Hooks::default(), PairMode::Whole);
                assert!(!d.has_b_col_scales && d.has_input_scales);
            }

            let cw = price_work(plain_sc);
            let updates = f64::from(64 * 64 * 4 * 4);
            assert_eq!(cw.partial_reductions, 0.0, "coalesced SMEM atomic split has zero partial sectors");
            for (label, sc) in [
                ("a_tensor_scale", a_tensor_sc),
                ("b_tensor_scale", b_tensor_sc),
                ("col_scale", col_sc),
            ] {
                let sw = price_work(sc);
                assert!(sw.partial_reductions > 0.0, "{label}: scattered fallback must charge partial sectors");
                assert!(
                    ((sw.l2_bytes - cw.l2_bytes) - 2.0 * updates).abs() < 1e-3,
                    "{label}: coalesced L2 delta expected 2*updates={}, got {}",
                    2.0 * updates,
                    sw.l2_bytes - cw.l2_bytes
                );
                assert!(
                    ((cw.shared_bytes - sw.shared_bytes) - 2.0 * updates).abs() < 1e-3,
                    "{label}: coalesced SMEM delta expected 2*updates={}, got {}",
                    2.0 * updates,
                    cw.shared_bytes - sw.shared_bytes
                );
                let c_bars: f64 = cw.chains.iter().map(|c| c.barriers).sum();
                let s_bars: f64 = sw.chains.iter().map(|c| c.barriers).sum();
                assert!(
                    (c_bars - s_bars - 1.0).abs() < 1e-6,
                    "{label}: coalesced drain must add 1 CTA barrier: {c_bars} vs {s_bars}"
                );
                let q_plain = gemm_product_seconds_mode(
                    &req64, &plan64, &a100, false, Hooks::default(), plain_sc, PairMode::Whole,
                ).unwrap().unwrap();
                let q_sc = gemm_product_seconds_mode(
                    &req64, &plan64, &a100, false, Hooks::default(), sc, PairMode::Whole,
                ).unwrap().unwrap();
                assert!(
                    (q_plain - q_sc).abs() > 0.0,
                    "{label}: gemm_product_seconds_mode must distinguish scaled scattered vs plain coalesced ({q_plain} vs {q_sc})"
                );
            }

            let req16 = GemmPlanRequest { n: 16, requested_tile_n: 16, ..req64 };
            let plan16 = crate::codegen::gemm::plan::derive_gemm_plan(req16, a100).unwrap();
            assert_eq!(
                crate::codegen::gemm::epilogue::mma_sync_smem_atomic_reduce_chunk(
                    req16, plan16, false, false, false
                ),
                None
            );
        }

        // 3. Wave 3 Blackwell tile ranking integration:
        //    - Multi-group B300 MoE TGMM (`262144x1024x2048 G=256` BF16) ranks 2-CTA `256x256` in pass 1.
        //    - W-as-A Turbo NVFP4 `M=4096 G=128` selects `cl=1, tile_n=128` while skinny `M=8` picks `tile_m=8`.
        //    - Skinny dense BF16 (`M=16, N=4096, K=4096`) admits Blackwell swapped-A/B in automatic ranking.
        {
            use crate::codegen::gemm::{
                GemmEpilogueScales, GroupedCall, GroupedGemmSpec, Stage4GemmSpec,
                plan_grouped_gmm_called, plan_grouped_tgmm_called, plan_stage4_gemm_with_facts,
            };
            let b300_gmm_spec = |req| GroupedGemmSpec {
                target_sm: TargetSm::Sm103a, req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let b300_dense_spec = |req| Stage4GemmSpec {
                target_sm: TargetSm::Sm103a, req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let moe_tgmm_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm, groups: 256, output_dtype: GemmOutputDType::Bf16,
                persistent: true, uses_pdl: false, ..request(262_144, 1024, 2048)
            };
            let moe_tgmm_lp = plan_grouped_tgmm_called(b300_gmm_spec(moe_tgmm_req), b300, Hooks::default())
                .unwrap().launch_plan.unwrap();
            assert!(
                moe_tgmm_lp.uses_cta_group_2 && moe_tgmm_lp.tile_m == 256 && moe_tgmm_lp.tile_n == 256,
                "B300 G=256 MoE TGMM should select 2-CTA 256x256, got {moe_tgmm_lp:?}",
            );

            for (m, dtype, scale_mode, want_cl) in [
                (4096u32, MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, Some(1u32)),
                (8, MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, Some(1)),
                (4096, MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, None),
            ] {
                let gmm_req = GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm, dtype, output_dtype: GemmOutputDType::Bf16,
                    epilogue: GemmEpilogue::Plain, scale_mode, gather_mode: GemmGatherMode::GatheredRows,
                    groups: 128, persistent: true, uses_pdl: false, ..request(m, 2304, 4096)
                };
                let gmm_lp = plan_grouped_gmm_called(b300_gmm_spec(gmm_req), b300, GroupedCall::default())
                    .unwrap().launch_plan.unwrap();
                assert!(
                    crate::codegen::gemm::plan::is_block_scaled_tcgen05_was_a(gmm_req, gmm_lp),
                    "B300 MoE {dtype:?} M={m} G=128 should select W-as-A, got {gmm_lp:?}",
                );
                if let Some(cl) = want_cl {
                    assert_eq!(gmm_lp.cluster_ctas, cl, "NVFP4 M={m} must keep cl={cl}: {gmm_lp:?}");
                }
                if m == 8 {
                    assert_eq!(gmm_lp.tile_m, 8, "skinny M=8 G=128 should select tile_m=8: {gmm_lp:?}");
                }
            }

            let skinny_dense_req = GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16, persistent: true, uses_pdl: false,
                ..request(16, 4096, 4096)
            };
            // On wide-N single-launch decode (`16x16384x4096`, 1 wave of 64 2-CTA clusters vs 2 waves
            // of 64x64) and on narrow-N SplitPair decode (`16x4096x4096`, Split-K saturating SMs),
            // B300 selects swapped-AB over ordinary 64x64.
            let skinny_wide_req = GemmPlanRequest { n: 16384, ..skinny_dense_req };
            let skinny_wide_lp = plan_stage4_gemm_with_facts(b300_dense_spec(skinny_wide_req), b300)
                .unwrap().launch_plan.unwrap();
            assert!(
                crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(skinny_wide_req, skinny_wide_lp),
                "B300 skinny wide-N dense 16x16384x4096 should select swapped-AB, got {skinny_wide_lp:?}",
            );
            let skinny_pair_lp = crate::codegen::gemm::persistent::plan_stage4_gemm_pair(
                b300_dense_spec(skinny_dense_req), b300, Hooks::default(),
            )
            .unwrap()
            .expect("B300 skinny 16x4096x4096 should plan a SplitPair")
            .sums
            .launch_plan
            .unwrap();
            assert!(
                crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(skinny_dense_req.fp32_sums(), skinny_pair_lp),
                "B300 skinny SplitPair 16x4096x4096 should select swapped-AB, got {skinny_pair_lp:?}",
            );
            // Verify M=48 partial-pin `64x256` keeps 2-CTA swapped-AB reachable alongside ordinary
            // `cl=0`, and small-K BF16 (`K=32`) + TF32 (`K=32`) auto `tile_k` defaults survive.
            for (label, probe_req, expect_cl2, expect_tk) in [
                (
                    "M=48 partial-pin 64x256",
                    GemmPlanRequest {
                        m: 48, n: 16384, k: 4096, requested_tile_m: 64, requested_tile_n: 256,
                        ..skinny_dense_req
                    },
                    true, None,
                ),
                (
                    "K=32 small-K BF16 swapped-AB",
                    GemmPlanRequest {
                        m: 16, n: 16384, k: 32, requested_tile_m: 16, requested_tile_n: 256,
                        ..skinny_dense_req
                    },
                    true, Some(32),
                ),
                (
                    "K=32 TF32 swapped-AB",
                    GemmPlanRequest {
                        m: 16, n: 16384, k: 32, dtype: MmaDType::Tf32,
                        output_dtype: GemmOutputDType::F32, requested_tile_m: 16, requested_tile_n: 128,
                        ..skinny_dense_req
                    },
                    false, Some(32),
                ),
            ] {
                let probe_lp = plan_stage4_gemm_with_facts(b300_dense_spec(probe_req), b300)
                    .unwrap().launch_plan.unwrap();
                assert!(
                    crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(probe_req, probe_lp)
                        && (!expect_cl2 || probe_lp.uses_cta_group_2)
                        && expect_tk.is_none_or(|tk| probe_lp.tile_k == tk),
                    "{label}: expected swapped-AB (cl2={expect_cl2}, tk={expect_tk:?}), got {probe_lp:?}",
                );
            }

            // Swapped-AB `16x256x64` fully pinned (`cl=0` auto-promotes to `cl=2`) and prices
            // `bw_columns == 32` columns/step (NOT 128), while `64x256x64` at `cl=0` preserves
            // the ordinary legal 1-CTA tile rather than displacing it into 2-CTA swapped-AB.
            let swab_2cta_req = GemmPlanRequest {
                requested_tile_m: 16, requested_tile_n: 256, requested_tile_k: 64, ..skinny_dense_req
            };
            let swab_2cta_lp = plan_stage4_gemm_with_facts(b300_dense_spec(swab_2cta_req), b300)
                .unwrap().launch_plan.unwrap();
            assert!(
                swab_2cta_lp.uses_cta_group_2
                    && crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(swab_2cta_req, swab_2cta_lp),
                "fully pinned 16x256x64 swapped-AB must resolve to 2-CTA: {swab_2cta_lp:?}",
            );
            let ord_64x256_req = GemmPlanRequest {
                m: 64,
                requested_tile_m: 64,
                requested_tile_n: 256,
                requested_tile_k: 64,
                ..skinny_dense_req
            };
            let ord_64x256_lp = crate::codegen::gemm::plan::derive_gemm_plan(ord_64x256_req, b300).unwrap();
            assert!(
                !ord_64x256_lp.uses_cta_group_2
                    && ord_64x256_lp.cluster_ctas == 1
                    && !crate::codegen::gemm::plan::is_blackwell_dense_swapped_ab(ord_64x256_req, ord_64x256_lp),
                "64x256x64 at cl=0 must keep ordinary 1-CTA tile rather than displacing into 2-CTA swapped-AB: {ord_64x256_lp:?}",
            );
            let swab_chains = gemm_chains(
                &swab_2cta_req,
                &swab_2cta_lp,
                b300.family,
                GemmReads::NONE,
                DrainMode::default(),
                true,
            )
            .unwrap();
            let k_steps_swab = f64::from(4096u32 / 64);
            assert!(
                (swab_chains[0].columns - k_steps_swab * 32.0).abs() < 1e-6,
                "swapped-AB 16x256 must price 32 cols/step, got {}",
                swab_chains[0].columns / k_steps_swab,
            );

            // Clean dense Blackwell `N=192` (`clean_dense_n64 = true`) skips non-64-multiple N in
            // pass 1, but pass 2 still classifies and admits `128x96x64` when `admit` requires it.
            let n96_req = GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                ..request(128, 192, 256)
            };
            let (_, n96_lp, _) = cheapest_gemm_request_for_layout(
                n96_req,
                &b300,
                (false, 1),
                GemmReads::NONE,
                |p, _| {
                    if (p.tile_m, p.tile_n, p.tile_k) == (128, 96, 64) {
                        Ok(())
                    } else {
                        Err(GemmPlanError::TileUnsupportedOnFamily)
                    }
                },
            )
            .expect("pass 2 must admit skipped 8-col 128x96x64 tile under clean_dense_n64");
            assert_eq!((n96_lp.tile_m, n96_lp.tile_n, n96_lp.tile_k), (128, 96, 64));

            // 2-CTA multi-N W-as-A shared code/scale accounting across Role 1, aggregate `gemm_work`,
            // `gemm_chains`, and `tma_ring_service_tiled`: X scales repeat per peer & N-tile in BOTH
            // Role 1 and `gemm_work.l2_bytes` (+131_072 B for second peer on 4096x512x512), tiled
            // W scales route full 512 B panels to Warp 6 TMA (reflected in `tma_bytes`) while
            // partial final MXFP8 quartets (`K=160, tk=128 -> k_blks=5`) stay on Warps 4..5, and
            // BF16 plain 2B transpose charges less SMEM than hooked 4B.
            let wasa_2cta_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::F8E4M3,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                gather_mode: GemmGatherMode::GatheredRows,
                groups: 128,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 256,
                requested_tile_k: 256,
                requested_stages: 2,
                requested_splits: 1,
                ..request(4096, 512, 512)
            };
            let wasa_2cta_plan = crate::codegen::gemm::plan::derive_gemm_plan_for_b_cluster(
                wasa_2cta_req, b300, false, GemmReads::NONE, 2,
            )
            .unwrap();
            assert!(wasa_2cta_plan.uses_cta_group_2);
            let r1_flat = was_a_scale_accounting(&wasa_2cta_req, &wasa_2cta_plan, 128, 2, false).role1_work();
            let r1_tiled = was_a_scale_accounting(&wasa_2cta_req, &wasa_2cta_plan, 128, 2, true).role1_work();
            let k_sf = f64::from(512u32 / 32);
            let exp_x_codes = 2.0 * 4096.0 * 512.0;
            let exp_x_sf = 2.0 * 2.0 * 4096.0 * k_sf;
            let exp_w_codes = 128.0 * 512.0 * 512.0;
            let exp_w_sf = 128.0 * 512.0 * k_sf;
            let exp_out = 4096.0 * 512.0 * 2.0;
            assert!((r1_flat.l2_bytes - (exp_x_codes + exp_x_sf + exp_w_sf)).abs() < 1e-3);
            assert!((r1_tiled.l2_bytes - (exp_x_codes + exp_x_sf)).abs() < 1e-3);
            let (w_plain_ep, _) = gemm_launch_geometry_with_hooks(
                &wasa_2cta_req, &wasa_2cta_plan, &b300, (GemmReads::NONE, OperandReadHooks::NONE), false,
                DrainMode::default(),
            ).unwrap();
            assert!(
                (w_plain_ep.l2_bytes - (exp_x_codes + exp_x_sf + exp_w_codes + exp_w_sf + exp_out)).abs() < 1e-3,
                "2-CTA W-as-A aggregate gemm_work.l2_bytes must include BOTH peers' X scales (+131072 B): got {} want {}",
                w_plain_ep.l2_bytes,
                exp_x_codes + exp_x_sf + exp_w_codes + exp_w_sf + exp_out,
            );
            let svc_wasa_flat = tma_ring_service_tiled(
                &wasa_2cta_req, &wasa_2cta_plan, &b300, GemmReads::NONE, false, false, 148, 1,
            ).unwrap();
            let svc_wasa_tiled = tma_ring_service_tiled(
                &wasa_2cta_req, &wasa_2cta_plan, &b300, GemmReads::NONE, false, true, 148, 1,
            ).unwrap();
            assert_eq!(
                svc_wasa_tiled.tma_bytes - svc_wasa_flat.tma_bytes,
                1024,
                "tiled 2-CTA W-as-A K=512 tk=256 must bill 2x512=1024 B/step Warp 6 bulk TMA W scales",
            );
            // Partial final MXFP8 quartet (`K=160, tk=128 -> k_blks=5 -> 1 full 512B TMA panel +
            // 1 partial quartet synthesized on Warps 4..5`).
            let wasa_k160_req = GemmPlanRequest {
                k: 160,
                requested_tile_k: 128,
                ..wasa_2cta_req
            };
            let wasa_k160_plan = crate::codegen::gemm::plan::derive_gemm_plan_for_b_cluster(
                wasa_k160_req, b300, false, GemmReads::NONE, 2,
            )
            .unwrap();
            let r1_k160_tiled = was_a_scale_accounting(&wasa_k160_req, &wasa_k160_plan, 128, 2, true).role1_work();
            let exp_k160_x = 2.0 * 4096.0 * 160.0 + 2.0 * 2.0 * 4096.0 * 5.0;
            let exp_k160_partial_w = 128.0 * 512.0 * 1.0;
            assert!(
                (r1_k160_tiled.l2_bytes - (exp_k160_x + exp_k160_partial_w)).abs() < 1e-3,
                "tiled MXFP8 K=160 Role 1 must include partial final quartet W-scale L2 ({exp_k160_partial_w} B): got {}",
                r1_k160_tiled.l2_bytes - exp_k160_x,
            );
            let svc_k160_flat = tma_ring_service_tiled(
                &wasa_k160_req, &wasa_k160_plan, &b300, GemmReads::NONE, false, false, 148, 1,
            ).unwrap();
            let svc_k160_tiled = tma_ring_service_tiled(
                &wasa_k160_req, &wasa_k160_plan, &b300, GemmReads::NONE, false, true, 148, 1,
            ).unwrap();
            assert_eq!(
                svc_k160_flat.raw_l2_bytes,
                144 * 80 + (32 + 128) * 5 / 2,
                "MXFP8 K=160 tk=128 (2 steps, 16 X + 128 W valid rows) must average 11,920 B/step L2",
            );
            assert_eq!(svc_k160_tiled.raw_l2_bytes, 144 * 80 + (32 * 5 + 512 + 128) / 2);
            assert_eq!(svc_k160_flat.tma_bytes, 128 * 128, "flat TMA must keep full 128x128 destination box");
            assert_eq!(
                svc_k160_tiled.tma_bytes - svc_k160_flat.tma_bytes,
                256,
                "tiled MXFP8 K=160 tk=128 (2 steps, 1 full 512B panel) must bill 256 B/step Warp 6 bulk TMA",
            );
            // Longest-walk averaging on Dense split-K (`K=160, tk=64, splits=2` -> [64+64] vs [32])
            // bills full 128 B/row/step on the longest split, and packed B (`g24 w3`) preserves
            // exact two-group `row_bytes(48) == 24` rounding on `K=48, tk=64` (16B-aligned A).
            let split_k160_req = GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_splits: 2,
                ..request(128, 128, 160)
            };
            let split_k160_plan = crate::codegen::gemm::plan::derive_gemm_plan(split_k160_req, b300).unwrap();
            let svc_split_k160 = tma_ring_service(
                &split_k160_req, &split_k160_plan, &b300, GemmReads::NONE, false, 2, 1,
            ).unwrap();
            assert_eq!(
                svc_split_k160.raw_l2_bytes,
                (128 + 128) * 128,
                "Dense K=160 tk=64 splits=2 longest walk [64+64] must bill full 128 B/row/step",
            );
            let packed_b = RawOperand::Packed { group: 24, words: 3 };
            let packed_reads = GemmReads { a: None, b: Some(packed_b) };
            let pack_k48_req = GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_splits: 1,
                ..request(128, 128, 48)
            };
            let (pack_k48_plan, _) =
                derive_gemm_plan_for_layout(pack_k48_req, b300, (false, 1), packed_reads).unwrap();
            let svc_pack_k48 = tma_ring_service(
                &pack_k48_req, &pack_k48_plan, &b300, packed_reads, false, 1, 1,
            ).unwrap();
            assert_eq!(
                svc_pack_k48.raw_l2_bytes,
                128 * 96 + 128 * 24,
                "packed B (g24 w3) on K=48 tk=64 must bill exact two-group row_bytes(48)=24 B/row, not proportional 36 B",
            );
            // Shallow-K Dense 2-CTA/SM doubling (`160` tiles <= `296` doubled CTAs on 148-SM B300)
            // must collapse TMEM to 1 turn (`tmem_turns == 1`, `tmem_columns == 128`) so Turn 1 is
            // never dead unreachable storage.
            let shallow_1wave_req = GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                ..request(2560, 1024, 64)
            };
            let shallow_1wave_lp =
                crate::codegen::gemm::plan::derive_gemm_plan(shallow_1wave_req, b300).unwrap();
            assert_eq!(
                (shallow_1wave_lp.active_ctas, shallow_1wave_lp.tmem_turns, shallow_1wave_lp.tmem_columns),
                (296, 1, 128),
                "shallow-K Dense 160-tile doubled to 296 CTAs must collapse TMEM to single turn: {shallow_1wave_lp:?}",
            );
            let (w_hook_ep, _) = gemm_launch_geometry_with_hooks(
                &wasa_2cta_req, &wasa_2cta_plan, &b300, (GemmReads::NONE, OperandReadHooks::NONE), false,
                DrainMode { elem_ops: true, ..DrainMode::default() },
            ).unwrap();
            assert!(
                w_plain_ep.shared_bytes < w_hook_ep.shared_bytes,
                "plain BF16 2B W-as-A transpose must charge less SMEM than hooked 4B: plain={} hook={}",
                w_plain_ep.shared_bytes,
                w_hook_ep.shared_bytes,
            );

            // Non-W-as-A Blackwell block-scaled direct 1D TMA vs `L_ROLE_AUX` panel/instruction
            // pricing, tiled vs flat legal-width ranking, and aligned 1-group MXFP8 TGMM:
            let mx2_req = GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                output_dtype: GemmOutputDType::Bf16,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 256,
                requested_tile_n: 256,
                requested_tile_k: 128,
                requested_splits: 1,
                ..request(256, 256, 128)
            };
            let mx2_lp = crate::codegen::gemm::plan::derive_gemm_plan(mx2_req, b300).unwrap();
            assert!(mx2_lp.uses_cta_group_2);
            let drain_tiled = DrainMode::default().with_tiled_scales(true, true);
            let svc_mx2_tiled = tma_ring_service_mode(
                &mx2_req, &mx2_lp, &b300, GemmReads::NONE, false, drain_tiled, 2, 1,
            ).unwrap();
            let svc_mx2_flat = tma_ring_service_mode(
                &mx2_req, &mx2_lp, &b300, GemmReads::NONE, false, DrainMode::default(), 2, 1,
            ).unwrap();
            assert_eq!(
                svc_mx2_tiled.tma_bytes - svc_mx2_flat.tma_bytes,
                3 * 512,
                "2-CTA 256x256x128 MXFP8 direct-TMA must bill exact 3x512=1536 B/CTA scale TMA",
            );
            assert_eq!(
                svc_mx2_tiled.raw_l2_bytes,
                32_768 + 3 * 512,
                "2-CTA 256x256x128 MXFP8 direct-TMA must bill 32768 code + 1536 scale = 34304 B/CTA L2",
            );
            let (w_mx2_tiled, _) = gemm_launch_geometry_with_hooks(
                &mx2_req, &mx2_lp, &b300, (GemmReads::NONE, OperandReadHooks::NONE), false, drain_tiled,
            ).unwrap();
            let (w_mx2_flat, _) = gemm_launch_geometry_with_hooks(
                &mx2_req, &mx2_lp, &b300, (GemmReads::NONE, OperandReadHooks::NONE), false, DrainMode::default(),
            ).unwrap();
            assert!(
                w_mx2_tiled.chains.iter().all(|c| c.fences == 0.0),
                "direct-TMA MXFP8 Dense must eliminate L_ROLE_AUX proxy fences: {:?}",
                w_mx2_tiled.chains,
            );
            assert!(
                w_mx2_flat.chains.iter().any(|c| c.fences > 0.0),
                "flat MXFP8 Dense must retain L_ROLE_AUX proxy fences: {:?}",
                w_mx2_flat.chains,
            );
            assert!(
                w_mx2_flat
                    .chains
                    .iter()
                    .any(|c| c.whole_copies >= 1.0 && c.whole_copy_bytes >= 32_768.0),
                "one-step flat MXFP8 Dense must preserve parallel A/B TMA whole-copy latency: {:?}",
                w_mx2_flat.chains,
            );
            // Row-strided flat scale sectors at K=1024 (k_blks=32 B/row): 128 rows x 32 B = 4096 B
            // cold sectors per 128-row panel (vs 512 B coalesced tiled), and unaligned K=160 (k_blks=5)
            // bills the scalar `ld.global.u8` path (`aux_int_ops` strictly > aligned K=128).
            let mx2_k1024_req = GemmPlanRequest { k: 1024, ..mx2_req };
            let mx2_k1024_lp = crate::codegen::gemm::plan::derive_gemm_plan(mx2_k1024_req, b300).unwrap();
            let flat_k1024_acct = block_scale_staging_accounting(
                &mx2_k1024_req,
                &mx2_k1024_lp,
                GemmReads::NONE,
                1,
                1,
                DrainMode::default(),
                1,
                Some((Some(0), 1)),
            );
            assert_eq!(
                flat_k1024_acct.flat_cold_a_step_bytes, 4096.0,
                "flat MXFP8 K=1024 (32 B/row) must touch 4096 B of cold 32B sectors per 128-row panel",
            );
            assert!(
                flat_k1024_acct.ring_sf_l2_bytes_per_step > 3 * 512,
                "flat MXFP8 K=1024 under tight L1 must bill strided sector traffic > 3x512 B",
            );
            assert_eq!(
                w_mx2_tiled.l2_bytes,
                65_536.0 + 2.0 * 1536.0 + 256.0 * 256.0 * 2.0,
                "2-CTA 256x256x128 MXFP8 aggregate L2 must charge 2 CTAs x 3x512 B scales",
            );
            // Both tiled and flat MXFP8 can evaluate unaligned widths.
            // The selected tile must price no higher than the legal
            // aligned contender, with both scale operands tiled.
            for (lbl, m, n, k) in [
                ("dense_2k", 32_768u32, 2048u32, 2048u32),
                ("dense_8k", 32_768, 8192, 2048),
                ("dense_qkvz_dw", 2048, 12_288, 32_768),
            ] {
                let spec = crate::codegen::gemm::Stage4GemmSpec {
                        target_sm: TargetSm::Sm103a,
                        req: GemmPlanRequest {
                            dtype: MmaDType::F8E4M3,
                            scale_mode: GemmScaleMode::BlockScaledMxFp8,
                            output_dtype: GemmOutputDType::Bf16,
                            persistent: true,
                            uses_pdl: true,
                            ..request(m, n, k)
                        },
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
                        input_tiled_scales: true,
                        round_pre_act: false,
                };
                let price = |requested_tile_n| {
                    let req = GemmPlanRequest { requested_tile_n, ..spec.req };
                    let plan = crate::codegen::gemm::plan_stage4_gemm_with_facts(
                        crate::codegen::gemm::Stage4GemmSpec { req, ..spec }, b300,
                    ).unwrap().launch_plan.unwrap();
                    let seconds = gemm_product_seconds_mode_tiled(
                        &req, &plan, &b300, false, Hooks::default(), spec.epilogue_scales,
                        PairMode::Whole, (true, true),
                    ).unwrap().unwrap();
                    (plan, seconds)
                };
                let (lp, chosen) = price(0);
                let (aligned, baseline) = price(128);
                assert_eq!(aligned.tile_n, 128);
                assert!(chosen <= baseline && lp.tile_n >= 128, "{lbl}: {chosen} vs {baseline}: {lp:?}");
            }
            let flat_384_req = GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                ..request(4096, 384, 2048)
            };
            let ranked_flat = rank_dense_gemm_tiles(
                flat_384_req,
                &b300,
                (false, 1),
                (GemmReads::NONE, OperandReadHooks::NONE),
                DrainMode::default(),
                None,
            )
            .unwrap();
            assert!(
                ranked_flat.tiles.iter().any(|t| matches!(t, Some((_, 192, ..)))),
                "flat MXFP8 N=384 must keep legal width tile_n=192 in pass-1 candidate pool",
            );
            // Aligned 1-group `M=4096` MXFP8 `GroupedTgmm` must NOT blanket-defer `tile_k > 128`
            // in pass 1 and must report `kmask_frac == 0.0` (zero boundary straddling).
            let tg_1g_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                groups: 1,
                persistent: true,
                uses_pdl: false,
                ..request(4096, 2048, 2048)
            };
            let ranked_tg = rank_dense_gemm_tiles(
                tg_1g_req,
                &b300,
                (false, 1),
                (GemmReads::NONE, OperandReadHooks::NONE),
                drain_tiled,
                None,
            )
            .unwrap();
            assert!(
                ranked_tg.tiles.iter().any(|t| matches!(t, Some((_, _, 256, ..)))),
                "aligned 1-group M=4096 MXFP8 TGMM must rank tile_k=256 in pass 1 (no blanket deferral)",
            );
            let tg_1g_k256 = crate::codegen::gemm::plan::derive_gemm_plan(
                GemmPlanRequest { requested_tile_k: 256, ..tg_1g_req },
                b300,
            )
            .unwrap();
            assert_eq!(tg_1g_k256.tile_k, 256);
            let tg_1g_acct = block_scale_staging_accounting(
                &tg_1g_req, &tg_1g_k256, GemmReads::NONE, 1, 1, drain_tiled, 1, None,
            );
            assert_eq!(tg_1g_acct.kmask_frac, 0.0, "aligned 1-group M=4096 TGMM must have 0 kmask fraction");
            let tg_moe_req = GemmPlanRequest { groups: 128, ..tg_1g_req };
            let tg_moe_acct = block_scale_staging_accounting(
                &tg_moe_req, &tg_1g_k256, GemmReads::NONE, 1, 1, drain_tiled, 1, None,
            );
            assert!(tg_moe_acct.kmask_frac > 0.0, "multi-group short-expert TGMM must charge boundary kmask");
        }
    }

    #[test]
    fn compulsory_l2_and_single_smem_owners_agree_across_gemm_attention_and_rows() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        // 1. F2: GEMM, Attention (fwd + bwd), and multi-pass Rows all set `compulsory_l2_bytes`
        //    strictly below repeated `l2_bytes` so one unified `quote` prices every family alike.
        let gemm_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16,
            persistent: true,
            uses_pdl: false,
            ..request(2048, 4096, 4096)
        };
        let (gemm_plan, _) =
            derive_gemm_plan_for_layout(gemm_req, b300, (false, 1), GemmReads::NONE).unwrap();
        let (gemm_w, _) =
            gemm_launch_geometry(&gemm_req, &gemm_plan, &b300, GemmReads::NONE).unwrap();
        assert!(
            gemm_w.l2_bytes > gemm_w.device_bytes
                && gemm_w.compulsory_l2_bytes == 0.0
                && gemm_w.compulsory_l2() == gemm_w.l2_bytes,
            "Concrete tiled GEMM retains full CTA L2 fetch demand uniformly across quote and rank_key: l2={} dev={} comp={}",
            gemm_w.l2_bytes,
            gemm_w.device_bytes,
            gemm_w.compulsory_l2()
        );

        let attn_fwd_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward, dtype: MmaDType::Bf16,
            batch: 2, seq_q: 2048, seq_kv: 2048, num_q_heads: 16, num_kv_heads: 4,
            head_dim: 128, value_dim: 128, page_size: 0, mask: AttentionMask::Causal,
            softcap: false, has_sinks: false, has_doc_ids: false, accurate: false, uses_pdl: false,
            keeps_probabilities: false, staged_key_bytes: 0, values_in_key: false,
            makes: crate::codegen::attention::plan::GRADIENTS_MADE, split_grads: false,
            requested_block_q: 0, requested_block_kv: 0, requested_stages: 0, requested_splits: 0,
        };
        let attn_fwd_plan = derive_attention_plan(attn_fwd_req, h100).unwrap();
        let (attn_fwd_w, _) = attention_work_with_grid(
            &attn_fwd_req,
            &attn_fwd_plan,
            (1, 1),
            AttentionCostSurface::default(),
            0,
            h100,
        )
        .unwrap();
        assert!(
            attn_fwd_w.l2_bytes > attn_fwd_w.device_bytes
                && attn_fwd_w.compulsory_l2() == attn_fwd_w.device_bytes,
            "Attention fwd must cap compulsory L2 at distinct bytes: l2={} dev={} comp={}",
            attn_fwd_w.l2_bytes,
            attn_fwd_w.device_bytes,
            attn_fwd_w.compulsory_l2()
        );

        let attn_bwd_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            ..attn_fwd_req
        };
        let attn_bwd_plan = derive_attention_plan(attn_bwd_req, h100).unwrap();
        let (attn_bwd_w, _) = backward_attention_work_with_grid(
            &attn_bwd_req,
            &attn_bwd_plan,
            (1, 1),
            AttentionCostSurface::default(),
        )
        .unwrap();
        assert!(
            attn_bwd_w.l2_bytes > attn_bwd_w.device_bytes
                && attn_bwd_w.compulsory_l2() == attn_bwd_w.device_bytes,
            "Attention bwd must cap compulsory L2 at distinct bytes: l2={} dev={} comp={}",
            attn_bwd_w.l2_bytes,
            attn_bwd_w.device_bytes,
            attn_bwd_w.compulsory_l2()
        );

        // Wide uncached LayerNorm (Pass-2 reread): non-tiled row kernels leave `compulsory_l2_bytes`
        // unset (`0.0`) so `compulsory_l2()` retains full `l2_bytes > device_bytes`.
        let wide_ln = RowPriceSpec::RowNorm {
            spec: RowNormSpec {
                kind: RowNormKind::LayerNorm,
                threads_per_block: 256,
                ..rms_norm_spec(TargetSm::Sm90a, 8192)
            },
            backward: false,
            fixed_ctas: None,
            opts: RowNormPriceOpts::default(),
        };
        let (ln_w, _, _, _, _) = row_launch_work(wide_ln, 128, 8192, &h100).unwrap();
        assert!(
            ln_w.l2_bytes > ln_w.device_bytes
                && ln_w.compulsory_l2_bytes == 0.0
                && ln_w.compulsory_l2() == ln_w.l2_bytes,
            "Non-tiled multi-pass RowNorm must retain full compulsory L2: l2={} dev={} comp={}",
            ln_w.l2_bytes,
            ln_w.device_bytes,
            ln_w.compulsory_l2()
        );

        // 2. F3 (Attention): 1-tile sliding-window coded cached decode derives 1 code area directly
        //    during candidate admission and occupancy (`decode_runs_on_forward` / `derive_attention_plan`
        //    / `plan_attention_with_facts`), admitting a tight-SMEM H100 tile (`190 KiB <= 227 KiB`
        //    with 1 code area vs `243 KiB > 227 KiB` with 2) and matching `plan_attention_with_facts`.
        use crate::codegen::attention::{
            AttentionCodegenSpec, AttentionLayout, AttentionSurface, CodeKind, CodeScales, Codes, KeyCache,
            plan_attention_with_facts,
        };
        let cache = KeyCache {
            pages: None,
            sources: false,
            partials: false,
            codes: Some(Codes { kind: CodeKind::E4m3, scales: CodeScales::Token }),
        };
        let surface = AttentionSurface {
            layout: AttentionLayout::Bshd,
            heads: 64,
            cache: Some(cache),
            ..AttentionSurface::default()
        };
        let staged = surface.staged_key_bytes(128, 128);
        assert!(staged > 0);
        // `gqa_ratio = 64`, `block_q = 64` -> `packed_heads = 64`, `tile_tokens = 1`; with
        // `SlidingWindow { window_size: 1 }`, `cached_most_tiles == 1` -> 1 code area (vs 2 for `Full`).
        let coded_full_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeDirect,
            batch: 2,
            seq_q: 1,
            seq_kv: 256,
            num_q_heads: 64,
            num_kv_heads: 1,
            mask: AttentionMask::Full,
            staged_key_bytes: staged,
            requested_block_q: 64,
            requested_block_kv: 64,
            requested_stages: 1,
            ..attn_fwd_req
        };
        let coded_win1_req = AttentionPlanRequest {
            mask: AttentionMask::SlidingWindow { window_size: 1 },
            ..coded_full_req
        };
        let coded_full_plan = derive_attention_plan(coded_full_req, h100).unwrap();
        let coded_win1_plan = derive_attention_plan(coded_win1_req, h100).unwrap();
        assert!(
            coded_win1_plan.smem_bytes < coded_full_plan.smem_bytes,
            "1-tile coded decode must reserve 1 code area (win1={} < full={})",
            coded_win1_plan.smem_bytes,
            coded_full_plan.smem_bytes
        );
        let codegen_spec = AttentionCodegenSpec::decoding(
            "test_coded_win1".into(),
            TargetSm::Sm90a,
            &coded_win1_req,
            &coded_win1_plan,
            surface,
        );
        let planned_win1 = plan_attention_with_facts(&codegen_spec, h100).unwrap();
        assert_eq!(
            coded_win1_plan.smem_bytes, planned_win1.smem_bytes,
            "planner and plan_attention_with_facts must agree on 1-tile coded decode SMEM"
        );

        // Tight-SMEM H100 BF16 DecodeDirect (`D=256, Dv=160, bq/bkv=64/128, stages=1, window=1`,
        // token scales = 424 B/key): 1 code area fits (~190 KiB <= 227 KiB), whereas 2 code areas
        // exceed H100 SMEM (~243 KiB > 227 KiB). Candidate admission must admit `window=1` on the
        // tensor-core forward route and agree with `plan_attention_with_facts`.
        let tight_staged = surface.staged_key_bytes(256, 160);
        assert_eq!(tight_staged, 424);
        let tight_win1_req = AttentionPlanRequest {
            head_dim: 256,
            value_dim: 160,
            staged_key_bytes: tight_staged,
            requested_block_kv: 128,
            ..coded_win1_req
        };
        let tight_full_req = AttentionPlanRequest { mask: AttentionMask::Full, ..tight_win1_req };
        assert!(
            crate::codegen::attention::plan::decode_runs_on_forward(tight_win1_req, h100, 64),
            "1-tile window=1 tight coded decode must be admitted on tensor-core forward route"
        );
        assert!(
            !crate::codegen::attention::plan::decode_runs_on_forward(tight_full_req, h100, 64),
            "Full-mask tight coded decode (2 code areas ~243 KiB) must not fit H100 SMEM"
        );
        let tight_plan = derive_attention_plan(tight_win1_req, h100).unwrap();
        assert!(tight_plan.uses_tensor_core && tight_plan.smem_bytes <= h100.max_smem_bytes);
        let tight_spec = AttentionCodegenSpec::decoding(
            "test_coded_tight_win1".into(),
            TargetSm::Sm90a,
            &tight_win1_req,
            &tight_plan,
            surface,
        );
        let planned_tight = plan_attention_with_facts(&tight_spec, h100).unwrap();
        assert_eq!(tight_plan.smem_bytes, planned_tight.smem_bytes);

        // 3. Learned GBDT ranking consistency on H100 dense BF16 (`rank_key == quote` under
        //    `compulsory_l2()`): never pick a slower `cluster_ctas = 2` tile over a faster
        //    `cluster_ctas = 1` tile, and learned GBDT pricing is active and strictly informs
        //    quotes beyond the compulsory L2 floor.
        assert!(rime_facts::quote::shipped().gbdt_active_for(Some("h100"), Some("gemm")));
        let capture_whole_smem = |r: &GemmPlanRequest, p: &GemmLaunchPlan| {
            let mut smem = None;
            product_price(
                r, p, &h100, true, (GemmReads::NONE, Hooks::default()), DrainMode::default(),
                |_, _, launches, _| -> Result<f64, ()> { smem = Some(launches[0].shared_bytes_cta); Ok(0.0) },
            )
            .unwrap()
            .expect("whole Hopper price");
            smem
        };
        for (m, n, k) in [(512, 4096, 2048), (1024, 8192, 24576), (4096, 4096, 512), (4096, 4096, 4096)] {
            let req = GemmPlanRequest { persistent: true, ..request(m, n, k) };
            let (chosen_req, chosen_plan, _) =
                cheapest_gemm_request_for_layout(req, &h100, (true, 1), GemmReads::NONE, |_, _| Ok(())).unwrap();
            let rk = gemm_plan_rank_key_hooked(&chosen_req, &chosen_plan, &h100, true, GemmReads::NONE, OperandReadHooks::NONE)
                .unwrap()
                .unwrap();
            let qt = gemm_product_seconds(&chosen_req, &chosen_plan, &h100, true, Hooks::default(), false)
                .unwrap()
                .unwrap();
            assert!(
                (rk - qt).abs() <= 1e-12 * qt.max(1.0),
                "H100 {m}x{n}x{k}: rank_key ({rk}) must match quote ({qt})"
            );
            if let Ok((c2_plan, _)) = derive_gemm_plan_for_destination(
                GemmPlanRequest { requested_tile_m: 256, requested_tile_n: 128, requested_tile_k: 64, ..req },
                h100,
                (true, 1),
                GemmReads::NONE,
                DenseDestination::WHOLE,
                2,
            ) {
                let c2_qt = gemm_product_seconds(&req, &c2_plan, &h100, true, Hooks::default(), false)
                    .unwrap()
                    .unwrap();
                assert!(
                    qt <= c2_qt * (1.0 + 1e-12),
                    "H100 {m}x{n}x{k}: chosen {}x{}x{} (c={}, {qt:.6e}s) must not be slower than 2x1 cluster ({c2_qt:.6e}s)",
                    chosen_plan.tile_m,
                    chosen_plan.tile_n,
                    chosen_plan.tile_k,
                    chosen_plan.cluster_ctas,
                );
            }
            if m == 4096 && n == 4096 {
                let ep = crate::codegen::gemm::persistent::hopper_smem_epilogue(
                    req, chosen_plan, NvidiaIsaFamily::HopperWgmmaTma,
                )
                .expect("H100 4096x4096 kn must retain Hopper TMA epilogue");
                assert_eq!(
                    (chosen_plan.tile_m, chosen_plan.tile_n, chosen_plan.stages, ep.bufs),
                    (256, 256, 4, 2),
                    "H100 4096x4096x{k} kn must keep full 4-stage double-buffered 256x256 ring (no stale GBDT SMEM cliff or b1 downgrade): {chosen_plan:?} ep={ep:?}",
                );
                let one_bank = ep.base_offset + chosen_plan.warpgroups * ep.sub_bytes;
                assert_eq!(
                    capture_whole_smem(&req, &chosen_plan),
                    Some(u64::from(one_bank)),
                    "H100 4096x4096x{k} Whole TMA must score same-carveout one-bank baseline, not expanded epilogue SMEM",
                );
            }
        }
        // Verify exact carveout-boundary and realizable-buffer-count rules on 1-CTA Hopper tiles:
        // - `128x192x64 st=4` (`b=1,2` in 196 KiB vs `b=3` = 209 KiB in 228 KiB): retains `smem_bytes`.
        // - `128x160x64 st=4` (145 KiB ring, 8 KiB/buf, full `b=5` = 185 KiB in 196 KiB): skips
        //   unrealizable odd `b=3` (169 KiB) and scores legal `b=4` (177 KiB).
        let plan_h100_1cta = |tn: u32| {
            let r = GemmPlanRequest {
                persistent: true,
                requested_tile_m: 128,
                requested_tile_n: tn,
                requested_tile_k: 64,
                requested_stages: 4,
                ..request(4096, 4096, 4096)
            };
            let (p, _) = derive_gemm_plan_for_destination(
                r, h100, (true, 1), GemmReads::NONE, DenseDestination::WHOLE, 1,
            )
            .unwrap();
            (r, p)
        };
        let (req_192, p192) = plan_h100_1cta(192);
        assert_eq!(
            capture_whole_smem(&req_192, &p192),
            Some(u64::from(p192.smem_bytes)),
            "128x192x64 st=4 stepping up hardware carveout (196->228 KiB) must retain exact smem_bytes",
        );
        let (req_160, p160) = plan_h100_1cta(160);
        let ep160 = crate::codegen::gemm::persistent::hopper_smem_epilogue(
            req_160, p160, NvidiaIsaFamily::HopperWgmmaTma,
        )
        .unwrap();
        assert_eq!(
            capture_whole_smem(&req_160, &p160),
            Some(u64::from(ep160.base_offset + 4 * p160.warpgroups * ep160.sub_bytes)),
            "128x160x64 st=4 must score legal b=4 (177 KiB), skipping unrealizable odd b=3",
        );
        // On 1-wave H100 `1024x2048x512 nk`, `256x160 st=5` (104 CTAs; b=2 already in 228 KiB
        // carveout, expanded to b=5 inside 228 KiB) must retain its lead over `256x128x128 st=3`
        // (single-shot 2-subtile box) and 64-CTA `256x256`.
        let req_1k_nk = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16,
            persistent: true,
            ..request(1024, 2048, 512)
        };
        let (_, p_1k_nk, _) = cheapest_gemm_request_for_layout(
            req_1k_nk, &h100, (false, 1), GemmReads::NONE, |_, _| Ok(()),
        )
        .unwrap();
        beats_admitted_tile(req_1k_nk, h100, false, p_1k_nk, (256, 160, 64, 5, 0));
        beats_admitted_tile(req_1k_nk, h100, false, p_1k_nk, (256, 128, 128, 3, 0));

        // 4. Prefill `AttentionCostSurface::with_packed_heads` carries `gqa_group_tile` into
        //    candidate admission and BSHD `effective_gqa` group accounting before ranking.
        let bshd_dq_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            mask: AttentionMask::Full,
            batch: 2,
            num_q_heads: 1,
            num_kv_heads: 1,
            seq_q: 32_768,
            seq_kv: 32_768,
            head_dim: 256,
            value_dim: 256,
            makes: crate::codegen::attention::plan::BackwardMakes {
                key_grads: false,
                query_grads: true,
                bias_grads: false,
                delta_of_output: false,
                adds_query_grads: false,
                ordered_band: false,
            },
            ..attn_fwd_req
        };
        let dq_packed_surf = AttentionCostSurface { has_spans: true, has_key_bits: true, ..AttentionCostSurface::default() }
            .with_packed_heads(8);
        let mut saw_packed_admit = false;
        let (_, dq_plan) = cheapest_attention_request_with_surface_admit(
            bshd_dq_req,
            (16, 2),
            dq_packed_surf,
            &b300,
            |plan| {
                assert!(plan.gqa_packed_q && plan.gqa_group_tile == 8);
                saw_packed_admit = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(saw_packed_admit && dq_plan.gqa_packed_q && dq_plan.gqa_group_tile == 8);
        // Partial packing (`packed = 4` on BSHD `gqa = 8` -> `groups = 2`) must count `2 * Hkv` head programs.
        let partial_surf = dq_packed_surf.with_packed_heads(4);
        let partial_plan = effective_attention_plan(bshd_dq_req, (16, 2), partial_surf, b300).unwrap();
        let partial_entries =
            attention_launch_entries_with_grid(&bshd_dq_req, &partial_plan, (16, 2), partial_surf, &b300)
                .unwrap()
                .unwrap();
        let expected_partial_ctas =
            i64::from(32_768u32.div_ceil(partial_plan.block_q / 4)) * 2 * 2 * 2;
        assert_eq!(partial_entries[0].1.0, expected_partial_ctas);
    }
}
