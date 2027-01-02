//! Pure-Rust (`#![forbid(unsafe_code)]`, zero external dependencies) Layer 2 in-cell GBDT
//! residual model and canonical 23-feature dimensionless physics extractor for `ResidualCalibrator`.
//!
//! Design:
//! - Extracts 23 dimensionless hardware/workload ratios directly from pinned `nvgpu-lean` SKU
//!   facts and `rime-facts::Work` counters (explicitly excluding raw `ptxas` covariates, which
//!   degraded held-out regret in cross-validation).
//! - Trains a deterministic SplitMix64 bootstrap ensemble of L2-regularized histogram regression
//!   trees (best-first up to `max_leaf_nodes`, capped `max_depth`, `min_samples_leaf`) over
//!   centered log-residuals `ln(observed / physics) - layer1_bias`, optionally combining the L2
//!   anchor with within-group pairwise LambdaMART ranking gradients and group-intact bootstrap OOB
//!   calibration when observations carry workload group ids.
//! - Calibrates out-of-bag residual spread with split-conformal 80%/95% widening and clips member
//!   predictions within `[min_target - 0.5, max_target + 0.5]` so unseen configurations cannot blow
//!   up. Activated strictly inside calibrated `(sku, family)` cells with `>= min_cell_rows` rows
//!   and at least one learned feature split.

use std::collections::BTreeMap;

use crate::FactsError;
use crate::bounds::{BoundsError, SplitMix64};
use crate::catalog::pinned_facts_for;
use crate::nvgpu_lean::NvgpuLeanFacts;
use crate::work::Work;

/// Number of canonical dimensionless features for Layer 2 in-cell GBDT residual modeling.
pub const RESIDUAL_FEATURE_COUNT: usize = 23;

/// Index of the binary `rime_priced` provenance indicator (`1.0` for Rime-priced, `0.0` for
/// lean-only fallback) inside canonical 23-feature residual vectors.
pub const RIME_PRICED_FEATURE_IDX: usize = 21;

/// Ordered names of the 23 dimensionless residual features (no raw `ptxas` covariates).
///
/// Sub-16-bit tensor formats (`fp8`, `nvfp4`, `nvfp4_k96`) are aggregated honestly under
/// `share_tensor_narrow` (index 4) and `narrow_tensor_share` (index 16).
pub const RESIDUAL_FEATURE_NAMES: [&str; RESIDUAL_FEATURE_COUNT] = [
    "share_dram",
    "share_l2",
    "share_shared",
    "share_tensor16",
    "share_tensor_narrow",
    "share_tf32",
    "share_mufu",
    "share_issue",
    "log_intensity_over_balance",
    "log_waves",
    "tail",
    "log_launches",
    "occupancy_threads",
    "regs_pressure",
    "regs_per_thread",
    "smem_pressure",
    "narrow_tensor_share",
    "exp_per_flop",
    "reductions_per_byte",
    "clock_ratio",
    "log_rime_over_lean",
    "rime_priced",
    "log_seconds_scale",
];

/// Why a residual feature vector is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureFault {
    /// Not `RESIDUAL_FEATURE_COUNT` features.
    Count,
    /// A feature is NaN or infinite.
    NonFinite,
    /// `rime_priced` is neither `0.0` nor `1.0`.
    Provenance,
}

/// Whether `features` are of a Rime-priced launch: `rime_priced` is `1.0`, or `0.0`, among as many
/// finite features as a calibrator reads.
pub fn rime_priced(features: &[f64]) -> Result<bool, FeatureFault> {
    if features.len() != RESIDUAL_FEATURE_COUNT {
        return Err(FeatureFault::Count);
    }
    let mut i = 0usize;
    while i < features.len() {
        if !features[i].is_finite() {
            return Err(FeatureFault::NonFinite);
        }
        i += 1;
    }
    let flag = features[RIME_PRICED_FEATURE_IDX];
    if flag == 1.0 {
        Ok(true)
    } else if flag == 0.0 {
        Ok(false)
    } else {
        Err(FeatureFault::Provenance)
    }
}

/// [`rime_priced`], its refusal said in words.
pub fn features_indicate_rime_base(features: &[f64]) -> Result<bool, BoundsError> {
    rime_priced(features).map_err(|fault| {
        BoundsError::InvalidModel(match fault {
            FeatureFault::Count => format!(
                "residual features must have length {RESIDUAL_FEATURE_COUNT}, got {}",
                features.len()
            ),
            FeatureFault::NonFinite => "residual features must be finite".into(),
            FeatureFault::Provenance => format!(
                "residual feature rime_priced (index {RIME_PRICED_FEATURE_IDX}) must be 0.0 or 1.0, got {}",
                features[RIME_PRICED_FEATURE_IDX]
            ),
        })
    })
}

/// Per-launch workload summary consumed by `extract_residual_features`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchFeatureInput {
    pub work: Work,
    pub programs: u64,
    pub resident: u64,
    pub warps: f64,
    pub live_regs: f64,
    pub shared_bytes_cta: u64,
    /// Optional explicit chip-wide simultaneous CTA slots (e.g. `33 * 4 = 132` for GPC-limited
    /// 4-CTA Blackwell clusters on 148 SMs). `None` uses `rates.sms * resident`.
    pub wave_slots: Option<u64>,
}

/// Borrowed per-launch workload summary avoiding `Work` clones across pricing calls.
#[derive(Debug, Clone, Copy)]
pub struct LaunchFeatureRef<'a> {
    pub work: &'a Work,
    pub programs: u64,
    pub resident: u64,
    pub warps: f64,
    pub live_regs: f64,
    pub shared_bytes_cta: u64,
    pub wave_slots: Option<u64>,
}

/// Zero-allocation slice view over any per-launch workload representation.
pub trait LaunchFeatureView {
    fn as_feature_ref(&self) -> LaunchFeatureRef<'_>;
}

impl LaunchFeatureInput {
    pub fn as_ref(&self) -> LaunchFeatureRef<'_> {
        LaunchFeatureRef {
            work: &self.work,
            programs: self.programs,
            resident: self.resident,
            warps: self.warps,
            live_regs: self.live_regs,
            shared_bytes_cta: self.shared_bytes_cta,
            wave_slots: self.wave_slots,
        }
    }
}

impl LaunchFeatureView for LaunchFeatureInput {
    fn as_feature_ref(&self) -> LaunchFeatureRef<'_> {
        self.as_ref()
    }
}

impl LaunchFeatureView for LaunchFeatureRef<'_> {
    fn as_feature_ref(&self) -> LaunchFeatureRef<'_> {
        *self
    }
}

/// Computes the `nvgpu-lean` physics runtime bound (seconds) and the canonical 23 dimensionless
/// residual features for a sequence of launches on a SKU.
pub fn extract_residual_features_from_facts(
    facts: &NvgpuLeanFacts,
    launches: &[LaunchFeatureInput],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    launch_features(facts, launches, rime_seconds, sm_clock_mhz)
}

/// Keep the fitted features on the same transfer estimates used at
/// training. A planner can also identify the compulsory L2 traffic
/// when its estimate includes repeated accesses across tiles.
/// Stack-only hardware throughput rates derived directly from `NvgpuLeanFacts` for
/// [`launch_features`] and [`crate::online_cal::NodeSiliconProfile`], matching
/// `SkuBounds::from_facts` bit-for-bit without heap allocations (`BTreeMap`/`String` construction
/// in `SkuBounds`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SkuFeatureRates {
    pub(crate) sms: std::num::NonZeroU32,
    pub(crate) clock_mhz: f64,
    pub(crate) clock_hz: f64,
    pub(crate) dram_per_s: f64,
    pub(crate) l2_per_s: Option<f64>,
    pub(crate) shared_per_s: Option<f64>,
    pub(crate) tensor16_flops_per_s: f64,
    pub(crate) tensor8_flops_per_s: Option<f64>,
    pub(crate) tensor_tf32_flops_per_s: Option<f64>,
    pub(crate) nvfp4_flops_per_s: Option<f64>,
    pub(crate) nvfp4_k96_flops_per_s: Option<f64>,
    pub(crate) exp_per_s: Option<f64>,
    pub(crate) issue_ops_per_s: f64,
    pub(crate) threads_per_sm: f64,
    pub(crate) regs_per_sm: f64,
    pub(crate) smem_per_sm: f64,
    pub(crate) kernel_gap_s: f64,
}

impl SkuFeatureRates {
    /// A catalog part without a simulator document still has an analytic
    /// clock, memory and ISA resource model. Resolve those rates once when
    /// a profile is created. Do not assign the part a different SKU's fit.
    pub(crate) fn for_sku(sku: &str) -> Result<Option<(&'static str, Self)>, BoundsError> {
        if let Some(facts) = pinned_facts_for(sku) {
            return Ok(Some((&facts.part, Self::cached_or_compute(facts)?)));
        }
        let ((key, _), target) = crate::catalog::skus().iter()
            .find(|((key, _), _)| key.eq_ignore_ascii_case(sku))
            .ok_or_else(|| FactsError::UnknownTarget(sku.into()))?;
        // Other accelerators and pre-BF16 GPUs still have analytic
        // prices, but no basis for the GPU model's throughput ratios.
        if target.spec.architecture().multiprocessor.is_none() || target.spec.bf16_peak().is_none() {
            return Ok(None);
        }
        Ok(Some((key, Self::from_target(&target.spec)?)))
    }

    pub(crate) fn for_profile(sku: &str) -> Result<(&'static str, Self), BoundsError> {
        Self::for_sku(sku)?.ok_or_else(|| BoundsError::InvalidModel(format!(
            "a silicon profile requires GPU multiprocessor and BF16 throughput for {sku}"
        )))
    }

    fn from_target(spec: &crate::catalog::TargetSpec) -> Result<Self, BoundsError> {
        let missing = || BoundsError::InvalidModel(format!(
            "incomplete GPU throughput model for {}", spec.device_kind
        ));
        let hardware = spec.architecture().multiprocessor.ok_or_else(missing)?;
        let sms = spec.multiprocessors.ok_or_else(missing)?;
        let clock_hz = spec.loaded_clock_hz().ok_or_else(missing)?;
        let each = clock_hz * f64::from(sms.get());
        let target = crate::work::PricedTarget::new(spec.clone())?;
        let device = target.rates(true);
        Ok(Self {
            sms,
            clock_hz,
            clock_mhz: clock_hz / 1e6,
            dram_per_s: spec.memory_rate().ok_or_else(missing)?,
            l2_per_s: spec.l2_rate(),
            shared_per_s: Some(hardware.shared_bytes_per_clock as f64 * each),
            tensor16_flops_per_s: spec.bf16_peak().ok_or_else(missing)?,
            tensor8_flops_per_s: spec.fp8_peak(),
            tensor_tf32_flops_per_s: device.tf32.map(crate::work::Rate::get),
            nvfp4_flops_per_s: device.nvfp4.map(crate::work::Rate::get),
            nvfp4_k96_flops_per_s: device.nvfp4_k96.map(crate::work::Rate::get),
            exp_per_s: device.special.map(crate::work::Rate::get),
            issue_ops_per_s: hardware.issue_per_clock as f64 * each,
            threads_per_sm: hardware.resident_threads as f64,
            regs_per_sm: hardware.registers as f64,
            smem_per_sm: spec.shared_budget() as f64,
            kernel_gap_s: spec.launch_seconds().unwrap_or(0.0),
        })
    }

    pub(crate) fn from_facts(facts: &NvgpuLeanFacts) -> Result<Self, BoundsError> {
        let (sms_u32, smsps, clock_mhz_u64) = crate::bounds::sku_core_geometry(facts)?;

        let sms = f64::from(sms_u32);
        let clock_u = u128::from(clock_mhz_u64);
        let clock_mhz = clock_mhz_u64 as f64;
        let clock_hz = clock_mhz * 1e6;
        let pos_f64 = |v: f64| (v.is_finite() && v > 0.0).then_some(v);

        let dram_per_s = facts
            .dram_bytes_per_sec
            .filter(|x| x.is_finite() && *x > 0.0)
            .map(|x| x.round() as u128)
            .filter(|&x| x > 0)
            .map(|bps| crate::bounds::ExactRate::per_second(bps, clock_u))
            .transpose()?
            .and_then(|rate| pos_f64(rate.per_cycle_f64() * clock_hz))
            .ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} missing positive DRAM rate", facts.part))
            })?;

        let l2_per_s = if let Some((instances, units, cycles)) = facts.l2_resource {
            let rate = crate::bounds::ExactRate::new(u128::from(units), u128::from(cycles))?;
            pos_f64((instances as f64) * rate.per_cycle_f64() * clock_hz)
        } else {
            facts
                .l2_slices
                .filter(|&v| v > 0)
                .zip(facts.l2_slice_bytes_per_cycle.filter(|&v| v > 0))
                .and_then(|(slices, bpc)| pos_f64((slices as f64) * (bpc as f64) * clock_hz))
        };

        let shared_per_s = facts
            .l1_bytes_per_cycle
            .filter(|&v| v > 0)
            .and_then(|bpc| pos_f64(sms * (bpc as f64) * clock_hz));

        let mac_rate = |fma: Option<i64>| -> Option<f64> {
            fma.filter(|&v| v > 0)
                .and_then(|v| pos_f64(sms * (v as f64) * clock_hz))
        };
        let tensor16_flops_per_s = 2.0
            * mac_rate(facts.tensor_fma_per_cycle_16).ok_or_else(|| {
                BoundsError::InvalidModel(format!(
                    "SKU {:?} missing positive 16-bit tensor rate",
                    facts.part
                ))
            })?;
        let tensor8_flops_per_s = mac_rate(facts.tensor_fma_per_cycle_8).map(|v| 2.0 * v);
        let tensor_tf32_flops_per_s = mac_rate(facts.tensor_fma_per_cycle_tf32).map(|v| 2.0 * v);
        let (fp4, k96) = facts.packed_rates();
        let nvfp4_flops_per_s = fp4
            .and_then(|v| pos_f64(sms * (v as f64) * clock_hz))
            .map(|v| 2.0 * v);
        let nvfp4_k96_flops_per_s = k96
            .and_then(|v| pos_f64(sms * (v as f64) * clock_hz))
            .map(|v| 2.0 * v);

        // Canonical exponential throughput uses `MUFU.EX2` when present (e.g. B300 interval 4 -> 32/clk),
        // falling back to `MUFU` (interval 8 -> 16/clk) via `NvgpuLeanFacts::exponentials_per_clock`.
        let exp_per_s = facts
            .exponentials_per_clock()
            .and_then(|per_sm_clk| pos_f64(per_sm_clk * sms * clock_hz));
        let issue_ops_per_s = (u128::from(sms_u32) * u128::from(smsps)) as f64 * 32.0 * clock_hz;
        let threads_per_sm = facts
            .max_threads_per_sm
            .map(|v| v as f64)
            .filter(|&v| v > 0.0)
            .ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} missing max_threads_per_sm", facts.part))
            })?;
        let regs_per_sm = facts
            .regs_per_sm
            .map(|v| v as f64)
            .filter(|&v| v > 0.0)
            .ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} missing regs_per_sm", facts.part))
            })?;
        let smem_per_sm = facts
            .smem_per_sm
            .map(|v| v as f64)
            .filter(|&v| v > 0.0)
            .ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} missing smem_per_sm", facts.part))
            })?;
        let kernel_gap_s = facts
            .launch_kernel_gap_ps
            .map_or(0.0, |ps| (ps as f64) * 1e-12);

        Ok(Self {
            sms: std::num::NonZeroU32::new(sms_u32).expect("validated SM count"),
            clock_mhz,
            clock_hz,
            dram_per_s,
            l2_per_s,
            shared_per_s,
            tensor16_flops_per_s,
            tensor8_flops_per_s,
            tensor_tf32_flops_per_s,
            nvfp4_flops_per_s,
            nvfp4_k96_flops_per_s,
            exp_per_s,
            issue_ops_per_s,
            threads_per_sm,
            regs_per_sm,
            smem_per_sm,
            kernel_gap_s,
        })
    }

    pub(crate) fn cached_or_compute(facts: &NvgpuLeanFacts) -> Result<Self, BoundsError> {
        static CACHE: std::sync::OnceLock<Vec<(&'static NvgpuLeanFacts, SkuFeatureRates)>> =
            std::sync::OnceLock::new();
        let table = CACHE.get_or_init(|| {
            crate::catalog::pinned_sku_facts()
                .iter()
                .filter_map(|doc| Self::from_facts(doc).ok().map(|rates| (doc, rates)))
                .collect()
        });
        if let Some(&(_, rates)) = table.iter().find(|(doc, _)| std::ptr::eq(*doc, facts)) {
            return Ok(rates);
        }
        Self::from_facts(facts)
    }
}

pub(crate) fn launch_features(
    facts: &NvgpuLeanFacts,
    launches: &[LaunchFeatureInput],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    launch_features_from(facts, launches, rime_seconds, sm_clock_mhz)
}

pub(crate) fn launch_features_from<T: LaunchFeatureView>(
    facts: &NvgpuLeanFacts,
    launches: &[T],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    launch_features_at(&SkuFeatureRates::cached_or_compute(facts)?, &facts.part, launches, rime_seconds, sm_clock_mhz, None)
}

pub(crate) fn launch_features_at<T: LaunchFeatureView>(
    rates: &SkuFeatureRates,
    sku: &str,
    launches: &[T],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
    profile: Option<&crate::online_cal::NodeSiliconProfile>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    if launches.is_empty() {
        return Err(BoundsError::InvalidModel(
            "extract_residual_features requires at least one launch".into(),
        ));
    }
    let check_nonneg = |val: f64, label: &str| -> Result<f64, BoundsError> {
        if !val.is_finite() || val < 0.0 {
            return Err(BoundsError::InvalidModel(format!(
                "work counter {label} must be finite and non-negative, got {val}"
            )));
        }
        Ok(val)
    };
    let demand_time = |amount: f64, rate: Option<f64>, label: &str| -> Result<f64, BoundsError> {
        let amt = check_nonneg(amount, label)?;
        if amt == 0.0 {
            return Ok(0.0);
        }
        let r = rate.filter(|&v| v.is_finite() && v > 0.0).ok_or_else(|| {
            BoundsError::InvalidModel(format!(
                "SKU {:?} does not support nonzero {label} demand ({amt})",
                sku
            ))
        })?;
        Ok(amt / r)
    };

    let silicon = crate::catalog::skus().iter()
        .find_map(|((part, _), target)| part.eq_ignore_ascii_case(sku).then_some(&target.spec));
    let mut term_sums = [0.0f64; 8];
    let mut lean_total = 0.0f64;
    let mut floor = 0.0f64;
    let mut max_waves = 0.0f64;
    let mut max_tail = 1.0f64;

    let mut total_flops = 0.0f64;
    let mut total_narrow_flops = 0.0f64;
    let mut total_device_bytes = 0.0f64;
    let mut total_exponentials = 0.0f64;
    let mut total_reductions = 0.0f64;
    let mut max_occ_threads = 0.0f64;
    let mut max_regs_pressure = 0.0f64;
    let mut max_regs_per_thread = 0.0f64;
    let mut max_smem_pressure = 0.0f64;

    for entry in launches {
        let launch = entry.as_feature_ref();
        let w = launch.work;
        let t_dram = demand_time(w.device_bytes, Some(rates.dram_per_s), "device_bytes")?;
        // A device with no L2 spec imposes no separate L2 constraint
        // until the first measurement supplies it (as in work::memory_rates).
        let l2_time = |bytes, name| match rates.l2_per_s {
            None => check_nonneg(bytes, name).map(|_| 0.0),
            rate => demand_time(bytes, rate, name),
        };
        let t_l2 = l2_time(w.l2_bytes, "l2_bytes")?;
        let _ = check_nonneg(w.compulsory_l2_bytes, "compulsory_l2_bytes")?;
        let t_shared = demand_time(w.shared_bytes, rates.shared_per_s, "shared_bytes")?;
        // Canonical Work tensor counters (`flops`, `tf32_flops`, `fp8_flops`, `nvfp4_flops`,
        // `nvfp4_k96_flops`) are distinct additive demands on the tensor unit (`work.rs:1302-1306`).
        let t_tensor16 = demand_time(w.flops, Some(rates.tensor16_flops_per_s), "flops")?;
        let t_tf32 = demand_time(w.tf32_flops, rates.tensor_tf32_flops_per_s, "tf32_flops")?;
        let t_fp8 = demand_time(w.fp8_flops, rates.tensor8_flops_per_s, "fp8_flops")?;
        let t_nvfp4 = demand_time(w.nvfp4_flops, rates.nvfp4_flops_per_s, "nvfp4_flops")?;
        let t_nvfp4_k96 =
            demand_time(w.nvfp4_k96_flops, rates.nvfp4_k96_flops_per_s, "nvfp4_k96_flops")?;
        let t_tensor_narrow = t_fp8 + t_nvfp4 + t_nvfp4_k96;
        let t_tensor_total = t_tensor16 + t_tensor_narrow + t_tf32;
        let t_mufu = demand_time(w.exponentials, rates.exp_per_s, "exponentials")?;

        let _ = check_nonneg(w.operations, "operations")?;
        let _ = check_nonneg(w.conversions, "conversions")?;
        let _ = check_nonneg(w.integer_operations, "integer_operations")?;
        let _ = check_nonneg(w.integer_multiply_adds, "integer_multiply_adds")?;
        let _ = check_nonneg(w.shuffles, "shuffles")?;
        let _ = check_nonneg(w.control, "control")?;
        let _ = check_nonneg(w.issue_excess, "issue_excess")?;
        let issued = w.scalars().issued().max(0.0);
        let t_issue = demand_time(issued, Some(rates.issue_ops_per_s), "issued")?;
        let terms = [
            t_dram,
            t_l2,
            t_shared,
            t_tensor16,
            t_tensor_narrow,
            t_tf32,
            t_mufu,
            t_issue,
        ];

        let programs = launch.programs.max(1) as f64;
        // A launch with fewer programs than SMs can occupy only one
        // block per participating SM, even when many more would fit.
        let active = launch.programs.div_ceil(u64::from(rates.sms.get()));
        let resident = launch.resident.min(active).max(1);
        let resident_f = resident as f64;
        let (_, cap) = crate::work::wave_geometry(rates.sms, resident, launch.wave_slots);
        let sms = f64::from(rates.sms.get());
        let full_slots = sms * resident_f;
        let slots = cap.get() as f64;
        let waves = programs / slots;
        let tail = waves.ceil() / waves;
        // When GPC cluster limits hold simultaneous slots below `sms * resident` (e.g. 132 vs
        // 148 SMs on Blackwell 4-CTA clusters), per-SM pipelines run at `slots / full_slots` of
        // chip-wide peak (`work.rs:1959`) while chip-wide DRAM/L2 keep full bandwidth.
        let sm_scale = (full_slots / slots).max(1.0);
        let sm_service = [t_shared, t_tensor_total, t_mufu, t_issue]
            .into_iter()
            .fold(0.0f64, f64::max);
        // Fit and rank with the same whole-wave estimate. The feature
        // includes every L2 request. The quote counts compulsory demand.
        let service = |l2: f64| (sm_service * sm_scale).max(t_dram).max(l2) * tail + rates.kernel_gap_s;
        lean_total += service(t_l2);
        let compulsory = l2_time(w.compulsory_l2(), "compulsory L2 bytes")?;
        // The last dependent instruction cannot retire before its
        // producer. The path calculation overlaps ring stages and
        // concurrent producers, retaining the longest chain only.
        let dependency = match silicon {
            Some(spec) if !w.chains.is_empty() => {
                let chain = crate::work::chained(w, spec);
                let mp = spec.architecture().multiprocessor;
                let lone = resident == 1 && mp.is_some_and(|m| launch.warps <= m.issue_per_clock as f64 / 32.0);
                if lone && launch.warps > 0.0 {
                    let schedulers = mp.map_or(0.0, |m| m.issue_per_clock as f64 / 32.0);
                    let delay = mp.and_then(|m| m.issue_interval).unwrap_or_default() * schedulers / launch.warps;
                    chain + sm_service.max(t_issue * delay) * sms / programs
                } else { chain }
            }
            _ => w.chains.iter().map(|c| c.exposed).fold(0.0, f64::max),
        };
        floor += match profile {
            None => service(compulsory).max(dependency + rates.kernel_gap_s),
            Some(p) => {
                // Re-evaluate the bottleneck. Scaling a single catalog maximum
                // by an average hides crossover from compute to memory.
                let sm = (t_shared.max(t_mufu).max(t_issue) / p.clock_scale())
                    .max(t_tensor_total / p.tensor_scale());
                let service = (sm * sm_scale).max(t_dram / p.dram_scale()).max(compulsory / p.l2_scale()) * tail;
                service.max(dependency / p.clock_scale()) + p.launch_gap_seconds()
            }
        };

        for i in 0..8 {
            term_sums[i] += terms[i];
        }
        max_waves = max_waves.max(waves);
        max_tail = max_tail.max(tail * sm_scale);

        total_flops += w.flops + w.tf32_flops + w.fp8_flops + w.nvfp4_flops + w.nvfp4_k96_flops;
        total_narrow_flops += w.fp8_flops + w.nvfp4_flops + w.nvfp4_k96_flops;
        total_device_bytes += w.device_bytes;
        total_exponentials += w.exponentials;
        total_reductions +=
            check_nonneg(w.global_reductions, "global_reductions")?
            + check_nonneg(w.whole_reductions, "whole_reductions")?;

        // Compute every physical occupancy / register / shared-memory ratio per launch before
        // aggregating across launches so heterogeneous launches never combine incompatible maxima.
        let warps = check_nonneg(launch.warps, "warps")?;
        let live_regs = check_nonneg(launch.live_regs, "live_regs")?;
        let threads = warps * 32.0;
        let occ_threads = (resident_f * threads) / rates.threads_per_sm;
        let regs_pressure = if threads > 0.0 {
            (live_regs * threads * resident_f) / rates.regs_per_sm
        } else {
            0.0
        };
        let regs_per_thread = live_regs / 255.0;
        let smem_pressure = ((launch.shared_bytes_cta as f64) * resident_f) / rates.smem_per_sm;
        max_occ_threads = max_occ_threads.max(occ_threads);
        max_regs_pressure = max_regs_pressure.max(regs_pressure);
        max_regs_per_thread = max_regs_per_thread.max(regs_per_thread);
        max_smem_pressure = max_smem_pressure.max(smem_pressure);
    }

    if !lean_total.is_finite() || lean_total <= 0.0 {
        return Err(BoundsError::InvalidModel(
            "extract_residual_features produced non-positive lean bound".into(),
        ));
    }

    let total_tensor_sum = term_sums[3] + term_sums[4] + term_sums[5];
    let bound = [
        term_sums[0],
        term_sums[1],
        term_sums[2],
        total_tensor_sum,
        term_sums[6],
        term_sums[7],
    ]
    .into_iter()
    .fold(0.0f64, f64::max)
    .max(1e-30);
    let bytes_denom = total_device_bytes + 1.0;
    let balance = rates.tensor16_flops_per_s / rates.dram_per_s;
    let clock_ratio = match sm_clock_mhz {
        Some(mhz) if mhz.is_finite() && mhz > 0.0 => (mhz * 1e6) / rates.clock_hz,
        _ => 1.0,
    };
    let (log_rime_over_lean, rime_priced) = match rime_seconds {
        Some(rs) if rs.is_finite() && rs > 0.0 => ((rs / lean_total).ln(), 1.0),
        _ => (0.0, 0.0),
    };

    let features = [
        term_sums[0] / bound,
        term_sums[1] / bound,
        term_sums[2] / bound,
        term_sums[3] / bound,
        term_sums[4] / bound,
        term_sums[5] / bound,
        term_sums[6] / bound,
        term_sums[7] / bound,
        (((total_flops + 1.0) / bytes_denom) / balance).ln(),
        max_waves.max(1e-3).ln(),
        max_tail,
        (launches.len().max(1) as f64).ln(),
        max_occ_threads,
        max_regs_pressure,
        max_regs_per_thread,
        max_smem_pressure,
        total_narrow_flops / (total_flops + 1.0),
        ((total_exponentials / (total_flops + 1.0)) * 1e3).ln_1p(),
        ((total_reductions / bytes_denom) * 1e3).ln_1p(),
        clock_ratio,
        log_rime_over_lean,
        rime_priced,
        lean_total.log10(),
    ];
    if features.iter().any(|v| !v.is_finite()) {
        return Err(BoundsError::InvalidModel(
            "extract_residual_features produced non-finite feature value".into(),
        ));
    }
    Ok((floor, features))
}

/// Convenience entry point resolving `sku` directly against pinned `nvgpu-lean` facts.
pub fn extract_residual_features(
    sku: &str,
    launches: &[LaunchFeatureInput],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    let facts = pinned_facts_for(sku).ok_or_else(|| FactsError::UnknownTarget(sku.to_string()))?;
    extract_residual_features_from_facts(facts, launches, rime_seconds, sm_clock_mhz)
}

/// Hyperparameters for the pure-Rust Layer 2 bootstrap GBDT ensemble.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GbdtConfig {
    pub num_members: usize,
    pub max_trees: usize,
    pub learning_rate: f64,
    pub max_leaf_nodes: usize,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub l2_regularization: f64,
    pub max_bins: usize,
    pub min_cell_rows: u64,
    pub seed: u64,
    /// Relative weight of the within-group pairwise LambdaMART ranking loss alongside the L2
    /// log-residual anchor (`0.0` = pure L2 squared error; `> 0.0` optimizes within-group ordering
    /// whenever observations carry multi-row groups).
    pub ranking_weight: f64,
    /// Logistic slope `sigma > 0` for within-group pairwise LambdaMART log-runtime margins.
    pub ranking_sigma: f64,
}

impl Default for GbdtConfig {
    fn default() -> Self {
        Self {
            num_members: 16,
            max_trees: 160,
            learning_rate: 0.05,
            max_leaf_nodes: 15,
            max_depth: 6,
            min_samples_leaf: 8,
            l2_regularization: 1.0,
            max_bins: 64,
            min_cell_rows: 8,
            seed: 0,
            ranking_weight: 1.0,
            ranking_sigma: 4.0,
        }
    }
}

impl GbdtConfig {
    pub fn validate(&self) -> Result<(), BoundsError> {
        if self.num_members == 0
            || self.max_trees == 0
            || self.max_leaf_nodes < 2
            || self.max_depth == 0
            || self.min_samples_leaf == 0
            || self.min_cell_rows == 0
            || !(2..=255).contains(&self.max_bins)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.learning_rate > 1.0
            || !self.l2_regularization.is_finite()
            || self.l2_regularization < 0.0
            || !self.ranking_weight.is_finite()
            || self.ranking_weight < 0.0
            || !self.ranking_sigma.is_finite()
            || self.ranking_sigma <= 0.0
        {
            return Err(BoundsError::InvalidModel(
                "invalid GBDT hyperparameters".into(),
            ));
        }
        Ok(())
    }
}

/// Compact flat node inside a `RegressionTree`.
///
/// `left == 0` encodes a leaf whose prediction is `value`; internal nodes route
/// `features[feature as usize] <= value` to `left` and otherwise to `right`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeNode {
    pub feature: u16,
    pub left: u16,
    pub right: u16,
    pub value: f64,
}

/// One flat regression tree with zero pointer chasing.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionTree {
    pub nodes: Vec<TreeNode>,
}

/// Why a flat tree is malformed (`RegressionTree::fault`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeFault {
    /// No root node.
    Empty,
    /// A node's value is NaN or infinite.
    NonFinite,
    /// A leaf (`left == 0`) names a right child.
    LeafRight,
    /// An internal node reads a feature past `feature_dim`, or a child that is not after it or is
    /// past the last node.
    Child,
}

/// Why node `idx` of `n` makes a tree over `feature_dim` features malformed, if it does.
fn node_fault(node: TreeNode, idx: usize, n: usize, feature_dim: usize) -> Option<TreeFault> {
    let left = usize::from(node.left);
    let right = usize::from(node.right);
    if !node.value.is_finite() {
        Some(TreeFault::NonFinite)
    } else if left == 0 {
        if right != 0 { Some(TreeFault::LeafRight) } else { None }
    } else if usize::from(node.feature) >= feature_dim
        || left <= idx
        || right <= idx
        || left >= n
        || right >= n
    {
        Some(TreeFault::Child)
    } else {
        None
    }
}

impl RegressionTree {
    /// The first node that makes the tree malformed, and why. A tree without one `predict` walks
    /// from its root to a leaf, each step to a later node, reading only features below
    /// `feature_dim`, and returns that leaf's finite value.
    pub fn fault(&self, feature_dim: usize) -> Option<(usize, TreeFault)> {
        let n = self.nodes.len();
        if n == 0 {
            return Some((0, TreeFault::Empty));
        }
        let mut found = None;
        let mut idx = 0;
        while found.is_none() && idx < n {
            match node_fault(self.nodes[idx], idx, n, feature_dim) {
                Some(why) => found = Some((idx, why)),
                None => idx += 1,
            }
        }
        found
    }

    pub fn validate(&self, feature_dim: usize) -> Result<(), BoundsError> {
        let why: String = match self.fault(feature_dim) {
            None => return Ok(()),
            Some((_, TreeFault::Empty)) => "regression tree must have at least one root node".into(),
            Some((idx, TreeFault::NonFinite)) => {
                format!("regression tree node {idx} has non-finite value")
            }
            Some((idx, TreeFault::LeafRight)) => {
                format!("regression tree leaf {idx} has non-zero right child")
            }
            Some((idx, TreeFault::Child)) => {
                format!("regression tree internal node {idx} has invalid feature/child indices")
            }
        };
        Err(BoundsError::InvalidModel(why))
    }

    /// Whether the root node is an internal feature split rather than a constant leaf.
    #[inline]
    pub fn has_split(&self) -> bool {
        if self.nodes.is_empty() {
            false
        } else {
            self.nodes[0].left != 0
        }
    }

    /// The leaf `features` reach from the root: at each internal node, its left child where the
    /// node's feature is at most its value, else its right. Defined for a tree without `fault` and
    /// at least `feature_dim` features.
    #[inline]
    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut idx = 0;
        while self.nodes[idx].left != 0 {
            let node = self.nodes[idx];
            idx = usize::from(if features[usize::from(node.feature)] <= node.value {
                node.left
            } else {
                node.right
            });
        }
        self.nodes[idx].value
    }
}

/// One boosted ensemble member trained on a deterministic bootstrap resample.
#[derive(Debug, Clone, PartialEq)]
pub struct GbdtMember {
    pub base_score: f64,
    pub trees: Vec<RegressionTree>,
}

impl GbdtMember {
    pub fn validate(&self, feature_dim: usize) -> Result<(), BoundsError> {
        if !self.base_score.is_finite() {
            return Err(BoundsError::InvalidModel(
                "GBDT member base_score must be finite".into(),
            ));
        }
        for tree in &self.trees {
            tree.validate(feature_dim)?;
        }
        Ok(())
    }

    /// Whether at least one tree in this member contains an internal feature split.
    pub fn has_learned_split(&self) -> bool {
        let mut i = 0;
        while i < self.trees.len() {
            if self.trees[i].has_split() {
                return true;
            }
            i += 1;
        }
        false
    }

    /// The base score plus each tree's leaf, summed in order (by index, so the sum extracts with its
    /// loop state).
    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut out = self.base_score;
        let mut i = 0;
        while i < self.trees.len() {
            out += self.trees[i].predict(features);
            i += 1;
        }
        out
    }
}

/// Bootstrap ensemble of pure-Rust L2-regularized histogram regression trees with out-of-bag
/// conformal spread calibration and strict target-range clipping.
#[derive(Debug, Clone, PartialEq)]
pub struct GbdtEnsemble {
    pub feature_dim: usize,
    pub oob_var: f64,
    pub min_target: f64,
    pub max_target: f64,
    pub members: Vec<GbdtMember>,
}

struct BinnedDataset {
    n: usize,
    dim: usize,
    /// Per-feature sorted split thresholds (length `<= max_bins - 1`).
    thresholds: Vec<Vec<f64>>,
    /// Row-major `n * dim` bin indices (`0..=thresholds[f].len()`).
    bins: Vec<u8>,
}

impl BinnedDataset {
    fn build(features: &[Vec<f64>], max_bins: usize) -> Self {
        let n = features.len();
        let dim = features[0].len();
        let mut thresholds = Vec::with_capacity(dim);
        let mut bins = vec![0u8; n * dim];
        let mut col = Vec::with_capacity(n);

        for f in 0..dim {
            col.clear();
            for row in features {
                col.push(row[f]);
            }
            col.sort_by(f64::total_cmp);
            col.dedup();
            let mut cuts = Vec::new();
            if col.len() >= 2 {
                if col.len() <= max_bins {
                    for pair in col.windows(2) {
                        cuts.push(0.5 * (pair[0] + pair[1]));
                    }
                } else {
                    for b in 1..max_bins {
                        let pos = (b * (col.len() - 1)) / max_bins;
                        let cut = 0.5 * (col[pos] + col[(pos + 1).min(col.len() - 1)]);
                        if cuts.last().is_none_or(|&prev| cut > prev) {
                            cuts.push(cut);
                        }
                    }
                }
            }
            for (r, row) in features.iter().enumerate() {
                let v = row[f];
                let bin = cuts.partition_point(|&t| v > t);
                bins[r * dim + f] = bin as u8;
            }
            thresholds.push(cuts);
        }
        Self {
            n,
            dim,
            thresholds,
            bins,
        }
    }
}

struct ActiveLeaf {
    node_idx: usize,
    depth: usize,
    rows: Vec<usize>,
    sum_g: f64,
    sum_h: f64,
    sum_w: u64,
    best_split: Option<(usize, usize, f64, f64)>,
}

struct BestSplit {
    leaf_pos: usize,
    feature: usize,
    bin: usize,
    threshold: f64,
    gain: f64,
}

fn find_best_split(
    data: &BinnedDataset,
    leaf: &ActiveLeaf,
    grads: &[f64],
    hessians: &[f64],
    weights: &[u32],
    cfg: &GbdtConfig,
) -> Option<(usize, usize, f64, f64)> {
    let min_distinct = cfg.min_samples_leaf.min(2);
    if leaf.depth >= cfg.max_depth || leaf.rows.len() < 2 * min_distinct {
        return None;
    }
    let lambda = cfg.l2_regularization;
    let parent_denom = leaf.sum_h + lambda;
    if !parent_denom.is_finite() || parent_denom <= 0.0 {
        return None;
    }
    let parent_score = (leaf.sum_g * leaf.sum_g) / parent_denom;
    let min_w = cfg.min_samples_leaf as u64;
    let mut best: Option<(usize, usize, f64, f64)> = None;

    for f in 0..data.dim {
        let cuts = &data.thresholds[f];
        if cuts.is_empty() {
            continue;
        }
        let mut hist_g = [0.0f64; 256];
        let mut hist_h = [0.0f64; 256];
        let mut hist_w = [0u64; 256];
        let mut hist_u = [0usize; 256];
        for &r in &leaf.rows {
            let b = usize::from(data.bins[r * data.dim + f]);
            let w = weights[r];
            let wf = f64::from(w);
            hist_g[b] += wf * grads[r];
            hist_h[b] += wf * hessians[r];
            hist_w[b] += u64::from(w);
            hist_u[b] += 1;
        }
        let mut left_g = 0.0f64;
        let mut left_h = 0.0f64;
        let mut left_w = 0u64;
        let mut left_u = 0usize;
        let total_u = leaf.rows.len();
        for (b, &cut) in cuts.iter().enumerate() {
            left_g += hist_g[b];
            left_h += hist_h[b];
            left_w += hist_w[b];
            left_u += hist_u[b];
            let right_w = leaf.sum_w - left_w;
            let right_u = total_u - left_u;
            if left_w < min_w || right_w < min_w || left_u < min_distinct || right_u < min_distinct
            {
                continue;
            }
            let right_h = leaf.sum_h - left_h;
            if left_h <= 0.0 || right_h <= 0.0 {
                continue;
            }
            let right_g = leaf.sum_g - left_g;
            let gain = 0.5
                * ((left_g * left_g) / (left_h + lambda)
                    + (right_g * right_g) / (right_h + lambda)
                    - parent_score);
            if gain.is_finite() && gain > 1e-12 && best.is_none_or(|(_, _, _, bg)| gain > bg) {
                best = Some((f, b, cut, gain));
            }
        }
    }
    best
}

fn fit_one_tree(
    data: &BinnedDataset,
    grads: &[f64],
    hessians: &[f64],
    weights: &[u32],
    in_bag_rows: &[usize],
    cfg: &GbdtConfig,
) -> Option<RegressionTree> {
    let mut root_g = 0.0f64;
    let mut root_h = 0.0f64;
    let mut root_w = 0u64;
    for &r in in_bag_rows {
        let w = weights[r];
        let wf = f64::from(w);
        root_g += wf * grads[r];
        root_h += wf * hessians[r];
        root_w += u64::from(w);
    }
    if root_w == 0 || !root_h.is_finite() || root_h <= 0.0 {
        return None;
    }
    let lambda = cfg.l2_regularization;
    let leaf_val = |g: f64, h: f64| {
        let denom = h + lambda;
        if denom.is_finite() && denom > 0.0 && g.is_finite() {
            -cfg.learning_rate * g / denom
        } else {
            0.0
        }
    };

    let mut nodes = vec![TreeNode {
        feature: 0,
        left: 0,
        right: 0,
        value: leaf_val(root_g, root_h),
    }];
    let mut root_leaf = ActiveLeaf {
        node_idx: 0,
        depth: 0,
        rows: in_bag_rows.to_vec(),
        sum_g: root_g,
        sum_h: root_h,
        sum_w: root_w,
        best_split: None,
    };
    root_leaf.best_split = find_best_split(data, &root_leaf, grads, hessians, weights, cfg);
    let mut leaves = vec![root_leaf];

    let mut did_split = false;
    while leaves.len() < cfg.max_leaf_nodes && nodes.len() + 2 <= usize::from(u16::MAX) {
        let mut best_all: Option<BestSplit> = None;
        for (pos, leaf) in leaves.iter().enumerate() {
            if let Some((feature, bin, threshold, gain)) = leaf.best_split
                && best_all.as_ref().is_none_or(|b| gain > b.gain)
            {
                best_all = Some(BestSplit {
                    leaf_pos: pos,
                    feature,
                    bin,
                    threshold,
                    gain,
                });
            }
        }
        let Some(split) = best_all else {
            break;
        };
        did_split = true;
        let leaf = leaves.swap_remove(split.leaf_pos);
        let mut left_rows = Vec::new();
        let mut right_rows = Vec::new();
        let (mut lg, mut lh, mut lw) = (0.0f64, 0.0f64, 0u64);
        let (mut rg, mut rh, mut rw) = (0.0f64, 0.0f64, 0u64);
        for r in leaf.rows {
            let w = weights[r];
            let wf = f64::from(w);
            if usize::from(data.bins[r * data.dim + split.feature]) <= split.bin {
                lg += wf * grads[r];
                lh += wf * hessians[r];
                lw += u64::from(w);
                left_rows.push(r);
            } else {
                rg += wf * grads[r];
                rh += wf * hessians[r];
                rw += u64::from(w);
                right_rows.push(r);
            }
        }
        let left_idx = nodes.len();
        let right_idx = left_idx + 1;
        nodes[leaf.node_idx] = TreeNode {
            feature: split.feature as u16,
            left: left_idx as u16,
            right: right_idx as u16,
            value: split.threshold,
        };
        nodes.push(TreeNode {
            feature: 0,
            left: 0,
            right: 0,
            value: leaf_val(lg, lh),
        });
        nodes.push(TreeNode {
            feature: 0,
            left: 0,
            right: 0,
            value: leaf_val(rg, rh),
        });
        let mut left_leaf = ActiveLeaf {
            node_idx: left_idx,
            depth: leaf.depth + 1,
            rows: left_rows,
            sum_g: lg,
            sum_h: lh,
            sum_w: lw,
            best_split: None,
        };
        left_leaf.best_split = find_best_split(data, &left_leaf, grads, hessians, weights, cfg);
        let mut right_leaf = ActiveLeaf {
            node_idx: right_idx,
            depth: leaf.depth + 1,
            rows: right_rows,
            sum_g: rg,
            sum_h: rh,
            sum_w: rw,
            best_split: None,
        };
        right_leaf.best_split = find_best_split(data, &right_leaf, grads, hessians, weights, cfg);
        leaves.push(left_leaf);
        leaves.push(right_leaf);
    }

    if !did_split {
        return None;
    }
    Some(RegressionTree { nodes })
}

#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

struct ActiveRankGroup {
    rows: Vec<usize>,
    true_z: Vec<f64>,
    gains: Vec<f64>,
    discounts: Vec<f64>,
    w_ratios: Vec<f64>,
    idcg: f64,
}

#[derive(Default)]
struct RankScratch {
    pred_z: Vec<f64>,
    order: Vec<usize>,
    rank_of: Vec<usize>,
    grp_g: Vec<f64>,
    grp_h: Vec<f64>,
}

fn build_active_rank_groups(
    buckets: &[Vec<usize>],
    targets: &[f64],
    base_offsets: Option<&[f64]>,
    weights: &[u32],
) -> Vec<ActiveRankGroup> {
    let mut groups = Vec::new();
    for bucket in buckets {
        if bucket.len() < 2 {
            continue;
        }
        let mut pairs: Vec<(usize, f64)> = bucket
            .iter()
            .copied()
            .filter(|&r| weights[r] > 0)
            .map(|r| (r, base_offsets.map_or(0.0, |o| o[r]) + targets[r]))
            .collect();
        if pairs.len() < 2 {
            continue;
        }
        pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let z_min = pairs[0].1;
        let z_max = pairs[pairs.len() - 1].1;
        if z_max <= z_min {
            continue;
        }
        let m = pairs.len();
        let mut rows = Vec::with_capacity(m);
        let mut true_z = Vec::with_capacity(m);
        let mut gains = Vec::with_capacity(m);
        let mut discounts = Vec::with_capacity(m);
        let mut idcg = 0.0f64;
        let mut sum_w = 0.0f64;
        for (pos, &(r, z)) in pairs.iter().enumerate() {
            rows.push(r);
            true_z.push(z);
            let gain = (-(z - z_min)).exp();
            let discount = 1.0 / ((pos as f64) + 2.0).log2();
            gains.push(gain);
            discounts.push(discount);
            idcg += gain * discount;
            sum_w += f64::from(weights[r]);
        }
        let mean_w = sum_w / (m as f64);
        let w_ratios = rows
            .iter()
            .map(|&r| f64::from(weights[r]) / mean_w)
            .collect();
        groups.push(ActiveRankGroup {
            rows,
            true_z,
            gains,
            discounts,
            w_ratios,
            idcg: idcg.max(1.0),
        });
    }
    groups
}

impl RankScratch {
    /// Adds within-group pairwise LambdaMART gradients and diagonal Hessians on top of the L2
    /// anchor.
    ///
    /// Lower true log-runtime `z = offset + target` is faster (better). Weighted ranking gradients
    /// sum to zero inside every group (`sum_i w_i * g_rank[i] == 0`) so pairwise ranking reorders
    /// within groups without shifting absolute group calibration.
    fn accumulate_lambdamart(
        &mut self,
        active_groups: &[ActiveRankGroup],
        preds: &[f64],
        base_offsets: Option<&[f64]>,
        cfg: &GbdtConfig,
        grads: &mut [f64],
        hessians: &mut [f64],
    ) {
        let sigma = cfg.ranking_sigma;
        let ranking_weight = cfg.ranking_weight;
        for group in active_groups {
            let m = group.rows.len();
            self.pred_z.clear();
            self.order.clear();
            for (pos, &r) in group.rows.iter().enumerate() {
                self.pred_z
                    .push(base_offsets.map_or(0.0, |o| o[r]) + preds[r]);
                self.order.push(pos);
            }
            // Sort fastest-predicted first; break prediction ties pessimistically (slower true
            // runtime placed ahead of faster true runtime) so tied initial scores get immediate
            // gradient signal.
            let pred_z = &self.pred_z;
            let true_z = &group.true_z;
            self.order.sort_by(|&a, &b| {
                pred_z[a]
                    .total_cmp(&pred_z[b])
                    .then_with(|| true_z[b].total_cmp(&true_z[a]))
                    .then_with(|| a.cmp(&b))
            });
            self.rank_of.resize(m, 0);
            for (rank, &pos) in self.order.iter().enumerate() {
                self.rank_of[pos] = rank;
            }
            self.grp_g.clear();
            self.grp_g.resize(m, 0.0);
            self.grp_h.clear();
            self.grp_h.resize(m, 0.0);

            let mut raw_sum = 0.0f64;
            for a in 0..m {
                let z_a = group.true_z[a];
                let gain_a = group.gains[a];
                let disc_a = group.discounts[self.rank_of[a]];
                let p_a = self.pred_z[a];
                let wr_a = group.w_ratios[a];
                for b in (a + 1)..m {
                    if z_a >= group.true_z[b] {
                        continue;
                    }
                    let dg = gain_a - group.gains[b];
                    let dd = (disc_a - group.discounts[self.rank_of[b]]).abs();
                    let delta_ndcg = (dg * dd) / group.idcg;
                    if delta_ndcg <= 0.0 {
                        continue;
                    }
                    raw_sum += delta_ndcg;
                    let rho = sigmoid(sigma * (p_a - self.pred_z[b]));
                    let g_pair = delta_ndcg * sigma * rho;
                    let h_pair = delta_ndcg * sigma * sigma * rho * (1.0 - rho);
                    let wr_b = group.w_ratios[b];
                    self.grp_g[a] += wr_b * g_pair;
                    self.grp_g[b] -= wr_a * g_pair;
                    self.grp_h[a] += wr_b * h_pair;
                    self.grp_h[b] += wr_a * h_pair;
                }
            }
            if raw_sum > 0.0 {
                // Scale NDCG (O(1) per group) by group size `m` so `ranking_weight = 1.0` matches
                // the per-row L2 sum (O(m) per group), while capping average per-row pair weight
                // at `ranking_weight` on extreme-spread groups.
                let scale = (ranking_weight * (m as f64)) / 1.0f64.max(2.0 * raw_sum);
                for pos in 0..m {
                    let r = group.rows[pos];
                    grads[r] += scale * self.grp_g[pos];
                    hessians[r] += scale * self.grp_h[pos];
                }
            }
        }
    }
}

fn sorted_abs_quantile(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut abs_vals: Vec<f64> = vals.iter().map(|v| v.abs()).collect();
    abs_vals.sort_by(f64::total_cmp);
    let pos = ((abs_vals.len() - 1) as f64 * q).clamp(0.0, (abs_vals.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    abs_vals[lo] * (1.0 - frac) + abs_vals[hi] * frac
}

impl GbdtEnsemble {
    /// Whether at least one ensemble member contains a tree with an internal feature split.
    pub fn has_learned_splits(&self) -> bool {
        self.members.iter().any(GbdtMember::has_learned_split)
    }

    /// Validates an explicit/deserialized `GbdtEnsemble`.
    /// Validates ensemble hyperparameters and every member tree in place without cloning.
    pub fn validate(&self) -> Result<(), BoundsError> {
        if self.feature_dim == 0
            || self.feature_dim > usize::from(u16::MAX)
            || !self.oob_var.is_finite()
            || self.oob_var < 0.0
            || !self.min_target.is_finite()
            || !self.max_target.is_finite()
            || self.min_target > self.max_target
            || self.members.is_empty()
        {
            return Err(BoundsError::InvalidModel(
                "invalid GbdtEnsemble parameters".into(),
            ));
        }
        for member in &self.members {
            member.validate(self.feature_dim)?;
        }
        Ok(())
    }

    pub fn from_parts(
        feature_dim: usize,
        oob_var: f64,
        min_target: f64,
        max_target: f64,
        members: Vec<GbdtMember>,
    ) -> Result<Self, BoundsError> {
        let ensemble = Self {
            feature_dim,
            oob_var,
            min_target,
            max_target,
            members,
        };
        ensemble.validate()?;
        Ok(ensemble)
    }

    /// Fits a deterministic bootstrap ensemble of L2-regularized histogram regression trees with
    /// optional within-group pairwise LambdaMART ranking loss, group-intact bootstrap resampling
    /// (when at least 4 distinct buckets and a multi-row group exist), and split-conformal OOB
    /// spread calibration.
    pub fn fit_grouped(
        features: &[Vec<f64>],
        targets: &[f64],
        base_offsets: Option<&[f64]>,
        groups: Option<&[Option<usize>]>,
        cfg: &GbdtConfig,
    ) -> Result<Self, BoundsError> {
        cfg.validate()?;
        if features.is_empty() || features.len() != targets.len() {
            return Err(BoundsError::InvalidModel(
                "GBDT fit requires non-empty aligned features and targets".into(),
            ));
        }
        if let Some(offsets) = base_offsets
            && (offsets.len() != features.len() || offsets.iter().any(|v| !v.is_finite()))
        {
            return Err(BoundsError::InvalidModel(
                "GBDT base_offsets must be finite and aligned with features".into(),
            ));
        }
        if let Some(grps) = groups
            && grps.len() != features.len()
        {
            return Err(BoundsError::InvalidModel(
                "GBDT groups must be aligned with features".into(),
            ));
        }
        let dim = features[0].len();
        if dim == 0 || dim > usize::from(u16::MAX) {
            return Err(BoundsError::InvalidModel(
                "GBDT feature dimension must be in 1..=65535".into(),
            ));
        }
        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        for (idx, (row, &t)) in features.iter().zip(targets.iter()).enumerate() {
            if row.len() != dim || row.iter().any(|v| !v.is_finite()) || !t.is_finite() {
                return Err(BoundsError::InvalidModel(format!(
                    "GBDT row {idx} has mismatched feature length or non-finite value"
                )));
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
        }

        // Partition rows into deterministic first-appearance buckets (one bucket per distinct
        // `Some(g)` group; one singleton bucket per `None` row) so arbitrary numeric group IDs
        // cannot affect bootstrap draws or training.
        let mut buckets: Vec<Vec<usize>> = Vec::new();
        let mut has_multi_row_group = false;
        if let Some(grps) = groups {
            let mut group_to_bucket: BTreeMap<usize, usize> = BTreeMap::new();
            for (r, &g_opt) in grps.iter().enumerate() {
                match g_opt {
                    Some(g) => {
                        if let Some(&b_idx) = group_to_bucket.get(&g) {
                            buckets[b_idx].push(r);
                            has_multi_row_group = true;
                        } else {
                            let b_idx = buckets.len();
                            group_to_bucket.insert(g, b_idx);
                            buckets.push(vec![r]);
                        }
                    }
                    None => buckets.push(vec![r]),
                }
            }
        }
        let use_group_bootstrap = has_multi_row_group && buckets.len() >= 4;
        let use_ranking = has_multi_row_group && cfg.ranking_weight > 0.0;

        let data = BinnedDataset::build(features, cfg.max_bins);
        let n = data.n;
        let mut members = Vec::with_capacity(cfg.num_members);
        let mut oob_residuals = Vec::new();
        let mut in_sample_residuals = Vec::new();
        let mut rank_scratch = RankScratch::default();

        for m in 0..cfg.num_members {
            let mut rng = SplitMix64::new(
                cfg.seed ^ (m as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let mut weights = vec![0u32; n];
            if use_group_bootstrap {
                let k = buckets.len();
                for _ in 0..k {
                    let b_idx = (rng.next_u64() as usize) % k;
                    for &r in &buckets[b_idx] {
                        weights[r] += 1;
                    }
                }
            } else {
                for _ in 0..n {
                    let idx = (rng.next_u64() as usize) % n;
                    weights[idx] += 1;
                }
            }
            let in_bag: Vec<usize> = (0..n).filter(|&i| weights[i] > 0).collect();
            let mut sum_y = 0.0f64;
            let mut sum_w = 0.0f64;
            for &i in &in_bag {
                let w = f64::from(weights[i]);
                sum_y += w * targets[i];
                sum_w += w;
            }
            let base_score = if sum_w > 0.0 { sum_y / sum_w } else { 0.0 };
            let mut preds = vec![base_score; n];
            let mut grads = vec![0.0f64; n];
            let mut hessians = vec![1.0f64; n];
            let active_groups = if use_ranking {
                build_active_rank_groups(&buckets, targets, base_offsets, &weights)
            } else {
                Vec::new()
            };
            let mut trees = Vec::new();

            for _ in 0..cfg.max_trees {
                for &i in &in_bag {
                    grads[i] = preds[i] - targets[i];
                    hessians[i] = 1.0;
                }
                if !active_groups.is_empty() {
                    rank_scratch.accumulate_lambdamart(
                        &active_groups,
                        &preds,
                        base_offsets,
                        cfg,
                        &mut grads,
                        &mut hessians,
                    );
                }
                let Some(tree) = fit_one_tree(&data, &grads, &hessians, &weights, &in_bag, cfg)
                else {
                    break;
                };
                for i in 0..n {
                    preds[i] += tree.predict(&features[i]);
                }
                trees.push(tree);
            }

            for i in 0..n {
                let resid = targets[i] - preds[i];
                if weights[i] == 0 {
                    oob_residuals.push(resid);
                } else {
                    in_sample_residuals.push(resid);
                }
            }
            members.push(GbdtMember { base_score, trees });
        }

        let spread_source = if oob_residuals.len() >= 2 {
            &oob_residuals
        } else {
            &in_sample_residuals
        };
        let raw_var = if spread_source.is_empty() {
            0.0
        } else {
            let mse = spread_source.iter().map(|&r| r * r).sum::<f64>()
                / (spread_source.len() as f64);
            mse.max(0.0)
        };
        let raw_sigma = raw_var.sqrt();
        let conformal_scale = if raw_sigma > 0.0 {
            let q80 = sorted_abs_quantile(spread_source, 0.80) / (1.281_551_565_544_600_4 * raw_sigma);
            let q95 = sorted_abs_quantile(spread_source, 0.95) / (1.959_963_984_540_054 * raw_sigma);
            1.0f64.max(q80).max(q95)
        } else {
            1.0
        };
        let oob_var = (raw_sigma * conformal_scale).powi(2);

        Self::from_parts(dim, oob_var, min_t, max_t, members)
    }

    /// Fits a deterministic bootstrap ensemble of L2-regularized histogram regression trees with
    /// split-conformal OOB spread calibration.
    pub fn fit(
        features: &[Vec<f64>],
        targets: &[f64],
        cfg: &GbdtConfig,
    ) -> Result<Self, BoundsError> {
        Self::fit_grouped(features, targets, None, None, cfg)
    }

    /// Evaluates clipped ensemble mean and predictive log-variance `(mean, epistemic_var + oob_var)`.
    pub fn predict_mean_and_var(&self, features: &[f64]) -> Result<(f64, f64), BoundsError> {
        eval_ensemble_members(
            self.feature_dim,
            features,
            self.oob_var,
            self.min_target - 0.5,
            self.max_target + 0.5,
            self.members.len(),
            |m| self.members[m].predict(features),
        )
    }
}

/// Shared ensemble member aggregation: validates `features`, evaluates `n_members` clamped
/// member predictions with zero heap allocation for `<= 16` members, and returns
/// `(mean, epistemic_var + oob_var)`.
pub(crate) fn eval_ensemble_members(
    feature_dim: usize,
    features: &[f64],
    oob_var: f64,
    lo: f64,
    hi: f64,
    n_members: usize,
    mut eval: impl FnMut(usize) -> f64,
) -> Result<(f64, f64), BoundsError> {
    if features.len() != feature_dim || features.iter().any(|v| !v.is_finite()) {
        return Err(BoundsError::InvalidModel(format!(
            "expected {feature_dim} finite features, got {}",
            features.len()
        )));
    }
    let mut stack_preds = [0.0f64; 16];
    let mut heap_preds;
    let preds: &mut [f64] = if n_members <= stack_preds.len() {
        &mut stack_preds[..n_members]
    } else {
        heap_preds = vec![0.0f64; n_members];
        &mut heap_preds
    };
    for (i, slot) in preds.iter_mut().enumerate() {
        *slot = eval(i).clamp(lo, hi);
    }
    let (mean, epistemic_var) = crate::bounds::sample_mean_and_variance(preds);
    Ok((mean, (epistemic_var + oob_var).max(0.0)))
}

/// Contiguous arena mirror of a validated [`GbdtEnsemble`] eliminating per-tree `Vec<TreeNode>`
/// heap indirection while preserving bit-identical IEEE f64 evaluation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FlatGbdt {
    feature_dim: usize,
    oob_var: f64,
    lo: f64,
    hi: f64,
    nodes: Vec<TreeNode>,
    tree_offsets: Vec<usize>,
    members: Vec<(f64, usize, usize)>,
}

impl FlatGbdt {
    pub(crate) fn from_ensemble(ens: &GbdtEnsemble) -> Self {
        let total_trees: usize = ens.members.iter().map(|m| m.trees.len()).sum();
        let total_nodes: usize = ens
            .members
            .iter()
            .flat_map(|m| &m.trees)
            .map(|t| t.nodes.len())
            .sum();
        let mut nodes = Vec::with_capacity(total_nodes);
        let mut tree_offsets = Vec::with_capacity(total_trees + 1);
        let mut members = Vec::with_capacity(ens.members.len());
        tree_offsets.push(0);
        for m in &ens.members {
            let start_tree = tree_offsets.len() - 1;
            for t in &m.trees {
                nodes.extend_from_slice(&t.nodes);
                tree_offsets.push(nodes.len());
            }
            let end_tree = tree_offsets.len() - 1;
            members.push((m.base_score, start_tree, end_tree));
        }
        Self {
            feature_dim: ens.feature_dim,
            oob_var: ens.oob_var,
            lo: ens.min_target - 0.5,
            hi: ens.max_target + 0.5,
            nodes,
            tree_offsets,
            members,
        }
    }

    pub(crate) fn predict_mean_and_var(&self, features: &[f64]) -> Result<(f64, f64), BoundsError> {
        let mut feat = [0.0f64; 32];
        let use_stack_feat = self.feature_dim <= feat.len() && features.len() == self.feature_dim;
        if use_stack_feat {
            feat[..self.feature_dim].copy_from_slice(features);
        }
        let nodes = self.nodes.as_slice();
        let offsets = self.tree_offsets.as_slice();
        eval_ensemble_members(
            self.feature_dim,
            features,
            self.oob_var,
            self.lo,
            self.hi,
            self.members.len(),
            |m| {
                let (base, t_start, t_end) = self.members[m];
                let mut out = base;
                let mut t = t_start;
                if use_stack_feat {
                    let step = |root: usize, idx: usize, node: TreeNode| -> usize {
                        let next = root
                            + usize::from(
                                if feat[usize::from(node.feature) & 31] <= node.value {
                                    node.left
                                } else {
                                    node.right
                                },
                            );
                        if node.left != 0 { next } else { idx }
                    };
                    while t + 4 <= t_end {
                        let (r0, r1, r2, r3) =
                            (offsets[t], offsets[t + 1], offsets[t + 2], offsets[t + 3]);
                        let (mut i0, mut i1, mut i2, mut i3) = (r0, r1, r2, r3);
                        loop {
                            let (n0, n1, n2, n3) = (nodes[i0], nodes[i1], nodes[i2], nodes[i3]);
                            if (n0.left | n1.left | n2.left | n3.left) == 0 {
                                break;
                            }
                            i0 = step(r0, i0, n0);
                            i1 = step(r1, i1, n1);
                            i2 = step(r2, i2, n2);
                            i3 = step(r3, i3, n3);
                        }
                        out = (((out + nodes[i0].value) + nodes[i1].value) + nodes[i2].value)
                            + nodes[i3].value;
                        t += 4;
                    }
                    while t < t_end {
                        let root = offsets[t];
                        let mut idx = root;
                        while nodes[idx].left != 0 {
                            idx = step(root, idx, nodes[idx]);
                        }
                        out += nodes[idx].value;
                        t += 1;
                    }
                } else {
                    while t < t_end {
                        let root = offsets[t];
                        let mut idx = root;
                        while nodes[idx].left != 0 {
                            let node = nodes[idx];
                            idx = root
                                + usize::from(if features[usize::from(node.feature)] <= node.value {
                                    node.left
                                } else {
                                    node.right
                                });
                        }
                        out += nodes[idx].value;
                        t += 1;
                    }
                }
                out
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounds::SkuBounds;

    #[test]
    fn physical_features_charge_the_live_grid_and_longest_serial_dependency() {
        use crate::work::Chain;
        let mut launch = LaunchFeatureInput {
            programs: 4, resident: 1, warps: 8.0, live_regs: 80.0,
            shared_bytes_cta: 4096, wave_slots: None,
            work: Work { chains: vec![Chain { products: 512.0, columns: 512.0*128.0, ..Chain::default() }],
                flops: 1024.0, ..Work::default() },
        };
        let evaluate = |l: &LaunchFeatureInput| extract_residual_features(
            "b300", std::slice::from_ref(l), None, None).unwrap();
        let single = evaluate(&launch);
        launch.resident = 4;
        assert_eq!(evaluate(&launch), single);
        let spec = crate::catalog::target_by_sku("b300", "sm_103a").unwrap();
        let path = crate::work::chained(&launch.work, &spec);
        assert!(path > 0.0 && single.0 >= path);
        launch.work.chains.push(launch.work.chains[0]);
        assert_eq!(evaluate(&launch), single);
        launch.work.chains.clear();
        assert!(evaluate(&launch).0 < single.0);
    }

    #[test]
    fn feature_extractor_produces_23_finite_dimensionless_features_on_all_pinned_skus() {
        let base_launch = LaunchFeatureInput {
            work: Work {
                flops: 1.0e12,
                device_bytes: 3.2e8,
                l2_bytes: 6.4e8,
                shared_bytes: 1.6e9,
                exponentials: 1.0e7,
                operations: 5.0e8,
                integer_operations: 2.0e8,
                global_reductions: 4.0e6,
                ..Work::default()
            },
            programs: 512,
            resident: 2,
            warps: 8.0,
            live_regs: 128.0,
            shared_bytes_cta: 65_536,
            wave_slots: None,
        };
        for sku in ["a100-40", "a100-80", "h100", "h200", "gh200", "b200", "b300"] {
            let mut launch = base_launch.clone();
            if !sku.starts_with("a100") {
                launch.work.fp8_flops = 2.0e11;
            }
            let (lean_s, feats) =
                extract_residual_features(sku, std::slice::from_ref(&launch), Some(1.2e-4), None)
                    .unwrap_or_else(|e| panic!("SKU {sku} failed feature extraction: {e}"));
            assert!(lean_s > 0.0 && lean_s.is_finite(), "SKU {sku} lean_s={lean_s}");
            assert_eq!(feats.len(), RESIDUAL_FEATURE_COUNT);
            assert!(feats.iter().all(|v| v.is_finite()));
            // Aggregate unit shares stay in [0, 1] with the binding unit == 1.0.
            let unit_max = [
                feats[0],
                feats[1],
                feats[2],
                feats[3] + feats[4] + feats[5],
                feats[6],
                feats[7],
            ]
            .into_iter()
            .fold(0.0f64, f64::max);
            assert!((unit_max - 1.0).abs() < 1e-12, "SKU {sku} unit_max={unit_max}");
            assert_eq!(feats[21], 1.0); // rime_priced == 1.0
        }
        // Verify exact NV.Bounds L2 slice rates (matching nvgpu-lean resources, not l2Partitions).
        for (sku, expected_l2_bps) in [
            ("a100-80", 4_060_800_000_000.0f64),
            ("h100", 7_612_800_000_000.0f64),
            ("gh200", 9_135_360_000_000.0f64),
            ("b200", 21_081_600_000_000.0f64),
            ("b300", 21_081_600_000_000.0f64),
        ] {
            let b = SkuBounds::for_sku(sku).unwrap();
            let l2_bps = b.l2.unwrap().capacity.aggregate_per_cycle_f64() * (b.clock_mhz as f64) * 1e6;
            assert!(
                (l2_bps - expected_l2_bps).abs() <= 1.0,
                "SKU {sku} L2 rate {l2_bps} != {expected_l2_bps}"
            );
        }
    }

    #[test]
    fn feature_extractor_matches_canonical_work_counters_rates_refusals_and_per_launch_ratios() {
        let b300_facts = pinned_facts_for("b300").unwrap();
        let b200_facts = pinned_facts_for("b200").unwrap();
        let b300_sms = f64::from(b300_facts.sms.unwrap().get());
        let b300_clk = b300_facts.clock_mhz.unwrap() * 1e6;
        let b300_gap = b300_facts.launch_kernel_gap_ps.unwrap_or(0) as f64 * 1e-12;
        let b200_sms = f64::from(b200_facts.sms.unwrap().get());
        let b200_clk = b200_facts.clock_mhz.unwrap() * 1e6;
        let b200_gap = b200_facts.launch_kernel_gap_ps.unwrap_or(0) as f64 * 1e-12;
        let b300_arch = crate::catalog::architecture_for("sm_103a").unwrap();

        // 1. Pure TF32 product (flops == 0, tf32_flops > 0): exact TF32 tensor time & positive AI.
        let tf32_flops = 1.0e14;
        let pure_tf32 = LaunchFeatureInput {
            work: Work {
                tf32_flops,
                device_bytes: 1.0e6,
                ..Work::default()
            },
            programs: 148,
            resident: 1,
            warps: 8.0,
            live_regs: 64.0,
            shared_bytes_cta: 0,
            wave_slots: None,
        };
        let (tf32_s, tf32_f) = extract_residual_features("b300", &[pure_tf32], None, None).unwrap();
        let tf32_rate =
            (b300_arch.rates.tensor_rates["tf32"] as f64) * b300_sms * b300_clk;
        let expected_tf32_s = tf32_flops / tf32_rate + b300_gap;
        assert!((tf32_s - expected_tf32_s).abs() / expected_tf32_s < 1e-12);
        assert_eq!(tf32_f[3], 0.0); // share_tensor16
        assert!((tf32_f[5] - 1.0).abs() < 1e-12); // share_tf32
        assert!(tf32_f[8] > 0.0, "pure TF32 must have high arithmetic intensity, got {}", tf32_f[8]);

        // 2. Mixed BF16 + TF32 launch: separate additive counters (neither drops the other).
        let bf16_rate =
            (b300_arch.rates.tensor_rates["16bit"] as f64) * b300_sms * b300_clk;
        let mixed_bf16_tf32 = LaunchFeatureInput {
            work: Work {
                flops: bf16_rate * 1.0e-3,
                tf32_flops: tf32_rate * 1.0e-3,
                ..Work::default()
            },
            programs: 148,
            resident: 1,
            warps: 8.0,
            live_regs: 64.0,
            shared_bytes_cta: 0,
            wave_slots: None,
        };
        let (mixed_s, mixed_f) =
            extract_residual_features("b300", &[mixed_bf16_tf32], None, None).unwrap();
        let expected_mixed_s = 2.0e-3 + b300_gap;
        assert!((mixed_s - expected_mixed_s).abs() / expected_mixed_s < 1e-12);
        assert!((mixed_f[3] - 0.5).abs() < 1e-12);
        assert!((mixed_f[5] - 0.5).abs() < 1e-12);

        // 3. B300 NVFP4 and NVFP4_K96 match canonical architecture tensor rates.
        for (mode, is_k96) in [("nvfp4", false), ("nvfp4_k96", true)] {
            let amt = 1.0e15;
            let rate = (b300_arch.rates.tensor_rates[mode] as f64) * b300_sms * b300_clk;
            let work = if is_k96 {
                Work { nvfp4_k96_flops: amt, ..Work::default() }
            } else {
                Work { nvfp4_flops: amt, ..Work::default() }
            };
            let inp = LaunchFeatureInput {
                work,
                programs: 148,
                resident: 1,
                warps: 8.0,
                live_regs: 64.0,
                shared_bytes_cta: 0,
                wave_slots: None,
            };
            let (s, f) = extract_residual_features("b300", &[inp], None, None).unwrap();
            let exp_s = amt / rate + b300_gap;
            assert!((s - exp_s).abs() / exp_s < 1e-12, "{mode}: {s} != {exp_s}");
            assert!(
                (f[4] - 1.0).abs() < 1e-12,
                "{mode} share_tensor_narrow={}",
                f[4]
            );
            assert!(f[16] > 0.999, "{mode} narrow_tensor_share={}", f[16]);
        }

        // 4. Unsupported nonzero precision demand fails loudly rather than substituting zero.
        let fp8_work = LaunchFeatureInput {
            work: Work { fp8_flops: 1.0e12, ..Work::default() },
            programs: 108,
            resident: 1,
            warps: 4.0,
            live_regs: 32.0,
            shared_bytes_cta: 0,
            wave_slots: None,
        };
        assert!(extract_residual_features("a100-80", &[fp8_work], None, None).is_err());
        let fp4_work = LaunchFeatureInput {
            work: Work { nvfp4_flops: 1.0e12, ..Work::default() },
            programs: 132,
            resident: 1,
            warps: 4.0,
            live_regs: 32.0,
            shared_bytes_cta: 0,
            wave_slots: None,
        };
        assert!(extract_residual_features("h100", &[fp4_work], None, None).is_err());
        let k96_work = LaunchFeatureInput {
            work: Work { nvfp4_k96_flops: 1.0e12, ..Work::default() },
            programs: 148,
            resident: 1,
            warps: 4.0,
            live_regs: 32.0,
            shared_bytes_cta: 0,
            wave_slots: None,
        };
        assert!(extract_residual_features("b200", &[k96_work], None, None).is_err());

        // 5. B300 exponential rate uses MUFU.EX2 interval 4 (32/clk) vs B200 MUFU interval 8 (16/clk).
        let exp_amt = 1.0e12;
        let exp_launch = LaunchFeatureInput {
            work: Work { exponentials: exp_amt, ..Work::default() },
            programs: 148,
            resident: 1,
            warps: 4.0,
            live_regs: 32.0,
            shared_bytes_cta: 0,
            wave_slots: None,
        };
        let (b300_exp_s, _) =
            extract_residual_features("b300", std::slice::from_ref(&exp_launch), None, None).unwrap();
        let (b200_exp_s, _) =
            extract_residual_features("b200", std::slice::from_ref(&exp_launch), None, None).unwrap();
        let exp_b300 = exp_amt / (32.0 * b300_sms * b300_clk) + b300_gap;
        let exp_b200 = exp_amt / (16.0 * b200_sms * b200_clk) + b200_gap;
        assert!((b300_exp_s - exp_b300).abs() / exp_b300 < 1e-12);
        assert!((b200_exp_s - exp_b200).abs() / exp_b200 < 1e-12);

        // 6. Issue term uses full `Work::issued()` including conversions, IMAD, shuffles, control,
        //    and `-issue_excess`.
        let issue_work = Work {
            operations: 1.0e10,
            conversions: 2.0e10,
            integer_operations: 3.0e10,
            integer_multiply_adds: 4.0e10,
            shuffles: 5.0e10,
            control: 6.0e10,
            issue_excess: 1.0e10,
            ..Work::default()
        };
        assert_eq!(issue_work.scalars().issued(), 2.0e11);
        let issue_launch = LaunchFeatureInput {
            work: issue_work,
            programs: 148,
            resident: 1,
            warps: 4.0,
            live_regs: 32.0,
            shared_bytes_cta: 0,
            wave_slots: None,
        };
        let (issue_s, issue_f) =
            extract_residual_features("b300", &[issue_launch], None, None).unwrap();
        let issue_rate = (b300_facts.smsps.unwrap() as f64) * 32.0 * b300_sms * b300_clk;
        let exp_issue_s = 2.0e11 / issue_rate + b300_gap;
        assert!((issue_s - exp_issue_s).abs() / exp_issue_s < 1e-12);
        assert!((issue_f[7] - 1.0).abs() < 1e-12);

        // 7. Heterogeneous multi-launch occupancy & pressure compute ratios per launch before
        //    taking the aggregate max (never cross-multiplying maxima from different launches).
        let wide_low_res = LaunchFeatureInput {
            work: Work { device_bytes: 1.0e8, ..Work::default() },
            programs: 148,
            resident: 1,
            warps: 32.0,       // 1024 threads * 1 resident = 1024/2048 = 0.5 occupancy
            live_regs: 64.0,   // 64 * 1024 * 1 / 65536 = 1.0 reg pressure
            shared_bytes_cta: 100_000, // 100_000 * 1 / smem_per_sm
            wave_slots: None,
        };
        let narrow_high_res = LaunchFeatureInput {
            work: Work { device_bytes: 1.0e8, ..Work::default() },
            programs: 148 * 8,
            resident: 8,
            warps: 4.0,        // 128 threads * 8 resident = 1024/2048 = 0.5 occupancy
            live_regs: 32.0,   // 32 * 128 * 8 / 65536 = 0.5 reg pressure
            shared_bytes_cta: 8_000, // 8_000 * 8 = 64_000 / smem_per_sm
            wave_slots: None,
        };
        let (_, het_f) = extract_residual_features(
            "b300",
            &[wide_low_res, narrow_high_res],
            None,
            None,
        )
        .unwrap();
        let smem_per_sm = b300_facts.smem_per_sm.unwrap() as f64;
        assert!((het_f[12] - 0.5).abs() < 1e-12, "occupancy_threads={}", het_f[12]);
        assert!((het_f[13] - 1.0).abs() < 1e-12, "regs_pressure={}", het_f[13]);
        assert!((het_f[14] - (64.0 / 255.0)).abs() < 1e-12, "regs_per_thread={}", het_f[14]);
        assert!(
            (het_f[15] - (100_000.0 / smem_per_sm)).abs() < 1e-12,
            "smem_pressure={}",
            het_f[15]
        );
    }

    /// `fault` names a tree's first malformed node and why, and only a tree `predict` can walk
    /// passes: an empty tree, a NaN value, a leaf naming a right child, an internal node reading a
    /// feature past the width or naming a child at or before itself or past the end.
    #[test]
    fn a_tree_fault_names_its_first_malformed_node() {
        let node = |feature, left, right, value| TreeNode {
            feature,
            left,
            right,
            value,
        };
        let tree = |nodes: Vec<TreeNode>| RegressionTree { nodes };
        let walked = tree(vec![node(1, 1, 2, 0.5), node(0, 0, 0, -1.0), node(0, 0, 0, 2.0)]);
        assert_eq!(walked.fault(2), None);
        assert_eq!(walked.predict(&[9.0, 0.25]), -1.0);
        assert_eq!(walked.predict(&[9.0, 0.75]), 2.0);
        let leaf = |value| node(0, 0, 0, value);
        for (nodes, fault) in [
            (vec![], (0, TreeFault::Empty)),
            (vec![node(0, 1, 2, 0.5), leaf(f64::NAN), leaf(1.0)], (1, TreeFault::NonFinite)),
            (vec![node(0, 1, 2, 0.5), node(0, 0, 2, 1.0), leaf(1.0)], (1, TreeFault::LeafRight)),
            (vec![node(2, 1, 2, 0.5), leaf(1.0), leaf(1.0)], (0, TreeFault::Child)),
            (vec![node(0, 1, 2, 0.5), node(0, 1, 2, 0.5), leaf(1.0)], (1, TreeFault::Child)),
            (vec![node(0, 1, 3, 0.5), leaf(1.0), leaf(1.0)], (0, TreeFault::Child)),
        ] {
            let t = tree(nodes);
            assert_eq!(t.fault(2), Some(fault), "{t:?}");
            assert!(t.validate(2).is_err());
        }
    }

    #[test]
    fn gbdt_recovers_nonlinear_residual_is_deterministic_and_clips_extrapolation() {
        let mut features = Vec::new();
        let mut targets = Vec::new();
        for i in 0..80 {
            let x0 = (i as f64) / 79.0; // e.g. regs_pressure in [0, 1]
            let x1 = ((i * 7) % 13) as f64 / 12.0; // e.g. wave tail proxy
            let mut row = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
            row[0] = x0;
            row[1] = x1;
            row[13] = x0;
            row[10] = 1.0 + 0.5 * x1;
            // Nonlinear regime jump when regs_pressure > 0.6 plus mild wave-tail slope.
            let y = if x0 > 0.6 { 0.35 + 0.12 * x1 } else { -0.15 + 0.05 * x1 };
            features.push(row);
            targets.push(y);
        }
        let cfg = GbdtConfig {
            num_members: 12,
            max_trees: 80,
            min_samples_leaf: 4,
            ..GbdtConfig::default()
        };
        let ens1 = GbdtEnsemble::fit(&features, &targets, &cfg).unwrap();
        let ens2 = GbdtEnsemble::fit(&features, &targets, &cfg).unwrap();
        assert_eq!(ens1, ens2);

        let mut low = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
        low[0] = 0.2;
        low[13] = 0.2;
        let mut high = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
        high[0] = 0.9;
        high[1] = 0.8;
        high[13] = 0.9;
        high[10] = 1.4;
        let (low_mu, low_var) = ens1.predict_mean_and_var(&low).unwrap();
        let (high_mu, high_var) = ens1.predict_mean_and_var(&high).unwrap();
        assert!(high_mu > low_mu + 0.35, "expected regime separation: low={low_mu}, high={high_mu}");
        assert!(low_var >= 0.0 && high_var >= 0.0);

        // Extreme out-of-range covariate cannot blow up outside [min_target - 0.5, max_target + 0.5].
        let extreme = vec![1.0e6f64; RESIDUAL_FEATURE_COUNT];
        let (ext_mu, _) = ens1.predict_mean_and_var(&extreme).unwrap();
        assert!(ext_mu >= ens1.min_target - 0.5 && ext_mu <= ens1.max_target + 0.5);
    }

    #[test]
    fn has_split_and_learned_split_guards_distinguish_constant_and_split_ensembles() {
        let leaf_only = RegressionTree {
            nodes: vec![TreeNode {
                feature: 0,
                left: 0,
                right: 0,
                value: 0.25,
            }],
        };
        let split_tree = RegressionTree {
            nodes: vec![
                TreeNode { feature: 0, left: 1, right: 2, value: 0.5 },
                TreeNode { feature: 0, left: 0, right: 0, value: -0.2 },
                TreeNode { feature: 0, left: 0, right: 0, value: 0.3 },
            ],
        };
        assert!(!RegressionTree { nodes: vec![] }.has_split());
        assert!(!leaf_only.has_split());
        assert!(split_tree.has_split());

        let empty_member = GbdtMember { base_score: 0.1, trees: vec![] };
        let leaf_member = GbdtMember { base_score: 0.1, trees: vec![leaf_only] };
        let split_member = GbdtMember { base_score: 0.1, trees: vec![split_tree] };
        assert!(!empty_member.has_learned_split());
        assert!(!leaf_member.has_learned_split());
        assert!(split_member.has_learned_split());

        let const_ens = GbdtEnsemble::from_parts(2, 0.0, -1.0, 1.0, vec![empty_member, leaf_member]).unwrap();
        assert!(!const_ens.has_learned_splits());

        // With n = 8 rows and min_samples_leaf = 8, pair fast/slow targets INSIDE each group so
        // ranking_weight = 50.0 generates large ranking Hessians (>> 8.0), proving min_samples_leaf
        // is enforced on true sample counts (`sum_w`) rather than Hessians (`sum_h`).
        let mut features = Vec::new();
        let mut targets = Vec::new();
        let mut groups = Vec::new();
        for i in 0..8 {
            let is_high = i % 2 == 1;
            let mut row = vec![0.0f64; 4];
            row[0] = if is_high { 0.9 } else { 0.1 };
            features.push(row);
            targets.push(if is_high { 0.6 } else { -0.4 });
            groups.push(Some(i / 2));
        }
        let tight_cfg = GbdtConfig {
            min_samples_leaf: 8,
            ranking_weight: 50.0,
            ranking_sigma: 2.0,
            ..GbdtConfig::default()
        };
        // Verify ranking Hessians truly exceed min_samples_leaf on these mixed groups.
        let check_buckets = vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]];
        let check_w = [1u32; 8];
        let active_check = build_active_rank_groups(&check_buckets, &targets, None, &check_w);
        assert_eq!(active_check.len(), 4);
        let mut chk_g = [0.0f64; 8];
        let mut chk_h = [1.0f64; 8];
        let mut chk_scratch = RankScratch::default();
        chk_scratch.accumulate_lambdamart(
            &active_check,
            &[0.1; 8],
            None,
            &tight_cfg,
            &mut chk_g,
            &mut chk_h,
        );
        assert!(
            chk_h.iter().all(|&h| h > 8.0),
            "expected large ranking Hessians (>8.0) so sum_h would bypass min_samples_leaf=8, got {chk_h:?}"
        );
        let tight_ens =
            GbdtEnsemble::fit_grouped(&features, &targets, None, Some(&groups), &tight_cfg)
                .unwrap();
        assert!(
            !tight_ens.has_learned_splits(),
            "min_samples_leaf=8 on 8 rows must never learn splits even with large ranking Hessians"
        );

        // Explicit min_samples_leaf=1 vs 2 behavior on an 8-row outlier dataset (7 fast low-pressure
        // tiles + 1 spilling high-pressure outlier tile): min_samples_leaf=1 splits off the outlier,
        // while min_samples_leaf=2 requires >= 2 distinct rows per child and refuses the 1-row leaf.
        let mut outlier_f = Vec::new();
        let mut outlier_y = Vec::new();
        for i in 0..8 {
            let mut row = vec![0.0f64; 4];
            let is_outlier = i == 7;
            row[0] = if is_outlier { 0.95 } else { 0.15 };
            outlier_f.push(row);
            outlier_y.push(if is_outlier { 0.75 } else { -0.10 });
        }
        let cfg_leaf1 = GbdtConfig {
            min_samples_leaf: 1,
            num_members: 16,
            max_trees: 40,
            seed: 3,
            ..GbdtConfig::default()
        };
        let cfg_leaf2 = GbdtConfig {
            min_samples_leaf: 2,
            ..cfg_leaf1
        };
        let ens_leaf1 = GbdtEnsemble::fit(&outlier_f, &outlier_y, &cfg_leaf1).unwrap();
        let ens_leaf2 = GbdtEnsemble::fit(&outlier_f, &outlier_y, &cfg_leaf2).unwrap();
        assert!(
            ens_leaf1.has_learned_splits(),
            "min_samples_leaf=1 must honor single-row outlier split"
        );
        let (low_mu, _) = ens_leaf1.predict_mean_and_var(&[0.15, 0.0, 0.0, 0.0]).unwrap();
        let (out_mu, _) = ens_leaf1.predict_mean_and_var(&[0.95, 0.0, 0.0, 0.0]).unwrap();
        assert!(
            out_mu > 0.20 && low_mu < 0.0 && out_mu > low_mu + 0.25,
            "min_samples_leaf=1 must separate outlier ({out_mu}) from low-pressure ({low_mu})"
        );
        assert!(
            !ens_leaf2.has_learned_splits(),
            "min_samples_leaf=2 must not isolate a single distinct outlier row"
        );
        let (low_mu2, _) = ens_leaf2.predict_mean_and_var(&[0.15, 0.0, 0.0, 0.0]).unwrap();
        let (out_mu2, _) = ens_leaf2.predict_mean_and_var(&[0.95, 0.0, 0.0, 0.0]).unwrap();
        assert!(
            (out_mu2 - low_mu2).abs() < 1e-12,
            "min_samples_leaf=2 constant ensemble must not separate outlier ({out_mu2}) vs low ({low_mu2})"
        );
    }

    #[test]
    fn lambdamart_gradients_are_zero_sum_and_grouped_fit_improves_within_group_ranking() {
        // 1. Direct gradient invariants: weighted ranking gradients sum to zero even with unequal
        //    bootstrap weights, push faster candidate down (positive grad) and slower up, and
        //    break tied initial predictions pessimistically.
        let buckets = vec![vec![0, 1, 2]];
        let targets = [0.0, 0.25, 0.70];
        let offsets = [-10.0, -10.0, -10.0];
        let weights = [3u32, 1u32, 2u32];
        let active = build_active_rank_groups(&buckets, &targets, Some(&offsets), &weights);
        assert_eq!(active.len(), 1);
        let cfg = GbdtConfig {
            ranking_weight: 2.0,
            ranking_sigma: 2.0,
            ..GbdtConfig::default()
        };
        let mut grads = [0.0f64; 3];
        let mut hessians = [1.0f64; 3];
        let mut scratch = RankScratch::default();
        // All tied initial predictions: true fastest (0) must get positive grad, true slowest (2) negative.
        scratch.accumulate_lambdamart(
            &active,
            &[0.1, 0.1, 0.1],
            Some(&offsets),
            &cfg,
            &mut grads,
            &mut hessians,
        );
        let weighted_sum: f64 = (0..3).map(|i| f64::from(weights[i]) * grads[i]).sum();
        assert!(weighted_sum.abs() < 1e-12, "weighted_sum={weighted_sum}");
        assert!(grads[0] > 0.0, "fastest candidate must get positive grad, got {}", grads[0]);
        assert!(grads[2] < 0.0, "slowest candidate must get negative grad, got {}", grads[2]);
        assert!(hessians.iter().all(|&h| h.is_finite() && h >= 1.0));

        // 2. End-to-end grouped ranking with non-uniform base_offsets:
        //    Within every workload group, candidate 0 looks slightly slower in raw physics
        //    (offset = 0.08) but has low pressure (f0 = 0.1, true residual = -0.05 -> z = 0.03),
        //    while candidate 1 looks fastest in raw physics (offset = 0.0) but spills registers
        //    (f0 = 0.9, true residual = +0.25 -> z = 0.25). Candidates 2..5 are already clearly
        //    slower and correctly ordered by physics (offsets 1.2..3.6), yet carry large L2
        //    residuals driven by f1: under a tight tree budget, pure L2 spends splits on the slow
        //    tail (f1), while LambdaMART focuses on the misordered top pair (f0).
        let mut features = Vec::new();
        let mut targets_g = Vec::new();
        let mut offsets_g = Vec::new();
        let mut groups_g = Vec::new();
        let mut groups_reindexed = Vec::new();
        for g in 0..16usize {
            let group_shift = ((g % 4) as f64 - 1.5) * 0.2;
            let specs = [
                // (f0: top-pair pressure, f1: slow-tail L2 noise, offset, true_resid)
                (0.10, 0.0, 0.08 + group_shift, -0.05),
                (0.90, 0.0, 0.00 + group_shift, 0.25),
                (0.50, 0.1, 1.20 + group_shift, -0.45),
                (0.50, 0.9, 2.00 + group_shift, 0.55),
                (0.50, 0.2, 2.80 + group_shift, -0.40),
                (0.50, 0.8, 3.60 + group_shift, 0.50),
            ];
            for (f0, f1, off, resid) in specs {
                features.push(vec![f0, f1]);
                offsets_g.push(off);
                targets_g.push(resid);
                groups_g.push(Some(g));
                groups_reindexed.push(Some(g * 17 + 100));
            }
        }
        let l2_cfg = GbdtConfig {
            num_members: 8,
            max_trees: 3,
            learning_rate: 0.15,
            max_leaf_nodes: 2,
            max_depth: 1,
            min_samples_leaf: 4,
            ranking_weight: 0.0,
            seed: 42,
            ..GbdtConfig::default()
        };
        let rank_cfg = GbdtConfig {
            ranking_weight: 6.0,
            ranking_sigma: 3.0,
            ..l2_cfg
        };
        let ens_l2 = GbdtEnsemble::fit_grouped(
            &features,
            &targets_g,
            Some(&offsets_g),
            Some(&groups_g),
            &l2_cfg,
        )
        .unwrap();
        let ens_rank = GbdtEnsemble::fit_grouped(
            &features,
            &targets_g,
            Some(&offsets_g),
            Some(&groups_g),
            &rank_cfg,
        )
        .unwrap();
        let ens_rank_reindexed = GbdtEnsemble::fit_grouped(
            &features,
            &targets_g,
            Some(&offsets_g),
            Some(&groups_reindexed),
            &rank_cfg,
        )
        .unwrap();
        // Arbitrary numeric group labels must yield the exact same deterministic ensemble.
        assert_eq!(ens_rank, ens_rank_reindexed);
        assert!(ens_rank.has_learned_splits());

        // Evaluate unseen group ordering between true fastest (f0=0.10, off=0.08) and
        // physics-favored spilling candidate (f0=0.90, off=0.00).
        let (l2_fast, _) = ens_l2.predict_mean_and_var(&[0.10, 0.0]).unwrap();
        let (l2_spill, _) = ens_l2.predict_mean_and_var(&[0.90, 0.0]).unwrap();
        let (rk_fast, _) = ens_rank.predict_mean_and_var(&[0.10, 0.0]).unwrap();
        let (rk_spill, _) = ens_rank.predict_mean_and_var(&[0.90, 0.0]).unwrap();
        let l2_margin = (0.00 + l2_spill) - (0.08 + l2_fast);
        let rk_margin = (0.00 + rk_spill) - (0.08 + rk_fast);
        assert!(
            rk_margin > 0.0 && rk_margin > l2_margin,
            "LambdaMART must flip the spilling candidate behind true fastest: rk_margin={rk_margin}, l2_margin={l2_margin}"
        );

        // Validation guards on invalid ranking config and mismatched offsets/groups.
        let bad_weight = GbdtConfig {
            ranking_weight: -0.1,
            ..GbdtConfig::default()
        };
        assert!(GbdtEnsemble::fit(&features, &targets_g, &bad_weight).is_err());
        let bad_sigma = GbdtConfig {
            ranking_sigma: 0.0,
            ..GbdtConfig::default()
        };
        assert!(GbdtEnsemble::fit(&features, &targets_g, &bad_sigma).is_err());
        assert!(
            GbdtEnsemble::fit_grouped(&features, &targets_g, Some(&[0.0]), None, &l2_cfg).is_err()
        );
        assert!(
            GbdtEnsemble::fit_grouped(&features, &targets_g, None, Some(&[None]), &l2_cfg).is_err()
        );
    }
}
