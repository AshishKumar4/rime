//! One-time online silicon calibration profile and `nvgpu-lean` top-finalist timing oracle fusion
//! (`rime_facts::online_cal`).
//!
//! Architecture & invariants:
//! - Captures a GPU node's actual sustained operating point from a lightweight (~2 s) one-time
//!   microbenchmark probe (`SiliconProbeReading`: sustained SM clock, HBM streaming bandwidth,
//!   L2 bandwidth, BF16 tensor throughput, and kernel launch gap) relative to pinned `nvgpu-lean`
//!   hardware facts (`SkuBounds`).
//! - [`NodeSiliconProfile`] keeps all validated fields private behind one Rust owner that derives
//!   `spec_clock_mhz`, `clock_scale`, and `spec_launch_gap_seconds` from pinned catalog facts and
//!   validates SKU identity + scale consistency on both fresh probe creation and deserialization.
//! - [`NodeSiliconProfile::adjust_estimate`] cleanly separates scaled compute/memory work from
//!   unscaled per-launch kernel gap overhead (`work * mult + launch_count * measured_gap`) with no
//!   arbitrary floor.
//! - [`fuse_oracle_estimate`] and [`refine_finalists_with_oracle`] place EVERY finalist (both
//!   simulator-timed and untimed) onto ONE consistent clock basis before Bayesian fusion, keep an
//!   uninformative prior (`None`) distinct from an exact deterministic prior (`log_sigma == 0.0`),
//!   and re-rank candidates through [`crate::bounds::select_candidates`].

use std::collections::BTreeMap;

use crate::FactsError;
use crate::bounds::{
    BoundsError, CandidateSelection, ResidualEstimate, SkuBounds, select_candidates,
};
use crate::catalog::pinned_facts_for;
use crate::gbdt::RESIDUAL_FEATURE_COUNT;
use crate::nvgpu_lean::NvgpuLeanFacts;

/// Maximum physically plausible ratio between a measured node rate and the pinned SKU spec rate
/// (`[1/MAX_RATE_RATIO, MAX_RATE_RATIO]`). Values outside this range indicate a misidentified SKU
/// or corrupted probe and are refused loudly rather than silently clamped.
const MAX_RATE_RATIO: f64 = 4.0;

/// Maximum physically plausible measured kernel launch gap (10 ms).
const MAX_LAUNCH_GAP_SECONDS: f64 = 1.0e-2;

/// Tolerance for verifying serialized derived fields (`spec_clock_mhz`, `clock_scale`,
/// `spec_launch_gap_seconds`) against live catalog derivation on restore.
const RESTORE_DERIVED_REL_TOL: f64 = 1e-9;

/// Raw measurements returned by a one-time (~2 s) online silicon calibration probe on a GPU node.
#[derive(Debug, Clone, PartialEq)]
pub struct SiliconProbeReading {
    /// Canonical SKU id (`"b300"`, `"b200"`, `"h100"`, `"gh200"`, `"a100-80"`, ...).
    pub sku: String,
    /// Sustained SM boost clock under load (MHz).
    pub sm_clock_mhz: f64,
    /// Optional measured HBM streaming bandwidth (bytes/s).
    pub dram_bytes_per_s: Option<f64>,
    /// Optional measured L2 resident bandwidth (bytes/s).
    pub l2_bytes_per_s: Option<f64>,
    /// Optional measured dense 16-bit tensor throughput (FLOPs/s).
    pub tensor16_flops_per_s: Option<f64>,
    /// Optional measured empty-kernel launch gap (seconds).
    pub launch_gap_seconds: Option<f64>,
}

/// Optional derived fields carried alongside a serialized [`NodeSiliconProfile`] for inspection.
/// When supplied on restore, each field MUST agree with the value derived from pinned catalog facts.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SerializedDerivedFields {
    pub spec_clock_mhz: Option<f64>,
    pub clock_scale: Option<f64>,
    pub spec_launch_gap_seconds: Option<f64>,
}

/// Validated per-node operating-point efficiency profile derived from [`SiliconProbeReading`]
/// against pinned `nvgpu-lean` hardware facts.
///
/// All fields are private so dependent values (`spec_clock_mhz`, `clock_scale`,
/// `spec_launch_gap_seconds`) can never drift from `sku` and `measured_clock_mhz`.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeSiliconProfile {
    sku: String,
    spec_clock_mhz: f64,
    measured_clock_mhz: f64,
    clock_scale: f64,
    dram_scale: f64,
    l2_scale: f64,
    tensor_scale: f64,
    launch_gap_seconds: f64,
    spec_launch_gap_seconds: f64,
}

fn checked_ratio(measured: f64, reference: f64, label: &str) -> Result<f64, BoundsError> {
    if !measured.is_finite() || measured <= 0.0 {
        return Err(BoundsError::InvalidModel(format!(
            "silicon probe {label} must be strictly positive and finite, got {measured}"
        )));
    }
    if !reference.is_finite() || reference <= 0.0 {
        return Err(BoundsError::InvalidModel(format!(
            "pinned SKU missing positive {label} reference rate"
        )));
    }
    let ratio = measured / reference;
    checked_scale(ratio, label)
}

fn checked_scale(scale: f64, label: &str) -> Result<f64, BoundsError> {
    if !scale.is_finite() || !(1.0 / MAX_RATE_RATIO..=MAX_RATE_RATIO).contains(&scale) {
        return Err(BoundsError::InvalidModel(format!(
            "silicon probe {label} ratio {scale:.4} is outside plausible physical range [{:.3}, {:.1}]",
            1.0 / MAX_RATE_RATIO,
            MAX_RATE_RATIO
        )));
    }
    Ok(scale)
}

fn checked_launch_gap(gap: f64, label: &str) -> Result<f64, BoundsError> {
    if !gap.is_finite() || !(0.0..=MAX_LAUNCH_GAP_SECONDS).contains(&gap) {
        return Err(BoundsError::InvalidModel(format!(
            "silicon probe {label} must be in [0, {MAX_LAUNCH_GAP_SECONDS}], got {gap}"
        )));
    }
    Ok(gap)
}

fn check_derived_match(supplied: Option<f64>, derived: f64, label: &str) -> Result<(), BoundsError> {
    if let Some(val) = supplied {
        let tol = RESTORE_DERIVED_REL_TOL * derived.abs().max(1.0);
        if !val.is_finite() || (val - derived).abs() > tol {
            return Err(BoundsError::InvalidModel(format!(
                "serialized {label} ({val}) disagrees with catalog-derived value ({derived})"
            )));
        }
    }
    Ok(())
}

impl NodeSiliconProfile {
    /// Builds a validated [`NodeSiliconProfile`] from a probe reading and explicit pinned facts,
    /// verifying that `probe.sku` matches `facts.part`.
    pub fn from_probe_and_facts(
        probe: &SiliconProbeReading,
        facts: &NvgpuLeanFacts,
    ) -> Result<Self, BoundsError> {
        if !facts.part.eq_ignore_ascii_case(&probe.sku) {
            return Err(BoundsError::InvalidModel(format!(
                "silicon probe SKU {:?} does not match pinned facts SKU {:?}",
                probe.sku, facts.part
            )));
        }
        let bounds = SkuBounds::from_facts(facts)?;
        let spec_clock_mhz = bounds.clock_mhz as f64;
        let clock_hz = spec_clock_mhz * 1e6;
        let clock_scale = checked_ratio(probe.sm_clock_mhz, spec_clock_mhz, "sm_clock_mhz")?;

        let dram_spec = bounds
            .dram
            .as_ref()
            .map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
            .ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} missing DRAM spec rate", facts.part))
            })?;
        let dram_scale = match probe.dram_bytes_per_s {
            Some(v) => checked_ratio(v, dram_spec, "dram_bytes_per_s")?,
            None => 1.0,
        };

        let l2_scale = match probe.l2_bytes_per_s {
            Some(v) => {
                let l2_spec = bounds
                    .l2
                    .as_ref()
                    .map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
                    .ok_or_else(|| {
                        BoundsError::InvalidModel(format!(
                            "SKU {:?} missing L2 spec rate",
                            facts.part
                        ))
                    })?;
                checked_ratio(v, l2_spec, "l2_bytes_per_s")?
            }
            None => clock_scale,
        };

        let tensor_scale = match probe.tensor16_flops_per_s {
            Some(v) => {
                let t16_spec = bounds
                    .tensor_macs_16
                    .as_ref()
                    .map(|r| 2.0 * r.capacity.aggregate_per_cycle_f64() * clock_hz)
                    .ok_or_else(|| {
                        BoundsError::InvalidModel(format!(
                            "SKU {:?} missing 16-bit tensor spec rate",
                            facts.part
                        ))
                    })?;
                checked_ratio(v, t16_spec, "tensor16_flops_per_s")?
            }
            None => clock_scale,
        };

        let spec_launch_gap_seconds = facts
            .launch_kernel_gap_ps
            .map_or(0.0, |ps| (ps as f64) * 1e-12);
        let launch_gap_seconds = match probe.launch_gap_seconds {
            Some(g) => checked_launch_gap(g, "launch_gap_seconds")?,
            None => spec_launch_gap_seconds,
        };

        Ok(Self {
            sku: facts.part.clone(),
            spec_clock_mhz,
            measured_clock_mhz: probe.sm_clock_mhz,
            clock_scale,
            dram_scale,
            l2_scale,
            tensor_scale,
            launch_gap_seconds,
            spec_launch_gap_seconds,
        })
    }

    /// Builds the catalog-baseline [`NodeSiliconProfile`] for `sku` when no live silicon probe
    /// has been run (`measured_clock_mhz == spec_clock_mhz`, all resource scales `1.0`,
    /// `launch_gap_seconds == spec_launch_gap_seconds`).
    pub fn catalog(sku: &str) -> Result<Self, BoundsError> {
        let facts = pinned_facts_for(sku).ok_or_else(|| FactsError::UnknownTarget(sku.into()))?;
        let bounds = SkuBounds::from_facts(facts)?;
        let spec_clock_mhz = bounds.clock_mhz as f64;
        let spec_launch_gap_seconds = facts
            .launch_kernel_gap_ps
            .map_or(0.0, |ps| (ps as f64) * 1e-12);
        Ok(Self {
            sku: facts.part.clone(),
            spec_clock_mhz,
            measured_clock_mhz: spec_clock_mhz,
            clock_scale: 1.0,
            dram_scale: 1.0,
            l2_scale: 1.0,
            tensor_scale: 1.0,
            launch_gap_seconds: spec_launch_gap_seconds,
            spec_launch_gap_seconds,
        })
    }

    /// Resolves `probe.sku` against pinned `nvgpu-lean` facts and constructs the node profile.
    pub fn from_probe(probe: &SiliconProbeReading) -> Result<Self, BoundsError> {
        let facts = pinned_facts_for(&probe.sku)
            .ok_or_else(|| FactsError::UnknownTarget(probe.sku.clone()))?;
        Self::from_probe_and_facts(probe, facts)
    }

    /// Whether `sm_clock_mhz` is a physically valid sustained clock for `sku`'s pinned facts.
    pub fn is_valid_sm_clock(sku: &str, sm_clock_mhz: f64) -> bool {
        let Some(facts) = pinned_facts_for(sku) else {
            return false;
        };
        let Ok(bounds) = SkuBounds::from_facts(facts) else {
            return false;
        };
        checked_ratio(sm_clock_mhz, bounds.clock_mhz as f64, "sm_clock_mhz").is_ok()
    }

    /// Builds or updates a validated [`NodeSiliconProfile`] from optional probe fields without
    /// throwing on out-of-range clocks or throughput samples: each rejected field is returned in
    /// the second element (`field -> reason`) while valid sibling rates or `base` scales are
    /// retained. Raises [`BoundsError`] only when `sku` is unknown or lacks pinned facts.
    #[allow(clippy::too_many_arguments)]
    pub fn from_validated_probe(
        sku: &str,
        sm_clock_mhz: Option<f64>,
        base: Option<&Self>,
        dram_bytes_per_s: Option<f64>,
        l2_bytes_per_s: Option<f64>,
        tensor16_flops_per_s: Option<f64>,
        launch_gap_seconds: Option<f64>,
    ) -> Result<(Self, BTreeMap<String, String>), BoundsError> {
        let facts = pinned_facts_for(sku)
            .ok_or_else(|| FactsError::UnknownTarget(sku.into()))?;
        let bounds = SkuBounds::from_facts(facts)?;
        let spec_clock_mhz = bounds.clock_mhz as f64;
        let clock_hz = spec_clock_mhz * 1e6;
        let prior = base.filter(|p| p.sku.eq_ignore_ascii_case(&facts.part));
        let mut rejected = BTreeMap::new();

        let fallback_clock = prior.map_or(spec_clock_mhz, |p| p.measured_clock_mhz);
        let (valid_clock, clock_scale) = match sm_clock_mhz {
            Some(clk) => match checked_ratio(clk, spec_clock_mhz, "sm_clock_mhz") {
                Ok(scale) => (clk, scale),
                Err(err) => {
                    rejected.insert("sm_clock_mhz".to_string(), err.to_string());
                    (fallback_clock, fallback_clock / spec_clock_mhz)
                }
            },
            None => (fallback_clock, fallback_clock / spec_clock_mhz),
        };

        let reclock = |existing: &Self| -> Self {
            let ratio = clock_scale / existing.clock_scale;
            let project = |val: f64, label: &str| {
                let scaled = val * ratio;
                if checked_scale(scaled, label).is_ok() {
                    scaled
                } else {
                    clock_scale
                }
            };
            Self {
                sku: existing.sku.clone(),
                spec_clock_mhz: existing.spec_clock_mhz,
                measured_clock_mhz: valid_clock,
                clock_scale,
                dram_scale: existing.dram_scale,
                l2_scale: project(existing.l2_scale, "l2_scale"),
                tensor_scale: project(existing.tensor_scale, "tensor_scale"),
                launch_gap_seconds: existing.launch_gap_seconds,
                spec_launch_gap_seconds: existing.spec_launch_gap_seconds,
            }
        };

        let mut kept_dram: Option<f64> = None;
        if let Some(v) = dram_bytes_per_s {
            let dram_spec = bounds
                .dram
                .as_ref()
                .map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
                .ok_or_else(|| {
                    BoundsError::InvalidModel(format!("SKU {:?} missing DRAM spec rate", facts.part))
                })?;
            match checked_ratio(v, dram_spec, "dram_bytes_per_s") {
                Ok(scale) => {
                    kept_dram = Some(scale);
                }
                Err(err) => {
                    rejected.insert("dram_bytes_per_s".to_string(), err.to_string());
                }
            }
        }

        let mut kept_l2: Option<f64> = None;
        if let Some(v) = l2_bytes_per_s {
            let l2_spec = bounds
                .l2
                .as_ref()
                .map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
                .ok_or_else(|| {
                    BoundsError::InvalidModel(format!("SKU {:?} missing L2 spec rate", facts.part))
                })?;
            match checked_ratio(v, l2_spec, "l2_bytes_per_s") {
                Ok(scale) => {
                    kept_l2 = Some(scale);
                }
                Err(err) => {
                    rejected.insert("l2_bytes_per_s".to_string(), err.to_string());
                }
            }
        }

        let mut kept_tensor: Option<f64> = None;
        if let Some(v) = tensor16_flops_per_s {
            let t16_spec = bounds
                .tensor_macs_16
                .as_ref()
                .map(|r| 2.0 * r.capacity.aggregate_per_cycle_f64() * clock_hz)
                .ok_or_else(|| {
                    BoundsError::InvalidModel(format!(
                        "SKU {:?} missing 16-bit tensor spec rate",
                        facts.part
                    ))
                })?;
            match checked_ratio(v, t16_spec, "tensor16_flops_per_s") {
                Ok(scale) => {
                    kept_tensor = Some(scale);
                }
                Err(err) => {
                    rejected.insert("tensor16_flops_per_s".to_string(), err.to_string());
                }
            }
        }

        let mut kept_gap: Option<f64> = None;
        if let Some(g) = launch_gap_seconds {
            match checked_launch_gap(g, "launch_gap_seconds") {
                Ok(gap) => {
                    kept_gap = Some(gap);
                }
                Err(err) => {
                    rejected.insert("launch_gap_seconds".to_string(), err.to_string());
                }
            }
        }

        let mut profile = match prior {
            Some(existing) => reclock(existing),
            None => {
                let spec_launch_gap_seconds = facts
                    .launch_kernel_gap_ps
                    .map_or(0.0, |ps| (ps as f64) * 1e-12);
                Self {
                    sku: facts.part.clone(),
                    spec_clock_mhz,
                    measured_clock_mhz: valid_clock,
                    clock_scale,
                    dram_scale: 1.0,
                    l2_scale: clock_scale,
                    tensor_scale: clock_scale,
                    launch_gap_seconds: spec_launch_gap_seconds,
                    spec_launch_gap_seconds,
                }
            }
        };
        if let Some(scale) = kept_dram {
            profile.dram_scale = scale;
        }
        if let Some(scale) = kept_l2 {
            profile.l2_scale = scale;
        }
        if let Some(scale) = kept_tensor {
            profile.tensor_scale = scale;
        }
        if let Some(gap) = kept_gap {
            profile.launch_gap_seconds = gap;
        }
        Ok((profile, rejected))
    }

    /// Canonical restore entry point: resolves `sku` against pinned `nvgpu-lean` facts, derives
    /// `spec_clock_mhz`, `clock_scale`, and `spec_launch_gap_seconds` from the catalog, validates
    /// all scales and gap bounds, and rejects any supplied derived fields that disagree.
    pub fn from_serialized(
        sku: &str,
        measured_clock_mhz: f64,
        dram_scale: f64,
        l2_scale: f64,
        tensor_scale: f64,
        launch_gap_seconds: f64,
        derived: SerializedDerivedFields,
    ) -> Result<Self, BoundsError> {
        let facts = pinned_facts_for(sku).ok_or_else(|| FactsError::UnknownTarget(sku.into()))?;
        let bounds = SkuBounds::from_facts(facts)?;
        let spec_clock_mhz = bounds.clock_mhz as f64;
        let clock_scale = checked_ratio(measured_clock_mhz, spec_clock_mhz, "sm_clock_mhz")?;
        let dram_scale = checked_scale(dram_scale, "dram_scale")?;
        let l2_scale = checked_scale(l2_scale, "l2_scale")?;
        let tensor_scale = checked_scale(tensor_scale, "tensor_scale")?;
        let launch_gap_seconds = checked_launch_gap(launch_gap_seconds, "launch_gap_seconds")?;
        let spec_launch_gap_seconds = facts
            .launch_kernel_gap_ps
            .map_or(0.0, |ps| (ps as f64) * 1e-12);

        check_derived_match(derived.spec_clock_mhz, spec_clock_mhz, "spec_clock_mhz")?;
        check_derived_match(derived.clock_scale, clock_scale, "clock_scale")?;
        check_derived_match(
            derived.spec_launch_gap_seconds,
            spec_launch_gap_seconds,
            "spec_launch_gap_seconds",
        )?;

        Ok(Self {
            sku: facts.part.clone(),
            spec_clock_mhz,
            measured_clock_mhz,
            clock_scale,
            dram_scale,
            l2_scale,
            tensor_scale,
            launch_gap_seconds,
            spec_launch_gap_seconds,
        })
    }

    pub fn sku(&self) -> &str {
        &self.sku
    }
    pub fn spec_clock_mhz(&self) -> f64 {
        self.spec_clock_mhz
    }
    pub fn measured_clock_mhz(&self) -> f64 {
        self.measured_clock_mhz
    }
    pub fn clock_scale(&self) -> f64 {
        self.clock_scale
    }
    pub fn dram_scale(&self) -> f64 {
        self.dram_scale
    }
    pub fn l2_scale(&self) -> f64 {
        self.l2_scale
    }
    pub fn tensor_scale(&self) -> f64 {
        self.tensor_scale
    }
    pub fn launch_gap_seconds(&self) -> f64 {
        self.launch_gap_seconds
    }
    pub fn spec_launch_gap_seconds(&self) -> f64 {
        self.spec_launch_gap_seconds
    }

    /// Computes the multiplicative runtime scale factor (`> 0`) converting device work timed at
    /// `source_clock_mhz` (and catalog DRAM bandwidth) onto this node's live operating point:
    /// - DRAM-bound share scales strictly by `1 / dram_scale` (independent of SM frequency).
    /// - Clock-sensitive shares (`l2`, `tensor`, `shared`/`mufu`/`issue`) normalize from
    ///   `source_clock_mhz` to `spec_clock_mhz` via `source_clock_mhz / spec_clock_mhz` before
    ///   dividing by `l2_scale`, `tensor_scale`, or `clock_scale` (so simulated cycles at
    ///   `sim_clock_mhz == measured_clock_mhz` never double-scale).
    pub fn runtime_multiplier_from_clock(
        &self,
        features: Option<&[f64]>,
        source_clock_mhz: f64,
    ) -> Result<f64, BoundsError> {
        if !source_clock_mhz.is_finite() || source_clock_mhz <= 0.0 {
            return Err(BoundsError::InvalidModel(format!(
                "source_clock_mhz must be positive and finite, got {source_clock_mhz}"
            )));
        }
        let clk_ratio = source_clock_mhz / self.spec_clock_mhz;
        let Some(features) = features else {
            return Ok(clk_ratio / self.clock_scale);
        };
        if features.len() != RESIDUAL_FEATURE_COUNT || features.iter().any(|v| !v.is_finite()) {
            return Err(BoundsError::InvalidModel(format!(
                "expected {RESIDUAL_FEATURE_COUNT} finite residual features, got {}",
                features.len()
            )));
        }
        let dram_w = features[0].max(0.0);
        let l2_w = features[1].max(0.0);
        let tensor_w = (features[3] + features[4] + features[5]).max(0.0);
        let sm_w = (features[2] + features[6] + features[7]).max(0.0);
        let clk_w = l2_w + tensor_w + sm_w;
        if dram_w + clk_w <= 0.0 {
            return Ok(clk_ratio / self.clock_scale);
        }
        // Catalog features express time shares at `spec_clock_mhz`; at `source_clock_mhz` the
        // clock-sensitive shares took `clk_w / clk_ratio`, while at this node's operating point
        // the shares take `dram_w/dram_scale + l2_w/l2_scale + tensor_w/tensor_scale + sm_w/clock_scale`.
        let target_weighted = dram_w / self.dram_scale
            + l2_w / self.l2_scale
            + tensor_w / self.tensor_scale
            + sm_w / self.clock_scale;
        let source_weighted = dram_w + clk_w / clk_ratio;
        Ok(target_weighted / source_weighted)
    }

    /// Computes the multiplicative runtime scale factor (`> 0`) from the catalog clock basis
    /// (`spec_clock_mhz`) for a candidate's canonical 23-element residual feature vector.
    pub fn runtime_multiplier_for_features(&self, features: &[f64]) -> Result<f64, BoundsError> {
        self.runtime_multiplier_from_clock(Some(features), self.spec_clock_mhz)
    }

    /// Scales pure device execution work timed at `source_clock_mhz` (excluding host launch gaps)
    /// onto this node's live operating point and adds `launch_count` measured launch gaps. Shared
    /// identically by analytical/GBDT priors (`source_clock_mhz == spec_clock_mhz`) and
    /// `nvgpu-lean` simulator timings (`source_clock_mhz == sim_clock_mhz`).
    pub fn adjust_work_seconds(
        &self,
        work_seconds: f64,
        source_clock_mhz: f64,
        features: Option<&[f64]>,
        launch_count: u64,
    ) -> Result<f64, BoundsError> {
        if !work_seconds.is_finite() || work_seconds < 0.0 {
            return Err(BoundsError::InvalidModel(format!(
                "device work_seconds must be finite and non-negative, got {work_seconds}"
            )));
        }
        let mult = self.runtime_multiplier_from_clock(features, source_clock_mhz)?;
        let adjusted = work_seconds * mult + (launch_count as f64) * self.launch_gap_seconds;
        if !adjusted.is_finite() || adjusted <= 0.0 {
            return Err(BoundsError::InvalidModel(format!(
                "adjusted runtime is non-positive ({adjusted}) for work_seconds={work_seconds}, launch_count={launch_count}"
            )));
        }
        Ok(adjusted)
    }

    /// Shifts a catalog-basis [`ResidualEstimate`] (timed at `spec_clock_mhz` and including
    /// `launch_count` catalog launch gaps) to this node's probed silicon operating point through
    /// [`Self::adjust_work_seconds`].
    pub fn adjust_estimate(
        &self,
        estimate: &ResidualEstimate,
        features: Option<&[f64]>,
        launch_count: u64,
    ) -> Result<ResidualEstimate, BoundsError> {
        let base_median = estimate.log_mu.exp();
        let spec_gap_total = (launch_count as f64) * self.spec_launch_gap_seconds;
        let work_seconds = (base_median - spec_gap_total).max(0.0);
        let adjusted_median =
            self.adjust_work_seconds(work_seconds, self.spec_clock_mhz, features, launch_count)?;
        ResidualEstimate::from_lognormal(
            estimate.physics_seconds,
            adjusted_median.ln(),
            estimate.log_sigma,
        )
    }
}

/// One simulated timing measurement from the `nvgpu-lean` C++ timing engine (e.g. `accel/times.txt`
/// or an on-demand finalist simulation).
///
/// `cycles` counts pure device kernel execution cycles at `sim_clock_mhz` (excluding host-side
/// kernel launch gaps).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OracleTiming {
    /// Simulated pure device execution cycles at `sim_clock_mhz` (excluding host launch gaps).
    pub cycles: u64,
    /// SM clock (MHz) under which the simulator counted `cycles`.
    pub sim_clock_mhz: f64,
    /// Expected relative standard error (`log_sigma`, e.g. `0.05` for `<5%` MAPE).
    pub log_sigma: f64,
}

impl OracleTiming {
    /// Pure simulated device work seconds (`cycles / (sim_clock_mhz * 1e6)`, excluding host
    /// launch gaps) before live node operating-point adjustment.
    pub fn work_seconds(&self) -> Result<f64, BoundsError> {
        if self.cycles == 0
            || !self.sim_clock_mhz.is_finite()
            || self.sim_clock_mhz <= 0.0
            || !self.log_sigma.is_finite()
            || self.log_sigma <= 0.0
        {
            return Err(BoundsError::InvalidModel(
                "OracleTiming requires positive cycles, positive finite sim_clock_mhz, and positive finite log_sigma"
                    .into(),
            ));
        }
        Ok((self.cycles as f64) / (self.sim_clock_mhz * 1e6))
    }

    /// Converts simulated device execution cycles to wall-time seconds:
    /// - When `profile` is `Some(p)` (live probe OR [`NodeSiliconProfile::catalog`]), normalizes
    ///   clock-sensitive work from `self.sim_clock_mhz` onto `p`'s operating point (keeping DRAM
    ///   independent of SM clock) and adds `launch_count * p.launch_gap_seconds`.
    /// - When `profile` is `None`, operates strictly on the gap-free work-only basis and refuses
    ///   nonzero `launch_count` loudly (pass `NodeSiliconProfile::catalog(sku)` when catalog
    ///   launch gaps apply).
    pub fn seconds(
        &self,
        profile: Option<&NodeSiliconProfile>,
        features: Option<&[f64]>,
        launch_count: u64,
    ) -> Result<f64, BoundsError> {
        let work_s = self.work_seconds()?;
        match profile {
            Some(p) => p.adjust_work_seconds(work_s, self.sim_clock_mhz, features, launch_count),
            None => {
                if launch_count > 0 {
                    return Err(BoundsError::InvalidModel(
                        "nonzero launch_count with profile=None has no launch-gap basis; pass NodeSiliconProfile::catalog(sku) or launch_count=0 for work-only fusion".into(),
                    ));
                }
                Ok(work_s)
            }
        }
    }
}

/// Fuses an optional analytical/GBDT prior [`ResidualEstimate`] with an `nvgpu-lean`
/// [`OracleTiming`] observation on ONE consistent operating-point and launch-gap basis:
/// - With `profile = Some(p)` (live probe or [`NodeSiliconProfile::catalog`]), BOTH the prior
///   (from `spec_clock_mhz` + catalog gaps) and the oracle (from `sim_clock_mhz`, work-only) pass
///   through [`NodeSiliconProfile::adjust_work_seconds`] with the exact same `features` and
///   `launch_count`.
/// - With `profile = None`, both inputs are explicitly on the gap-free work-only basis
///   (`launch_count` MUST be `0`).
/// - `prior == None` denotes an uninformative prior (the adjusted oracle becomes the posterior).
/// - `prior == Some(p)` with `p.log_sigma == 0.0` denotes a deterministic exact prior (the
///   exact `sigma -> 0+` Bayesian limit, preserved untouched).
pub fn fuse_oracle_estimate(
    prior: Option<&ResidualEstimate>,
    oracle: &OracleTiming,
    profile: Option<&NodeSiliconProfile>,
    prior_features: Option<&[f64]>,
    launch_count: u64,
) -> Result<ResidualEstimate, BoundsError> {
    let oracle_s = oracle.seconds(profile, prior_features, launch_count)?;
    let oracle_log_mu = oracle_s.ln();
    let Some(raw_prior) = prior else {
        return ResidualEstimate::from_lognormal(oracle_s, oracle_log_mu, oracle.log_sigma);
    };
    let adj_prior = match profile {
        Some(p) => p.adjust_estimate(raw_prior, prior_features, launch_count)?,
        None => *raw_prior,
    };
    let prior_var = adj_prior.log_sigma * adj_prior.log_sigma;
    if prior_var <= 0.0 {
        // Exact deterministic prior (`prec_prior = +inf`): continuous limit as sigma -> 0+.
        return Ok(adj_prior);
    }
    let oracle_var = oracle.log_sigma * oracle.log_sigma;
    let prec_prior = 1.0 / prior_var;
    let prec_oracle = 1.0 / oracle_var;
    let post_var = 1.0 / (prec_prior + prec_oracle);
    let post_mu = (prec_prior * adj_prior.log_mu + prec_oracle * oracle_log_mu) * post_var;
    ResidualEstimate::from_lognormal(adj_prior.physics_seconds, post_mu, post_var.sqrt())
}

/// Refines a candidate set by placing EVERY finalist (timed, untimed, with or without a prior)
/// onto ONE consistent operating-point and launch-gap basis:
/// - With `profile = Some(p)` (live probe or [`NodeSiliconProfile::catalog`]), `launch_counts`
///   defaults to `1` launch per candidate (matching [`NodeSiliconProfile::adjust_estimate`]).
/// - With `profile = None`, operates strictly on the gap-free work-only basis (`launch_counts`
///   defaults to `0`, and explicit nonzero `launch_counts` are refused loudly).
#[allow(clippy::too_many_arguments)]
pub fn refine_finalists_with_oracle(
    priors: &[Option<ResidualEstimate>],
    oracle_timings: &[Option<OracleTiming>],
    profile: Option<&NodeSiliconProfile>,
    candidate_features: Option<&[Option<&[f64]>]>,
    launch_counts: Option<&[u64]>,
    min_prob_best: f64,
    num_draws: usize,
    seed: u64,
) -> Result<(Vec<ResidualEstimate>, CandidateSelection), BoundsError> {
    if priors.is_empty() || priors.len() != oracle_timings.len() {
        return Err(BoundsError::InvalidModel(
            "refine_finalists_with_oracle requires non-empty aligned priors and oracle_timings"
                .into(),
        ));
    }
    if let Some(feats) = candidate_features
        && feats.len() != priors.len()
    {
        return Err(BoundsError::InvalidModel(
            "candidate_features length must match priors length".into(),
        ));
    }
    if let Some(counts) = launch_counts
        && counts.len() != priors.len()
    {
        return Err(BoundsError::InvalidModel(
            "launch_counts length must match priors length".into(),
        ));
    }

    let default_launches: u64 = if profile.is_some() { 1 } else { 0 };
    let mut fused = Vec::with_capacity(priors.len());
    for i in 0..priors.len() {
        let feat = candidate_features.and_then(|fs| fs[i]);
        let launches = launch_counts.map_or(default_launches, |cs| cs[i]);
        if profile.is_none() && launches > 0 {
            return Err(BoundsError::InvalidModel(format!(
                "candidate {i} specifies launch_count={launches} with profile=None; pass NodeSiliconProfile::catalog(sku) or use launch_count=0 for work-only refinement"
            )));
        }
        match (&priors[i], &oracle_timings[i]) {
            (prior_opt, Some(oracle)) => {
                fused.push(fuse_oracle_estimate(
                    prior_opt.as_ref(),
                    oracle,
                    profile,
                    feat,
                    launches,
                )?);
            }
            (Some(prior), None) => {
                let adj = match profile {
                    Some(p) => p.adjust_estimate(prior, feat, launches)?,
                    None => *prior,
                };
                fused.push(adj);
            }
            (None, None) => {
                return Err(BoundsError::InvalidModel(format!(
                    "candidate {i} has neither a prior estimate nor an oracle timing"
                )));
            }
        }
    }
    let selection = select_candidates(&fused, min_prob_best, num_draws, seed)?;
    Ok((fused, selection))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gbdt::{LaunchFeatureInput, extract_residual_features};
    use crate::work::Work;

    #[test]
    fn online_silicon_probe_adjusts_work_separately_from_launch_gaps_and_validates_sku() {
        let b300_facts = pinned_facts_for("b300").unwrap();
        let h100_facts = pinned_facts_for("h100").unwrap();
        let b300 = SkuBounds::from_facts(b300_facts).unwrap();
        let spec_clk = b300.clock_mhz as f64;
        let spec_gap = (b300_facts.launch_kernel_gap_ps.unwrap() as f64) * 1e-12;
        assert!((spec_gap - 0.768e-6).abs() < 1e-12);

        // B300 probe against H100 facts MUST fail SKU identity validation.
        let probe80 = SiliconProbeReading {
            sku: "b300".into(),
            sm_clock_mhz: spec_clk * 0.80,
            dram_bytes_per_s: None,
            l2_bytes_per_s: None,
            tensor16_flops_per_s: None,
            launch_gap_seconds: Some(spec_gap),
        };
        assert!(NodeSiliconProfile::from_probe_and_facts(&probe80, h100_facts).is_err());

        // Single launch: 1.0 us compute + 0.768 us catalog gap = 1.768 us at 80% clock with
        // unchanged gap -> exact 1.0 * 1.25 + 0.768 = 2.018 us (NOT 1.768 * 1.25 = 2.210 us!).
        let profile80 = NodeSiliconProfile::from_probe(&probe80).unwrap();
        let est1 = ResidualEstimate::from_lognormal(1.768e-6, (1.768e-6f64).ln(), 0.1).unwrap();
        let adj1 = profile80.adjust_estimate(&est1, None, 1).unwrap();
        assert!(
            (adj1.log_mu.exp() - 2.018e-6).abs() < 1e-12,
            "expected 2.018 us, got {}",
            adj1.log_mu.exp()
        );

        // Multi-launch (3 launches): 1.0 us work + 3 * 0.768 us spec gap = 3.304 us; with measured
        // launch gap 2.0 us -> 1.0 * 1.25 + 3 * 2.0 = 7.25 us.
        let mut probe_big_gap = probe80.clone();
        probe_big_gap.launch_gap_seconds = Some(2.0e-6);
        let profile_gap = NodeSiliconProfile::from_probe(&probe_big_gap).unwrap();
        let est3 = ResidualEstimate::from_lognormal(3.304e-6, (3.304e-6f64).ln(), 0.1).unwrap();
        let adj3 = profile_gap.adjust_estimate(&est3, None, 3).unwrap();
        assert!(
            (adj3.log_mu.exp() - 7.25e-6).abs() < 1e-12,
            "expected 7.25 us, got {}",
            adj3.log_mu.exp()
        );

        // Bottleneck-weighted DRAM vs tensor scaling.
        let spec_dram = b300.dram.unwrap().capacity.aggregate_per_cycle_f64() * spec_clk * 1e6;
        let spec_t16 =
            2.0 * b300.tensor_macs_16.unwrap().capacity.aggregate_per_cycle_f64() * spec_clk * 1e6;
        let probe = SiliconProbeReading {
            sku: "b300".into(),
            sm_clock_mhz: spec_clk * 0.90,
            dram_bytes_per_s: Some(spec_dram * 0.80),
            l2_bytes_per_s: None,
            tensor16_flops_per_s: Some(spec_t16 * 0.95),
            launch_gap_seconds: Some(3.0e-6),
        };
        let profile = NodeSiliconProfile::from_probe(&probe).unwrap();
        let dram_launch = LaunchFeatureInput {
            work: Work { device_bytes: 1.0e9, ..Work::default() },
            programs: 148, resident: 1, warps: 8.0, live_regs: 64.0, shared_bytes_cta: 0, wave_slots: None,
        };
        let tensor_launch = LaunchFeatureInput {
            work: Work { flops: 1.0e14, ..Work::default() },
            programs: 148, resident: 1, warps: 8.0, live_regs: 64.0, shared_bytes_cta: 0, wave_slots: None,
        };
        let (_, dram_f) = extract_residual_features("b300", &[dram_launch], None, None).unwrap();
        let (_, tensor_f) = extract_residual_features("b300", &[tensor_launch], None, None).unwrap();
        assert!((profile.runtime_multiplier_for_features(&dram_f).unwrap() - 1.25).abs() < 1e-9);
        assert!(
            (profile.runtime_multiplier_for_features(&tensor_f).unwrap() - (1.0 / 0.95)).abs() < 1e-9
        );

        // Restore validation refuses tampered clock_scale, unknown SKU, and tampered spec gap.
        assert!(
            NodeSiliconProfile::from_serialized(
                "b300",
                spec_clk * 0.5,
                1.0,
                0.5,
                0.5,
                spec_gap,
                SerializedDerivedFields {
                    spec_clock_mhz: Some(spec_clk),
                    clock_scale: Some(1.0), // inconsistent with 0.5x clock!
                    spec_launch_gap_seconds: Some(spec_gap),
                },
            )
            .is_err()
        );
        assert!(
            NodeSiliconProfile::from_serialized(
                "unknown_gpu",
                1000.0,
                1.0,
                1.0,
                1.0,
                0.0,
                SerializedDerivedFields::default(),
            )
            .is_err()
        );
        assert!(
            NodeSiliconProfile::from_serialized(
                "b300",
                spec_clk,
                1.0,
                1.0,
                1.0,
                spec_gap,
                SerializedDerivedFields {
                    spec_clock_mhz: Some(spec_clk),
                    clock_scale: Some(1.0),
                    spec_launch_gap_seconds: Some(99e-6), // disagrees with catalog 0.768 us!
                },
            )
            .is_err()
        );
    }

    #[test]
    fn oracle_fusion_shares_clock_basis_preserves_exact_prior_and_matches_closed_form_posterior() {
        let b300 = SkuBounds::for_sku("b300").unwrap();
        let spec_clk = b300.clock_mhz as f64;
        // 50% clock profile (e.g. 1016 MHz on 2032 MHz B300).
        let half_prof = NodeSiliconProfile::from_probe(&SiliconProbeReading {
            sku: "b300".into(),
            sm_clock_mhz: spec_clk * 0.5,
            dram_bytes_per_s: None,
            l2_bytes_per_s: None,
            tensor16_flops_per_s: None,
            launch_gap_seconds: None,
        })
        .unwrap();

        // 1. Half-clock B300 (clock_scale=0.5, dram_scale=1.0) with pure-compute (features=None)
        //    and explicit launch_counts=[0, 0]: BOTH timed and untimed 100 us candidates move to 200 us!
        let p = ResidualEstimate::from_lognormal(100e-6, (100e-6f64).ln(), 0.1).unwrap();
        let cycles_100us = (100e-6 * spec_clk * 1e6).round() as u64;
        let oracle_match = OracleTiming {
            cycles: cycles_100us,
            sim_clock_mhz: spec_clk,
            log_sigma: 0.1,
        };
        let (fused_compute, _) = refine_finalists_with_oracle(
            &[Some(p), Some(p)],
            &[Some(oracle_match), None],
            Some(&half_prof),
            None,
            Some(&[0, 0]),
            0.05,
            256,
            1,
        )
        .unwrap();
        assert!((fused_compute[0].log_mu.exp() - 200e-6).abs() < 1e-9);
        assert!((fused_compute[1].log_mu.exp() - 200e-6).abs() < 1e-9);

        // 1b. Simulator already ran at the half clock (sim_clock_mhz == measured_clock_mhz ==
        //     0.5 * spec_clk): 203_200 compute cycles @ 1016 MHz ALREADY equals 200 us, so
        //     normalizing from sim_clock_mhz to live clock keeps BOTH timed and untimed at 200 us
        //     (NEVER double-scaling to 400 us / 282.84 us!).
        let oracle_sim_half = OracleTiming {
            cycles: cycles_100us,
            sim_clock_mhz: spec_clk * 0.5,
            log_sigma: 0.1,
        };
        let (fused_sim_half, _) = refine_finalists_with_oracle(
            &[Some(p), Some(p)],
            &[Some(oracle_sim_half), None],
            Some(&half_prof),
            None,
            Some(&[0, 0]),
            0.05,
            256,
            1,
        )
        .unwrap();
        assert!(
            (fused_sim_half[0].log_mu.exp() - 200e-6).abs() < 1e-9,
            "sim_clock == measured_clock must not double-scale, got {}",
            fused_sim_half[0].log_mu.exp()
        );
        assert!((fused_sim_half[1].log_mu.exp() - 200e-6).abs() < 1e-9);

        // 2. All-DRAM feature vector (features[0]=1, dram_scale=1.0) on the SAME half-clock B300
        //    profile with launch_counts=[0, 0]: BOTH timed and untimed stay at exact 100 us (NOT
        //    141.42 us from dividing DRAM cycles by 0.5x SM clock!).
        let mut dram_only = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
        dram_only[0] = 1.0;
        let feat_slice = [Some(dram_only.as_slice()), Some(dram_only.as_slice())];
        let (fused_dram, _) = refine_finalists_with_oracle(
            &[Some(p), Some(p)],
            &[Some(oracle_match), None],
            Some(&half_prof),
            Some(&feat_slice),
            Some(&[0, 0]),
            0.05,
            256,
            1,
        )
        .unwrap();
        assert!(
            (fused_dram[0].log_mu.exp() - 100e-6).abs() < 1e-9,
            "timed DRAM candidate must stay 100 us, got {}",
            fused_dram[0].log_mu.exp()
        );
        assert!(
            (fused_dram[1].log_mu.exp() - 100e-6).abs() < 1e-9,
            "untimed DRAM candidate must stay 100 us, got {}",
            fused_dram[1].log_mu.exp()
        );

        // 2b. Mixed-resource round-trip (50 us DRAM + 50 us tensor at 2032 MHz => features[0]=1,
        //     features[3]=1; at 1016 MHz this workload is 50+100=150 us = 152_400 cycles).
        //     Converting back to `catalog("b300")` with 2 launches MUST match exact 100 us +
        //     2 * spec_gap across prior-only, equal-sigma fused, and oracle-only (and going
        //     catalog -> half_prof -> catalog round-trips with product 1.5 * (2/3) = 1.0!).
        let b300_facts_mix = pinned_facts_for("b300").unwrap();
        let spec_gap_mix = (b300_facts_mix.launch_kernel_gap_ps.unwrap() as f64) * 1e-12;
        let mut mixed_f = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
        mixed_f[0] = 1.0;
        mixed_f[3] = 1.0;
        let cat_b300 = NodeSiliconProfile::catalog("b300").unwrap();
        let fwd_mult = half_prof.runtime_multiplier_from_clock(Some(&mixed_f), spec_clk).unwrap();
        let back_mult = cat_b300
            .runtime_multiplier_from_clock(Some(&mixed_f), spec_clk * 0.5)
            .unwrap();
        assert!((fwd_mult - 1.5).abs() < 1e-12);
        assert!((back_mult - (2.0 / 3.0)).abs() < 1e-12);
        assert!((fwd_mult * back_mult - 1.0).abs() < 1e-12);

        let mixed_cat_total = 100e-6 + 2.0 * spec_gap_mix;
        let mixed_prior = ResidualEstimate::from_lognormal(
            mixed_cat_total,
            mixed_cat_total.ln(),
            0.1,
        )
        .unwrap();
        let mixed_oracle_half = OracleTiming {
            cycles: (150e-6 * (spec_clk * 0.5) * 1e6).round() as u64,
            sim_clock_mhz: spec_clk * 0.5,
            log_sigma: 0.1,
        };
        let mix_feats = [
            Some(mixed_f.as_slice()),
            Some(mixed_f.as_slice()),
            Some(mixed_f.as_slice()),
        ];
        let (fused_mix, _) = refine_finalists_with_oracle(
            &[Some(mixed_prior), Some(mixed_prior), None],
            &[None, Some(mixed_oracle_half), Some(mixed_oracle_half)],
            Some(&cat_b300),
            Some(&mix_feats),
            Some(&[2, 2, 2]),
            0.05,
            256,
            3,
        )
        .unwrap();
        for (idx, est) in fused_mix.iter().enumerate() {
            assert!(
                (est.log_mu.exp() - mixed_cat_total).abs() < 1e-9,
                "mixed candidate {idx} expected exact {mixed_cat_total} s, got {}",
                est.log_mu.exp()
            );
        }

        // 3. Launch-gap consistency WITH and WITHOUT a live probe (default 1 launch):
        //    (a) Catalog-baseline B300 (no live probe): 1.768 us catalog prior + matching 2032
        //        cycles @ 2032 MHz (= 1.0 us work) give exact 1.768 us across prior-only,
        //        equal-sigma fused, and oracle-only!
        //    (b) Live 80%-clock B300 with measured 2.0 us launch gap: all three give exact 3.25 us!
        //    (c) profile=None is strictly work-only and refuses explicit nonzero launch_counts!
        let b300_facts = pinned_facts_for("b300").unwrap();
        let spec_gap = (b300_facts.launch_kernel_gap_ps.unwrap() as f64) * 1e-12;
        let catalog_prof = NodeSiliconProfile::catalog("b300").unwrap();
        let catalog_1us_plus_gap = 1.0e-6 + spec_gap;
        let prior_1us = ResidualEstimate::from_lognormal(
            catalog_1us_plus_gap,
            catalog_1us_plus_gap.ln(),
            0.1,
        )
        .unwrap();
        let oracle_1us = OracleTiming {
            cycles: (1.0e-6 * spec_clk * 1e6).round() as u64,
            sim_clock_mhz: spec_clk,
            log_sigma: 0.1,
        };
        let (fused_cat, _) = refine_finalists_with_oracle(
            &[Some(prior_1us), Some(prior_1us), None],
            &[None, Some(oracle_1us), Some(oracle_1us)],
            Some(&catalog_prof),
            None,
            None,
            0.05,
            256,
            2,
        )
        .unwrap();
        for (idx, est) in fused_cat.iter().enumerate() {
            assert!(
                (est.log_mu.exp() - catalog_1us_plus_gap).abs() < 1e-12,
                "catalog candidate {idx} expected exact {catalog_1us_plus_gap} s, got {}",
                est.log_mu.exp()
            );
        }

        let prof_80_2us = NodeSiliconProfile::from_probe(&SiliconProbeReading {
            sku: "b300".into(),
            sm_clock_mhz: spec_clk * 0.80,
            dram_bytes_per_s: None,
            l2_bytes_per_s: None,
            tensor16_flops_per_s: None,
            launch_gap_seconds: Some(2.0e-6),
        })
        .unwrap();
        let (fused_gap, _) = refine_finalists_with_oracle(
            &[Some(prior_1us), Some(prior_1us), None],
            &[None, Some(oracle_1us), Some(oracle_1us)],
            Some(&prof_80_2us),
            None,
            None, // defaults to 1 launch per candidate, matching adjust_estimate!
            0.05,
            256,
            2,
        )
        .unwrap();
        for (idx, est) in fused_gap.iter().enumerate() {
            assert!(
                (est.log_mu.exp() - 3.25e-6).abs() < 1e-12,
                "live candidate {idx} expected exact 3.25 us (1.0*1.25 + 2.0), got {}",
                est.log_mu.exp()
            );
        }

        // Explicit nonzero launch_counts with profile=None MUST fail loudly (use catalog(sku)).
        assert!(
            refine_finalists_with_oracle(
                &[Some(prior_1us)],
                &[Some(oracle_1us)],
                None,
                None,
                Some(&[1]),
                0.05,
                64,
                0,
            )
            .is_err()
        );

        // Exact analytical posterior mean & variance check!
        let prior = ResidualEstimate::from_lognormal(100e-6, (100e-6f64).ln(), 0.35).unwrap();
        let oracle = OracleTiming {
            cycles: 280_000, // 140 us @ 2000 MHz
            sim_clock_mhz: 2000.0,
            log_sigma: 0.05,
        };
        let post = fuse_oracle_estimate(Some(&prior), &oracle, None, None, 0).unwrap();
        let prec_p = 1.0 / (0.35f64 * 0.35);
        let prec_o = 1.0 / (0.05f64 * 0.05);
        let expected_var = 1.0 / (prec_p + prec_o);
        let expected_mu = (prec_p * (100e-6f64).ln() + prec_o * (140e-6f64).ln()) * expected_var;
        assert!((post.log_mu - expected_mu).abs() < 1e-12);
        assert!((post.log_sigma - expected_var.sqrt()).abs() < 1e-12);

        // Deterministic exact prior (log_sigma == 0.0) is PRESERVED (limit of sigma -> 0+);
        // uninformative prior (None) adopts the oracle directly!
        let exact_prior = ResidualEstimate::from_lognormal(100e-6, (100e-6f64).ln(), 0.0).unwrap();
        let post_exact = fuse_oracle_estimate(Some(&exact_prior), &oracle, None, None, 0).unwrap();
        assert_eq!(post_exact.log_mu, exact_prior.log_mu);
        assert_eq!(post_exact.log_sigma, 0.0);

        let post_uninf = fuse_oracle_estimate(None, &oracle, None, None, 0).unwrap();
        assert!((post_uninf.log_mu.exp() - 140e-6).abs() < 1e-12);
        assert_eq!(post_uninf.log_sigma, 0.05);

        // Full re-ranking flips misranked candidates cleanly.
        let p0 = ResidualEstimate::from_lognormal(100e-6, (100e-6f64).ln(), 0.35).unwrap();
        let p1 = ResidualEstimate::from_lognormal(110e-6, (110e-6f64).ln(), 0.35).unwrap();
        let o1 = OracleTiming { cycles: 184_000, sim_clock_mhz: 2000.0, log_sigma: 0.05 };
        let (fused, sel) = refine_finalists_with_oracle(
            &[Some(p0), Some(p1), None],
            &[Some(oracle), Some(o1), Some(OracleTiming { cycles: 500_000, sim_clock_mhz: 2000.0, log_sigma: 0.05 })],
            None,
            None,
            None,
            0.05,
            512,
            7,
        )
        .unwrap();
        assert_eq!(sel.best_regret_index, 1);
        assert!(fused[1].mu_seconds < fused[0].mu_seconds);
    }

    #[test]
    fn validated_probe_reports_rejected_fields_without_dropping_valid_siblings() {
        let facts = pinned_facts_for("b300").unwrap();
        let bounds = SkuBounds::from_facts(facts).unwrap();
        let hz = (bounds.clock_mhz as f64) * 1e6;
        let dram_spec = bounds.dram.as_ref().unwrap().capacity.aggregate_per_cycle_f64() * hz;
        let l2_spec = bounds.l2.as_ref().unwrap().capacity.aggregate_per_cycle_f64() * hz;
        let t16_spec = 2.0 * bounds.tensor_macs_16.as_ref().unwrap().capacity.aggregate_per_cycle_f64() * hz;

        assert!(NodeSiliconProfile::is_valid_sm_clock("b300", bounds.clock_mhz as f64));
        assert!(!NodeSiliconProfile::is_valid_sm_clock("b300", 1.0));
        assert!(!NodeSiliconProfile::is_valid_sm_clock("unknown-gpu", 1000.0));

        // Out-of-range DRAM is reported in `rejected` while valid L2 and tensor rates are kept.
        let (prof, rejected) = NodeSiliconProfile::from_validated_probe(
            "b300",
            None,
            None,
            Some(dram_spec / 1000.0),
            Some(0.9 * l2_spec),
            Some(0.8 * t16_spec),
            None,
        )
        .unwrap();
        assert!(rejected.contains_key("dram_bytes_per_s"));
        assert_eq!(rejected.len(), 1);
        assert!((prof.dram_scale() - 1.0).abs() < 1e-12);
        assert!((prof.l2_scale() - 0.9).abs() < 1e-9);
        assert!((prof.tensor_scale() - 0.8).abs() < 1e-9);

        // Invalid clock falls back to `base`'s clock and preserves `base` scales via reclock.
        let (reclocked, rej2) = NodeSiliconProfile::from_validated_probe(
            "b300",
            Some(1.0),
            Some(&prof),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(rej2.contains_key("sm_clock_mhz"));
        assert!((reclocked.l2_scale() - 0.9).abs() < 1e-9);
        assert!((reclocked.tensor_scale() - 0.8).abs() < 1e-9);

        // Partial probe over a measured same-SKU base preserves absent measured scales
        // (reclocked to the new clock) and overlays only the accepted sample.
        let (measured, rej_base) = NodeSiliconProfile::from_validated_probe(
            "b300",
            Some(bounds.clock_mhz as f64),
            None,
            Some(0.85 * dram_spec),
            Some(0.92 * l2_spec),
            Some(0.88 * t16_spec),
            Some(2.0e-6),
        )
        .unwrap();
        assert!(rej_base.is_empty());
        let new_clock = 0.9 * (bounds.clock_mhz as f64);
        let (partial, rej_partial) = NodeSiliconProfile::from_validated_probe(
            "b300",
            Some(new_clock),
            Some(&measured),
            None,
            None,
            None,
            Some(3.5e-6),
        )
        .unwrap();
        assert!(rej_partial.is_empty());
        assert!((partial.measured_clock_mhz() - new_clock).abs() < 1e-9);
        assert!((partial.dram_scale() - 0.85).abs() < 1e-9);
        assert!((partial.l2_scale() - 0.92 * 0.9).abs() < 1e-9);
        assert!((partial.tensor_scale() - 0.88 * 0.9).abs() < 1e-9);
        assert!((partial.launch_gap_seconds() - 3.5e-6).abs() < 1e-12);

        // Rejected sibling readings keep the base's measured values while applying valid siblings.
        let (mixed, rej_mixed) = NodeSiliconProfile::from_validated_probe(
            "b300",
            None,
            Some(&measured),
            Some(dram_spec / 1000.0),
            Some(0.75 * l2_spec),
            Some(t16_spec * 1000.0),
            Some(4.0e-6),
        )
        .unwrap();
        assert!(rej_mixed.contains_key("dram_bytes_per_s"));
        assert!(rej_mixed.contains_key("tensor16_flops_per_s"));
        assert_eq!(rej_mixed.len(), 2);
        assert!((mixed.dram_scale() - 0.85).abs() < 1e-9);
        assert!((mixed.l2_scale() - 0.75).abs() < 1e-9);
        assert!((mixed.tensor_scale() - 0.88).abs() < 1e-9);
        assert!((mixed.launch_gap_seconds() - 4.0e-6).abs() < 1e-12);

        // Unknown SKU still returns Err (never silently swallowed).
        assert!(NodeSiliconProfile::from_validated_probe("unknown-gpu", None, None, None, None, None, None).is_err());
    }
}
