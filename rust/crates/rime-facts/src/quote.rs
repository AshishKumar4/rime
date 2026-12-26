//! What Rime quotes a launch plan at: Rime's analytic price, calibrated on GPU receipts, and never less than the
//! physics bound of the same launches (`#![forbid(unsafe_code)]`).
//!
//! The calibration is CM02's fit (December 2026) of every GPU timing Dew held that its launches could be priced for:
//! the CM01 receipts, the multi-GPU boards (A100, H100, GH200, B200, B300, RTX PRO 6000: GEMM, attention, recurrence,
//! rows) and the dispatch windows' kernels joined to the launches they make, 1396 timings of 23 (SKU, family) cells,
//! at the settings whose held-out MAPE and within-group top-1 regret were least over 48, without the ranking loss.

use std::sync::OnceLock;

use crate::bounds::{BoundsError, ResidualCalibrator};
use crate::TargetSm;
use crate::catalog::{TargetSpec, catalog_skus, default_sku, pinned_facts_for};
use crate::gbdt::{LaunchFeatureInput, extract_residual_features};

/// The calibration Rime ships.
pub fn shipped() -> &'static ResidualCalibrator {
    static SHIPPED: OnceLock<ResidualCalibrator> = OnceLock::new();
    SHIPPED.get_or_init(|| {
        ResidualCalibrator::from_bytes(include_bytes!("../data/residual_calibrator.bin"))
            .expect("the shipped calibration is one Rime reads")
    })
}

/// The SKU the catalog prices `sm` as, which the calibration and the physics bound name.
pub fn sku_of(sm: TargetSm) -> Option<&'static str> {
    sm.catalog_generation().and_then(default_sku)
}

/// Whether `sku` (case-insensitive) has pinned `nvgpu-lean` hardware facts.
pub fn has_pinned_facts(sku: &str) -> bool {
    pinned_facts_for(sku).is_some()
}

/// Canonical catalog SKU id (`"b200"`, `"b300"`, `"h100"`, `"gh200"`, ...) for a device `identifier`
/// (exact `device_kind`, case-insensitive SKU id, or longest known device-kind prefix including
/// `"NVIDIA GB200"` and `"NVIDIA GB300"`), falling back to `default_sku(generation)` when `generation`
/// is given. Returns `None` when unknown or when `pinned_only` is true and the resolved SKU lacks
/// pinned `nvgpu-lean` facts.
pub fn sku_of_device(identifier: &str, generation: Option<&str>, pinned_only: bool) -> Option<String> {
    static ENTRIES: OnceLock<Vec<(String, String)>> = OnceLock::new();
    let entries = ENTRIES.get_or_init(|| {
        let mut out: Vec<(String, String)> = catalog_skus()
            .into_iter()
            .map(|((sku, _isa), spec)| (spec.device_kind, sku))
            .collect();
        out.push(("NVIDIA GB200".into(), "b200".into()));
        out.push(("NVIDIA GB300".into(), "b300".into()));
        out
    });
    let matched = entries
        .iter()
        .find(|(device_kind, _)| identifier == device_kind)
        .map(|(_, sku)| sku.as_str())
        .or_else(|| {
            entries
                .iter()
                .find(|(_, sku)| identifier.eq_ignore_ascii_case(sku))
                .map(|(_, sku)| sku.as_str())
        })
        .or_else(|| {
            entries
                .iter()
                .filter(|(device_kind, _)| identifier.starts_with(device_kind.as_str()))
                .max_by_key(|(device_kind, _)| device_kind.len())
                .map(|(_, sku)| sku.as_str())
        })
        .or_else(|| generation.and_then(default_sku));
    matched
        .filter(|sku| !pinned_only || pinned_facts_for(sku).is_some())
        .map(str::to_owned)
}

/// The SKU a target `spec` describes, which the calibration and the physics bound name: the catalog SKU of its device
/// kind, else the one the catalog prices its generation as.
pub fn sku_of_spec(spec: &TargetSpec) -> Option<String> {
    sku_of_device(&spec.device_kind, Some(&spec.generation), false)
}

/// What `launches` of a kernel `family` on `sku` are quoted at, of Rime's `analytic` price for them: that price times
/// the residual the calibration predicts from the launches, and never less than their physics bound. A SKU that
/// `nvgpu-lean` has no facts of has neither features nor a physics bound, and is quoted at its analytic price.
pub fn quote(sku: &str, family: &str, launches: &[LaunchFeatureInput], analytic: f64) -> Result<f64, BoundsError> {
    if pinned_facts_for(sku).is_none() {
        return Ok(analytic);
    }
    let (physics, features) = extract_residual_features(sku, launches, Some(analytic), None)?;
    let estimate = shipped().predict_with_features(analytic, Some(sku), Some(family), Some(&features), true)?;
    Ok(estimate.mu_seconds.max(physics))
}

/// What a planner ranks `launches` by among the other candidates of one decision, the lowest first: comparable within
/// that group only, so a plan's seconds, summed or compared across decisions, are its [`quote`]. The calibration ranks
/// by its quote.
pub fn rank_key(sku: &str, family: &str, launches: &[LaunchFeatureInput], analytic: f64) -> Result<f64, BoundsError> {
    quote(sku, family, launches, analytic)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::work::Work;

    /// A target names the SKU of its device kind, a GH200 its own though the catalog prices sm90 as an H100's, and a
    /// device kind the catalog lists no SKU of its generation's.
    #[test]
    fn a_target_names_its_devices_sku() {
        let gh200 = catalog_skus()
            .into_iter()
            .find_map(|((sku, _isa), spec)| (sku == "gh200").then_some(spec))
            .expect("the catalog's GH200");
        assert_eq!(sku_of_spec(&gh200).as_deref(), Some("gh200"));
        let unlisted = TargetSpec { device_kind: "an unlisted part".into(), ..gh200.clone() };
        assert_eq!(sku_of_spec(&unlisted).as_deref(), default_sku(&gh200.generation));
        assert_ne!(default_sku(&gh200.generation), Some("gh200"));
        assert_eq!(sku_of_device("NVIDIA B200", None, true).as_deref(), Some("b200"));
        assert_eq!(sku_of_device("NVIDIA GB200", None, true).as_deref(), Some("b200"));
        assert_eq!(sku_of_device("NVIDIA GB300 SXM", None, true).as_deref(), Some("b300"));
        assert_eq!(sku_of_device("NVIDIA B300 SXM6 AC", None, true).as_deref(), Some("b300"));
        assert_eq!(sku_of_device("Tesla T4", None, false).as_deref(), Some("t4"));
        assert_eq!(sku_of_device("Tesla T4", None, true), None);
        assert_eq!(sku_of_device("unknown-gpu", None, false), None);
        assert_eq!(sku_of_device("unknown-gpu", Some("sm100"), true).as_deref(), Some("b200"));
        assert!(has_pinned_facts("b200") && has_pinned_facts("B300") && !has_pinned_facts("t4"));
    }

    /// On every SKU the calibration names, a quote is finite and never less than the physics bound of its launches.
    #[test]
    fn quotes_are_no_less_than_physics() {
        let work = Work { device_bytes: 1e9, flops: 1e12, kernels: 1.0, ..Work::default() };
        let launch = LaunchFeatureInput { work, programs: 1024, resident: 2, warps: 8.0, live_regs: 0.0, shared_bytes_cta: 65536 };
        for sku in shipped().sku_cells().keys() {
            let launches = std::slice::from_ref(&launch);
            let (physics, _) = extract_residual_features(sku, launches, Some(1e-3), None).expect("its facts");
            let quoted = quote(sku, "gemm", launches, 1e-3).expect("a quote");
            assert!(quoted.is_finite() && quoted >= physics, "{sku}: {quoted} < {physics}");
        }
    }

    /// Where the calibration has learnt a cell, what launches are like moves their quote, and not only their price.
    #[test]
    fn a_learnt_cell_quotes_launches_by_what_they_are_like() {
        assert!(shipped().gbdt_active_for(Some("b200"), Some("gemm")));
        let work = Work { device_bytes: 4e8, flops: 4e12, kernels: 1.0, ..Work::default() };
        let launch = |programs, resident| LaunchFeatureInput {
            work: work.clone(),
            programs,
            resident,
            warps: 4.0,
            live_regs: 0.0,
            shared_bytes_cta: 1 << 17,
        };
        // Well above either launch's physics bound, so that only the learnt residual tells them apart.
        let analytic = 2e-2;
        let [whole, tailed] = [launch(148, 1), launch(149, 1)].map(|launch| quote("b200", "gemm", &[launch], analytic).expect("a quote"));
        assert!(whole != tailed && whole > 0.0, "{whole} {tailed}");
    }
}
