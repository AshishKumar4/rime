//! What Rime quotes a launch plan at: Rime's analytic price, calibrated on GPU receipts, and never less than the
//! physics bound of the same launches (`#![forbid(unsafe_code)]`).
//!
//! The calibration is CM02's fit (December 2026) of every GPU timing Dew held that its launches could be priced for:
//! the CM01 receipts, the multi-GPU boards (A100, H100, GH200, B200, B300, RTX PRO 6000: GEMM, attention, recurrence,
//! rows) and the dispatch windows' kernels joined to the launches they make, 1396 timings of 23 (SKU, family) cells,
//! at the settings whose held-out MAPE and within-group top-1 regret were least over 48, without the ranking loss.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::bounds::{BoundsError, ResidualCalibrator, ResidualEstimate};
use crate::TargetSm;
use crate::catalog::{
    DEVICE_KIND_SKU_ALIASES, TargetSpec, default_sku, device_prefix_matches, pinned_facts_for,
    skus,
};
use crate::gbdt::{
    LaunchFeatureInput, LaunchFeatureRef, RESIDUAL_FEATURE_COUNT, launch_features_borrowed,
};
use crate::online_cal::NodeSiliconProfile;
use crate::work::{self, PricedTarget, Work};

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

struct SkuEntry {
    prefix: String,
    sku: String,
    generation: String,
    canonical_device_kind: String,
    aliases: Vec<String>,
}

fn sku_entries() -> &'static [SkuEntry] {
    static ENTRIES: OnceLock<Vec<SkuEntry>> = OnceLock::new();
    ENTRIES.get_or_init(|| {
        let mut out: Vec<SkuEntry> = skus()
            .iter()
            .map(|((sku, _isa), target)| SkuEntry {
                prefix: target.spec.device_kind.clone(),
                sku: sku.clone(),
                generation: target.spec.generation.clone(),
                canonical_device_kind: target.spec.device_kind.clone(),
                aliases: target.spec.aliases.clone(),
            })
            .collect();
        for &(prefix, sku) in DEVICE_KIND_SKU_ALIASES {
            let base = out
                .iter()
                .find(|e| e.sku == sku)
                .unwrap_or_else(|| panic!("DEVICE_KIND_SKU_ALIASES entry ({prefix:?}, {sku:?}) missing catalog SKU"));
            let entry = SkuEntry {
                prefix: prefix.into(),
                sku: base.sku.clone(),
                generation: base.generation.clone(),
                canonical_device_kind: base.canonical_device_kind.clone(),
                aliases: Vec::new(),
            };
            out.push(entry);
        }
        out
    })
}

fn match_sku_entry(identifier: &str) -> Option<&'static SkuEntry> {
    let entries = sku_entries();
    entries
        .iter()
        .find(|e| identifier == e.prefix)
        .or_else(|| {
            entries.iter().find(|e| {
                identifier.eq_ignore_ascii_case(&e.sku)
                    || e.aliases.iter().any(|a| identifier.eq_ignore_ascii_case(a))
            })
        })
        .or_else(|| {
            entries
                .iter()
                .filter(|e| device_prefix_matches(identifier, &e.prefix))
                .max_by_key(|e| e.prefix.len())
        })
}

/// Canonical `device_kind` of the SKU resolved for `identifier` (e.g. `"NVIDIA GB200"` ->
/// `"NVIDIA B200"`), used by [`TargetSpec::part_key`] to inherit canonical compute rates while
/// preserving alias-specific host links and display identity.
pub(crate) fn canonical_device_kind(identifier: &str) -> Option<&'static str> {
    match_sku_entry(identifier).map(|e| e.canonical_device_kind.as_str())
}

/// Generation key (`"sm80"`, `"sm100"`, ...) of the SKU resolved for `identifier` without cloning
/// the full SKU catalog.
pub(crate) fn sku_generation(identifier: &str) -> Option<&'static str> {
    match_sku_entry(identifier).map(|e| e.generation.as_str())
}

/// Canonical catalog SKU id (`"b200"`, `"b300"`, `"h100"`, `"gh200"`, ...) for a device `identifier`
/// (exact `device_kind`, case-insensitive SKU id or alias, or longest token-boundary device-kind
/// prefix including `"NVIDIA GB200"` and `"NVIDIA GB300"`), falling back to `default_sku(generation)`
/// when `generation` is given. Returns `None` when unknown or when `pinned_only` is true and the
/// resolved SKU lacks pinned `nvgpu-lean` facts.
pub fn sku_of_device(identifier: &str, generation: Option<&str>, pinned_only: bool) -> Option<String> {
    let matched = match_sku_entry(identifier)
        .map(|e| e.sku.as_str())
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

/// Multiplicative factor (`exp(bias)`) for XLA-fused work (`FusedSchedule`) from `calibrator`'s
/// exact `(sku, "fused")` pair cell, or `1.0` when that cell is absent (never backing off to
/// native SKU or global bias cells).
pub fn fused_scale_for_calibrator(calibrator: &ResidualCalibrator, sku: &str) -> f64 {
    calibrator.fused_cell(sku).map_or(1.0, |cell| cell.bias.exp())
}

/// Multiplicative factor (`exp(bias)`) for XLA-fused work on `spec`'s SKU from the shipped
/// calibrator's `(sku, "fused")` pair cell, or `1.0` where absent.
pub fn fused_scale(spec: &TargetSpec) -> f64 {
    let Some(sku) = sku_of_spec(spec) else {
        return 1.0;
    };
    fused_scale_for_calibrator(shipped(), &sku)
}

/// What `launches` of a kernel `family` on `sku` are quoted at, of Rime's `analytic` price for them: that price times
/// the residual the calibration predicts from the launches, and never less than their physics bound. A SKU that
/// `nvgpu-lean` has no facts of has neither features nor a physics bound, and is quoted at its analytic price.
pub fn quote(sku: &str, family: &str, launches: &[LaunchFeatureInput], analytic: f64) -> Result<f64, BoundsError> {
    quote_demand(sku, family, launches, analytic, |work| work.l2_bytes)
}

/// Quote tiled work whose L2 estimate repeats operand reads at every
/// tile. As in NV.Bounds.Work, only the distinct bytes contribute
/// compulsory demand. Keep all estimated transfers in the features.
pub fn quote_tiled(sku: &str, family: &str, launches: &[LaunchFeatureInput], analytic: f64) -> Result<f64, BoundsError> {
    quote_demand(sku, family, launches, analytic, |work| work.l2_bytes.min(work.device_bytes))
}

fn quote_demand_with_features_borrowed(
    sku: &str,
    family: &str,
    launches: &[LaunchFeatureRef<'_>],
    analytic: f64,
    compulsory_l2: impl Fn(&crate::work::Work) -> f64,
) -> Result<(f64, Option<[f64; RESIDUAL_FEATURE_COUNT]>), BoundsError> {
    let Some(facts) = pinned_facts_for(sku) else {
        return Ok((analytic, None));
    };
    let (physics, features) =
        launch_features_borrowed(facts, launches, Some(analytic), None, compulsory_l2)?;
    let estimate = shipped().predict_with_features(analytic, Some(sku), Some(family), Some(&features), true)?;
    Ok((estimate.mu_seconds.max(physics), Some(features)))
}

fn quote_demand(
    sku: &str,
    family: &str,
    launches: &[LaunchFeatureInput],
    analytic: f64,
    compulsory_l2: impl Fn(&crate::work::Work) -> f64,
) -> Result<f64, BoundsError> {
    let refs: Vec<LaunchFeatureRef<'_>> = launches.iter().map(LaunchFeatureInput::as_ref).collect();
    Ok(quote_demand_with_features_borrowed(sku, family, &refs, analytic, compulsory_l2)?.0)
}

/// What a planner ranks `launches` by among the other candidates of one decision, the lowest first: comparable within
/// that group only, so a plan's seconds, summed or compared across decisions, are its [`quote`]. The calibration ranks
/// by its quote.
pub fn rank_key(sku: &str, family: &str, launches: &[LaunchFeatureInput], analytic: f64) -> Result<f64, BoundsError> {
    quote(sku, family, launches, analytic)
}

/// One emitted native launch quoted by [`quote_emitted`].
#[derive(Debug, Clone, PartialEq)]
pub struct EmittedLaunchInput {
    pub name: String,
    pub work: Work,
    pub programs: u64,
    pub resident: u64,
    pub warps: f64,
    pub live_regs: f64,
    pub shared_bytes_cta: Option<u64>,
}

/// Borrowed emitted launch input for zero-clone pricing in [`quote_emitted_borrowed`].
#[derive(Debug, Clone, Copy)]
pub struct EmittedLaunchRef<'a> {
    pub name: Option<&'a str>,
    pub work: &'a Work,
    pub programs: u64,
    pub resident: u64,
    pub warps: f64,
    pub live_regs: f64,
    pub shared_bytes_cta: Option<u64>,
}

/// Optional breakdown outputs materialized by [`quote_emitted_borrowed`] / [`quote_emitted_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmittedQuoteOptions {
    pub by_kernel: bool,
    pub per_kernel: bool,
}

impl Default for EmittedQuoteOptions {
    fn default() -> Self {
        Self { by_kernel: true, per_kernel: false }
    }
}

/// Breakdown and calibrated quote returned by [`quote_emitted_borrowed`] without cloning `Work`.
#[derive(Debug, Clone, PartialEq)]
pub struct BorrowedEmittedQuote {
    pub total: f64,
    pub calibrated: Option<f64>,
    pub per_kernel: Vec<(String, f64)>,
    pub by_kernel: BTreeMap<String, f64>,
}

/// Complete analytical and optional calibrated quote for a sequence of emitted launches.
#[derive(Debug, Clone, PartialEq)]
pub struct EmittedQuoteResult {
    pub total: f64,
    pub calibrated: Option<f64>,
    pub per_kernel: Vec<(String, f64)>,
    pub by_kernel: BTreeMap<String, f64>,
    pub launch_inputs: Vec<(LaunchFeatureInput, Option<u64>)>,
}

/// Calibrated seconds for borrowed `launches` of `family` on `device_kind` given their analytic
/// `physics_seconds`, adjusted onto a measured `profile` when provided.
pub fn quote_calibrated_borrowed(
    device_kind: &str,
    family: &str,
    launches: &[LaunchFeatureRef<'_>],
    physics_seconds: f64,
    profile: Option<&NodeSiliconProfile>,
) -> Result<f64, BoundsError> {
    let Some(sku) = sku_of_device(device_kind, None, false) else {
        return Ok(physics_seconds);
    };
    if physics_seconds <= 0.0 || launches.is_empty() {
        return Ok(physics_seconds);
    }
    let (seconds, extracted_features) =
        quote_demand_with_features_borrowed(&sku, family, launches, physics_seconds, |w| w.l2_bytes)?;
    let Some(prof) = profile else {
        return Ok(seconds);
    };
    let features = extracted_features.filter(|_| launches.iter().any(|l| l.work.has_lean_work()));
    let estimate = ResidualEstimate::from_lognormal(seconds, seconds.ln(), 0.0)?;
    Ok(prof
        .adjust_estimate(
            &estimate,
            features.as_ref().map(|f| f.as_slice()),
            launches.len() as u64,
        )?
        .mu_seconds)
}

/// Calibrated seconds for `launches` of `family` on `device_kind` given their analytic
/// `physics_seconds`, adjusted onto a measured `profile` when provided.
///
/// Mirrors `quote` and falls back cleanly to `physics_seconds` when `physics_seconds <= 0`,
/// `launches` is empty, or `device_kind` maps to no catalog SKU.
pub fn quote_calibrated(
    device_kind: &str,
    family: &str,
    launches: &[LaunchFeatureInput],
    physics_seconds: f64,
    profile: Option<&NodeSiliconProfile>,
) -> Result<f64, BoundsError> {
    let refs: Vec<LaunchFeatureRef<'_>> = launches.iter().map(LaunchFeatureInput::as_ref).collect();
    quote_calibrated_borrowed(device_kind, family, &refs, physics_seconds, profile)
}

/// Prices each borrowed emitted launch on `target` once without cloning `Work`, materializing
/// calibration features and per-kernel breakdowns only when requested.
pub fn quote_emitted_borrowed(
    launches: &[EmittedLaunchRef<'_>],
    target: &PricedTarget,
    family: Option<&str>,
    profile: Option<&NodeSiliconProfile>,
    options: EmittedQuoteOptions,
) -> Result<BorrowedEmittedQuote, BoundsError> {
    let mut total = 0.0;
    let mut per_kernel = if options.per_kernel {
        Vec::with_capacity(launches.len())
    } else {
        Vec::new()
    };
    let mut by_kernel: BTreeMap<String, f64> = BTreeMap::new();
    let mut feature_refs = if family.is_some() {
        Vec::with_capacity(launches.len())
    } else {
        Vec::new()
    };

    for launch in launches {
        let programs = launch.programs.max(1);
        let resident = launch.resident.max(1);
        let secs = work::launch_seconds(
            launch.work,
            programs as i64,
            target,
            resident as i64,
            launch.warps,
            None,
        );
        total += secs;
        if options.per_kernel {
            per_kernel.push((launch.name.unwrap_or("").to_owned(), secs));
        }
        if options.by_kernel {
            let name = launch.name.unwrap_or("");
            if let Some(slot) = by_kernel.get_mut(name) {
                *slot += secs;
            } else {
                by_kernel.insert(name.to_owned(), secs);
            }
        }
        if family.is_some() {
            feature_refs.push(LaunchFeatureRef {
                work: launch.work,
                programs,
                resident,
                warps: launch.warps,
                live_regs: launch.live_regs,
                shared_bytes_cta: launch.shared_bytes_cta.unwrap_or(0),
            });
        }
    }

    let calibrated = match family {
        Some(fam) => Some(quote_calibrated_borrowed(
            &target.spec().device_kind,
            fam,
            &feature_refs,
            total,
            profile,
        )?),
        None => None,
    };

    Ok(BorrowedEmittedQuote {
        total,
        calibrated,
        per_kernel,
        by_kernel,
    })
}

/// Prices each emitted launch on `target` once, keeping one feature inventory and building
/// requested kernel breakdowns.
pub fn quote_emitted_with_options(
    launches: &[EmittedLaunchInput],
    target: &PricedTarget,
    family: Option<&str>,
    profile: Option<&NodeSiliconProfile>,
    options: EmittedQuoteOptions,
) -> Result<EmittedQuoteResult, BoundsError> {
    let borrowed: Vec<EmittedLaunchRef<'_>> = launches
        .iter()
        .map(|l| EmittedLaunchRef {
            name: Some(l.name.as_str()),
            work: &l.work,
            programs: l.programs,
            resident: l.resident,
            warps: l.warps,
            live_regs: l.live_regs,
            shared_bytes_cta: l.shared_bytes_cta,
        })
        .collect();
    let summary = quote_emitted_borrowed(&borrowed, target, family, profile, options)?;
    let launch_inputs = launches
        .iter()
        .map(|launch| {
            (
                LaunchFeatureInput {
                    work: launch.work.clone(),
                    programs: launch.programs.max(1),
                    resident: launch.resident.max(1),
                    warps: launch.warps,
                    live_regs: launch.live_regs,
                    shared_bytes_cta: launch.shared_bytes_cta.unwrap_or(0),
                },
                launch.shared_bytes_cta,
            )
        })
        .collect();

    Ok(EmittedQuoteResult {
        total: summary.total,
        calibrated: summary.calibrated,
        per_kernel: summary.per_kernel,
        by_kernel: summary.by_kernel,
        launch_inputs,
    })
}

/// Prices each emitted launch on `target` once, returning total analytic seconds, optional
/// calibrated seconds (when `family` is given), canonical residual feature inputs (preserving
/// `shared_bytes_cta: None` distinctly from `Some(0)`), and per-kernel breakdowns.
pub fn quote_emitted(
    launches: &[EmittedLaunchInput],
    target: &PricedTarget,
    family: Option<&str>,
    profile: Option<&NodeSiliconProfile>,
) -> Result<EmittedQuoteResult, BoundsError> {
    quote_emitted_with_options(
        launches,
        target,
        family,
        profile,
        EmittedQuoteOptions { by_kernel: true, per_kernel: true },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gbdt::{extract_residual_features, launch_features};
    use crate::work::Work;

    /// A target names the SKU of its device kind, a GH200 its own though the catalog prices sm90 as an H100's, and a
    /// device kind the catalog lists no SKU of its generation's.
    #[test]
    fn a_target_names_its_devices_sku() {
        use crate::catalog::{catalog_skus, peer_link_rate};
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
        assert_eq!(sku_of_device("gpu:g4", None, true).as_deref(), Some("rtxpro6000"));
        assert_eq!(sku_of_device("gpu:l4", None, false).as_deref(), Some("l4"));
        // Token-boundary SKU/prefix identity (Row 20645): A100 never collides with A10, L40S never collides with L4.
        assert_eq!(sku_of_device("NVIDIA A100", None, false), None);
        assert_eq!(sku_of_device("NVIDIA A100-PCIE-40GB", None, false), None);
        assert_eq!(sku_of_device("NVIDIA A100", Some("sm80"), true).as_deref(), default_sku("sm80"));
        assert_eq!(sku_of_device("NVIDIA A100-PCIE-40GB", Some("sm80"), true).as_deref(), default_sku("sm80"));
        assert_eq!(sku_of_device("NVIDIA A10", None, false).as_deref(), Some("a10"));
        assert_eq!(sku_of_device("NVIDIA A10-24GB", None, false).as_deref(), Some("a10"));
        assert_eq!(sku_of_device("NVIDIA L40S", None, false), None);
        assert_eq!(sku_of_device("NVIDIA L4", None, false).as_deref(), Some("l4"));
        assert_eq!(sku_of_device("NVIDIA L4 24GB", None, false).as_deref(), Some("l4"));
        assert_eq!(sku_of_device("unknown-gpu", None, false), None);
        assert_eq!(sku_of_device("unknown-gpu", Some("sm100"), true).as_deref(), Some("b200"));
        assert!(has_pinned_facts("b200") && has_pinned_facts("B300") && !has_pinned_facts("t4"));

        // Alias-preserving TargetSpec lookup: GB200 retains 450 GB/s host link while inheriting B200 peaks/measured/clocked.
        let b200 = catalog_skus()
            .into_iter()
            .find_map(|((sku, _isa), spec)| (sku == "b200").then_some(spec))
            .expect("the catalog's B200");
        let gb200 = TargetSpec { device_kind: "NVIDIA GB200".into(), ..b200.clone() };
        assert_eq!(gb200.host_link_rate(), Some(450e9));
        assert_eq!(b200.host_link_rate(), Some(64e9));
        assert_eq!(gb200.bf16_peak(), Some(2.25e15));
        assert_eq!(gb200.fp8_peak(), Some(4.5e15));
        assert_eq!(gb200.nvfp4_peak(), Some(9.0e15));
        assert_eq!(gb200.part(), b200.part());
        assert_eq!(gb200.peer_link_rate(), Some(900e9));

        let b300 = catalog_skus()
            .into_iter()
            .find_map(|((sku, _isa), spec)| (sku == "b300").then_some(spec))
            .expect("the catalog's B300");
        let gb300 = TargetSpec { device_kind: "NVIDIA GB300".into(), ..b300.clone() };
        assert_eq!(gb300.host_link_rate(), Some(450e9));
        assert_eq!(gb300.nvfp4_peak(), Some(13.5e15));
        assert_eq!(gb300.peer_link_rate(), Some(900e9));
        assert_eq!(peer_link_rate("NVIDIA GB300 SXM"), Some(900e9));

        // Token-boundary protection on TargetSpec::part_key and peer_link_rate too.
        let a10 = catalog_skus()
            .into_iter()
            .find_map(|((sku, _isa), spec)| (sku == "a10").then_some(spec))
            .expect("the catalog's A10");
        let a10_as_a100 = TargetSpec { device_kind: "NVIDIA A100-PCIE-40GB".into(), ..a10 };
        assert_eq!(a10_as_a100.bf16_peak(), None);
        let l4 = catalog_skus()
            .into_iter()
            .find_map(|((sku, _isa), spec)| (sku == "l4").then_some(spec))
            .expect("the catalog's L4");
        let l4_as_l40s = TargetSpec { device_kind: "NVIDIA L40S".into(), ..l4 };
        assert_eq!(l4_as_l40s.bf16_peak(), None);
        assert_eq!(l4_as_l40s.peer_link_rate(), None);

        // Native catalog generation resolution for non-SKU display names (Row 20645).
        use crate::catalog::resolve_generation;
        assert_eq!(resolve_generation("NVIDIA A100").as_deref(), Some("sm80"));
        assert_eq!(resolve_generation("NVIDIA A100-PCIE-40GB").as_deref(), Some("sm80"));
        assert_eq!(resolve_generation("NVIDIA A10").as_deref(), Some("sm86"));
        assert_eq!(resolve_generation("NVIDIA L4").as_deref(), Some("sm89"));
        assert_eq!(resolve_generation("NVIDIA L40S"), None);
        assert_eq!(resolve_generation("NVIDIA GeForce RTX 3090").as_deref(), Some("sm86"));
        assert_eq!(resolve_generation("NVIDIA RTX A6000").as_deref(), Some("sm86"));
        assert_eq!(resolve_generation("NVIDIA GeForce RTX 4080").as_deref(), Some("sm89"));
        assert_eq!(resolve_generation("NVIDIA RTX PRO 6000 Blackwell").as_deref(), Some("sm120"));
        assert_eq!(resolve_generation("NVIDIA GB200").as_deref(), Some("sm100"));
        assert_eq!(resolve_generation("NVIDIA GB300").as_deref(), Some("sm103"));
        assert_eq!(resolve_generation("gpu:g4").as_deref(), Some("sm120"));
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
        // Four M tiles and 32 N tiles share a single 256 × 12288
        // activation matrix and 4096 × 12288 weight matrix.
        let mut repeated = launch;
        let a = 256.0 * 12288.0 * 2.0;
        let b = 4096.0 * 12288.0 * 2.0;
        let output = 256.0 * 4096.0 * 2.0;
        repeated.work = Work { device_bytes: a + b + output, l2_bytes: a * 32.0 + b * 4.0 + output, ..Work::default() };
        let facts = pinned_facts_for("h100").unwrap();
        let launches = &[repeated];
        let (all, features) = extract_residual_features("h100", launches, None, None).unwrap();
        let (compulsory, scored) = launch_features(facts, launches, None, None, |w| w.device_bytes).unwrap();
        assert!(compulsory < all);
        assert_eq!(features, scored);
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

    #[test]
    fn quote_emitted_and_calibrated_match_single_launch_contract() {
        use crate::catalog::catalog_skus;
        let b200 = catalog_skus()
            .into_iter()
            .find_map(|((sku, _isa), spec)| (sku == "b200").then_some(spec))
            .expect("b200 catalog target");
        let priced = PricedTarget::new(b200).expect("priced b200");

        let zero = Work { kernels: 1.0, ..Work::default() };
        assert!(!zero.has_lean_work());
        let excess_only = Work { issue_excess: 4.0, ..Work::default() };
        assert!(!excess_only.has_lean_work());
        let real = Work { device_bytes: 2e8, flops: 2e12, kernels: 1.0, ..Work::default() };
        assert!(real.has_lean_work());
        assert!(Work { operations: 8.0, ..Work::default() }.has_lean_work());

        let launches = vec![
            EmittedLaunchInput {
                name: "gemm".into(),
                work: real.clone(),
                programs: 148,
                resident: 2,
                warps: 8.0,
                live_regs: 128.0,
                shared_bytes_cta: Some(65536),
            },
            EmittedLaunchInput {
                name: "gemm".into(),
                work: real.clone(),
                programs: 74,
                resident: 1,
                warps: 4.0,
                live_regs: 0.0,
                shared_bytes_cta: None,
            },
        ];
        let uncal = quote_emitted(&launches, &priced, None, None).expect("uncalibrated quote");
        assert!(uncal.calibrated.is_none());
        assert_eq!(uncal.per_kernel.len(), 2);
        assert_eq!(uncal.launch_inputs[0].1, Some(65536));
        assert_eq!(uncal.launch_inputs[1].1, None);
        let expected_0 = work::launch_seconds(&real, 148, &priced, 2, 8.0, None);
        let expected_1 = work::launch_seconds(&real, 74, &priced, 1, 4.0, None);
        assert!((uncal.total - (expected_0 + expected_1)).abs() < 1e-15);
        assert!((uncal.by_kernel["gemm"] - uncal.total).abs() < 1e-15);

        let prof = NodeSiliconProfile::catalog("b200").expect("b200 profile");
        let cal = quote_emitted(&launches, &priced, Some("gemm"), Some(&prof)).expect("calibrated");
        let cal_s = cal.calibrated.expect("calibrated seconds");
        assert!(cal_s.is_finite() && cal_s > 0.0);

        let cal_direct = quote_calibrated(
            &priced.spec().device_kind,
            "gemm",
            &[cal.launch_inputs[0].0.clone(), cal.launch_inputs[1].0.clone()],
            cal.total,
            Some(&prof),
        )
        .expect("direct calibrated");
        assert!((cal_s - cal_direct).abs() < 1e-15);

        // Skipping breakdowns returns empty collections with identical total and calibrated seconds.
        let minimal = quote_emitted_with_options(
            &launches,
            &priced,
            Some("gemm"),
            Some(&prof),
            EmittedQuoteOptions { by_kernel: false, per_kernel: false },
        )
        .expect("minimal quote");
        assert!(minimal.per_kernel.is_empty());
        assert!(minimal.by_kernel.is_empty());
        assert!((minimal.total - cal.total).abs() < 1e-15);
        assert!((minimal.calibrated.unwrap() - cal_s).abs() < 1e-15);

        // Unknown SKU falls back cleanly to analytic physics seconds.
        let unk = quote_calibrated("unknown-part", "gemm", &[cal.launch_inputs[0].0.clone()], 0.005, Some(&prof))
            .expect("unknown fallback");
        assert_eq!(unk, 0.005);
    }
}
