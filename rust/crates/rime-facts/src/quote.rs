//! What Rime quotes a launch plan at: Rime's analytic price, calibrated on GPU receipts, and never less than the
//! physics bound of the same launches (`#![forbid(unsafe_code)]`).
//!
//! The calibrated runtime combines a pairwise tree ensemble and a bounded
//! listwise graph residual trained on 1,278 pooled GPU observations in 25 device and
//! family cells. Each launch is one graph node. Held-out decisions and live
//! selection use the same compulsory service floor.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::bounds::{BoundsError, ResidualCalibrator, ResidualEstimate};
use crate::TargetSm;
use crate::catalog::{
    DEVICE_KIND_SKU_ALIASES, TargetSpec, default_sku, device_prefix_matches, pinned_facts_for,
    skus,
};
use crate::gbdt::{
    LaunchFeatureInput, LaunchFeatureRef, LaunchFeatureView, RESIDUAL_FEATURE_COUNT,
    launch_features_at, RIME_PRICED_FEATURE_IDX, SkuFeatureRates,
};
use crate::neural_ranker::{GraphScheduleRanker, RankerScratch, ScheduleGraph};
use crate::online_cal::{NodeSiliconProfile, OracleTiming, fuse_oracle_estimate};
use crate::work::{self, PricedTarget, Work};

/// A shortlisted executable configuration. Dimensions and tile overrides
/// belong to the supplied workload, so a timing provider can export and run
/// precisely these programs in one simulator invocation.
#[derive(Debug, Clone)]
pub struct Finalist {
    pub family: &'static str,
    /// An exact launch's pricing identity where the caller will need the
    /// measurement again in a separate outer comparison.
    pub fingerprint: Option<u64>,
    pub dimensions: Vec<u32>,
    pub tile: Vec<u32>,
    pub launch_count: u64,
    /// Work outside the timed program, e.g. clearing a split product.
    pub auxiliary: f64,
    pub prior: ResidualEstimate,
    pub floor: f64,
    pub features: [f64; RESIDUAL_FEATURE_COUNT],
}

pub type TimingOracle = dyn Fn(&[Finalist]) -> Result<Vec<Option<OracleTiming>>, BoundsError> + Send + Sync;

struct PlanningState {
    // Each scope belongs to one SKU. Workers share its observations,
    // and the last handle to this scope releases all of them.
    posteriors: Mutex<BTreeMap<(&'static str, u64), f64>>,
    id: u64,
    profile: NodeSiliconProfile,
    oracle: Option<(std::num::NonZeroUsize, Arc<TimingOracle>)>,
}

/// An immutable compilation scope. The caller binds the target at compile
/// entry and passes this handle to ranking workers. No profile is serialized
/// in a plan or substituted into catalog facts.
#[derive(Clone, Default)]
pub struct PlanningContext(Option<Arc<PlanningState>>, Option<std::num::NonZeroU32>, Option<u64>);

thread_local! {
    static CURRENT: std::cell::RefCell<PlanningContext> = const {
        std::cell::RefCell::new(PlanningContext(None, None, None))
    };
}

impl PlanningContext {
    pub fn new(profile: NodeSiliconProfile, oracle: Option<(std::num::NonZeroUsize, Arc<TimingOracle>)>) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static IDS: AtomicU64 = AtomicU64::new(1);
        Self(Some(Arc::new(PlanningState {
            id: IDS.fetch_add(1, Ordering::Relaxed), profile, oracle, posteriors: Mutex::default(),
        })), None, None)
    }

    /// Replay the admitted cluster when compiling the selected GEMM on
    /// another thread. Like the tile, this is a launch constraint, not a
    /// prediction or a copy of a node profile.
    pub fn replay_cluster<R>(chosen: Option<std::num::NonZeroU32>, run: impl FnOnce() -> R) -> R {
        // Emission replays the serialized plan, even when an offline
        // request has no explicit cluster. Never consult the caller's oracle.
        Self(None, chosen, None).run(run)
    }

    /// Only fresh admission may consult the active calibration.
    pub fn admission(chosen: Option<std::num::NonZeroU32>) -> Self {
        match chosen {
            Some(cluster) => Self(None, Some(cluster), None),
            None => Self::current(),
        }
    }

    /// Carry the caller's execution options through the unchanged tile
    /// planner, including scoped ranking workers and re-entrant exports.
    pub fn with_variant<R>(variant: Option<u64>, run: impl FnOnce() -> R) -> R {
        let mut context = Self::current();
        context.2 = variant;
        context.run(run)
    }

    pub fn variant() -> Option<u64> {
        CURRENT.with_borrow(|ctx| ctx.2)
    }

    pub fn cluster() -> Option<u32> {
        CURRENT.with_borrow(|ctx| ctx.1.map(std::num::NonZeroU32::get))
    }

    pub fn current() -> Self {
        CURRENT.with_borrow(Clone::clone)
    }

    pub fn cache_id() -> u64 {
        CURRENT.with_borrow(|ctx| ctx.0.as_ref().map_or(0, |state| state.id))
    }

    pub fn run<R>(&self, plan: impl FnOnce() -> R) -> R {
        struct Restore(PlanningContext);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.replace(std::mem::take(&mut self.0));
            }
        }
        let _restore = Restore(CURRENT.replace(self.clone()));
        plan()
    }

    pub fn profile(&self) -> Option<&NodeSiliconProfile> {
        self.0.as_ref().map(|s| &s.profile)
    }

    pub fn finalist_count(&self, sku: &str) -> Option<usize> {
        let state = self.0.as_ref()?;
        let (count, _) = state.oracle.as_ref()?;
        state.profile.sku().eq_ignore_ascii_case(sku).then_some(count.get())
    }

    /// Retrieve a measured launch, excluding auxiliary work, only for the
    /// same executable on the profile's device. Never memoize a prior.
    pub fn posterior(&self, sku: &str, family: &'static str, fingerprint: impl FnOnce() -> u64) -> Option<f64> {
        self.finalist_count(sku)?;
        let key = (family, fingerprint());
        self.0.as_ref()?.posteriors.lock().expect("posterior cache").get(&key).copied()
    }

    /// Time the first admitted alternatives and rank their posteriors on
    /// the same node clock. Clear the scope while an export re-enters Rime.
    pub fn select(&self, candidates: &[Finalist]) -> Result<(usize, Option<f64>), BoundsError> {
        let state = self.0.as_ref().ok_or_else(|| invalid("missing live planning scope"))?;
        let (_, time) = state.oracle.as_ref().ok_or_else(|| invalid("missing finalist oracle"))?;
        let timings = Self::default().run(|| time(candidates))?;
        if timings.len() != candidates.len() || candidates.is_empty() {
            return Err(invalid("one oracle result is required for each admitted finalist"));
        }
        // Decode uses an analytic shortlist. An unavailable oracle
        // must leave both its order and its analytic price intact.
        if timings.iter().all(Option::is_none) {
            return Ok((0, None));
        }
        let mut winner = 0;
        let mut fastest = f64::INFINITY;
        let mut timed_launch = None;
        for (index, (entry, timing)) in candidates.iter().zip(&timings).enumerate() {
            let profile = &state.profile;
            let features = Some(entry.features.as_slice());
            let count = entry.launch_count;
            let estimate = match timing {
                Some(measured) => fuse_oracle_estimate(
                    Some(&entry.prior), measured, Some(profile), features, count,
                )?,
                None => profile.adjust_estimate(&entry.prior, features, count)?,
            };
            let seconds = estimate.mu_seconds.max(entry.floor);
            let price = seconds + entry.auxiliary;
            if price < fastest {
                fastest = price;
                timed_launch = timing.as_ref().map(|_| seconds);
                winner = index;
            }
        }
        let selected = &candidates[winner];
        if let (Some(key), Some(price)) = (selected.fingerprint, timed_launch) {
            state.posteriors.lock().expect("posterior cache").insert((selected.family, key), price);
        }
        Ok((winner, timed_launch.map(|_| fastest)))
    }
}

fn invalid(message: &str) -> BoundsError {
    BoundsError::InvalidModel(message.into())
}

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
    default_sku(sm.catalog_generation()?)
}

/// A live price may use a more specific part than the offline identity.
/// Catalog lookup, legality, wire identities and fingerprints stay canonical.
pub fn pricing_sku(sm: TargetSm) -> Option<&'static str> {
    let generation = sm.catalog_generation()?;
    if let Some(device) = PlanningContext::current().profile()
        && let Some(entry) = sku_entries().iter().find(|e| {
            e.generation == generation && e.sku.eq_ignore_ascii_case(device.sku())
        })
    {
        return Some(entry.sku.as_str());
    }
    default_sku(generation)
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

/// The tree fit supplies a calibrated variance even for a new device. Only
/// an eligible tree cell participates in the geometric mean. In the absence
/// of such a cell the full graph correction transfers to the new target.
pub(crate) fn combine_predictions(tree_seconds: f64, graph_seconds: f64, active: bool) -> f64 {
    if active {
        ((tree_seconds.ln() + graph_seconds.ln()) * 0.5).exp()
    } else {
        graph_seconds
    }
}

fn graph_model() -> &'static GraphScheduleRanker {
    static MODEL: OnceLock<GraphScheduleRanker> = OnceLock::new();
    MODEL.get_or_init(|| GraphScheduleRanker::from_bytes(include_bytes!("../data/schedule_ranker.bin"))
        .expect("validated graph schedule weights"))
}

#[derive(Default)]
struct Inference {
    graph: ScheduleGraph,
    scratch: RankerScratch,
}

impl Inference {
    fn predict<T: LaunchFeatureView>(
        &mut self, launches: &[T], features: &[f64; RESIDUAL_FEATURE_COUNT],
        mut node: impl FnMut(&T) -> Result<[f64; RESIDUAL_FEATURE_COUNT], BoundsError>,
    ) -> Result<f64, BoundsError> {
        self.graph.global_features.clear();
        self.graph.global_features.extend_from_slice(features);
        self.graph.edges.clear();
        self.graph.edges.extend((1..launches.len()).map(|i| (i - 1, i)));
        self.graph.node_features.resize_with(launches.len(), Vec::new);
        for (entry, values) in launches.iter().zip(&mut self.graph.node_features) {
            values.clear();
            if launches.len() == 1 {
                // The same features, without the graph-level analytic price.
                values.extend_from_slice(features);
                values[RIME_PRICED_FEATURE_IDX - 1] = 0.0;
                values[RIME_PRICED_FEATURE_IDX] = 0.0;
            } else {
                values.extend_from_slice(&node(entry)?);
            }
        }
        graph_model().predict_log_residual_with_scratch(&self.graph, &mut self.scratch)
    }
}

thread_local! {
    static INFERENCE: std::cell::RefCell<Inference> = std::cell::RefCell::new(Inference::default());
}

/// The catalog prior keeps its calibrated spread for finalist refinement.
/// The floor is always expressed on the same clock as the returned seconds.
struct Forecast {
    prior: ResidualEstimate,
    floor: f64,
    features: [f64; RESIDUAL_FEATURE_COUNT],
}

fn forecast<T: LaunchFeatureView>(
    sku: &str, family: &str, launches: &[T], analytic: f64, profile: Option<&NodeSiliconProfile>,
) -> Result<Option<Forecast>, BoundsError> {
    let rates = if let Some(profile) = profile {
        if !profile.sku().eq_ignore_ascii_case(sku) {
            return Err(invalid("device and silicon profile do not match"));
        }
        profile.rates
    } else {
        let Some((_, rates)) = SkuFeatureRates::for_sku(sku)? else { return Ok(None) };
        rates
    };
    let (floor, features) = launch_features_at(&rates, sku, launches, Some(analytic), None, profile)?;
    let fit = shipped();
    let tree = fit.predict_with_features(analytic, Some(sku), Some(family), Some(&features), true)?;
    let delta = INFERENCE.with_borrow_mut(|model| model.predict(launches, &features, |launch| {
        launch_features_at(&rates, sku, std::slice::from_ref(launch), None, None, profile).map(|(_, x)| x)
    }))?;
    let seconds = combine_predictions(
        tree.mu_seconds, analytic * delta.exp(), fit.gbdt_active_for(Some(sku), Some(family)),
    );
    // Keep the catalog spread for Bayesian timing. Center the lognormal
    // so that its mean is the very prediction that competed in validation.
    let prior = ResidualEstimate::from_lognormal(
        analytic, seconds.ln() - 0.5 * tree.log_sigma * tree.log_sigma, tree.log_sigma,
    )?;
    Ok(Some(Forecast { prior, floor, features }))
}

fn score<T: LaunchFeatureView>(
    sku: &str, family: &str, launches: &[T], analytic: f64, explicit: Option<&NodeSiliconProfile>,
) -> Result<f64, BoundsError> {
    let context = PlanningContext::current();
    let profile = explicit.or_else(|| context.profile().filter(|p| p.sku().eq_ignore_ascii_case(sku)));
    let Some(estimate) = forecast(sku, family, launches, analytic, profile)? else {
        return Ok(analytic);
    };
    let prior = match profile {
        Some(p) => p.adjust_estimate(&estimate.prior, Some(&estimate.features), launches.len() as u64)?,
        None => estimate.prior,
    };
    Ok(prior.mu_seconds.max(estimate.floor))
}

/// Price an external implementation without applying a native residual.
pub fn analytic_on_node(
    profile: &NodeSiliconProfile, launches: &[LaunchFeatureInput], analytic: f64,
) -> Result<f64, BoundsError> {
    let (floor, features) = launch_features_at(
        &profile.rates, profile.sku(), launches, Some(analytic), None, Some(profile),
    )?;
    let count = launches.len() as u64;
    let work = (analytic - profile.spec_launch_gap_seconds() * count as f64).max(0.0);
    Ok(profile.adjust_work_seconds(work, profile.spec_clock_mhz(), Some(&features), count)?.max(floor))
}

pub fn quote(sku: &str, family: &str, launches: &[LaunchFeatureInput], analytic: f64) -> Result<f64, BoundsError> {
    score(sku, family, launches, analytic, None)
}

pub fn finalist(
    sku: &str, family: &'static str, launches: &[LaunchFeatureInput], analytic: f64,
    dimensions: Vec<u32>, tile: Vec<u32>,
) -> Result<Finalist, BoundsError> {
    let context = PlanningContext::current();
    let estimate = forecast(sku, family, launches, analytic, context.profile())?
        .ok_or_else(|| invalid("finalist needs GPU throughput rates"))?;
    Ok(Finalist {
        family, fingerprint: None, dimensions, tile, auxiliary: 0.0, launch_count: launches.len() as u64,
        prior: estimate.prior, features: estimate.features, floor: estimate.floor,
    })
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

/// Zero-allocation slice view over an emitted launch carrying an optional kernel name.
pub trait EmittedLaunchView: LaunchFeatureView {
    fn launch_name(&self) -> Option<&str>;
}

impl LaunchFeatureView for EmittedLaunchInput {
    fn as_feature_ref(&self) -> LaunchFeatureRef<'_> {
        LaunchFeatureRef {
            work: &self.work,
            programs: self.programs.max(1),
            resident: self.resident.max(1),
            warps: self.warps,
            live_regs: self.live_regs,
            shared_bytes_cta: self.shared_bytes_cta.unwrap_or(0),
            wave_slots: None,
        }
    }
}

impl EmittedLaunchView for EmittedLaunchInput {
    fn launch_name(&self) -> Option<&str> {
        Some(self.name.as_str())
    }
}

/// Optional breakdown outputs materialized by [`quote_emitted_from`] / [`quote_emitted_with_options`].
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

/// Breakdown and calibrated quote returned by [`quote_emitted_from`] without cloning `Work`.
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

/// Calibrated seconds for any slice implementing [`LaunchFeatureView`] without extra allocations.
pub fn quote_calibrated_from<T: LaunchFeatureView>(
    device_kind: &str,
    family: &str,
    launches: &[T],
    physics_seconds: f64,
    profile: Option<&NodeSiliconProfile>,
) -> Result<f64, BoundsError> {
    let Some(sku) = sku_of_device(device_kind, None, false) else {
        return Ok(physics_seconds);
    };
    if physics_seconds <= 0.0 || launches.is_empty() {
        return Ok(physics_seconds);
    }
    score(&sku, family, launches, physics_seconds, profile)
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
    quote_calibrated_from(device_kind, family, launches, physics_seconds, profile)
}

/// Prices each emitted launch in `launches` on `target` once without cloning `Work` or allocating
/// intermediate feature vectors, materializing per-kernel breakdowns only when requested.
pub fn quote_emitted_from<T: EmittedLaunchView>(
    launches: &[T],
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

    for entry in launches {
        let feat = entry.as_feature_ref();
        let secs = work::launch_seconds_with_slots(
            feat.work,
            feat.programs as i64,
            target,
            feat.resident as i64,
            feat.warps,
            None,
            feat.wave_slots.map(|n| n as i64),
        );
        total += secs;
        if options.per_kernel {
            per_kernel.push((entry.launch_name().unwrap_or("").to_owned(), secs));
        }
        if options.by_kernel {
            let name = entry.launch_name().unwrap_or("");
            if let Some(slot) = by_kernel.get_mut(name) {
                *slot += secs;
            } else {
                by_kernel.insert(name.to_owned(), secs);
            }
        }
    }

    let calibrated = match family {
        Some(fam) => Some(quote_calibrated_from(
            &target.spec().device_kind,
            fam,
            launches,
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
/// requested kernel breakdowns without intermediate feature allocations.
pub fn quote_emitted_with_options(
    launches: &[EmittedLaunchInput],
    target: &PricedTarget,
    family: Option<&str>,
    profile: Option<&NodeSiliconProfile>,
    options: EmittedQuoteOptions,
) -> Result<EmittedQuoteResult, BoundsError> {
    let summary = quote_emitted_from(launches, target, family, profile, options)?;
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
                    wave_slots: None,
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
    use crate::gbdt::extract_residual_features;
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

    #[test]
    fn hybrid_prices_match_the_training_graph_and_cell_coverage() {
        use crate::neural_ranker::schedule_graph_from_launches;
        let sku = "h100";
        let launch = |bytes| LaunchFeatureInput {
            work: Work { device_bytes: bytes, flops: 1e10, kernels: 1.0, ..Work::default() },
            programs: 132, resident: 1, warps: 4.0, live_regs: 64.0, shared_bytes_cta: 0, wave_slots: None,
        };
        let batch = [launch(2e7), launch(1e7)];
        let analytic = 3e-4;
        for launches in [&batch[..1], &batch[..]] {
            let edges = if launches.len() == 1 { vec![] } else { vec![(0, 1)] };
            let (floor, graph) = schedule_graph_from_launches(
                pinned_facts_for(sku).unwrap(), launches, &edges, Some(analytic), None,
            ).unwrap();
            let graph_time = analytic * graph_model().predict_log_residual(&graph).unwrap().exp();
            for (family, calibrated) in [("gemm", true), ("unmeasured", false)] {
                assert_eq!(shipped().gbdt_active_for(Some(sku), Some(family)), calibrated);
                let tree = shipped().predict_with_features(
                    analytic, Some(sku), Some(family), Some(&graph.global_features), true,
                ).unwrap();
                let price = if calibrated { (tree.mu_seconds * graph_time).sqrt() } else { graph_time };
                let ranked = rank_key(sku, family, launches, analytic).unwrap();
                assert!((ranked / price.max(floor) - 1.0).abs() < 1e-12);
                let estimate = forecast(sku, family, launches, analytic, None).unwrap().unwrap();
                assert_eq!(estimate.prior.log_sigma, tree.log_sigma);
            }
        }
        assert_eq!(graph_model().to_bytes(), include_bytes!("../data/schedule_ranker.bin").as_slice());
        assert_eq!(shipped().to_bytes(), include_bytes!("../data/residual_calibrator.bin").as_slice());
    }

    #[test]
    fn live_sku_does_not_change_the_canonical_part() {
        let sm = TargetSm::Sm90a;
        let part = sku_of(sm);
        let profile = NodeSiliconProfile::catalog("gh200").unwrap();
        PlanningContext::new(profile, None).run(|| {
            assert_eq!(sku_of(sm), part);
            assert_eq!(pricing_sku(sm), Some("gh200"));
        });
    }

    #[test]
    fn analytic_targets_keep_their_price_without_gpu_model_rates() {
        let launches = [LaunchFeatureInput {
            work: Work { device_bytes: 1e6, flops: 1e9, kernels: 1.0, ..Work::default() },
            programs: 256, resident: 2, warps: 4.0, live_regs: 48.0,
            shared_bytes_cta: 16384, wave_slots: None,
        }];
        for (sku, kind) in [("v6e", "TPU v6 lite"), ("t4", "Tesla T4")] {
            assert_eq!(sku_of_device(kind, None, false).as_deref(), Some(sku));
            assert_eq!(quote_calibrated(kind, "gemm", &launches, 1e-3, None).unwrap(), 1e-3);
            assert_eq!(quote(sku, "gemm", &launches, 1e-3).unwrap(), 1e-3);
        }
        for sku in ["a10", "l4"] {
            assert_ne!(quote(sku, "gemm", &launches, 1e-3).unwrap(), 1e-3);
        }
    }

    #[test]
    fn catalog_parts_use_the_graph_without_a_live_profile() {
        let batch = [LaunchFeatureInput {
            work: Work { device_bytes: 1e6, flops: 1e9, kernels: 1.0, ..Work::default() },
            programs: 256, resident: 2, warps: 4.0, live_regs: 48.0,
            shared_bytes_cta: 16384, wave_slots: None,
        }];
        for sku in ["l4", "a10"] {
            let profile = NodeSiliconProfile::catalog(sku).unwrap();
            let predict = || quote(sku, "gemm", &batch, 1e-3).unwrap();
            let reference = PlanningContext::new(profile, None).run(predict);
            assert!((reference / 1e-3 - 1.0).abs() > 1e-6);
            assert!((predict() / reference - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn live_floor_reprices_bottlenecks_and_restores_outer_scope() {
        let catalog = NodeSiliconProfile::catalog("a10").unwrap();
        let (node, rejected) = NodeSiliconProfile::from_validated_probe(
            "a10", None, Some(&catalog), Some(0.5 * catalog.rates.dram_per_s),
            Some(1e12), None, Some(1e-6),
        ).unwrap();
        assert!(rejected.is_empty());
        assert_eq!(node.l2_reference(), Some(1e12));
        let batch = [LaunchFeatureInput {
            work: Work {
                device_bytes: catalog.rates.dram_per_s * 1e-3,
                flops: catalog.rates.tensor16_flops_per_s * 1.5e-3,
                l2_bytes: 1e9,
                ..Work::default()
            },
            programs: catalog.rates.sms.get().into(), resident: 1, warps: 4.0, live_regs: 0.0,
            shared_bytes_cta: 0, wave_slots: None,
        }];
        let rank = || rank_key("a10", "gemm", &batch, 1.5e-3).unwrap();
        let offline = rank();
        let scoped = PlanningContext::new(node.clone(), None);
        scoped.run(|| {
            let id = PlanningContext::cache_id();
            assert_ne!(id, 0);
            let at = rank();
            assert!(at >= 2.001e-3 && at > offline);
            assert_eq!(at, quote_calibrated("NVIDIA A10", "gemm", &batch, 1.5e-3, Some(&node)).unwrap());
            assert_eq!(PlanningContext::default().run(rank), offline);
            assert_eq!(PlanningContext::cache_id(), id);
            assert!(quote_calibrated("NVIDIA H100 80GB HBM3", "gemm", &batch, 1.5e-3, Some(&node)).is_err());
        });
        assert_eq!(PlanningContext::cache_id(), 0);
        assert_eq!(rank(), offline);
    }

    /// On every SKU the calibration names, a quote is finite and never less than the physics bound of its launches.
    #[test]
    fn quotes_are_no_less_than_physics() {
        let work = Work { device_bytes: 1e9, flops: 1e12, kernels: 1.0, ..Work::default() };
        let launch = LaunchFeatureInput { work, programs: 1024, resident: 2, warps: 8.0, live_regs: 0.0, shared_bytes_cta: 65536, wave_slots: None };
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
        let distinct = a + b + output;
        let repeated_l2 = a * 32.0 + b * 4.0 + output;
        repeated.work = Work { device_bytes: distinct, l2_bytes: repeated_l2, ..Work::default() };
        let (all, features) = extract_residual_features("h100", std::slice::from_ref(&repeated), None, None).unwrap();
        let mut tiled = repeated;
        tiled.work.compulsory_l2_bytes = distinct;
        let (compulsory, scored) = extract_residual_features("h100", std::slice::from_ref(&tiled), None, None).unwrap();
        assert!(compulsory < all);
        assert_eq!(features, scored);
        let q_tiled = quote("h100", "gemm", std::slice::from_ref(&tiled), compulsory).unwrap();
        assert!(q_tiled >= compulsory && q_tiled < all);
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
            wave_slots: None,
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
