//! Pure-Rust (`#![forbid(unsafe_code)]`, zero external dependencies) Layer 2 in-cell GBDT
//! residual model and canonical 23-feature dimensionless physics extractor for `ResidualCalibrator`.
//!
//! Design:
//! - Extracts 23 dimensionless hardware/workload ratios directly from pinned `nvgpu-lean` SKU
//!   facts and `rime-facts::Work` counters (explicitly excluding raw `ptxas` covariates, which
//!   degraded held-out regret in cross-validation).
//! - Trains a deterministic SplitMix64 bootstrap ensemble of L2-regularized histogram regression
//!   trees (best-first up to `max_leaf_nodes`, capped `max_depth`, `min_samples_leaf`) over
//!   centered log-residuals `ln(observed / physics) - layer1_bias`.
//! - Calibrates out-of-bag residual spread with split-conformal 80%/95% widening and clips member
//!   predictions within `[min_target - 0.5, max_target + 0.5]` so unseen configurations cannot blow
//!   up. Activated strictly inside calibrated `(sku, family)` cells with `>= min_cell_rows` rows.

use crate::FactsError;
use crate::bounds::{BoundsError, RatedResource, SkuBounds, SplitMix64, sample_variance};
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

/// Validates a canonical 23-element residual feature vector and extracts its unambiguous
/// `rime_priced` provenance (`1.0` -> `true`, `0.0` -> `false`), refusing malformed lengths,
/// non-finite values, or non-binary `rime_priced` entries.
pub fn features_indicate_rime_base(features: &[f64]) -> Result<bool, BoundsError> {
    if features.len() != RESIDUAL_FEATURE_COUNT {
        return Err(BoundsError::InvalidModel(format!(
            "residual features must have length {RESIDUAL_FEATURE_COUNT}, got {}",
            features.len()
        )));
    }
    if features.iter().any(|v| !v.is_finite()) {
        return Err(BoundsError::InvalidModel(
            "residual features must be finite".into(),
        ));
    }
    let flag = features[RIME_PRICED_FEATURE_IDX];
    if flag == 1.0 {
        Ok(true)
    } else if flag == 0.0 {
        Ok(false)
    } else {
        Err(BoundsError::InvalidModel(format!(
            "residual feature rime_priced (index {RIME_PRICED_FEATURE_IDX}) must be 0.0 or 1.0, got {flag}"
        )))
    }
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
}

/// Computes the `nvgpu-lean` physics runtime bound (seconds) and the canonical 23 dimensionless
/// residual features for a sequence of launches on a SKU.
pub fn extract_residual_features_from_facts(
    facts: &NvgpuLeanFacts,
    launches: &[LaunchFeatureInput],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    if launches.is_empty() {
        return Err(BoundsError::InvalidModel(
            "extract_residual_features requires at least one launch".into(),
        ));
    }
    let bounds = SkuBounds::from_facts(facts)?;
    let sms = f64::from(bounds.sms);
    let clock_hz = (bounds.clock_mhz as f64) * 1e6;
    let opt_res_per_s = |res: Option<&RatedResource>| -> Option<f64> {
        res.map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
            .filter(|&v| v.is_finite() && v > 0.0)
    };
    let req_res_per_s = |res: Option<&RatedResource>, label: &str| -> Result<f64, BoundsError> {
        opt_res_per_s(res).ok_or_else(|| {
            BoundsError::InvalidModel(format!("SKU {:?} missing positive {label} rate", facts.part))
        })
    };
    let dram_per_s = req_res_per_s(bounds.dram.as_ref(), "DRAM")?;
    let l2_per_s = opt_res_per_s(bounds.l2.as_ref());
    let shared_per_s = opt_res_per_s(bounds.l1.as_ref());
    let tensor16_flops_per_s = 2.0 * req_res_per_s(bounds.tensor_macs_16.as_ref(), "16-bit tensor")?;
    let tensor8_flops_per_s = opt_res_per_s(bounds.tensor_macs_8.as_ref()).map(|v| 2.0 * v);
    let tensor_tf32_flops_per_s = opt_res_per_s(bounds.tensor_macs_tf32.as_ref()).map(|v| 2.0 * v);
    let arch = facts
        .target_isa
        .as_deref()
        .and_then(crate::catalog::architecture_for);
    let arch_tensor_flops_per_s = |mode: &str| -> Option<f64> {
        let per_sm_clk = arch
            .as_ref()
            .and_then(|a| a.rates.tensor_rates.get(mode).copied())
            .filter(|&v| v > 0)?;
        Some((per_sm_clk as f64) * sms * clock_hz)
    };
    let nvfp4_flops_per_s = arch_tensor_flops_per_s("nvfp4");
    let nvfp4_k96_flops_per_s = arch_tensor_flops_per_s("nvfp4_k96");
    // Canonical exponential throughput uses `MUFU.EX2` when present (e.g. B300 interval 4 -> 32/clk),
    // falling back to `MUFU` (interval 8 -> 16/clk) via `NvgpuLeanFacts::exponentials_per_clock`.
    let exp_per_s = facts
        .exponentials_per_clock()
        .map(|per_sm_clk| per_sm_clk * sms * clock_hz)
        .filter(|&v| v.is_finite() && v > 0.0);
    let issue_ops_per_s =
        (bounds.issue.instances as f64 / bounds.issue.interval as f64) * 32.0 * clock_hz;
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
                facts.part
            ))
        })?;
        Ok(amt / r)
    };

    let mut term_sums = [0.0f64; 8];
    let mut lean_total = 0.0f64;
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

    for launch in launches {
        let w = &launch.work;
        let t_dram = demand_time(w.device_bytes, Some(dram_per_s), "device_bytes")?;
        let t_l2 = demand_time(w.l2_bytes, l2_per_s, "l2_bytes")?;
        let t_shared = demand_time(w.shared_bytes, shared_per_s, "shared_bytes")?;
        // Canonical Work tensor counters (`flops`, `tf32_flops`, `fp8_flops`, `nvfp4_flops`,
        // `nvfp4_k96_flops`) are distinct additive demands on the tensor unit (`work.rs:1302-1306`).
        let t_tensor16 = demand_time(w.flops, Some(tensor16_flops_per_s), "flops")?;
        let t_tf32 = demand_time(w.tf32_flops, tensor_tf32_flops_per_s, "tf32_flops")?;
        let t_fp8 = demand_time(w.fp8_flops, tensor8_flops_per_s, "fp8_flops")?;
        let t_nvfp4 = demand_time(w.nvfp4_flops, nvfp4_flops_per_s, "nvfp4_flops")?;
        let t_nvfp4_k96 =
            demand_time(w.nvfp4_k96_flops, nvfp4_k96_flops_per_s, "nvfp4_k96_flops")?;
        let t_tensor_narrow = t_fp8 + t_nvfp4 + t_nvfp4_k96;
        let t_tensor_total = t_tensor16 + t_tensor_narrow + t_tf32;
        let t_mufu = demand_time(w.exponentials, exp_per_s, "exponentials")?;

        let _ = check_nonneg(w.operations, "operations")?;
        let _ = check_nonneg(w.conversions, "conversions")?;
        let _ = check_nonneg(w.integer_operations, "integer_operations")?;
        let _ = check_nonneg(w.integer_multiply_adds, "integer_multiply_adds")?;
        let _ = check_nonneg(w.shuffles, "shuffles")?;
        let _ = check_nonneg(w.control, "control")?;
        let _ = check_nonneg(w.issue_excess, "issue_excess")?;
        let issued = w.scalars().issued().max(0.0);
        let t_issue = demand_time(issued, Some(issue_ops_per_s), "issued")?;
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
        let resident = launch.resident.max(1);
        let slots = sms * (resident as f64);
        let waves = programs / slots;
        let tail = if waves > 0.0 {
            waves.ceil() / waves
        } else {
            1.0
        };
        let launch_bound = [t_dram, t_l2, t_shared, t_tensor_total, t_mufu, t_issue]
            .into_iter()
            .fold(0.0f64, f64::max);
        lean_total += launch_bound * tail + kernel_gap_s;

        for i in 0..8 {
            term_sums[i] += terms[i];
        }
        max_waves = max_waves.max(waves);
        max_tail = max_tail.max(tail);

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
        let resident_f = resident as f64;
        let threads = warps * 32.0;
        let occ_threads = (resident_f * threads) / threads_per_sm;
        let regs_pressure = if threads > 0.0 {
            (live_regs * threads * resident_f) / regs_per_sm
        } else {
            0.0
        };
        let regs_per_thread = live_regs / 255.0;
        let smem_pressure = ((launch.shared_bytes_cta as f64) * resident_f) / smem_per_sm;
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
    let balance = tensor16_flops_per_s / dram_per_s;
    let clock_ratio = match sm_clock_mhz {
        Some(mhz) if mhz.is_finite() && mhz > 0.0 => (mhz * 1e6) / clock_hz,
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
    Ok((lean_total, features))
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
            || !(2..=255).contains(&self.max_bins)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.learning_rate > 1.0
            || !self.l2_regularization.is_finite()
            || self.l2_regularization < 0.0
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
    weights: &[u32],
    cfg: &GbdtConfig,
) -> Option<(usize, usize, f64, f64)> {
    if leaf.depth >= cfg.max_depth || leaf.rows.len() < 4 {
        return None;
    }
    let lambda = cfg.l2_regularization;
    let parent_score = (leaf.sum_g * leaf.sum_g) / (leaf.sum_h + lambda);
    let min_h = cfg.min_samples_leaf as f64;
    let mut best: Option<(usize, usize, f64, f64)> = None;

    for f in 0..data.dim {
        let cuts = &data.thresholds[f];
        if cuts.is_empty() {
            continue;
        }
        let mut hist_g = [0.0f64; 256];
        let mut hist_h = [0.0f64; 256];
        let mut hist_u = [0usize; 256];
        for &r in &leaf.rows {
            let b = usize::from(data.bins[r * data.dim + f]);
            let w = f64::from(weights[r]);
            hist_g[b] += w * grads[r];
            hist_h[b] += w;
            hist_u[b] += 1;
        }
        let mut left_g = 0.0f64;
        let mut left_h = 0.0f64;
        let mut left_u = 0usize;
        let total_u = leaf.rows.len();
        for (b, &cut) in cuts.iter().enumerate() {
            left_g += hist_g[b];
            left_h += hist_h[b];
            left_u += hist_u[b];
            let right_h = leaf.sum_h - left_h;
            let right_u = total_u - left_u;
            if left_h < min_h || right_h < min_h || left_u < 2 || right_u < 2 {
                continue;
            }
            let right_g = leaf.sum_g - left_g;
            let gain = 0.5
                * ((left_g * left_g) / (left_h + lambda)
                    + (right_g * right_g) / (right_h + lambda)
                    - parent_score);
            if gain > 1e-12 && best.is_none_or(|(_, _, _, bg)| gain > bg) {
                best = Some((f, b, cut, gain));
            }
        }
    }
    best
}

fn fit_one_tree(
    data: &BinnedDataset,
    grads: &[f64],
    weights: &[u32],
    in_bag_rows: &[usize],
    cfg: &GbdtConfig,
) -> Option<RegressionTree> {
    let mut root_g = 0.0f64;
    let mut root_h = 0.0f64;
    for &r in in_bag_rows {
        let w = f64::from(weights[r]);
        root_g += w * grads[r];
        root_h += w;
    }
    if root_h <= 0.0 {
        return None;
    }
    let lambda = cfg.l2_regularization;
    let leaf_val = |g: f64, h: f64| -cfg.learning_rate * g / (h + lambda);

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
        best_split: None,
    };
    root_leaf.best_split = find_best_split(data, &root_leaf, grads, weights, cfg);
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
        let mut lg = 0.0f64;
        let mut lh = 0.0f64;
        for r in leaf.rows {
            if usize::from(data.bins[r * data.dim + split.feature]) <= split.bin {
                let w = f64::from(weights[r]);
                lg += w * grads[r];
                lh += w;
                left_rows.push(r);
            } else {
                right_rows.push(r);
            }
        }
        let rg = leaf.sum_g - lg;
        let rh = leaf.sum_h - lh;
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
            best_split: None,
        };
        left_leaf.best_split = find_best_split(data, &left_leaf, grads, weights, cfg);
        let mut right_leaf = ActiveLeaf {
            node_idx: right_idx,
            depth: leaf.depth + 1,
            rows: right_rows,
            sum_g: rg,
            sum_h: rh,
            best_split: None,
        };
        right_leaf.best_split = find_best_split(data, &right_leaf, grads, weights, cfg);
        leaves.push(left_leaf);
        leaves.push(right_leaf);
    }

    if !did_split {
        return None;
    }
    Some(RegressionTree { nodes })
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
    /// Validates an explicit/deserialized `GbdtEnsemble`.
    pub fn from_parts(
        feature_dim: usize,
        oob_var: f64,
        min_target: f64,
        max_target: f64,
        members: Vec<GbdtMember>,
    ) -> Result<Self, BoundsError> {
        if feature_dim == 0
            || feature_dim > usize::from(u16::MAX)
            || !oob_var.is_finite()
            || oob_var < 0.0
            || !min_target.is_finite()
            || !max_target.is_finite()
            || min_target > max_target
            || members.is_empty()
        {
            return Err(BoundsError::InvalidModel(
                "invalid GbdtEnsemble parameters".into(),
            ));
        }
        for member in &members {
            member.validate(feature_dim)?;
        }
        Ok(Self {
            feature_dim,
            oob_var,
            min_target,
            max_target,
            members,
        })
    }

    /// Fits a deterministic bootstrap ensemble of L2-regularized histogram regression trees with
    /// split-conformal OOB spread calibration.
    pub fn fit(
        features: &[Vec<f64>],
        targets: &[f64],
        cfg: &GbdtConfig,
    ) -> Result<Self, BoundsError> {
        cfg.validate()?;
        if features.is_empty() || features.len() != targets.len() {
            return Err(BoundsError::InvalidModel(
                "GBDT fit requires non-empty aligned features and targets".into(),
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

        let data = BinnedDataset::build(features, cfg.max_bins);
        let n = data.n;
        let mut members = Vec::with_capacity(cfg.num_members);
        let mut oob_residuals = Vec::new();
        let mut in_sample_residuals = Vec::new();

        for m in 0..cfg.num_members {
            let mut rng = SplitMix64::new(
                cfg.seed ^ (m as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let mut weights = vec![0u32; n];
            for _ in 0..n {
                let idx = (rng.next_u64() as usize) % n;
                weights[idx] += 1;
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
            let mut trees = Vec::new();

            for _ in 0..cfg.max_trees {
                for &i in &in_bag {
                    grads[i] = preds[i] - targets[i];
                }
                let Some(tree) = fit_one_tree(&data, &grads, &weights, &in_bag, cfg) else {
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

    /// Evaluates clipped ensemble mean and predictive log-variance `(mean, epistemic_var + oob_var)`.
    pub fn predict_mean_and_var(&self, features: &[f64]) -> Result<(f64, f64), BoundsError> {
        if features.len() != self.feature_dim || features.iter().any(|v| !v.is_finite()) {
            return Err(BoundsError::InvalidModel(format!(
                "expected {} finite features, got {}",
                self.feature_dim,
                features.len()
            )));
        }
        let lo = self.min_target - 0.5;
        let hi = self.max_target + 0.5;
        let mut preds = Vec::with_capacity(self.members.len());
        for member in &self.members {
            preds.push(member.predict(features).clamp(lo, hi));
        }
        let mean = preds.iter().sum::<f64>() / (preds.len() as f64);
        let epistemic_var = sample_variance(preds.iter().copied());
        Ok((mean, (epistemic_var + self.oob_var).max(0.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        };
        assert!(extract_residual_features("a100-80", &[fp8_work], None, None).is_err());
        let fp4_work = LaunchFeatureInput {
            work: Work { nvfp4_flops: 1.0e12, ..Work::default() },
            programs: 132,
            resident: 1,
            warps: 4.0,
            live_regs: 32.0,
            shared_bytes_cta: 0,
        };
        assert!(extract_residual_features("h100", &[fp4_work], None, None).is_err());
        let k96_work = LaunchFeatureInput {
            work: Work { nvfp4_k96_flops: 1.0e12, ..Work::default() },
            programs: 148,
            resident: 1,
            warps: 4.0,
            live_regs: 32.0,
            shared_bytes_cta: 0,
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
        };
        let narrow_high_res = LaunchFeatureInput {
            work: Work { device_bytes: 1.0e8, ..Work::default() },
            programs: 148 * 8,
            resident: 8,
            warps: 4.0,        // 128 threads * 8 resident = 1024/2048 = 0.5 occupancy
            live_regs: 32.0,   // 32 * 128 * 8 / 65536 = 0.5 reg pressure
            shared_bytes_cta: 8_000, // 8_000 * 8 = 64_000 / smem_per_sm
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
}
