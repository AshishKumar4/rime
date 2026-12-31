//! Compact, physics-bounded pure-Rust Graph/Schedule IR neural ranker (`rime_facts::neural_ranker`).
//!
//! Architecture & invariants:
//! - `#![forbid(unsafe_code)]`, zero external ML dependencies, 100% deterministic SplitMix64
//!   initialization and training.
//! - Shared checked dimension/allocation layout ([`checked_ranker_layout`]) used identically by
//!   training and deserialization with zero arbitrary depth/width caps.
//! - Allocation-minimal streaming inference ([`GraphScheduleRanker::predict_log_residual`]) with
//!   ZERO backprop cache allocation; training lives in `train.rs` and streams one group at a time
//!   using exact shifted `log_softmax` (no probability clipping).
//! - Strictly physics-bounded residual head: `delta = bound * tanh(raw / bound)` so out-of-range
//!   or unseen subgraphs never explode, overflow, or emit NaN/Inf on finite inputs.

mod train;

use crate::bounds::{BoundsError, SplitMix64};
use crate::gbdt::{LaunchFeatureView, RESIDUAL_FEATURE_COUNT};
use crate::nvgpu_lean::NvgpuLeanFacts;

pub(crate) const RMS_EPS: f64 = 1e-6;

/// Canonical binary wire magic for [`GraphScheduleRanker::to_bytes`] / [`GraphScheduleRanker::from_bytes`].
const RANKER_BYTES_MAGIC: [u8; 8] = *b"rimerk1\0";
/// Fixed binary header size: 8-byte magic + 4 × `u64` dims + `f64` `max_abs_log_residual`.
const RANKER_HEADER_BYTES: usize = 8 + 4 * 8 + 8;

/// Node feature width produced by [`schedule_graph_from_launches`].
pub const LAUNCH_NODE_FEATURE_DIM: usize = RESIDUAL_FEATURE_COUNT;
/// Global feature width produced by [`schedule_graph_from_launches`].
pub const LAUNCH_GLOBAL_FEATURE_DIM: usize = RESIDUAL_FEATURE_COUNT;

/// Reusable scratch buffers eliminating per-candidate allocations when scoring or ranking multiple
/// [`ScheduleGraph`]s with [`GraphScheduleRanker::predict_log_residual_with_scratch`].
#[derive(Debug, Clone, Default)]
pub struct RankerScratch {
    in_deg: Vec<usize>,
    out_deg: Vec<usize>,
    cur: Vec<f64>,
    next: Vec<f64>,
    m_in: Vec<f64>,
    m_out: Vec<f64>,
    tmp_pre: Vec<f64>,
    tmp_res: Vec<f64>,
    p_mean: Vec<f64>,
    p_attn: Vec<f64>,
    p_max: Vec<f64>,
    logits: Vec<f64>,
    pooled: Vec<f64>,
}

/// Converts a slice of hardware launches + dependency edges on `facts` into `(lean_seconds, ScheduleGraph)`
/// where every node holds its canonical 23-dim physics features and `global_features` holds the
/// combined 23-dim schedule features.
pub fn schedule_graph_from_launches<T: LaunchFeatureView>(
    facts: &NvgpuLeanFacts,
    launches: &[T],
    edges: &[(usize, usize)],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, ScheduleGraph), BoundsError> {
    let n = launches.len();
    for (idx, &(src, dst)) in edges.iter().enumerate() {
        if src >= n || dst >= n {
            return Err(BoundsError::InvalidModel(format!(
                "launch graph edge {idx} ({src} -> {dst}) out of range for {n} launches"
            )));
        }
    }
    let (lean_seconds, global_arr) =
        crate::gbdt::launch_features_from(facts, launches, rime_seconds, sm_clock_mhz)?;
    let mut node_features = Vec::with_capacity(n);
    for launch in launches {
        let (_, node_arr) = crate::gbdt::launch_features_from(
            facts,
            std::slice::from_ref(launch),
            None,
            sm_clock_mhz,
        )?;
        node_features.push(node_arr.to_vec());
    }
    Ok((
        lean_seconds,
        ScheduleGraph {
            node_features,
            edges: edges.to_vec(),
            global_features: global_arr.to_vec(),
        },
    ))
}

/// One directed Graph/Schedule IR instance consumed by [`GraphScheduleRanker`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScheduleGraph {
    /// Per-node dimensionless feature vectors (all same width `node_dim >= 1`).
    pub node_features: Vec<Vec<f64>>,
    /// Directed dependency edges `(src, dst)` with `src < V && dst < V`.
    pub edges: Vec<(usize, usize)>,
    /// Optional graph-level context features (width `global_dim`).
    pub global_features: Vec<f64>,
}

/// One labeled training sample for [`GraphScheduleRanker::fit_listwise`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankedGraphExample {
    pub graph: ScheduleGraph,
    /// Known physics log-runtime baseline `ln(physics_seconds)` (used to rank total predicted
    /// log-runtime `base_log_seconds + delta` within each workload group).
    pub base_log_seconds: f64,
    /// Target log-residual `ln(observed_seconds / physics_seconds)`.
    pub target_log_residual: f64,
    /// Optional workload/shape group id for within-group listwise Plackett-Luce ranking loss.
    pub group_id: Option<String>,
}

/// Hyperparameters for [`GraphScheduleRanker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuralRankerConfig {
    pub hidden_dim: usize,
    pub num_mp_layers: usize,
    /// Strict symmetric log-residual output bound (`delta in (-bound, +bound)`).
    pub max_abs_log_residual: f64,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub epochs: usize,
    /// Weight on within-group Plackett-Luce listwise ranking loss alongside L2 MSE (`>= 0.0`).
    pub listwise_weight: f64,
    /// Softmax temperature `tau > 0` for listwise Plackett-Luce over log-runtimes.
    pub listwise_temperature: f64,
    pub seed: u64,
}

impl Default for NeuralRankerConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 64,
            num_mp_layers: 2,
            max_abs_log_residual: 1.5,
            learning_rate: 3e-3,
            weight_decay: 1e-4,
            epochs: 120,
            listwise_weight: 1.0,
            listwise_temperature: 0.25,
            seed: 0,
        }
    }
}

impl NeuralRankerConfig {
    pub fn validate(&self) -> Result<(), BoundsError> {
        if self.hidden_dim == 0
            || !self.max_abs_log_residual.is_finite()
            || self.max_abs_log_residual <= 0.0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
            || !self.listwise_weight.is_finite()
            || self.listwise_weight < 0.0
            || !self.listwise_temperature.is_finite()
            || self.listwise_temperature <= 0.0
        {
            return Err(BoundsError::InvalidModel(
                "invalid NeuralRankerConfig hyperparameters".into(),
            ));
        }
        Ok(())
    }
}

/// Checked exact dimension layout shared by both construction/training and deserialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RankerLayout {
    pub(crate) w_in_len: usize,
    pub(crate) layer_mat_len: usize,
    pub(crate) pool_dim: usize,
    pub(crate) w_head_len: usize,
    pub(crate) total_params: usize,
}

pub(crate) fn checked_ranker_layout(
    node_dim: usize,
    global_dim: usize,
    hidden_dim: usize,
    num_mp_layers: usize,
) -> Result<RankerLayout, BoundsError> {
    if node_dim == 0 || hidden_dim == 0 {
        return Err(BoundsError::InvalidModel(
            "GraphScheduleRanker requires node_dim >= 1 and hidden_dim >= 1".into(),
        ));
    }
    let overflow = || {
        BoundsError::InvalidModel("GraphScheduleRanker dimensions overflow allocation size".into())
    };
    let w_in_len = hidden_dim.checked_mul(node_dim).ok_or_else(overflow)?;
    let layer_mat_len = hidden_dim.checked_mul(hidden_dim).ok_or_else(overflow)?;
    let three_h = hidden_dim.checked_mul(3).ok_or_else(overflow)?;
    let pool_dim = three_h.checked_add(global_dim).ok_or_else(overflow)?;
    let w_head_len = hidden_dim.checked_mul(pool_dim).ok_or_else(overflow)?;
    let per_layer = layer_mat_len
        .checked_mul(3)
        .and_then(|v| v.checked_add(hidden_dim))
        .and_then(|v| v.checked_add(hidden_dim))
        .ok_or_else(overflow)?;
    let mp_total = per_layer.checked_mul(num_mp_layers).ok_or_else(overflow)?;
    let total_params = w_in_len
        .checked_add(hidden_dim)
        .and_then(|v| v.checked_add(mp_total))
        .and_then(|v| v.checked_add(hidden_dim))
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_add(w_head_len))
        .and_then(|v| v.checked_add(hidden_dim))
        .and_then(|v| v.checked_add(hidden_dim))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(overflow)?;
    let total_bytes = total_params
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(overflow)?;
    if total_bytes > isize::MAX as usize {
        return Err(overflow());
    }
    Ok(RankerLayout {
        w_in_len,
        layer_mat_len,
        pool_dim,
        w_head_len,
        total_params,
    })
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

#[inline]
pub(crate) fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

#[inline]
pub(crate) fn silu_deriv(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
pub(crate) fn inv_rms_scaled(vec: &[f64]) -> f64 {
    let h = vec.len();
    let mut max_abs = 0.0f64;
    for &val in vec {
        max_abs = max_abs.max(val.abs());
    }
    if max_abs > 0.0 {
        let inv_s = 1.0 / max_abs;
        let mut sq_sum = 0.0;
        for &val in vec {
            let scaled = val * inv_s;
            sq_sum += scaled * scaled;
        }
        inv_s / ((sq_sum / (h as f64)) + RMS_EPS * inv_s * inv_s).sqrt()
    } else {
        1.0 / RMS_EPS.sqrt()
    }
}

pub(crate) fn matvec(w: &[f64], rows: usize, cols: usize, x: &[f64], b: &[f64], out: &mut [f64]) {
    for r in 0..rows {
        let base = r * cols;
        let mut s = b[r];
        for c in 0..cols {
            s += w[base + c] * x[c];
        }
        out[r] = s;
    }
}

pub(crate) fn matvec_add(w: &[f64], rows: usize, cols: usize, x: &[f64], out: &mut [f64]) {
    for (r, slot) in out.iter_mut().enumerate().take(rows) {
        let base = r * cols;
        let mut s = *slot;
        for c in 0..cols {
            s += w[base + c] * x[c];
        }
        *slot = s;
    }
}

/// One bidirectional residual message-passing layer (`H -> H`) with RMSNorm.
#[derive(Debug, Clone, PartialEq)]
pub struct MpLayerWeights {
    pub w_self: Vec<f64>,
    pub w_in_msg: Vec<f64>,
    pub w_out_msg: Vec<f64>,
    pub bias: Vec<f64>,
    pub rms_gamma: Vec<f64>,
}

/// Compact physics-bounded Graph/Schedule IR neural residual ranker.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphScheduleRanker {
    pub node_dim: usize,
    pub global_dim: usize,
    pub hidden_dim: usize,
    pub max_abs_log_residual: f64,
    pub w_in: Vec<f64>,
    pub b_in: Vec<f64>,
    pub mp_layers: Vec<MpLayerWeights>,
    pub w_attn: Vec<f64>,
    pub b_attn: f64,
    pub w_head: Vec<f64>,
    pub b_head: Vec<f64>,
    pub w_out: Vec<f64>,
    pub b_out: f64,
}

fn init_matrix(rng: &mut SplitMix64, len: usize, fan_in: usize) -> Vec<f64> {
    let limit = (6.0 / (fan_in.max(1) as f64)).sqrt() * 0.5;
    let mut out = Vec::with_capacity(len);
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
    for _ in 0..len {
        let u = ((rng.next_u64() >> 11) as f64) * INV_2_53;
        out.push((2.0 * u - 1.0) * limit);
    }
    out
}

impl GraphScheduleRanker {
    /// Initializes deterministic weights for `(node_dim, global_dim, cfg)`.
    pub fn new_random(
        node_dim: usize,
        global_dim: usize,
        cfg: &NeuralRankerConfig,
    ) -> Result<Self, BoundsError> {
        cfg.validate()?;
        let layout = checked_ranker_layout(node_dim, global_dim, cfg.hidden_dim, cfg.num_mp_layers)?;
        let h = cfg.hidden_dim;
        let mut rng = SplitMix64::new(cfg.seed ^ 0xA076_1D64_78BD_642F);
        let w_in = init_matrix(&mut rng, layout.w_in_len, node_dim);
        let b_in = vec![0.0; h];
        let mut mp_layers = Vec::with_capacity(cfg.num_mp_layers);
        for _ in 0..cfg.num_mp_layers {
            mp_layers.push(MpLayerWeights {
                w_self: init_matrix(&mut rng, layout.layer_mat_len, 3 * h),
                w_in_msg: init_matrix(&mut rng, layout.layer_mat_len, 3 * h),
                w_out_msg: init_matrix(&mut rng, layout.layer_mat_len, 3 * h),
                bias: vec![0.0; h],
                rms_gamma: vec![1.0; h],
            });
        }
        let w_attn = init_matrix(&mut rng, h, h);
        let w_head = init_matrix(&mut rng, layout.w_head_len, layout.pool_dim);
        let b_head = vec![0.0; h];
        let w_out = init_matrix(&mut rng, h, h);
        Ok(Self {
            node_dim,
            global_dim,
            hidden_dim: h,
            max_abs_log_residual: cfg.max_abs_log_residual,
            w_in,
            b_in,
            mp_layers,
            w_attn,
            b_attn: 0.0,
            w_head,
            b_head,
            w_out,
            b_out: 0.0,
        })
    }

    /// Total number of scalar trainable parameters.
    pub fn param_count(&self) -> usize {
        let mp_params: usize = self
            .mp_layers
            .iter()
            .map(|l| {
                l.w_self.len()
                    + l.w_in_msg.len()
                    + l.w_out_msg.len()
                    + l.bias.len()
                    + l.rms_gamma.len()
            })
            .sum();
        self.w_in.len()
            + self.b_in.len()
            + mp_params
            + self.w_attn.len()
            + 1
            + self.w_head.len()
            + self.b_head.len()
            + self.w_out.len()
            + 1
    }

    /// Validates parameter dimensions and finiteness using the exact same checked layout as
    /// construction/training.
    pub fn validate(&self) -> Result<(), BoundsError> {
        if !self.max_abs_log_residual.is_finite() || self.max_abs_log_residual <= 0.0 {
            return Err(BoundsError::InvalidModel(
                "GraphScheduleRanker max_abs_log_residual must be positive and finite".into(),
            ));
        }
        let layout = checked_ranker_layout(
            self.node_dim,
            self.global_dim,
            self.hidden_dim,
            self.mp_layers.len(),
        )?;
        let h = self.hidden_dim;
        let check = |v: &[f64], expected: usize, label: &str| -> Result<(), BoundsError> {
            if v.len() != expected || v.iter().any(|x| !x.is_finite()) {
                return Err(BoundsError::InvalidModel(format!(
                    "GraphScheduleRanker.{label} expected {expected} finite weights, got {}",
                    v.len()
                )));
            }
            Ok(())
        };
        check(&self.w_in, layout.w_in_len, "w_in")?;
        check(&self.b_in, h, "b_in")?;
        for (idx, l) in self.mp_layers.iter().enumerate() {
            check(&l.w_self, layout.layer_mat_len, &format!("mp[{idx}].w_self"))?;
            check(&l.w_in_msg, layout.layer_mat_len, &format!("mp[{idx}].w_in_msg"))?;
            check(&l.w_out_msg, layout.layer_mat_len, &format!("mp[{idx}].w_out_msg"))?;
            check(&l.bias, h, &format!("mp[{idx}].bias"))?;
            check(&l.rms_gamma, h, &format!("mp[{idx}].rms_gamma"))?;
        }
        check(&self.w_attn, h, "w_attn")?;
        if !self.b_attn.is_finite() || !self.b_out.is_finite() {
            return Err(BoundsError::InvalidModel(
                "GraphScheduleRanker scalar biases must be finite".into(),
            ));
        }
        check(&self.w_head, layout.w_head_len, "w_head")?;
        check(&self.b_head, h, "b_head")?;
        check(&self.w_out, h, "w_out")?;
        if self.param_count() != layout.total_params {
            return Err(BoundsError::InvalidModel(format!(
                "GraphScheduleRanker param_count {} disagrees with layout {}",
                self.param_count(),
                layout.total_params
            )));
        }
        Ok(())
    }

    pub fn validate_graph(&self, graph: &ScheduleGraph) -> Result<(), BoundsError> {
        let v = graph.node_features.len();
        if v == 0 {
            return Err(BoundsError::InvalidModel(
                "ScheduleGraph must contain at least one node".into(),
            ));
        }
        for (idx, nf) in graph.node_features.iter().enumerate() {
            if nf.len() != self.node_dim || nf.iter().any(|x| !x.is_finite()) {
                return Err(BoundsError::InvalidModel(format!(
                    "ScheduleGraph node {idx} expected {} finite features, got {}",
                    self.node_dim,
                    nf.len()
                )));
            }
        }
        for (idx, &(src, dst)) in graph.edges.iter().enumerate() {
            if src >= v || dst >= v {
                return Err(BoundsError::InvalidModel(format!(
                    "ScheduleGraph edge {idx} ({src} -> {dst}) out of range for {v} nodes"
                )));
            }
        }
        if graph.global_features.len() != self.global_dim
            || graph.global_features.iter().any(|x| !x.is_finite())
        {
            return Err(BoundsError::InvalidModel(format!(
                "ScheduleGraph expected {} finite global features, got {}",
                self.global_dim,
                graph.global_features.len()
            )));
        }
        Ok(())
    }

    /// Allocation-minimal streaming forward pass for inference (allocates zero reverse-mode AD
    /// caches; reuses two flat `V * H` ping-pong buffers across all message-passing layers).
    pub fn predict_log_residual(&self, graph: &ScheduleGraph) -> Result<f64, BoundsError> {
        let mut scratch = RankerScratch::default();
        self.predict_log_residual_with_scratch(graph, &mut scratch)
    }

    /// Streaming forward pass reusing `scratch` across repeated calls with bit-identical IEEE f64
    /// output to [`Self::predict_log_residual`].
    pub fn predict_log_residual_with_scratch(
        &self,
        graph: &ScheduleGraph,
        scratch: &mut RankerScratch,
    ) -> Result<f64, BoundsError> {
        self.validate_graph(graph)?;
        let v = graph.node_features.len();
        let h = self.hidden_dim;
        let vh = v
            .checked_mul(h)
            .ok_or_else(|| BoundsError::InvalidModel("graph buffer size overflow".into()))?;
        let pool_dim = h
            .checked_mul(3)
            .and_then(|t| t.checked_add(self.global_dim))
            .ok_or_else(|| BoundsError::InvalidModel("graph pool buffer size overflow".into()))?;

        scratch.in_deg.clear();
        scratch.in_deg.resize(v, 0);
        scratch.out_deg.clear();
        scratch.out_deg.resize(v, 0);
        for &(src, dst) in &graph.edges {
            scratch.out_deg[src] += 1;
            scratch.in_deg[dst] += 1;
        }

        scratch.cur.resize(vh, 0.0);
        scratch.next.resize(vh, 0.0);
        scratch.tmp_pre.resize(h, 0.0);
        scratch.tmp_res.resize(h, 0.0);

        for (i, nf) in graph.node_features.iter().enumerate() {
            let dst_slice = &mut scratch.cur[i * h..(i + 1) * h];
            matvec(&self.w_in, h, self.node_dim, nf, &self.b_in, dst_slice);
            for slot in dst_slice.iter_mut() {
                *slot = silu(*slot);
            }
        }

        if !self.mp_layers.is_empty() {
            scratch.m_in.resize(vh, 0.0);
            scratch.m_out.resize(vh, 0.0);
            for layer in &self.mp_layers {
                scratch.m_in[..vh].fill(0.0);
                scratch.m_out[..vh].fill(0.0);
                for &(src, dst) in &graph.edges {
                    let inv_in = 1.0 / (scratch.in_deg[dst] as f64);
                    let inv_out = 1.0 / (scratch.out_deg[src] as f64);
                    let s_off = src * h;
                    let d_off = dst * h;
                    for j in 0..h {
                        scratch.m_in[d_off + j] += scratch.cur[s_off + j] * inv_in;
                        scratch.m_out[s_off + j] += scratch.cur[d_off + j] * inv_out;
                    }
                }
                for i in 0..v {
                    let off = i * h;
                    let cur_i = &scratch.cur[off..off + h];
                    matvec(
                        &layer.w_self,
                        h,
                        h,
                        cur_i,
                        &layer.bias,
                        &mut scratch.tmp_pre[..h],
                    );
                    matvec_add(
                        &layer.w_in_msg,
                        h,
                        h,
                        &scratch.m_in[off..off + h],
                        &mut scratch.tmp_pre[..h],
                    );
                    matvec_add(
                        &layer.w_out_msg,
                        h,
                        h,
                        &scratch.m_out[off..off + h],
                        &mut scratch.tmp_pre[..h],
                    );
                    for j in 0..h {
                        scratch.tmp_res[j] = cur_i[j] + silu(scratch.tmp_pre[j]);
                    }
                    let ir = inv_rms_scaled(&scratch.tmp_res[..h]);
                    let dst_i = &mut scratch.next[off..off + h];
                    for j in 0..h {
                        dst_i[j] = layer.rms_gamma[j] * scratch.tmp_res[j] * ir;
                    }
                }
                std::mem::swap(&mut scratch.cur, &mut scratch.next);
            }
        }

        scratch.p_mean.clear();
        scratch.p_mean.resize(h, 0.0);
        let inv_v = 1.0 / (v as f64);
        scratch.logits.clear();
        scratch.logits.reserve(v);
        let mut max_logit = f64::NEG_INFINITY;
        for i in 0..v {
            let row = &scratch.cur[i * h..(i + 1) * h];
            let mut l = self.b_attn;
            for j in 0..h {
                scratch.p_mean[j] += row[j] * inv_v;
                l += self.w_attn[j] * row[j];
            }
            max_logit = max_logit.max(l);
            scratch.logits.push(l);
        }
        let mut sum_exp = 0.0;
        for l in &mut scratch.logits {
            *l = (*l - max_logit).exp();
            sum_exp += *l;
        }
        scratch.p_attn.clear();
        scratch.p_attn.resize(h, 0.0);
        scratch.p_max.clear();
        scratch.p_max.resize(h, f64::NEG_INFINITY);
        for (i, &ew) in scratch.logits.iter().enumerate() {
            let a = ew / sum_exp;
            let row = &scratch.cur[i * h..(i + 1) * h];
            for j in 0..h {
                let val = row[j];
                scratch.p_attn[j] += a * val;
                if val > scratch.p_max[j] {
                    scratch.p_max[j] = val;
                }
            }
        }

        scratch.pooled.clear();
        scratch.pooled.reserve(pool_dim);
        scratch.pooled.extend_from_slice(&scratch.p_mean[..h]);
        scratch.pooled.extend_from_slice(&scratch.p_attn[..h]);
        scratch.pooled.extend_from_slice(&scratch.p_max[..h]);
        scratch.pooled.extend_from_slice(&graph.global_features);

        matvec(
            &self.w_head,
            h,
            pool_dim,
            &scratch.pooled,
            &self.b_head,
            &mut scratch.tmp_pre[..h],
        );
        let mut raw = self.b_out;
        for j in 0..h {
            raw += self.w_out[j] * silu(scratch.tmp_pre[j]);
        }
        Ok(self.max_abs_log_residual * (raw / self.max_abs_log_residual).tanh())
    }

    /// Scores and ranks a candidate decision group `[(graph, base_log_seconds)]` reusing one
    /// [`RankerScratch`]. Returns `(candidate_index, predicted_log_seconds, log_residual)` sorted
    /// ascending by `predicted_log_seconds` (fastest first) with stable index tie-breaking.
    pub fn rank_candidates(
        &self,
        candidates: &[(ScheduleGraph, f64)],
    ) -> Result<Vec<(usize, f64, f64)>, BoundsError> {
        let refs: Vec<(&ScheduleGraph, f64)> = candidates.iter().map(|(g, b)| (g, *b)).collect();
        self.rank_candidate_refs(&refs)
    }

    /// Borrowed variant of [`Self::rank_candidates`] avoiding graph clones in Rust planners.
    pub fn rank_candidate_refs(
        &self,
        candidates: &[(&ScheduleGraph, f64)],
    ) -> Result<Vec<(usize, f64, f64)>, BoundsError> {
        if candidates.is_empty() {
            return Err(BoundsError::InvalidModel(
                "rank_candidates requires at least one candidate".into(),
            ));
        }
        let mut scratch = RankerScratch::default();
        let mut scored = Vec::with_capacity(candidates.len());
        for (idx, &(graph, base_log_seconds)) in candidates.iter().enumerate() {
            if !base_log_seconds.is_finite() {
                return Err(BoundsError::InvalidModel(format!(
                    "rank_candidates candidate {idx} base_log_seconds must be finite, got {base_log_seconds}"
                )));
            }
            let delta = self.predict_log_residual_with_scratch(graph, &mut scratch)?;
            let total = base_log_seconds + delta;
            if !total.is_finite() {
                return Err(BoundsError::InvalidModel(format!(
                    "rank_candidates candidate {idx} predicted log_seconds overflowed"
                )));
            }
            scored.push((idx, total, delta));
        }
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Ok(scored)
    }

    /// Canonical binary encoding (`rimerk1\0`) of all dimensions and finite weights; exact
    /// round-trip counterpart of [`Self::from_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        let total_params = self.param_count();
        let mut out = Vec::with_capacity(RANKER_HEADER_BYTES + total_params * 8);
        out.extend_from_slice(&RANKER_BYTES_MAGIC);
        out.extend_from_slice(&(self.node_dim as u64).to_le_bytes());
        out.extend_from_slice(&(self.global_dim as u64).to_le_bytes());
        out.extend_from_slice(&(self.hidden_dim as u64).to_le_bytes());
        out.extend_from_slice(&(self.mp_layers.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.max_abs_log_residual.to_le_bytes());
        let push_slice = |buf: &mut Vec<u8>, xs: &[f64]| {
            for &x in xs {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };
        push_slice(&mut out, &self.w_in);
        push_slice(&mut out, &self.b_in);
        for l in &self.mp_layers {
            push_slice(&mut out, &l.w_self);
            push_slice(&mut out, &l.w_in_msg);
            push_slice(&mut out, &l.w_out_msg);
            push_slice(&mut out, &l.bias);
            push_slice(&mut out, &l.rms_gamma);
        }
        push_slice(&mut out, &self.w_attn);
        out.extend_from_slice(&self.b_attn.to_le_bytes());
        push_slice(&mut out, &self.w_head);
        push_slice(&mut out, &self.b_head);
        push_slice(&mut out, &self.w_out);
        out.extend_from_slice(&self.b_out.to_le_bytes());
        out
    }

    /// Decodes and validates a [`GraphScheduleRanker`] produced by [`Self::to_bytes`], checking
    /// exact byte length against [`checked_ranker_layout`] BEFORE allocating weight vectors and
    /// verifying canonical round-trip equality.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BoundsError> {
        let refused = || BoundsError::InvalidModel("not the bytes of a GraphScheduleRanker".into());
        if bytes.len() < RANKER_HEADER_BYTES || bytes[..8] != RANKER_BYTES_MAGIC {
            return Err(refused());
        }
        let read_u64 = |off: usize| -> u64 {
            u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
        };
        let read_f64_at = |off: usize| -> f64 {
            f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
        };
        let node_dim = usize::try_from(read_u64(8)).map_err(|_| refused())?;
        let global_dim = usize::try_from(read_u64(16)).map_err(|_| refused())?;
        let hidden_dim = usize::try_from(read_u64(24)).map_err(|_| refused())?;
        let num_mp_layers = usize::try_from(read_u64(32)).map_err(|_| refused())?;
        let max_abs_log_residual = read_f64_at(40);
        let layout = checked_ranker_layout(node_dim, global_dim, hidden_dim, num_mp_layers)?;
        let payload_bytes = layout
            .total_params
            .checked_mul(8)
            .and_then(|n| n.checked_add(RANKER_HEADER_BYTES))
            .ok_or_else(refused)?;
        if bytes.len() != payload_bytes {
            return Err(refused());
        }

        let mut pos = RANKER_HEADER_BYTES;
        let take_f64 = |p: &mut usize| -> f64 {
            let x = read_f64_at(*p);
            *p += 8;
            x
        };
        let take_vec = |p: &mut usize, len: usize| -> Vec<f64> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(take_f64(p));
            }
            v
        };

        let w_in = take_vec(&mut pos, layout.w_in_len);
        let b_in = take_vec(&mut pos, hidden_dim);
        let mut mp_layers = Vec::with_capacity(num_mp_layers);
        for _ in 0..num_mp_layers {
            mp_layers.push(MpLayerWeights {
                w_self: take_vec(&mut pos, layout.layer_mat_len),
                w_in_msg: take_vec(&mut pos, layout.layer_mat_len),
                w_out_msg: take_vec(&mut pos, layout.layer_mat_len),
                bias: take_vec(&mut pos, hidden_dim),
                rms_gamma: take_vec(&mut pos, hidden_dim),
            });
        }
        let w_attn = take_vec(&mut pos, hidden_dim);
        let b_attn = take_f64(&mut pos);
        let w_head = take_vec(&mut pos, layout.w_head_len);
        let b_head = take_vec(&mut pos, hidden_dim);
        let w_out = take_vec(&mut pos, hidden_dim);
        let b_out = take_f64(&mut pos);
        debug_assert_eq!(pos, bytes.len());

        let ranker = Self {
            node_dim,
            global_dim,
            hidden_dim,
            max_abs_log_residual,
            w_in,
            b_in,
            mp_layers,
            w_attn,
            b_attn,
            w_head,
            b_head,
            w_out,
            b_out,
        };
        ranker.validate()?;
        if ranker.to_bytes() != bytes {
            return Err(refused());
        }
        Ok(ranker)
    }
}
