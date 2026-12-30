//! Streaming group-by-group reverse-mode AD, exact unclipped shifted log-softmax Plackett-Luce
//! loss, and deterministic AdamW training (`rime_facts::neural_ranker::train`).

use std::collections::BTreeMap;

use crate::bounds::BoundsError;

use super::{
    GraphScheduleRanker, NeuralRankerConfig, RankedGraphExample, ScheduleGraph, inv_rms_scaled,
    matvec, matvec_add, silu, silu_deriv,
};

struct MpCache {
    h_in: Vec<Vec<f64>>,
    m_in: Vec<Vec<f64>>,
    m_out: Vec<Vec<f64>>,
    pre: Vec<Vec<f64>>,
    res: Vec<Vec<f64>>,
    inv_rms: Vec<f64>,
}

struct ForwardCache {
    z0: Vec<Vec<f64>>,
    mp: Vec<MpCache>,
    h_final: Vec<Vec<f64>>,
    in_deg: Vec<usize>,
    out_deg: Vec<usize>,
    attn_weights: Vec<f64>,
    max_arg: Vec<usize>,
    pooled: Vec<f64>,
    z_head: Vec<f64>,
    a_head: Vec<f64>,
    tanh_u: f64,
    delta: f64,
}

fn matvec_t_add(w: &[f64], rows: usize, cols: usize, dy: &[f64], dx: &mut [f64]) {
    for (r, &g) in dy.iter().enumerate().take(rows) {
        let base = r * cols;
        for c in 0..cols {
            dx[c] += w[base + c] * g;
        }
    }
}

fn outer_add(dw: &mut [f64], rows: usize, cols: usize, dy: &[f64], x: &[f64]) {
    for (r, &g) in dy.iter().enumerate().take(rows) {
        let base = r * cols;
        for c in 0..cols {
            dw[base + c] += g * x[c];
        }
    }
}

/// Exact shifted `log_softmax` over `logits`, returning `(log_probs, probs)` with zero clipping so
/// cross-entropy loss `-sum p_k * log_q_k` and gradient `(p_k - q_k) / tau` remain mathematically
/// exact even when `q_k < 1e-40`.
fn log_softmax_and_probs(logits: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let max_l = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum_exp = 0.0;
    for &l in logits {
        sum_exp += (l - max_l).exp();
    }
    let lse = max_l + sum_exp.ln();
    let mut log_probs = Vec::with_capacity(logits.len());
    let mut probs = Vec::with_capacity(logits.len());
    for &l in logits {
        let lp = l - lse;
        log_probs.push(lp);
        probs.push(lp.exp());
    }
    (log_probs, probs)
}

impl GraphScheduleRanker {
    fn forward_cached(&self, graph: &ScheduleGraph) -> Result<ForwardCache, BoundsError> {
        self.validate_graph(graph)?;
        let v = graph.node_features.len();
        let h = self.hidden_dim;

        let mut in_deg = vec![0usize; v];
        let mut out_deg = vec![0usize; v];
        for &(src, dst) in &graph.edges {
            out_deg[src] += 1;
            in_deg[dst] += 1;
        }

        let mut z0 = vec![vec![0.0; h]; v];
        let mut cur = vec![vec![0.0; h]; v];
        for i in 0..v {
            matvec(
                &self.w_in,
                h,
                self.node_dim,
                &graph.node_features[i],
                &self.b_in,
                &mut z0[i],
            );
            for j in 0..h {
                cur[i][j] = silu(z0[i][j]);
            }
        }

        let mut mp_caches = Vec::with_capacity(self.mp_layers.len());
        for layer in &self.mp_layers {
            let mut m_in = vec![vec![0.0; h]; v];
            let mut m_out = vec![vec![0.0; h]; v];
            for &(src, dst) in &graph.edges {
                let inv_in = 1.0 / (in_deg[dst] as f64);
                let inv_out = 1.0 / (out_deg[src] as f64);
                for j in 0..h {
                    m_in[dst][j] += cur[src][j] * inv_in;
                    m_out[src][j] += cur[dst][j] * inv_out;
                }
            }
            let mut pre = vec![vec![0.0; h]; v];
            let mut res = vec![vec![0.0; h]; v];
            let mut inv_rms = vec![0.0; v];
            let mut next = vec![vec![0.0; h]; v];
            for i in 0..v {
                matvec(&layer.w_self, h, h, &cur[i], &layer.bias, &mut pre[i]);
                matvec_add(&layer.w_in_msg, h, h, &m_in[i], &mut pre[i]);
                matvec_add(&layer.w_out_msg, h, h, &m_out[i], &mut pre[i]);
                for j in 0..h {
                    res[i][j] = cur[i][j] + silu(pre[i][j]);
                }
                let ir = inv_rms_scaled(&res[i]);
                inv_rms[i] = ir;
                for j in 0..h {
                    next[i][j] = layer.rms_gamma[j] * res[i][j] * ir;
                }
            }
            mp_caches.push(MpCache {
                h_in: cur,
                m_in,
                m_out,
                pre,
                res,
                inv_rms,
            });
            cur = next;
        }

        let mut p_mean = vec![0.0; h];
        let inv_v = 1.0 / (v as f64);
        let mut logits = Vec::with_capacity(v);
        for row in &cur {
            let mut l = self.b_attn;
            for j in 0..h {
                p_mean[j] += row[j] * inv_v;
                l += self.w_attn[j] * row[j];
            }
            logits.push(l);
        }
        let (_, attn_weights) = log_softmax_and_probs(&logits);
        let mut p_attn = vec![0.0; h];
        let mut p_max = vec![f64::NEG_INFINITY; h];
        let mut max_arg = vec![0usize; h];
        for i in 0..v {
            let a = attn_weights[i];
            for j in 0..h {
                let val = cur[i][j];
                p_attn[j] += a * val;
                if val > p_max[j] {
                    p_max[j] = val;
                    max_arg[j] = i;
                }
            }
        }

        let pool_dim = 3 * h + self.global_dim;
        let mut pooled = Vec::with_capacity(pool_dim);
        pooled.extend_from_slice(&p_mean);
        pooled.extend_from_slice(&p_attn);
        pooled.extend_from_slice(&p_max);
        pooled.extend_from_slice(&graph.global_features);

        let mut z_head = vec![0.0; h];
        matvec(&self.w_head, h, pool_dim, &pooled, &self.b_head, &mut z_head);
        let mut a_head = vec![0.0; h];
        let mut raw = self.b_out;
        for j in 0..h {
            let a = silu(z_head[j]);
            a_head[j] = a;
            raw += self.w_out[j] * a;
        }
        let tanh_u = (raw / self.max_abs_log_residual).tanh();
        let delta = self.max_abs_log_residual * tanh_u;

        Ok(ForwardCache {
            z0,
            mp: mp_caches,
            h_final: cur,
            in_deg,
            out_deg,
            attn_weights,
            max_arg,
            pooled,
            z_head,
            a_head,
            tanh_u,
            delta,
        })
    }

    fn zero_grad_buffer(&self) -> Vec<f64> {
        vec![0.0; self.param_count()]
    }

    fn flatten_params(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.param_count());
        out.extend_from_slice(&self.w_in);
        out.extend_from_slice(&self.b_in);
        for l in &self.mp_layers {
            out.extend_from_slice(&l.w_self);
            out.extend_from_slice(&l.w_in_msg);
            out.extend_from_slice(&l.w_out_msg);
            out.extend_from_slice(&l.bias);
            out.extend_from_slice(&l.rms_gamma);
        }
        out.extend_from_slice(&self.w_attn);
        out.push(self.b_attn);
        out.extend_from_slice(&self.w_head);
        out.extend_from_slice(&self.b_head);
        out.extend_from_slice(&self.w_out);
        out.push(self.b_out);
        out
    }

    fn load_flat_params(&mut self, flat: &[f64]) {
        let mut pos = 0usize;
        let mut take = |dst: &mut [f64]| {
            let n = dst.len();
            dst.copy_from_slice(&flat[pos..pos + n]);
            pos += n;
        };
        take(&mut self.w_in);
        take(&mut self.b_in);
        for l in &mut self.mp_layers {
            take(&mut l.w_self);
            take(&mut l.w_in_msg);
            take(&mut l.w_out_msg);
            take(&mut l.bias);
            take(&mut l.rms_gamma);
        }
        take(&mut self.w_attn);
        take(std::slice::from_mut(&mut self.b_attn));
        take(&mut self.w_head);
        take(&mut self.b_head);
        take(&mut self.w_out);
        take(std::slice::from_mut(&mut self.b_out));
    }

    fn backward_into(
        &self,
        graph: &ScheduleGraph,
        cache: &ForwardCache,
        d_delta: f64,
        grad_flat: &mut [f64],
    ) {
        let v = graph.node_features.len();
        let h = self.hidden_dim;
        let pool_dim = 3 * h + self.global_dim;

        let off_w_in = 0;
        let off_b_in = off_w_in + self.w_in.len();
        let mut cur_off = off_b_in + self.b_in.len();
        let mut mp_offs = Vec::with_capacity(self.mp_layers.len());
        for l in &self.mp_layers {
            let ws = cur_off;
            let wi = ws + l.w_self.len();
            let wo = wi + l.w_in_msg.len();
            let b = wo + l.w_out_msg.len();
            let rg = b + l.bias.len();
            cur_off = rg + l.rms_gamma.len();
            mp_offs.push((ws, wi, wo, b, rg));
        }
        let off_w_attn = cur_off;
        let off_b_attn = off_w_attn + self.w_attn.len();
        let off_w_head = off_b_attn + 1;
        let off_b_head = off_w_head + self.w_head.len();
        let off_w_out = off_b_head + self.b_head.len();
        let off_b_out = off_w_out + self.w_out.len();

        let d_raw = d_delta * (1.0 - cache.tanh_u * cache.tanh_u);
        grad_flat[off_b_out] += d_raw;
        let mut d_z_head = vec![0.0; h];
        for j in 0..h {
            grad_flat[off_w_out + j] += d_raw * cache.a_head[j];
            let d_a = d_raw * self.w_out[j];
            d_z_head[j] = d_a * silu_deriv(cache.z_head[j]);
            grad_flat[off_b_head + j] += d_z_head[j];
        }
        outer_add(
            &mut grad_flat[off_w_head..off_w_head + h * pool_dim],
            h,
            pool_dim,
            &d_z_head,
            &cache.pooled,
        );
        let mut d_pooled = vec![0.0; pool_dim];
        matvec_t_add(&self.w_head, h, pool_dim, &d_z_head, &mut d_pooled);

        let d_p_mean = &d_pooled[0..h];
        let d_p_attn = &d_pooled[h..2 * h];
        let d_p_max = &d_pooled[2 * h..3 * h];

        let mut d_cur = vec![vec![0.0; h]; v];
        let inv_v = 1.0 / (v as f64);
        let mut d_alpha = vec![0.0; v];
        for i in 0..v {
            let a = cache.attn_weights[i];
            let mut da = 0.0;
            for j in 0..h {
                d_cur[i][j] += d_p_mean[j] * inv_v + a * d_p_attn[j];
                da += d_p_attn[j] * cache.h_final[i][j];
            }
            d_alpha[i] = da;
        }
        for j in 0..h {
            d_cur[cache.max_arg[j]][j] += d_p_max[j];
        }
        let dot_a: f64 = (0..v).map(|i| cache.attn_weights[i] * d_alpha[i]).sum();
        for i in 0..v {
            let d_logit = cache.attn_weights[i] * (d_alpha[i] - dot_a);
            grad_flat[off_b_attn] += d_logit;
            for j in 0..h {
                grad_flat[off_w_attn + j] += d_logit * cache.h_final[i][j];
                d_cur[i][j] += d_logit * self.w_attn[j];
            }
        }

        for l_idx in (0..self.mp_layers.len()).rev() {
            let layer = &self.mp_layers[l_idx];
            let mc = &cache.mp[l_idx];
            let (ws, wi, wo, ob, rg) = mp_offs[l_idx];
            let mut d_prev = vec![vec![0.0; h]; v];
            let mut d_m_in = vec![vec![0.0; h]; v];
            let mut d_m_out = vec![vec![0.0; h]; v];

            for i in 0..v {
                let ir = mc.inv_rms[i];
                let mut dot = 0.0;
                for j in 0..h {
                    grad_flat[rg + j] += d_cur[i][j] * mc.res[i][j] * ir;
                    dot += d_cur[i][j] * layer.rms_gamma[j] * mc.res[i][j];
                }
                dot /= h as f64;
                let mut d_pre = vec![0.0; h];
                for j in 0..h {
                    let g_hat = d_cur[i][j] * layer.rms_gamma[j];
                    let d_res = ir * (g_hat - mc.res[i][j] * ir * ir * dot);
                    d_prev[i][j] += d_res;
                    let dp = d_res * silu_deriv(mc.pre[i][j]);
                    d_pre[j] = dp;
                    grad_flat[ob + j] += dp;
                }
                outer_add(&mut grad_flat[ws..ws + h * h], h, h, &d_pre, &mc.h_in[i]);
                outer_add(&mut grad_flat[wi..wi + h * h], h, h, &d_pre, &mc.m_in[i]);
                outer_add(&mut grad_flat[wo..wo + h * h], h, h, &d_pre, &mc.m_out[i]);
                matvec_t_add(&layer.w_self, h, h, &d_pre, &mut d_prev[i]);
                matvec_t_add(&layer.w_in_msg, h, h, &d_pre, &mut d_m_in[i]);
                matvec_t_add(&layer.w_out_msg, h, h, &d_pre, &mut d_m_out[i]);
            }
            for &(src, dst) in &graph.edges {
                let inv_in = 1.0 / (cache.in_deg[dst] as f64);
                let inv_out = 1.0 / (cache.out_deg[src] as f64);
                for j in 0..h {
                    d_prev[src][j] += d_m_in[dst][j] * inv_in;
                    d_prev[dst][j] += d_m_out[src][j] * inv_out;
                }
            }
            d_cur = d_prev;
        }

        for i in 0..v {
            let mut d_z0 = vec![0.0; h];
            for j in 0..h {
                let dz = d_cur[i][j] * silu_deriv(cache.z0[i][j]);
                d_z0[j] = dz;
                grad_flat[off_b_in + j] += dz;
            }
            outer_add(
                &mut grad_flat[off_w_in..off_w_in + h * self.node_dim],
                h,
                self.node_dim,
                &d_z0,
                &graph.node_features[i],
            );
        }
    }

    /// Streams loss and gradient accumulation ONE group (or ungrouped example) at a time so
    /// forward caches are retained ONLY for the active group instead of the entire corpus, while
    /// keeping the exact global `1 / N` L2 and `listwise_weight / G` normalization.
    fn loss_and_grad(
        &self,
        examples: &[RankedGraphExample],
        groups: &[Vec<usize>],
        ungrouped: &[usize],
        cfg: &NeuralRankerConfig,
        grad_flat: &mut [f64],
    ) -> Result<f64, BoundsError> {
        grad_flat.fill(0.0);
        let inv_n = 1.0 / (examples.len() as f64);
        let use_listwise = cfg.listwise_weight > 0.0 && !groups.is_empty();
        let tau = cfg.listwise_temperature;
        let inv_g = if use_listwise {
            cfg.listwise_weight / (groups.len() as f64)
        } else {
            0.0
        };

        let mut total_loss = 0.0;

        // 1. Stream multi-candidate groups: hold ForwardCache only for the current group.
        for grp in groups {
            let mut caches = Vec::with_capacity(grp.len());
            let mut d_deltas = Vec::with_capacity(grp.len());
            for &idx in grp {
                let ex = &examples[idx];
                let c = self.forward_cached(&ex.graph)?;
                let err = c.delta - ex.target_log_residual;
                total_loss += 0.5 * err * err * inv_n;
                d_deltas.push(err * inv_n);
                caches.push(c);
            }
            if use_listwise {
                let true_logits: Vec<f64> = grp
                    .iter()
                    .map(|&idx| {
                        let ex = &examples[idx];
                        -(ex.base_log_seconds + ex.target_log_residual) / tau
                    })
                    .collect();
                let pred_logits: Vec<f64> = grp
                    .iter()
                    .enumerate()
                    .map(|(pos, &idx)| {
                        -(examples[idx].base_log_seconds + caches[pos].delta) / tau
                    })
                    .collect();
                let (_, p_true) = log_softmax_and_probs(&true_logits);
                let (log_q, q_pred) = log_softmax_and_probs(&pred_logits);
                for pos in 0..grp.len() {
                    total_loss -= inv_g * p_true[pos] * log_q[pos];
                    d_deltas[pos] += inv_g * (p_true[pos] - q_pred[pos]) / tau;
                }
            }
            for (pos, &idx) in grp.iter().enumerate() {
                self.backward_into(&examples[idx].graph, &caches[pos], d_deltas[pos], grad_flat);
            }
        }

        // 2. Stream singleton / ungrouped examples one graph at a time (L2 only).
        for &idx in ungrouped {
            let ex = &examples[idx];
            let c = self.forward_cached(&ex.graph)?;
            let err = c.delta - ex.target_log_residual;
            total_loss += 0.5 * err * err * inv_n;
            self.backward_into(&ex.graph, &c, err * inv_n, grad_flat);
        }

        Ok(total_loss)
    }

    /// Trains a deterministic physics-bounded Graph/Schedule IR neural ranker with AdamW over
    /// combined calibrated L2 + within-group Plackett-Luce listwise ranking loss.
    pub fn fit_listwise(
        examples: &[RankedGraphExample],
        cfg: &NeuralRankerConfig,
    ) -> Result<Self, BoundsError> {
        cfg.validate()?;
        if examples.is_empty() {
            return Err(BoundsError::InvalidModel(
                "GraphScheduleRanker::fit_listwise requires at least one example".into(),
            ));
        }
        let first_graph = &examples[0].graph;
        if first_graph.node_features.is_empty() || first_graph.node_features[0].is_empty() {
            return Err(BoundsError::InvalidModel(
                "ScheduleGraph requires non-empty node feature vectors".into(),
            ));
        }
        let node_dim = first_graph.node_features[0].len();
        let global_dim = first_graph.global_features.len();
        let mut model = Self::new_random(node_dim, global_dim, cfg)?;

        let mut by_group: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut ungrouped: Vec<usize> = Vec::new();
        for (idx, ex) in examples.iter().enumerate() {
            model.validate_graph(&ex.graph)?;
            if !ex.base_log_seconds.is_finite() || !ex.target_log_residual.is_finite() {
                return Err(BoundsError::InvalidModel(format!(
                    "example {idx} requires finite base_log_seconds and target_log_residual"
                )));
            }
            if let Some(ref gid) = ex.group_id {
                if gid.is_empty() {
                    return Err(BoundsError::InvalidModel(format!(
                        "example {idx} group_id must be non-empty"
                    )));
                }
                by_group.entry(gid.clone()).or_default().push(idx);
            } else {
                ungrouped.push(idx);
            }
        }
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for grp in by_group.into_values() {
            if grp.len() >= 2 {
                groups.push(grp);
            } else {
                ungrouped.extend(grp);
            }
        }

        let n_params = model.param_count();
        let mut params = model.flatten_params();
        let mut grad = model.zero_grad_buffer();
        let mut m = vec![0.0f64; n_params];
        let mut v = vec![0.0f64; n_params];
        let beta1: f64 = 0.9;
        let beta2: f64 = 0.999;
        let eps: f64 = 1e-8;

        for step in 1..=cfg.epochs {
            let _loss = model.loss_and_grad(examples, &groups, &ungrouped, cfg, &mut grad)?;
            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);
            for i in 0..n_params {
                let g = grad[i];
                m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                params[i] -= cfg.learning_rate
                    * (m_hat / (v_hat.sqrt() + eps) + cfg.weight_decay * params[i]);
            }
            model.load_flat_params(&params);
        }
        model.validate()?;
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_graph(f0: f64, f1: f64, serial: bool) -> ScheduleGraph {
        ScheduleGraph {
            node_features: vec![vec![f0, f1, 0.2], vec![0.5 * f0, 1.0 - f1, 0.8]],
            edges: if serial { vec![(0, 1)] } else { vec![] },
            global_features: vec![if serial { 1.0 } else { 0.0 }],
        }
    }

    fn assert_grad_matches_fd(
        model: &mut GraphScheduleRanker,
        examples: &[RankedGraphExample],
        groups: &[Vec<usize>],
        ungrouped: &[usize],
        cfg: &NeuralRankerConfig,
    ) {
        let mut analytical = model.zero_grad_buffer();
        let _ = model
            .loss_and_grad(examples, groups, ungrouped, cfg, &mut analytical)
            .unwrap();
        let base_params = model.flatten_params();
        let h = 1e-6;
        let mut scratch = model.zero_grad_buffer();
        for i in 0..base_params.len() {
            let mut p_plus = base_params.clone();
            p_plus[i] += h;
            model.load_flat_params(&p_plus);
            let l_plus = model
                .loss_and_grad(examples, groups, ungrouped, cfg, &mut scratch)
                .unwrap();

            let mut p_minus = base_params.clone();
            p_minus[i] -= h;
            model.load_flat_params(&p_minus);
            let l_minus = model
                .loss_and_grad(examples, groups, ungrouped, cfg, &mut scratch)
                .unwrap();

            let numeric = (l_plus - l_minus) / (2.0 * h);
            let err = (analytical[i] - numeric).abs();
            let scale = 1.0f64.max(analytical[i].abs()).max(numeric.abs());
            assert!(
                err / scale < 1e-5,
                "grad mismatch at param {i}: analytical={} numeric={} rel_err={}",
                analytical[i],
                numeric,
                err / scale
            );
        }
        model.load_flat_params(&base_params);
    }

    #[test]
    fn analytical_backprop_matches_fd_including_extreme_low_tau_unclipped_log_softmax() {
        // Standard regime + streaming vs cached forward parity.
        let cfg = NeuralRankerConfig {
            hidden_dim: 6,
            num_mp_layers: 2,
            max_abs_log_residual: 1.5,
            listwise_weight: 1.5,
            listwise_temperature: 0.3,
            seed: 7,
            ..NeuralRankerConfig::default()
        };
        let mut model = GraphScheduleRanker::new_random(3, 1, &cfg).unwrap();
        let examples = vec![
            RankedGraphExample {
                graph: sample_graph(0.1, 0.9, true),
                base_log_seconds: -9.2,
                target_log_residual: -0.25,
                group_id: Some("g0".into()),
            },
            RankedGraphExample {
                graph: sample_graph(0.85, 0.2, false),
                base_log_seconds: -9.3,
                target_log_residual: 0.45,
                group_id: Some("g0".into()),
            },
            RankedGraphExample {
                graph: sample_graph(0.4, 0.5, true),
                base_log_seconds: -8.9,
                target_log_residual: 0.10,
                group_id: None,
            },
        ];
        // Verify streaming inference matches cached forward bit-for-bit within 1e-13.
        for ex in &examples {
            let stream_d = model.predict_log_residual(&ex.graph).unwrap();
            let cached_d = model.forward_cached(&ex.graph).unwrap().delta;
            assert!((stream_d - cached_d).abs() < 1e-13);
        }
        assert_grad_matches_fd(&mut model, &examples, &[vec![0, 1]], &[2], &cfg);

        // Extreme low-temperature regime where q_2 ~ 3.7e-44 and p_2 ~ 1.0: shifted log_softmax
        // stays exact without clipping (numerical and analytical derivatives both ~100).
        let extreme_cfg = NeuralRankerConfig {
            hidden_dim: 4,
            num_mp_layers: 1,
            max_abs_log_residual: 2.0,
            listwise_weight: 1.0,
            listwise_temperature: 0.01,
            seed: 19,
            ..NeuralRankerConfig::default()
        };
        let mut extreme_model = GraphScheduleRanker::new_random(3, 1, &extreme_cfg).unwrap();
        let extreme_ex = vec![
            RankedGraphExample {
                graph: sample_graph(0.2, 0.8, true),
                base_log_seconds: -10.0,
                target_log_residual: 0.0,
                group_id: Some("ext".into()),
            },
            RankedGraphExample {
                graph: sample_graph(0.8, 0.2, false),
                base_log_seconds: -9.0,
                target_log_residual: -1.25,
                group_id: Some("ext".into()),
            },
        ];
        assert_grad_matches_fd(&mut extreme_model, &extreme_ex, &[vec![0, 1]], &[], &extreme_cfg);
    }

    #[test]
    fn listwise_loss_changes_public_ranking_over_l2_and_accepts_9_layer_64_hidden_layout() {
        // Convex separation between L2 and within-group Plackett-Luce listwise loss:
        // At f0=0.1 vs f0=0.9, the slow-tail rows (base=-7.0/-6.5, zero listwise probability) have
        // opposite large residuals (+1.0 vs -1.0) so L2 mean-target predicts delta(0.1) > delta(0.9)
        // and misranks the fast pair, while listwise ranking focuses 100% on the fast pair (base
        // -9.92 vs -10.00, true -10.00 vs -9.75) and flips the public ordering!
        let mut examples = Vec::new();
        for g in 0..4 {
            let sc = ((g as f64) - 1.5) * 0.05;
            let specs: [(f64, f64, f64); 6] = [
                (0.1, -9.92 + sc, -0.08),
                (0.9, -10.00 + sc, 0.25),
                (0.1, -7.00 + sc, 1.00),
                (0.9, -7.00 + sc, -1.00),
                (0.1, -6.50 + sc, 1.00),
                (0.9, -6.50 + sc, -1.00),
            ];
            for (f0, base, res) in specs {
                examples.push(RankedGraphExample {
                    graph: ScheduleGraph {
                        node_features: vec![vec![f0]],
                        edges: vec![],
                        global_features: vec![],
                    },
                    base_log_seconds: base,
                    target_log_residual: res,
                    group_id: Some(format!("grp_{g}")),
                });
            }
        }
        let cfg_l2 = NeuralRankerConfig {
            hidden_dim: 6,
            num_mp_layers: 0,
            epochs: 60,
            learning_rate: 3e-2,
            listwise_weight: 0.0,
            listwise_temperature: 0.15,
            seed: 5,
            ..NeuralRankerConfig::default()
        };
        let cfg_list = NeuralRankerConfig {
            listwise_weight: 6.0,
            ..cfg_l2
        };
        let m_l2 = GraphScheduleRanker::fit_listwise(&examples, &cfg_l2).unwrap();
        let m_list = GraphScheduleRanker::fit_listwise(&examples, &cfg_list).unwrap();
        assert_eq!(m_list, GraphScheduleRanker::fit_listwise(&examples, &cfg_list).unwrap());

        let g_fast = ScheduleGraph {
            node_features: vec![vec![0.1]],
            edges: vec![],
            global_features: vec![],
        };
        let g_slow = ScheduleGraph {
            node_features: vec![vec![0.9]],
            edges: vec![],
            global_features: vec![],
        };
        let pred_l2_fast = -9.92 + m_l2.predict_log_residual(&g_fast).unwrap();
        let pred_l2_slow = -10.00 + m_l2.predict_log_residual(&g_slow).unwrap();
        let pred_lw_fast = -9.92 + m_list.predict_log_residual(&g_fast).unwrap();
        let pred_lw_slow = -10.00 + m_list.predict_log_residual(&g_slow).unwrap();
        assert!(
            pred_l2_fast > pred_l2_slow,
            "pure L2 must misrank fast pair ({pred_l2_fast} vs {pred_l2_slow})"
        );
        assert!(
            pred_lw_fast < pred_lw_slow,
            "listwise ranking must flip fast pair ordering ({pred_lw_fast} vs {pred_lw_slow})"
        );

        // Extreme OOD features remain strictly physics-bounded in (-bound, +bound).
        let ood = ScheduleGraph {
            node_features: vec![vec![1e9]],
            edges: vec![],
            global_features: vec![],
        };
        let d_ood = m_list.predict_log_residual(&ood).unwrap();
        assert!(d_ood.is_finite() && d_ood.abs() <= cfg_list.max_abs_log_residual);

        // 9 layers x 64 hidden with 23 node features (~126K params) must train AND validate cleanly
        // (no arbitrary 8-layer cap!).
        let deep_cfg = NeuralRankerConfig {
            hidden_dim: 64,
            num_mp_layers: 9,
            epochs: 1,
            seed: 1,
            ..NeuralRankerConfig::default()
        };
        let deep_ex = vec![RankedGraphExample {
            graph: ScheduleGraph {
                node_features: vec![vec![0.1; 23], vec![0.2; 23]],
                edges: vec![(0, 1)],
                global_features: vec![],
            },
            base_log_seconds: -9.0,
            target_log_residual: 0.05,
            group_id: None,
        }];
        let deep = GraphScheduleRanker::fit_listwise(&deep_ex, &deep_cfg).unwrap();
        assert_eq!(deep.mp_layers.len(), 9);
        assert!((100_000..=150_000).contains(&deep.param_count()));
        deep.validate().unwrap();

        // Reusable scratch matches standalone prediction bit-for-bit across varying graph sizes
        // (growing and shrinking V) with multiple message-passing layers, `rank_candidates` orders
        // fastest-first with stable tie-breaking, and canonical binary `to_bytes`/`from_bytes`
        // round-trips cleanly while rejecting corrupted/oversized headers.
        let mp2_ranker = GraphScheduleRanker::new_random(
            3,
            2,
            &NeuralRankerConfig {
                hidden_dim: 8,
                num_mp_layers: 2,
                seed: 11,
                ..NeuralRankerConfig::default()
            },
        )
        .unwrap();
        let g_v4 = ScheduleGraph {
            node_features: vec![
                vec![0.1, 0.2, 0.3],
                vec![0.4, 0.5, 0.6],
                vec![0.7, 0.2, 0.1],
                vec![0.9, 0.8, 0.4],
            ],
            edges: vec![(0, 1), (0, 2), (1, 3), (2, 3)],
            global_features: vec![0.5, -0.2],
        };
        let g_v2 = ScheduleGraph {
            node_features: vec![vec![0.3, 0.6, 0.9], vec![0.2, 0.1, 0.5]],
            edges: vec![(0, 1)],
            global_features: vec![-0.1, 0.4],
        };
        let g_v5 = ScheduleGraph {
            node_features: vec![
                vec![0.2, 0.3, 0.1],
                vec![0.5, 0.4, 0.2],
                vec![0.6, 0.1, 0.8],
                vec![0.3, 0.9, 0.7],
                vec![0.8, 0.5, 0.6],
            ],
            edges: vec![(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)],
            global_features: vec![0.8, 0.3],
        };
        let mut scratch = crate::neural_ranker::RankerScratch::default();
        for g in [&g_v4, &g_v2, &g_v5, &g_v2] {
            let got = mp2_ranker.predict_log_residual_with_scratch(g, &mut scratch).unwrap();
            let want = mp2_ranker.predict_log_residual(g).unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "scratch reuse must be bit-identical across V={}", g.node_features.len());
        }

        let d_fast_s = m_list.predict_log_residual(&g_fast).unwrap();
        let ranked = m_list
            .rank_candidates(&[(g_slow.clone(), -10.00), (g_fast.clone(), -9.92)])
            .unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].0, 1, "rank_candidates must put g_fast (idx 1) first");
        assert_eq!(ranked[1].0, 0);
        assert_eq!(ranked[0].1.to_bits(), (-9.92 + d_fast_s).to_bits());
        assert_eq!(ranked[0].2.to_bits(), d_fast_s.to_bits());
        assert!(m_list.rank_candidates(&[]).is_err());
        assert!(m_list.rank_candidates(&[(g_fast.clone(), f64::NAN)]).is_err());

        let bytes = deep.to_bytes();
        let restored = GraphScheduleRanker::from_bytes(&bytes).unwrap();
        assert_eq!(restored, deep);
        assert_eq!(restored.to_bytes(), bytes);
        assert!(GraphScheduleRanker::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xff;
        assert!(GraphScheduleRanker::from_bytes(&bad_magic).is_err());
        // Oversized header must be rejected before allocating weight vectors.
        let mut forged = Vec::from(*b"rimerk1\0");
        for dim in [1024u64, 0u64, 1_000_000u64, 16u64] {
            forged.extend_from_slice(&dim.to_le_bytes());
        }
        forged.extend_from_slice(&1.5f64.to_le_bytes());
        assert!(GraphScheduleRanker::from_bytes(&forged).is_err());

        // Real hardware launch graph wiring (`schedule_graph_from_launches`) feeds fit + rank.
        let b300 = crate::catalog::pinned_facts_for("b300").unwrap();
        let launch_a = crate::gbdt::LaunchFeatureInput {
            work: crate::work::Work {
                flops: 1.0e12,
                device_bytes: 6.4e7,
                l2_bytes: 1.28e8,
                ..crate::work::Work::default()
            },
            programs: 256,
            resident: 2,
            warps: 8.0,
            live_regs: 128.0,
            shared_bytes_cta: 65_536,
            wave_slots: None,
        };
        let launch_b = crate::gbdt::LaunchFeatureInput {
            work: crate::work::Work {
                device_bytes: 3.2e7,
                l2_bytes: 3.2e7,
                operations: 1.0e7,
                ..crate::work::Work::default()
            },
            programs: 512,
            resident: 4,
            warps: 4.0,
            live_regs: 64.0,
            shared_bytes_cta: 16_384,
            wave_slots: None,
        };
        let (lean_s, lg) = crate::neural_ranker::schedule_graph_from_launches(
            b300,
            &[launch_a, launch_b],
            &[(0, 1)],
            None,
            None,
        )
        .unwrap();
        assert!(lean_s > 0.0 && lean_s.is_finite());
        assert_eq!(lg.node_features.len(), 2);
        assert_eq!(lg.node_features[0].len(), crate::neural_ranker::LAUNCH_NODE_FEATURE_DIM);
        assert_eq!(lg.global_features.len(), crate::neural_ranker::LAUNCH_GLOBAL_FEATURE_DIM);
        assert_eq!(lg.edges, vec![(0, 1)]);
        let rk_launch = GraphScheduleRanker::fit_listwise(
            &[RankedGraphExample {
                graph: lg.clone(),
                base_log_seconds: lean_s.ln(),
                target_log_residual: -0.1,
                group_id: None,
            }],
            &NeuralRankerConfig {
                hidden_dim: 8,
                num_mp_layers: 1,
                epochs: 5,
                seed: 3,
                ..NeuralRankerConfig::default()
            },
        )
        .unwrap();
        let pred = rk_launch.predict_log_residual(&lg).unwrap();
        assert!(pred.is_finite() && pred.abs() <= rk_launch.max_abs_log_residual);
    }
}
