//! Exact `O(S * L^3)` heterogeneous chain-checkpointing DP (generalizing Griewank/Revolve to
//! non-uniform stage forward costs) with independent schedule simulation
//! (`rime_algebra::remat::chain`).

use std::collections::BTreeSet;

use rime_facts::exact::ExactSum;

use super::RematError;

/// One step in a verified heterogeneous chain-checkpointing schedule (`plan_chain_remat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainAction {
    Advance(usize),
    SaveCheckpoint(usize),
    RestoreCheckpoint(usize),
    FreeCheckpoint(usize),
    ForwardBackward(usize),
}

/// Verified optimal boundary-checkpointing plan for a heterogeneous sequential chain.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainRematPlan {
    pub actions: Vec<ChainAction>,
    pub total_forward_cost: f64,
    pub recompute_cost: f64,
    pub peak_checkpoints: usize,
}

struct SplitTable<'a> {
    choices: &'a [usize],
    stride_j: usize,
    stride_s: usize,
}

impl SplitTable<'_> {
    fn emit(
        &self,
        i: usize,
        j: usize,
        s: usize,
        need_restore_i: bool,
        out: &mut Vec<ChainAction>,
    ) {
        if need_restore_i {
            out.push(ChainAction::RestoreCheckpoint(i));
        }
        if j == i + 1 {
            out.push(ChainAction::ForwardBackward(i));
            return;
        }
        if s == 0 {
            for stage in i..(j - 1) {
                out.push(ChainAction::Advance(stage));
            }
            out.push(ChainAction::ForwardBackward(j - 1));
            self.emit(i, j - 1, 0, true, out);
            return;
        }
        let k = self.choices[s * self.stride_s + i * self.stride_j + j];
        for stage in i..k {
            out.push(ChainAction::Advance(stage));
        }
        out.push(ChainAction::SaveCheckpoint(k));
        self.emit(k, j, s - 1, false, out);
        out.push(ChainAction::FreeCheckpoint(k));
        self.emit(i, k, s, true, out);
    }
}

/// Computes the exact minimum-recompute boundary-checkpointing schedule for a heterogeneous chain
/// of `L = stage_fwd_costs.len()` stages using at most `max_checkpoints` simultaneous boundary
/// checkpoints (including boundary `0`) in `O(S * L^3)` time.
pub fn plan_chain_remat(
    stage_fwd_costs: &[f64],
    max_checkpoints: usize,
) -> Result<ChainRematPlan, RematError> {
    let n = stage_fwd_costs.len();
    if n == 0 {
        return Err(RematError::InvalidInput(
            "chain remat requires at least one stage".into(),
        ));
    }
    if max_checkpoints == 0 {
        return Err(RematError::InvalidInput(
            "max_checkpoints must be at least 1 (to hold boundary 0)".into(),
        ));
    }
    for (i, &c) in stage_fwd_costs.iter().enumerate() {
        if !c.is_finite() || c < 0.0 {
            return Err(RematError::InvalidInput(format!(
                "stage {i} forward cost must be finite and non-negative, got {c}"
            )));
        }
    }

    // Precompute exact interval sums `seg[i * stride_j + j] = sum(c[i..j])` once in O(L^2) so
    // the DP transition loop is strictly O(S * L^3) with O(1) interval-cost lookups.
    let stride_j = n + 1;
    let mut seg = vec![0.0f64; n * stride_j];
    let mut acc = ExactSum::new();
    for i in 0..n {
        acc.reset();
        for j in (i + 1)..=n {
            acc.add(stage_fwd_costs[j - 1]);
            seg[i * stride_j + j] = acc.finish();
        }
    }
    let total_single_pass = seg[n];
    if !total_single_pass.is_finite() {
        return Err(RematError::InvalidInput(
            "sum of stage forward costs overflows f64".into(),
        ));
    }

    let extra_slots = (max_checkpoints - 1).min(n.saturating_sub(2));
    let stride_s = stride_j * stride_j;
    let mut dp = vec![f64::INFINITY; (extra_slots + 1) * stride_s];
    let mut split_choice = vec![0usize; (extra_slots + 1) * stride_s];
    let idx = |s: usize, i: usize, j: usize| s * stride_s + i * stride_j + j;

    for s in 0..=extra_slots {
        for i in 0..n {
            dp[idx(s, i, i + 1)] = stage_fwd_costs[i];
        }
    }

    for len in 2..=n {
        for i in 0..=(n - len) {
            let j = i + len;
            dp[idx(0, i, j)] = seg[i * stride_j + j] + dp[idx(0, i, j - 1)];
        }
    }

    for s in 1..=extra_slots {
        for len in 2..=n {
            for i in 0..=(n - len) {
                let j = i + len;
                let mut best_cost = f64::INFINITY;
                let mut best_k = i + 1;
                for k in (i + 1)..j {
                    let cand = seg[i * stride_j + k] + dp[idx(s - 1, k, j)] + dp[idx(s, i, k)];
                    if cand < best_cost {
                        best_cost = cand;
                        best_k = k;
                    }
                }
                dp[idx(s, i, j)] = best_cost;
                split_choice[idx(s, i, j)] = best_k;
            }
        }
    }

    let mut actions = Vec::new();
    let table = SplitTable {
        choices: &split_choice,
        stride_j,
        stride_s,
    };
    table.emit(0, n, extra_slots, false, &mut actions);

    let (sim_cost, peak_checkpoints) = simulate_chain_schedule(stage_fwd_costs, &actions)?;
    if peak_checkpoints > max_checkpoints {
        return Err(RematError::InvalidProposal(format!(
            "simulated chain peak checkpoints {peak_checkpoints} exceeded limit {max_checkpoints}"
        )));
    }
    let recompute_cost = (sim_cost - total_single_pass).max(0.0);
    Ok(ChainRematPlan {
        actions,
        total_forward_cost: sim_cost,
        recompute_cost,
        peak_checkpoints,
    })
}

fn simulate_chain_schedule(
    stage_fwd_costs: &[f64],
    actions: &[ChainAction],
) -> Result<(f64, usize), RematError> {
    let n = stage_fwd_costs.len();
    let mut held: BTreeSet<usize> = BTreeSet::from([0usize]);
    let mut peak_held = held.len();
    let mut cursor: Option<usize> = Some(0);
    let mut next_backward = n;
    let mut total_fwd = ExactSum::new();

    for &act in actions {
        match act {
            ChainAction::Advance(stage) => {
                if cursor != Some(stage) || stage >= n {
                    return Err(RematError::InvalidProposal(format!(
                        "invalid Advance({stage}) from cursor {cursor:?}"
                    )));
                }
                total_fwd.add(stage_fwd_costs[stage]);
                cursor = Some(stage + 1);
            }
            ChainAction::SaveCheckpoint(boundary) => {
                if cursor != Some(boundary) || boundary > n {
                    return Err(RematError::InvalidProposal(format!(
                        "invalid SaveCheckpoint({boundary}) from cursor {cursor:?}"
                    )));
                }
                held.insert(boundary);
                peak_held = peak_held.max(held.len());
            }
            ChainAction::RestoreCheckpoint(boundary) => {
                if !held.contains(&boundary) {
                    return Err(RematError::InvalidProposal(format!(
                        "RestoreCheckpoint({boundary}) not held"
                    )));
                }
                cursor = Some(boundary);
            }
            ChainAction::FreeCheckpoint(boundary) => {
                if boundary == 0 || !held.remove(&boundary) {
                    return Err(RematError::InvalidProposal(format!(
                        "invalid FreeCheckpoint({boundary})"
                    )));
                }
            }
            ChainAction::ForwardBackward(stage) => {
                if cursor != Some(stage) || next_backward == 0 || stage != next_backward - 1 {
                    return Err(RematError::InvalidProposal(format!(
                        "invalid ForwardBackward({stage}) from cursor {cursor:?}, expected {}",
                        next_backward.saturating_sub(1)
                    )));
                }
                total_fwd.add(stage_fwd_costs[stage]);
                next_backward -= 1;
                cursor = None;
            }
        }
    }
    if next_backward != 0 {
        return Err(RematError::InvalidProposal(format!(
            "chain schedule did not backprop all stages (remaining {next_backward})"
        )));
    }
    Ok((total_fwd.finish(), peak_held))
}
