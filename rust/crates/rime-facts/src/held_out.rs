//! How a runtime model does on observations it was not fitted to.
//!
//! [`held_out_report`] scores one estimate an observation: absolute error a `(sku, family)` cell, and,
//! within each `(sku, family, group_id)` group of competing candidates, whether the model orders them as
//! they ran and what choosing its fastest costs. [`cross_validate`] makes the estimates, fitting on the
//! other groups' rows for each fold: a group is held out whole, on every SKU it ran on.

use std::collections::BTreeMap;

use crate::bounds::{BoundsError, FitConfig, ResidualCalibrator, ResidualEstimate, ResidualObservation};

/// One cell's absolute error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellError {
    pub rows: usize,
    /// Mean of `|predicted - observed| / observed`, the prediction the estimate's median.
    pub mape: f64,
}

/// A model's errors on observations it was not fitted to.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldOutReport {
    pub rows: usize,
    /// Mean of `|predicted - observed| / observed` over all rows, the prediction the estimate's median.
    pub mape: f64,
    /// Root mean square of `ln(predicted / observed)`.
    pub log_rmse: f64,
    pub cells: BTreeMap<(String, String), CellError>,
    pub ranking: Option<RankingError>,
}

/// How a model orders candidates that compete, over the groups of two or more.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankingError {
    pub groups: usize,
    /// Of the pairs in a group that ran in different times, how many the model orders as they ran; a pair
    /// it does not order counts half. 1 where no pair differs.
    pub pairwise_accuracy: f64,
    /// Mean over groups of how much longer the candidate predicted fastest ran than the fastest did, as a
    /// fraction of the fastest.
    pub top1_regret_mean: f64,
    pub top1_regret_max: f64,
}

fn invalid(why: impl Into<String>) -> BoundsError {
    BoundsError::InvalidModel(why.into())
}

/// Scores `estimates[i]`, made without `observations[i]`.
pub fn held_out_report(
    observations: &[ResidualObservation],
    estimates: &[ResidualEstimate],
) -> Result<HeldOutReport, BoundsError> {
    if observations.is_empty() || observations.len() != estimates.len() {
        return Err(invalid(format!(
            "a held-out report takes one estimate an observation, got {} for {}",
            estimates.len(),
            observations.len()
        )));
    }
    let mut cells: BTreeMap<(String, String), (usize, f64)> = BTreeMap::new();
    let mut groups: BTreeMap<(&str, &str, &str), Vec<usize>> = BTreeMap::new();
    let mut errors = 0.0f64;
    let mut squares = 0.0f64;
    for (idx, (obs, estimate)) in observations.iter().zip(estimates).enumerate() {
        obs.validate(idx)?;
        if !estimate.log_mu.is_finite() {
            return Err(invalid(format!("estimate {idx} must have a finite log_mu")));
        }
        let error = (estimate.log_mu.exp() - obs.observed_seconds).abs() / obs.observed_seconds;
        let log_error = estimate.log_mu - obs.observed_seconds.ln();
        errors += error;
        squares += log_error * log_error;
        let cell = cells
            .entry((obs.sku.clone(), obs.family.clone()))
            .or_insert((0, 0.0));
        cell.0 += 1;
        cell.1 += error;
        if let Some(group) = &obs.group_id {
            groups
                .entry((&obs.sku, &obs.family, group))
                .or_default()
                .push(idx);
        }
    }
    let rows = observations.len() as f64;
    Ok(HeldOutReport {
        rows: observations.len(),
        mape: errors / rows,
        log_rmse: (squares / rows).sqrt(),
        cells: cells
            .into_iter()
            .map(|(cell, (rows, errors))| {
                let mape = errors / rows as f64;
                (cell, CellError { rows, mape })
            })
            .collect(),
        ranking: ranking_error(
            groups.values().filter(|rows| rows.len() > 1),
            |row| observations[row].observed_seconds,
            |row| estimates[row].log_mu,
        ),
    })
}

fn ranking_error<'a>(
    groups: impl Iterator<Item = &'a Vec<usize>>,
    observed: impl Fn(usize) -> f64,
    predicted: impl Fn(usize) -> f64,
) -> Option<RankingError> {
    let mut count = 0usize;
    let (mut pairs, mut ordered) = (0.0f64, 0.0f64);
    let (mut regrets, mut worst) = (0.0f64, 0.0f64);
    for rows in groups {
        count += 1;
        let mut chosen = rows[0];
        let mut fastest = observed(rows[0]);
        for (pos, &row) in rows.iter().enumerate() {
            if predicted(row) < predicted(chosen) {
                chosen = row;
            }
            fastest = fastest.min(observed(row));
            for &other in &rows[pos + 1..] {
                if observed(row) == observed(other) {
                    continue;
                }
                pairs += 1.0;
                if predicted(row) == predicted(other) {
                    ordered += 0.5;
                } else if (predicted(row) < predicted(other)) == (observed(row) < observed(other)) {
                    ordered += 1.0;
                }
            }
        }
        let regret = observed(chosen) / fastest - 1.0;
        regrets += regret;
        worst = worst.max(regret);
    }
    (count > 0).then(|| RankingError {
        groups: count,
        pairwise_accuracy: if pairs > 0.0 { ordered / pairs } else { 1.0 },
        top1_regret_mean: regrets / count as f64,
        top1_regret_max: worst,
    })
}

/// The fold each observation is held out in: the groups (an observation of none is its own), in the
/// order they first appear, dealt round over `folds` folds, or each its own where `folds` is `None`.
fn folds_of(
    observations: &[ResidualObservation],
    folds: Option<usize>,
) -> Result<(Vec<usize>, usize), BoundsError> {
    let mut group_of: BTreeMap<&str, usize> = BTreeMap::new();
    let mut groups = 0usize;
    let mut held_in: Vec<usize> = Vec::with_capacity(observations.len());
    for (idx, obs) in observations.iter().enumerate() {
        obs.validate(idx)?;
        let next = groups;
        let group = match &obs.group_id {
            Some(id) => *group_of.entry(id).or_insert(next),
            None => next,
        };
        if group == next {
            groups += 1;
        }
        held_in.push(group);
    }
    let folds = folds.unwrap_or(groups);
    if folds < 2 || folds > groups {
        return Err(invalid(format!(
            "cross-validation deals {groups} groups over 2 to {groups} folds, not {folds}"
        )));
    }
    for fold in &mut held_in {
        *fold %= folds;
    }
    Ok((held_in, folds))
}

/// Estimates every observation from a calibrator fitted by `config` to the other folds', and scores
/// the estimates.
pub fn cross_validate(
    observations: &[ResidualObservation],
    folds: Option<usize>,
    config: &FitConfig,
) -> Result<(HeldOutReport, Vec<ResidualEstimate>), BoundsError> {
    let (held_in, folds) = folds_of(observations, folds)?;
    let mut estimates: Vec<Option<ResidualEstimate>> = vec![None; observations.len()];
    for fold in 0..folds {
        let kept: Vec<&ResidualObservation> = observations
            .iter()
            .zip(&held_in)
            .filter_map(|(obs, &held)| (held != fold).then_some(obs))
            .collect();
        let calibrator = ResidualCalibrator::fit_rows(&kept, config)?;
        for ((obs, &held), estimate) in observations.iter().zip(&held_in).zip(&mut estimates) {
            if held == fold {
                *estimate = Some(calibrator.predict_with_features(
                    obs.physics_seconds,
                    Some(&obs.sku),
                    Some(&obs.family),
                    obs.features.as_deref(),
                    obs.base_is_rime,
                )?);
            }
        }
    }
    let estimates: Vec<ResidualEstimate> = estimates.into_iter().flatten().collect();
    Ok((held_out_report(observations, &estimates)?, estimates))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(sku: &str, group: Option<&str>, observed: f64) -> ResidualObservation {
        ResidualObservation {
            sku: sku.into(),
            family: "gemm".into(),
            physics_seconds: 1.0,
            observed_seconds: observed,
            features: None,
            base_is_rime: false,
            group_id: group.map(Into::into),
        }
    }

    fn estimate(seconds: f64) -> ResidualEstimate {
        ResidualEstimate::from_lognormal(1.0, seconds.ln(), 0.1).unwrap()
    }

    #[test]
    fn a_report_scores_error_order_and_the_choice_made() {
        // Of group `a`: 2.0 runs fastest, the model picks the 3.0; one of its three pairs is ordered,
        // one tied, one not. Group `b` ties its observations. The lone row ranks nothing.
        let observations = [
            observation("h100", Some("a"), 2.0),
            observation("h100", Some("a"), 3.0),
            observation("h100", Some("a"), 4.0),
            observation("b200", Some("b"), 1.0),
            observation("b200", Some("b"), 1.0),
            observation("b200", None, 5.0),
        ];
        let estimates = [3.0, 1.5, 3.0, 1.0, 2.0, 5.0].map(estimate);
        let report = held_out_report(&observations, &estimates).unwrap();
        let ranking = report.ranking.unwrap();
        assert_eq!(ranking.groups, 2);
        assert!((ranking.pairwise_accuracy - 1.5 / 3.0).abs() < 1e-12);
        assert!((ranking.top1_regret_mean - 0.25).abs() < 1e-12);
        assert!((ranking.top1_regret_max - 0.5).abs() < 1e-12);
        let errors = [0.5, 0.5, 0.25, 0.0, 1.0, 0.0];
        assert!((report.mape - errors.iter().sum::<f64>() / 6.0).abs() < 1e-12);
        let h100 = report.cells[&("h100".to_owned(), "gemm".to_owned())];
        assert_eq!(h100.rows, 3);
        assert!((h100.mape - 1.25 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn a_report_refuses_what_it_cannot_score() {
        let observations = [2.0, 1.0].map(|seconds| observation("h100", Some("a"), seconds));
        let mut estimates = [2.0, 1.0].map(estimate);
        assert!(held_out_report(&observations, &estimates).is_ok());
        estimates[0].log_mu = f64::NAN;
        assert!(held_out_report(&observations, &estimates).is_err());
        let unnamed = [2.0, 1.0].map(|seconds| observation("h100", Some(""), seconds));
        assert!(held_out_report(&unnamed, &[2.0, 1.0].map(estimate)).is_err());
    }

    #[test]
    fn each_row_is_estimated_without_its_group() {
        let observations: Vec<_> = (0..12)
            .map(|row| {
                let sku = if row % 2 == 0 { "h100" } else { "b200" };
                observation(sku, Some(["a", "b", "c"][row % 3]), 1.0 + row as f64)
            })
            .collect();
        let config = FitConfig::default();
        for folds in [None, Some(2)] {
            let (held_in, dealt) = folds_of(&observations, folds).unwrap();
            assert_eq!(dealt, folds.unwrap_or(3));
            let (report, estimates) = cross_validate(&observations, folds, &config).unwrap();
            assert_eq!((report.rows, estimates.len()), (12, 12));
            for (row, obs) in observations.iter().enumerate() {
                // A fold holds whole groups, on both SKUs.
                assert_eq!(held_in[row], held_in[row % 3]);
                let kept: Vec<_> = observations
                    .iter()
                    .zip(&held_in)
                    .filter(|&(_, &fold)| fold != held_in[row])
                    .map(|(other, _)| other.clone())
                    .collect();
                assert!(!kept.is_empty() && kept.iter().all(|other| other.group_id != obs.group_id));
                let fitted = ResidualCalibrator::fit(&kept, &config).unwrap();
                let alone = fitted.predict(1.0, Some(&obs.sku), Some(&obs.family)).unwrap();
                assert_eq!(estimates[row], alone);
            }
        }
        assert!(cross_validate(&observations, Some(4), &config).is_err());
        assert!(cross_validate(&observations[..1], None, &config).is_err());
    }
}
