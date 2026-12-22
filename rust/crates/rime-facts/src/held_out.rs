//! How a runtime model does on observations it was not fitted to.
//!
//! [`held_out_report`] scores one estimate an observation: absolute error a `(sku, family)` cell, and,
//! within each `(sku, family, group_id)` group of competing candidates, whether the model orders them as
//! they ran and what choosing its fastest costs. [`cross_validate`] makes the estimates, fitting on the
//! other groups' rows for each fold: a group is held out whole, on every SKU it ran on.

use std::collections::BTreeMap;

use crate::bounds::{BoundsError, ResidualCalibrator, ResidualEstimate, ResidualObservation};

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
        if !obs.observed_seconds.is_finite() || obs.observed_seconds <= 0.0 {
            return Err(invalid(format!(
                "observation {idx} must have a strictly positive finite time"
            )));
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
    for obs in observations {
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

/// Estimates every observation from a calibrator fitted to the other folds' (`fit`, given their
/// indices), and scores them.
pub fn cross_validate<E: From<BoundsError>>(
    observations: &[ResidualObservation],
    folds: Option<usize>,
    mut fit: impl FnMut(&[usize]) -> Result<ResidualCalibrator, E>,
) -> Result<(HeldOutReport, Vec<ResidualEstimate>), E> {
    let (held_in, folds) = folds_of(observations, folds)?;
    let mut estimates: Vec<Option<ResidualEstimate>> = vec![None; observations.len()];
    for fold in 0..folds {
        let (held, kept): (Vec<usize>, Vec<usize>) =
            (0..observations.len()).partition(|&row| held_in[row] == fold);
        let calibrator = fit(&kept)?;
        for row in held {
            let obs = &observations[row];
            estimates[row] = Some(calibrator.predict_with_features(
                obs.physics_seconds,
                Some(&obs.sku),
                Some(&obs.family),
                obs.features.as_deref(),
                obs.base_is_rime,
            )?);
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
    fn a_fold_never_fits_a_group_it_holds_out() {
        let observations: Vec<_> = (0..12)
            .map(|row| {
                let sku = if row % 2 == 0 { "h100" } else { "b200" };
                observation(sku, Some(["a", "b", "c"][row % 3]), 1.0 + row as f64)
            })
            .collect();
        for (folds, fits) in [(None, 3), (Some(2), 2)] {
            let mut fitted = Vec::new();
            let (report, estimates) = cross_validate(&observations, folds, |kept| {
                fitted.push(kept.to_vec());
                Ok::<_, BoundsError>(ResidualCalibrator::pure_physics())
            })
            .unwrap();
            assert_eq!((fitted.len(), estimates.len(), report.rows), (fits, 12, 12));
            for kept in &fitted {
                for group in ["a", "b", "c"] {
                    let rows = kept
                        .iter()
                        .filter(|&&row| observations[row].group_id.as_deref() == Some(group));
                    assert!([0, 4].contains(&rows.count()), "group {group} split by a fold");
                }
            }
            for row in 0..12 {
                assert!(fitted.iter().any(|kept| !kept.contains(&row)));
            }
        }
        let fit = |_: &[usize]| Ok::<_, BoundsError>(ResidualCalibrator::pure_physics());
        assert!(cross_validate(&observations, Some(4), fit).is_err());
        assert!(cross_validate(&observations[..1], None, fit).is_err());
    }
}
