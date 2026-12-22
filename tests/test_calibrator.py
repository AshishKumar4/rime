"""`rime.ResidualCalibrator`: its canonical bytes and digest, and its held-out report."""

from __future__ import annotations

import math

import pytest
import rime

_OPTIONS = {"gbdt_members": 2, "gbdt_max_trees": 60, "gbdt_min_samples_leaf": 2}


def _observations() -> list[tuple]:
    """Eight shapes of three candidates on two SKUs, slow where feature 13 is high."""
    rows = []
    for sku, clock in (("b200", 1.0), ("h100", 1.6)):
        for shape in range(8):
            for candidate, pressure in enumerate((0.1, 0.5, 0.9)):
                features = [0.0] * 23
                features[13], features[21] = pressure, 1.0
                priced = 1e-4 * (1 + shape) * clock
                rows.append((sku, "gemm", priced, priced * math.exp(pressure), features, None, f"{sku}/{shape}"))
    return rows


def test_a_calibrator_is_its_bytes():
    fitted = rime.ResidualCalibrator.fit(_observations(), **_OPTIONS)
    assert fitted.has_gbdt
    read = rime.ResidualCalibrator.from_bytes(fitted.to_bytes())
    assert read == fitted and read.digest() == fitted.digest()
    assert rime.ResidualCalibrator.from_dict(fitted.to_dict()).digest() == fitted.digest()
    # Where no cell was fitted, a prediction rests on what the cells that were are summed up as.
    for sku in (None, "b200", "unseen"):
        for family in (None, "gemm", "unseen"):
            assert read.predict(1.0, sku, family) == fitted.predict(1.0, sku, family)
    other = rime.ResidualCalibrator.fit(_observations(), gbdt_seed=1, **_OPTIONS)
    assert other.digest() != fitted.digest()
    with pytest.raises(ValueError, match="not the bytes"):
        rime.ResidualCalibrator.from_bytes(fitted.to_bytes()[:-1])


def test_cross_validation_scores_what_each_fold_did_not_see():
    observations = _observations()
    report, estimates = rime.ResidualCalibrator.cross_validate(observations, folds=4, **_OPTIONS)
    assert report.rows == len(observations) == len(estimates)
    assert report.groups == 16
    assert set(report.cells) == {("b200", "gemm"), ("h100", "gemm")}
    assert 0 <= report.top1_regret_mean <= report.top1_regret_max

    # The residual is a function of one feature, so shapes a fold never saw are ranked and priced by it.
    physics = [rime.ResidualCalibrator.pure_physics().predict(row[2]) for row in observations]
    unfitted = rime.facts_held_out_report(observations, physics)
    assert unfitted.pairwise_accuracy == 0.5
    assert report.pairwise_accuracy > 0.9
    assert report.mape < unfitted.mape / 2
    assert rime.facts_held_out_report(observations, estimates).mape == report.mape


def test_cross_validation_reads_each_row_once():
    listed = rime.ResidualCalibrator.cross_validate(_observations(), folds=2, gbdt_members=1, gbdt_max_trees=5)
    rows = (iter(row) for row in _observations())
    streamed = rime.ResidualCalibrator.cross_validate(rows, folds=2, gbdt_members=1, gbdt_max_trees=5)
    assert streamed[1] == listed[1]


def test_a_fold_refuses_what_fit_does():
    with pytest.raises(TypeError):
        rime.ResidualCalibrator.cross_validate(_observations(), folds=2, gbdt_depth=3)
    with pytest.raises(ValueError, match="folds"):
        rime.ResidualCalibrator.cross_validate(_observations(), folds=17)
