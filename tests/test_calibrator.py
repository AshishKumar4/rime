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


def test_stage2_native_pricing_quote_emitted_and_region_facts():
    from typing import NamedTuple

    class _Launch(NamedTuple):
        name: str
        work: rime.Work
        programs: int
        resident: int
        warps: float
        live: tuple[int, ...] = ()
        shared_bytes_cta: int | None = None

    b200 = rime.facts_target_by_sku("b200", "sm_100a")
    assert b200 is not None
    assert not rime.Work(kernels=1.0).has_lean_work
    assert not rime.Work(issue_excess=4.0).has_lean_work
    work = rime.Work(device_bytes=2e8, flops=2e12, kernels=1.0)
    assert work.has_lean_work

    launches = [
        _Launch("gemm", work, 148, 2, 8.0, (96, 128), 65536),
        _Launch("gemm", work, 74, 1, 4.0, (), None),
    ]
    prof = rime.NodeSiliconProfile.catalog("b200")
    quoted = rime.facts_quote_emitted(launches, b200, family="gemm", profile=prof)
    expected_0 = rime.facts_launch_seconds(work, 148, b200, resident=2, warps=8.0)
    expected_1 = rime.facts_launch_seconds(work, 74, b200, resident=1, warps=4.0)
    assert quoted["total"] == pytest.approx(expected_0 + expected_1)
    assert quoted["by_kernel"] == {"gemm": pytest.approx(quoted["total"])}
    assert "per_kernel" not in quoted
    assert quoted["launch_inputs"][0]["work"] is work
    assert quoted["launch_inputs"][0]["live_regs"] == 128.0
    assert quoted["launch_inputs"][0]["shared_bytes_cta"] == 65536
    assert "shared_bytes_cta" not in quoted["launch_inputs"][1]
    assert quoted["calibrated"] == pytest.approx(
        rime.facts_calibrated_seconds(
            b200, "gemm", quoted["launch_inputs"], quoted["total"], profile=prof
        )
    )
    minimal = rime.facts_quote_emitted(launches, b200, by_kernel=False)
    assert minimal["total"] == pytest.approx(quoted["total"])
    assert "by_kernel" not in minimal and "per_kernel" not in minimal
    nameless = rime.facts_quote_emitted(
        [{"work": work, "programs": 148, "resident": 2, "warps": 8.0, "live_regs": 128.0, "shared_bytes_cta": 65536}],
        b200,
        family="gemm",
        profile=prof,
        by_kernel=False,
    )
    assert nameless["total"] == pytest.approx(expected_0)
    assert nameless["launch_inputs"][0]["work"] is work
    from tools.fit_calibrator import observation

    receipt = {
        "device_kind": "NVIDIA H100 80GB HBM3", "family": "gemm_wgmma", "group": "same-problem",
        "measured_us": 200.0, "family_seconds": 0.0003, "sm_clock_mhz": 1575.0,
        "launches": [{
            "work": {"device_bytes": 2e8, "flops": 2e12, "kernels": 1.0},
            "programs": 148, "resident": 2, "warps": 8.0, "live": [96, 128], "wave_slots": 124,
        }],
    }
    sample = observation(receipt)
    replayed = dict(nameless["launch_inputs"][0], wave_slots=124)
    del replayed["shared_bytes_cta"]
    floor, features = rime.facts_extract_residual_features("h100", [replayed], receipt["family_seconds"])
    assert (sample["floor"], sample["features"]) == (floor, features)

    # A cluster can occupy fewer slots than the full set of resident CTAs.
    # Replaying the result must preserve both the analytic price and the rank features.
    clustered = rime.facts_quote_emitted(
        [dict(nameless["launch_inputs"][0], wave_slots=132)], b200, family="gemm", by_kernel=False
    )
    assert clustered["total"] > nameless["total"]
    replay = rime.facts_quote_emitted(clustered["launch_inputs"], b200, family="gemm", by_kernel=False)
    assert replay["total"] == clustered["total"]
    assert replay["calibrated"] == clustered["calibrated"]
    launch = clustered["launch_inputs"]
    floor, _ = rime.facts_extract_residual_features("b200", launch)
    full, _ = rime.facts_extract_residual_features("b200", nameless["launch_inputs"])
    assert floor > full
    unconstrained = dict(nameless["launch_inputs"][0], wave_slots=4 * 148)
    assert rime.facts_extract_residual_features("b200", [unconstrained]) == (
        rime.facts_extract_residual_features("b200", nameless["launch_inputs"])
    )
    assert rime.facts_quote_emitted([unconstrained], b200, by_kernel=False)["total"] == nameless["total"]
    assert "by_kernel" not in nameless and "per_kernel" not in nameless
    ordered = rime.facts_quote_emitted(launches, b200, by_kernel=False, per_kernel=True)
    assert "by_kernel" not in ordered
    assert ordered["per_kernel"] == [("gemm", pytest.approx(expected_0)), ("gemm", pytest.approx(expected_1))]
    assert rime.facts_calibrated_seconds("unknown-device", "gemm", quoted["launch_inputs"], 0.003) == 0.003

    # Direct fused-equation pricing applies min_kernels launch floor, semantic CSE dedup, and strict validation.
    eqs = [
        {
            "prim_name": "add",
            "in_ids": [0, 1],
            "out_ids": [2],
            "in_shapes": [[64, 128], [64, 128]],
            "in_dtypes": ["bfloat16", "bfloat16"],
            "out_shapes": [[64, 128]],
            "out_dtypes": ["bfloat16"],
        },
        {
            "prim_name": "reduce_precision",
            "in_ids": [2],
            "out_ids": [3],
            "in_shapes": [[64, 128]],
            "in_dtypes": ["float32"],
            "out_shapes": [[64, 128]],
            "out_dtypes": ["float32"],
            "is_language": False,
            "is_entrywise": True,
            "reduce_precision_bits": (8, 7),
        },
    ]
    priced = rime.facts_price_fused_equations(eqs, [16384.0, 16384.0], b200, min_kernels=1.0)
    assert priced["work"].kernels == 1.0
    assert priced["work"].operations == 8192.0
    assert priced["work"].integer_operations == 8192.0 * 8.0
    assert priced["work"].device_bytes == 32768.0 + 64 * 128 * 4.0
    assert priced["extra"] == 0.0
    fused_pieces = rime.facts_fused_pieces(priced["work"], b200)
    fused_span = rime.facts_spanned(priced["work"], rime.facts_step_latency(b200, device=True))[0]
    assert priced["seconds"] == pytest.approx(max(*fused_pieces, fused_span))

    # Identical reduce_sum(x) deduplicates to 1 kernel; distinct equal-shaped operands stay 2 kernels.
    red_a = {
        "prim_name": "reduce_sum",
        "in_ids": [0],
        "out_ids": [10],
        "in_shapes": [[64, 128]],
        "in_dtypes": ["float32"],
        "out_shapes": [[64]],
        "out_dtypes": ["float32"],
        "reduce_axes": [1],
    }
    red_dup = {**red_a, "out_ids": [11]}
    red_distinct = {**red_a, "in_ids": [1], "out_ids": [11]}
    assert rime.facts_price_fused_equations([red_a, red_dup], [], b200)["work"].kernels == 1.0
    assert rime.facts_price_fused_equations([red_a, red_distinct], [], b200)["work"].kernels == 2.0
    with pytest.raises(ValueError, match="live_outs"):
        rime.facts_price_fused_equations([{**eqs[1], "live_outs": []}], [], b200)

    # Region algebraic facts: dtype limits, reduction facts, contraction facts.
    assert rime.algebra_dtype_limits("bfloat16") == (127, -126)
    assert rime.algebra_dtype_limits("float16") == (15, -14)
    assert rime.algebra_dtype_limits("int32") is None
    assert rime.algebra_reduction_fact("reduce_sum", "bfloat16", "bfloat16", True, 128) == (7, True)
    assert rime.algebra_reduction_fact("reduce_sum", "bfloat16", "bfloat16", True, 129) == (8, False)
    assert rime.algebra_contraction_fact(256) == (8, True)
    assert rime.algebra_contraction_fact(257) == (9, False)
