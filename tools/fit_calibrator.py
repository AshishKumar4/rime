"""Fits the residual calibrator Rime ships to GPU receipts, and scores it on groups it was not fitted on.

Each row is one kernel family's launches on one SKU at one config, with the device time they took; rows of one
workload compete as a group. The calibrator quotes Rime's analytic price times e to a residual it predicts from 23
dimensionless features of the launches, fitted with a within-group pairwise ranking loss. Leaving each group out in
turn, it is scored by within-group Spearman correlation and top-1 regret, against the order of the analytic price.

    python tools/fit_calibrator.py rows.jsonl residual_calibrator.bin
"""

import json
import sys
from collections import Counter, defaultdict

import numpy as np

import rime

# Device kinds by the SKU the calibration names them, the more specific first.
SKUS = (("GH200", "gh200"), ("H100", "h100"), ("B300", "b300"), ("B200", "b200"), ("A100-SXM4-80GB", "a100-80"),
        ("A100", "a100-40"), ("RTX PRO 6000", "rtxpro6000"))


# The within-group pairwise ranking loss's weight that is shipped (owner, 2026-12-20); the others are fitted beside it
# to show what it does.
SHIPPED = {"gbdt_ranking_weight": 1.0}

# The kernel families the calibration and Rime's planners name, of those the receipts do.
FAMILIES = {"gemm_tcgen05": "gemm", "gemm_wgmma": "gemm", "attention": "attention", "recurrence": "recurrence",
            "rows": "rows", "fused": "fused"}


def sku_of(kind):
    return next(sku for name, sku in SKUS if name in kind)


def analytic(row):
    """Rime's price of a row: its family's, `priced_seconds` (for XLA-fused rows), or what its emitted launches cost."""
    for key in ("family_seconds", "priced_seconds"):
        if isinstance(row.get(key), (int, float)) and row[key] > 0:
            return float(row[key])
    emitted = sum(launch["seconds"] for launch in row.get("launches") or () if launch.get("seconds"))
    return emitted if emitted > 0 else None


def drifted(row):
    """Whether the config rebuilt at the corpus's commit is not the one the receipt measured."""
    pairs = ((row.get("derived_config"), row.get("receipt_derived")), (row.get("config"), row.get("receipt_config")))
    return any(mine and theirs and mine[:len(theirs)] != theirs for mine, theirs in pairs)


def observation(row):
    """A row as Rime's planners quote a candidate: of its launches' work, programs, residency, warps and shared
    memory (or, for family `fused`, its analytic price and observed time with no native launches)."""
    sku, family, base = sku_of(row["device_kind"]), FAMILIES[row["family"]], analytic(row)
    if family == "fused":
        return {"sku": sku, "family": "fused", "physics_seconds": base,
                "observed_seconds": row["measured_us"] * 1e-6, "features": None, "base_is_rime": False,
                "group_id": row.get("group"), "floor": base}
    launches = [{
        "work": rime.Work(**launch["work"]),
        "programs": max(1, launch.get("programs") or 1),
        "resident": max(1, launch.get("resident") or 1),
        "warps": float(launch.get("warps") or 1),
        "live_regs": 0.0,
        "shared_bytes_cta": int(launch.get("shared_bytes_cta") or 0),
    } for launch in row["launches"]]
    physics, features = rime.facts_extract_residual_features(sku, launches, base, None)
    return {"sku": sku, "family": family, "physics_seconds": base or physics,
            "observed_seconds": row["measured_us"] * 1e-6, "features": features, "base_is_rime": base is not None,
            "group_id": row["group"], "floor": physics}


def fields(obs):
    """An observation as the calibrator takes it."""
    keys = "sku", "family", "physics_seconds", "observed_seconds", "features", "base_is_rime", "group_id"
    return tuple(obs[key] for key in keys)


def ranks(values):
    order = np.argsort(values, kind="stable")
    found = np.empty(len(values))
    found[order] = np.arange(len(values))
    for value in set(values):
        tied = [at for at, other in enumerate(values) if other == value]
        found[tied] = np.mean(found[tied])
    return found


def ranking(observations, predicted, family=None):
    """Mean within-group Spearman correlation, and top-1 regret's mean and 95th percentile, over groups of two or more
    whose times differ."""
    groups = defaultdict(list)
    for obs, guess in zip(observations, predicted, strict=True):
        if family is not None and obs["family"] != family:
            continue
        groups[(obs["sku"], obs["family"], obs["group_id"])].append((guess, obs["observed_seconds"]))
    rhos, regrets = [], []
    for members in groups.values():
        guesses, times = zip(*members, strict=True)
        if len(members) < 2 or len(set(times)) < 2:
            continue
        a, b = ranks(list(guesses)), ranks(list(times))
        if np.std(a) > 0:
            rhos.append(float(np.corrcoef(a, b)[0, 1]))
        picked = times[int(np.argmin(guesses))]
        regrets.append(picked / min(times) - 1)
    if not regrets:
        return 0, float("nan"), float("nan"), float("nan")
    return len(regrets), float(np.mean(rhos)), float(np.mean(regrets)), float(np.percentile(regrets, 95))


def main(rows_path, out_path):
    rows = [json.loads(line) for line in open(rows_path)]
    dropped, observations = Counter(), []
    for row in rows:
        is_fused = row.get("family") == "fused"
        if not row.get("measured_us") or row.get("absolute") is False:
            dropped["not an absolute time"] += 1
        elif is_fused and analytic(row) is None:
            dropped["fused row missing price"] += 1
        elif not is_fused and not row.get("launches"):
            dropped["not an absolute time of launches"] += 1
        elif drifted(row):
            dropped["rebuilt another config"] += 1
        else:
            observations.append(observation(row))
    print(f"{len(observations)} rows kept of {len(rows)}; dropped: {dict(dropped)}")
    priced = [obs for obs in observations if obs["base_is_rime"]]
    print(f"{len(priced)} rows have Rime's analytic price")
    print("model | groups | Spearman | top-1 regret | top-1 regret P95")
    groups, rho, regret, tail = ranking(priced, [obs["physics_seconds"] for obs in priced])
    print(f"analytic | {groups} | {rho:.3f} | {regret:.3f} | {tail:.3f}")
    for weight in 0.0, 1.0, 4.0:
        options = {"gbdt_ranking_weight": weight}
        report, estimates = rime.ResidualCalibrator.cross_validate([fields(obs) for obs in observations], None, **options)
        # As Rime quotes: never less than the physics bound.
        quoted = [max(estimate.mu_seconds, obs["floor"])
                  for obs, estimate in zip(observations, estimates, strict=True) if obs["base_is_rime"]]
        groups, rho, regret, tail = ranking(priced, quoted)
        print(f"calibrated, ranking weight {weight} | {groups} | {rho:.3f} | {regret:.3f} | {tail:.3f}"
              f" (MAPE {report.mape:.3f}, log RMSE {report.log_rmse:.3f})")
    print(f"shipped: {SHIPPED}")
    calibrator = rime.ResidualCalibrator.fit([fields(obs) for obs in observations], **SHIPPED)
    # Per family, held out with the shipped options: where the learnt residual is active, and where only the
    # family's and SKU's bias moves the analytic price.
    report, estimates = rime.ResidualCalibrator.cross_validate([fields(obs) for obs in observations], None, **SHIPPED)
    quoted = [max(estimate.mu_seconds, obs["floor"]) for obs, estimate in zip(observations, estimates, strict=True)
              if obs["base_is_rime"]]
    print("family | SKUs with the learnt residual | groups | analytic Spearman / regret | quoted Spearman / regret")
    for family in sorted({obs["family"] for obs in priced}):
        skus = sorted({obs["sku"] for obs in priced if obs["family"] == family})
        active = [sku for sku in skus if calibrator.gbdt_active_for(sku=sku, family=family)]
        before = ranking(priced, [obs["physics_seconds"] for obs in priced], family)
        after = ranking(priced, quoted, family)
        print(f"{family} | {active} of {skus} | {before[0]} | {before[1]:.3f} / {before[2]:.3f} | {after[1]:.3f} / {after[2]:.3f}")
    with open(out_path, "wb") as out:
        out.write(calibrator.to_bytes())


if __name__ == "__main__":
    main(*sys.argv[1:])
