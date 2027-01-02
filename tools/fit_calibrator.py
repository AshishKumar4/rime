"""Fits the residual calibrator Rime ships to GPU receipts, and scores it on groups it was not fitted on.

Label rows with device time, operation, phase and semantic shape shared across GPUs.
Use each timed kernel's actual phase, including separate dQ and dKV passes.
The five arms and the deployed selection rule use identical leave-one-workload, leave-one-SKU and leave-one-cell
folds. Every estimate is bounded by the compulsory service time. Correlations
exclude constant ranks. Regret uses the best measured time among the first K.
Fused regions without native launches contribute only to the final scalar fit.

    python tools/fit_calibrator.py rows.jsonl residual_calibrator.bin
"""

import json
import math
import os
import statistics
import sys
from pathlib import Path
from collections import Counter, defaultdict

import rime

OPTIONS = {"min_gbdt_cell_rows": 4, "gbdt_min_samples_leaf": 4}

# The kernel families the calibration and Rime's planners name, of those the receipts do.
FAMILIES = {"gemm": "gemm", "gemm_tcgen05": "gemm", "gemm_wgmma": "gemm", "attention": "attention", "recurrence": "recurrence",
            "rows": "rows", "fused": "fused"}


def sku_of(kind):
    sku = rime.facts_sku_of(kind, pinned_only=True)
    if sku is None:
        raise ValueError(f"No pinned hardware facts for {kind!r}")
    return sku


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
                "group_id": None, "floor": base}
    launches = [{
        **launch,
        "work": rime.Work(**launch["work"]),
        "programs": max(1, launch.get("programs") or 1),
        "resident": max(1, launch.get("resident") or 1),
        "warps": float(launch.get("warps") or 1),
    } for launch in row["launches"]]
    # The device clock is known only after running the candidate. Use the same
    # catalog clock as the selector and preserve the emitted launch geometry.
    physics, features = rime.facts_extract_residual_features(sku, launches, base, None)
    nodes = [rime.facts_extract_residual_features(sku, [launch], None, None)[1] for launch in launches]
    edges = row.get("edges", [(i - 1, i) for i in range(1, len(nodes))])
    return {"sku": sku, "family": family, "physics_seconds": base or physics,
            "observed_seconds": row["measured_us"] * 1e-6, "features": features, "base_is_rime": base is not None,
            "group_id": None, "floor": physics, "node_features": nodes, "edges": edges}


def workload(row):
    """The operator and phase at this exact shape, independent of the benchmark or receipt."""
    return row["operation"], row["phase"], json.dumps(row["shape"], sort_keys=True, separators=(",", ":"))


def schedules(rows):
    """Collapse repeated timings of an indistinguishable candidate before fitting or scoring."""
    by_candidate = defaultdict(list)
    for row in rows:
        identity = workload(row)
        sample = dict(row) if "node_features" in row else observation(row)
        sample["workload"] = identity
        sample["group_id"] = json.dumps(identity)
        key = (sample["sku"], sample["family"], identity, sample["physics_seconds"],
               tuple(sample["features"]), tuple(map(tuple, sample["node_features"])), tuple(map(tuple, sample["edges"])))
        by_candidate[key].append(sample)
    for repeats in by_candidate.values():
        yield dict(repeats[0], observed_seconds=statistics.median(r["observed_seconds"] for r in repeats))


def fields(obs):
    """An observation as the calibrator takes it."""
    keys = "sku", "family", "physics_seconds", "observed_seconds", "features", "base_is_rime", "group_id"
    return tuple(obs[key] for key in keys)


def ranks(values):
    """Average ranks, including tied predictions."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(order)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[start]] == values[order[end]]:
            end += 1
        for idx in order[start:end]:
            result[idx] = (start + end - 1) / 2
        start = end
    return result


def correlations(predicted, observed):
    """Spearman rho and Kendall tau-b on a group with nonconstant values."""
    a, b = ranks(predicted), ranks(observed)
    mid = (len(a) - 1) / 2
    denom = math.sqrt(sum((x - mid) ** 2 for x in a) * sum((y - mid) ** 2 for y in b))
    if not denom:
        return None
    rho = sum((x - mid) * (y - mid) for x, y in zip(a, b, strict=True)) / denom
    delta = left = right = 0
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for j in range(i):
            left += x != a[j]
            right += y != b[j]
            if x != a[j] and y != b[j]:
                delta += 1 if (x < a[j]) == (y < b[j]) else -1
    return rho, delta / math.sqrt(left * right)


def metrics(rows, predicted):
    groups = defaultdict(list)
    errors = []
    for row, seconds in zip(rows, predicted, strict=True):
        measured = row["observed_seconds"]
        errors.append(abs(seconds / measured - 1))
        if row["group_id"] is not None:
            groups[row["sku"], row["family"], row["group_id"]].append((seconds, measured))
    rhos, taus = [], []
    regrets = {k: [] for k in (1, 3, 5)}
    for group in groups.values():
        guesses, times = zip(*group, strict=True)
        if len(set(times)) < 2:
            continue
        pair = correlations(guesses, times)
        if pair is not None:
            rhos.append(pair[0])
            taus.append(pair[1])
        order = sorted(range(len(times)), key=guesses.__getitem__)
        for k, values in regrets.items():
            values.append(min(times[i] for i in order[:k]) / min(times) - 1)
    top = sorted(regrets[1])
    pos = 0.95 * (len(top) - 1)
    tail = None if not top else top[int(pos)] + (pos % 1) * (top[math.ceil(pos)] - top[int(pos)])
    return {"rows": len(rows), "groups": len(top), "correlated": len(rhos),
            "mape": statistics.fmean(errors),
            "spearman": statistics.fmean(rhos) if rhos else None,
            "kendall": statistics.fmean(taus) if taus else None,
            "p95_regret": tail,
            **{f"top{k}_regret": statistics.fmean(values) if values else None for k, values in regrets.items()}}


ARMS = ("analytic", "regression", "ranking", "graph", "hybrid", "deployed")


def report(rows, estimates):
    return {arm: metrics(rows, values) for arm, values in zip(ARMS, zip(*estimates, strict=True), strict=True)}


def main(rows_path, out_path, graph_path=None):
    with open(rows_path, encoding="utf-8") as data:
        rows = [json.loads(line) for line in data]
    dropped, observations, candidates = Counter(), [], []
    for row in rows:
        if "node_features" in row:
            # A retained launch graph must include the compulsory floor.
            # Feature 22 contains total L2 demand, which may be larger.
            candidates.append(row)
        elif not row.get("measured_us") or row.get("absolute") is False:
            dropped["non-absolute timing"] += 1
        elif row["family"] == "fused" and analytic(row) is None:
            dropped["fused row missing price"] += 1
        elif row["family"] != "fused" and not row.get("launches"):
            dropped["no launches"] += 1
        elif drifted(row):
            dropped["different configuration"] += 1
        elif row["family"] == "fused":
            observations.append(observation(row))
        else:
            candidates.append(row)
    native = list(schedules(candidates))
    observations.extend(native)
    dropped["repeat measurements pooled"] = len(candidates) - len(native)
    print(json.dumps(dict(kept=len(observations), compared=len(native), dropped=dropped)))
    examples = [fields(obs) for obs in native]
    graphs = [
        dict(node_features=obs["node_features"], global_features=obs["features"],
             edges=[(source, destination) for source, destination in obs["edges"]])
        for obs in native
    ]
    workers = len(os.sched_getaffinity(0))
    for split in ("group", "sku", "cell"):
        estimates = rime.ResidualCalibrator.compare_schedules(
            examples, graphs, [row["floor"] for row in native], [row["workload"] for row in native], split, workers,
            gbdt_ranking_weight=1.0, **OPTIONS,
        )
        print(json.dumps({split: report(native, estimates)}, allow_nan=False))
    model = rime.ResidualCalibrator.fit(
        [fields(obs) for obs in observations], gbdt_ranking_weight=1.0, **OPTIONS
    )
    groups = {}
    training = []
    for sample, graph in zip(native, graphs, strict=True):
        base = math.log(sample["physics_seconds"])
        key = (sample["sku"], sample["family"], sample["group_id"])
        group = None if key[-1] is None else str(groups.setdefault(key, len(groups)))
        training.append((graph, base, math.log(sample["observed_seconds"]) - base, group))
    ranker = rime.GraphScheduleRanker.fit_listwise(training, hidden_dim=32, num_mp_layers=1, epochs=100)
    tree_path = Path(out_path)
    graph_path = Path(graph_path) if graph_path else tree_path.with_name("schedule_ranker.bin")
    if tree_path.resolve() == graph_path.resolve():
        raise ValueError("graph and tree weights require separate paths")
    tree_path.write_bytes(model.to_bytes())
    graph_path.write_bytes(ranker.to_bytes())


if __name__ == "__main__":
    main(*sys.argv[1:])
