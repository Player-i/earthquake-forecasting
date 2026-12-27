"""Verify both reported tables from anonymous.csv using only NumPy and Python.

Run with python check_signals.py in any working directory. The three CSVs
must be beside this script. The checker reads no catalogs and fits no models.
"""
import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 20_000
MODELS = ("matched", "model", "lead", "joint", "temporal")
QUANTILES = (0.003125, 0.025, 0.975, 0.996875)


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def flag(value):
    return {"True": True, "False": False, "0": False, "1": True}[value]


def sample(rng, size):
    return rng.multinomial(size, np.full(size, 1 / size), size=N)


def ranking(blocks, index, y, p):
    """Count within-region pairs by searching sorted scores of nonhits.

    Row zero is the observed sample. Later rows independently resample
    quarters inside each region. Each pair gets the product of its two
    quarter multiplicities, including pairs in the same quarter.
    """
    rng = np.random.default_rng(41237)
    pairs = np.zeros(N + 1)
    points = np.zeros((N + 1, len(MODELS)))
    for site in sorted({region for region, _ in blocks}):
        ids = [i for i, (region, _) in enumerate(blocks) if region == site]
        size = len(ids)
        weights = np.vstack((np.ones(size), sample(rng, size)))
        hit = y & np.isin(index, ids)
        if not hit.any():
            continue
        slots = index[hit] - ids[0]  # Sorted blocks for a region are contiguous.
        hit_counts = np.bincount(slots, minlength=size)
        hit_scores = p[hit]
        for q, block_id in enumerate(ids):
            misses = np.sort(p[(index == block_id) & ~y], axis=0)
            if not len(misses):
                continue
            # The midpoint of the left and right insertion ranks gives half
            # credit to ties. Sum these ranks by the hit's quarter.
            ranks = np.zeros((size, len(MODELS)))
            for j, scores in enumerate(misses.T):
                left = np.searchsorted(scores, hit_scores[:, j], side="left")
                right = np.searchsorted(scores, hit_scores[:, j], side="right")
                np.add.at(ranks[:, j], slots, (left + right) / 2)
            pairs += weights[:, q] * (weights @ hit_counts) * len(misses)
            points += weights[:, q, None] * (weights @ ranks)
    valid = pairs > 0
    return (points[valid, 1:] - points[valid, :1]) / pairs[valid, None]


def reconstruct(data, k):
    rows = [r for r in data if flag(r["below" + k])]
    if not rows:
        raise ValueError(f"No eligible rows for threshold {k}")
    y = np.array([flag(r["y" + k]) for r in rows])
    p = np.array([[float(r[m + k]) for m in MODELS] for r in rows])
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError(f"Invalid probabilities for threshold {k}")
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    loss = np.where(y[:, None], -np.log(clipped), -np.log1p(-clipped))
    single = np.array([flag(r["single"]) for r in rows])
    groups = dict(all=np.ones(len(rows), bool), single=single, multiple=~single,
                  disjoint=np.array([flag(r["disjoint"]) for r in rows]))
    calibration = []
    for label, mask in groups.items():
        if not mask.any():
            continue
        totals = loss[mask].sum(axis=0)
        for j, name in enumerate(MODELS):
            calibration.append(dict(
                k=k, model=name, subset=label, n=int(mask.sum()), hits=int(y[mask].sum()),
                expected=p[mask, j].sum(), loss=totals[j] / mask.sum(),
                reduction_pct=100 * (1 - totals[j] / totals[0]),
                hit_loss=loss[mask & y, j].sum(), nonhit_loss=loss[mask & ~y, j].sum()))

    labels = [(r["region"], r["quarter"]) for r in rows]
    blocks = sorted(set(labels))
    lookup = {key: i for i, key in enumerate(blocks)}
    index = np.array([lookup[key] for key in labels])
    mass = np.zeros((len(blocks), len(MODELS)))
    np.add.at(mass, index, loss)
    # For log loss each draw samples from all region-quarter blocks together.
    resampled = sample(np.random.default_rng(2493), len(blocks)) @ mass
    sums = np.vstack((loss.sum(axis=0), resampled))
    reductions = 100 * (1 - sums[:, 1:] / sums[:, :1])
    auc = ranking(blocks, index, y, p)
    signals = []
    for metric, values in (("loss_reduction_pct", reductions), ("within_auc_change", auc)):
        if len(values) < 2:
            continue
        bounds = np.quantile(values[1:], QUANTILES, axis=0)
        for j, name in enumerate(MODELS[1:]):
            lower, low95, high95, upper = bounds[:, j]
            signals.append(dict(
                k=k, model=name, metric=metric, estimate=values[0, j],
                low95=low95, high95=high95, adjusted_low=lower, adjusted_high=upper,
                draws=len(values) - 1, hits=int(y.sum()), n=len(y),
                planned=name in ("model", "lead")))
    return signals, calibration


def verify(filename, expected, dimension):
    def key(row):
        return row["k"], row["model"], row[dimension]

    pending = {key(row): row for row in expected}
    for actual in read(filename):
        label = key(actual)
        if label not in pending:
            raise ValueError(f"{filename} duplicate or unexpected row {label}")
        target = pending.pop(label)
        if actual.keys() != target.keys():
            raise ValueError(f"{filename} unexpected columns {actual.keys() ^ target.keys()}")
        for field, want in target.items():
            got = actual[field]
            if isinstance(want, (str, int, bool)):
                ok = got == str(want)
            else:
                ok = math.isclose(float(got), want, rel_tol=1e-10, abs_tol=1e-10)
            if not ok:
                raise ValueError(f"{filename} {label} {field} reported {got}, computed {want}")
    if pending:
        raise ValueError(f"{filename} missing rows {list(pending)}")
    print(f"Verified all fields in {len(expected)} rows of {filename}")


if __name__ == "__main__":
    data = read("anonymous.csv")
    signals, calibration = [], []
    for threshold in ("4", "5"):
        contrasts, groups = reconstruct(data, threshold)
        signals.extend(contrasts)
        calibration.extend(groups)
    verify("signals.csv", signals, "metric")
    verify("calibration.csv", calibration, "subset")
