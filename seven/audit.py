"""Recompute serialized totals and contrasts without importing any scorer.

The inputs are saved cell intensities and exposure streams. This checks
accounting and target alignment, not forecast generation or quadrature.
"""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd


CATALOGS = {"ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06",
            "SanJac_10", "SaltonSea_10"}
MODELS = ["etas", "calibrated", "v3"]
IDENTITY = ["eid", "t", "la", "lo", "m", "block"]
KEY = ["catalog", "cut", "target", "model"]


def require(ok, context):
    if not ok:
        raise ValueError(f"Audit failed for {context}")


def check(row, **values):
    for field, expected in values.items():
        actual = row[field]
        if isinstance(expected, (str, int, np.integer)):
            ok = actual == expected
        else:
            ok = np.isclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=True)
        require(ok, f"{row.name} {field}: {actual}, recomputed {expected}")


def resamples(counts, length):
    """Generate multiplicities one position at a time for each circular run."""
    b = len(counts)
    starts = np.random.default_rng([1729, length]).integers(
        b, size=(10000, (b + length - 1) // length))
    weights = np.zeros((10000, b))
    for j in range(b):
        weights[np.arange(10000), (starts[:, j // length] + j % length) % b] += 1
    n = np.einsum("ij,j->i", weights, counts)
    active = np.flatnonzero(counts)
    status = "ok"
    if not len(active):
        status = "no_targets"
    elif b < 2 * length:
        status = "short_panel"
    elif np.diff(np.r_[active, b + active[0]]).max() > b - length:
        status = "clustered_targets"
    elif np.count_nonzero(n) < 9500:
        status = "sparse_draws"
    return weights[n > 0], n[n > 0], status


def interval(row, delta, length, weights, n, status):
    lo = hi = np.nan
    if status == "ok":
        with np.errstate(over="ignore", invalid="ignore"):
            draws = np.einsum("ij,j->i", weights, delta)
            a, z = np.quantile(np.exp(draws / n), [.025, .975])
        if not np.isfinite([a, z]).all() or a == 0:
            status = "out_of_range"
        elif np.isclose(a, z, rtol=1e-12, atol=0):
            status = "degenerate"
        else:
            lo, hi = a, z
    check(row, **{f"n_valid_{length}": len(n), f"status_{length}": status,
                  f"lo_{length}": lo, f"hi_{length}": hi})


def deletion(row, edges, counts, delta):
    # Compare all surviving scores directly. Any minimizing span is valid on ties.
    candidates = {}
    for j in range(len(counts) - 5):
        keep = np.ones(len(counts), dtype=bool)
        keep[j:j+6] = False
        n = counts[keep].sum()
        if n:
            candidates[edges[j], edges[j+6]] = delta[keep].sum() / n
    if candidates:
        best = min(candidates.values())
        span = row.worst_drop6_start, row.worst_drop6_end
        require(span in candidates and np.isclose(candidates[span], best, rtol=1e-9,
                                                 atol=1e-10), (row.name, span))
        check(row, worst_drop6_gain=np.exp(best))
    else:
        check(row, worst_drop6_gain=np.nan, worst_drop6_start=np.nan, worst_drop6_end=np.nan)


def audit(stage, root=Path(__file__).resolve().parents[1] / "results" / "seven"):
    inputs = json.loads((root / "dev" / "inputs.json").read_text())
    require(set(inputs) == CATALOGS, "catalogs")
    period, offset = {"dev": ("val", 2), "evaluation": ("test", 3)}[stage]

    def read(name):
        df = pd.read_csv(root / stage / f"{name}.csv", dtype={"eid": str},
                         float_precision="round_trip")
        require(df.period.eq(period).all(), name)
        return df

    targets = read("targets")
    blocks = read("blocks")
    scores = read("scores").set_index(KEY, verify_integrity=True)
    pairs = read("comparisons").set_index(KEY + ["ref", "ref_cut"], verify_integrity=True)
    events = {k: v.sort_values("eid").reset_index(drop=True)
              for k, v in targets.groupby(KEY[:3], dropna=False)}
    panels = dict(tuple(blocks.groupby(KEY, dropna=False)))
    empty = targets.iloc[:0]
    n_scores = n_pairs = 0
    for name, config in inputs.items():
        dates = list(map(date.fromisoformat, config["calendar"]))
        native = int(name.split("_")[-1]) / 10
        require(config["mc"] == native and len(dates) == 5, name)
        start, end = [(d - dates[0]).days for d in dates[offset:offset+2]]
        edges = np.r_[np.arange(start, end, 30), end]
        base = events.get((name, 3, 3), empty)
        require(base.eid.is_unique and not base[IDENTITY].isna().any().any(), name)
        require(np.isfinite(base[IDENTITY[1:]].to_numpy(float)).all() and base.m.ge(3).all(), name)
        cuts = sorted({native, 3})
        for target in (3, 4):
            cohort = base[base.m >= target].reset_index(drop=True)
            indices = ((cohort.t.to_numpy() - start) // 30).astype(int)
            require((cohort.t.ge(start) & cohort.t.lt(end)).all()
                    and np.array_equal(indices, cohort.block), (name, target))
            counts = np.bincount(indices, minlength=len(edges) - 1)
            n = len(cohort)
            summary = dict(n_blocks=len(counts), n_active=np.count_nonzero(counts), n=n)
            net = {}
            contrasts = []
            for cut in cuts:
                key = name, cut, target
                data = events.pop(key, empty)
                require(data[IDENTITY].equals(cohort[IDENTITY]), (key, "targets"))
                rates = data[MODELS].to_numpy(float)
                require(np.isfinite(rates).all() and (rates > 0).all(), (key, "rates"))
                for model, rewards in zip(MODELS, np.log(rates).T):
                    k = (*key, model)
                    rows = panels.pop(k).sort_values("block")
                    actual = rows[["block", "start", "end", "n"]].to_numpy()
                    grid = np.column_stack([np.arange(len(counts)), edges[:-1], edges[1:], counts])
                    require(np.array_equal(actual, grid), (k, "calendar and counts"))
                    reward = np.zeros(len(counts))
                    np.add.at(reward, indices, rewards)
                    streams = rows[["expected_1", "expected_2"]].to_numpy(float)
                    require(np.isfinite(streams).all() and (streams >= 0).all(), k)
                    if model != "v3":
                        np.testing.assert_allclose(*streams.T, err_msg=str(k), rtol=1e-12)
                    mean = streams.mean(axis=1)
                    np.testing.assert_allclose(rows.expected, mean, rtol=1e-12, err_msg=str(k))
                    np.testing.assert_allclose(rows.reward, reward, rtol=1e-11, atol=1e-11,
                                               err_msg=str(k))
                    net[cut, model] = reward - np.vstack([mean, streams.T])
                    total = rewards.sum() - mean.sum()
                    check(scores.loc[k], **summary, reward=rewards.sum(), expected=mean.sum(),
                          expected_1=streams[:, 0].sum(), expected_2=streams[:, 1].sum(),
                          nats=total, nats_per_target=total/n if n else np.nan)
                    n_scores += 1
                    if cut < 3:
                        contrasts.append((cut, model, model, 3))
                    if model != "v3":
                        contrasts.append((cut, "v3", model, cut))

            samples = {size: resamples(counts, size) for size in (2, 6)}
            for cut, model, ref, ref_cut in contrasts:
                row = pairs.loc[name, cut, target, model, ref, ref_cut]
                diff = net[cut, model] - net[ref_cut, ref]
                total = diff.sum(axis=1)
                gains = np.exp(total / n) if n else [np.nan]*3
                check(row, **summary, delta_nats=total[0],
                      delta_per_target=total[0]/n if n else np.nan,
                      gain=gains[0], gain_1=gains[1], gain_2=gains[2])
                deletion(row, edges, counts, diff[0])
                for length, sample in samples.items():
                    interval(row, diff[0], length, *sample)
                n_pairs += 1
    require(not events and not panels and len(scores) == n_scores and len(pairs) == n_pairs,
            "unexpected records")
    print(f"{stage} audit passed for {len(targets)} target rows, {len(blocks)} blocks, "
          f"{n_scores} scores and {n_pairs} contrasts with both interval lengths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "evaluation"])
    audit(parser.parse_args().stage)
