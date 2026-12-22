"""Paired point-process scores on complete sequences of calendar blocks.

The circular bootstrap describes variation across test times, conditional on
the fitted forecasts. It does not cover parameter or catalog uncertainty.
Quiet blocks contribute their exposure both to totals and to every resample
in which they appear. Replicates with no events have no per-target score.
"""

import numpy as np
import pandas as pd


N_DRAWS = 10_000
SEED = 1729
LENGTHS = (2, 6)
MODELS = ("etas", "calibrated", "v3")
KEY = ["catalog", "period", "cut", "target", "model"]
ALIGN = ["block", "start", "end", "n"]
TERMS = ["reward", "expected", "expected_1", "expected_2"]
COUNTS = ["n_blocks", "n_active", "n"]
SCORES = KEY + COUNTS + TERMS + ["nats", "nats_per_target"]
COMPARISONS = KEY + ["ref", "ref_cut"] + COUNTS + [
    "delta_nats", "delta_per_target", "gain", "gain_1", "gain_2",
    "worst_drop6_gain", "worst_drop6_start", "worst_drop6_end",
] + [f"{field}_{size}" for size in LENGTHS for field in ("n_valid", "lo", "hi", "status")]


def _panel(rows):
    """Align all cuts and models for a single catalog, period and target."""
    series = {}
    for (cut, model), group in rows.groupby(["cut", "model"], sort=True, observed=True):
        ordered = group.sort_values("start").reset_index(drop=True)
        if not series:
            grid = ordered[ALIGN]
            start, end, counts = grid[["start", "end", "n"]].to_numpy(float).T
            if (grid.block.duplicated().any() or (end <= start).any()
                    or not np.allclose(start[1:], end[:-1], rtol=0, atol=1e-9)):
                raise ValueError("Require unique, adjacent calendar blocks")
            if (counts < 0).any() or (counts % 1 != 0).any():
                raise ValueError("Block n must be a nonnegative integer")
        elif not grid.equals(ordered[ALIGN]):
            raise ValueError(f"Mismatched block grid or n at cut={cut}, model={model}")
        series[cut, model] = ordered[TERMS].to_numpy(float)
    cuts = sorted(rows.cut.unique())
    if set(series) != {(cut, model) for cut in cuts for model in MODELS}:
        raise ValueError("Require etas, calibrated and v3 for every cut")
    return grid, cuts, series


def _pairs(cuts):
    for cut in cuts:
        for ref in ("etas", "calibrated"):
            yield (cut, "v3"), (cut, ref)
        if cut < 3 and 3 in cuts:
            for model in MODELS:
                yield (cut, model), (3, model)


def _draws(n_blocks, size):
    """Sample circular runs with replacement and trim only the final run."""
    rng = np.random.default_rng([SEED, size])
    runs = (n_blocks + size - 1) // size
    starts = rng.integers(n_blocks, size=(N_DRAWS, runs))
    draws = (starts[:, :, None] + np.arange(size)) % n_blocks
    return draws.reshape(N_DRAWS, -1)[:, :n_blocks]


def _gain(log_gain):
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(log_gain)


def _intervals(counts, deltas, size):
    """Apply identical random indices to all terms in each paired contrast."""
    draws = _draws(len(counts), size)
    n = counts[draws].sum(axis=1)
    valid = n > 0
    n_valid = int(valid.sum())
    status = "ok"
    if not counts.any():
        status = "no_targets"
    elif len(counts) < 2 * size:
        status = "short_panel"
    elif np.convolve(np.r_[counts, counts[:size - 1]], np.ones(size), "valid").max() == counts.sum():
        status = "clustered_targets"
    elif n_valid < 0.95 * N_DRAWS:
        status = "sparse_draws"

    for delta in deltas:
        if status != "ok":
            yield n_valid, np.nan, np.nan, status
            continue
        log_gain = delta[draws].sum(axis=1)[valid] / n[valid]
        # Percentile interpolation between overflowing gains can produce NaN.
        with np.errstate(invalid="ignore"):
            lo, hi = np.percentile(_gain(log_gain), [2.5, 97.5])
        if not np.isfinite([lo, hi]).all() or lo == 0:
            yield n_valid, np.nan, np.nan, "out_of_range"
        elif np.isclose(lo, hi, rtol=1e-12, atol=0):
            yield n_valid, np.nan, np.nan, "degenerate"
        else:
            yield n_valid, lo, hi, status


def _worst_drop6(grid, counts, delta):
    """Minimum remaining gain among non-wrapping deletions leaving targets."""
    if len(counts) <= 6:
        return np.nan, np.nan, np.nan
    n = counts.sum() - np.convolve(counts, np.ones(6, dtype=int), "valid")
    if not n.any():
        return np.nan, np.nan, np.nan
    net = delta.sum() - np.convolve(delta, np.ones(6), "valid")
    ratios = np.divide(net, n, out=np.full(len(n), np.inf), where=n > 0)
    i = ratios.argmin()
    return _gain(ratios[i]), grid.start.iloc[i], grid.end.iloc[i + 5]


def summarize(blocks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return score totals, then V3 contrasts and within-model contrasts vs M3.

    A gain is exp(sum of paired net nats / total targets). The two stream
    sensitivities replace both forecasts' expected counts with one stream.
    Zero-target panels retain totals and have missing per-target quantities.

    For each run length L, n_valid counts positive-target bootstrap replicates.
    As a sparse-data safeguard we withhold intervals if fewer than 2L blocks
    are available, one circular run contains all targets, fewer than 95% of
    draws contain targets, or the percentile endpoints collapse. The status
    fields explain missing intervals. These checks do not guarantee coverage.
    """
    required = KEY + ALIGN + TERMS
    if blocks[required].isna().any().any():
        raise ValueError("Missing block data")
    if not np.isfinite(blocks[["start", "end", "n"] + TERMS].to_numpy(float)).all():
        raise ValueError("Nonfinite score or block data")
    if (blocks[TERMS[1:]] < 0).any().any():
        raise ValueError("Negative expected count")

    scores, comparisons = [], []
    for (catalog, period, target), rows in blocks.groupby(
            ["catalog", "period", "target"], sort=True, observed=True):
        grid, cuts, data = _panel(rows)
        counts = grid.n.to_numpy(int)
        n = int(counts.sum())
        summary = [len(counts), np.count_nonzero(counts), n]
        denominator = n if n else np.nan
        for (cut, model), terms in data.items():
            totals = terms.sum(axis=0)
            net = (terms[:, 0] - terms[:, 1]).sum()
            scores.append([catalog, period, cut, target, model, *summary, *totals,
                           net, net / denominator])

        contrasts, deltas = [], []
        for key, ref in _pairs(cuts):
            reward, mean, first, second = (data[key] - data[ref]).T
            delta = reward - mean
            deltas.append(delta)
            gains = _gain(np.array([delta.sum(), (reward - first).sum(),
                                    (reward - second).sum()]) / denominator)
            contrasts.append([catalog, period, key[0], target, key[1], ref[1], ref[0],
                              *summary, delta.sum(), delta.sum() / denominator, *gains,
                              *_worst_drop6(grid, counts, delta)])
        for size in LENGTHS:
            for row, stats in zip(contrasts, _intervals(counts, deltas, size), strict=True):
                row.extend(stats)
        comparisons.extend(contrasts)
    return pd.DataFrame(scores, columns=SCORES), pd.DataFrame(comparisons, columns=COMPARISONS)
