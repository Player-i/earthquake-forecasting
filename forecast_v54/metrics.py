"""Paired daily Poisson scores and sequence-level uncertainty."""
import math

import numpy as np
import pandas as pd


def day(sequence, date, model, expected, cells):
    """Score one issued day, dropping only data-dependent factorial constants.

    expected integrates over *all* cells. Pass the integrated intensity of the
    reported cell once for each event, including repeats. The full score is
    the sum of the regional count and conditional location scores.
    """
    expected = float(expected)
    cells = np.asarray(cells, dtype=float)
    if not math.isfinite(expected) or expected < 0:
        raise ValueError("Invalid regional expectation")
    if cells.ndim != 1 or not np.isfinite(cells).all() or (cells <= 0).any():
        raise ValueError("Expected a vector of finite, positive target cell intensities")
    if (cells > expected * (1 + 1e-12)).any():
        raise ValueError("A cell exceeds the regional expectation")
    n = len(cells)
    regional = n * math.log(expected) if n else 0.
    hits = float(np.log(cells).sum())
    return dict(sequence=sequence, date=date, model=model, n=n, expected=expected,
                full=hits - expected, count=regional - expected, spatial=hits - regional)


def summary(ledger, reference="base"):
    """Compare every other model with the reference on identical issued days.

    Deltas are totals in nats. Columns ending in _nats divide by the total
    number of events, retaining the penalties on quiet days. The gain is the
    exponential of full_nats. Resample paired whole sequences with replacement.
    All-quiet draws have undefined per-event gain and are counted via the
    number of valid draws. Ties for busiest use the first sorted sequence ID.
    """
    keys = ["sequence", "date", "model"]
    scores = ["full", "count", "spatial"]
    if ledger[keys].isna().any().any() or ledger.duplicated(keys).any():
        raise ValueError("Missing keys or duplicate issued days")
    if not np.isfinite(ledger[["n", "expected", *scores]].to_numpy()).all():
        raise ValueError("Nonfinite ledger entry")
    if (ledger.n < 0).any() or (ledger.n % 1 != 0).any() or (ledger.expected < 0).any():
        raise ValueError("Invalid observed or expected count")
    if not np.allclose(ledger.full, ledger["count"] + ledger.spatial,
                       rtol=1e-12, atol=1e-10):
        raise ValueError("Inconsistent score decomposition")
    panels = {name: group.set_index(keys[:2]).sort_index()
              for name, group in ledger.groupby("model", observed=True)}
    if reference not in panels or len(panels) < 2:
        raise ValueError("Need the reference and at least one challenger")
    base = panels.pop(reference)
    counts = base.n.groupby(level="sequence", observed=True).sum().sort_index()
    n, busiest = int(counts.sum()), counts.idxmax()
    omit_n = n - int(counts[busiest])
    rng = np.random.default_rng(54)
    indices = rng.integers(len(counts), size=(2000, len(counts)))
    sample_n = counts.to_numpy()[indices].sum(axis=1)
    valid = sample_n > 0

    rows = []
    for model, panel in panels.items():
        if not panel.index.equals(base.index) or not np.array_equal(panel.n, base.n):
            raise ValueError(f"Unpaired days or event counts for {model}")
        daily = panel[scores] - base[scores]
        paired = daily.groupby(level="sequence", observed=True).sum().loc[counts.index]
        totals = paired.sum()
        rates = totals / n if n else totals * np.nan
        boot = paired.full.to_numpy()[indices].sum(axis=1)
        lo, hi = (np.quantile(boot[valid] / sample_n[valid], [.025, .975])
                  if valid.any() else (np.nan, np.nan))
        omit = paired.full.drop(busiest).sum() / omit_n if omit_n else np.nan
        rows.append(dict(
            model=model, reference=reference, sequences=len(counts), days=len(base),
            quiet_days=int((base.n == 0).sum()), n=n, expected=panel.expected.sum(),
            reference_expected=base.expected.sum(), full_delta=totals.full,
            count_delta=totals["count"], spatial_delta=totals.spatial,
            full_nats=rates.full, count_nats=rates["count"], spatial_nats=rates.spatial,
            gain=np.exp(rates.full), gain_lo=np.exp(lo), gain_hi=np.exp(hi),
            bootstrap_valid=int(valid.sum()), wins=int((paired.full > 0).sum()),
            ties=int((paired.full == 0).sum()), busiest=busiest,
            busiest_n=int(counts[busiest]), omit_n=omit_n, omit_gain=np.exp(omit)))
    return pd.DataFrame(rows)
