"""Recompute Stockman-style scores and paired intervals from a block ledger alone.

The unit of resampling is the entire paired block, including its count and
exposure. Intervals describe time variability conditional on fitted models
and numerical integration draws. No model fitting or selection occurs here.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "stockman"
KEYS = ["period", "target", "cut", "model"]
NUMERIC = ["target", "cut", "block", "start", "end", "n", "reward",
           "temporal_reward", "expected", "expected_1", "expected_2"]


def paired(delta, events):
    """Exponentiate the summed log score difference per target in each draw.

    As in V5.27, draw circular runs of 2 or 6 adjacent blocks. Truncate the
    last run at the original number of blocks. Omit zero-target resamples,
    never zero-target blocks within a nonempty resample.
    """
    d = np.asarray(delta, dtype=float)
    n = np.asarray(events, dtype=float)
    if (d.ndim != 1 or d.shape != n.shape or not np.isfinite(d).all()
            or not np.isfinite(n).all() or not n.any() or (n < 0).any()
            or (n != np.floor(n)).any()):
        raise ValueError("Need paired finite scores and nonnegative counts with at least one target")
    mean = d.sum() / n.sum()
    result = dict(nats=d.sum(), nats_per_event=mean, gain=np.exp(mean))
    rng = np.random.default_rng(527)
    for length in (2, 6):
        runs = (d.size + length - 1) // length
        starts = rng.integers(d.size, size=(10_000, runs, 1))
        index = (starts + np.arange(length)) % d.size
        index = index.reshape(len(index), -1)[:, :d.size]
        den = n[index].sum(axis=1)
        good = den > 0
        estimates = np.exp(d[index].sum(axis=1)[good] / den[good])
        result[f"lo{length}"], result[f"hi{length}"] = np.quantile(estimates, [.025, .975])
    return result


def check_ledger(df):
    missing = set(KEYS + NUMERIC) - set(df)
    if missing:
        raise ValueError(f"Missing fields {sorted(missing)}")
    if (df.empty or df[KEYS].isna().any().any() or not np.isfinite(df[NUMERIC]).all().all()
            or df.duplicated(KEYS + ["block"]).any()):
        raise ValueError("Missing, nonfinite or duplicate block data")
    if ((df.cut > df.target).any() or (df.n < 0).any() or (df.n % 1 != 0).any()
            or (df.end <= df.start).any() or (df.expected < 0).any()):
        raise ValueError("Invalid magnitude cut, count, interval or exposure")
    if not np.allclose(df.expected, .5 * (df.expected_1 + df.expected_2), rtol=1e-8, atol=1e-8):
        raise ValueError("Expected counts do not match the two integration streams")


def aligned(panel):
    """Reject shifted windows, mismatched target populations and missing pairs."""
    tables = {}
    reference = None
    for key, group in panel.groupby(["cut", "model"], sort=False):
        g = group.sort_values("start").reset_index(drop=True)
        ids = g[["block", "start", "end", "n"]].to_numpy()
        if (not np.array_equal(ids[1:, 1], ids[:-1, 2])
                or not np.all(np.diff(ids[:, 0]) == 1)):
            raise ValueError(f"Noncontiguous blocks for {key}")
        if reference is None:
            reference = ids
        elif not np.array_equal(ids, reference):
            raise ValueError(f"Unpaired window or event count for {key}")
        if not g.n.sum():
            raise ValueError("Cannot score per target in an empty panel")
        tables[key] = g
    models = set(panel.model)
    if not {"etas", "initial"} <= models or any((c, m) not in tables
                                               for c in panel.cut.unique() for m in models):
        raise ValueError("Missing model for a paired comparison")
    return tables


def summarize(df):
    check_ledger(df)
    scores, contrasts = [], []
    for (period, target), panel in df.groupby(["period", "target"], sort=False):
        tables = aligned(panel)
        for (cut, model), g in tables.items():
            n = int(g.n.sum())
            total = g.reward.sum() - g.expected.sum()
            tll = g.temporal_reward.sum() - g.expected.sum()
            scores.append(dict(period=period, target=target, cut=cut, model=model,
                               blocks=len(g), n=n, expected=g.expected.sum(), log_score=total,
                               joint=total/n, temporal=tll/n, spatial=(total-tll)/n))

        def compare(cut, model, ref_cut, reference):
            a, b = tables[cut, model], tables[ref_cut, reference]
            n = int(a.n.sum())
            reward = a.reward - b.reward
            temporal_reward = a.temporal_reward - b.temporal_reward
            d = reward - (a.expected - b.expected)
            row = dict(period=period, target=target, cut=cut, model=model,
                       ref_cut=ref_cut, reference=reference, n=n, **paired(d, a.n),
                       temporal_delta=(temporal_reward.sum() - a.expected.sum() + b.expected.sum()) / n,
                       spatial_delta=(reward.sum() - temporal_reward.sum()) / n,
                       gain_1=np.exp((reward - a.expected_1 + b.expected_1).sum() / n),
                       gain_2=np.exp((reward - a.expected_2 + b.expected_2).sum() / n),
                       log_gap_recovered=np.nan)
            # The apparent gap is the learner with richer history vs M3-only
            # ETAS. Report the fraction closed by enriching ETAS alone. It can
            # be negative if the extra history hurts, or >1 if ETAS overtakes.
            if cut < ref_cut and model in ("initial", "climbed") and reference in ("etas", "calibrated") and d.sum() > 0:
                rich = tables[cut, reference]
                recovered = (rich.reward - rich.expected - b.reward + b.expected).sum()
                row["log_gap_recovered"] = recovered / d.sum()
            contrasts.append(row)

        for cut in sorted(panel.cut.unique(), reverse=True):
            compare(cut, "initial", cut, "etas")
            if (cut, "calibrated") in tables:
                compare(cut, "initial", cut, "calibrated")
            if (cut, "climbed") in tables:
                compare(cut, "climbed", cut, "etas")
                compare(cut, "climbed", cut, "initial")
                if (cut, "calibrated") in tables:
                    compare(cut, "climbed", cut, "calibrated")
            if cut < 3 and (3., "etas") in tables:
                compare(cut, "etas", 3., "etas")
                if (cut, "calibrated") in tables:
                    compare(cut, "calibrated", 3., "calibrated")
                for model in ("initial", "climbed"):
                    if (cut, model) in tables:
                        compare(cut, model, 3., model)
                        compare(cut, model, 3., "etas")
                        if (cut, "calibrated") in tables:
                            compare(cut, model, 3., "calibrated")
    return pd.DataFrame(scores), pd.DataFrame(contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT, help="Directory containing blocks.csv")
    folder = p.parse_args().folder
    scores, comparisons = summarize(pd.read_csv(folder / "blocks.csv", float_precision="round_trip"))
    scores.to_csv(folder / "scores.csv", index=False)
    comparisons.to_csv(folder / "comparisons.csv", index=False)
    print(f"Saved {len(scores)} scores and {len(comparisons)} comparisons to {folder}")


if __name__ == "__main__":
    main()
