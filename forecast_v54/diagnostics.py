"""Secondary checks of concentration and intensity averaging, without refitting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics


def benchmark(blocks):
    """Separate individual forecasts and averaging on the log score scale.

    All arms use the same control variate. The count term cancels from each
    averaging benefit, so it should be nonnegative, including within blocks.
    """
    rows = []
    for name, b in blocks.groupby("dataset", sort=False):
        old = b[["geometry", "recovery", "context"]].mean(axis=1)
        new = b[["spatial", "visibility", "joint"]].mean(axis=1)
        bonus3 = b.v52 - old
        bonus6 = b.v54 - (old+new)/2
        if np.minimum(bonus3, bonus6).min() < -1e-7:
            raise ValueError("Unexpected negative averaging benefit")
        change = (new-old)/2
        diff = b.v54 - b.v52
        np.testing.assert_allclose(diff, change + bonus6 - bonus3, atol=1e-8)
        n = int(b.events.sum())
        groups = np.arange(len(b)) // 6
        delta = diff.groupby(groups).sum()
        count = b.events.groupby(groups).sum()
        best = delta.idxmax()
        rows.append(dict(dataset=name, events=n, gain=np.exp(diff.sum()/n),
                         component_nats=change.sum()/n, averaging_nats=(bonus6-bonus3).sum()/n,
                         bonus3=bonus3.sum()/n, bonus6=bonus6.sum()/n,
                         groups=len(delta), wins=int((delta > 0).sum()),
                         omitted_index=best, omitted_n=int(count[best]),
                         omit_gain=np.exp((delta.sum()-delta[best])/(n-count[best]))))
    return pd.DataFrame(rows)


def concentration(ledger, model, ref, cutoff=3., horizon=7):
    rows = ledger[(ledger.cutoff == cutoff) & (ledger.horizon == horizon)]
    base, alt = [rows[rows.model == k].set_index("date").sort_index() for k in (ref, model)]
    if not base.n.equals(alt.n) or not base.sequence.equals(alt.sequence):
        raise ValueError("Misaligned dates")
    df = base[["sequence", "n"]].copy()
    df["delta"] = alt.full - base.full
    df["quiet_delta"] = df.delta.where(df.n == 0, 0.)
    df["active_delta"] = df.delta.where(df.n > 0, 0.)
    result = df.groupby("sequence").sum()
    result["gain_excluding_month"] = np.exp(
        (result.delta.sum()-result.delta)/(result.n.sum()-result.n))
    return result.reset_index()


def report(folder, output):
    output.mkdir(parents=True, exist_ok=False)
    b = pd.read_csv(folder / "benchmark/blocks.csv")
    benchmark(b).to_csv(output / "averaging.csv", index=False)
    rows = []
    for kind, model, refs, horizon in (("releases", "combined", ["base", "fixed"], 1),
                                       ("confirmation", "response", ["base", "fixed"], 7),
                                       ("count_only", "count_only", ["base", "delay"], 7)):
        ledger = pd.read_csv(folder / kind / "daily.csv", float_precision="round_trip")
        for ref in refs:
            part = ledger[(ledger.cutoff == 3) & (ledger.horizon == horizon)]
            pairs = metrics.summary(part, ref)
            rows.append(pairs[pairs.model == model].assign(sample=kind, horizon=horizon))
    pd.concat(rows).to_csv(output / "primary.csv", index=False)
    concentration(ledger, "count_only", "base").to_csv(output / "months.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.folder, args.output)
