"""Descriptive robustness checks, kept out of model selection."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results/stockman"


def diagnose():
    ledger = pd.read_csv(OUT/"blocks.csv", float_precision="round_trip")
    cases = pd.read_csv(OUT/"comparisons.csv", float_precision="round_trip")
    groups = {k: v.sort_values("start").reset_index(drop=True)
              for k,v in ledger.groupby(["period", "target", "cut", "model"])}
    # Pair all five overlapping tasks on the same calendar draws. This
    # estimates uncertainty in the equal-weight selection objective itself.
    overall = []
    for period in ledger.period.unique():
        pairs = [(3,3.), (3,2.5), (3,2.), (4,3.), (4,2.)]
        delta, counts = [], []
        for target, cut in pairs:
            a = groups[period, target, cut, "climbed"]
            b = groups[period, target, cut, "initial"]
            np.testing.assert_array_equal(a.start, groups[period, 3, 3., "initial"].start)
            delta.append((a.reward-a.expected)-(b.reward-b.expected))
            counts.append(a.n)
        d = np.array(delta).T
        n = np.array(counts).T
        rng = np.random.default_rng(527)
        row = dict(period=period, gain=np.exp((d.sum(0)/n.sum(0)).mean()))
        for k in (2, 6):
            ids = rng.integers(len(n), size=(10000, (len(n)+k-1)//k, 1))
            idx = ((ids+np.arange(k))%len(n)).reshape(len(ids),-1)[:, :len(n)]
            totals = n[idx].sum(1)
            keep = totals.min(1)>0
            vals = np.exp((d[idx].sum(1)[keep]/totals[keep]).mean(1))
            row[f"lo{k}"], row[f"hi{k}"] = np.quantile(vals, [.025, .975])
        overall.append(row)
    pd.DataFrame(overall).to_csv(OUT/"aggregate.csv", index=False)
    out = []
    for row in cases.itertuples():
        if row.model not in ("initial", "climbed") or row.cut != row.ref_cut:
            continue
        a = groups[row.period, row.target, row.cut, row.model]
        b = groups[row.period, row.target, row.cut, row.reference]
        delta = (a.reward-a.expected) - (b.reward-b.expected)
        n = int(a.n.sum())
        # Integrate two paired streams independently within every block.
        # Their squared difference estimates twice the single-stream variance.
        diff = (a.expected_1-b.expected_1) - (a.expected_2-b.expected_2)
        se = np.linalg.norm(diff)/(2*n)
        # Delete every contiguous run of six 30-day blocks in turn, including
        # the final possibly short block. No wraparound across calendar years.
        reduced_n = n-a.n.rolling(6).sum()
        reduced = (delta.sum()-delta.rolling(6).sum())/reduced_n.where(reduced_n > 0)
        i = int(reduced.idxmin())
        out.append(dict(period=row.period, target=row.target, cut=row.cut,
                        model=row.model, reference=row.reference, n=n,
                        mean_nats=delta.sum()/n, integration_se_nats=se,
                        gain=np.exp(delta.sum()/n), min_omit_six=np.exp(reduced.min()),
                        max_omit_six=np.exp(reduced.max()),
                        start_of_most_helpful_run=(pd.Timestamp("1981-01-01")+
                                                   pd.Timedelta(days=float(a.start[i-5]))).date(),
                        block_wins=int((delta > 0).sum()), blocks=len(a)))
    pd.DataFrame(out).to_csv(OUT/"diagnostics.csv", index=False)


if __name__ == "__main__":
    diagnose()
