"""One weekly public decision per sequence, using issued M3 and M4 inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v529.model import paired

DEST = Path(__file__).resolve().parents[1] / "results/v5.30"


def categories(p3, p4):
    """Columns represent below M3, M3 but below M4 and M4 or above."""
    probs = np.column_stack([1-p3, p3-p4, p4])
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("Incoherent threshold probabilities")
    probs = np.maximum(probs, 1e-6)
    return probs / probs.sum(axis=1, keepdims=True)


def scores(p, y):
    if p.ndim == 1:
        p = np.clip(p, 1e-6, 1-1e-6)
        return np.where(y, np.log(p), np.log1p(-p)), (p-y)**2
    return (np.log(p[np.arange(len(y)), y]),
            ((p-np.eye(3)[y])**2).sum(axis=1))


def compare(probs, y, groups):
    _, idx = np.unique(groups, return_inverse=True)
    sizes = np.bincount(idx)
    draws = np.random.default_rng(529).integers(len(sizes), size=(10000, len(sizes)))
    totals = sizes[draws].sum(axis=1)

    def bounds(x):
        sums = np.bincount(idx, weights=x)
        return np.percentile(sums[draws].sum(axis=1)/totals, [2.5, 97.5])

    l, b = scores(probs["blend"], y)
    for name, p in probs.items():
        if name == "blend":
            continue
        l0, b0 = scores(p, y)
        lo, hi = np.exp(bounds(l-l0))
        blo, bhi = bounds(b-b0)
        yield dict(reference=name, sequences=len(y), groups=len(sizes),
                   mean_log=l.mean(), reference_mean_log=l0.mean(),
                   delta_nats=(l-l0).sum(), gain=np.exp((l-l0).mean()),
                   low=lo, high=hi, brier=b.mean(), reference_brier=b0.mean(),
                   brier_delta=(b-b0).mean(), brier_low=blo, brier_high=bhi)


def summarize(d):
    if (d.empty or not d.days.eq(7).all() or d.duplicated(["vid", "threshold"]).any()
            or not d.threshold.isin([3, 4]).all() or not d.y.isin([0, 1]).all()
            or not d.gamma.between(0, 1).all() or d.panel.isna().any()):
        raise ValueError("Invalid weekly records")
    out = []
    for panel, records in d.groupby("panel"):
        a, b = [records[records.threshold == m].sort_values("vid").reset_index(drop=True)
                for m in [3, 4]]
        keys = ["vid", "component", "t0", "lat", "lon", "radius"]
        if not a[keys].equals(b[keys]) or (a.y < b.y).any():
            raise ValueError("Unpaired decisions or incoherent outcomes")
        for part in (a, b):
            part["blend"] = (part.p+part.nested)/2
            part["old_blend"] = (part.p+part.gamma)/2
        labels = {"usgs":"p", "nested":"nested", "blend":"blend"}
        joint = {key: categories(a[col].to_numpy(), b[col].to_numpy())
                 for key, col in labels.items()}
        y3, y4 = a.y.to_numpy(int), b.y.to_numpy(int)
        for row in compare(joint, y3+y4, a.component):
            out.append(dict(panel=panel, target="joint", **row))
        for target, part, y in [("M3", a, y3), ("M4", b, y4)]:
            probs = {key: part[col].to_numpy() for key, col in labels.items()}
            probs["old_blend"] = part.old_blend.to_numpy()
            for row in compare(probs, y, a.component):
                out.append(dict(panel=panel, target=target, **row))
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    table = summarize(paired(args.data))
    dest = DEST / "summary.csv"
    if args.write:
        DEST.mkdir(parents=True, exist_ok=True)
        table.to_csv(dest, index=False, mode="x")
    pd.testing.assert_frame_equal(table, pd.read_csv(dest), atol=1e-10, rtol=1e-10)
    print(table.to_string(index=False))
