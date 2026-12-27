"""Verify the published ledgers without waveform, NPP or SCEDC downloads."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/v5.4"


def check_files(folder, source):
    data = json.loads((folder / "manifest.json").read_text())
    for root, key in ((source, "sources"), (folder, "outputs")):
        for name, expected in data[key].items():
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed {name}")
    return data


def check_releases(folder):
    """Verify every reported contrast from paired daily scores."""
    record = check_files(folder, ROOT / "forecast_v54")
    frozen = record.get("calibration_sha256")
    if frozen and sha256((RESULTS / "releases/calibration.json").read_bytes()).hexdigest() != frozen:
        raise ValueError("Inconsistent release model")
    ledger = pd.read_csv(folder / "daily.csv", float_precision="round_trip")
    if ledger.duplicated(["cutoff", "horizon", "date", "model"]).any():
        raise ValueError("Overlapping issues in one task")
    expected = pd.read_csv(folder / "summary.csv")
    groups = ["cutoff", "horizon"]
    for task, group in ledger.groupby(groups):
        rows = expected.groupby(groups).get_group(task)
        for ref, pairs in rows.groupby("reference"):
            obtained = metrics.summary(group, reference=ref).set_index("model")
            for name, report in pairs.set_index("model").iterrows():
                other = obtained.loc[name]
                for col in other.index:
                    if col in ("reference", "busiest"):
                        if report[col] != other[col]:
                            raise ValueError(f"Mismatch in {col}")
                    else:
                        np.testing.assert_allclose(float(report[col]), float(other[col]),
                                                   atol=1e-9, rtol=1e-9)
    return len(expected)


def check_benchmark(folder):
    """Reconstruct gains and resample paired 30-day and 180-day groups."""
    check_files(folder, ROOT)
    scores = pd.read_csv(folder / "summary.csv")
    blocks = pd.read_csv(folder / "blocks.csv")
    if len(scores) != 7*23 or scores.duplicated(["dataset", "model", "reference"]).any():
        raise ValueError("Incomplete benchmark")
    for row in scores.itertuples():
        b = blocks[blocks.dataset == row.dataset]
        n = b.events.to_numpy()
        diff = (b[row.model] - b[row.reference]).to_numpy()
        if n.sum() != row.events or not np.all(b.start.to_numpy()[1:] == b.end.to_numpy()[:-1]):
            raise ValueError("Mismatched events or block edges")
        np.testing.assert_allclose([row.nats, row.gain],
                                   [diff.sum()/n.sum(), np.exp(diff.sum()/n.sum())], atol=1e-10)
        for k in (1, 6):
            idx = np.arange(0, len(b), k)
            draw = np.random.default_rng(1).integers(0, len(idx), (2000, len(idx)))
            ratios = np.add.reduceat(diff, idx)[draw].sum(1) / np.add.reduceat(n, idx)[draw].sum(1)
            reported = [getattr(row, f"{stat}_{k*30}d") for stat in ("low", "high")]
            np.testing.assert_allclose(reported, np.exp(np.percentile(ratios, [2.5, 97.5])),
                                       atol=1e-10, rtol=1e-9)
    prior = pd.read_csv(ROOT / "results/v5.2/summary.csv")
    same = scores.merge(prior, on=["dataset", "model", "reference", "events"], validate="one_to_one")
    if len(same) != 105:
        raise ValueError("Missing reference comparisons")
    print("Maximum absolute previous-score difference in nats",
          (same.nats_x - same.nats_y).abs().max())
    return len(scores)


if __name__ == "__main__":
    for directory in ("releases", "confirmation", "count_only"):
        print(directory, check_releases(RESULTS / directory), "contrasts verified")
    print("benchmark", check_benchmark(RESULTS / "benchmark"), "contrasts verified")
