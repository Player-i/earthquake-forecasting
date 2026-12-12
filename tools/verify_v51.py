"""Reproduce v5.1 gains and block intervals from the committed score ledger.

The default check needs only NumPy and pandas. Use --sources at the version that
published this run to verify the implementation and archived settings as well.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results" / "v5.1"
PAIRS = {("v5", "regional"), ("v5", "adaptive"), ("v5", "v3"),
         ("v3", "regional"), ("v3", "adaptive")}


def verify(folder=DEFAULT, sources=False):
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["experiment"] != "v5.1" or set(meta["outputs"]) != {"summary.csv", "blocks.csv"}:
        raise ValueError("Unknown or incomplete artifact set")
    for root, hashes in ((folder, meta["outputs"]), (ROOT, meta["sources"] if sources else {})):
        for rel, expected in hashes.items():
            if hashlib.sha256((root / rel).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {rel}")
    summary = pd.read_csv(folder / "summary.csv", float_precision="round_trip")
    blocks = pd.read_csv(folder / "blocks.csv", float_precision="round_trip")
    if set(blocks.dataset) != set(summary.dataset) or set(meta["tasks"]) != set(blocks.dataset):
        raise ValueError("Mismatched task lists")
    for name, b in blocks.groupby("dataset"):
        stats = summary[summary.dataset == name]
        if len(stats) != len(PAIRS) or set(zip(stats.model, stats.reference)) != PAIRS:
            raise ValueError(f"Missing or duplicate comparisons for {name}")
        np.testing.assert_array_equal(b.start.to_numpy()[1:], b.end.to_numpy()[:-1])
        lengths = (b.end - b.start).to_numpy()
        if not np.allclose(lengths[:-1], 30.) or not 0 < lengths[-1] <= 30.:
            raise ValueError(f"Invalid time blocks for {name}")
        counts = b.events.to_numpy()
        if (counts < 0).any() or counts.sum() <= 0:
            raise ValueError(f"Invalid number of events in {name}")
        for row in stats.itertuples():
            if row.events != counts.sum() or not np.isfinite(row.mc_se_nats) or row.mc_se_nats < 0:
                raise ValueError(f"Invalid count or integration error for {name}")
            delta = (b[row.model] - b[row.reference]).to_numpy()
            mean = delta.sum() / counts.sum()
            np.testing.assert_allclose([mean, np.exp(mean)], [row.nats, row.gain], rtol=1e-10)
            for group in (1, 6):
                starts = np.arange(0, len(b), group)
                scores = np.add.reduceat(delta, starts)
                weights = np.add.reduceat(counts, starts)
                draws = np.random.default_rng(1).integers(len(starts), size=(2000, len(starts)))
                ratios = scores[draws].sum(1) / weights[draws].sum(1)
                expected = np.exp(np.quantile(ratios, [.025, .975]))
                observed = [getattr(row, f"{side}_{30 * group}d") for side in ("low", "high")]
                np.testing.assert_allclose(expected, observed, rtol=1e-10)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    results = verify(args.folder, args.sources)
    for (model, reference), rows in results.groupby(["model", "reference"]):
        gains = rows.gain
        print(f"{model} vs {reference}: {len(rows)} tasks, min {gains.min():.4f}, "
              f"median {gains.median():.4f}, >=1.5x {(gains >= 1.5).sum()}, >=2x {(gains >= 2).sum()}")
