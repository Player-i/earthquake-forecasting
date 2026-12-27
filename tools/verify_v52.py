"""Recompute V5.2 gains, block intervals and partitions without the external catalog."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/v5.2"
ARMS = {"v3", "geometry", "recovery", "context", "v52"}
CONTRASTS = {("geometry", "v3"), ("v52", "v3"),
             ("recovery", "geometry"), ("context", "geometry"), ("v52", "geometry")}
PAIRS = CONTRASTS | {(k, r) for k in ARMS for r in ("adaptive", "regional")}
GROUPS = {"occupancy": {"previous", "new"},
          "regional_lag": {"under_1m", "1m_to_1h", "over_or_equal_1h"}}


def check_attribution(part, stats, meta):
    if set(part.partition) != set(GROUPS):
        raise ValueError("Missing or unknown diagnostic partition")
    for split, rows in part.groupby("partition"):
        if set(zip(rows.model, rows.reference)) != CONTRASTS:
            raise ValueError("Missing diagnostic comparison")
        for pair, sub in rows.groupby(["model", "reference"]):
            if len(sub) != len(GROUPS[split]) or set(sub.group) != GROUPS[split]:
                raise ValueError("Invalid groups")
            for key in ("events", "controls"):
                expected = meta["test_events" if key == "events" else key]
                if sub[key].sum() != expected or (sub[key] < 0).any():
                    raise ValueError("Incomplete partition")
            delta = (sub.log_ratio_sum - sub.count_difference) / meta["test_events"]
            np.testing.assert_allclose(delta, sub.nats_per_all_events, atol=1e-12)
            np.testing.assert_allclose(delta.sum(), stats.loc[pair, "nats"], atol=1e-10)


def verify(folder=DEFAULT, sources=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest["experiment"] != "v5.2" or len(manifest["inputs"]) != 33
            or set(manifest["outputs"]) != {"blocks.csv", "summary.csv", "attribution.csv"}):
        raise ValueError("Unexpected experiment or missing artifacts")
    for root, hashes in ((folder, manifest["outputs"]), (ROOT, manifest["sources"] if sources else {})):
        for name, expected in hashes.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
    blocks, summary, attr = (pd.read_csv(folder / name, float_precision="round_trip")
                             for name in ("blocks.csv", "summary.csv", "attribution.csv"))
    for table in (blocks, summary, attr):
        if set(table.dataset) != set(manifest["tasks"]) or not np.isfinite(table.select_dtypes("number")).all().all():
            raise ValueError("Unexpected dataset or non-finite value")
    for task, b in blocks.groupby("dataset"):
        meta = manifest["tasks"][task]
        stats = summary[summary.dataset == task].set_index(["model", "reference"])
        if not stats.index.is_unique or set(stats.index) != PAIRS:
            raise ValueError("Missing or unexpected comparison")
        for model in ("regional", "adaptive"):
            diag = meta["quadrature"][model]
            if not 0 <= diag["max_log_change"] <= .001 or diag["checked"] != min(meta["test_events"], 128):
                raise ValueError("Invalid quadrature diagnostics")
        n = b.events.to_numpy()
        if ((n < 0).any() or n.sum() != meta["test_events"] or (stats.events != n.sum()).any()
                or (stats.mc_se_nats < 0).any()):
            raise ValueError("Invalid count or integration error")
        np.testing.assert_array_equal(b.start.to_numpy()[1:], b.end.to_numpy()[:-1])
        duration = (b.end - b.start).to_numpy()
        if not (np.all(duration[:-1] == 30.) and 0 < duration[-1] <= 30.):
            raise ValueError("Invalid block boundaries")
        for (model, ref), row in stats.iterrows():
            delta = (b[model] - b[ref]).to_numpy()
            mean = delta.sum() / n.sum()
            np.testing.assert_allclose([mean, np.exp(mean)], [row.nats, row.gain], atol=1e-12)
            for k in (1, 6):
                idx = np.arange(0, len(n), k)
                score, count = np.add.reduceat(delta, idx), np.add.reduceat(n, idx)
                draw = np.random.default_rng(1).integers(len(idx), size=(2000, len(idx)))
                ratios = score[draw].sum(1) / count[draw].sum(1)
                observed = [row[f"{side}_{k * 30}d"] for side in ("low", "high")]
                np.testing.assert_allclose(np.exp(np.quantile(ratios, [.025, .975])), observed, rtol=1e-10)
        check_attribution(attr[attr.dataset == task], stats, meta)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    frame = verify(args.folder, args.sources)
    print(f"Verified {frame.dataset.nunique()} tasks and {len(frame)} paired comparisons")
    print(frame.query("model == 'v52'").pivot(index="dataset", columns="reference", values="gain"))
