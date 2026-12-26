"""Recompute ST-NKF scores and selection from the archived ledgers."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from forecast_external.deep_report import intervals, paired
from forecast_external.deep_likelihood import calibrated
from .checkpoint import canonical_hash, decode
from .score import check_selection, digest, write

ROOT = Path(__file__).resolve().parents[1]/"results"
FILES = {"weights1.json", "weights2.json", "weights3.json", "blocks.csv",
         "all_seeds.csv", "training.json"}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    if set(manifest["outputs"]) != FILES:
        raise ValueError("Incorrect file list")
    for key, sha in manifest["outputs"].items():
        if digest(folder/key) != sha:
            raise ValueError(f"Digest changed for {key}")
    train = json.loads((folder/"training.json").read_text())
    check_selection(train)
    if manifest["selected"] != train["selected"]:
        raise ValueError("Selected seed changed")
    ref = paired(ROOT/"forecast_external/deep/blocks.csv",
                 ROOT/"v5.10/comparison/blocks.csv",
                 ROOT/"forecast_external/transfer/blocks.csv")
    deep = read(ROOT/"forecast_external/deep/blocks.csv")
    rows = read(folder/"all_seeds.csv")
    selected = read(folder/"blocks.csv")
    if len(rows) != 3*86:
        raise ValueError("Incomplete comparison")
    out = []
    for fit in train["records"]:
        seed = fit["seed"]
        model = decode(folder/f"weights{seed}.json")
        if (canonical_hash(model)!=fit["sha256"] or model["seed"]!=seed
                or model["epoch"]!=fit["epoch"] or model["loss"]!=fit["loss"]):
            raise ValueError("Weights do not match validation record")
        subset = [{k:v for k, v in r.items() if k!="seed"}
                  for r in rows if int(r["seed"])==seed]
        if train["selected"] == seed and subset != selected:
            raise ValueError("Selected ledger changed")
        for a, b in zip(subset, deep, strict=True):
            if a["dataset"]!="SCEDC_30" or any(float(a[k]) != float(b[k])
                                               for k in ("start", "end", "events")):
                raise ValueError("Misaligned M3 panel")
        raw, online, mass, s = np.array([[float(r[k]) for k in
            ("nkf", "nkf_online", "nkf_exposure", "nkf_scale")] for r in subset]).T
        if not np.isfinite([raw, online, mass, s]).all() or (mass <= 0).any():
            raise ValueError("Invalid score table")
        scale, updated = calibrated(ref[:, 0], raw+mass, mass)
        np.testing.assert_allclose(scale, s, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(updated, online, atol=1.e-10, rtol=0.)
        paired_scores = np.c_[ref[:, :3], raw, online]
        periods = {"2020-25":slice(0, 74), "2026-Jan-Nov":slice(74, 86),
                   "2026-Nov":slice(85, 86)}
        for window, index in periods.items():
            period = paired_scores[index]
            n, score, alt, *rivals = period.sum(axis=0)
            ci = intervals(period, 6) if window=="2020-25" else None
            for i, method in enumerate(("nkf", "nkf_online")):
                lo, hi = ci[i] if ci is not None else ("", "")
                out.append(dict(seed=seed, epoch=fit["epoch"],
                                selected=int(seed==train["selected"]), window=window,
                                events=int(n), method=method, v510_nats=score,
                                rival_nats=rivals[i], gain=np.exp((score-rivals[i])/n),
                                repeat_gain=np.exp((alt-rivals[i])/n),
                                low_180d=lo, high_180d=hi))
    return out


def report(folder, check):
    data = verify(folder)
    target = folder/"summary.csv"
    if check:
        for a, b in zip(data, read(target), strict=True):
            if a.keys() != b.keys():
                raise ValueError("Wrong fields")
            for key, val in a.items():
                if isinstance(val, str):
                    if b[key]!=val:
                        raise ValueError("Changed window or label")
                else:
                    np.testing.assert_allclose(val, float(b[key]), rtol=1.e-12, atol=1.e-12)
    else:
        write(target, data)
    for row in data:
        if row["selected"]:
            print(row["window"], row["method"], row["gain"])
    print("Matched 258 seed-block scores, three fitted checkpoints and 18 comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=ROOT/"challenge_nkf")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    report(args.directory, args.check)
