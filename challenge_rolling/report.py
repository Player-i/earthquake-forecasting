"""Replay rolling ETAS aggregation without training, downloading or PyTorch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_external import deep_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INPUTS = [RESULTS/"forecast_external/deep/blocks.csv", RESULTS/"v5.10/comparison/blocks.csv",
          RESULTS/"forecast_external/transfer/blocks.csv"]
BASES = ("refit_regional", "refit_adaptive")
EXTRA = tuple(k+s for k in BASES for s in ("", "_online", "_reset"))
RIVALS = deep_report.RIVALS + EXTRA


def digests(paths):
    return {str(p.relative_to(ROOT)) if p in INPUTS else p.name:
            hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def adjust(rows):
    """Predict from closed counts and raw exposures, carrying or resetting at 2026."""
    n = rows.events.to_numpy()
    for key in BASES:
        q = rows[key+"_exposure"].to_numpy()
        raw = rows[key].to_numpy()
        if not (np.isfinite([raw, q]).all() and (q > 0).all()):
            raise ValueError("Invalid refit values")

        def scale(a, b):
            return np.clip((200 + np.r_[0, np.cumsum(a[:-1])]) /
                           (200 + np.r_[0., np.cumsum(b[:-1])]), .6, 1.5)

        carry = scale(n, q)
        reset = np.r_[carry[:74], scale(n[74:], q[74:])]
        for label, factor in (("_online", carry), ("_reset", reset)):
            rows[key+label+"_scale"] = factor
            rows[key+label] = raw + n*np.log(factor) - (factor-1.)*q


def summarize(rows):
    data = deep_report.paired(*INPUTS)
    original = pd.read_csv(INPUTS[0])
    if not rows[list(original.columns[:4])].equals(original.iloc[:, :4]):
        raise ValueError("Panel mismatch")
    replay = rows.copy()
    adjust(replay)
    for key in BASES:
        for suffix in ("_online", "_reset", "_online_scale", "_reset_scale"):
            field = key + suffix
            np.testing.assert_allclose(rows[field], replay[field], atol=1.e-10, rtol=0.)
    all_values = np.column_stack([data, replay[list(EXTRA)]])
    table = []
    for period, matrix in (("2020-25", all_values[:74]), ("2026-Jan-Nov", all_values[74:]),
                           ("2026-Nov", all_values[-1:])):
        x = matrix.sum(0)
        n, v, repeat = x[:3]
        scores = x[3:]
        best = RIVALS[int(np.argmax(scores))]
        bounds = {k: deep_report.intervals(matrix, k) for k in (1, 6)} if period == "2020-25" else {}
        for i, ref in enumerate((*RIVALS, "best_of_fourteen")):
            score = scores[i] if i < len(scores) else scores.max()
            row = dict(dataset="SCEDC_30", window=period, events=int(n), reference=ref,
                       best_rival=best, v510_nats=v, rival_nats=score, gain=np.exp((v-score)/n),
                       repeat_gain=np.exp((repeat-score)/n))
            for k in (1, 6):
                lo, hi = bounds[k][i] if k in bounds else (np.nan, np.nan)
                row[f"low_{30*k}d"], row[f"high_{30*k}d"] = lo, hi
            table.append(row)
    return pd.DataFrame(table)


def verify(directory):
    meta = json.loads((directory/"manifest.json").read_text())
    if (digests(INPUTS) != meta["inputs"] or
            digests([directory/"blocks.csv", directory/"summary.csv"]) != meta["outputs"]):
        raise ValueError("Benchmark ledger changed")
    new = summarize(pd.read_csv(directory/"blocks.csv", float_precision="round_trip"))
    stored = pd.read_csv(directory/"summary.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(new, stored, rtol=1.e-11, atol=1.e-11)
    return new[new.reference == "best_of_fourteen"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS/"challenge_rolling")
    print(verify(parser.parse_args().folder).to_string(index=False))
