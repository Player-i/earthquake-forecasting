"""Check training cutoffs, calibration paths and paired expanding-window scores offline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from challenge_ml import report as ml

ROLLING = ml.ROOT / "challenge_rolling"
WINDOWS = dict(ml.ERAS, **{"2026-Nov": slice(-1, None)})
RIVALS = ("recent_raw", "recent_online", "recent_reset")


def checks(folder):
    actual = json.loads((folder / "fits.json").read_text())
    expected = json.loads((ROLLING / "manifest.json").read_text())["fits"]
    fields = ("fit_end_exclusive", "max_origin", "fit_reports", "auxiliary", "csv_sha256")
    for got, previous, year in zip(actual, expected, (2020, 2026), strict=True):
        if (any(got[k] != previous[k] for k in fields) or
                not pd.Timestamp(got["max_origin"]) < pd.Timestamp(
                    got["fit_end_exclusive"]) == pd.Timestamp(f"{year}-01-01")):
            raise ValueError("Training history changed")
        if len(got["offsets"]) != 6 or not np.isfinite(list(got["offsets"].values())).all():
            raise ValueError("Missing learner offsets")
    raw = ml.read(ROLLING / "blocks.csv")
    orig, _ = ml.reconstruct(ml.ROOT / "challenge_ml")
    np.testing.assert_array_equal(raw[ml.KEYS], orig[ml.KEYS])
    return raw.rename(columns={"refit_adaptive": "adaptive",
                               "refit_adaptive_exposure": "adaptive_exposure"}), orig


def reset(events, prior, split=74):
    """Historical scale followed by an independent 2026 path beginning at one."""
    if not 0 < split < len(events):
        raise ValueError("Expected two nonempty periods")
    return np.r_[ml.scales(events[:split], prior[:split]),
                 ml.scales(events[split:], np.r_[0., prior[split+1:]])]


def ledger(folder):
    ref, orig = checks(folder)
    estimates = ml.estimates(folder, "adaptive", ref)
    b = ml.read(folder / "adaptive.csv")
    d = ml.read(folder / "adaptive_draws.csv")
    for stream in ("v510", "repeat"):
        scale = reset(b.events.to_numpy(), b[stream+"_previous"].to_numpy())
        for seed, draws in d.groupby("seed"):
            x = draws.reset_index(drop=True)
            estimates[seed][stream+"_reset"] = ml.score(b, x.sampled, x.boosted, scale)
    result = orig[ml.KEYS + ["v510", "repeat", "dense_v510", "dense_repeat"]].copy()
    for name, key in (("recent_raw", "raw"), ("recent_online", "v510"),
                      ("recent_reset", "v510_reset"), ("recent_online_repeat", "repeat"),
                      ("recent_reset_repeat", "repeat_reset")):
        result[name] = estimates[ml.PRIMARY][key]
        result["dense_"+name] = np.mean([estimates[i][key] for i in ml.SEEDS], axis=0)
    return result


def summarize(data):
    rows = []
    for window, s in WINDOWS.items():
        q = data.iloc[s]
        n = q.events.to_numpy()
        for dense in ("", "dense_"):
            for model in ("v510", "repeat"):
                columns = [dense + k + ("_repeat" if model == "repeat" and k != RIVALS[0] else "")
                           for k in RIVALS]
                totals = q[columns].sum().to_numpy()
                best = RIVALS[np.argmax(totals)]
                left = q[dense+model].to_numpy()
                for rival, col in zip(RIVALS, columns, strict=True):
                    right = q[col].to_numpy()
                    diff = left - right
                    lo, hi = ml.interval(diff, n) if window == "2020-25" else (np.nan, np.nan)
                    rows.append(dict(window=window, events=n.sum(), model=model,
                                     integration="dense" if dense else "primary", rival=rival,
                                     best_rival=best, model_ll=left.sum(), rival_ll=right.sum(),
                                     gain=np.exp(diff.sum()/n.sum()), low_180d=lo, high_180d=hi))
    return pd.DataFrame(rows)


def write(folder, check=False):
    blocks = ledger(folder)
    summary = summarize(blocks)
    for name, values in (("blocks", blocks), ("summary", summary)):
        path = folder / f"{name}.csv"
        if check:
            pd.testing.assert_frame_equal(values, ml.read(path), atol=1.e-10, rtol=1.e-11)
        else:
            values.to_csv(path, index=False)
    print(summary[summary.model == "v510"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ml.ROOT / "challenge_recent")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    write(args.folder, args.check)
