"""Pair every forecast by calendar, compare full log scores and rerank on resampling."""
import argparse
from pathlib import Path

import numpy as np

from . import replay

ROOT = replay.ROOT
REFIT = tuple("refit_"+k+s for k in ("regional", "adaptive") for s in ("", "_online", "_reset"))
NEURAL = ("deep", "deep_online", "nkf", "nkf_online", "auto", "auto_online")
ML = ("challenger", "challenger_raw")
RECENT = ("recent_raw", "recent_online", "recent_reset")
PRE = (*replay.ETAS, *REFIT, *NEURAL, *ML)
GROUPS = {"original_etas": replay.ETAS, "all_etas": (*replay.ETAS, *REFIT),
          "neural": NEURAL, "planned": PRE, "expanded": (*PRE, *RECENT)}
KEYS = ("start", "end", "events")


def aligned(rows, other, keys, prefix=""):
    if len(rows) != 86 or len(other) != len(rows):
        raise ValueError("Incomplete panel")
    for i, (a, b) in enumerate(zip(rows, other, strict=True)):
        if (b.get("dataset", "SCEDC_30") != "SCEDC_30" or
                any(float(a[k]) != float(b[k]) for k in KEYS)):
            raise ValueError(f"Misaligned comparison at block {i}")
        for key in keys:
            x = float(b[prefix+key])
            if not np.isfinite(x):
                raise ValueError(f"Invalid {key} at block {i}")
            if key in a and abs(a[key]-x) > 1.e-6:
                raise ValueError(f"Inconsistent {key} at block {i}")
            a[key] = x


def join(integration):
    if integration not in ("primary", "dense"):
        raise ValueError(integration)
    refit, _, _ = replay.replay()
    rows = [{k: r[k] for k in (*KEYS, *replay.ETAS)} for r in refit]
    prefix = "dense_" if integration == "dense" else ""
    if not prefix:
        for row, cold in zip(rows, refit, strict=True):
            row["v510"] = cold["v510"]
    for name, fields in (("forecast_external/deep", NEURAL[:2]), ("challenge_rolling", REFIT),
                         ("challenge_nkf", NEURAL[2:4]), ("challenge_autostpp", NEURAL[4:])):
        aligned(rows, replay.read(ROOT/name/"blocks.csv"), fields)
    for name, fields in (("challenge_ml", ML), ("challenge_recent", RECENT)):
        aligned(rows, replay.read(ROOT/name/"blocks.csv"), ("v510", *fields), prefix)
    return rows


def ratio(x):
    """The last axis contains counts, V5.10 and the rivals in that order."""
    if not np.isfinite(x).all() or (x[..., 0] <= 0).any():
        raise ValueError("Empty or invalid sample")
    return np.exp((x[..., 1]-x[..., 2:].max(axis=-1))/x[..., 0])


def uncertainty(x):
    if len(x) != 74:
        return dict(low="", high="", min_leave_out="", max_leave_out="")
    groups = np.add.reduceat(x, np.arange(0, len(x), 6), axis=0)
    idx = np.random.default_rng(1).integers(len(groups), size=(2000, len(groups)))
    lo, hi = np.percentile(ratio(groups[idx].sum(1)), [2.5, 97.5])
    leave = ratio(groups.sum(0)-groups)
    return dict(low=lo, high=hi, min_leave_out=leave.min(), max_leave_out=leave.max())


def window_stats(rows, keys):
    x = np.array([[b["events"], b["v510"], *(b[k] for k in keys)] for b in rows], dtype=float)
    total = x.sum(0)
    n, v = int(total[0]), total[1]
    winner = int(np.argmax(total[2:]))
    col = winner + 2
    diff = v-total[col]
    return dict(events=n, entries=len(keys), strongest=keys[winner],
                v510_rank=1+int(np.count_nonzero(total[2:] > v)),
                v510_ll=v, best_rival_ll=total[col], delta_nats=diff, nats_per_report=diff/n,
                gain=ratio(total), blocks=len(x), wins=int((x[:, 1]>x[:, col]).sum()),
                **uncertainty(x))


def make():
    stats, ranks = [], []
    for method in ("primary", "dense"):
        panel = join(method)
        for window, subset in replay.WINDOWS:
            rows = panel[subset]
            for group, keys in GROUPS.items():
                stats.append(dict(window=window, integration=method, group=group,
                                  **window_stats(rows, keys)))
            keys = ("v510", *GROUPS["expanded"])
            scores = {k: sum(r[k] for r in rows) for k in keys}
            n = sum(r["events"] for r in rows)
            for name in sorted(keys, key=scores.get, reverse=True):
                ranks.append(dict(window=window, integration=method,
                                  rank=1+sum(x > scores[name] for x in scores.values()),
                                  model=name, events=n, total_ll=scores[name],
                                  v510_over_model=np.exp((scores["v510"]-scores[name])/n)))
    return stats, ranks


def check(write=False, folder=replay.HERE):
    stats, ranks = make()
    for name, data in [("comparison.csv", stats), ("ranking.csv", ranks)]:
        path = folder/name
        if write:
            if path.exists():
                raise FileExistsError(path)
            replay.write(path, data)
        replay.compare(data, replay.read(path))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path, default=replay.HERE)
    args = parser.parse_args()
    for row in check(args.write, args.output):
        print("{window:12} {integration:8} {group:14} rank {v510_rank} "
              "vs {strongest:23} {gain:.5f}x  N={events}".format(**row))
