"""Recompute the controlled comparison from block statistics. Requires NumPy and pandas."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY = 104
SEEDS = tuple(range(8600, 8608))
ROOT = Path(__file__).resolve().parents[1] / "results"
ERAS = {"2020-25": slice(0, 74), "2026-Jan-Nov": slice(74, 86)}
KEYS = ["start", "end", "events"]
PAIRS = (("v510", "challenger"), ("v510", "challenger_raw"),
         ("repeat", "challenger_repeat"), ("repeat", "challenger_raw"))


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def archive():
    old = read(ROOT / "v5.10/comparison/blocks.csv")
    new = read(ROOT / "forecast_external/transfer/blocks.csv")
    ref = pd.concat([b.loc[b.dataset == "SCEDC_30"] for b in (old, new)], ignore_index=True)
    edges = np.r_[np.arange(14244., 16436., 30.), np.arange(16436., 16740., 30.), 16740., 16770.]
    np.testing.assert_array_equal(ref.start, edges[:-1])
    np.testing.assert_array_equal(ref.end, edges[1:])
    np.testing.assert_array_equal([ref.events.iloc[s].sum() for s in ERAS.values()], [1050, 169])
    return ref


def scales(events, previous):
    """The first observation in previous is zero. The second is block 1 exposure."""
    if previous[0] != 0 or (previous[1:] <= 0).any() or not np.isfinite(previous).all():
        raise ValueError("Invalid calibration exposure")
    n = np.r_[0, events[:-1]].cumsum()
    return np.clip((200. + n) / (200. + previous.cumsum()), .6, 1.5)


def score(b, sampled, boosted, s):
    """Control variate: integrate the correction only, charging base mass exactly."""
    return b.baseline + b.boost_log + b.events*np.log(s) - (s*boosted - sampled)


def estimates(folder, key, ref):
    b, d = read(folder / f"{key}.csv"), read(folder / f"{key}_draws.csv")
    np.testing.assert_array_equal(b[KEYS], ref[KEYS])
    np.testing.assert_allclose(b.baseline, ref[key], rtol=0., atol=1.e-6)
    np.testing.assert_allclose(b.expected, ref[key+"_exposure"], rtol=0., atol=1.e-6)
    if set(d.seed) != {PRIMARY, *SEEDS} or not all(np.isfinite(f.to_numpy()).all() for f in (b, d)):
        raise ValueError("Missing seeds or invalid score data")
    if ((d.draws < 0) | (d.draws % 1 != 0) | (d.boosted < 0)
            | ((d.draws > 0) != (d.boosted > 0))).any():
        raise ValueError("Invalid draw statistics")
    factors = {k: scales(b.events.to_numpy(), b[k+"_previous"].to_numpy())
               for k in ("v510", "repeat")}
    factors["raw"] = 1.
    methods = {}
    for seed, x in d.groupby("seed"):
        x = x.reset_index(drop=True)
        np.testing.assert_array_equal(x.start, b.start)
        for s in ERAS.values():
            expected = b.expected.iloc[s].sum()
            n = round((5 if seed == PRIMARY else 10)*expected)
            if x.draws.iloc[s].sum() != n:
                raise ValueError("Missing draws")
            np.testing.assert_allclose(x.sampled.iloc[s], x.draws.iloc[s]*expected/n, rtol=1.e-8)
        methods[seed] = {k: score(b, x.sampled, x.boosted, v) for k, v in factors.items()}
    return methods


def interval(delta, n):
    """Descriptive 180-day resampling with the final partial group retained."""
    starts = np.arange(0, len(n), 6)
    rng = np.random.default_rng(1)
    idx = rng.integers(len(starts), size=(2000, len(starts)))
    sums = np.add.reduceat(delta, starts)[idx].sum(axis=1)
    counts = np.add.reduceat(n, starts)[idx].sum(axis=1)
    return np.exp(np.percentile(sums / counts, [2.5, 97.5]))


def check_offsets(folder):
    prior = json.loads((ROOT / "forecast_external/transfer/manifest.json").read_text())
    old = prior["tasks"]["SCEDC_30"]["alpha"]
    keys = {"geometry", "recovery", "context", "spatial", "visibility", "joint"}
    offsets = json.loads((folder / "offsets.json").read_text())
    if set(offsets) != {"regional", "adaptive"}:
        raise ValueError("Expected both fitted variants")
    for values in offsets.values():
        if set(values) != keys or not np.isfinite(list(values.values())).all():
            raise ValueError("Missing or non-finite learner offsets")
    for key in keys:
        np.testing.assert_allclose(offsets["regional"][key], old[key], atol=1.e-8, rtol=0.)


def reconstruct(folder):
    check_offsets(folder)
    ref = archive()
    regional = estimates(folder, "regional", ref)
    adaptive = estimates(folder, "adaptive", ref)
    columns = dict(v510=(regional, "v510"), repeat=(regional, "repeat"),
                   challenger=(adaptive, "v510"), challenger_raw=(adaptive, "raw"),
                   challenger_repeat=(adaptive, "repeat"))
    out = ref[KEYS].copy()
    for label, (source, method) in columns.items():
        out[label] = source[PRIMARY][method]
        out["dense_"+label] = np.mean([source[i][method] for i in SEEDS], axis=0)
    for k in ("v510", "repeat"):
        np.testing.assert_allclose(out[k], ref[k], rtol=0., atol=1.e-6)
    rows = []
    for era, s in ERAS.items():
        n = out.events.iloc[s].to_numpy()
        for prefix in ("", "dense_"):
            for model, rival in PAIRS:
                left, right = out[prefix+model].iloc[s], out[prefix+rival].iloc[s]
                diff = (left - right).to_numpy()
                lo, hi = interval(diff, n) if era == "2020-25" else (np.nan, np.nan)
                se = np.nan
                if prefix:
                    # Estimate integration noise from paired differences, with all fits fixed.
                    a, x = columns[model]
                    b, y = columns[rival]
                    vals = [(a[i][x] - b[i][y]).iloc[s].sum()/n.sum() for i in SEEDS]
                    se = np.std(vals, ddof=1)/np.sqrt(len(vals))
                rows.append(dict(window=era, integration="dense" if prefix else "primary",
                                 events=n.sum(), model=model, rival=rival,
                                 model_ll=left.sum(), rival_ll=right.sum(),
                                 gain=np.exp(diff.sum()/n.sum()), low_180d=lo,
                                 high_180d=hi, paired_mc_se_nats=se))
    return out, pd.DataFrame(rows)


def write(folder, check=False):
    blocks, summary = reconstruct(folder)
    for name, table in (("blocks", blocks), ("summary", summary)):
        target = folder / f"{name}.csv"
        if check:
            pd.testing.assert_frame_equal(table, read(target), rtol=1.e-11, atol=1.e-10)
        else:
            table.to_csv(target, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "challenge_ml")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    write(args.folder, args.check)
