"""Reduce the trial ledger, fit calibration curves and score untouched sequences."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .experiment import BINS, LEVELS, REPEATS

DETECTORS = ("phase", "trigger")
MODELS = ("strength", "lag", "noise", "both")


def expand(design_rows, events):
    """Audit pairing before mapping station bit fields to network recovery."""
    parts = []
    if set(design_rows.event) != {e["event"] for e in events}:
        raise ValueError("Missing or extra sequence")
    for e in events:
        b = design_rows[design_rows.event == e["event"]].copy()
        if len(b) != 2*len(BINS)*REPEATS or not b.split.eq(e["split"]).all():
            raise ValueError("Unexpected sequence or split")
        for start, end in BINS:
            grid = np.linspace(start*100, end*100, REPEATS+1, dtype=int)
            group = b[b.bin_start == start]
            if not group.lead_samples.between(700, 999).all():
                raise ValueError("Bad window placement")
            tagged = []
            for role in ("post", "control"):
                x = group[group.background == role].sort_values("delay_samples")
                d = x.delay_samples.to_numpy()
                if len(d) != REPEATS or np.any((d < grid[:-1]) | (d >= grid[1:])):
                    raise ValueError("Invalid stratified draws")
                tagged.append(x[["delay_samples", "lead_samples"]].to_numpy())
            if not np.array_equal(*tagged):
                raise ValueError("Unpaired windows")
        if not (np.isfinite(b.noise_ratio) & (b.noise_ratio > 0)).all():
            raise ValueError("Invalid noise ratio")
        for det in DETECTORS:
            fields = b[[f"{det}{i}" for i in range(len(LEVELS))]].to_numpy()
            if fields.dtype.kind not in "iu" or fields.min() < 0 or fields.max() > 7:
                raise ValueError("Invalid station bit mask")
            votes = np.array([n.bit_count() for n in range(8)])
            sham = fields[:, 0]
            for j, level in enumerate(LEVELS[1:], 1):
                hit = fields[:, j]
                fresh = hit & ~sham
                z = b[["event", "split", "background", "bin_start", "delay_samples", "noise_ratio"]].copy()
                z["detector"], z["strength"] = det, level
                z["sham"] = (votes[sham] >= 2).astype(int)
                z["raw"] = (votes[hit] >= 2).astype(int)
                z["recovered"] = (votes[fresh] >= 2).astype(int)
                parts.append(z)
    return pd.concat(parts, ignore_index=True)


def matrix(frame, kind):
    if kind not in MODELS:
        raise ValueError("Unknown calibration model")
    cols = {"intercept": np.ones(len(frame))}
    for level in LEVELS[2:]:
        cols[f"strength_{level:g}"] = (frame.strength == level).to_numpy(float)
    if kind in ("lag", "both"):
        for start, _ in BINS:
            cols[f"post_{start}"] = ((frame.background == "post") & (frame.bin_start == start)).to_numpy(float)
    if kind in ("noise", "both"):
        cols["log2_noise"] = np.log2(frame.noise_ratio.to_numpy())
    return np.column_stack(list(cols.values())), list(cols)


def fit(frame, kind):
    if set(frame.split) != {"calibration"}:
        raise ValueError("Only calibration sequences may enter fitting")
    x, names = matrix(frame, kind)
    y = frame.recovered.to_numpy(float)

    def loss(w):
        score = x @ w
        reg = w.copy()
        reg[0] = 0.
        value = (np.logaddexp(0., score) - y*score).sum() + reg @ reg / 2
        return value, x.T @ (expit(score)-y) + reg

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-13, "gtol": 1e-7})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(str(result.message))
    return dict(zip(names, result.x.tolist()))


def calibration(data):
    rows, parameters = [], {}
    for det in DETECTORS:
        frame = data[data.detector == det]
        test = frame[frame.split == "test"].copy()
        parameters[det] = {}
        for kind in MODELS:
            params = fit(frame[frame.split == "calibration"], kind)
            parameters[det][kind] = params
            x, names = matrix(test, kind)
            score = x @ np.array([params[n] for n in names])
            y = test.recovered.to_numpy()
            test["log_loss"] = np.logaddexp(0., score) - y*score
            test["brier"] = (expit(score)-y)**2
            test["predicted"] = expit(score)
            for event, sub in [("all", test), *test.groupby("event")]:
                for role, group in [("both_windows", sub), *sub.groupby("background")]:
                    rows.append(dict(detector=det, model=kind, event=event, background=role, n=len(group),
                                     observed=group.recovered.mean(), predicted=group.predicted.mean(),
                                     log_loss=group.log_loss.mean(), brier=group.brier.mean()))
    return pd.DataFrame(rows), parameters


def summarize(data):
    keys = ["split", "detector", "event", "background", "bin_start", "strength"]
    curves = data.groupby(keys, as_index=False).agg(
        n=("recovered", "size"), recovered=("recovered", "sum"),
        raw=("raw", "sum"), sham=("sham", "sum"))
    rows = []
    for split, frame in data.groupby("split"):
        for det, sub in frame.groupby("detector"):
            for period, bins in (("early", [10, 30]), ("late", [600])):
                subset = sub[sub.bin_start.isin(bins)]
                for event, y in [("all", subset), *subset.groupby("event")]:
                    rates = y.groupby("background").recovered.mean()
                    gaps = y.groupby(["event", "background"]).recovered.mean().unstack()
                    gap = gaps.control - gaps.post
                    # At sequence level the range collapses to that case's gap.
                    omit = (gap.sum()-gap)/(len(gap)-1) if len(gap) > 1 else gap
                    rows.append(dict(split=split, detector=det, period=period, event=event,
                                     n_pairs=len(y)//2, control=rates.control, post=rates.post,
                                     deficit=rates.control-rates.post,
                                     omit_min=omit.min(), omit_max=omit.max()))
    return curves, pd.DataFrame(rows)
