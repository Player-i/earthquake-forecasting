"""Fixed-deadline forecasts with early SCEDC releases. Separate from EarthquakeNPP."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar

from . import archive, delay, kernel, metrics, response

WIDTHS = (.5, 1.5, 4.)
ARMS = ("base", "fixed", "response", "delay", "combined")
TASKS = ((3., 1), (2.5, 1), (3., 7), (2.5, 7))


@dataclass
class Forecast:
    """Regional expectation vector and corresponding masses in observed cells."""
    totals: np.ndarray
    cells: np.ndarray


@dataclass
class Window:
    issue: str
    targets: pd.DataFrame
    background: np.ndarray
    curves: dict


def components(early, points, width, error, added):
    """Evaluate the same fixed maps for all issue-relative days and thresholds.

    Only positions in points are used. Scale factors, component weights and
    regional expectations are fixed before evaluating any target cell.
    """
    keep = kernel.inside(early) & (early.mag.to_numpy() >= 1.5)
    src = early.loc[keep]
    age = src.age.to_numpy()[None, :] + np.arange(7)[:, None]
    mag = src.mag.to_numpy()
    daily = delay._mass(age, mag)
    adjustment = delay.factor(added, early)[keep]
    weights, sigmas = response.mixture(error, src)
    variances = width**2 + .01 * 10.**(mag - 2.)

    def gaussian(extra):
        return kernel.mass(src, points, np.sqrt(variances + extra**2))

    nominal = gaussian(0.)
    revised = sum(gaussian(s) * w for s, w in zip(sigmas.T, weights.T))

    def weighted(masses, factor=1.):
        rates = daily * factor
        return Forecast(rates.sum(axis=1), rates @ masses.T)

    return dict(base=weighted(nominal), fixed=weighted(gaussian(1.)),
                response=weighted(revised), delay=weighted(nominal, adjustment),
                combined=weighted(revised, adjustment))


def window(record, background, error, added, widths):
    targets = record.targets
    keep = kernel.inside(targets) & (targets.mag.to_numpy() >= 2.5)
    targets = targets.loc[keep].reset_index(drop=True)
    points = targets[["lat", "lon"]]
    bg = kernel.background(background, points)
    curves = {w: components(record.early, points, w, error, added) for w in widths}
    return Window(record.issue, targets, bg, curves)


def observed(panel, cutoff, horizon, width, arm):
    """Gather expected counts for every day, including those without events."""
    days = panel.targets.day.to_numpy()
    keep = (days < horizon) & (panel.targets.mag.to_numpy() >= cutoff)
    curve = panel.curves[width][arm]
    return days[keep], curve.totals[:horizon], panel.background[keep], curve.cells[days[keep], keep]


def fit_rates(training, cutoff, horizon, width, arm):
    """Profile the count scale analytically, then optimize one mixture fraction."""
    pieces = [observed(p, cutoff, horizon, width, arm) for p in training]
    _, totals, background, triggered = map(np.concatenate, zip(*pieces))
    n, exposure = len(background), totals.sum()
    if not n or not exposure > 0:
        raise ValueError("Empty calibration data")
    b, g = n / len(totals), n / exposure

    def loss(fraction):
        intensities = (1-fraction) * b * background + fraction * g * triggered
        return float(n - np.log(intensities).sum())

    cap = 1. - 1e-8
    fit = minimize_scalar(loss, method="bounded", bounds=(0., cap), options={"xatol": 1e-12})
    if not fit.success:
        raise RuntimeError(fit.message)
    f = min((0., fit.x, cap), key=loss)
    return dict(background=float(b*(1-f)), triggering=float(g*f), train_ll=-loss(f),
                train_trigger_share=float(f), train_events=n)


def calibrate(training, cutoff, horizon):
    base = {w: fit_rates(training, cutoff, horizon, w, "base") for w in WIDTHS}
    width = max(WIDTHS, key=lambda w: base[w]["train_ll"])
    rates = {arm: fit_rates(training, cutoff, horizon, width, arm) for arm in ARMS}
    return dict(width=width, widths=base, rates=rates)


def score(testing, cutoff, horizon, config):
    records = []
    for panel in testing:
        start = pd.Timestamp(panel.issue)
        for arm in ARMS:
            days, expected, bg, tr = observed(panel, cutoff, horizon, config["width"], arm)
            rates = config["rates"][arm]
            b, t = rates["background"], rates["triggering"]
            cells = b*bg + t*tr
            for j, total in enumerate(b + t*expected):
                day = (start + pd.Timedelta(days=j)).date().isoformat()
                records.append(metrics.day(panel.issue[:7], day, arm, total, cells[days == j]))
    ledger = pd.DataFrame(records)
    if ledger.duplicated(["date", "model"]).any():
        raise ValueError("Overlapping evaluation days")
    contrasts = [metrics.summary(ledger)]
    for ref in ("fixed", "response", "delay"):
        other = metrics.summary(ledger, reference=ref)
        contrasts.append(other[other.model == "combined"])
    return ledger, pd.concat(contrasts, ignore_index=True)


def run(data, output):
    if output.exists():
        raise FileExistsError(output)
    bg, train, test = archive.load(data)
    pairs = [(r.early, r.later) for r in train]
    error, added = response.fit(pairs), delay.fit(pairs)
    fitting = [window(r, bg, error, added, WIDTHS) for r in train]
    configs = {(m, h): calibrate(fitting, m, h) for m, h in TASKS}
    widths = sorted(set(v["width"] for v in configs.values()))
    evaluation = [window(r, bg, error, added, widths) for r in test]
    daily, comparisons = [], []
    for (m, h), config in configs.items():
        ledger, summary = score(evaluation, m, h, config)
        daily.append(ledger.assign(cutoff=m, horizon=h))
        comparisons.append(summary.assign(cutoff=m, horizon=h))
    ledger = pd.concat(daily, ignore_index=True)
    table = pd.concat(comparisons, ignore_index=True)
    output.mkdir(parents=True)
    ledger.to_csv(output / "daily.csv", index=False, float_format="%.15g")
    table.to_csv(output / "summary.csv", index=False)
    calibration = dict(revisions=response.describe(error), backfill=delay.describe(added),
                       tasks={f"M{m}_{h}d": v for (m, h), v in configs.items()})
    (output / "calibration.json").write_text(json.dumps(calibration, sort_keys=True,
                                                       allow_nan=False, indent=2) + "\n")
    root = Path(__file__).parent
    files = ("archive.py", "background.csv", "releases.csv", "delay.py", "response.py",
             "kernel.py", "metrics.py", "replay.py", "PROTOCOL.md")
    manifest = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, issues=dict(training=len(train), test=len(test)),
                    sources={f: sha256((root / f).read_bytes()).hexdigest() for f in files},
                    outputs={f.name: sha256(f.read_bytes()).hexdigest() for f in output.iterdir()})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(table.query("model == 'combined'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
