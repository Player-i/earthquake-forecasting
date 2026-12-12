"""Fit both ETAS backgrounds, boost both identically, then compare on the same cells."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_external import transfer
from forecast_v5.learner import npp, run_npp, settings
from forecast_v52.queries import resolution, snap
from forecast_v510 import exposure

from . import report

parent = transfer.parent
TASK = "SCEDC_30"


def features(base, frame):
    """Regenerate exactly the six feature sets entering the V5.4 multiplier."""
    geo = parent.geometry.augment(base, frame)
    yield "geometry", geo
    for key, module in (("recovery", parent.recovery), ("context", parent.context)):
        yield key, pd.concat([geo, module.augment(base, frame)], axis=1)
    e = parent.features
    extra = e.augment(base, frame)
    for key, cols in zip(parent.EXTRA, (e.SPATIAL, e.VISIBILITY, e.SPATIAL + e.VISIBILITY)):
        yield key, pd.concat([geo, extra[list(cols)]], axis=1)


def fit(base):
    data = base.dat
    train = parent.rows(base, data["T_train"], data["T_test"], 3., 103)
    if (train.t >= data["T_test"]).any() or (train.t < data["T_train"]).any():
        raise ValueError("Training query outside the pre-2014 fitting interval")
    cfg = settings(TASK)
    group, size = cfg["chosen_G"].split("/")
    models = {}
    for key, frame in features(base, train):
        cols = npp.feat_cols(frame, run_npp.GROUPS[group])
        if set(cols).intersection({"block", *npp.META}):
            raise ValueError("Found a metadata column among the predictors")
        print("Fitting", key, flush=True)
        models[key] = npp.fit(frame, cols, run_npp.SIZES[size], seed=0)
    return models


def predict(models, base, frame):
    w, v, mapped = settings(TASK)["blend_w"]
    if mapped or abs(w + v - 1.) > 1.e-10:
        raise ValueError("Unexpected blend")
    # Use the original grouping of the first three arms for floating-point parity.
    x = {}
    for key, f in features(base, frame):
        model = models[key]
        x[key] = w * np.exp(npp.f_of(model, f) + model.alpha_) + v
    first = sum(x[k] for k in ("geometry", "recovery", "context")) / 3.
    g = (3 * first + sum(x[k] for k in parent.EXTRA)) / 6.
    if not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError("Invalid multiplier")
    return g


def closed_masses(models, bases, edges, seed):
    """No all-panel integration controls or outcomes are used to update forecasts."""
    first = exposure.sample(bases[0], edges[0][:-1], seed)
    # Includes the two-day historical tail, then 11 closed blocks in 2026.
    more = transfer.calibration(bases[1], edges[1], seed)

    def totals(base, rows):
        idx = rows.block.to_numpy()
        values = predict(models, base, rows.drop(columns="block"))
        return np.bincount(idx, rows.L.to_numpy() * values)

    return np.r_[totals(bases[0], first), totals(bases[1], more)]


def assess(models, base, edges, seed, draws):
    rows = parent.rows(base, edges[0], edges[-1], draws, seed)
    events = rows.is_target.to_numpy()
    ids = base.dat["test_idx"]
    np.testing.assert_array_equal(rows.ev.to_numpy()[events], ids)
    for k in ("t", "la", "lo"):
        raw = base.dat[k][ids]
        expected = raw if k == "t" else snap(raw, resolution(TASK))
        np.testing.assert_array_equal(rows[k].to_numpy()[events], expected)
    block = np.searchsorted(edges, rows.t.to_numpy(), side="right") - 1
    if np.any((block < 0) | (block >= len(edges) - 1)):
        raise ValueError("Queries outside assessment")
    w = rows.L.to_numpy()[~events]
    mass = base.expected_region(edges)
    np.testing.assert_allclose(w.sum(), mass.sum(), rtol=1.e-8)
    g = predict(models, base, rows)

    def total(mask, values):
        return np.bincount(block[mask], weights=values, minlength=len(mass))

    estimates = pd.DataFrame(dict(
        seed=seed, start=edges[:-1], draws=total(~events, None),
        sampled=total(~events, w), boosted=total(~events, w * g[~events])))
    event_g = g[events]
    if seed != report.PRIMARY:
        return estimates, event_g, None
    log_mass, _ = parent.event_logs(base)
    blocks = pd.DataFrame(dict(
        start=edges[:-1], end=edges[1:], events=total(events, None),
        baseline=total(events, log_mass) - mass, expected=mass,
        boost_log=total(events, np.log(event_g))))
    return estimates, event_g, blocks


def experiment(old, periods, cls, params):
    models = fit(cls(old, params))
    bases = [cls(d, params) for d in periods]
    past, new = periods
    edges = [np.r_[np.arange(past["T_test"], past["T_end"], 30.), past["T_end"]],
             transfer.boundaries(new)]
    if edges[0][-1] != edges[1][0]:
        raise ValueError("Discontinuous assessment eras")
    estimates, main = [], []
    for base, boundary in zip(bases, edges):
        for seed in (report.PRIMARY, *report.SEEDS):
            print("Scoring", boundary[0], seed, flush=True)
            result, event_g, blocks = assess(models, base, boundary, seed,
                                             5. if seed == report.PRIMARY else 10.)
            estimates.append(result)
            if seed == report.PRIMARY:
                primary = event_g
                main.append(blocks)
            else:
                np.testing.assert_allclose(event_g, primary, atol=1.e-12, rtol=0.)
    b = pd.concat(main, ignore_index=True)
    for label, seed in transfer.model.SEEDS.items():
        b[label + "_previous"] = np.r_[0., closed_masses(models, bases, edges, seed)]
    return (b, pd.concat(estimates, ignore_index=True),
            {k: float(m.alpha_) for k, m in models.items()})


def run(work, archive, output):
    if output.exists():
        raise ValueError("Choose a fresh directory")
    transfer.model.transfer.inputs(work)
    old, plain, local = parent.fit_bases(work, TASK)
    periods = transfer.extension.extend(old, archive), transfer.extend(old, archive)
    output.mkdir(parents=True, exist_ok=False)
    alpha = {}
    for name, cls, params in (("regional", parent.make_base, plain),
                              ("adaptive", parent.adaptive.AdaptiveBase, local)):
        print("Boosting", name, flush=True)
        blocks, integrals, alpha[name] = experiment(old, periods, cls, params)
        blocks.to_csv(output / f"{name}.csv", index=False)
        integrals.to_csv(output / f"{name}_draws.csv", index=False)
    (output / "offsets.json").write_text(json.dumps(alpha, indent=2, allow_nan=False) + "\n")
    report.write(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(os.environ["QUAKE_WORKDIR"], args.archive, args.output)
