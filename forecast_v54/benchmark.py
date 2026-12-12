"""Paired V5.4 and V5.2 forecasts under the same reporting-cell protocol."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from forecast_v5 import geometry
from forecast_v5.evaluation import summarize
from forecast_v5.learner import ROOT, npp, predict
from forecast_v5.run import digest, verify_inputs
from forecast_v52 import context, recovery
from forecast_v52.catalog import adaptive, fit_bases
from forecast_v52.cells import event_logs
from forecast_v52.evaluate import ARMS, score
from forecast_v52.queries import make_base, rows
from forecast_v52.run import sources
from . import features

EXTRA = ("spatial", "visibility", "joint")
PAIRS = ([(key, "geometry") for key in EXTRA] +
         [("v54", key) for key in ("adaptive", "v3", "v52", "geometry", "joint")])


def fit_all(name, base, train, test):
    """Share the geometry features across all six members, using fixed blends."""
    mult, alpha = {}, {}

    def fit(key, tr, te):
        print(name, "training", key, flush=True)
        mult[key], alpha[key] = predict(name, tr, te)

    fit("v3", train, test)
    geo = [geometry.augment(base, f) for f in (train, test)]
    fit("geometry", *geo)
    for key, module in (("recovery", recovery), ("context", context)):
        fit(key, *(pd.concat([g, module.augment(base, f)], axis=1)
                   for g, f in zip(geo, (train, test))))
    mult["v52"] = sum(mult[k] for k in ("geometry", "recovery", "context")) / 3
    extra = [features.augment(base, f) for f in (train, test)]
    for key, cols in zip(EXTRA, (features.SPATIAL, features.VISIBILITY,
                                 features.SPATIAL + features.VISIBILITY)):
        fit(key, *(pd.concat([g, e[list(cols)]], axis=1) for g, e in zip(geo, extra)))
    mult["v54"] = (3 * mult["v52"] + sum(mult[k] for k in EXTRA)) / 6
    return mult, alpha


def evaluate(data, base, local, test, cells, mult):
    """Retain all V5.2 query checks and use its compensator for every addition."""
    edges = np.r_[np.arange(data["T_test"], data["T_end"], 30.), data["T_end"]]
    expected = dict(regional=base.expected_region(edges),
                    adaptive=adaptive.AdaptiveBase(data, local).expected_region(edges))
    logs = {k: v[0] for k, v in cells.items()}
    blocks, errors = score(data, test, edges, logs, expected, {k: mult[k] for k in ARMS})
    target = test.is_target.to_numpy()
    block = np.searchsorted(edges, test.t.to_numpy(), side="right") - 1
    L = test.L.to_numpy()[~target]
    for key in (*EXTRA, "v54"):
        g = mult[key]
        if g.shape != target.shape or not np.all(np.isfinite(g) & (g > 0)):
            raise ValueError(f"Invalid multiplier for {key}")
        integral = npp.corrected_integrals(expected["regional"], block[~target], L, g[~target])
        blocks[key] = np.bincount(block[target], weights=logs["regional"] + np.log(g[target]),
                                  minlength=len(blocks)) - integral
    for key, ref in PAIRS:
        delta = mult[key] - mult.get(ref, 1.)
        errors[key, ref] = npp.fixed_count_se(L * delta[~target], int(target.sum()))
    return blocks, summarize(blocks, errors)


def run_task(work, name):
    data, plain, local = fit_bases(work, name)
    base = make_base(data, plain)
    train = rows(base, data["T_train"], data["T_test"], 3., 103)
    test = rows(base, data["T_test"], data["T_end"], 5., 104)
    mult, alpha = fit_all(name, base, train, test)
    del train
    cells = dict(regional=event_logs(base), adaptive=event_logs(adaptive.AdaptiveBase(data, local)))
    return *evaluate(data, base, local, test, cells, mult), alpha


def save(output, inputs, results):
    blocks = pd.concat([r[0] for r in results.values()], ignore_index=True)
    table = pd.concat([r[1] for r in results.values()], ignore_index=True)
    parent = pd.read_csv(ROOT / "results/v5.2/summary.csv")
    parent = parent[parent.dataset.isin(results)]
    keys = ["dataset", "model", "reference", "events"]
    check = parent.merge(table, on=keys, validate="one_to_one", how="left")
    if len(check) != 15 * len(results) or not np.isfinite(check.gain_y).all():
        raise ValueError("Incomplete V5.2 comparison")
    diffs = (check.nats_x - check.nats_y).abs().groupby(check.dataset).max()
    info = sources(results)
    for fname in ("benchmark.py", "features.py", "PROTOCOL.md"):
        f = ROOT / "forecast_v54" / fname
        info[str(f.relative_to(ROOT))] = digest(f)
    manifest = dict(inputs=inputs, sources=info, python=platform.python_version(),
                    packages={k: version(k) for k in ("numpy", "scipy", "scikit-learn",
                                                       "pandas", "shapely")},
                    max_v52_delta_nats=diffs.to_dict(),
                    alpha={name: r[2] for name, r in results.items()})
    output.mkdir(parents=True, exist_ok=False)
    blocks.to_csv(output / "blocks.csv", index=False)
    table.to_csv(output / "summary.csv", index=False)
    manifest["outputs"] = {p: digest(output / p) for p in ("blocks.csv", "summary.csv")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True,
                                                     allow_nan=False) + "\n")
    print(table.query("model == 'v54' and reference == 'v52'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", choices=npp.DATASETS, default=npp.DATASETS)
    args = parser.parse_args()
    if args.output.exists() or len(args.tasks) != len(set(args.tasks)):
        parser.error("Choose a fresh output directory and unique tasks")
    workdir = os.environ["QUAKE_WORKDIR"]
    save(args.output, verify_inputs(workdir), {k: run_task(workdir, k) for k in args.tasks})
