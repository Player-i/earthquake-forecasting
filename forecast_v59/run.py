"""Temporal transfer of the frozen V5.8 forecast to 2020–25 SCEDC releases."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np
import pandas as pd

from forecast_v54 import benchmark as parent
from forecast_v55 import panel, score
from forecast_v58 import run as candidate
from . import extension

TASKS = ("SCEDC_20", "SCEDC_25", "SCEDC_30")
PAIRS = (("v58", "v54"), ("v58", "down"), ("combined", "v54"),
         ("down", "v54"), ("v54", "adaptive"), ("v58", "adaptive"))


def inputs(work):
    panel.check_sources()
    archive = extension.archive
    rows = archive._manifest("releases.csv")
    archive._check(archive._manifest("background.csv"), rows)
    annual = {r["issue"][:4]: r["revision_sha256"] for r in rows if r["issue"] >= "2020"}
    return dict(benchmark=parent.verify_inputs(work), annual=annual)


def sources():
    prior = (panel.ROOT / "results/v5.8/benchmark/manifest.json")
    record = json.loads(prior.read_text())
    paths = ["forecast_v54/archive.py", "forecast_v54/releases.csv", "forecast_v54/background.csv",
             "forecast_v59/PROTOCOL.md", "forecast_v59/run.py", "forecast_v59/extension.py",
             "results/v5.8/benchmark/manifest.json", "results/v5.4/benchmark/manifest.json"]
    for path, sha in record["sources"].items():
        if parent.digest(panel.ROOT / path) != sha:
            raise ValueError(f"Expected unchanged V5.8 implementation in {path}")
    return {**record["sources"], **{p: parent.digest(panel.ROOT / p) for p in paths}}


def rule(p):
    """Reuse the development runner unchanged. Only the frozen contrasts are retained."""
    models, _, _ = candidate.candidates(p)
    arms = {k: models[k] for k in ("v58", "down", "combined")}
    target, _, w = score.indices(p.frame, p.blocks)
    counts = {key: float(w @ g[~target]) for key, g in dict(v54=p.mult["v54"], **arms).items()}
    return arms, PAIRS, dict(events=int(target.sum()), **counts)


def evaluate(data, base, local, test, cells, mult, alpha):
    blocks, _ = parent.evaluate(data, base, local, test, cells, mult)
    days = np.arange(data["T_test"] - 60, data["T_end"])
    expected = base.expected_region(np.r_[days, data["T_end"]])
    # V5.9 has no published parent for this period. Check the parents
    # against the simultaneously generated multipliers in score.evaluate.
    p = SimpleNamespace(name=data["name"], frame=test, base=base, mult=mult,
                        blocks=blocks, days=days, expected=expected, drift=None, sha256=None)
    tables = score.evaluate(p, rule)
    audit = tables["audit"]
    for key in ("parent_max_abs_block_nats", "panel_sha256"):
        del audit[key]
    audit.update(alpha=alpha, quadrature={k: v[1] for k, v in cells.items()},
                 start=data["T_test"], end=data["T_end"], train_end=data["cfg"]["timewindow_end"])
    return tables


def run_task(work, folder, name):
    old, plain, local = parent.fit_bases(work, name)
    history = parent.make_base(old, plain)
    # Generate training queries BEFORE extending the evaluation boundary.
    train = parent.rows(history, old["T_train"], old["T_test"], 3., 103)
    data = extension.extend(old, folder)
    base = parent.make_base(data, plain)
    test = parent.rows(base, data["T_test"], data["T_end"], 5., 104)
    mult, alpha = parent.fit_all(name, base, train, test)
    del train
    cells = dict(regional=parent.event_logs(base),
                 adaptive=parent.event_logs(parent.adaptive.AdaptiveBase(data, local)))
    return evaluate(data, base, local, test, cells, mult, alpha)


def save(output, raw, results):
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(inputs=raw, sources=sources(), python=platform.python_version(),
                    packages={k: version(k) for k in ("numpy", "scipy", "pandas",
                                                       "scikit-learn", "shapely")},
                    tasks={k: r["audit"] for k, r in results.items()}, outputs={})
    for key in ("blocks", "effects", "diagnostics", "summary"):
        table = pd.concat([result[key] for result in results.values()], ignore_index=True)
        path = output / (key + ".csv")
        table.to_csv(path, index=False)
        manifest["outputs"][path.name] = parent.digest(path)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True,
                                                     allow_nan=False) + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.tasks)) != len(args.tasks):
        parser.error("Choose a new output and unique tasks")
    workdir = os.environ["QUAKE_WORKDIR"]
    frozen = inputs(workdir)
    sources()
    save(args.output, frozen, {k: run_task(workdir, args.archive, k) for k in args.tasks})
