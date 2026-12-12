"""Replay the fixed V5.2 observation and model comparison from the repository root."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from forecast_v5.evaluation import summarize
from forecast_v5.learner import ROOT, npp, settings
from forecast_v5.run import digest, verify_inputs
from .catalog import adaptive, fit_bases
from .cells import event_logs
from .diagnostics import attribute
from .evaluate import score
from .models import fit_all
from .queries import make_base, resolution, rows


def evaluate(data, plain, local, bases, test, multipliers, alpha, cells, threads):
    name = data["name"]
    edges = np.r_[np.arange(data["T_test"], data["T_end"], 30.), data["T_end"]]
    expected = {k: base.expected_region(edges) for k, base in bases.items()}
    logs = {k: v[0] for k, v in cells.items()}
    blocks, errors = score(data, test, edges, logs, expected, multipliers)
    cfg = settings(name)
    meta = dict(step_deg=resolution(name), tree=cfg["chosen_G"], weights=cfg["blend_w"],
                alpha=alpha, regional=plain, adaptive={k: local[k] for k in
                    ("theta", "m_ref", "k", "floor", "iterations", "n_nan")},
                quadrature={k: v[1] for k, v in cells.items()}, threads=threads,
                controls=int((~test.is_target).sum()), test_events=len(data["test_idx"]),
                tied_pairs=int((np.diff(data["t"]) == 0).sum()))
    return blocks, summarize(blocks, errors), meta, attribute(data, test, multipliers)


def run_task(work, name):
    data, plain, local = fit_bases(work, name)
    base = make_base(data, plain)
    bases = dict(regional=base, adaptive=adaptive.AdaptiveBase(data, local))
    train = rows(base, data["T_train"], data["T_test"], 3., 103)
    test = rows(base, data["T_test"], data["T_end"], 5., 104)
    mult, alpha = fit_all(name, base, train, test)
    cells = {k: event_logs(b) for k, b in bases.items()}
    threads = dict.fromkeys(("fit", "train_rows", "test_rows", "models", "cells"),
                            os.environ.get("OMP_NUM_THREADS"))
    return evaluate(data, plain, local, bases, test, mult, alpha, cells, threads)


def sources(tasks):
    files = [ROOT / "requirements.txt", ROOT / "results/npp_frozen_hashes.txt",
             ROOT / "forecast_v52/PROTOCOL.md", ROOT / "forecast_v52/DIAGNOSTICS.md",
             ROOT / "etasfast/build.sh"]
    for folder in ("forecast_v5", "forecast_v52", "forecast_v4/npp", "etasfast/etasfast", "etasfast/csrc"):
        files.extend(f for f in (ROOT / folder).iterdir()
                     if f.suffix in (".py", ".c", ".h") and not f.name.startswith("test_"))
    for name in tasks:
        for prefix in ("", "adaptive_"):
            files.append(ROOT / "results/earthquakenpp" / f"info_{prefix}{name}.json")
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def save(output, inputs, results):
    blocks = pd.concat([r[0] for r in results.values()], ignore_index=True)
    summary = pd.concat([r[1] for r in results.values()], ignore_index=True)
    diagnostics = pd.concat([r[3] for r in results.values()], ignore_index=True)
    manifest = dict(experiment="v5.2", inputs=inputs, sources=sources(results),
                    python=platform.python_version(),
                    packages={k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pandas", "shapely")},
                    threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                    tasks={k: r[2] for k, r in results.items()})
    output.mkdir(parents=True, exist_ok=False)
    blocks.to_csv(output / "blocks.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    diagnostics.to_csv(output / "attribution.csv", index=False)
    manifest["outputs"] = {file: digest(output / file) for file in ("blocks.csv", "summary.csv", "attribution.csv")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(summary.query("model == 'v52'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=npp.DATASETS, default=npp.DATASETS)
    args = parser.parse_args()
    if args.output.exists() or len(args.tasks) != len(set(args.tasks)):
        parser.error("Choose a new output directory and unique tasks")
    if Path(npp.REPO_ROOT).resolve() != ROOT:
        parser.error("Unset QUAKE_ROOT or set it to this checkout")
    work = os.environ["QUAKE_WORKDIR"]
    inputs = verify_inputs(work)
    save(args.output, inputs, {task: run_task(work, task) for task in args.tasks})


if __name__ == "__main__":
    main()
