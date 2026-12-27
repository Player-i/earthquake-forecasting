"""Run the fixed retrospective comparison from the repository root.

python -m forecast_v5.run --output /path/to/new/directory [--tasks SCEDC_30]
"""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import adaptive_blocks, score_blocks, summarize
from .geometry import augment
from .learner import ROOT, npp, predict, settings


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_inputs(work):
    """Fail before fitting if the original public inputs have drifted."""
    hashes = {}
    manifest = ROOT / "results/npp_frozen_hashes.txt"
    for line in manifest.read_text().splitlines():
        if "<workdir>/" + npp.REPO_REL + "/" not in line:
            continue
        expected, raw = line.split()
        relative = raw.removeprefix("<workdir>/")
        if digest(Path(work) / relative) != expected:
            raise ValueError(f"Input checksum mismatch for {relative}")
        hashes[relative] = expected
    if len(hashes) != 33:
        raise ValueError("Expected the 33 pinned benchmark inputs")
    return hashes


def run_task(work, name):
    data = npp.load(work, name)
    base = npp.Base(data)
    split = data["T_test"]
    edges = np.r_[np.arange(split, data["T_end"], 30.), data["T_end"]]
    adaptive_ll = adaptive_blocks(work, data, edges, settings(name, "adaptive_"))
    train, _ = npp.rows(base, data["T_train"], split, 3., 103)
    test, _ = npp.rows(base, split, data["T_end"], 5., 104)
    v3, alpha3 = predict(name, train, test)
    if abs(alpha3 - settings(name)["alpha_final"]) > 1e-6:
        raise ValueError(f"Failed to reproduce the frozen v3 calibration for {name}")
    v5, alpha5 = predict(name, augment(base, train), augment(base, test))
    return evaluate(data, base, test, edges, adaptive_ll, v3, v5, alpha3, alpha5)


def evaluate(data, base, test, edges, adaptive_ll, v3, v5, alpha3, alpha5):
    blocks, error = score_blocks(data, base, test, edges, adaptive_ll, v3, v5)
    meta = settings(data["name"])
    adaptive = settings(data["name"], "adaptive_")
    params = dict(tree=meta["chosen_G"], weights=meta["blend_w"], alpha3=alpha3, alpha5=alpha5,
                  k=adaptive["chosen_k"], floor_km=adaptive["chosen_floor_km"])
    return blocks, summarize(blocks, error), params


def save(output, inputs, results):
    blocks = pd.concat([r[0] for r in results.values()], ignore_index=True)
    summary = pd.concat([r[1] for r in results.values()], ignore_index=True)
    files = [ROOT / "requirements.txt", ROOT / "results/npp_frozen_hashes.txt",
             ROOT / "forecast_v5/PROTOCOL.md", ROOT / "etasfast/build.sh"]
    for folder in ("forecast_v5", "forecast_v4/npp", "etasfast/etasfast", "etasfast/csrc"):
        files.extend(f for f in (ROOT / folder).iterdir() if f.suffix in (".py", ".c", ".h"))
    for name in results:
        for prefix in ("", "adaptive_"):
            files.append(ROOT / "results/earthquakenpp" / f"info_{prefix}{name}.json")
    manifest = dict(experiment="v5.1", inputs=inputs,
                    sources={str(f.relative_to(ROOT)): digest(f) for f in files},
                    python=platform.python_version(),
                    packages={k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pandas", "shapely")},
                    threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                    tasks={k: r[2] for k, r in results.items()})
    output.mkdir(parents=True, exist_ok=False)
    blocks.to_csv(output / "blocks.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    manifest["outputs"] = {file: digest(output / file) for file in ("blocks.csv", "summary.csv")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(summary.to_string(index=False))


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
    results = {}
    for name in args.tasks:
        print(f"Fitting {name}", flush=True)
        results[name] = run_task(work, name)
    save(args.output, inputs, results)


if __name__ == "__main__":
    main()
