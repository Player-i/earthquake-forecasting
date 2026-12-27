"""Verify published scores from aggregate ledgers without a prediction panel.

Hashes protect the archived Monte Carlo errors. Per-control contributions
are unavailable here, so they cannot be re-estimated. Similarly, we replay
detector summaries from the saved scores without rerunning PhaseNet.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v5.evaluation import summarize
from forecast_v5.learner import npp
from . import panel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VERSIONS = ("v5.5", "v5.6", "v5.7", "v5.8")
OUTPUTS = {"blocks.csv", "summary.csv", "effects.csv", "diagnostics.csv"}
# Detector exports have no benchmark manifest. Pin their labelling code,
# inputs and original uncompressed ledgers independently.
_WAVE = {
    "forecast_v53/archive.py": "39d2c9ec95a1d52ed659671b5bb4670ae99e1954593a274679c21d1c29915341",
    "forecast_v53/experiment.py": "53779573db2bd338bd7fc957a031d849ff769c00cc68588c7986cb68787a35f2",
    "forecast_v53/inputs.json": "b6cbb2e69668f9b037269364977e98750f948f03a4de4ee1bfd523902b90adfd",
    "forecast_v55/weak.py": "0c973cb0f69151d7591092873752b12504a060affd45dd4094f906a0d9e2fe7d",
}
_LEDGERS = {
    "v5.5": {"results/v5.5/weak/ledger.csv":
             "fb7f8e94ceb0fac2e7d5091f874a32e83dedf89d128c7d2778ec7dcabfe4c3e7"},
    "v5.6": {"results/v5.6/detection/ledger.csv":
             "f9228fdcf2323860f2b207f80ec62b4aeba5866b7ae5e5bac1987c5427541d33",
             "forecast_v56/detector.py":
             "ec29fda8d8d1aa59663d9368091909c3e34661b58f90d764da6aebedc9562ab1"},
}


def _hashes(root, expected):
    for name, digest in expected.items():
        file = root / name
        if (not file.resolve().is_relative_to(root.resolve()) or not file.is_file()
                or sha256(file.read_bytes()).hexdigest() != digest):
            raise ValueError(f"Missing or changed file: {name}")


def _read(file):
    return pd.read_csv(file, float_precision="round_trip")


def _compare(recorded, replayed):
    pd.testing.assert_frame_equal(recorded.reset_index(drop=True), replayed.reset_index(drop=True),
                                  check_dtype=False, rtol=1e-11, atol=1e-12)


def _parent(blocks, parent, audit):
    keys = ["dataset", "start", "end", "events"]
    if not blocks[keys].reset_index(drop=True).equals(parent[keys].reset_index(drop=True)):
        raise ValueError("Window or target-count mismatch with V5.4")
    if not np.isfinite(blocks.drop(columns="dataset").to_numpy()).all():
        raise ValueError("Nonfinite block score")
    drift = audit["parent_max_abs_block_nats"]
    if not (0 <= drift <= 1.e-7 and 0 <= audit["replay_max_abs_block_nats"] <= 1.e-7):
        raise ValueError("Parent drift exceeds tolerance")
    # panel.read computes the declared drift over all parent arms using the
    # default CSV parser. Check the two retained arms with that same parser.
    for label in ("v54", "adaptive"):
        if np.abs(blocks[label].to_numpy() - parent[label].to_numpy()).max() > drift + 1.e-12:
            raise ValueError(f"Excess V5.4 drift in {label}")


def _effects(blocks, effects, arms):
    if set(effects.model) != arms or len(effects) != len(arms):
        raise ValueError("Missing or duplicate effect")
    for row in effects.itertuples():
        delta = (blocks[row.model] - blocks.v54).sum()
        np.testing.assert_allclose([row.event_reward - row.count_charge, row.total_nats],
                                   delta, rtol=1.e-11, atol=1.e-8)


def check_benchmark(folder, tasks=None):
    """Verify a benchmark directory. Explicit tasks must match the whole export."""
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    if set(meta["outputs"]) != OUTPUTS or not meta["sources"]:
        raise ValueError("Incomplete manifest")
    _hashes(ROOT, meta["sources"])
    _hashes(folder, meta["outputs"])
    panel.check_sources()
    parent = pd.read_csv(panel.ARCHIVE / "blocks.csv")
    expected = set(npp.DATASETS if tasks is None else tasks)
    if not expected or not expected <= set(npp.DATASETS) or set(meta["tasks"]) != expected:
        raise ValueError("Unexpected benchmark tasks")
    blocks, summary, effects, diagnostics = (
        _read(folder / f"{key}.csv") for key in ("blocks", "summary", "effects", "diagnostics"))
    for table in (blocks, summary, effects, diagnostics):
        if set(table.dataset) != expected:
            raise ValueError("Incomplete task coverage")
    if diagnostics.dataset.duplicated().any():
        raise ValueError("Duplicate diagnostics")
    arms = set(blocks.columns) - {"dataset", "start", "end", "events", "adaptive", "v54"}
    pairs = set(zip(summary.model, summary.reference))
    models = set(summary.model) | set(summary.reference)
    if (not arms or not arms <= models or not models <= arms | {"adaptive", "v54"}
            or any(k == ref for k, ref in pairs)):
        raise ValueError("Invalid model comparisons")
    for name, audit in meta["tasks"].items():
        rows = blocks[blocks.dataset == name]
        _parent(rows, parent[parent.dataset == name], audit)
        _effects(rows, effects[effects.dataset == name], arms)
        scores = summary[summary.dataset == name]
        se = {(r.model, r.reference): r.mc_se_nats for r in scores.itertuples()}
        if set(se) != pairs or len(scores) != len(pairs) or (scores.mc_se_nats < 0).any():
            raise ValueError("Missing or duplicate pair or invalid Monte Carlo error")
        _compare(scores, summarize(rows, se))
    return len(summary)


def check_detector(version):
    """Check calibration thresholds and every summary row, including ties."""
    _hashes(ROOT, _WAVE | _LEDGERS[version])
    if version == "v5.5":
        from .weak import summarize as replay
        folder = RESULTS / version / "weak"
    else:
        from forecast_v56.detector import summarize as replay
        folder = RESULTS / version / "detection"
    operating, report = replay(_read(folder / "ledger.csv"))
    _compare(_read(folder / "thresholds.csv"), operating)
    # Pandas reads a nullable integer export as float when there are blanks.
    if "new_requiring_weak" in report:
        report["new_requiring_weak"] = report.new_requiring_weak.astype(float)
    _compare(_read(folder / "summary.csv"), report)
    return len(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="*", help="E.g. v5.5 v5.6. Default: all available.")
    parser.add_argument("--benchmark", type=Path, help="Check a standalone benchmark folder only")
    parser.add_argument("--tasks", nargs="+", choices=npp.DATASETS,
                        help="Exact task list for a partial --benchmark export")
    args = parser.parse_args()
    if args.benchmark is not None:
        if args.versions:
            parser.error("Choose versions or --benchmark")
        print(args.benchmark, check_benchmark(args.benchmark, args.tasks), "paired scores verified")
        return
    if args.tasks:
        parser.error("--tasks requires --benchmark")
    versions = args.versions or [v for v in VERSIONS if (RESULTS / v / "benchmark").is_dir()]
    if not versions or not set(versions) <= set(VERSIONS):
        parser.error(f"Expected one or more of {VERSIONS}")
    for v in versions:
        print(v, check_benchmark(RESULTS / v / "benchmark"), "paired scores verified")
        if v == "v5.5" or (v == "v5.6" and (RESULTS / v / "detection").is_dir()):
            print(v, check_detector(v), "detector rows verified")


if __name__ == "__main__":
    main()
