"""Replay the paired injection experiment and write the compact trial ledger."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .analysis import calibration, expand, summarize
from .archive import ROOT, WEIGHTS, digest, panel
from .experiment import LEVELS, batches, design, prepare
from .pickers import masks, neural_picker, trigger_picker


def run(data, output):
    if output.exists():
        raise ValueError("Output directory must be new")
    events = panel()
    detectors = {"phase": neural_picker(data), "trigger": trigger_picker}
    output.mkdir(parents=True)
    quality, frames = [], []
    for e, trials in design(events):
        print(e["name"], flush=True)
        sites, scale, q = prepare(data, e)
        quality.extend(q)
        records = []
        for meta, arrivals, windows in batches(sites, scale, trials):
            row = dict(event=e["event"], split=e["split"], **meta)
            x = windows.reshape(-1, 3, windows.shape[-1])
            for key, pick in detectors.items():
                codes = masks(pick(x), arrivals, len(LEVELS))
                row.update({f"{key}{j}": code for j, code in enumerate(codes)})
            records.append(row)
        frames.append(pd.DataFrame(records))
        frames[-1].to_csv(output / (e["event"] + ".csv"), index=False)
    trials = expand(pd.concat(frames, ignore_index=True), events)
    curves, summary = summarize(trials)
    scores, params = calibration(trials)
    for label, frame in (("quality", pd.DataFrame(quality)), ("curves", curves),
                         ("summary", summary), ("scores", scores)):
        if not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError(f"Invalid numeric result {label}")
        frame.to_csv(output / f"{label}.csv", index=False)
    (output / "calibration.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    sources = {f.name: digest(f) for f in sorted(ROOT.iterdir())
               if f.suffix in (".py", ".txt", ".json", ".md") and not f.name.startswith("test_")}
    manifest = dict(experiment="v5.3", python=platform.python_version(),
                    versions={n: version(n) for n in ("obspy", "torch", "seisbench", "pandas", "scipy", "numpy")},
                    sources=sources, weights=WEIGHTS, outputs={p.name: digest(p) for p in sorted(output.iterdir())})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(summary.query("split == 'test' and event == 'all'").to_string(index=False))
    print(scores.query("event == 'all' and background == 'both_windows'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
