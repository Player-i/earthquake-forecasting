"""Replay the three archived fits on a freshly exported common panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from .checkpoint import decode
from .report import ROOT, read, report
from .score import digest, scores


def replay(path, folder):
    report(folder, True)
    manifest = json.loads((folder / "manifest.json").read_text())
    if digest(path) != manifest["input_sha256"]:
        raise ValueError("Panel digest changed. Use the pinned catalog export environment.")
    with np.load(path) as f:
        panel = dict(f)
    rows = read(folder / "all_seeds.csv")
    for seed in (1, 2, 3):
        model = decode(folder / f"weights{seed}.json")
        table = [r for r in rows if int(r["seed"]) == seed]
        result = scores(panel, model, True)
        for k, values in zip(("events", "nkf", "nkf_online", "nkf_exposure", "nkf_scale"),
                             result, strict=True):
            expected = np.array([float(r[k]) for r in table])
            np.testing.assert_allclose(values, expected, rtol=0., atol=1.e-8)
    print("Recreated every seed and block directly from the panel and network weights.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT/"challenge_nkf")
    args = p.parse_args()
    replay(args.panel, args.folder)
