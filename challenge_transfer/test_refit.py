"""End-to-end check on a clean CPU from the attributed, packaged GeoNet extract."""
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def test_geonet_cold_replication(tmp_path, capsys):
    # Exercise fresh fitting, not just replay of a saved score. Limit this
    # computation to a single thread even on a many-core CI runner.
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    root = Path(__file__).resolve().parents[1]
    folder = tmp_path/"refit"
    subprocess.run([sys.executable, "-m", "challenge_transfer.run",
                    "--output", str(folder)], cwd=root, env=env, check=True)

    def load(directory, table):
        with (directory/table).open() as handle:
            return list(csv.DictReader(handle))

    recorded = root/"results"/"challenge_transfer"
    actual = load(folder, "blocks.csv")
    reference = load(recorded, "blocks.csv")
    assert len(actual) == len(reference) == 122
    for field in ("events", "start", "end"):
        assert [float(r[field]) for r in actual] == [float(r[field]) for r in reference]
    for row, ref in zip(load(folder, "summary.csv"), load(recorded, "summary.csv"), strict=True):
        assert row["reference"] == ref["reference"] and int(row["events"]) == 2414
        # Tree splits and optimizer trajectories may differ across CPUs.
        # Fail on >1 percentage point absolute change in any gain ratio.
        for field in ("gain", "repeat_gain"):
            np.testing.assert_allclose(float(row[field]), float(ref[field]), rtol=0., atol=.01)
    best = load(folder, "summary.csv")[-1]
    assert best["reference"] == "best_of_four"
    with capsys.disabled():
        print(f"\nGeoNet fresh CPU fit | 2414 reports | 122 blocks | "
              f"best ETAS {best['best_rival']} | ratio {float(best['gain']):.8f}", flush=True)
