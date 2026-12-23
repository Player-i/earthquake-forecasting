"""Measure reporting grid occupancy in the three SCEDC evaluation windows."""
import argparse
import os

import numpy as np
import pandas as pd

from forecast_v5.run import verify_inputs
from forecast_v5.learner import npp


def count_on_grid(lat, lon):
    on_grid = (abs(lat - lat.round(3)) < 1e-11) & (abs(lon - lon.round(3)) < 1e-11)
    return int(on_grid.sum())


def occupancy(work, task):
    data = npp.load(work, task)
    base = npp.Base(data)
    idx = data["test_idx"]
    controls = base.sample_controls(data["T_test"], data["T_end"], 5., np.random.default_rng(104))
    return dict(dataset=task, events=len(idx), events_on_grid=count_on_grid(base.la[idx], base.lo[idx]),
                controls=controls["n"], controls_on_grid=count_on_grid(controls["la"], controls["lo"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    work = os.environ["QUAKE_WORKDIR"]
    verify_inputs(work)
    table = pd.DataFrame([occupancy(work, name) for name in npp.DATASETS if name.startswith("SCEDC")])
    table.to_csv(args.output, index=False, mode="x")
    print(table.to_string(index=False))
