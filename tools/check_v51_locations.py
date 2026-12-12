"""Post hoc location stress test for SCEDC using the fixed v5.1 recipe.

Replace the benchmark's duplicate-only offsets by independent perturbations for
every in-region coordinate. Refit both ETAS bases and both learned corrections.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v5.evaluation import adaptive_blocks
from forecast_v5.geometry import augment
from forecast_v5.learner import npp, predict, settings
from forecast_v5.run import evaluate, verify_inputs

TASKS = ("SCEDC_20", "SCEDC_25", "SCEDC_30")


def jitter(raw):
    # Reflect at the rectangle boundaries, retaining points on the original grid inside.
    low, high = np.array([-122., 32.]), np.array([-114., 37.])
    noise = np.random.default_rng(42).uniform(-.0025, .0025, size=raw.shape)
    xy = raw + noise
    inside = ((raw >= low) & (raw <= high)).all(axis=1)
    xy = np.where(xy < low, 2 * low - xy, np.where(xy > high, 2 * high - xy, xy))
    return np.where(inside[:, None], xy, raw)


def rebuild(work, temp, name):
    source, dest = work / npp.REPO_REL, temp / npp.REPO_REL
    catalog = Path("Datasets/SCEDC/SCEDC_catalog.csv")
    config = Path("Experiments/ETAS")
    for f in (config / "config" / f"{name}.json", config / f"output_data_{name}/parameters_0.json",
              config / f"output_data_{name}/ll_scores.json", catalog.with_name("SCEDC_shape.npy")):
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / f, dest / f)
    frame = pd.read_csv(source / catalog)
    coords = ["longitude", "latitude"]
    xy = frame[coords].to_numpy(copy=True)
    mask = (np.abs(xy - xy.round(3)) > 1e-11).any(axis=1)
    raw = xy.copy()
    offsets = np.random.RandomState(42).uniform(-.0025, .0025, (mask.sum(), 2))
    raw[mask] = (xy[mask] - offsets).round(3)
    np.testing.assert_array_equal(pd.DataFrame(raw).duplicated(keep=False).to_numpy(), mask)
    np.testing.assert_allclose(raw[mask] + offsets, xy[mask], atol=1e-11, rtol=0)
    dates = pd.to_datetime(frame.time, format="mixed")
    if not dates.is_monotonic_increasing:
        raise ValueError("The input order changed")
    changed = jitter(raw)
    for year in (2005, 2014):
        stop = int((dates < pd.Timestamp(year, 1, 1)).sum())
        np.testing.assert_array_equal(jitter(raw[:stop]), changed[:stop])
    frame[coords] = changed
    frame.to_csv(dest / catalog, index=False)
    return frame


def run(work, temp, name):
    frame = rebuild(work, temp, name)
    original, data = npp.load(str(work), name), npp.load(str(temp), name)
    for key in ("time", "m"):
        np.testing.assert_array_equal(data[key][data["test_idx"]], original[key][original["test_idx"]])
    print(f"Catalog sizes {len(original['t'])} and {len(data['t'])}", flush=True)
    import adaptive  # makes the local etasfast package available
    import etasfast as ef

    cfg = data["cfg"]
    zone = ef.Zone(frame, data["poly_xy"], mc=cfg["mc"], delta_m=cfg["delta_m"],
                   auxiliary_start=cfg["auxiliary_start"], timewindow_start=cfg["timewindow_start"],
                   timewindow_end=cfg["timewindow_end"], coppersmith_multiplier=cfg["coppersmith_multiplier"],
                   earth_radius=npp.RE)
    fit = ef.fit(zone, cfg["theta_0"], free_background=False)
    base = npp.Base(data, params=fit["theta"])
    del fit, zone, frame  # Release the pair arrays before the independent adaptive fit.
    split = data["T_test"]
    edges = np.r_[np.arange(split, data["T_end"], 30.), data["T_end"]]
    reference = adaptive_blocks(str(temp), data, edges, settings(name, "adaptive_"))
    train, _ = npp.rows(base, data["T_train"], split, 3., 103)
    test, _ = npp.rows(base, split, data["T_end"], 5., 104)
    v3, a3 = predict(name, train, test)
    v5, a5 = predict(name, augment(base, train), augment(base, test))
    _, table, _ = evaluate(data, base, test, edges, reference, v3, v5, a3, a5)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    args = parser.parse_args()
    work = Path(os.environ["QUAKE_WORKDIR"])
    verify_inputs(work)
    with tempfile.TemporaryDirectory() as folder:
        table = run(work, Path(folder), args.task)
    table.to_csv(args.output, index=False, mode="x")
    print(table.to_string(index=False))
