"""Recover pre-jitter locations and fit both regional ETAS references."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from forecast_v5.learner import npp, settings
import adaptive
import etasfast as ef

# Original coordinate precision and number of jittered rows in the pinned files.
JITTER = {"SCEDC": (3, 23685), "ComCat": (7, 2071), "SanJac": (5, 1935),
          "SaltonSea": (5, 4792), "WHITE": (6, 2594)}


def restore(xy, precision, count):
    """Invert the upstream seeded duplicate-location offsets in file order."""
    offsets = np.random.RandomState(42).uniform(-.0025, .0025, (count, 2))
    changed = np.zeros(len(xy), dtype=bool)
    j = 0
    for i in np.flatnonzero((abs(xy - xy.round(precision)) > 1e-11).any(axis=1)):
        if j == count:
            break
        raw = xy[i] - offsets[j]
        if np.max(abs(raw - raw.round(precision))) < 1e-11:
            changed[i] = True
            j += 1
    if j != count:
        raise ValueError("Unrecognized coordinate jitter sequence")
    original = xy.copy()
    original[changed] = (xy[changed] - offsets).round(precision)
    np.testing.assert_array_equal(pd.DataFrame(original).duplicated(keep=False).to_numpy(), changed)
    np.testing.assert_allclose(original[changed] + offsets, xy[changed], rtol=0, atol=1e-11)
    return original


def prepare(work, dest, name):
    """Rebuild the input in a new directory so adaptive ETAS also reads the recovered data."""
    source, target = Path(work) / npp.REPO_REL, Path(dest) / npp.REPO_REL
    cfg_path = Path("Experiments/ETAS/config") / f"{name}.json"
    cfg = json.loads((source / cfg_path).read_text())
    def relative(key):
        return Path(os.path.normpath("Experiments/ETAS/" + cfg[key]))
    output = Path("Experiments/ETAS") / ("output_data_" + name)
    for rel in (cfg_path, relative("shape_coords"), output / "parameters_0.json", output / "ll_scores.json"):
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / rel, target / rel)
    rel = relative("fn_catalog")
    frame = pd.read_csv(source / rel)
    cols = ["longitude", "latitude"]
    frame[cols] = restore(frame[cols].to_numpy(copy=True), *JITTER[name.split("_")[0]])
    # The pinned release perturbs tied timestamps by less than a microsecond.
    # Match at millisecond precision. Rate and feature calls use strictly earlier times.
    frame["time"] = pd.to_datetime(frame.time, format="mixed").dt.round("ms")
    (target / rel).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target / rel, index=False, date_format="%Y-%m-%d %H:%M:%S.%f")
    return order_ties(npp.load(str(dest), name)), frame


def uniform_fit(data, frame):
    cfg = data["cfg"]
    zone = ef.Zone(frame, data["poly_xy"], mc=cfg["mc"], delta_m=cfg["delta_m"],
                   auxiliary_start=cfg["auxiliary_start"], timewindow_start=cfg["timewindow_start"],
                   timewindow_end=cfg["timewindow_end"], coppersmith_multiplier=cfg["coppersmith_multiplier"],
                   earth_radius=npp.RE)
    res = ef.fit(zone, cfg["theta_0"], free_background=False)
    return dict(theta=res["theta"], m_ref=zone.mc_min, iterations=res["iterations"])


def fit_bases(work, name):
    with TemporaryDirectory() as dest:
        data, frame = prepare(work, dest, name)
        print(name, "recovered", len(data["t"]), "test", len(data["test_idx"]), flush=True)
        plain = uniform_fit(data, frame)
        print(name, "regional fit", plain, flush=True)
        meta = settings(name, "adaptive_")
        local = adaptive.fit_adaptive(dest, data, data["cfg"]["timewindow_end"],
                                      meta["chosen_k"], meta["chosen_floor_km"])
        print(name, "adaptive fit", local["theta"], local["iterations"], flush=True)
    return data, plain, local


def order_ties(data):
    """Make recency features reproducible under extensions of the catalog.

    For subsequent queries, break time ties by magnitude, latitude and longitude.
    At the tied time itself the whole group is excluded from the history.
    """
    idx = np.lexsort((data["lo"], data["la"], data["m"], data["t"]))
    for key in ("t", "time", "la", "lo", "m"):
        data[key] = data[key][idx]
    return data
