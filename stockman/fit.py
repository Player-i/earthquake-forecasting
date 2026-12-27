"""Refit uniform-background ETAS on each SCEDC history cutoff and fit window."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from . import catalog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "etasfast"))
import etasfast as ef  # noqa: E402

CUTOFFS = (30, 25, 20)
ENDS = (2005, 2014)
OUT = ROOT / "results" / "stockman" / "fits"
CONFIG_SHA = {
    20: "dd9ea4d4cb57f68302cd1ecded90211f39a3ee5df48e0ed2ee0c20ce4fc0d51b",
    25: "3d5dfc7c9b6aacb94752296956a73bb13723e38c4b0375ee162238b07157a0c8",
    30: "80f24a551bd1ce78fdff7441f8492b71fa09ab2ce1c413e2d67aa37167b15dde",
}
SHAPE_SHA = "cef0c4dc75c897f6c3f134dab2c22e0928614b94f9ec157feaddbc357e29ffc2"


def benchmark_input(relative, digest):
    work = Path(os.environ.get("QUAKE_WORKDIR", Path.home() / "quake-work"))
    path = work / ".cache/forecast_v4/npp_bench/repo" / relative
    if not path.exists():
        path = work / "stockman" / path.name
    return catalog.source(path, f"ss15859/EarthquakeNPP/{catalog.NPP_REV}/{relative}", digest)


def training_frame(frame, cut, end):
    """Restrict before constructing any source-target pairs. Restore millisecond times."""
    x = frame.loc[(frame.m >= cut) & (frame.t >= 0) & (frame.t < catalog.day(end)),
                  ["t", "la", "lo", "m"]].copy()
    if x.empty or not x.t.is_monotonic_increasing or not np.isfinite(x).all().all():
        raise ValueError("Invalid or unsorted SCEDC training input")
    x["time"] = pd.to_datetime(np.rint(x.pop("t") * 86400000).astype("int64"),
                               unit="ms", origin="1981-01-01")
    return x.rename(columns={"la": "latitude", "lo": "longitude", "m": "magnitude"})


def run(cut_id, year):
    if cut_id not in CUTOFFS or year not in ENDS:
        raise ValueError("Unknown history or training boundary")
    cfg_path = benchmark_input(f"Experiments/ETAS/config/SCEDC_{cut_id}.json", CONFIG_SHA[cut_id])
    cfg = json.loads(cfg_path.read_text())
    boundary = f"{year}-01-01"
    cut = cut_id / 10
    if (cfg["mc"] != cut or cfg["delta_m"] != .1
            or cfg["timewindow_start"][:10] != "1985-01-01"
            or cfg["auxiliary_start"][:10] != "1981-01-01"
            or cfg["timewindow_end"][:10] != "2014-01-01"):
        raise ValueError("SCEDC configuration changed")
    x = training_frame(catalog.load(end=boundary), cut, boundary)
    window = x.loc[x.time >= pd.Timestamp(cfg["timewindow_start"])]
    shape = np.load(benchmark_input("Datasets/SCEDC/SCEDC_shape.npy", SHAPE_SHA), allow_pickle=False)
    zone = ef.Zone(x, shape, mc=cut, delta_m=cfg["delta_m"],
                   auxiliary_start=cfg["auxiliary_start"], timewindow_start=cfg["timewindow_start"],
                   timewindow_end=boundary, coppersmith_multiplier=cfg["coppersmith_multiplier"],
                   earth_radius=6378.1)
    # The fitter internally filters and rounds the catalog. Check the exact fitted observations.
    if zone.n_t != len(window) or zone.n_s != len(x):
        raise ValueError("ETAS changed the history or fit window")
    np.testing.assert_allclose(zone.catalog.magnitude, x.loc[zone.catalog.index].magnitude, atol=1e-12, rtol=0)
    print(f"M{cut} before {year}: {zone.n_t} observations, {zone.n_pairs} pairs", flush=True)
    res = ef.fit(zone, cfg["theta_0"], free_background=False, tol=.001)
    if not res["history"][-1] < .001:
        raise RuntimeError("ETAS did not converge")
    return dict(cut=cut, m_ref=zone.mc_min, theta=res["theta"], beta=zone.beta, area=zone.area,
                start=cfg["timewindow_start"][:10], end=boundary,
                n_aux=zone.n_s-zone.n_t, n_train=zone.n_t,
                n_m3=int((window.magnitude >= 3).sum()), n_m4=int((window.magnitude >= 4).sum()),
                n_pairs=zone.n_pairs, iterations=res["iterations"], convergence=res["history"][-1],
                config_sha256=CONFIG_SHA[cut_id])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cut", type=int, choices=CUTOFFS, nargs="+", default=CUTOFFS)
    p.add_argument("--end", type=int, choices=ENDS, nargs="+", default=ENDS)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for year in args.end:
        for cut_id in args.cut:
            result = run(cut_id, year)
            path = OUT / f"{cut_id}_{year}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(f"{path.name}: converged in {result['iterations']} iterations", flush=True)


if __name__ == "__main__":
    main()
