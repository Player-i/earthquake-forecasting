"""FERN / FERN+ as head-to-head (h2h) model objects, and inputs for any period.

Runs in the fern-tf environment (Python 3.11, TensorFlow 2.15.1 CPU, gin-config); the h2h harness file is only
imported (numpy/pandas). Typical use, in a fresh fern-tf kernel:

    import sys; sys.path.append(REPO_ROOT + "/forecast_v4/ml/fern"); import fern_h2h as fh
    path = fh.build_period_inputs("final", "test_1992_1999", 1 / 24, allow_test=True)   # final test only
    # then, in the project environment: run_test.py with EXTRA_INPUTS = [path]

The saved H2HInputs hold, for the period and delay, the shared M6+ target list (h2h.targets_from on zone_m40,
identical to run_test.py's), FERN's ln rate density at every target (per day per km^2, quakes >= mc) and its
expected M >= mc count per zone and 13-week block with a Monte Carlo variance (random lattice shifts)."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os
import sys
import json
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)
if REPO_ROOT + "/forecast_v4/h2h" not in sys.path:
    sys.path.append(REPO_ROOT + "/forecast_v4/h2h")
import fern_core as fc  # noqa: E402
import h2h  # noqa: E402

RUNS = f"{fc.CACHE}/runs"
INPUTS = f"{fc.CACHE}/inputs"


def zone_catalogs():
    """zone_m40 as exported (prep/zone_catalogs.npz): {zone: DataFrame(id, t, latitude, longitude, magnitude, depth)}
    in the study's zone order, and the meta (ZN, ZMC, BETA)."""
    meta = json.load(open(f"{fc.PREP}/zones_meta.json"))
    cat = np.load(f"{fc.PREP}/zone_catalogs.npz", allow_pickle=True)     # our own export; ids are str objects
    out = {}
    for zi, z in enumerate(meta["ZN"]):
        out[z] = pd.DataFrame(dict(id=cat[f"{zi}_id"].astype(str), t=cat[f"{zi}_t"], latitude=cat[f"{zi}_latitude"],
                                   longitude=cat[f"{zi}_longitude"], magnitude=cat[f"{zi}_magnitude"],
                                   depth=cat[f"{zi}_depth"]))
    return out, meta


class FernH2H:
    """h2h model object: name, prepare, log_rate(z, t, la, lo, delay), expected(z, edges, delay) -> (E, V)."""

    def __init__(self, name, run_dir, weights="weights_best.npz", seed=0, eval_side_deg=None, eval_shifts=None):
        self.name, self.run_dir, self.seed = name, run_dir, seed
        self.fx = fc.Forecaster(run_dir, weights=weights)
        self.side = eval_side_deg
        self.shifts = eval_shifts
        self.timing = {}

    def prepare(self, T1, T2, delay, zones, targets):
        self._t0 = time.time()

    def log_rate(self, z, t, la, lo, delay):
        return self.fx.log_rate(z, t, la, lo, delay)

    def expected(self, z, edges, delay):
        t0 = time.time()
        out = self.fx.expected(z, edges, delay, seed=self.seed, side=self.side, n_shifts=self.shifts)
        self.timing[z] = time.time() - t0
        return out


def build_period_inputs(run_tag, period, delay, variant=None, allow_test=False, out_path=None, weights="weights_best.npz",
                        name=None, seed=0, eval_side_deg=None, eval_shifts=None, verbose=True):
    """Build and save FERN's H2HInputs for a period (a key of h2h.PERIODS or (T1, T2) in days since 1990-01-01) and a
    delay (days). run_tag: 'dev' (trained 2000-2009) or 'final' (trained 2000-2019); variant: 'fern' or
    'fern_plus' (default: the variant recorded in runs/final_choice.json for 'final'). The period guard of h2h
    refuses test periods unless allow_test=True. Returns the saved path."""
    if variant is None:
        variant = json.load(open(f"{RUNS}/final_choice.json"))["variant"]
    run_dir = f"{RUNS}/{run_tag}_{variant}"
    pname, (T1, T2) = (period, h2h.PERIODS[period]) if isinstance(period, str) else (f"{period[0]:g}_{period[1]:g}", period)
    h2h.guard_period(T1, T2, allow_test)
    cats, meta = zone_catalogs()
    ZN = meta["ZN"]
    beta = np.array([meta["BETA"][z] for z in ZN])
    mc = np.array([meta["ZMC"][z] for z in ZN])
    nm = name or {"fern": "FERN", "fern_plus": "FERN+"}[variant]
    model = FernH2H(nm, run_dir, weights=weights, seed=seed, eval_side_deg=eval_side_deg, eval_shifts=eval_shifts)
    t0 = time.time()
    inp = h2h.build_inputs([model], T1, T2, delay, cats, ZN, beta, mc, period=pname, allow_test=allow_test, verbose=verbose)
    os.makedirs(INPUTS, exist_ok=True)
    if out_path is None:
        dname = h2h.V3_DELAYS.get(round(float(delay), 12), f"{delay:g}d")
        out_path = f"{INPUTS}/{run_tag}_{variant}_{pname}_{dname}.pkl"
    h2h.save_inputs(inp, out_path)
    if verbose:
        print(f"[fern_h2h] {nm} ({run_tag}) {pname} delay {delay:.4g} d: {len(inp.targets)} targets, "
              f"E(M>=mc) {inp.models[nm]['E'].sum():.1f} (MC sd {np.sqrt(inp.models[nm]['V'].sum()):.1f}), "
              f"{time.time() - t0:.0f} s -> {out_path}", flush=True)
    return out_path
