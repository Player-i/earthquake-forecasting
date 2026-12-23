"""Fixed v3 learning and blending choices, shared by both sides of the ablation."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forecast_v4" / "npp"))
import npp
import run_npp


def settings(name, prefix=""):
    if name not in npp.DATASETS:
        raise ValueError(f"Unknown task {name}")
    path = ROOT / "results" / "earthquakenpp" / f"info_{prefix}{name}.json"
    return json.loads(path.read_text())


def predict(name, train, test):
    """Return the multiplier on the regional ETAS rate for all events and controls."""
    meta = settings(name)
    group, size = meta["chosen_G"].split("/")
    w, v, map_weight = meta["blend_w"]
    if map_weight != 0 or min(w, v) < 0 or abs(w + v - 1) > 1e-10:
        raise ValueError("This ablation requires the original two-component blend")
    cols = npp.feat_cols(train, run_npp.GROUPS[group])
    model = npp.fit(train, cols, run_npp.SIZES[size], seed=0)
    multiplier = w * np.exp(npp.f_of(model, test) + model.alpha_) + v
    if not np.all(np.isfinite(multiplier) & (multiplier > 0)):
        raise ValueError("Nonpositive or invalid intensity multiplier")
    return multiplier, float(model.alpha_)
