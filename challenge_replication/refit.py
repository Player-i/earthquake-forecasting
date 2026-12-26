"""Rebuild both SCEDC evaluation windows without cached fits, scores or state."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v5.learner import npp, run_npp, settings
from forecast_v52.queries import area_km2, snap
from forecast_v54 import benchmark as parent
from forecast_external.transfer import extend

NAME = "SCEDC_30"
ASSESS = (104, 93001, 93002, 93003, 93004)


def variants(base, frame):
    """Six feature sets in the order used by the frozen blend."""
    geo = parent.geometry.augment(base, frame)
    yield geo
    for module in (parent.recovery, parent.context):
        yield pd.concat([geo, module.augment(base, frame)], axis=1)
    extra = parent.features.augment(base, frame)
    s, v = parent.features.SPATIAL, parent.features.VISIBILITY
    for columns in (s, v, s+v):
        yield pd.concat([geo, extra[list(columns)]], axis=1)


def train(old, plain):
    base = parent.make_base(old, plain)
    frame = parent.rows(base, old["T_train"], old["T_test"], 3., 103)
    if (frame.t >= old["T_test"]).any():
        raise ValueError("Training window violation")
    config = settings(NAME)
    group, size = config["chosen_G"].split("/")
    models = []
    for f in variants(base, frame):
        cols = npp.feat_cols(f, run_npp.GROUPS[group])
        if set(cols).intersection(npp.META):
            raise ValueError("Query metadata in features")
        models.append(npp.fit(f, cols, run_npp.SIZES[size], seed=0))
        print("Fitted member", len(models), flush=True)
    return models


def predict(base, frame, models):
    w, v, map_weight = settings(NAME)["blend_w"]
    if map_weight != 0 or len(models) != 6:
        raise ValueError("Unexpected blend")
    parts = [w*np.exp(npp.f_of(m, x)+m.alpha_) + v
             for m, x in zip(models, variants(base, frame), strict=True)]
    values = np.mean(parts, axis=0)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Invalid forecasts")
    return values


def scales(counts, prior_mass):
    """Close each previous period before taking the next update."""
    if (len(counts) != len(prior_mass)+1 or not np.isfinite(prior_mass).all()
            or np.any(np.asarray(prior_mass) <= 0)):
        raise ValueError("Missing or invalid calibration mass")
    scale = []
    total = mass = 200.
    for i, n in enumerate(counts):
        scale.append(max(.6, min(1.5, total / mass)))
        if i < len(prior_mass):
            total += int(n)
            mass += prior_mass[i]
    return np.array(scale)


def calibration(base, models, edges, seed):
    times, lat, lon, weights, index = [], [], [], [], []
    for i, (a, b) in enumerate(zip(edges[:-2], edges[1:-1])):
        expected = base.expected_region(np.array([a, b]))[0]
        density = 2. if round(2*expected) else 1./expected
        r = base.sample_controls(a, b, density, np.random.default_rng(seed+i))
        if r["n"] != max(1, round(2*expected)) or not ((a <= r["t"]) & (r["t"] < b)).all():
            raise ValueError("Incomplete calibration")
        times.extend(r["t"])
        lat.extend(r["la"])
        lon.extend(r["lo"])
        weights.extend([r["L"]]*r["n"])
        index.extend([i]*r["n"])
    t, la, lo = np.asarray(times), snap(lat, .001), snap(lon, .001)
    q = npp.features(base, t, la, lo, groups=("cat", "base", "loc"))
    q["t"], q["la"], q["lo"] = t, la, lo
    q["is_target"], q["L"], q["ev"] = False, weights, -1
    return np.bincount(index, weights=weights*predict(base, q, models))


def periods(start, cutoff, end):
    early = np.arange(start, cutoff, 30.)
    late = cutoff + np.r_[np.arange(0., 301., 30.), 304., 334.]
    edges = np.r_[early, late]
    if len(early) != 74 or end != edges[-1] or not (np.diff(edges) > 0).all():
        raise ValueError("Unexpected calendar")
    return edges


def run(work, archive):
    inputs = parent.verify_inputs(work)
    old, plain, local = parent.fit_bases(work, NAME)
    models = train(old, plain)
    data = extend(old, archive)
    start, cutoff, end = old["T_end"], data["T_test"], data["T_end"]
    edges = periods(start, cutoff, end)
    data.update(T_test=start, test_idx=np.flatnonzero(data["t"] >= start))
    times = data["t"][data["test_idx"]]
    ids = np.searchsorted(edges, times, side="right")-1
    counts = np.bincount(ids, minlength=len(edges)-1)
    if len(times) != 1219 or counts[:74].sum() != 1050 or len(counts) != 86:
        raise ValueError("Unmatched risk set")
    out = pd.DataFrame(dict(start=edges[:-1], end=edges[1:], events=counts))
    base = parent.make_base(data, plain)
    supplied = npp.Base(data, m_ref=float(data["par"]["m_ref"]))
    supplied.mu = supplied.bg_day_R / area_km2(data["poly_xy"])
    integration = {}
    for label, arm in [("regional", base), ("adaptive", parent.adaptive.AdaptiveBase(data, local)),
                       ("supplied", supplied)]:
        values, integration[label] = parent.event_logs(arm)
        exposure = arm.expected_region(edges)
        reward = np.bincount(ids, weights=values, minlength=len(counts))
        rate = scales(counts, exposure[:-1])
        out[label] = reward - exposure
        out[label+"_online"] = reward + counts*np.log(rate) - rate*exposure
        if label == "regional":
            out["base_exposure"] = exposure
            out["base_reward"] = reward

    for label, seed in [("v510", 5100), ("repeat", 6100)]:
        mass = calibration(base, models, edges, seed)
        out[label+"_previous"] = np.r_[0., mass]
        out[label+"_scale"] = scales(counts, mass)

    draws = {}
    for seed in ASSESS:
        print("Assessment draw", seed, flush=True)
        density = 5. if seed == 104 else 20.
        gains, charges = [], {"v510": [], "repeat": []}
        draws[seed] = []
        for a, b in [(0, 74), (74, 86)]:
            frame = parent.rows(base, edges[a], edges[b], density, seed)
            g = predict(base, frame, models)
            event = frame.is_target.to_numpy()
            idx = np.searchsorted(edges, frame.t.to_numpy(), side="right")-1
            np.testing.assert_array_equal(idx[event], ids[(ids >= a) & (ids < b)])
            if np.any(idx < a) or np.any(idx >= b):
                raise ValueError("Out-of-window assessment")
            draws[seed].append(int((~event).sum()))
            gains.extend(np.bincount(idx[event]-a, weights=np.log(g[event]), minlength=b-a))
            for label in charges:
                ctrl = idx[~event]
                ratio = g[~event]*out[label+"_scale"].to_numpy()[ctrl]
                increment = frame.L.to_numpy()[~event]*(ratio-1.)
                charges[label].extend(np.bincount(ctrl-a, weights=increment, minlength=b-a))
        if seed == 104:
            out["log_multiplier"] = gains
        else:
            np.testing.assert_allclose(out.log_multiplier, gains, rtol=0, atol=1e-10)
        for label, charge in charges.items():
            out[f"{label}_increment_{seed}"] = charge
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Non-finite ledger")
    meta = dict(dataset=NAME, inputs=inputs, calibration_offsets=[m.alpha_ for m in models],
                quadrature=integration, draws=draws, historical_blocks=74, continuation_blocks=12)
    return out, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    result, record = run(os.environ["QUAKE_WORKDIR"], args.archive)
    args.output.mkdir(parents=True)
    result.to_csv(args.output/"ledger.csv", index=False)
    (args.output/"fit.json").write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False)+"\n")
