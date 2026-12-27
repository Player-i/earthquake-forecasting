"""Run the precommitted GeoNet M4.0 transfer, using only local data."""
import argparse
import json
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from forecast_comparison.run import adjusted
from forecast_v52.catalog import settings, uniform_fit
from forecast_v52.queries import area_km2, resolution
from forecast_v510 import run as model
from . import geonet

parent = model.parent
RECIPE = "SCEDC_30"  # tells V5 which stored hyperparameters and cell width to use
NAME = "GeoNet_40"
RIVALS = ("regional", "regional_online", "adaptive", "adaptive_online")
# EarthquakeNPP SCEDC_30 initialization, with local dates, file and cutoff.
CFG = dict(fn_catalog="history.csv", auxiliary_start="2000-01-01",
           timewindow_start="2005-01-01", timewindow_end="2016-01-01",
           testwindow_end="2026-01-01", mc=4., delta_m=.1, coppersmith_multiplier=100,
           theta_0=dict(log10_mu=-5.8, log10_k0=-2.6, a=1.8, log10_c=-2.5, omega=-.02,
                        log10_tau=3.5, log10_d=-.85, gamma=1.3, rho=.66))


def catalog():
    frame = pd.read_csv(BytesIO(geonet.checked()), float_precision="round_trip")
    frame["time"] = pd.to_datetime(frame.time, utc=True).dt.tz_localize(None).dt.round("ms")
    times = frame.time
    aux, train, test, end = [pd.Timestamp(CFG[k]) for k in (
        "auxiliary_start", "timewindow_start", "timewindow_end", "testwindow_end")]
    if not (times.is_monotonic_increasing and times.is_unique and frame.Id.is_unique
            and times.min() >= aux and times.max() < end and (frame.magnitude >= 4.).all()
            and frame.latitude.between(-48, -34).all() and frame.longitude.between(164, 180).all()
            and resolution(RECIPE) == .001):
        raise ValueError("Unexpected GeoNet catalog or grid")
    np.testing.assert_array_equal(times.searchsorted([train, test, end]), [1935, 5192, 7606])
    xy = np.array([[-48., 164.], [-48., 180.], [-34., 180.], [-34., 164.]])
    day = pd.Timedelta(days=1)
    data = dict(name=RECIPE, cfg=CFG, poly_xy=xy, poly=Polygon(xy), area=area_km2(xy), mc=4.,
                t=((times-aux)/day).to_numpy(), time=times.to_numpy(),
                la=frame.latitude.to_numpy(), lo=frame.longitude.to_numpy(),
                m=frame.magnitude.to_numpy(), T_train=(train-aux)/day,
                T_test=(test-aux)/day, T_end=(end-aux)/day, test_idx=np.flatnonzero(times >= test))
    return data, frame.loc[times < test].copy()


def fit(data, history):
    if len(history) != 5192 or history.time.max() >= pd.Timestamp(CFG["timewindow_end"]):
        raise ValueError("Assessment rows in fitting data")
    plain = uniform_fit(data, history)
    choice = settings(RECIPE, "adaptive_")
    with TemporaryDirectory() as folder:
        dest = Path(folder)/parent.npp.REPO_REL/"Experiments/ETAS"
        dest.mkdir(parents=True)
        history.to_csv(dest/CFG["fn_catalog"], index=False, date_format="%Y-%m-%d %H:%M:%S.%f")
        local = parent.adaptive.fit_adaptive(folder, data, CFG["timewindow_end"],
                                             choice["chosen_k"], choice["chosen_floor_km"])
    if local["n_t"] != 3257 or local["n_nan"]:
        raise ValueError("Unexpected fitted background")
    bases = dict(regional=parent.make_base(data, plain), adaptive=parent.adaptive.AdaptiveBase(data, local))
    details = {k: {i: item[i] for i in ("theta", "iterations", "m_ref")}
               for k, item in (("regional", plain), ("adaptive", local))}
    return bases, details


def benchmark():
    data, history = catalog()
    bases, meta = fit(data, history)
    base = bases["regional"]
    edges = np.r_[np.arange(data["T_test"], data["T_end"], 30.), data["T_end"]]
    train = parent.rows(base, data["T_train"], data["T_test"], 3., 103)
    test = parent.rows(base, edges[0], edges[-1], 5., 104)
    draws = {key: model.exposure.sample(base, edges[:-1], seed)
             for key, seed in model.SEEDS.items()}
    combined, alpha = model.predict(data, base, train, test, draws)
    g = combined["v54"]
    offset, updates = len(test), {}
    for key in model.SEEDS:
        stop = offset + len(draws[key])
        updates[key] = g[offset:stop]
        offset = stop
    if offset != len(g):
        raise ValueError("Unexpected prediction size")
    b = model.state(NAME, base, edges[:-1], draws, updates)
    g = g[:len(test)]
    b["end"], b["events"] = edges[1:], np.diff(np.searchsorted(base.t, edges))
    target, block, weight = model.score.indices(test, b)
    np.testing.assert_array_equal(test.ev.to_numpy()[target], data["test_idx"])
    np.testing.assert_array_equal(b.previous_n.iloc[1:], b.events.iloc[:-1])
    n = b.events.to_numpy()

    def rewards(logs):
        return np.bincount(block[target], weights=logs, minlength=len(b))

    for key, ref in bases.items():
        logs, meta[key]["quadrature"] = parent.event_logs(ref)
        mass = ref.expected_region(edges)
        b[key+"_reward"], b[key+"_exposure"] = rewards(logs), mass
        b[key] = b[key+"_reward"] - mass
        b[key+"_scale"], b[key+"_online"] = adjusted(n, mass, b[key])
    exposure = b.regional_exposure.to_numpy()
    np.testing.assert_allclose(weight.sum(), exposure.sum(), rtol=1e-8)
    # Keep sufficient statistics for an independent reconstruction and check.
    b["log_factor"] = rewards(np.log(g[target]))
    b["control_mass"] = np.bincount(block[~target], weights=weight, minlength=len(b))
    b["control_v54"] = np.bincount(block[~target], weights=weight*g[~target], minlength=len(b))
    for key in model.SEEDS:
        scales = b[key].to_numpy()
        scaled = g * scales[block]
        charge = parent.npp.corrected_integrals(exposure, block[~target], weight, scaled[~target])
        b[key+"_scale"], b[key+"_charge"] = scales, charge
        b[key] = b.regional_reward + rewards(np.log(scaled[target])) - charge
        meta[key+"_mc_se_nats"] = parent.npp.fixed_count_se(weight*(scaled[~target]-1.), int(n.sum()))
    if not np.isfinite(b.drop(columns="dataset")).all().all():
        raise ValueError("Non-finite results")
    meta.update(area_km2=data["area"], controls=len(weight), alpha=alpha, config=CFG,
                hyperparameters=RECIPE, extract_sha256=geonet.SHA, raw_sha256=geonet.RAW)
    return b, meta


def summarize(blocks):
    """Recompute the strongest fixed rival on each whole resampled window."""
    a = blocks[["events", "v510", "repeat", *RIVALS]].to_numpy(float)

    def gains(total, index):
        if np.any(total[..., 0] <= 0):
            raise ValueError("Empty resampled catalog")
        rivals = total[..., 3:]
        best = rivals.max(axis=-1, keepdims=True)
        delta = total[..., index, None] - np.concatenate((rivals, best), axis=-1)
        return np.exp(delta/total[..., 0, None])

    total = a.sum(0)
    best = RIVALS[total[3:].argmax()]
    out = pd.DataFrame(dict(reference=[*RIVALS, "best_of_four"], best_rival=best,
                            events=int(total[0]), v510_ll=total[1],
                            rival_ll=np.r_[total[3:], total[3:].max()],
                            gain=gains(total, 1), repeat_gain=gains(total, 2)))
    for width in (1, 6):
        groups = np.add.reduceat(a, np.arange(0, len(a), width), axis=0)
        row_idx = np.random.default_rng(1).integers(len(groups), size=(2000, len(groups)))
        sample = gains(groups[row_idx].sum(axis=1), 1)
        low, high = np.percentile(sample, [2.5, 97.5], axis=0)
        out[f"low_{30*width}d"], out[f"high_{30*width}d"] = low, high
    return out


def save(path, blocks, meta):
    path.mkdir(parents=True, exist_ok=False)
    summary = summarize(blocks)
    blocks.to_csv(path/"blocks.csv", index=False)
    summary.to_csv(path/"summary.csv", index=False)
    root = Path(__file__).resolve().parents[1]
    files = ["challenge_transfer/PROTOCOL.md", "challenge_transfer/run.py",
             "challenge_transfer/geonet.py", "forecast_v510/run.py", "forecast_v510/exposure.py",
             "forecast_comparison/run.py", "forecast_v54/benchmark.py", "forecast_v52/catalog.py",
             "forecast_v52/queries.py", "forecast_v52/cells.py", "forecast_v5/learner.py",
             "results/earthquakenpp/info_SCEDC_30.json", "results/earthquakenpp/info_adaptive_SCEDC_30.json"]
    meta.update(python=platform.python_version(), packages={k: version(k) for k in (
        "numpy", "pandas", "scipy", "scikit-learn", "etas", "shapely")},
        sources={k: parent.digest(root/k) for k in files},
        outputs={k: parent.digest(path/k) for k in ("blocks.csv", "summary.csv")})
    (path/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False, sort_keys=True)+"\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    save(args.output, *benchmark())
