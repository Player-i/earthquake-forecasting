"""Replay the V5 recipe on the SCEDC catalogs in the authors' ST-NKF ledgers."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v510 import run as v5
from forecast_v52.catalog import uniform_fit
from . import st_archive

parent = v5.parent
npp = parent.npp
TASKS = ("SCEDC_30", "SCEDC_25", "SCEDC_20")


def prepare(work, root, name):
    """Load settings only from EarthquakeNPP, all event fields from ST-NKF."""
    if name not in TASKS:
        raise ValueError("Expected an SCEDC archive")
    parent.verify_inputs(work)
    source = st_archive.read(root, name)
    target = source.loc[source.step == "test"].copy()
    # Do not pass published model outputs into any part of our fit.
    frame = source.loc[:target.index[-1], ["latitude", "longitude", "time_days", "magnitude"]].copy()
    data = npp.load(work, name)
    day = pd.Timedelta(days=1)
    epoch = (data["aux"] - pd.Timestamp("1970-01-01")) / day
    t = frame.time_days.to_numpy() - epoch
    frame["time"] = pd.to_datetime(frame.time_days, unit="D", origin="unix")
    ids = target.index.to_numpy()
    np.testing.assert_array_equal(ids, np.flatnonzero(t >= data["T_test"]))
    data.update(t=t, m=frame.magnitude.to_numpy(), la=frame.latitude.to_numpy(),
                lo=frame.longitude.to_numpy(), time=frame.time.to_numpy(), test_idx=ids)
    # Native raw magnitude cutoffs. No rounding by the inversion step.
    data["cfg"]["delta_m"] = 0.0
    # Fit up to the final validation event, not the next gap.
    data["cfg"]["timewindow_end"] = frame.time.iloc[ids[0]-1] + pd.Timedelta(microseconds=1)
    fit = uniform_fit(data, frame.iloc[:ids[0]].copy())
    base = parent.make_base(data, fit)
    # The upstream likelihood integrates from the previous report and stops at
    # the last report. Move each endpoint by one floating point step for [a,b).
    left = np.nextafter(t[ids[0]-1], np.inf)
    right = np.nextafter(t[ids[-1]], np.inf)
    edges = np.r_[np.arange(left, right, 30.), right]
    print(name, "fitting with", ids[0], "past records,", len(ids), "targets", flush=True)
    train = parent.rows(base, data["T_train"], left, 3., 103)
    test = parent.rows(base, left, right, 5., 104)
    np.testing.assert_array_equal(test.loc[test.is_target, "ev"], ids)
    samples = {k: v5.exposure.sample(base, edges[:-1], seed) for k, seed in v5.SEEDS.items()}
    return data, base, target, train, test, samples, edges, fit


def forecast(prepared):
    data, base, target, train, test, samples, edges, fit = prepared
    mult, alpha = v5.predict(data, base, train, test, samples)
    g = mult["v54"]
    offset = len(test)
    updates = {}
    for k in v5.SEEDS:
        updates[k] = g[offset:offset + len(samples[k])]
        offset += len(samples[k])
    if offset != len(g):
        raise ValueError("Unrecognized query count")
    paths = v5.state(data["name"], base, edges[:-1], samples, updates)
    return base, target, test, edges, g[:len(test)], paths, alpha, fit


def jacobian(x, y):
    """Spherical km² per archived projected km², accounting for both radii."""
    radius = 6371.
    angle = np.hypot(x, y) / radius
    ratio = (npp.RE / radius)**2 * np.sinc(angle / np.pi)
    if not np.all(np.isfinite(ratio) & (ratio > 0)):
        raise ValueError("Invalid map area ratio")
    return ratio


def evaluate(base, target, test, edges, g, paths, alpha, fit):
    """Keep both model scores in days and projected km², including empty time."""
    name = base.dat["name"]
    ids = target.index.to_numpy()
    mask = test.is_target.to_numpy()
    np.testing.assert_array_equal(test.ev.to_numpy()[mask], ids)
    tq = test.t.to_numpy()
    np.testing.assert_array_equal(tq[mask], base.t[ids])
    block = np.searchsorted(edges, tq, side="right") - 1
    nb = len(edges)-1
    if (block < 0).any() or (block >= nb).any():
        raise ValueError("Query outside the forecast window")
    # A multiplier is constant across each reporting cell. The underlying
    # ETAS rate varies within that cell, so use the exact event point here.
    point = base.rate(base.t[ids], base.la[ids], base.lo[ids])[0]
    jac = jacobian(target.x.to_numpy(), target.y.to_numpy())
    if (point <= 0).any() or not np.isfinite(point).all():
        raise ValueError("Invalid point rate")

    def at_events(values):
        return np.bincount(block[mask], weights=values, minlength=nb)

    totals = paths.copy()
    totals["end"] = edges[1:]
    totals["events"] = np.bincount(block[mask], minlength=nb)
    np.testing.assert_array_equal(totals.events.to_numpy()[:-1], totals.previous_n.to_numpy()[1:])
    totals["stnkf"] = at_events(target.logli_ts.to_numpy())
    totals["stnkf_int"] = at_events(target.intlam.to_numpy())
    totals["point_reward"] = at_events(np.log(point * jac))
    totals["learned_reward"] = at_events(np.log(g[mask]))
    regional = base.expected_region(edges)
    plane, inside = base.cum(edges)
    outside = np.diff(plane - inside)
    if (outside < -1e-7).any():
        raise ValueError("Negative outside mass")
    totals["regional_mass"], totals["outside_mass"] = regional, outside
    totals["regional"] = totals.point_reward - regional
    w = test.L.to_numpy()[~mask]
    np.testing.assert_allclose(w.sum(), regional.sum(), rtol=1e-8)
    meta = {}
    for key in v5.SEEDS:
        scale = paths[key].to_numpy()
        adjusted = g * scale[block]
        integral = npp.corrected_integrals(regional, block[~mask], w, adjusted[~mask])
        totals[key+"_scale"] = scale
        totals[key+"_charge"] = integral
        totals[key] = totals.point_reward + totals.learned_reward + totals.events*np.log(scale) - integral
        # Conservative alternate definition: outside the catalog, retain
        # uncorrected ETAS triggering times the learned count adjustment.
        totals[key+"_plane"] = totals[key] - outside*scale
        meta[key+"_mc_se_nats"] = npp.fixed_count_se(w*(adjusted[~mask]-1), len(ids))
    if not np.isfinite(totals.drop(columns="dataset").to_numpy()).all():
        raise ValueError("Nonfinite summary")
    meta.update(alpha=alpha, fit={k: v for k, v in fit.items() if k != "theta"},
                inputs=st_archive.SHA256[name], controls=len(w), revision=st_archive.REVISION,
                joint_stnkf=float(target.logli_ts.mean()), events=len(ids),
                negative_stnkf_integrals=int((target.intlam < 0).sum()),
                jacobian_nats=float(np.log(jac).mean()))
    return totals, meta


def summarize(b):
    """Preserve primary score, edge sensitivity, second stream and reference."""
    n = int(b.events.sum())
    records = []
    for key in ("v510", "v510_plane", "repeat", "repeat_plane", "regional"):
        delta = (b[key] - b.stnkf).sum()/n
        records.append(dict(dataset=b.dataset.iloc[0], model=key, events=n,
                            model_ll=b[key].sum()/n, stnkf_ll=b.stnkf.sum()/n,
                            nats=delta, gain=np.exp(delta)))
    return pd.DataFrame(records)


def save(output, results):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    blocks = pd.concat([b for b, _ in results], ignore_index=True)
    summary = pd.concat([summarize(b) for b, _ in results], ignore_index=True)
    meta = {b.dataset.iloc[0]: m for b, m in results}
    for key, df in (("blocks", blocks), ("summary", summary)):
        df.to_csv(path / (key + ".csv"), index=False)
    files = ("st_replay.py", "st_archive.py", "PROTOCOL.md")
    info = dict(tasks=meta, sources={k: parent.digest(Path(__file__).with_name(k)) for k in files},
                outputs={k: parent.digest(path / k) for k in ("blocks.csv", "summary.csv")})
    (path / "manifest.json").write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False,
                                                    default=lambda x: x.item()) + "\n")
    print(summary.to_string(index=False))


def task(work, archive, name):
    return evaluate(*forecast(prepare(work, archive, name)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.tasks)) != len(args.tasks):
        parser.error("Use a new output path and unique task names")
    save(args.output, [task(os.environ["QUAKE_WORKDIR"], args.archive, n) for n in args.tasks])
