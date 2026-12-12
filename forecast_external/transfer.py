"""Frozen V5.10 and six ETAS controls on the 2026 Southern California panel."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from forecast_comparison import run as audit
from forecast_v52.catalog import order_ties
from forecast_v52.queries import area_km2
from forecast_v54 import archive
from forecast_v59 import extension
from forecast_v510 import exposure, run as model

parent = model.parent
TASKS = model.transfer.TASKS
REVISION = "a76218b6a65c40e682ef8eeee6795613cc9358a6"
DIGEST = "558866798e2ad77cc99b23cb2f45a6491977e72a8d4e8ca23c17642e3004db1c"
PRIOR = {
    "comparison/blocks.csv": "7876b216f9858c4f4c98425920e18eec83bff706c447a3559cc90d3a430275e5",
    "benchmark/state.csv": "3a432de41ff82f60efe4d524d83940a2480173d013282ad2402d665664242388",
}
START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-01")


def extend(old, folder):
    """Append local earthquakes to the frozen history. Score Jan–Nov only."""
    folder = Path(folder)
    data = extension.extend(old, folder)
    frame = archive._catalog(folder, 2026, REVISION, DIGEST)
    if not frame.eid.is_unique or frame.eid.isin(extension._annual(folder).eid).any():
        raise ValueError("Repeated event ID")
    frame = frame.loc[frame.mag >= 2.]
    time = frame.origin.dt.tz_convert(None).dt.round("ms")
    lat, lon = frame.lat.to_numpy(float), frame.lon.to_numpy(float)
    dm = float(data["cfg"]["delta_m"])
    mag = np.floor(frame.mag.to_numpy(float) / dm + .5) * dm
    keep = (((time >= START) & (time < END)).to_numpy()
            & shapely.intersects_xy(data["poly"], lat, lon) & (mag >= data["mc"]))
    time = time[keep]
    aux = pd.Timestamp(data["aux"])
    start, end = (START - aux) / archive.DAY, (END - aux) / archive.DAY
    if data["T_end"] != start or not (data["t"] < start).all():
        raise ValueError("Unexpected historical coverage")
    added = order_ties(dict(t=((time - aux) / archive.DAY).to_numpy(),
                            time=time.to_numpy(), la=lat[keep], lo=lon[keep], m=mag[keep]))
    arrays = {k: np.concatenate((data[k], added[k])) for k in added}
    return dict(data, **arrays, T_test=start, T_end=end,
                test_idx=np.arange(len(data["t"]), len(arrays["t"]), dtype=np.intp))


def boundaries(data):
    """Ten 30-day groups, the four-day October remainder, then November."""
    start = data["T_test"]
    if data["T_end"] - start != 334:
        raise ValueError("Unexpected test window")
    return start + np.r_[np.arange(0., 301., 30.), 304., 334.]


def prior(name):
    panels = []
    for rel, sha in PRIOR.items():
        path = audit.ROOT / "results/v5.10" / rel
        if parent.digest(path) != sha:
            raise ValueError(f"Historical checksum failed for {rel}")
        table = pd.read_csv(path, float_precision="round_trip")
        panels.append(table.loc[table.dataset == name].reset_index(drop=True))
    old, state = panels
    if len(old) != 74 or old.end.iloc[-1] - old.start.iloc[-1] != 2.:
        raise ValueError("Bad historical panel")
    np.testing.assert_array_equal(old.start, state.start)
    np.testing.assert_array_equal(old.events.iloc[:-1], state.previous_n.iloc[1:])
    return old, state


def calibration(base, edges, seed):
    """Close 2025's two-day tail and subsequent intervals before updating."""
    def partial(a, b, ordinal):
        mass = base.expected_region(np.array([a, b]))[0]
        draws = 2. if round(2*mass) >= 1 else 1./mass
        q = parent.rows(base, a, b, draws, seed+ordinal)
        q = q.loc[~q.is_target].copy()
        if len(q) != max(1, round(2*mass)):
            raise ValueError("Incomplete short-block draw")
        np.testing.assert_allclose(q.L.sum(), mass, rtol=1.e-8)
        q["block"] = ordinal - 73
        return q

    first = partial(edges[0]-2., edges[0], 73)
    body = exposure.sample(base, edges[:11], seed+74)
    body["block"] += 1
    tail = partial(edges[10], edges[11], 84)
    draws = pd.concat([first, body, tail], ignore_index=True)
    bounds = np.r_[edges[0]-2., edges[:-1]]
    idx = draws.block.to_numpy(int)
    if draws.is_target.any() or not ((bounds[idx] <= draws.t) & (draws.t < bounds[idx+1])).all():
        raise ValueError("Invalid calibration rows")
    return draws


def carry(history_n, history_mass, events, completed):
    """Score the first new period using the entire closed 2020–25 record."""
    n = np.r_[history_n, events[:-1]]
    mass = np.r_[history_mass, completed]
    if len(history_n) != len(history_mass) or len(completed) != len(events)-1:
        raise ValueError("Mismatched calibration history")
    return model.scales(n, mass)[-len(events):]


def task(work, archive, name):
    old, plain, local = parent.fit_bases(work, name)
    train = parent.rows(parent.make_base(old, plain), old["T_train"], old["T_test"], 3., 103)
    return evaluate(old, plain, local, train, archive)


def evaluate(old, plain, local, train, folder):
    data = extend(old, folder)
    name = data["name"]
    edges = boundaries(data)
    history, state = prior(name)
    if history.end.iloc[-1] != edges[0]:
        raise ValueError("History not contiguous")
    historical_edges = np.r_[history.start, edges[0]]
    np.testing.assert_array_equal(np.diff(np.searchsorted(data["t"], historical_edges)), history.events)
    base = parent.make_base(data, plain)
    test = parent.rows(base, edges[0], edges[-1], 5., 104)
    draws = {key: calibration(base, edges, seed) for key, seed in model.SEEDS.items()}
    predictions, alpha = model.predict(data, base, train, test, draws)
    external = parent.npp.Base(data, m_ref=float(data["par"]["m_ref"]))
    external.mu = external.bg_day_R / area_km2(data["poly_xy"])
    bases = dict(regional=base, adaptive=parent.adaptive.AdaptiveBase(data, local),
                 supplied=external)
    cells = {k: parent.event_logs(v) for k, v in bases.items()}
    expected = {k: v.expected_region(edges) for k, v in bases.items()}
    blocks, _ = parent.score(data, test, edges, {k: v[0] for k, v in cells.items()},
                             expected, {k: predictions[k][:len(test)] for k in parent.ARMS})
    out = blocks[["dataset", "start", "end", "events"]].copy()
    n = out.events.to_numpy()
    is_event, index, w = model.score.indices(test, out)
    for k, rival in bases.items():
        mass = expected[k]
        past = history[k+"_exposure"].to_numpy()
        np.testing.assert_allclose(rival.expected_region(historical_edges), past, rtol=1e-7, atol=1e-7)
        scale = carry(history.events, past, n, mass[:-1])
        raw = np.bincount(index[is_event], weights=cells[k][0], minlength=len(n)) - mass
        out[k] = raw
        out[k+"_online"] = raw + n*np.log(scale) - (scale-1.)*mass
        out[k+"_exposure"], out[k+"_scale"] = mass, scale
    np.testing.assert_allclose(out.adaptive, blocks.adaptive, rtol=0, atol=1.e-8)
    np.testing.assert_allclose(out.regional, blocks.regional, rtol=0, atol=1.e-8)

    offset = len(test)
    g = predictions["v54"]
    se = {}
    for key, q in draws.items():
        acc = np.bincount(q.block.to_numpy(int), weights=q.L.to_numpy()*g[offset:offset+len(q)],
                          minlength=len(n))
        offset += len(q)
        old_mass = np.r_[state[key+"_previous_mass"].to_numpy()[1:], acc[0]]
        scale = carry(history.events, old_mass, n, acc[1:])
        adjusted = g[:len(test)] * scale[index]
        integral = parent.npp.corrected_integrals(expected["regional"], index[~is_event],
                                                  w, adjusted[~is_event])
        rewards = cells["regional"][0] + np.log(adjusted[is_event])
        out[key] = np.bincount(index[is_event], weights=rewards, minlength=len(n)) - integral
        out[key+"_scale"], out[key+"_previous_mass"] = scale, acc
        out[key+"_assessed"] = integral
        se[key] = parent.npp.fixed_count_se(w * (adjusted[~is_event]-1.), int(n.sum()))
    if offset != len(g) or not np.isfinite(out.drop(columns="dataset").to_numpy()).all():
        raise ValueError("Incomplete scores")
    return out, dict(alpha=alpha, mc_se_nats=se, quadrature={k: v[1] for k, v in cells.items()},
                     controls=int((~is_event).sum()), calibration={k: len(v) for k, v in draws.items()})


def summarize(blocks):
    """Rechoose the strongest fixed ETAS per threshold and window."""
    rows = []
    for name, panel in blocks.groupby("dataset", sort=False):
        for label, b in [("Jan-Nov", panel), ("Nov", panel.iloc[-1:])]:
            count = int(b.events.sum())
            totals = b[list(audit.ARMS)].sum()
            best = totals.idxmax()
            for ref in audit.ARMS:
                diff = b.v510.sum() - totals[ref]
                repeat = b["repeat"].sum() - totals[ref]
                rows.append(dict(dataset=name, window=label, events=count, reference=ref,
                                 best_etas=best, total_nats=diff,
                                 gain=np.exp(diff / count) if count else np.nan,
                                 repeat_gain=np.exp(repeat / count) if count else np.nan))
    return pd.DataFrame(rows)


def save(output, inputs, results):
    blocks = pd.concat([item[0] for item in results.values()], ignore_index=True)
    output.mkdir(parents=True, exist_ok=False)
    blocks.to_csv(output / "blocks.csv", index=False)
    summary = summarize(blocks)
    summary.to_csv(output / "summary.csv", index=False)
    strongest = summary.loc[summary.reference == summary.best_etas]
    median = {key: float(np.median(group.gain)) if group.events.min() > 0 else None
              for key, group in strongest.groupby("window")}
    sources = model.transfer.sources()
    for path in ("forecast_external/PROTOCOL.md", "forecast_v510/run.py",
                 "forecast_v510/exposure.py", "forecast_comparison/run.py",
                 "forecast_v54/confirmation.csv", "results/v5.10/benchmark/manifest.json"):
        sources[path] = parent.digest(audit.ROOT / path)
    sources["forecast_external/transfer.py"] = parent.digest(Path(__file__))
    meta = dict(inputs=inputs, revision=REVISION, sha256=DIGEST, history=PRIOR,
                median_gain=median, sources=sources,
                tasks={k: v[1] for k, v in results.items()},
                outputs={f: parent.digest(output / f) for f in ("blocks.csv", "summary.csv")})
    (output / "manifest.json").write_text(json.dumps(meta, sort_keys=True, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    work = os.environ["QUAKE_WORKDIR"]
    if args.output.exists() or len(set(args.tasks)) != len(args.tasks):
        parser.error("Choose a fresh output and unique tasks")
    inputs = model.transfer.inputs(work)
    audit.load_archive(work)
    save(args.output, inputs, {k: task(work, args.archive, k) for k in args.tasks})
