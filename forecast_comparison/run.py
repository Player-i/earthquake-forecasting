"""Evaluate three ETAS specifications, each with and without online scaling."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v52.queries import area_km2
from forecast_v510 import run as model, verify

parent = model.parent
ROOT = model.panel.ROOT
DATA = ROOT / "results/v5.10/benchmark"
BASES = ("adaptive", "regional", "supplied")
ARMS = tuple(k + suffix for k in BASES for suffix in ("", "_online"))


def load_archive(work):
    model.transfer.inputs(work)
    return verify.check(ROOT / "results")["blocks"]


def adjusted(n, mass, original):
    """Emit the scale before observing each block, then score that block."""
    n, mass, original = map(np.asarray, (n, mass, original))
    if (n.ndim != 1 or n.size < 2 or n.shape != mass.shape or n.shape != original.shape
            or not np.isfinite([n, mass, original]).all() or (mass <= 0).any()
            or (n < 0).any() or (n != np.floor(n)).any()):
        raise ValueError("Invalid block data")
    s = model.scales(n[:-1], mass[:-1])
    return s, original + n*np.log(s) - (s-1)*mass


def evaluate(data, plain, local, published, cached=None):
    """Cached cell integrals may be reused only from the matched V5.9 run."""
    name = data["name"]
    b = published[published.dataset == name].reset_index(drop=True).copy()
    edges = np.r_[np.arange(data["T_test"], data["T_end"], 30.), data["T_end"]]
    np.testing.assert_array_equal(edges[:-1], b.start)
    np.testing.assert_array_equal(edges[1:], b.end)
    t = data["t"][data["test_idx"]]
    if not ((edges[0] <= t) & (t < edges[-1])).all():
        raise ValueError("Out of window")
    ids = np.searchsorted(edges, t, side="right") - 1
    n = b.events.to_numpy()
    np.testing.assert_array_equal(np.bincount(ids, minlength=len(n)), n)
    external = parent.npp.Base(data, m_ref=float(data["par"]["m_ref"]))
    external.mu = external.bg_day_R / area_km2(data["poly_xy"])
    bases = dict(adaptive=parent.adaptive.AdaptiveBase(data, local),
                 regional=parent.make_base(data, plain), supplied=external)
    out = b[["dataset", "start", "end", "events", "v510", "repeat"]].copy()
    checks = {}
    for key, base in bases.items():
        logs, meta = (cached[key] if cached is not None and key in cached
                      else parent.event_logs(base))
        if logs.shape != t.shape or not np.isfinite(logs).all():
            raise ValueError("Missing cell intensity")
        mass = base.expected_region(edges)
        reward = np.bincount(ids, weights=logs, minlength=len(n))
        original = reward - mass
        if key == "adaptive":
            np.testing.assert_allclose(original, b.adaptive, rtol=0, atol=1e-7)
        s, online = adjusted(n, mass, original)
        direct = np.bincount(ids, weights=logs+np.log(s[ids]), minlength=len(n)) - s*mass
        np.testing.assert_allclose(online, direct, rtol=0, atol=1e-7)
        out[key], out[key+"_online"] = original, online
        out[key+"_exposure"], out[key+"_scale"] = mass, s
        checks[key] = dict(m_ref=float(base.m_ref), **meta)
    return out, checks


def task(work, archive, published, name):
    old, plain, local = parent.fit_bases(work, name)
    return evaluate(model.transfer.extension.extend(old, archive), plain, local, published)


def joint(blocks, tasks, width, draws=2000):
    """Resample identical calendar groups, select one rival per task per draw."""
    fields = ["events", "v510", *ARMS]
    panels = [blocks[blocks.dataset == k].reset_index(drop=True) for k in tasks]
    if not panels or not all(p[["start", "end"]].equals(panels[0][["start", "end"]])
                             for p in panels):
        raise ValueError("Unaligned test windows")
    stack = np.stack([p[fields].to_numpy(float) for p in panels], axis=1)
    if not np.isfinite(stack).all() or (stack[:, :, 0].sum(0) <= 0).any():
        raise ValueError("Invalid score or empty task")
    groups = np.add.reduceat(stack, np.arange(0, len(stack), width), axis=0)

    def median_gain(totals):
        if (totals[..., 0] <= 0).any():
            raise ValueError("Empty resampled task")
        nats = (totals[..., 1] - totals[..., 2:].max(axis=-1))/totals[..., 0]
        return np.exp(np.median(nats, axis=-1))

    idx = np.random.default_rng(1).integers(0, len(groups), (draws, len(groups)))
    low, high = np.percentile(median_gain(groups[idx].sum(axis=1)), [2.5, 97.5])
    return dict(block_days=width*30, gain=median_gain(groups.sum(0)), low=low, high=high)


def report(blocks, tasks):
    archive = pd.read_csv(DATA / "summary.csv")
    tables = []
    for name in tasks:
        b = blocks[blocks.dataset == name]
        row = archive[(archive.dataset == name) & (archive.model == "v510")
                      & (archive.reference == "adaptive")].iloc[0]
        errors = {("v510", k): row.mc_se_nats for k in ARMS}
        # No independent estimate of the second stream's evaluation error
        # is stored in the V5.10 summary. Leave it explicitly unreported.
        errors["repeat", "adaptive_online"] = 0.
        errors["adaptive_online", "adaptive"] = 0.
        t = parent.summarize(b, errors)
        t.loc[t.model == "repeat", "mc_se_nats"] = np.nan
        t["best_etas"] = b[list(ARMS)].sum().idxmax()
        np.testing.assert_allclose(t[t.reference.eq("adaptive") & t.model.eq("v510")].gain,
                                   row.gain, rtol=0, atol=1e-8)
        tables.append(t)
    return pd.concat(tables, ignore_index=True), pd.DataFrame([joint(blocks, tasks, w) for w in (1, 6)])


def save(folder, results):
    blocks = pd.concat([v[0] for v in results.values()], ignore_index=True)
    summary, pooled = report(blocks, list(results))
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(quadrature={k: v[1] for k, v in results.items()}, outputs={}, sources={})
    for key, table in (("blocks", blocks), ("summary", summary), ("joint", pooled)):
        path = folder / (key + ".csv")
        table.to_csv(path, index=False)
        record["outputs"][path.name] = parent.digest(path)
    for file in ("forecast_comparison/PROTOCOL.md", "forecast_comparison/run.py",
                 "results/v5.10/benchmark/manifest.json"):
        record["sources"][file] = parent.digest(ROOT / file)
    (folder / "manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2,
                                                    allow_nan=False) + "\n")
    print(summary[summary.model == "v510"].pivot(index="dataset", columns="reference",
                                                 values="gain").to_string())
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an empty output path")
    workdir = os.environ["QUAKE_WORKDIR"]
    published = load_archive(workdir)
    save(args.output, {k: task(workdir, args.archive, published) for k in model.transfer.TASKS})
