"""Offline tests for dates, historical exposure carryover, and the aggregate ledger."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from forecast_external import transfer as t


def test_time_bounds_ties_and_filtering(monkeypatch):
    old = dict(aux="2025-12-31", T_end=1., t=np.array([.5]),
               time=np.array(["2025-12-31T12:00"], "datetime64[ms]"), la=np.array([34.]),
               lo=np.array([-118.]), m=np.array([3.]), mc=2.5, cfg={"delta_m": .1},
               poly=box(33., -119., 35., -117.))
    monkeypatch.setattr(t.extension, "extend", lambda *_: old)
    monkeypatch.setattr(t.extension, "_annual", lambda *_: pd.DataFrame({"eid": ["old"]}))
    rows = [
        ("2025-12-31T23:59:59.990Z", 3., 34.),
        ("2026-01-01", 3., 34.),
        ("2025-12-31T16:00:00-08:00", 2.45, 33.),
        ("2026-01-02", 2.44, 34.),
        ("2026-01-03", 3., 35.001),
        ("2026-10-31T23:59:59.990Z", 3., 34.),
        ("2026-11-01", 3., 34.),
        ("2026-11-30T23:59:59.990Z", 3., 34.),
        ("2026-12-01", 3., 34.),
    ]
    frame = pd.DataFrame(rows, columns=["origin", "mag", "lat"])
    frame["origin"] = pd.to_datetime(frame.origin, format="mixed", utc=True)
    frame["lon"], frame["eid"] = -118., frame.index.astype(str)

    def load(folder, year, revision, digest):
        assert (year, revision, digest) == (2026, t.REVISION, t.DIGEST)
        return frame
    monkeypatch.setattr(t.archive, "_catalog", load)
    d = t.extend({}, ".")
    edges = t.boundaries(d)
    np.testing.assert_array_equal(np.diff(edges), [30]*10+[4, 30])
    np.testing.assert_array_equal(edges[[0, 10, 11, 12]], [1., 301., 305., 335.])
    np.testing.assert_array_equal(d["test_idx"], np.arange(1, 6))
    np.testing.assert_allclose(d["m"][:3], [3., 2.5, 3.])
    idx = np.searchsorted(edges, d["t"][d["test_idx"]], side="right") - 1
    np.testing.assert_array_equal(idx, [0, 0, 10, 11, 11])
    np.testing.assert_array_equal(old["t"], [.5])
    frame.loc[0, "eid"] = "old"
    with pytest.raises(ValueError, match="Repeated"):
        t.extend({}, ".")


def test_carry_excludes_current_counts_and_exposure():
    s = t.carry([1, 3], [4., 8.], [0, 6, 42], [7., 3.])
    np.testing.assert_allclose(s, [204/212, 204/219, 210/222])
    np.testing.assert_array_equal(s, t.carry([1, 3], [4., 8.], [0, 6, 900], [7., 3.]))
    with pytest.raises(ValueError, match="Mismatched"):
        t.carry([1], [1.], [3, 4], [5., 6.])


def test_published_transfer():
    folder = Path(__file__).resolve().parents[1] / "results/forecast_external/transfer"
    meta = json.loads((folder/"manifest.json").read_text())
    assert meta["history"] == t.PRIOR and meta["sha256"] == t.DIGEST
    assert meta["revision"] == t.REVISION
    assert set(meta["outputs"]) == {"blocks.csv", "summary.csv"}
    for path, digest in meta["outputs"].items():
        assert t.parent.digest(folder/path) == digest
    for path, digest in meta["sources"].items():
        p = Path(t.__file__) if path == "forecast_external/transfer.py" else t.audit.ROOT/path
        assert t.parent.digest(p) == digest
    b = pd.read_csv(folder/"blocks.csv", float_precision="round_trip")
    assert set(b.dataset) == set(t.TASKS)
    edges = 16436. + np.r_[np.arange(0., 301., 30.), 304., 334.]
    offsets = json.loads((t.audit.DATA / "manifest.json").read_text())["tasks"]
    for name, panel in b.groupby("dataset"):
        old, state = t.prior(name)
        assert meta["tasks"][name]["alpha"] == offsets[name]["alpha"]
        np.testing.assert_array_equal(panel.start, edges[:-1])
        np.testing.assert_array_equal(panel.end, edges[1:])
        assert np.isfinite(panel.drop(columns="dataset").to_numpy()).all()
        n = panel.events.to_numpy()
        assert (n >= 0).all() and (n == n.astype(int)).all()
        counts = 200 + old.events.sum() + np.r_[0, n[:-1]].cumsum()
        for key in t.audit.BASES:
            mass = panel[key+"_exposure"].to_numpy()
            s = np.clip(counts/(200+old[key+"_exposure"].sum()+np.r_[0., mass[:-1]].cumsum()), .6, 1.5)
            np.testing.assert_allclose(panel[key+"_scale"], s, atol=1e-12)
            expected = n*np.log(s) - (s-1.)*mass
            np.testing.assert_allclose(panel[key+"_online"]-panel[key], expected, atol=1e-9)
        rewards = []
        for key in t.model.SEEDS:
            prior = key+"_previous_mass"
            exposure = 200 + state[prior].sum() + panel[prior].to_numpy().cumsum()
            s = np.clip(counts/exposure, .6, 1.5)
            np.testing.assert_allclose(panel[key+"_scale"], s, atol=1e-12)
            rewards.append(panel[key]+panel[key+"_assessed"]-n*np.log(s))
        np.testing.assert_allclose(*rewards, rtol=0, atol=1e-8)
    summary = pd.read_csv(folder/"summary.csv")
    pd.testing.assert_frame_equal(summary, t.summarize(b), rtol=1e-11, atol=1e-12)
    for name, rows in summary.loc[summary.best_etas == summary.reference].groupby("window"):
        assert len(rows) == 3
        assert np.median(rows.gain) == pytest.approx(meta["median_gain"][name])
