"""Regression checks for matched exposure and calendar resampling."""
import json

import numpy as np
import pandas as pd
import pytest

from . import run


def test_quiet_period_lowers_next_rate_and_cannot_see_future():
    n = np.array([0, 7, 4])
    mass = np.array([20., 15., 200.])
    s, ll = run.adjusted(n, mass, -mass)
    np.testing.assert_allclose(s, [1., 200/220, 207/235])
    np.testing.assert_allclose(ll, n*np.log(s) - s*mass)
    change, _ = run.adjusted([0, 7, 400], [20., 15., 300.], -mass)
    np.testing.assert_array_equal(change, s)
    with pytest.raises(ValueError):
        run.adjusted(n, [20., 0., 20.], -mass)


def test_best_whole_rival_and_aligned_windows():
    base = pd.DataFrame(dict(dataset=["A", "A"], start=[0, 30], end=[30, 60],
                             events=[2, 2], v510=[1., 1.]))
    for key in run.ARMS:
        base[key] = [-2., -2.]
    base["adaptive"] = [3., -3.]
    base["regional"] = [-3., 3.]
    b = pd.concat([base, base.assign(dataset="B")], ignore_index=True)
    r = run.joint(b, ["A", "B"], 1)
    np.testing.assert_allclose(r["gain"], np.exp(.5))
    b.loc[3, "end"] += 1
    with pytest.raises(ValueError, match="Unaligned"):
        run.joint(b, ["A", "B"], 1)


def test_published_comparison():
    root = run.DATA.parent / "comparison"
    meta = json.loads((root / "manifest.json").read_text())
    for folder, key in [(root, "outputs"), (run.ROOT, "sources")]:
        for path, digest in meta[key].items():
            assert run.parent.digest(folder / path) == digest
    b = pd.read_csv(root / "blocks.csv", float_precision="round_trip")
    old = pd.read_csv(run.DATA / "blocks.csv", float_precision="round_trip")
    shared = ["dataset", "start", "end", "events", "v510", "repeat"]
    pd.testing.assert_frame_equal(b[shared], old[shared])
    np.testing.assert_allclose(b.adaptive, old.adaptive, rtol=0, atol=1e-7)
    for _, rows in b.groupby("dataset"):
        for key in run.BASES:
            s, ll = run.adjusted(rows.events, rows[key+"_exposure"], rows[key])
            np.testing.assert_allclose(rows[key+"_scale"], s)
            np.testing.assert_allclose(rows[key+"_online"], ll)
    summary, joint = run.report(b, run.model.transfer.TASKS)
    for key, table in [("summary", summary), ("joint", joint)]:
        pd.testing.assert_frame_equal(pd.read_csv(root / (key+".csv")), table,
                                      rtol=1e-11, atol=1e-12)
