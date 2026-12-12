"""Synthetic checks of the historical boundary, selection and release lineage."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from forecast_v59 import extension


def history(mc=2.):
    return dict(name=f"SCEDC_{int(mc * 10)}", mc=mc, cfg={"delta_m": .1},
                aux=pd.Timestamp("2019-12-31"), T_train=0., T_test=.1, T_end=1.,
                t=np.array([.125]), time=np.array(["2019-12-31T03:00"], "datetime64[us]"),
                la=np.array([34.]), lo=np.array([-118.]), m=np.array([3.]),
                test_idx=np.array([0]), par={"locked": True},
                poly=Polygon([(33., -119.), (35., -119.), (33., -117.)]))


def reports(rows):
    result = pd.DataFrame(rows, columns=["origin", "mag", "lat", "lon"])
    result["origin"] = pd.to_datetime(result.origin, format="mixed", utc=True)
    result["eid"] = result.index.astype(str)
    return result


@pytest.mark.parametrize("mc, selected", [
    (2., [2., 2.4, 2.5, 2.9, 3.]),
    (2.5, [2.5, 2.9, 3.]),
    (3., [3.]),
])
def test_raw_floor_then_round_before_cutoff(monkeypatch, mc, selected):
    marks = [1.95, 1.99, 2., 2.44, 2.45, 2.94, 2.95]
    data = reports([("2020-01-01", m, 33.2, -118.) for m in marks])
    monkeypatch.setattr(extension, "_annual", lambda folder: data)
    out = extension.extend(history(mc), ".")
    np.testing.assert_allclose(out["m"][out["test_idx"]], selected)


def test_utc_boundaries_polygon_ties_and_preserved_history(monkeypatch):
    data = reports([
        ("2025-12-31T23:59:59.990Z", 2., 33.1, -118.),
        ("2019-12-31T23:59:59.990Z", 3., 33.1, -118.),
        ("2026-01-01", 3., 33.1, -118.),
        ("2021-01-01", 3., 34.9, -117.1),  # in bounding box, outside triangle
        ("2020-01-01T00:00:00.0001Z", 3., 34., -118.),  # on diagonal
        ("2020-01-01", 2.5, 33.5, -118.),
        ("2019-12-31T16:00:00-08:00", 2.5, 33., -117.),
        ("2020-01-01", 2.5, 33., -119.),
    ])
    monkeypatch.setattr(extension, "_annual", lambda folder: data)
    original = history()
    out = extension.extend(original, ".")
    assert original["T_test"] == .1 and original["T_end"] == 1.
    np.testing.assert_array_equal(original["test_idx"], [0])
    assert out["T_test"] == 1. and out["T_end"] == 2193.
    assert out["par"] == original["par"] and out["cfg"] == original["cfg"]
    np.testing.assert_array_equal(out["test_idx"], np.arange(1, 6))
    for key in ("t", "time", "m", "la", "lo"):
        np.testing.assert_array_equal(out[key][:1], original[key])
        assert not np.shares_memory(out[key], original[key])
    np.testing.assert_array_equal(out["t"][1:5], [1.]*4)
    np.testing.assert_array_equal(out["la"][1:], [33., 33., 33.5, 34., 33.1])
    np.testing.assert_array_equal(out["lo"][1:], [-119., -117., -118., -118., -118.])
    assert out["time"][-1] == np.datetime64("2025-12-31T23:59:59.990")
    assert out["t"][-1] == pytest.approx(2193 - .01/86400, abs=1e-12)


def test_only_verified_annual_revisions(monkeypatch):
    archive = extension.archive
    manifest = archive._manifest("releases.csv")
    annual = {int(r["issue"][:4]): r for r in manifest}
    calls = []

    def catalog(folder, year, commit, digest):
        assert folder == Path(".")
        assert commit == annual[year]["revision"]
        assert digest == annual[year]["revision_sha256"]
        calls.append(year)
        return reports([(f"{year}-01-01", 3., 33.5, -118.)]).assign(eid=str(year))

    monkeypatch.setattr(archive, "_catalog", catalog)
    out = extension.extend(history(), ".")
    assert calls == list(range(2020, 2026))
    assert len(out["test_idx"]) == 6
    monkeypatch.setattr(archive, "_catalog", lambda *args: reports([("2020-01-01", 3., 33., -118.)]))
    with pytest.raises(ValueError, match="Repeated"):
        extension.extend(history(), ".")


def test_reject_other_regions_or_overlaps_before_loading():
    with pytest.raises(ValueError, match="SCEDC"):
        extension.extend(dict(history(), name="ComCat_25"), ".")
    with pytest.raises(ValueError, match="2020"):
        extension.extend(dict(history(), T_end=2.), ".")
    with pytest.raises(ValueError, match="overlapping"):
        extension.extend(dict(history(), t=np.array([1.])), ".")
