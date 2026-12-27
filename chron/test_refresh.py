"""Both recipes on the original synthetic autumn fixtures. No live data."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from chron import refresh
from m4binary.test_refresh import Clock, archive as archive, panel as panel, save


@pytest.fixture
def bound(archive, panel, tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, "datetime", Clock)
    monkeypatch.setattr(refresh, "ISSUES", panel["autumn_manifest"].vid.iloc[:2].tolist())
    monkeypatch.setattr(refresh, "FORECAST", tmp_path / "autumn.json")
    monkeypatch.setattr(refresh.lock, "verify", lambda: {"weights": [.5]})
    monkeypatch.setattr(refresh.freeze, "frame", lambda name: panel[name + "_issues"].iloc[::-1])

    def predict(x, p, weights):
        assert x.id.tolist() == ["test0", "test1"] and weights == [.5]
        np.testing.assert_array_equal(p, [[.6, .2], [.6, .2]])
        return np.array([[.7, .4], [.7, .4]])

    monkeypatch.setattr(refresh.search, "predict", predict)
    digest = sha256(refresh.predictions()).hexdigest()
    monkeypatch.setattr(refresh, "FORECAST_SHA256", digest)
    refresh.bind()
    assert archive[2] == []
    return archive


def test_frozen_only(bound, tmp_path, monkeypatch):
    refresh.bind()
    artifact = refresh.FORECAST
    original = artifact.read_bytes()
    assert sha256(original).hexdigest() == refresh.FORECAST_SHA256
    monkeypatch.setattr(refresh.search, "predict", lambda *args: pytest.fail("recomputed forecasts"))
    out = tmp_path / "verified"
    refresh.refresh(tmp_path, out, tmp_path)
    assert bound[2] == [refresh.original.VERSIONS, refresh.original.ISSUED]
    assert {p.name for p in out.iterdir()} == {
        "scores.csv", "manifest.json", "test0.targets", "test1.targets"}
    result = pd.read_csv(out / "scores.csv")
    assert result.model.tolist() == ["round29_selected"]*3 + ["round25_binary"]*3
    assert result.target.tolist() == ["joint", "M3", "M4"]*2
    assert result.n.eq(2).all() and result.hits3.eq(2).all() and result.hits4.eq(1).all()
    np.testing.assert_allclose(result.gain, [np.sqrt(2), 1.2, np.sqrt(2*.8/.9),
                                             np.sqrt(3), 1.4, np.sqrt(4*.6/.9)])
    record = json.loads((out / "manifest.json").read_bytes())
    assert record["mode"] == "offline" and record["lock_sha256"] == refresh.LOCKS
    assert record["forecasts_sha256"] == refresh.FORECAST_SHA256
    assert record["scores_sha256"] == sha256((out / "scores.csv").read_bytes()).hexdigest()
    assert [r["vid"] for r in record["responses"]] == refresh.ISSUES
    for r in record["responses"]:
        raw = (out / r["file"]).read_bytes()
        assert raw == (tmp_path / r["file"]).read_bytes()
        assert r["query"] == json.loads(raw)["metadata"]["url"]
        assert sha256(raw).hexdigest() == r["sha256"]
    with pytest.raises(FileExistsError):
        refresh.refresh(tmp_path, out, tmp_path)
    assert artifact.read_bytes() == original


@pytest.mark.parametrize("key", ["m4", "m4binary", "forecast", "issues"])
def test_reject_changed_freeze(bound, tmp_path, monkeypatch, key):
    if key in refresh.LOCKS:
        monkeypatch.setitem(refresh.LOCKS, key, "0"*64)
    elif key == "issues":
        monkeypatch.setattr(refresh, "ISSUES", refresh.ISSUES[::-1])
    else:
        refresh.FORECAST.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Refuse to replace"):
            refresh.bind()
        assert refresh.FORECAST.read_bytes() == b"changed"
    out = tmp_path / "unexpected"
    with pytest.raises(ValueError):
        refresh.refresh(tmp_path, out, tmp_path)
    assert not bound[2] and not out.exists()


@pytest.mark.parametrize("bad", ["missing", "original", "immature", "future", "http", "query",
                                 "count", "duplicate", "region", "control"])
def test_no_partial_result(bound, tmp_path, bad):
    versions, weeks, opened = bound
    target = tmp_path / "test1.targets"
    raw = json.loads(target.read_bytes())
    meta = raw["metadata"]
    if bad == "missing":
        target.rename(tmp_path / "absent")
    elif bad == "original":
        meta["generated"] -= 100
    elif bad == "immature":
        meta["generated"] -= 101
    elif bad == "future":
        meta["generated"] += 52*refresh.panel.WEEK
    elif bad == "http":
        meta["url"] = meta["url"].replace("https:", "http:")
    elif bad == "query":
        meta["url"] += "&limit=10"
    elif bad == "count":
        meta["count"] -= 1
    elif bad == "duplicate":
        raw["features"][1]["id"] = raw["features"][0]["id"]
    elif bad == "region":
        versions.loc[1, "reg_radius"] += 1
    else:
        weeks.loc[2, "prob"] = .9
    if target.exists():
        save(target, raw)
    out = tmp_path / "unexpected"
    with pytest.raises((ValueError, FileNotFoundError)):
        refresh.refresh(tmp_path, out, tmp_path)
    assert not out.exists()
    if bad != "control":
        assert refresh.original.ISSUED not in opened


@pytest.mark.parametrize("fail", [True, False])
def test_simulated_fetch(bound, tmp_path, monkeypatch, fail):
    calls = []

    def download(query):
        raw = (tmp_path / f"test{len(calls)}.targets").read_bytes()
        assert query == json.loads(raw)["metadata"]["url"]
        calls.append(query)
        if fail and len(calls) == 2:
            raise TimeoutError("missing second response")
        return raw

    monkeypatch.setattr(refresh.original, "download", download)
    out = tmp_path / "retrieved"
    if fail:
        with pytest.raises(TimeoutError):
            refresh.refresh(tmp_path, out)
        assert refresh.original.ISSUED not in bound[2] and not out.exists()
    else:
        refresh.refresh(tmp_path, out)
        assert json.loads((out / "manifest.json").read_bytes())["mode"] == "online"
    assert len(set(calls)) == 2
