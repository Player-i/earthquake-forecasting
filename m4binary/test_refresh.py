"""Synthetic, offline tests for the two-case ComCat re-verification."""
from datetime import datetime, timezone
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from m4binary import refresh
from results.m4.test_check_autumn import panel as panel, save


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 31, tzinfo=timezone.utc)


@pytest.fixture
def archive(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, "datetime", Clock)
    x = panel["autumn_issues"]
    for name in ("reg_lat", "reg_lon", "radius"):
        x[name] = x[name].astype(float)
    versions, weeks = [], []
    for i, r in enumerate(refresh.replay.active_issues().itertuples()):
        path = tmp_path / f"{r.id}.targets"
        payload = json.loads(path.read_bytes())
        payload["metadata"]["generated"] += 100
        save(path, payload)
        identity = dict(vid=r.vid, event=r.id, update_time=r.update)
        aliases = json.dumps([r.id, f"alias{i}"])
        versions.append(dict(**identity, code=r.code, source="us", ms_id=r.id,
                             ms_ids=aliases, all_ids=aliases, ms_time=r.ms_time,
                             creation_time=r.creation_time, cat_end=r.cat_end,
                             reg_lat=r.reg_lat, reg_lon=r.reg_lon, reg_radius=r.radius,
                             min_depth=r.min_depth, max_depth=r.max_depth))
        for m, p in [(4, .1), (3, .5)]:
            weeks.append(dict(**identity, t0=r.t0, t1=r.t1, label="1 Week", kind="issued",
                              above_main=False, mag=m, prob=p))
    tables = {refresh.VERSIONS: pd.DataFrame(versions), refresh.ISSUED: pd.DataFrame(weeks)}
    opened = []

    def read(data, name, fields):
        assert data == tmp_path
        opened.append(name)
        # No archive observations, hit, count or completeness columns.
        return tables[name][fields]

    monkeypatch.setattr(refresh.panel, "table", read)
    monkeypatch.setattr(refresh, "download", lambda _: pytest.fail("unexpected network"))
    return tables[refresh.VERSIONS], tables[refresh.ISSUED], opened


def test_offline_pair(archive, tmp_path):
    out = tmp_path / "recheck"
    refresh.refresh(tmp_path, out, tmp_path)
    result = pd.read_csv(out / "scores.csv")
    assert result.target.tolist() == ["joint", "M3", "M4"]
    assert (result.n == 2).all() and (result.hits3 == 2).all() and (result.hits4 == 1).all()
    np.testing.assert_allclose(result.gain, [np.sqrt(2), 1.2, np.sqrt(2*.8/.9)])
    assert set(p.name for p in out.iterdir()) == {
        "manifest.json", "scores.csv", "test0.targets", "test1.targets"}
    record = json.loads((out / "manifest.json").read_bytes())
    assert record["mode"] == "offline" and record["lock_sha256"] == refresh.LOCK
    assert record["scores_sha256"] == sha256((out / "scores.csv").read_bytes()).hexdigest()
    assert len(record["responses"]) == 2
    assert result.first_generated_utc.eq(record["responses"][0]["generated_utc"]).all()
    assert result.last_generated_utc.eq(record["responses"][1]["generated_utc"]).all()
    for item in record["responses"]:
        raw = (out / item["file"]).read_bytes()
        assert raw == (tmp_path / item["file"]).read_bytes()
        assert item["sha256"] == sha256(raw).hexdigest()
        assert item["query"] == json.loads(raw)["metadata"]["url"]
    with pytest.raises(FileExistsError):
        refresh.refresh(tmp_path, out, tmp_path)


def test_lock_is_pinned(archive, tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, "LOCK", "0"*64)
    out = tmp_path / "unexpected"
    with pytest.raises(ValueError, match="round-29 lock"):
        refresh.refresh(tmp_path, out, tmp_path)
    assert not archive[2] and not out.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_simulated_fetch(archive, tmp_path, monkeypatch, fail):
    out = tmp_path / "fresh"
    calls = []

    def download(query):
        raw = (tmp_path / f"test{len(calls)}.targets").read_bytes()
        assert query == json.loads(raw)["metadata"]["url"]
        calls.append(query)
        if fail and len(calls) == 2:
            raise TimeoutError("FDSN unavailable")
        return raw

    monkeypatch.setattr(refresh, "download", download)
    if fail:
        with pytest.raises(TimeoutError):
            refresh.refresh(tmp_path, out)
        assert not out.exists() and refresh.ISSUED not in archive[2]
    else:
        refresh.refresh(tmp_path, out)
        assert json.loads((out / "manifest.json").read_bytes())["mode"] == "online"
    assert len(set(calls)) == 2


@pytest.mark.parametrize("bad", ["missing", "original", "immature", "future", "count", "query",
                                 "duplicate", "http", "region", "identity", "aliases", "missing_m4",
                                 "duplicate_m4", "window", "event", "non_nested"])
def test_reject_incomplete_pair(archive, tmp_path, bad):
    v, w, opened = archive
    path = tmp_path / "test1.targets"
    payload = json.loads(path.read_bytes())
    meta = payload["metadata"]
    if bad == "missing":
        path.rename(tmp_path / "absent")
    elif bad == "original":
        meta["generated"] -= 100
    elif bad == "immature":
        meta["generated"] -= 101
    elif bad == "future":
        meta["generated"] += 52*refresh.panel.WEEK
    elif bad == "count":
        meta["count"] += 1
    elif bad == "query":
        meta["url"] += "&limit=10"
    elif bad == "duplicate":
        payload["features"][2]["id"] = payload["features"][1]["id"]
    elif bad == "http":
        meta["url"] = meta["url"].replace("https:", "http:")
    elif bad == "region":
        v.loc[1, "reg_radius"] += 1
    elif bad == "identity":
        v.loc[1, "code"] = "other"
    elif bad == "aliases":
        v.loc[1, "all_ids"] = '["test1", "alias0"]'
    elif bad == "missing_m4":
        w.loc[2, "kind"] = "other"
    elif bad == "duplicate_m4":
        w.loc[4] = w.loc[2]
    elif bad == "window":
        w.loc[2, "t1"] -= 1
    elif bad == "event":
        w.loc[2, "event"] = "other"
    elif bad == "non_nested":
        w.loc[2, "prob"] = .9
    if path.exists():
        save(path, payload)
    out = tmp_path / "failed"
    with pytest.raises((ValueError, FileNotFoundError)):
        refresh.refresh(tmp_path, out, tmp_path)
    assert not out.exists()
    if bad in {"missing", "original", "immature", "future", "count", "query", "duplicate", "http"}:
        assert refresh.ISSUED not in opened
