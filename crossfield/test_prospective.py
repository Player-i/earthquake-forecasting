"""Offline calendar and receipt checks with synthetic first releases."""
from hashlib import sha256
import json
from math import sqrt

import pandas as pd
import pytest

from chron.test_future import batch
from m4binary.test_external import cohort, DAY, START
from . import prospective as p
from .portable import predict


@pytest.fixture
def plan(batch, monkeypatch):
    monkeypatch.setattr(p.ext.reservations, "inventory", lambda: pd.DataFrame({"aliases": []}))
    monkeypatch.setattr(p, "expected_checkpoints", lambda: {
        f"model_{t}_30.pkl": sha256(b"mock").hexdigest() for t in (3, 4)})
    monkeypatch.setattr(p.ext, "now_ms", lambda: START - 2*DAY)
    (batch/"frozen").mkdir()
    digest = p.begin(START - DAY, START + 20*DAY, batch/"plan")
    raw = (batch/"plan").read_bytes()
    assert digest == sha256(raw).hexdigest()
    assert json.loads(raw)["target_ratio"] == 1.30
    return digest


def issue(d, digest, i):
    for name in ("issues", "releases"):
        pd.read_csv(d/name).iloc[[i]].to_csv(d/("one_"+name), index=False)
    return p.issue(d/"plan", digest, d, d/"one_issues", d/"one_releases", d/"frozen")


def test_changed_target(batch, plan, monkeypatch):
    path = batch/"plan"
    spec = json.loads(path.read_bytes())
    spec["target_ratio"] = 1.01
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(p.ext, "now_ms", lambda: START - 1000)
    with pytest.raises(ValueError):
        issue(batch, sha256(path.read_bytes()).hexdigest(), 0)
    assert not list((batch/"frozen").iterdir())


@pytest.fixture
def issued(batch, plan, monkeypatch):
    d = batch
    issues = pd.read_csv(d/"issues")
    issues.loc[1, "mag"] = 6.0  # Distinguish the two active forecasts.
    issues.to_csv(d/"issues", index=False)
    x = issues.merge(pd.read_csv(d/"releases"), on=["id", "update", "index_time", "t0"])
    receipts = []
    for row in x[x.n3 >= 1].itertuples():
        monkeypatch.setattr(p.ext, "now_ms", lambda t=row.t0: t - 1000)
        digest = issue(d, plan, row.Index)
        raw = (d/"frozen"/f"{row.id}.json").read_bytes()
        assert sha256(raw).hexdigest() == digest
        doc = json.loads(raw)
        assert doc["frozen_ms"] == row.t0 - 1000
        frozen, = doc["issues"]
        assert frozen["SCEDC30"] == pytest.approx(.1)
        expected = predict(learned=frozen["SCEDC30"], n3=row.n3, n4=row.n4, mag=row.mag,
                           age=row.age, start=row.start)
        assert doc["crossfield"] == pytest.approx(expected, abs=1e-12)
        receipts.append(dict(id=row.id, sha256=digest, attested_ms=row.t0 - 500))
    pd.DataFrame(receipts).to_csv(d/"receipts", index=False)
    monkeypatch.setattr(p.ext, "now_ms", lambda: START + 60*DAY)
    controls = x[p.ext.KEY + ["forecast_sha256"]].assign(
        kind="issued", label="1 Week", p3=.7, p4=[.2, .3, .4])
    labels = x[p.ext.KEY].assign(y4=[1, 0, 1], comcat_sha256="f"*64, complete=1, verified=1,
                                 aliases_excluded=1, cutoff=3.95, extract_ms=x.t1 + 28*DAY)
    controls.iloc[::-1].to_csv(d/"controls", index=False)
    labels.to_csv(d/"labels", index=False)
    return (d/"plan", plan, d, d/"issues", d/"releases", d/"frozen",
            d/"receipts", d/"controls", d/"labels", d/"report")


def test_roundtrip(batch, issued):
    report = p.close(*issued)
    assert json.loads((batch/"report").read_bytes()) == json.loads(json.dumps(report))
    assert report["calendar_sha256"] == sha256((batch/"plan").read_bytes()).hexdigest()
    assert report["receipts_sha256"] == sha256((batch/"receipts").read_bytes()).hexdigest()
    assert report["target_ratio"] == 1.30
    assert report["n_registered"] == 3 and report["hits"] == 1
    assert report["n_active"] == report["active_frozen_before_start"] == 2
    hit, miss = [json.loads(f.read_bytes())["crossfield"]
                 for f in sorted((batch/"frozen").glob("*.json"))]
    assert report["crossfield"]["gain"] == pytest.approx(sqrt(hit*(1-miss)/(.2*.7)))


@pytest.mark.parametrize("failure", ["prediction", "late_receipt", "release"])
def test_reject_tampering(batch, issued, failure):
    receipts = pd.read_csv(batch/"receipts")
    if failure == "prediction":
        path = batch/"frozen"/"syn0.json"
        doc = json.loads(path.read_bytes())
        doc["crossfield"] = .99
        path.write_text(json.dumps(doc))
        receipts.loc[0, "sha256"] = sha256(path.read_bytes()).hexdigest()
    elif failure == "late_receipt":
        receipts.loc[0, "attested_ms"] = START
    else:
        releases = pd.read_csv(batch/"releases")
        releases.loc[0, "aliases"] += " newname"
        releases.to_csv(batch/"releases", index=False)
    receipts.to_csv(batch/"receipts", index=False)
    with pytest.raises(ValueError):
        p.close(*issued)
    assert not (batch/"report").exists()
