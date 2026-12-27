"""Offline prospective calendar, synthetic releases and independent receipt times."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from m4binary.test_external import cohort, DAY, START
from . import prospective as p
from .test_future import batch

BEGIN, END = START - DAY, START + 20*DAY


def clock(monkeypatch, now):
    monkeypatch.setattr(p.ext, "now_ms", lambda: now)


@pytest.fixture
def plan(batch, monkeypatch):
    monkeypatch.setattr(p.ext.reservations, "inventory", lambda: pd.DataFrame({"aliases": []}))
    clock(monkeypatch, START - 2*DAY)
    (batch/"frozen").mkdir()
    digest = p.begin(BEGIN, END, batch/"plan")
    assert digest == sha256((batch/"plan").read_bytes()).hexdigest()
    return digest


def issue(d, digest, i):
    for name in ("issues", "releases"):
        pd.read_csv(d/name).iloc[[i]].to_csv(d/("one_"+name), index=False)
    return p.issue(d/"plan", digest, d, d/"one_issues", d/"one_releases", d/"frozen")


def test_late_plan(batch, monkeypatch):
    clock(monkeypatch, BEGIN)
    with pytest.raises(ValueError):
        p.begin(BEGIN, END, batch/"plan")
    assert not (batch/"plan").exists()


@pytest.mark.parametrize("now", [START-300_001, START, START+1])
def test_issue_window(batch, plan, monkeypatch, now):
    clock(monkeypatch, now)
    with pytest.raises(ValueError):
        issue(batch, plan, 0)
    assert not list((batch/"frozen").iterdir())


@pytest.fixture
def issued(batch, plan, monkeypatch):
    d = batch
    x = pd.read_csv(d/"issues").merge(pd.read_csv(d/"releases"),
                                      on=["id", "update", "index_time", "t0"])
    receipts = []
    for i, row in x[x.n3 >= 1].iterrows():
        clock(monkeypatch, row.t0 - 1000)
        digest = issue(d, plan, i)
        assert digest == sha256((d/"frozen"/f"{row.id}.json").read_bytes()).hexdigest()
        receipts.append(dict(id=row.id, sha256=digest, attested_ms=row.t0-500))
    pd.DataFrame(receipts).to_csv(d/"receipts", index=False)
    clock(monkeypatch, START + 60*DAY)
    controls = x[p.ext.KEY + ["forecast_sha256"]].assign(kind="issued", label="1 Week", p3=.7, p4=.2)
    labels = x[p.ext.KEY].assign(y4=[1, 0, 1], comcat_sha256="f"*64, complete=1, verified=1,
                                 aliases_excluded=1, cutoff=3.95, extract_ms=x.t1 + 28*DAY)
    controls.iloc[::-1].to_csv(d/"controls", index=False)
    labels.to_csv(d/"labels", index=False)
    return (d/"plan", plan, d, d/"issues", d/"releases", d/"frozen",
            d/"receipts", d/"controls", d/"labels", d/"report")


def test_prospective_roundtrip(batch, issued):
    report = p.close(*issued)
    assert json.loads((batch/"report").read_bytes()) == json.loads(json.dumps(report))
    assert report["calendar_sha256"] == sha256((batch/"plan").read_bytes()).hexdigest()
    assert report["receipts_sha256"] == sha256((batch/"receipts").read_bytes()).hexdigest()
    assert report["n_registered"] == 3
    assert report["n_active"] == report["active_frozen_before_start"] == 2
    assert report["hits"] == 1
    assert report["SCEDC30"]["gain"] == pytest.approx(np.sqrt(.1*.9/.16))
    forecasts = [json.loads(f.read_bytes())["issues"][0] for f in sorted((batch/"frozen").glob("*.json"))]
    hit, miss = (row["chron"] for row in forecasts)
    assert report["chron"]["gain"] == pytest.approx(np.sqrt(hit*(1-miss)/.16))


@pytest.mark.parametrize("failure", [
    "early_receipt", "late_receipt", "missing_receipt", "wrong_digest", "missing_file", "model_lock",
    "metadata", "alias", "immature", "open_calendar", "calendar_lag", "extra_active", "missing_active",
])
def test_closure_rejections(batch, issued, monkeypatch, failure):
    d = batch
    receipts = pd.read_csv(d/"receipts")
    issues = pd.read_csv(d/"issues")
    if failure == "early_receipt":
        receipts.loc[0, "attested_ms"] = START - 1001
    elif failure == "late_receipt":
        receipts.loc[0, "attested_ms"] = START
    elif failure == "missing_receipt":
        receipts = receipts.iloc[1:]
    elif failure == "wrong_digest":
        receipts.loc[0, "sha256"] = "a"*64
    elif failure == "model_lock":
        path = d / "frozen" / "syn0.json"
        obj = json.loads(path.read_bytes())
        obj["weights_sha256"] = "c"*64
        path.write_text(json.dumps(obj))
        receipts.loc[0, "sha256"] = sha256(path.read_bytes()).hexdigest()
    elif failure == "missing_file":
        (d/"frozen"/"syn0.json").rename(d/"removed")
    elif failure == "metadata":
        issues.loc[0, "mag"] += .1
    elif failure == "alias":
        releases = pd.read_csv(d/"releases")
        releases.loc[0, "aliases"] += " newname"
        releases.to_csv(d/"releases", index=False)
    elif failure == "immature":
        labels = pd.read_csv(d/"labels")
        labels.loc[0, "extract_ms"] -= 1
        labels.to_csv(d/"labels", index=False)
    elif failure == "open_calendar":
        clock(monkeypatch, END - 1)
    elif failure == "calendar_lag":
        # All observed labels are mature, but the last possible window is not.
        clock(monkeypatch, END + 35*DAY - 1)
    elif failure == "extra_active":
        issues.loc[2, ["n3", "cat_count", "cat_maxmag"]] = [1, 1, 3.2]
    elif failure == "missing_active":
        issues = issues.iloc[1:]
        for name in ("releases", "controls", "labels"):
            table = pd.read_csv(d/name)
            table[table.id != "syn0"].to_csv(d/name, index=False)
    receipts.to_csv(d/"receipts", index=False)
    issues.to_csv(d/"issues", index=False)
    with pytest.raises(ValueError):
        p.close(*issued)
    assert not (d/"report").exists()
