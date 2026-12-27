"""Offline synthetic releases. No scoring archive or fitted transfer caches needed."""
import json
import numpy as np
import pandas as pd
import pytest

from oaf import transfer
from . import external as ext

DAY = ext.panel.DAY
START = 1_900_000_000_000


def synthetic(i):
    t0 = START + i * 8 * DAY
    cutoff = t0 - 3_600_000
    return dict(id=f"syn{i}", n3=int(i < 2), n4=0, n5=0, n6=0, n7=0, age=2.,
                start=2 + 1/24, mag=5., mcat=3., lat=30., lon=-100., depth=10.,
                reg_lat=30., reg_lon=-100., radius=10., min_depth=-5., max_depth=700.,
                min_mag=2.95, cat_count=int(i < 2), cat_maxmag=3.2 if i < 2 else 0.,
                lead=360., mag_comp_regime="synthetic", generic_regime="synthetic",
                ms_time=cutoff-2*DAY, cat_end=cutoff, t0=t0, t1=t0+7*DAY,
                update=t0-360_000, creation_time=cutoff, index_time=t0-300_000)


def base(issues, workers):
    assert list(issues) == ext.forecast.ISSUE and workers == 1
    b = issues[["id"]].copy()
    for model in ("climbed", "etas", "v3", "v529"):
        b[model + "3"] = .5
        b[model + "4"] = .1
    return b


@pytest.fixture
def cohort(monkeypatch, tmp_path):
    # Synthetic releases require the frozen weights, never historical outcomes.
    # Keep the complete dependency audit on the separate replay checkout.
    if not (ext.search.ROOT / "results/oaf/labels.csv").exists():
        from chron.engine import LOCKS
        from . import lock
        def pinned_binary():
            path = ext.search.OUT / "lock.json"
            assert ext.search.digest(path) == LOCKS["m4binary"]
            return json.loads(path.read_bytes())
        monkeypatch.setattr(lock, "verify", pinned_binary)
        from m4 import model
        def parameters(name):
            assert name == "parameters"
            return pd.DataFrame([dict(eligible_ms=0, training_n=0, training_hits=0, **dict(zip(model.COEFS, model.PRIOR)))])
        monkeypatch.setattr(ext.original, "read", parameters)
    x = pd.DataFrame([synthetic(i) for i in range(3)])
    v = x[["id", "update", "index_time", "t0"]].copy()
    v["vid"] = v.id + "/" + v["update"].astype(str)
    v["code"], v["aliases"] = v.id, v.id + " alt" + v.id
    v["source"], v["first_verified"] = "us", 1
    v["forecast_sha256"], v["data_sha256"] = "a"*64, "b"*64
    x.to_csv(tmp_path/"issues", index=False)
    v.to_csv(tmp_path/"releases", index=False)
    old = x.iloc[:1].copy()
    old["reg_lon"] = 0.
    monkeypatch.setattr(ext, "previous", lambda _: ({"prior"}, old))
    monkeypatch.setattr(ext, "now_ms", lambda: START + 18*DAY)
    monkeypatch.setattr(transfer, "run", base)
    return tmp_path


def freeze(folder):
    return ext.freeze(folder, folder/"issues", folder/"releases", folder/"frozen")


def test_registration_and_score(cohort, monkeypatch):
    d = cohort
    checksum = freeze(d)
    assert checksum == ext.search.digest(d/"frozen")
    doc = json.loads((d/"frozen").read_bytes())
    x = pd.DataFrame(doc["issues"])
    assert x.active.tolist() == [True, True, False]
    assert not set(x) & {"p3", "p4", "y4", "extract_ms"}
    assert (x.original4 != x.binary4).tolist() == [True, True, False]
    # Both supporting files arrive after registration, in a different row order.
    monkeypatch.setattr(ext, "now_ms", lambda: START + 60*DAY)
    control = x[ext.KEY + ["forecast_sha256"]].assign(
        kind="issued", label="1 Week", p3=.8, p4=[.1, .2, .3])
    labels = x[ext.KEY].assign(extract_ms=x.t1 + 28*DAY, comcat_sha256="d"*64,
                               complete=1, verified=1, aliases_excluded=1, cutoff=3.95, y4=[1, 0, 1])

    def assess(c=control, y=labels, digest=checksum):
        c.iloc[::-1].to_csv(d/"controls", index=False)
        y.iloc[::-1].to_csv(d/"labels", index=False)
        return ext.score(d/"frozen", digest, d/"controls", d/"labels", d/"report")

    for c in (control.iloc[:2], control.assign(reg_lon=0.), control.assign(p4=.9),
              control.assign(vid="different"), control.assign(forecast_sha256="e"*64)):
        with pytest.raises(ValueError):
            assess(c=c)
    for y in (labels.iloc[:2], labels.assign(t0=x.t0+1), labels.assign(complete=0),
              labels.assign(extract_ms=labels.extract_ms-1), labels.assign(y4=2),
              labels.assign(aliases_excluded=0), labels.assign(cutoff=4)):
        with pytest.raises(ValueError):
            assess(y=y)
    with pytest.raises(ValueError, match="digest"):
        assess(digest="f"*64)
    assert not (d/"report").exists()
    report = assess()
    assert report["n_registered"] == 3 and report["n_active"] == report["groups"] == 2
    assert report["hits"] == 1 and report["active_frozen_before_start"] == 0
    for model in ["original", "binary"]:
        p, q = x.loc[x.active, model+"4"]
        expected = np.sqrt((p/.1)*((1-q)/.8))
        assert report[model]["gain"] == pytest.approx(expected)
        lo, hi = report[model]["gain_ci95"]
        assert lo <= expected <= hi
    with pytest.raises(FileExistsError):
        assess()


@pytest.mark.parametrize("problem", ["prior", "duplicate", "overlap", "early", "controls"])
def test_registration_rejects_invalid_batch(cohort, problem):
    d = cohort
    v = pd.read_csv(d/"releases")
    x = pd.read_csv(d/"issues")
    if problem == "prior":
        v.loc[0, "aliases"] = "syn0 PRIOR"
    if problem == "duplicate":
        v.loc[1, "aliases"] = "syn1 altsyn0"
    if problem == "overlap":
        x.loc[0, ["lon", "reg_lon"]] = 0.
    if problem == "early":
        v.loc[0, "first_verified"] = 0
    if problem == "controls":
        x["p4"] = .1
    v.to_csv(d/"releases", index=False)
    x.to_csv(d/"issues", index=False)
    with pytest.raises(ValueError):
        freeze(d)
    assert not (d/"frozen").exists()


def test_reserved_cohorts():
    with pytest.raises(ValueError,match="V5.25"):
        ext.reservations.exclude(pd.Series([pd.Timestamp("2027-01-01",tz="UTC").value//1_000_000]),set())
    for aliases in ext.reservations.inventory().aliases:
        with pytest.raises(ValueError,match="V5.43"):
            ext.reservations.exclude(pd.Series([START]),{aliases.split("|")[-1]})
