"""Synthetic first releases, mocked transfer and archive, real fixed proposals."""
import json
import numpy as np
import pandas as pd
import pytest

from m4binary.test_external import cohort, START, DAY
from oaf import transfer
from . import future as f


@pytest.fixture
def batch(cohort, monkeypatch):
    monkeypatch.setattr(transfer, "CACHE", cohort)
    for t in (3, 4):
        (cohort / f"model_{t}_30.pkl").write_bytes(b"mock")
    return cohort


def register(d):
    return f.register(d, d/"issues", d/"releases", d/"frozen")


def test_new_batch(batch, monkeypatch):
    d = batch
    digest = register(d)
    doc = json.loads((d/"frozen").read_bytes())
    x = pd.DataFrame(doc["issues"])
    assert x.active.tolist() == [True, True, False]
    assert "chron" not in doc["issues"][-1]
    assert not {"p4", "y4"} & set(x)
    from .r11 import forecast
    expected = (2*.1 + 47*forecast(x[x.active].assign(climbed4=.1))) / 49
    np.testing.assert_allclose(x.chron[:2], expected)
    monkeypatch.setattr(f.ext, "now_ms", lambda: START + 60*DAY)
    c = x[f.ext.KEY + ["forecast_sha256"]].assign(kind="issued", label="1 Week", p3=.7, p4=.2)
    y = x[f.ext.KEY].assign(y4=[1, 0, 1], comcat_sha256="f"*64, complete=1, verified=1,
                            aliases_excluded=1, cutoff=3.95, extract_ms=x.t1 + 28*DAY)

    def run(controls=c, labels=y, checksum=digest):
        controls.iloc[::-1].to_csv(d/"c", index=False)
        labels.to_csv(d/"y", index=False)
        return f.score(d/"frozen", checksum, d/"c", d/"y", d/"result")

    for bad in (c.iloc[:2], c.assign(kind="fit"), c.assign(p4=.9), c.assign(radius=1)):
        with pytest.raises(ValueError):
            run(controls=bad)
    for bad in (y.iloc[:2], y.assign(extract_ms=y.extract_ms-1), y.assign(verified=0),
                y.assign(cutoff=4), y.assign(aliases_excluded=0), y.assign(y4=2)):
        with pytest.raises(ValueError):
            run(labels=bad)
    with pytest.raises(ValueError, match="digest"):
        run(checksum="a"*64)
    result = run()
    assert result["n_active"] == 2 and result["hits"] == 1
    for model in ("chron", "SCEDC30"):
        p, q = x[model][:2]
        assert result[model]["gain"] == pytest.approx(np.sqrt(p*(1-q)/.16))


@pytest.mark.parametrize("failure", ["alias", "overlap", "early", "weights", "plan"])
def test_rejections(batch, monkeypatch, failure):
    d = batch
    x, v = pd.read_csv(d/"issues"), pd.read_csv(d/"releases")
    if failure == "alias":
        v.loc[0, "aliases"] = "syn0 PRIOR"
    elif failure == "overlap":
        x.loc[0, "reg_lon"] = 0
    elif failure == "early":
        delta = x.cat_end.min() - 1792854000000 + 1
        x[f.forecast.CLOCK] -= delta
        v[["update", "index_time", "t0"]] -= delta
        v["vid"] = v.id + "/" + v["update"].astype(str)
    else:
        (d/"weights.json").write_bytes((f.engine.OUT/"weights.json").read_bytes())
        (d/f"{failure}.json").write_text("{}")
        monkeypatch.setattr(f.engine, "OUT", d)
    x.to_csv(d/"issues", index=False)
    v.to_csv(d/"releases", index=False)
    with pytest.raises(ValueError):
        register(d)
    assert not (d/"frozen").exists()
