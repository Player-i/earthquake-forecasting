"""Synthetic release tests. No archive or outcome data are needed."""
import pandas as pd
import pytest

from . import issued


def products():
    # Both weekly forecasts belong to the same seed.
    f = pd.DataFrame([dict(id=f"A/{n}", vid=f"A/{n}", event="A", update=n, radius=25.,
                           t0=n * 10, t1=n * 10 + issued.panel.WEEK) for n in (1, 2)])
    rows = pd.DataFrame([
        dict(vid=r.id, event="A", mag=k, label="1 Week", kind="issued", t0=r.t0, t1=r.t1,
             update_time=r.update, reg_radius=r.radius, above_main=False, prob=1 / k,
             N=int(k <= r.update + 3), hit=int(k <= r.update + 3), complete=True)
        for r in f.itertuples() for k in (6, 4, 5)
    ])
    return f, rows


def test_verify_repeated_seed_in_requested_order(monkeypatch):
    f, rows = products()
    monkeypatch.setattr(issued, "issued", lambda data: f)
    monkeypatch.setattr(issued.panel, "table", lambda *args: rows)

    def recount(data, x):
        assert x.id.tolist() == ["A", "A"] and x.vid.tolist() == ["A/2", "A/1"]
        return [[1, 1, 0], [1, 0, 0]]

    monkeypatch.setattr(issued.archive, "_counts", recount)
    labels = issued.delayed_labels(f.iloc[::-1])
    assert labels.values.tolist() == [["A/2", 1, 1, 0], ["A/1", 1, 0, 0]]
    rows.loc[0, "N"] = 42
    with pytest.raises(ValueError, match="recount"):
        issued.delayed_labels(f.iloc[::-1])


def test_reject_drift_before_recount(monkeypatch):
    f, _ = products()
    monkeypatch.setattr(issued, "issued", lambda data: f)
    monkeypatch.setattr(issued.archive, "_counts", lambda *args: pytest.fail("premature recount"))
    for bad in (f.iloc[[0, 0]], f.assign(radius=26), f.assign(t1=f.t1 + 1),
                f.assign(id=["A/1", "A/99"])):
        with pytest.raises(ValueError):
            issued.delayed_labels(bad)
