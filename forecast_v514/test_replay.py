"""Offline regression tests. No model fits or external requests."""
import json

import numpy as np
import pytest

from . import report as r


def inputs():
    return r.old.read(r.DEFAULT/"weeks.csv"), json.loads((r.DEFAULT/"run.json").read_text())


def test_replay_and_count_partition():
    s = r.report()
    assert list(s.groupby("panel").issues.first()) == [47, 46]
    assert len(s) == 26
    controls = s.contrast.isin(["early", "late"]) & s.reference.isin(["fixed_095", "unscaled"])
    np.testing.assert_allclose(s.loc[controls, "conditional_nats"], 0., atol=1e-10)
    for study in r.STUDIES:
        t = s[s.panel.eq(study)].reset_index(drop=True)
        assert t.delta_nats.iloc[6] == pytest.approx(t.delta_nats.iloc[0]-t.delta_nats.iloc[5])
        assert t.gain.iloc[6] == pytest.approx(t.gain.iloc[0]/t.gain.iloc[5])
        assert t.count_nats.iloc[6] == pytest.approx(t.count_nats.iloc[0]-t.count_nats.iloc[5])


@pytest.mark.parametrize("n", [46,47])
def test_blocks(n):
    indices = r.indices(n)
    assert indices.shape == (2000,n)
    assert indices.min() == 0 and indices.max() == n-1
    np.testing.assert_array_equal(indices[:,1::2], (indices[:,:n-1:2]+1) % n)
    assert ((indices[:,0] == n-1) & (indices[:,1] == 0)).any()


@pytest.mark.parametrize("field", ["closed_blocks","assessment_seed","events","controls",
                                   "check_seed","max_cell_error"])
def test_reject_changed_pair(field):
    w, meta = inputs()
    w.loc[0,field] += 1
    with pytest.raises(ValueError):
        r.validate(w, meta)


def test_no_future_inputs():
    w, meta = inputs()
    w.loc[1,"latest_origin"] = w.issue.iloc[1]
    with pytest.raises(ValueError, match="deadline"):
        r.validate(w, meta)
    w, meta = inputs()
    meta["fits"]["updated"]["max_origin"] = "2025-01-01"
    with pytest.raises(ValueError, match="horizon"):
        r.validate(w, meta)


def test_truncated_issue_and_direct_bootstrap():
    w, meta = inputs()
    r.validate(w, meta)
    early = w[w.side.eq("early")].reset_index(drop=True)
    late = w[w.side.eq("late")].reset_index(drop=True)
    damaged = early[early.issue.eq(r.BROKEN_WEEK)].iloc[0]
    assert damaged.latest_origin.startswith("2025-01-23")
    for study in r.STUDIES:
        mask = early.issue.ne(r.BROKEN_WEEK) if study == "intact" else early.issue.notna()
        a, b = late[mask], early[mask]
        delta = (a.v510-b.v510).to_numpy()
        n = a.events.to_numpy()
        rng = np.random.default_rng(1)
        starts = rng.integers(len(n), size=(2000,(len(n)+1)//2))
        sample = np.c_[starts, (starts+1) % len(n)]
        if len(n) % 2:
            sample = sample[:,:-1]
        denom = n[sample].sum(axis=1)
        positive = denom > 0
        gain = np.exp(delta[sample].sum(axis=1)[positive]/denom[positive])
        s = r.old.read(r.DEFAULT/"summary.csv")
        row = s[s.panel.eq(study)].iloc[0]
        assert row.model == "v510" and row.contrast == "late_vs_early"
        assert row.gain == pytest.approx(np.exp(delta.sum()/n.sum()))
        np.testing.assert_allclose([row.low,row.high], np.percentile(gain, [2.5,97.5]))
