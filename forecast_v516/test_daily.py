"""Offline checks for issue matching, forecasts and resampling."""
import numpy as np
import pytest

from . import report as r


@pytest.mark.parametrize("year,n", [(2025,329),(2024,105)])
def test_calendar(year,n):
    dates = r.calendar(year)
    assert len(dates) == n
    assert dates.commit.nunique() == n-1
    old = r.old.read(r.prior(year)/"weeks.csv")
    assert dates.utc.iloc[::7].tolist() == old[old.side.eq("late")].snapshot.tolist()


@pytest.mark.parametrize("field",["assessment_seed","check_seed","feedback_n","max_cell_error",
                                  "closed_blocks","controls","v510_scale","v510_exposure"])
def test_corrupt(field):
    w = r.old.read(r.DEST/"2024.csv")
    w.loc[1,field] += 1
    with pytest.raises((AssertionError,ValueError)):
        r.validate(w,2024)


def test_release_leak():
    w = r.old.read(r.DEST/"2025.csv")
    w.loc[2,"snapshot"] = w.loc[3,"snapshot"]
    with pytest.raises(ValueError,match="deadline"):
        r.validate(w,2025)


def test_points_and_blocks():
    results = r.report()
    assert len(results) == 39
    for panel,s in results.groupby("panel"):
        year = int(panel[:4])
        rows = r.old.read(r.DEST/f"{year}.csv")
        a,b = [rows[rows.side.eq(side)] for side in ("early","late")]
        assert a.events.tolist() == b.events.tolist()
        diff = (b.v510.to_numpy()-a.v510.to_numpy()).reshape(-1,7)
        assert np.all(diff[:,0] == 0)
        events = a.events.to_numpy().reshape(-1,7).sum(axis=1)
        if panel.endswith("intact"):
            events = np.delete(events,2)
            diff = np.delete(diff,2,axis=0)
        n = len(events)
        starts = np.random.default_rng(1).integers(n,size=(2000,(n+1)//2))
        ix = np.stack([starts,(starts+1)%n],axis=2).reshape(2000,-1)[:,:n]
        totals = events[ix].sum(axis=1)
        ok = totals > 0
        draws = np.exp(diff.sum(axis=1)[ix].sum(axis=1)[ok]/totals[ok])
        primary = s.iloc[0]
        np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]),[primary.low,primary.high])
        assert s.iloc[6].gain == pytest.approx(primary.gain/s.iloc[5].gain)
        assert primary.issues == n
        assert primary.excluded_draws == (~ok).sum()


def test_truncated_release():
    from .releases import complete
    complete(b"row\n### Number of rows returned: 1\n","test")
    for data in (b"row\n",b"row\n### Number of rows returned: 2\n"):
        with pytest.raises(ValueError):
            complete(data,"test")
