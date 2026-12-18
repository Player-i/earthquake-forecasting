import pandas as pd
import numpy as np
import pytest

from forecast_v523.replay import DEST as PREVIOUS
from .report import summary, DEST


def test_chronology_and_disjoint_events():
    rows = pd.read_csv(DEST/"manifest.csv")
    assert rows.status.value_counts().to_dict()=={"ok":12,"outside":4,"late":3}
    inside = rows[rows.status=="ok"]
    assert inside.vid.is_unique
    assert not set(inside.event).intersection(pd.read_csv(PREVIOUS/"manifest.csv").event)
    assert (inside.update_time<=inside.index_time).all() and (inside.index_time<inside.t0).all()
    assert inside.labels_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert pd.to_datetime(inside.t0,unit="ms").between("2026-10-01","2026-11-12",inclusive="left").all()


def test_probability_identity():
    for version in (DEST,PREVIOUS):
        s = pd.read_csv(version/"summary.csv")
        np.testing.assert_allclose(s.gain, np.exp(s.delta_nats/s.sequences))
        np.testing.assert_allclose(s.ceiling, np.exp(-s.usgs_mean_log))
        assert (s.gain<=s.ceiling).all()
        assert (s.brier.between(0,1) & s.usgs_brier.between(0,1)).all()


def test_window_gap_and_independent_reconstruction():
    table = pd.DataFrame([dict(vid=str(i),t0=i*86400000,lat=0,lon=0,radius=12,threshold=m,
                               p=.25,n=2,d=2.,s=2.01,y=i%2,mcat=3.2)
                          for i in range(12) for m in (3,4)])
    rows = summary(table)
    assert rows.groups.eq(1).all()
    with pytest.raises(ValueError):
        summary(table.assign(s=1.99))
    with pytest.raises(ValueError):
        summary(table.iloc[:-1])
