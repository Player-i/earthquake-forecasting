"""Synthetic V5.29 regressions. No catalogs required."""
import math

import numpy as np
import pandas as pd
import pytest

from forecast_v529.model import prepare, predictions, summarize, MODELS


def data():
    return pd.DataFrame([dict(vid=str(i),threshold=m,days=7,panel="test",lat=0,lon=0,
                              t0=700000000*i,d=2.,s=2.02,radius=10,mcat=mc,
                              n=n[m-3],p=.5,y=int(i==1))
                         for i,(mc,n) in enumerate([(2.9,(0,0)),(4.5,(4,1)),(3.5,(1,0))])
                         for m in (3,4)])


def test_thinning_and_ablation_boundaries():
    frame = prepare(data().iloc[::-1])
    m3,m4 = frame.iloc[::2],frame.iloc[1::2]
    for key in MODELS:
        np.testing.assert_allclose(m3[key],m3.gamma)
        assert (m4[key].to_numpy() <= m3[key].to_numpy()).all()
    for key in MODELS:
        assert m4.iloc[0][key] == pytest.approx(m4.iloc[0].fixed)
    q = (1+2*.55)/6
    rate = 2+math.log(2.05/.05)
    future = math.log(9.07/2.07)
    assert m4.iloc[1].nested == pytest.approx(1-(rate/(rate+q*future))**4.25)
    assert m4.iloc[1].fixed < m4.iloc[1].no_mcat < m4.iloc[1].nested < m4.iloc[1].prior


def test_no_outcome_or_issued_probability_leak():
    d = prepare(data())
    a,b = predictions(d),predictions(d.assign(y=1-d.y,p=.99))
    for key in MODELS:
        np.testing.assert_array_equal(a[key],b[key])
    with pytest.raises(ValueError):
        predictions(d.assign(n4=d.n3+1))
    with pytest.raises(ValueError):
        prepare(data().iloc[:-1])
    with pytest.raises(ValueError):
        prepare(data().assign(s=1))


def test_paired_outcomes_and_group_bootstrap():
    s = summarize(prepare(data()))
    assert len(s) == 30
    assert set(s[s.stratum=="all"].sequences) == {3}
    assert set(s[s.stratum=="above4"].groups) == {1}
    np.testing.assert_allclose(s.hit_nats+s.quiet_nats,s.delta_nats)
    np.testing.assert_allclose(s.gain,np.exp(s.delta_nats/s.sequences))
    same = s[(s.threshold==3)&(s.reference=="gamma")]
    np.testing.assert_allclose(same[["low","high","gain"]],1.)
    np.testing.assert_allclose(same.brier_delta,0.)
    assert (s.high>=s.low).all()
