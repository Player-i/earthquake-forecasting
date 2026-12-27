"""Data boundary, batch invariance, forecast equivalence and chronological selection."""
import pytest
import numpy as np
import pandas as pd
from .catalog import load,epoch,DAY,OUT,verify_separation
from . import search as s,physics as ph,predict as api

def test_eligibility():
    x=load('train.csv')
    for yr in ph.FOLDS:
        i,j=ph.fold(x,yr)
        assert x.iloc[i].t1.max()+28*DAY<=epoch(yr)<=x.iloc[j].ms_time.min()
        assert not set(x.id.iloc[i])&set(x.id.iloc[j])
    with pytest.raises(ValueError):
        ph.fold(x.assign(t1=epoch(2017)),ph.FINAL)
    with pytest.raises(ValueError):
        verify_separation(pd.concat([x.iloc[[0]],x.iloc[[0]].assign(id='new')]))

def test_promotion_requires_both_halves():
    years=np.repeat(ph.FOLDS,20); y=np.tile([0,1],40)
    z=pd.DataFrame(.5,index=np.arange(80),columns=s.NAMES)
    z.loc[0,'r01']=.01
    z.loc[:39,'r02']=.1+.8*y[:40]
    z=z.assign(id=np.arange(80),y=y,fold=years)
    w,_=s.choose(z,'mock')
    assert w[0]==1.
    z['r03']=.1+.8*y
    w,_=s.choose(z,'mock')
    assert w[3]>.1 and w.min()>=0 and w.sum()==pytest.approx(1.)

def test_reject_lookahead():
    m=pd.DataFrame([['example',epoch(2024),5.,15]],columns=api.MAIN)
    h=pd.DataFrame([['example',DAY,3.,.7]],columns=api.EVENT)
    for bad in [h.assign(ms=2*DAY+1),h.assign(ms=0),h.assign(r=1.01),h.assign(mag=2.5),h.assign(y=1)]:
        with pytest.raises(ValueError):
            api.forecast(m,bad)
    a=api.forecast(m,h)
    assert a.m4_probability.between(0,1).all()

@pytest.mark.skipif(not (OUT/'forecasts.csv').exists(),reason='Evaluation package only')
def test_replay_entire_holdout():
    z=load('test.csv')
    h=load('test_history.csv').query('mag>=2.95')
    a=api.forecast(z[api.MAIN],h)
    f=load('forecasts.csv')
    assert z.id.equals(a.id) and z.t0.equals(a.t0) and z.t1.equals(a.t1)
    np.testing.assert_allclose(a.etas,f.A_base,rtol=0,atol=1e-12)
    np.testing.assert_allclose(a.m4_probability,f.A,rtol=0,atol=1e-12)
