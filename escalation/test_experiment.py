"""Synthetic tests only. No verification labels are opened."""
import numpy as np
import pandas as pd
import pytest
from .panel import DAY,HOUR,epoch,labels,sequences,save
from .features import features,eligibility,loss,valid
from .predict import prepare
from .climb import climb
from .temporal import FOLDS
from .score import bootstrap
from .evaluate import disjoint
from .issued import _weekly

def archive():
    seed=epoch(2019)
    times=[0,2*DAY,2*DAY+1,2*DAY+HOUR,9*DAY+HOUR-1,9*DAY+HOUR,9*DAY+2*HOUR]
    ts=seed+np.array(times)
    return pd.DataFrame(dict(t=ts,time=pd.to_datetime(ts,unit='ms',utc=True),lat=45.,lon=90.,
               mag=[3.,3.94,7.,3.95,4.95,5.95,3.1],depth=8.,id=list('abcdefg')))
def test_forecast_clock_censoring_and_order():
    x=archive()
    f,h=sequences(x,epoch(2020))
    assert f.id.tolist()==['a','f'] and h.ms.tolist()==[2*DAY,HOUR]
    assert f.t0.iloc[0]==epoch(2019)+2*DAY+HOUR
    assert eligibility(f).tolist()==[[True]*3,[False]*3]
    _,y=labels(x,f)
    assert y.values.tolist()==[['a',1,1,0],['f',0,0,0]]
    assert disjoint(f,f.iloc[[0]])==[False,True]
    # Changing verification marks cannot change the first issue.
    x.loc[x.id.isin(['c','d','e']),'mag']=3.
    b,r=sequences(x,epoch(2020))
    pd.testing.assert_frame_equal(f.iloc[:1],b.iloc[:1])
    pd.testing.assert_frame_equal(h.iloc[:1],r.iloc[:1])

def test_features_ignore_agency_and_labels():
    f,h=sequences(archive(),epoch(2020))
    fake=f.assign(p4=.97,p5=.9,p6=.5,y4=1,y5=1,y6=1)
    for kind in [h,None]:
        pd.testing.assert_frame_equal(features(fake,kind),features(f,kind))
    seed=f[['id','ms_time','mag','depth']]
    pd.testing.assert_frame_equal(features(f,h),features(prepare(seed,h),h))
    with pytest.raises(ValueError): prepare(seed,h.assign(ms=2*DAY+1))
    with pytest.raises(ValueError): prepare(seed.assign(y4=0),h)
    with pytest.raises(ValueError): valid([[.2,.5,.1]],1)
    with pytest.raises(ValueError): valid([[np.nan,.2,.1]],1)
    valid([[1.,.5,0.]],1,interior=False)
    with pytest.raises(ValueError): valid([[1.,.5,0.]],1)
    assert np.isfinite(loss(np.array([0,1]),np.array([1.,0.]))).all()

def test_prediction_freeze(tmp_path):
    save(tmp_path/'fixed.json',dict(a=1))
    with pytest.raises(ValueError): save(tmp_path/'fixed.json',dict(a=2))

def test_gains_cannot_be_driven_by_one_row():
    years=np.repeat([a for a,b in FOLDS],10)
    y=np.zeros((len(years),3))
    base=np.tile([.2,.1,.05],(len(years),1))
    at=np.ones_like(y,dtype=bool)
    one=base.copy()
    one[0]/=5
    weights,_,_=climb('test',base,y,at,years,dict(one=one,pooled=base/2))
    assert weights=={'base':.5,'pooled':.5}
    ci=bootstrap(years,base[:,1],base[:,0])
    assert ci['pct_low']==pytest.approx(50) and ci['pct_high']==pytest.approx(50)

def test_issued_alignment():
    f=pd.DataFrame([dict(id='s',vid='s/1',radius=10.,update=1,t0=15,t1=30)])
    pred=pd.DataFrame([dict(event='s',vid='s/1',reg_radius=10.,update_time=1,t0=15,t1=30,kind='issued',
            label='1 Week',above_main=False,mag=k,prob=1/k) for k in (5,4,6)])
    assert _weekly(pred,f).mag.tolist()==[4,5,6]
    with pytest.raises(ValueError): _weekly(pred.assign(t0=14),f)
    with pytest.raises(ValueError): _weekly(pd.concat([pred,pred]),f)
    with pytest.raises(ValueError): _weekly(pred.iloc[1:],f)
