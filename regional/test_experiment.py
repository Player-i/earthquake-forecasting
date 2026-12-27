"""Synthetic invariance, region screening, likelihood and selection checks."""
import numpy as np
import pandas as pd
import pytest
from .panel import DAY,HOUR,epoch,sequences,contained,labels,inputs,binary,eligibility,valid
from .search import climb
from .score import intervals
def events():
    t=epoch(2014)+np.array([0,DAY//8,DAY,DAY+1,2*DAY,2*DAY+1,2*DAY+HOUR,9*DAY+HOUR])
    return pd.DataFrame(dict(t=t,time=pd.to_datetime(t,unit='ms',utc=True),lat=38.,lon=139.,
        mag=[3.5,3.44,3.95,4.45,4.,6.,4.95,5.95],depth=8.,id=list('abcdefgh')))
def test_window_tail():
    a=events()
    f,h=sequences(a,'Japan',False)
    assert len(f)==1
    x=inputs(f,h)
    r=x.iloc[0]
    assert r.peakday==1+1/DAY and r.d1_4==1 and r.n4==3 and r.n45==1 and r.n35==3
    assert r.net==0 and r.n3==4 and r.first==.125 and r.last==2
    assert r.conc==pytest.approx(6/16)
    assert eligibility(x).tolist()==[[False,True,True]]
    _,y=labels(a,f)
    assert y.values.tolist()==[['a',1,1,0]]
    a.loc[a.t>f.cat_end.iloc[0],'mag']=3.
    g,u=sequences(a,'Japan',False)
    pd.testing.assert_frame_equal(x,inputs(g,u))
    assert binary(np.array([0,3.95,4.95,5.95])).tolist()==[[0,0,0],[1,0,0],[1,1,0],[1,1,1]]
def test_borders():
    center=pd.DataFrame(dict(lat=[37.]*3,lon=[18.85,18.99,19.1],radius=10.))
    assert contained(center,'Italy').tolist()==[True,False,False]
    assert contained(center,'Greece').tolist()==[False,False,False]
    with pytest.raises(ValueError): valid([[.5,.1,.3]],1)
def test_region_guard():
    regions=['Japan','Taiwan','Greece','Italy','Mexico']
    f=pd.DataFrame(dict(year=np.repeat([2007,2010,2013,2015],250),region=regions*200))
    y=(np.random.default_rng(31).uniform(size=(len(f),1))<np.array([.3,.12,.06])).astype(int)
    p=np.tile([.75,.55,.40],(len(f),1))
    single=p.copy()
    single[f.region=='Japan']/=2
    w,_,q=climb(f,y,np.ones_like(y,dtype=bool),p,[('one',single),('many',p/2)])
    assert w=={'base':.5,'many':.5}
    np.testing.assert_allclose(q,.75*p)
def test_paired_loss():
    ll=np.array([[1.,2.,.5],[2.,4.,1.],[.5,1.,.25]])
    lo,hi,rest,n=intervals(ll,np.array([1,2,1]))
    np.testing.assert_allclose(lo,[0,50,-100])
    np.testing.assert_allclose(lo,hi)
    assert n==2 and rest[1]==pytest.approx(.75)
