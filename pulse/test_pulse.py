"""Synthetic, independent of real study files."""
import numpy as np
import pandas as pd
from importlib import import_module
from .features import samples,extract,FAMILIES,columns
from .forward import folds,YEARS
from .data import DAY,R,epoch,BOXES,assert_disjoint,eligibility
from .model import predict
from .rank import pair_matrix
from limits import controls

def test_contract():
    rng=np.random.default_rng(11091)
    for n in [1,2,3,4,32,180]:
        a=rng.uniform(size=(n+1,5))
        a[:,0]=np.sort(a[:,0]*2)
        a[:,1]+=2.95
        a[:,2:4]*=5
        a[0]=[0.,3.9,0.,0.,-1.]
        a[1:,4]=10
        if n>2:a[2:4]=a[1]
        a.flags.writeable=False
        for group in FAMILIES:
            fn=import_module('pulse.'+group).features
            b=np.empty((0,5))
            for env in [b,a[1:].copy()]:
                env[:,2]+=12
                env.flags.writeable=False
                v=np.asarray(fn(a,env,10.))
                assert v.shape==(len(columns(group)),) and np.isfinite(v).all()
                np.testing.assert_array_equal(np.asarray(fn(a,env,10.)),v)

def test_future_and_outer_events_censored():
    f=pd.DataFrame([dict(region='A',ms_time=100,mag=3.,depth=10.,radius=10.,lat=0.,lon=0.,n3=2)])
    def reports(rows):
        return pd.DataFrame(rows,columns=['t','lon']).assign(lat=0.,depth=2.,mag=3.5)
    z=reports([(101,.01),(100+DAY,.2),(100+2*DAY,.04)])
    extra=reports([(99,0.),(100,0.),(105,.4),(101+2*DAY,.1),(102+2*DAY,.02)])
    q=pd.concat([z,extra]).sort_values('t')
    a,b,r=next(samples(q,f))
    assert a.shape==(3,5) and b.shape==(1,5) and r==10. and a[-1,0]==2.
    np.testing.assert_allclose(b[0,2],R*np.radians(.2),atol=1e-10)
    pd.testing.assert_frame_equal(extract(f,{'A':q},FAMILIES),extract(f,{'A':z},FAMILIES),check_exact=True)

def test_timing_and_geography():
    assert_disjoint()
    y=np.repeat(np.arange(2010,2017),4)
    t=np.array([epoch(int(n))+DAY for n in y])
    f=pd.DataFrame(dict(year=y,ms_time=t,t1=t+10*DAY))
    x=pd.DataFrame(dict(net=np.tile([0,1,2,3],7)))
    count=0
    for mode,tr,te in folds(f,x):
        assert f.t1[tr].max()+28*DAY<=f.ms_time[te].min()
        if mode=='transfer':assert not set(x.net[tr])&set(x.net[te])
        count+=1
    assert count==3*len(YEARS)

def test_benchmark_dispatch(monkeypatch):
    def original(x,y,z,cols,context):
        return tuple(cols),context
    monkeypatch.setattr(controls,'fit',original)
    assert predict(None,None,None,'matched')==(('et4','et5','et6'),'full')

def test_pair_counts():
    p=np.array([[.6,.4],[.6,.3],[.1,.2],[.9,.1]])
    total,num=pair_matrix(np.array([True,False,False,True]),np.array(['r','r','s','s']),np.arange(4),p)
    assert total.sum()==2 and list(num.sum((1,2)))==[1.5,1.]

def test_threshold_rule():
    a=pd.DataFrame(dict(mag=[3.94,3.95,4.94],n4=[0,0,1],n5=[0,0,1],n6=[0,0,0]))
    assert eligibility(a).tolist()==[[True,True,True],[False,True,True],[False,False,True]]
