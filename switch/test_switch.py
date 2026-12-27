import numpy as np
import pandas as pd
from .features import DAY, clock, process, evidence, FEATURES
from .data import eligibility
from .score import intervals
from .search import concordance

def test_cutoff_and_prior():
    t=800*DAY
    c=pd.DataFrame({'t':t+np.array([-731*DAY,-730*DAY,-DAY,0,1,DAY,DAY+1,2*DAY,2*DAY+1]),
        'lat':[0]*9,'lon':[.2,.2,.02,0,.02,.16,.17,.04,.01],'mag':[5,3,3.6,3,3.5,4,3.5,3.2,8]})
    f=pd.DataFrame([dict(ms_time=t,lat=0.,lon=0.,mag=3.,radius=10.,n3=2)])
    row=evidence(c,f)
    pd.testing.assert_frame_equal(row,evidence(c.iloc[:-1],f))
    assert set(row)==set(FEATURES) and len(FEATURES)==33
    v=row.iloc[0]
    assert v.shellPrior==v.shellEarly==v.shellLate==1
    assert v.tBin0==v.tBin7==1 and v.peakBin0==3.5 and v.shellMax==4.
    assert v.follow==v.recenter==1 and v.lastClockGap==0

def test_conditional_clock():
    x=clock(np.array([2.,2.]))
    assert np.isclose(x['scanUp'],np.sqrt(4*np.log(10)))
    assert x['scanDown']==0 and x['switchBF']>0
    y=clock(np.array([1.e-6,1.e-6]))
    assert y['scanDown']>0 and y['switchBF']<0 and y['scanUp']==0
    assert np.isclose(y['scanDown'],np.sqrt(4*np.log(4)))

def test_strict_parent():
    loc=np.repeat([[1,0,0]],3,axis=0)
    r=process(np.array([.5,.5]),np.array([3,4,4]),loc)
    assert r['branch']==0 and r['trendM']==0 and r['tBin2']==2
    r=process(np.array([.5,1.]),np.array([3,4,3]),loc)
    assert 0<r['branch']<.5 and r['trendM']==-1
    s=process(np.array([1.]),np.array([4,3]),loc[:2])
    assert s['trendM']==s['recenter']==s['branch']==0 and np.isfinite(list(s.values())).all()

def test_no_out_of_region_ranking():
    y=np.array([[1,1],[0,0],[1,1],[0,0]],bool)
    p=np.array([[.15,.1],[.11,.1],[.9,.8],[.95,.9]])
    a=concordance(p,y,np.ones_like(y),np.array([0,0,1,1]))
    assert np.allclose(a,[.5,.25])

def test_identical_forecast_blocks():
    x=np.tile([.3,.3,.6],(6,1))
    low,high,trim,b=intervals(x,np.array([0,0,0,1,1,2]))
    assert b==3 and np.allclose(trim,[0,0,.3])
    assert np.allclose(low,[0,0,50]) and np.allclose(high,low)

def test_threshold_edges():
    f=pd.DataFrame({'mag':[3.95,3.,3.],'n4':[0,1,0],'n5':[0,0,0],'n6':[0,0,0]})
    assert np.array_equal(eligibility(f),[[False,True,True],[False,True,True],[True,True,True]])
