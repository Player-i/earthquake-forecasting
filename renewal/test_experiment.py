"""Synthetic checks of the observation and selection contracts."""
import numpy as np
import pandas as pd
import pytest
from .data import DAY,epoch,LEVELS,binary,matrix,valid
from .corrected import conditioned
from .cohorts import choose_windows,increments
from .forward import masks
from .search import climb
from .score import paired

def snapshot(key='new',day=15,**kwargs):
    s=epoch(2014)
    values=dict(id=key,event='A',ms_time=s,lat=7.,lon=90.,depth=15.,mag=5.2,
        reg_lat=7.,reg_lon=90.,radius=10.,cat_end=s+day*DAY,index_time=s+day*DAY+50,
        t0=s+day*DAY+1000,t1=s+(day+7)*DAY+1000,min_depth=-5.,max_depth=700.,min_mag=2.95,
        age=float(day),start=day+.01,n3=7,n4=3,n5=1,n6=0,n7=0)
    return {**values,**kwargs}

def test_increment_guard():
    current=snapshot()
    valid_prior=snapshot('correct',day=7,n3=5,n4=2,n5=1)
    history=[snapshot('late',day=8,index_time=current['cat_end']),snapshot('shift',day=8,reg_lat=7.01),
             snapshot('decline',day=8,n3=6,n4=1,n5=0),snapshot('excluded',day=8,min_mag=3.2),
             snapshot('other',day=8,event='B'),valid_prior]
    row=increments(pd.DataFrame([current]),pd.DataFrame(history))
    assert row.previous.item()=='correct'
    assert row[['lag','inc3','inc4','inc5']].values.tolist()==[[8,2,1,0]]
    unavailable=increments(pd.DataFrame([current]),pd.DataFrame(history[:-1]))
    assert unavailable.lag.item()==0
    a=matrix(row)
    b=matrix(row.assign(p4=.5,p5=.01,p6=.0001,y6=1))
    pd.testing.assert_frame_equal(a,b)
    rng=np.random.default_rng(11)
    for _ in range(8):
        t,_,_,m=conditioned(next(row.itertuples()),rng)
        assert ((t-t[0])>7).sum()==2 and (m[(t-t[0])>7]>=4).sum()==1
        assert (m[(t-t[0])>7]>=5).sum()==0

def test_space_time():
    f=pd.DataFrame([snapshot('first',20),snapshot('bad',19),snapshot('next',27),
                    snapshot('far',21,reg_lat=8.),snapshot('close',22,reg_lat=7.01)])
    older=pd.DataFrame([snapshot('old',13)])
    assert choose_windows(f,older).id.tolist()==['first','far','next']
    assert binary(np.array([0,3.949,3.95,4.95,5.95])).tolist()==[[0,0,0],[0,0,0],[1,0,0],[1,1,0],[1,1,1]]
    with pytest.raises(ValueError): valid([[1.,0.,0.]],1)

def test_seeds_and_grouped_trim():
    f=pd.DataFrame(dict(event=['x','x','y','y','z'],year=[2005,2005,2006,2006,2007],
       t1=[epoch(2006),epoch(2006)+DAY,epoch(2007)-40*DAY,epoch(2007)-20*DAY,epoch(2008)],
       ms_time=[epoch(2005),epoch(2005),epoch(2006),epoch(2006),epoch(2007)]))
    tr,te=masks(f,2007,2010)
    assert tr.tolist()==[True,True,False,False,False] and te.sum()==1
    rng=np.random.default_rng(3)
    g=pd.DataFrame(dict(event=np.repeat(np.arange(200),3),year=np.repeat([2007,2010,2013,2015],150)))
    base=np.tile([.8,.7,.6],(len(g),1))
    y=(rng.uniform(size=(len(g),1))<np.array([.35,.18,.11])).astype(int)
    single=base.copy()
    single[:3]=.25
    w,_,_=climb(g,'late',np.ones_like(y,bool),y,base,[('single',single),('global',base/2)])
    assert w=={'base':.5,'global':.5}

def test_bootstrap_pairing_and_projection():
    y=np.array([1,0,0,1])
    a=np.array([.75,.25,.25,.75])
    b=np.full(4,.5)
    z=paired(y,a,b,np.array([1,1,2,2]))
    assert z['pct_low']==pytest.approx(z['pct_high'])
    assert z['gain_without_best_group']==pytest.approx(z['gain_nats'])
    assert not z['improved_50x']

def test_centers_are_distinct(monkeypatch):
    from . import cohorts
    one=snapshot()
    one['code']='A'
    one['reg_lon']=90.1
    one['reg_lat']=7.2
    sample=pd.DataFrame([one])
    legacy=pd.DataFrame([one])[['ms_time','t1','reg_lat','reg_lon','radius']]
    past=legacy.rename(columns={'reg_lat':'lat','reg_lon':'lon'}).assign(id='L')
    monkeypatch.setattr(cohorts,'load',lambda path: past if path.name=='earlier.csv' else legacy)
    monkeypatch.setattr(cohorts,'catalog',lambda key:None)
    monkeypatch.setattr(cohorts,'PERIODS',dict(prior=(1,2,3)))
    mock=sample.copy().assign(id='unit-test',lat=7.2,lon=90.1)
    monkeypatch.setattr(cohorts.old,'sequences',lambda x,end:(mock,mock[['id']]))
    monkeypatch.setattr(cohorts.json,'loads',lambda s:dict(known=[]))
    monkeypatch.setattr(type(cohorts.EV),'read_text',lambda self:'')
    f,h,report=cohorts.global_cases(sample)
    assert not f.disjoint.item()
    assert (f.lat.item(),f.lon.item())==(7.2,90.1)
