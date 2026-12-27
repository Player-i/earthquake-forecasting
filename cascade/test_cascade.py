"""Synthetic checks. None of the evaluation catalogs are needed."""
import numpy as np
import pandas as pd
import pytest
from . import search,score,transfer,predict,data

def test_objective_gradient_and_gap():
    y=np.array([True,False,False])
    p=np.array([[.01,.025,.015],[.01,.05,.005],[.05,.01,.03]])
    fun=search.objective(y,[p,p*.5])
    w=np.array([.2,.4,.4])
    direction=np.array([.1,-.4,.3])
    delta=1.e-6*direction
    np.testing.assert_allclose((fun(w+delta)[0]-fun(w-delta)[0])/2.e-6,fun(w)[1]@direction,atol=1.e-8)
    best,path=search.solve(fun,w)
    assert path[-1][1]<=1.e-8 and path[0][0]>=path[-1][0]
    assert best.min()>=0 and np.isclose(best.sum(),1.)

def test_area_pairs_and_tied_slots(monkeypatch):
    monkeypatch.setattr(score,'DRAWS',100)
    d=pd.DataFrame(dict(y=[1,0,0,1],region=['A','A','B','B'],quarter=['2012Q1']*4,
                        base=[.1,.1,.8,.9],chain=[.2,.1,.9,.8]))
    a,b=score.compare(d,['base','chain'],'toy','all')
    assert a[0]['pairs']==2 and a[0]['auc']==.75 and a[0]['top_hits']==1.5
    assert a[1]['auc']==.5 and b[-1]['estimate']==-.25
    a,b=score.compare(d[d.y==0],['base','chain'],'toy','negatives')
    assert a[0]['auc'] is None and len(b)==2

def test_temp_registry():
    old=transfer.transport.NEW
    with transfer.sites():
        assert set(data.BOXES)<=set(transfer.transport.NEW)
    assert old is transfer.transport.NEW

def test_synthetic_cutoff():
    if not search.LOCK.exists():pytest.skip("Run after weight selection")
    x=data.load(data.HERE/'example/seeds.csv')
    c=data.load(data.HERE/'example/catalog.csv')
    base=predict.forecast(x,c)
    future=c.iloc[[0]].copy()
    future['mag']=6.7
    future['t']=x.ms_time.iloc[0]+2*data.DAY+1
    other=predict.forecast(x.iloc[[0]],pd.concat([c,future],ignore_index=True))
    pd.testing.assert_frame_equal(base.iloc[:1],other,atol=1.e-10,rtol=1.e-8)

def test_segments_exclude_reserved_month():
    for spans in data.WINDOWS.values():
        assert all(a<b and (b<=data.ms('2025-12-01') or a>=data.ms('2026-01-01')) for a,b in spans)
