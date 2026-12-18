"""Synthetic prequential checks; no archived verification data."""
import numpy as np
import pytest

from forecast_v545.horizon import controls
from forecast_v547.model import forecast as mixture
from forecast_v555.model import (forecast, experts, past_cells, past_scores,
                                weights, PRIOR)

def test_cells_exact_boundaries_and_cap():
    assert past_cells(14.,7.) == []
    assert past_cells(21.,7.) == [(14.,21.)]
    assert past_cells(29.,7.) == [(15.,22.),(22.,29.)]
    assert len(past_cells(180.,7.)) == 8
    assert past_cells(180.,7.)[-1] == (173.,180.)

def test_prequential_scores_are_chronological_and_disjoint():
    # 14 and 21 are target-cell start boundaries. 28 is the actual issue
    # cutoff and is never scored in the reconstructed cells.
    t=np.array([.5, 2., 14., 20., 21.,28.])
    m=np.array([14.,28.])
    actual=past_scores(t,m,28.,3.,7.)
    expect=[]
    for a,y in ((14.,2),(21.,1)):
        past=t[t<a]
        n4=sum(m<a)
        c=controls(past,n4,a,a,3.,7.)
        r=mixture(past,n4,a,a,3.,7.)["candidate"]
        arms=np.array([c["nested"],c["persistent"],r])
        cat=np.array([1-arms[:,0],arms[:,0]-arms[:,1],arms[:,1]]).T
        cat=np.maximum(cat,1e-6)
        cat=cat/cat.sum(axis=1,keepdims=True)
        expect.append(np.log(cat[:,y]))
    np.testing.assert_allclose(actual,expect,atol=1e-13)
    np.testing.assert_array_equal(actual,past_scores(t[:-1],m[:-1],28.,3.,7.))

def test_weights_independent_arithmetic_and_shrink():
    log=np.log([[.45,.1,.3],[.3,.2,.1],[.1,.6,.4]])
    # Scalar product over cells for independent normalization.
    out=[]
    for k in range(3):
        q=PRIOR[k]
        for j in range(3):
            q*=np.exp(log[j,k])**(.5*2**(-(2-j)/4))
        out.append(q)
    post=np.asarray(out)/sum(out)
    np.testing.assert_allclose(weights(log),.5*PRIOR+.5*post,atol=1e-13)
    np.testing.assert_allclose(weights(log,shrink=False),post,atol=1e-13)
    np.testing.assert_array_equal(weights(log[:1]),PRIOR)
    assert not np.allclose(weights(log,discount=False),weights(log))

@pytest.mark.parametrize("d,t,m",[(14.,[2.],[]),(27.,[],[]),
    (42.,[1.,14.,20.,21.,33.,39.,41.],[20.,41.]),
    (220.,[1.,50.,180.,200.,215.],[180.])])
def test_nested_and_expected_mixtures(d,t,m):
    p=forecast(t,len(m),d,d+.01,3.,7.,m)
    arms=experts(np.asarray(t),len(m),d,d+.01,3.,7.)
    for v in p.values():
        assert 0<=v[1]<=v[0]<=1
    np.testing.assert_allclose(p["fixed_mix"],PRIOR@arms)
    if d<28:
        np.testing.assert_array_equal(p["candidate"],p["fixed_mix"])

@pytest.mark.parametrize("t,n4,d,s,m",[
    ([1.,61.],0,60.,60.,[]),
    ([1.],1,60.,59.,[1.]),
    ([1.],1,60.,60.,[2.]),
    ([1.],2,60.,60.,[1.,1.]),
    ([1.],1,60.,60.,[]),
    ([1.],0,13.,13.,[])])
def test_fail_closed(t,n4,d,s,m):
    with pytest.raises(ValueError):
        forecast(t,n4,d,s,3.,7.,m)
