"""Synthetic tests only, without opening any assessment data."""
import numpy as np
import pytest

from forecast_v553.calibrate import corrected, fit_offsets, SIGMA, _logits, training_windows
from scipy.special import expit
from scipy.optimize import minimize
from forecast_v530.joint import categories


def test_calibration_matches_direct_penalized_likelihood():
    p3=np.array([.1,.25,.5,.8,.9,.03]); p4=p3*np.array([.1,.2,.15,.2,.1,.3])
    y3=np.array([0,1,1,0,0,1]); y4=np.array([0,0,1,0,0,0])
    w=np.array([.5,.5,1,1,.3,.7])
    theta=fit_offsets(p3,p4,y3,y4,w)
    def obj(x):
        a,b=corrected(p3,p4,x)
        return -np.sum(w*np.log(categories(a,b)[np.arange(len(a)),y3+y4]))+np.sum(x*x)/(2*SIGMA**2)
    sol=minimize(obj,np.zeros(2),method="BFGS",tol=1e-9)
    np.testing.assert_allclose(theta,sol.x,atol=1e-6,rtol=0)


def test_identity_and_nesting_at_bounds():
    p3=np.array([.1,.2,.5,.9]); p4=p3*.2
    np.testing.assert_allclose(corrected(p3,p4,(0,0)),[p3,p4],atol=1e-14)
    a,b=corrected(np.array([0.,1.,.99]),np.array([0.,1.,0.]),(-2.,4.))
    assert (0<b).all() and (b<a).all() and (a<1).all()
    with pytest.raises(ValueError): corrected(p4,p3,(0,0))


def test_group_weights_and_separation():
    q=np.array([.1,.1]); tail=q*.2
    a=fit_offsets(q,tail,[0,0],[0,0],[.5,.5])
    b=fit_offsets(q[:1],tail[:1],[0],[0],[1])
    np.testing.assert_allclose(a,b,atol=1e-14)
    assert a[0]<0 and a[1]==0
    assert fit_offsets(q,tail,[1,1],[1,1],[.5,.5])[1]>0


def test_pinned_training_period():
    m=training_windows()
    assert len(m)==124 and m.vid.is_unique
