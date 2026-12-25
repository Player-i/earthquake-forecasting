import math
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
import pytest
from forecast_v562.model import (_component,_assignments,_predict,forecast,
    RATES,PRIOR,ALPHA,B_ALPHA,B_RATE,C)
from forecast_v547.model import forecast as original
from forecast_v545.horizon import controls


@pytest.mark.parametrize('times,n4,d,s,mc', [([],0,60.,60.,3.),
    ([.12,.22,.22,20.,59.],2,60.,60.4,3.2),
    ([.1,1.,29.,30.,31.,75.,89.],1,90.,93.,3.7)])
def test_original_prior_arm(times,n4,d,s,mc):
    t=np.array(times); x=_predict(t,n4,d,s,mc,30.,np.array([2.]),np.array([1.]))
    np.testing.assert_allclose(x['candidate'],original(t,n4,d,s,mc,30.)['candidate'],atol=2e-13)
    np.testing.assert_allclose(x['no_background'],controls(t,n4,d,s,mc,30.)['nested'],atol=2e-13)
    z=forecast(t,n4,d,s,mc,30.)
    assert all(0<=p[1]<=p[0]<=1 for p in z.values())
    np.testing.assert_allclose(_predict(t,n4,d,s,mc,30.)['posterior_rate'].sum(),1.)


def test_independent_double_quadrature():
    t=np.array([1.,42.,55.]); d=60.; s=61.; L=30.; rate=.2; q=np.array([1.,.2])
    masses,zeros=_component(t,d,s,L,rate,q,_assignments(t,d,2*L))
    F=math.log1p(d/C); W=2*L; f=math.log1p(L/(s+C))
    def density(a,b):
        # transform a=(x**(1/alpha)), b=(y**(1/beta)) in integration below,
        # avoiding the prior's endpoint singularities.
        return math.exp(-a*(rate+F)-b*(B_RATE+W))*np.prod(a+b*(t+C))
    norm=rate**ALPHA*B_RATE**B_ALPHA/(gamma(ALPHA)*gamma(B_ALPHA)*ALPHA*B_ALPHA)
    def integral(thin):
        def outer(x):
            a=x**(1/ALPHA)
            return quad(lambda y:density(a,y**(1/B_ALPHA))*math.exp(-thin*(a*f+y**(1/B_ALPHA)*L)),0,2,epsabs=1e-10)[0]
        return norm*quad(outer,0,4,epsabs=1e-10)[0]
    expected=np.exp(masses[1:]).sum()
    np.testing.assert_allclose(expected,integral(0),rtol=1e-6,atol=1e-11)
    for i,thin in enumerate(q):
        np.testing.assert_allclose(np.sum(np.exp(masses[1:]+zeros[1:,i])),integral(thin),rtol=1e-6,atol=1e-11)


def test_prior_posterior_adapts_to_productivity():
    quiet=_predict(np.array([]),0,90.,90.,3.,30.)['posterior_rate']
    active=_predict(np.linspace(.01,20,400),20,90.,90.,3.,30.)['posterior_rate']
    assert quiet[0]>quiet[-1]
    assert np.sum(active[2:])>np.sum(quiet[2:])
    with pytest.raises(ValueError):
        forecast([91],0,90,90,3.,30.)


def test_category_roundoff_only():
    from forecast_v562.synthetic import class_prob
    x=class_prob([[1.+5e-15,.5],[.1,.1+5e-15]])
    np.testing.assert_allclose(x.sum(axis=1),1.)
    assert (x>0).all()
    for p in ([[1.00001,.5]],[[.1,.2]],[[-.01,0.]]):
        with pytest.raises(ArithmeticError):
            class_prob(p)
