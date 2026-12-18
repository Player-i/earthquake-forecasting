import math
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from forecast_v545.horizon import controls
from forecast_v560.model import ALPHA,BETA,C,TAU,_released_excitation,_posterior,_risk,forecast


def test_zero_branch_matches_v529_and_nesting():
    for times,n4,d,s in [([],0,60,60),([.1,.2,.2,5,59],2,60,63),([1,50,81],0,90,90)]:
        x=forecast(times,n4,d,s,3.,30.)
        np.testing.assert_allclose(x["zero_branch"],controls(times,n4,d,s,3.,30.)["nested"],atol=1e-12)
        for y in x.values():
            assert 0<=y[1]<=y[0]<=1


def test_strict_timestamp_and_exposure():
    t=np.array([1.,1.,2.,5.])
    p,cut,e=_released_excitation(t,6.)
    for i,x in enumerate(t):
        np.testing.assert_allclose(p[i],sum(np.exp(-(x-t[t<x])/TAU)),atol=1e-12)
    np.testing.assert_allclose(cut,np.exp(-(6-t)/TAU).sum())
    np.testing.assert_allclose(e,sum(quad(lambda x:math.exp(-(x-y)/TAU)/TAU,y,6)[0] for y in t))


def test_gamma_mixture_against_direct_quadrature():
    t=np.array([.2,1.5,2.,5.])
    p,cut,exposure=_released_excitation(t,60.)
    for k in [0.,.25,.5]:
        shapes,w,loge,r=_posterior(t,60.,p,exposure,k)
        # Independent integral over A, no latent assignments.
        f=lambda a:a**(ALPHA-1)*math.exp(-r*a-k*exposure)*np.prod(a+k*p*(t+C)/TAU)
        evidence=quad(f,0.,np.inf,epsabs=1e-11)[0]
        np.testing.assert_allclose(math.exp(loge),evidence,rtol=1e-7,atol=1e-12)
        for j in [.01,.6]:
            unnorm=quad(lambda a:f(a)*math.exp(-j*a),0.,np.inf,epsabs=1e-11)[0]
            predicted=np.sum(np.exp(w)*(r/(r+j))**shapes)
            np.testing.assert_allclose(predicted,unnorm/evidence,rtol=1e-7)


def test_no_gap_m3_exact_independent_formula():
    d=90.; days=30.
    H,J=_risk(d,d,days,.1)
    np.testing.assert_allclose(H[1:,0],-np.expm1(-days/TAU),rtol=1e-8)
    np.testing.assert_allclose(J[:,0],math.log1p(days/(d+C)),rtol=1e-8)
    # M4 thinning has less effective risk than M3, but more than without offspring.
    assert np.all(J[1:,1]>J[0,1])
    assert np.all(J[1:,1]<J[1:,0])


def test_gap_integrated_descendants_against_discrete_volterra():
    d,s,days=90.,93.,30.
    q=.1
    H,J=_risk(d,s,days,q)
    # Independent midpoint discretization of the backward Volterra equation,
    # holding g constant on each bin rather than differentiating H.
    dt=.005; count=round((s+days-d)/dt)
    decay=math.exp(-dt/TAU)
    for row,k in [(1,.25),(2,.5)]:
        h=0.; j=0.
        for i in range(count):
            x=s+days-(i+.5)*dt
            w=1-q if x>=s else 1.
            mid=h*math.sqrt(decay)+(1-math.sqrt(decay))*(1-w*math.exp(-k*h))
            fail=1-w*math.exp(-k*mid)
            h=h*decay+(1-decay)*fail
            j+=dt*fail/(x+C)
        np.testing.assert_allclose([H[row,1],J[row,1]],[h,j],atol=2e-7)
