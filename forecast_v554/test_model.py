"""Independent synthetic posterior integration, without archived outcomes."""
import math
import itertools

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import betaln, beta as beta_fn
from forecast_v547.model import forecast as previous
from forecast_v554.model import forecast,allocation,reliability


def direct(times,n4,d,s,mc,L,small,robust):
    """Enumerate parent assignments and independently integrate Beta odds."""
    n=len(times)
    rec=math.log((d+.05)/(d-2*L+.05))
    exp=math.log((d+.05)/(d-4*L+.05))
    r=2+math.log1p(d/.05)
    h=35+2*L
    f=math.log((s+L+.05)/(s+.05))
    m=sum(t>d-4*L for t in small)
    k=sum(t>d-2*L for t in small)
    q=[1,(n4+.1+10**max(-1,min(0,mc-4)))/(n+2)]
    # For each admissible assignment, retain original likelihood
    # normalizers and integrate new small timing on U via adaptive QUAD.
    base=math.exp(.25*math.log(2)+math.lgamma(n+.25)-math.lgamma(.25)
                  -(n+.25)*math.log(r))*math.prod(1/(t+.05) for t in times)
    def aux(p):
        ll=((p**k)*((1-p)**(m-k)))*math.exp(-betaln(k+1,m-k+1))
        return (1+ll)/2 if robust else ll
    den=base*aux(rec/exp)
    num=np.array([den*(1-(r/(r+qi*f))**(n+.25)) for qi in q])
    for bits in itertools.product([0,1],repeat=n):
        if any(b and t<=d-2*L for b,t in zip(bits,times)):
            continue
        j=sum(bits)
        a=n-j+.25
        b=j+.1
        factor=math.exp(.25*math.log(2)+.1*math.log(35)+math.lgamma(a)+math.lgamma(b)
                        -math.lgamma(.25)-math.lgamma(.1)-a*math.log(r)-b*math.log(h))
        factor*=math.prod(1/(t+.05) for bit,t in zip(bits,times) if not bit)
        def fun(u):
            A=(1-u)/r
            B=u/h
            return aux((rec*A+2*L*B)/(exp*A+2*L*B))
        norm=beta_fn(b,a)
        den+=factor*quad(fun,0,1,weight="alg",wvar=(b-1,a-1),epsabs=1e-10)[0]/norm
        for i,qi in enumerate(q):
            def hit(u):
                return fun(u)*(-math.expm1(-(n+.35)*math.log1p(qi*(f*(1-u)/r+L*u/h))))
            num[i]+=factor*quad(hit,0,1,weight="alg",wvar=(b-1,a-1),epsabs=1e-10)[0]/norm
    return num/den


@pytest.mark.parametrize("times,n4,small",[
    ([],0,[55,55.1,56]),
    ([.02,40,49,59],1,[41,55,56,58,59,60]),
    ([1,4,40,42,50],0,[35,40,41,48]),
])
def test_independent_integral(times,n4,small):
    args=times,n4,60,60.01,2.5,7,small
    v=forecast(*args)
    for key,robust in (("candidate",True),("full_signal",False)):
        np.testing.assert_allclose(v[key],direct(*args,robust),rtol=0,atol=1e-10)
    np.testing.assert_array_equal(v["no_small"],previous(*args[:-1])["candidate"])
    for p in v.values():
        assert 0<=p[1]<=p[0]<=1


@pytest.mark.parametrize("d,mc,small",[(60,2.5,[]),(60,2.51,[59]),(27,2.,[26]),
                                         (60,2.5,[1,32])])
def test_no_information_exact(d,mc,small):
    args=[1],0,d,d+.01,mc,7
    p=forecast(*args,small)
    np.testing.assert_array_equal(p["candidate"],previous(*args)["candidate"])


def test_counts_edges_and_causality():
    assert allocation([32,32.1,46,46.1,60],60,2.5,7)==(2,4)
    with pytest.raises(ValueError):
        allocation([61],60,2.5,7)
    with pytest.raises(ValueError):
        allocation([float("nan")],60,4,7)
    assert reliability(.5,0,0)==1
