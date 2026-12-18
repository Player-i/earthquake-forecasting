import itertools
import math
import numpy as np
import pytest
from scipy.special import gammaln

from forecast_v558.model import marked_class, forecast
from forecast_v547.model import forecast as old
from forecast_v558.study import validate_payload,outcomes


def independent(times,d,s,days,f):
    alpha,beta=.25*f,.1*f
    r,h=2+math.log1p(d/.05),35+2*days
    n=len(times)
    recent=[t for t in times if t>d-2*days]
    if not recent:
        recent=[]
    l0=gammaln(n+alpha)-gammaln(alpha)+(alpha*math.log(2)-(n+alpha)*math.log(r))
    future_a=math.log1p(days/(s+.05))
    masses=[]
    forecasts=[]
    for bits in itertools.product([0,1],repeat=len(recent)):
        j=sum(bits)
        logx=(sum(math.log(t+.05) for t,bit in zip(recent,bits) if bit)
              +gammaln(n-j+alpha)-gammaln(alpha)+alpha*math.log(2)-(n-j+alpha)*math.log(r)
              +gammaln(j+beta)-gammaln(beta)+beta*math.log(35)-(j+beta)*math.log(h)-l0)
        masses.append(math.exp(logx))
        forecasts.append(math.exp(logx)*(r/(r+future_a))**(n-j+alpha)*(h/(h+days))**(j+beta))
    return np.log(sum(masses)),(n+alpha)*math.log(r/(r+future_a)),math.log(sum(forecasts)/sum(masses))


@pytest.mark.parametrize("times,f", [([], .1), ([.1,30,59,60],.9), ([20,80,80,90],.1), ([.5,80,90,91,92],.9)])
def test_independent_assignment_sum(times,f):
    np.testing.assert_allclose(marked_class(times,100.,100.2,30,f),
                               independent(times,100.,100.2,30,f),rtol=0,atol=1e-12)


@pytest.mark.parametrize("times,marks",[([],[]),([.1,55,58,59],[True,False,False,True]),
                                         ([.1,90,95,99],[True,True,True,True])])
def test_blend(times,marks):
    marks=np.array(marks,bool)
    args=(times,int(marks.sum()),100,100.1,3,30)
    p=forecast(*args,marks)
    np.testing.assert_array_equal(p["mixture"],old(*args)["candidate"])
    np.testing.assert_allclose(p["candidate"],.5*p["mixture"]+.5*p["split_marks"])
    assert all(np.isfinite(x).all() and 0 <= x[1] <= x[0] <= 1 for x in p.values())


def test_reject_bad_marks():
    with pytest.raises(ValueError):
        forecast([10],1,70,70.,3,30,np.array([False]))


def test_direct_month_count():
    from types import SimpleNamespace
    from forecast_v523.cohort import DAY
    r=SimpleNamespace(t0=0,t1=30*DAY,mainshock_aliases='["main"]',min_depth=0.,
                      max_depth=20.,reg_lat=0.,reg_lon=0.,reg_radius=10.)
    def feature(id,t,mag):
        return dict(id=id,properties=dict(time=t,mag=mag,type="earthquake"),
                    geometry=dict(coordinates=[0.,0.,10.]))
    f=[feature("main",0,8),feature("large",r.t1,7),feature("small",20*DAY,3.2)]
    obj=dict(metadata=dict(status=200,count=3,generated=58*DAY),features=f)
    assert outcomes(obj,r)==(1,0) # 20d event inside monthly target; t1 excluded
    obj["metadata"]["generated"]-=1
    with pytest.raises(ValueError):
        validate_payload(obj,r)
