from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from forecast_v533 import audit, china
from forecast_v533.integrate import china_cells
from forecast_v533.run import scales, evaluate


def test_audit():
    assert audit.audit()==30


def test_completed_blocks_only():
    np.testing.assert_allclose(scales([100,50,10],[50,20,40]),[1.,300/250,350/270])
    np.testing.assert_array_equal(scales([100,50,10],[50,20,40]),
                                  scales([100,50,999],[50,20,900]))
    np.testing.assert_allclose(scales([0,10000,0],[500,1,1]),[1.,.6,1.5])


def test_small_origin_lag_and_radial_cell():
    f = SimpleNamespace(t=np.array([2.]),la=np.array([0.]),lo=np.array([0.]),
                        D=np.array([1e-4]),A=np.ones(1),rho=1.,c=1.,omega=0.,tau=10.,
                        dat=dict(poly=box(-1,-1,1,1)))
    t = np.array([1.,2.,3.])
    rate,area = china_cells(f,t,np.zeros(3),np.zeros(3))
    np.testing.assert_array_equal(rate[:,:2],0.)
    # A sharp centered kernel is bounded by inscribed and circumscribed disk masses.
    r = 6378.1*np.radians(.005)
    def disk(r):
        return np.pi*(1/1e-4-1/(r*r+1e-4))*np.exp(-.1)/2
    assert disk(r)<rate[1,2]<disk(np.sqrt(2)*r)
    np.testing.assert_allclose(rate[0],rate[1],rtol=1e-10)
    assert (area>0).all()
    with pytest.raises(ValueError,match="off-grid"):
        china_cells(f,t,np.zeros(3)+.001,np.zeros(3))


def test_cenc_noncentral_against_high_order():
    base = SimpleNamespace(t=np.array([0.]),la=np.array([31.]),lo=np.array([100.01]),
                           A=np.ones(1),D=np.array([1e-4]),rho=.8,c=1.,omega=0.,tau=10.,
                           dat=dict(poly=box(30,99,32,101)))
    rate,_ = china_cells(base,np.array([1.]),np.array([31.]),np.array([100.]))
    x,w = np.polynomial.legendre.leggauss(36)
    a,b = np.radians(31.+.005*x[:,None]),np.radians(100.+.005*x)
    h = (np.sin((a-np.radians(31.))/2)**2 + np.cos(a)*np.cos(np.radians(31.))*
         np.sin((b-np.radians(100.01))/2)**2)
    value = ((2*6378.1*np.arcsin(np.sqrt(h)))**2+1e-4)**(-1.8)
    expected = (value*np.outer(w,w)*np.cos(a)).sum()*(6378.1*np.radians(.005))**2*np.exp(-.1)/2
    np.testing.assert_allclose(rate[1,0],expected,rtol=2e-7)


def test_no_assessment_calibration_leak():
    x = np.tile(np.vstack((np.eye(3)+.1, [.2,.3,.4])),(2,1,1))
    ix = np.array([0,0,0,1])
    mass = np.ones((2,3))
    ref = pd.DataFrame(dict(events=[1],regional=[np.log(.5)-2]))
    a = evaluate(ref,x,mass,ix,False)
    x[:,3,2]*=8
    b = evaluate(ref,x,mass,ix,False)
    np.testing.assert_allclose(a.delayed_exposure,b.delayed_exposure)
    assert a.delayed.iloc[0] < b.delayed.iloc[0]


def test_reject_different_source(tmp_path):
    f = tmp_path/"joined.csv"
    f.write_bytes(b"changed")
    with pytest.raises(ValueError,match="Unexpected CENC input"):
        china._checked(f,china.FILES[f.name])
