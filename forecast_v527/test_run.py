import numpy as np
import pandas as pd

from forecast_v527.run import LAG, fit, nodes, npp, score, shifted


def test_age_starts_at_origin():
    theta = dict(log10_tau=1.3,log10_c=-2.,log10_k0=-2.5)
    post = shifted(theta,LAG)
    def h(x,params):
        return 10**params["log10_k0"]*np.exp(-x/10**params["log10_tau"])/(x+10**params["log10_c"])**1.16
    t = np.array([0.,.01,1.,30.])
    np.testing.assert_allclose(h(t+LAG,theta),h(t,post),rtol=1e-13)


def test_boundary_cells():
    a,b,w = nodes(np.array([32.,34.]),np.array([-122.,-118.]),2)
    assert a.min()>32 and b.min()>-122
    expected = npp.RE**2*np.radians([.0005,.001])*(
        np.sin(np.radians([32.0005,34.0005]))-np.sin(np.radians([32.,33.9995])))
    np.testing.assert_allclose(w.sum(axis=1),expected,rtol=1e-9)


def test_nonnegative_boundary_and_total_charge():
    x = np.array([[1.,.1],[2.,.1]])
    c = np.array([2.,5.])
    np.testing.assert_allclose(fit(x,c),[1,0],atol=1e-7)


def test_assessment_cannot_change_calibration():
    t = pd.DataFrame(dict(split=["val","late"]))
    blocks = np.array([0,0,0,1])
    x = np.vstack([np.eye(3)+.1, [1.,2.,3.]])
    charge = np.ones((2,3))
    _,first = score(t,blocks,charge,x)
    x[-1] *= 1e5
    charge[-1] *= 1e4
    _,second = score(t,blocks,charge,x)
    np.testing.assert_allclose(first,second)
