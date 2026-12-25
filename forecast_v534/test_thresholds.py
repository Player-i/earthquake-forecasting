import numpy as np
import pandas as pd
import pytest

from forecast_v534.run import align, thin


def example():
    mag = np.array([3.45,3.44,3.49,3.95,3.44])
    block = np.array([0,0,1,1,2])
    return mag, block, {"delayed":np.array([1.,1.,4.,2.,1.])}, {"delayed":np.array([1.,3.,2.,4.])}


def test_both_terms_and_quiet_remainder():
    mag, block, rates, charges = example()
    f,d = thin(mag, block == 0, 3.45, block, rates, charges)
    assert f == .5
    np.testing.assert_array_equal(d.events,[1,2,0,0])
    np.testing.assert_allclose(d.delayed,[np.log(.5)-.5,np.log(2.)-1.5,-1.,-2.])


def test_no_assessment_exceedances_used_in_calibration():
    mag, block, rates, charges = example()
    mag[block > 0] = 6.
    f,_ = thin(mag, block == 0, 3.45, block, rates, charges)
    assert f == .5
    with pytest.raises(ValueError, match="calibration"):
        thin(mag, block == 0, 3.95, block, rates, charges)


def test_swapped_targets_or_cells_fail():
    tab = pd.DataFrame(dict(split=["early"],block=[0]))
    q = pd.DataFrame(dict(split=["early","early"],block=[0,0],t=[0.,1.],
                          la=[32.,33.],lo=[-119.,-118.], y=1,w=0.,seed=0,quorum_lag=1.))
    targets = tuple(q[k].to_numpy(copy=True) for k in ["t","la","lo"])
    np.testing.assert_array_equal(align(tab, [0,0], targets, q), [1.,1.])
    with pytest.raises(AssertionError):
        align(tab, [0,0], targets, q.iloc[::-1])
    q.loc[0,"lo"] += .001
    with pytest.raises(AssertionError):
        align(tab, [0,0], targets, q)
