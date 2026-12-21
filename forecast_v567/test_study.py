import numpy as np
import pytest

from forecast_v567.study import reporting


def test_reporting_threshold():
    p=[.8,.4,.1,.02,0]
    np.testing.assert_array_equal(reporting(p,2.5),p[:2])
    np.testing.assert_array_equal(reporting(p,4),[.4,.4])
    x,y=reporting(p,4.6)
    assert .1<x==y<.4
    x,y=reporting(p,3.5)
    assert x==pytest.approx(1-np.exp(-np.sqrt(np.log(.2)*np.log(.6))))
    assert y==.4


def test_reporting_extremes():
    for mc in [3.,3.5,5.6,6.9,7.]:
        x,y=reporting([1,1,.1,0,0],mc)
        assert 1>=x>=y>=0
    for mc in [float("nan"),8]:
        with pytest.raises(ValueError):
            reporting([1,.2,.1,0,0],mc)
    with pytest.raises(ValueError):
        reporting([.1,.2,.1,0,0],3.5)
