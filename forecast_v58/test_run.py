import numpy as np
import pytest

from forecast_v58.run import scale_ceiling


@pytest.mark.parametrize("mass,n", [(2., 2), (10., 4), (30., 60)])
def test_scale_optimum(mass, n):
    r = n / mass
    result = scale_ceiling(mass, n)
    assert result >= 1.
    for s in (.5*r, r, 1.1*r, 1.):
        score = np.exp(np.log(s) - (s-1)*mass/n)
        assert score <= result + 1.e-14
        if s == r:
            assert score == pytest.approx(result)
