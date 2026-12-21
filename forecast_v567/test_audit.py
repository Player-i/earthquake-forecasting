"""Cross-check analytic weekly forecasts against independent quadrature."""
import numpy as np
import pytest

from forecast_v545.horizon import controls
from forecast_v567.audit import predict


@pytest.mark.parametrize("times,n4,mc", [
    ([],0,4.6),
    ([.5],1,3.5),
    ([.01, .02, .3, 8.3, 22.],3,2.5),
    (np.geomspace(.005, 103., 159),29,3.2),
])
def test_weekly_integral(times,n4,mc):
    args = times,n4,105.,105.15,mc
    actual = predict(*args)
    expected = controls(*args, 7)
    expected["candidate"] = expected.pop("nested")
    expected["mixture"] = expected.pop("ungated")
    assert actual.keys() == expected.keys()
    for name, p in actual.items():
        np.testing.assert_allclose(p, expected[name], atol=2e-12, rtol=0)
