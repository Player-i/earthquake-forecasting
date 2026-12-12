"""Closed-form check and synthetic flat-rate experiment for the optional audit."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import st_integrals


def test_log_substitution_includes_only_active_sources():
    # omega = 0 and tau = infinity give h(t) = 1 / (t + c) on positive lags.
    result = st_integrals._integrate(np.array([-5., 0., 2., -9.]),
                                    np.array([3., 3., 5., -1.]), .01, np.inf, 0.)
    np.testing.assert_allclose(result, np.log([301., 301., 5.01 / 2.01, 1.]), atol=1e-12)


def test_constant_background_reconstruction():
    radius = 6378.1
    area = radius**2 * np.deg2rad(8) * (np.sin(np.deg2rad(37)) - np.sin(np.deg2rad(32)))
    base = SimpleNamespace(
        m=np.array([3., 3.]), t=np.array([0., 2.]), la=np.array([34., 34.]),
        lo=np.array([-117., -117.]), area=area, fin=np.ones(2),
        rate=lambda *args: (np.array([1 / area]),),
        cum=lambda edges: (np.zeros(len(edges)),),
        expected_region=np.diff,
    )
    theta = dict(log10_mu=-np.log10(area), log10_k0=-400., a=1., log10_d=0.,
                 gamma=1., log10_c=0., log10_tau=0., omega=1., rho=1.)
    target = pd.DataFrame(dict(time_days=[4020.], x=[0.], y=[0.], loglam_ts=[-1.],
                               intlam=[1.]), index=[1])
    test = pd.DataFrame(dict(is_target=[True, False], ev=[1, -1], t=[2., 1.], L=[3., 3.]))
    paths = pd.DataFrame(dict(v510_previous_mass=[0.], v510=[1.]))
    result = st_integrals.check(base, target, test, np.array([1., 4.]), np.array([2., 2.]),
                                paths, {}, dict(theta=theta, m_ref=3.))
    expected = np.log(2 * (radius / 6371.)**2 / area) - 6.
    np.testing.assert_allclose(result["model_ll"], expected, atol=1e-12)
    np.testing.assert_allclose(result["gain"], np.exp(expected + 2.), atol=1e-12)
