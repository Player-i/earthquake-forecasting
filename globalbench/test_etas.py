"""Synthetic checks for conditional ETAS. No catalog files are required."""
import json

import numpy as np
from scipy.integrate import quad
from scipy.optimize import approx_fprime

from globalbench import etas


def _row():
    return dict(mag=5.8, start=2.04, obs=np.array([[.3, 4.], [2., 3.5]]))


def test_poisson_no_triggering():
    rows = [dict(_row(), start=2.+d) for d in [0., .000001, .04, .042]]
    info = dict(mu=.7, n=0., c=.05, p=1.3, alpha=.8, b=.92)
    for cut in (1.95, 2.45, 2.95):
        q = 10**(-info["b"]*(3.95-cut))
        np.testing.assert_allclose(etas._predict(rows, cut, info),
                                   -np.expm1(-7*info["mu"]*q), atol=1e-13)


def test_gap_and_cascade_series():
    """Independent expansion of the log no-hit probability up to order n²."""
    row = dict(_row(), obs=np.array([[2., 3.5]]))
    info = dict(mu=0., n=0., c=.04, p=1.6, alpha=0., b=1.)
    d, T, q = .04, 7.04, .1

    def g(t):
        return .6/.04*(1+t/.04)**(-1.6)

    def G(t):
        return 1-(1+t/.04)**(-.6)

    # A history source may produce a direct hit, a gap event of any
    # magnitude leading to a hit, or an in-week subthreshold parent.
    A = B = 0.
    for age in (0., 2.):
        A += q*(G(age+T)-G(age+d))
        B += q*quad(lambda s: g(age+s)*(G(T-s)-G(d-s)), 0., d)[0]
        B += q*(1-q)*quad(lambda s: g(age+s)*G(T-s), d, T)[0]

    def log_void(n):
        p = etas._predict([row], 2.95, dict(info, n=n))[0]
        return -np.log1p(-p)

    h = 1e-4
    one, two = log_void(h), log_void(2*h)
    np.testing.assert_allclose((4*one-two)/(2*h), A, rtol=1e-6)
    np.testing.assert_allclose((two-2*one)/(2*h*h), B, rtol=.002)


def test_conditional_gradient_with_ties_and_subsampling():
    a = np.array([[4., 4.3], [2.01, 3.], [2.01, 3.2], [6.5, 3.7]])
    rows = [dict(_row(), after=a), dict(_row(), after=np.empty((0, 2)))]
    theta = np.array([-3., -.3, .8, -4., -2.])
    for budget in (100, 5):
        data, diag = etas._prepare(rows, 2.95, budget=budget)
        assert diag["pairs_total"] == 3+3+5+6
        assert diag["events"] == data[-2].sum() == 4
        assert (data[2] > 0.).all()
        finite = approx_fprime(theta, lambda v: etas._loss(v, data)[0], 1e-7)
        np.testing.assert_allclose(etas._loss(theta, data)[1], finite,
                                   atol=2e-5, rtol=2e-5)


def test_forecast_is_conditioned_on_history_only():
    row = _row()
    train = [dict(row, after=np.array([[3., 4.3], [2.02, 3.1], [5., 3.6]])),
             dict(row, after=np.empty((0, 2)))]
    # A hypothetical test outcome must never affect the fit or forecast.
    p, diag = etas.forecast(train, [row, dict(row, after=object())], 2.95)
    assert 0 < p[0] == p[1] < 1
    assert 0 < diag["n"] < 1
    json.dumps(diag, allow_nan=False)


def test_grid_refinement_with_high_productivity():
    rows = [dict(_row(), start=2.+d) for d in [1.e-5, .01, .041]]
    info = dict(mu=.05, n=.91, c=.001, p=1.2, alpha=.83, b=.95)
    p = etas._predict(rows, 2.95, info)
    refined = etas._predict(rows, 2.95, info, steps=3072, gap_steps=192)
    np.testing.assert_allclose(p, refined, atol=2e-4, rtol=0)


def test_full_likelihood_against_direct_integration():
    row = dict(_row(), after=np.array([[2.02, 4.], [4., 3.5], [6.1, 3.]]))
    cut, mu, n, alpha, c, q = 2.95, .13, .62, .7, .02, .2
    data, info = etas._prepare([row], cut)
    b = info["b"]
    # Analytic expectation of capped Gutenberg-Richter productivity.
    norm = 1+alpha/(b-alpha)*(1-10**((alpha-b)*(7.5-cut)))
    events = np.vstack(([0., row["mag"]], row["obs"], row["after"]))

    def rate(t):
        return mu+sum(n*10**(alpha*(m-cut))/norm*q/c*(1+(t-s)/c)**(-1-q)
                      for s, m in events if s < t)

    times = row["after"][:, 0]
    loss = quad(rate, 2., row["start"]+7, points=times)[0]
    loss -= sum(np.log(rate(t)) for t in times)
    theta = np.array([np.log(mu), np.log(n), alpha, np.log(c), np.log(q)])
    np.testing.assert_allclose(etas._loss(theta, data)[0], loss, rtol=1e-10)
