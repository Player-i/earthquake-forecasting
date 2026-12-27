"""Independent identities and negative controls for the matched NKF score."""
import json

import numpy as np
import pytest
from scipy.special import ndtr

from .checkpoint import decode, encode
from .report import ROOT, report
from .score import cells, check_selection, exposure, neural, rectangle

FOLDER = ROOT/"challenge_nkf"


def gaussian(r, pdf=False):
    return r*np.exp(-.5*r*r) if pdf else -np.expm1(-.5*r*r)


def test_flux_and_cell_against_normal():
    # Centers inside, exactly on the boundary, outside and far to one side.
    lo = np.array([[-2., -1.], [0., 0.], [-100., 0.], [1., 1.], [-.05, -.06]])
    hi = np.array([[3., .4], [1., 6.], [.01, 30.], [1.1, 1.1], [.05, .06]])
    exact = (ndtr(hi)-ndtr(lo)).prod(1)
    np.testing.assert_allclose(rectangle(gaussian, lo, hi, 128), exact,
                               rtol=1.e-10, atol=1.e-11)
    np.testing.assert_allclose(cells(gaussian, lo, hi, np.zeros_like(lo), 4), exact,
                               rtol=1.e-7, atol=1.e-10)


def test_prior_only_exposure_including_quiet_tail():
    t = np.array([0., 1., 2.4, 3., 6.5, 6.75])
    e = np.array([1.5, 2., 3., 3.5, 7., 8.])
    w = np.array([.7, .2, .4, .8, .1, .35])
    f = lambda z: 1.-np.exp(-z)
    expected = []
    for a, b in zip(e[:-1], e[1:]):
        cuts = np.r_[a, t[(t>a)&(t<b)], b]
        total = 0.
        for x, y in zip(cuts[:-1], cuts[1:]):
            history = np.flatnonzero(t<=x)[-2:]
            total += w[history]@(f(y-t[history])-f(x-t[history]))
        expected.append(total)
    np.testing.assert_allclose(exposure(t, w, e, f, 2), expected, atol=1.e-13)


def test_score_derivatives():
    fit = decode(FOLDER/"weights1.json")
    for i, key in enumerate(("time", "space")):
        x = np.geomspace(.001, 25., 24)
        F = lambda z: neural(fit["weights"], key, z, fit["norm"][i])
        h = x*1.e-5
        cdf, deriv = F(x)
        np.testing.assert_allclose(deriv, (F(x+h)[0]-F(x-h)[0])/(2*h),
                                   atol=1.e-8, rtol=1.e-7)
        assert np.all(np.diff(cdf)>=0) and np.all(deriv>=0)


def test_checkpoint_round_trip_and_damage(tmp_path):
    model = decode(FOLDER/"weights1.json")
    out = tmp_path/"a.json"
    out.write_text(encode(model))
    assert decode(out) == model
    damaged = json.loads(out.read_text())
    damaged["sha256"] = "00"*32
    out.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="Corrupt"):
        decode(out)


def test_reject_wrong_selection():
    log = json.loads((FOLDER/"training.json").read_text())
    log["selected"] = log["selected"]%3+1
    with pytest.raises(ValueError, match="selection"):
        check_selection(log)


def test_three_seed_replay():
    report(FOLDER, True)
