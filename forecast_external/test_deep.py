"""Closed forms and independent quadrature for the regional Deep-STPP scorer."""
import math

import numpy as np
import pytest
from scipy.integrate import quad

from .deep_likelihood import block_scores, calibrated, integral, rectangle_logmass


def test_gaussian_tail_and_exponential_integral():
    # A direct difference of CDFs at +12 standard deviations rounds to zero.
    lo, hi = np.array([12., -1.]), np.array([12.1, .25])
    def pdf(x):
        return math.exp(-x*x/2)/math.sqrt(2*math.pi)
    truth = math.prod(quad(pdf,a,b)[0] for a,b in zip(lo,hi))
    got = rectangle_logmass(lo,hi,np.zeros(2),np.ones(2))
    assert got == pytest.approx(math.log(truth), abs=1.e-11)
    b = np.array([-2., -1.e-12, 0., 1.e-16, 2.])
    target = [quad(lambda u: math.exp(-x*u),0.,.31)[0] for x in b]
    np.testing.assert_allclose(integral(b, .31), target, atol=1.e-14)


def constant_case():
    return dict(t=np.array([-1., .5, 1., 2.25]), edges=np.arange(4.),
                cells=np.full((3,2), .5), step=1.,
                bounds=np.array([[0.,0.],[1.,1.]]),
                origin=np.zeros(3), scale=np.array([1.,1.,2.]),
                age=np.zeros((4,1)), weight=np.array([[1.],[2.],[5.],[10.]]),
                decay=np.zeros((4,1)), means=np.full((4,1,2),.5),
                precision=np.ones((4,1,2)))


def test_left_history_right_tail_and_event_at_edge():
    data = constant_case()
    n, log_rate, exposure = block_scores(**data)
    prob = math.erf(.5/math.sqrt(2))**2
    np.testing.assert_array_equal(n, [1,1,1])
    np.testing.assert_allclose(log_rate, np.log(np.array([1.,2.,5.])*prob/2))
    np.testing.assert_allclose(exposure, np.array([1.5,5.,8.75])*prob/2)
    # Changing a future state cannot affect earlier scores.
    data['weight'][-1] *= 2.
    _, log_q, exposure_q = block_scores(**data)
    np.testing.assert_array_equal(log_rate,log_q)
    np.testing.assert_array_equal(exposure[:-1],exposure_q[:-1])
    assert exposure_q[-1] > exposure[-1]


def test_clipped_cell_and_nonzero_decay():
    data = constant_case()
    data['cells'][0] = [0.,1.]
    data['decay'][...] = .23
    data['age'][...] = .5
    _, log_rate, exposure = block_scores(**data)
    prob = math.erf(.5/math.sqrt(2))**2
    clipped = prob/4.  # Cell has one quarter of the symmetric regional mass.
    rate = clipped * math.exp(-.23*(.5+1.5/2))/2
    assert log_rate[0] == pytest.approx(math.log(rate), abs=1.e-12)
    target = (quad(lambda t: prob/2 * math.exp(-.23*(.5+(t+1.)/2)),0.,.5)[0]
              + quad(lambda t: prob * math.exp(-.23*(.5+(t-.5)/2)),.5,1.)[0])
    assert exposure[0] == pytest.approx(target, abs=1.e-12)


def test_reject_ties_and_empty_cells():
    data = constant_case()
    data['t'][1] = data['t'][2]
    with pytest.raises(ValueError):
        block_scores(**data)
    data = constant_case()
    data['cells'][0] = [30.,30.]
    with pytest.raises(ValueError):
        block_scores(**data)


def test_zero_reports_updates_and_carry():
    counts = np.array([1000,0,5,2])
    reward = np.array([-5000.,0.,-10.,-2.])
    mass = np.array([100.,2000.,4.,1.])
    s, updated = calibrated(counts, reward, mass)
    np.testing.assert_array_equal(s, [1.,1.5,.6,.6])
    assert updated[1] == -3000.
    s2, updated2 = calibrated(counts[:3], reward[:3], mass[:3])
    np.testing.assert_array_equal(s[:3], s2)
    np.testing.assert_array_equal(updated[:3], updated2)
