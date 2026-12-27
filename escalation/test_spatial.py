"""Synthetic checks of the frozen spatial model without verification inputs."""
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from escalation import spatial as s
from oaf import transfer


def _issue(**kwargs):
    row = dict(id="synthetic", ms_time=1704067200000, age=2., start=2.02,
               lat=34., lon=-117., reg_lat=34., reg_lon=-117., radius=10.,
               min_depth=-5., max_depth=700., mag=5.1,
               n3=2, n4=1, n5=0, n6=0, n7=0)
    return {**row, **kwargs}


def test_tail_and_gap_recursion():
    # Independently sum the geometric mark probabilities above M4.
    z = np.exp(-transfer.FIT["beta"]/10)
    q = transfer.Q * (z**np.array([0, 10, 20]) - z**51) / (1 - z**51)
    np.testing.assert_allclose(s.TAIL, q)
    # Constant rate independent of mark. Compare against scalar equations
    # allowing all further generations within a single week and gap bin.
    amp = np.full_like(s.MARKS, .4)
    k = np.array([[.5]])
    week = s._solve(k, amp, s.TAIL, s.BELOW)
    gap = s._solve(k, amp, 0., np.broadcast_to(s.PM, s.BELOW.shape), week)
    for i, tail in enumerate(q):
        w = brentq(lambda p: p - (1 - (1-tail)*np.exp(-.2*p)), 0., 1.)
        g = brentq(lambda p: p - (1 - np.exp(-.4*(w+.5*p))), 0., 1.)
        np.testing.assert_allclose([week[0, i], gap[0, i]], [w, g], atol=1e-12)


def _reference4(r, histories):
    """Single-history disk calculations and original M4 recursion."""
    edges = np.r_[np.linspace(r.age, r.start, 6, endpoint=False),
                  np.linspace(r.start, r.start + 7, 57)]
    mass = []
    for t, x, y, m in histories:
        b = transfer.base(r, t, x, y, m)
        integral = np.diff(b.I(edges[:, None] - (t - t[0])), axis=0)
        mass.append(integral @ b.ASR + np.diff(edges)*b.bg_day_R)
    hit = transfer.branch(b, r, edges, 6)
    ones = np.ones(len(mass)*len(hit))
    return transfer.forecast(np.array(mass), hit, ones, ones)[0][1]


def test_exact_cutoff_and_old_m4():
    row = _issue()
    f = pd.DataFrame([row])
    h = pd.DataFrame(dict(id=row["id"], ms=[1, 1000, 2*s.DAY],
                          mag=[2.94, 4.3, 2.95], r=[.2, .4, 1.]))
    p = s.global_probs(f, h)
    ref = _reference4(SimpleNamespace(**row), [(np.array([0., 1000/s.DAY, 2.]),
                      np.array([0., 4., 10.]), np.zeros(3), np.array([5.1, 4.3, 2.95]))])
    assert p.e4[0] == pytest.approx(ref, abs=1e-11)
    assert 0 < p.e6[0] < p.e5[0] < p.e4[0] < 1
    with pytest.raises(ValueError, match="48-hour"):
        s.global_probs(f, h.assign(ms=h.ms + 1))


def test_issued_probability_averaging_and_row_invariance():
    row = _issue(lon=179.98, reg_lon=-179.97, age=1.98)
    f = pd.DataFrame([row, _issue(id="empty", n3=0, n4=0, start=2.)])
    p = s.issued_probs(f)
    pd.testing.assert_frame_equal(p, s.issued_probs(f.iloc[::-1]).iloc[::-1].reset_index(drop=True),
                                  check_exact=True)
    r = SimpleNamespace(**row)
    seed = int(sha256(f"{s.SEED}/{r.id}".encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    ref = _reference4(r, [transfer.history(r, rng) for _ in range(s.HISTORIES)])
    assert p.e4[0] == pytest.approx(ref, abs=1e-11)
    empty = pd.DataFrame(columns=["id", "ms", "mag", "r"])
    exact = s.global_probs(f.iloc[[1]], empty)
    np.testing.assert_allclose(p.iloc[1, 1:].to_numpy(float),
                               exact.iloc[0, 1:].to_numpy(float), atol=1e-12)
    with pytest.raises(ValueError, match="counts"):
        s.issued_probs(f.assign(n5=3))
