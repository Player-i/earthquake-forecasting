"""Check the static mixture bounds using synthetic event and control panels."""
import numpy as np
import pandas as pd
import pytest

from forecast_v56.bound import ARMS, certificate


def _panel(matrix, target, weights):
    frame = pd.DataFrame({"is_target": np.array(target, dtype=bool), "L": weights})
    mult = dict(zip(ARMS, np.array(matrix, dtype=float).T))
    mult["v54"] = np.mean(matrix, axis=1)
    return frame, mult


def test_single_event_curvature_and_scale():
    # The first arm has multiplier 3.5x, the other five 0.5x on the event.
    f, m = _panel([[7] + [1]*5, [1]*6], [1, 0], [np.nan, .5])
    out = certificate(f, m)
    assert list(out) == [*ARMS, "bound_gain", "curved_gain"]
    np.testing.assert_allclose([out[k] for k in ARMS], [2.5] + [-.5]*5)
    assert out["bound_gain"] == pytest.approx(np.exp(2.5))
    assert out["curved_gain"] == pytest.approx(np.exp(2.5 - 2.5**2 / 7))
    assert 3.5 <= out["curved_gain"] < out["bound_gain"]


def test_charge_uses_controls_only_and_can_be_tight():
    f, m = _panel([[1]*6, [2, 1, 1, 1, 1, 1], [3]*6, [1]*6],
                  [1, 0, 0, 1], [1e8, .6, .3, 0])
    out = certificate(f, m)
    np.testing.assert_allclose([out[k] for k in ARMS], [-.25] + [.05]*5)
    assert out["bound_gain"] == pytest.approx(np.exp(.05))
    assert out["curved_gain"] == pytest.approx(out["bound_gain"])
    m.pop("v54")
    assert certificate(f, m) == out


def test_random_mixtures_and_vertices_satisfy_both_bounds():
    rng = np.random.default_rng(562)
    for _ in range(12):
        matrix = np.exp(rng.normal(size=(50, 6)))
        target = np.arange(len(matrix)) % 3 == 0
        L = rng.uniform(.1, .5, len(matrix))
        f, m = _panel(matrix, target, L)
        out = certificate(f, m)
        d = np.array([out[k] for k in ARMS])
        assert d.sum() == pytest.approx(0., abs=1e-12)
        w = np.vstack([np.eye(6), np.full(6, 1/6), rng.dirichlet(np.ones(6), 150)])
        candidate = matrix @ w.T
        ref = m["v54"][:, None]
        scores = (np.log(candidate[target] / ref[target]).sum(axis=0)
                  - L[~target] @ (candidate - ref)[~target]) / target.sum()
        assert np.all(scores <= w @ d + 1e-12)
        assert scores.max() <= np.log(out["curved_gain"]) + 1e-12
        assert 1 - 1e-12 <= out["curved_gain"] <= out["bound_gain"]


def test_identical_arms_and_invalid_inputs():
    f, m = _panel([[1]*6, [2]*6], [1, 0], [0, .5])
    out = certificate(f, m)
    assert out["curved_gain"] == out["bound_gain"] == 1.
    for bad in (dict(m, v54=[1, 3]), dict(m, context=[0, 1]), dict(m, recovery=[1]), {}):
        with pytest.raises(ValueError):
            certificate(f, bad)
    for bad in (f.assign(is_target=False), f.assign(is_target=True), f.assign(L=np.nan)):
        with pytest.raises(ValueError):
            certificate(bad, m)
