"""Synthetic checks for the optimizer and forecast information cutoffs."""
import numpy as np
import pandas as pd

from limits.features import DAY, extract
from limits.optimize import certificate, log_rate_loss, solve
from limits.point import POOL, context, replay


def test_simplex_projection_and_gap():
    # Projection subtracts 0.2 from each active coordinate.
    def objective(w):
        diff = w - np.array([0.8, 0.6, -0.2])
        return 0.5 * (diff @ diff), diff

    start = np.array([0., 0., 1.])
    optimum = np.array([0.6, 0.4, 0.])
    w, trace = solve(objective, start, tol=1e-10)
    np.testing.assert_allclose(w, optimum, atol=1e-9, rtol=0)
    assert np.all(w >= 0.) and abs(w.sum() - 1.) < 1e-14
    assert np.isclose(trace[0][1], 2.)
    value, grad = objective(w)
    assert trace[-1] == (value, certificate(w, grad))
    assert value - objective(optimum)[0] <= trace[-1][1] + 1e-14
    assert 0. <= trace[-1][1] <= 1e-10


def test_log_rate_gradient():
    objective = log_rate_loss(
        np.array([[0.1, 2., 0.8], [3., 1., 0.2]]),
        np.array([0.1, 1., 2.]), 0.15, np.array([1., 0., 0.]), 7.,
    )
    w = np.array([0.2, 0.5, 0.3])
    h = 1e-6
    numerical = [(objective(w + h*d)[0] - objective(w - h*d)[0]) / (2*h)
                 for d in np.eye(3)]
    np.testing.assert_allclose(objective(w)[1], numerical, atol=1e-9, rtol=0)


def test_features_observation_window_and_distance():
    seed = pd.DataFrame([dict(ms_time=0, lat=0., lon=0., mag=5., depth=10.,
                              radius=30., n3=2)])
    events = pd.DataFrame(
        [(-730*DAY, 0., 3.6), (-20*DAY, 0., 3.1), (-3*DAY, 1.5, 3.7),
         (1, 0., 3.2), (2*DAY, 0., 4.2)],
        columns=['t', 'lon', 'mag'],
    ).assign(lat=0., depth=10.)
    excluded = pd.DataFrame(
        [(-730*DAY-1, 0.), (-DAY, 4.), (0, 0.), (DAY, 0.5), (2*DAY+1, 0.)],
        columns=['t', 'lon'],
    ).assign(lat=0., depth=10., mag=7.)
    clean = extract(events, seed)
    extra = extract(pd.concat([events, excluded]).sort_values('t'), seed)
    pd.testing.assert_frame_equal(clean, extra, check_exact=True)
    assert clean.loc[0, 'locGap'] == 20
    assert clean.loc[0, 'areaGap'] == 3
    assert clean.loc[0, 'locCapture'] == 15/22
    assert clean.loc[0, 'relTail'] == 2/5


def test_context_only_uses_prior_two_years():
    t = np.array([269., 270., 635., 970., 999., 1000., 1001.])
    m = np.array([8., 3.8, 4., 3.6, 3., 7., 8.])
    args = (1000., 3., 3.5, (10, 2.))
    ctx = context(t, m, *args)
    assert ctx == context(t[1:5], m[1:5], *args)
    assert ctx['quiet'] == 30.
    assert (ctx['small30'], ctx['high30']) == (2, 1)
    assert (ctx['small365'], ctx['high365']) == (3, 2)
    assert np.isclose(ctx['shift'], 15/22 - 14/22)


def _synthetic_replay(changed):
    blocks, targets = [], []
    for i in range(4):
        start = 30. * i
        # In one history, block 1 is empty. In the other it favors calibration.
        n = [1, 4 if changed else 0, 1, 0][i]
        rates = dict(v3=0.01 if i == 1 else 1., calibrated=1., etas=1.)
        for j in range(n):
            targets.append(dict(block=i, t=start+j, **rates))
        for model, rate in rates.items():
            expected = 3. if changed and i == 1 and model == 'v3' else 1.
            blocks.append(dict(block=i, start=start, end=start+30., model=model,
                               n=n, reward=n*np.log(rate), expected=expected,
                               expected_1=expected/2, expected_2=expected/2))
    observations = pd.DataFrame(targets)
    raw = observations[['t']].assign(m=3.5)
    return replay('SCEDC_30', 3., pd.DataFrame(blocks), observations, raw, (8, 1.))


def test_replay_commits_before_current_block():
    quiet = _synthetic_replay(False)
    active = _synthetic_replay(True)
    decisions = ['coef_v3', 'coef_calibrated'] + ['w_'+name for name in POOL]
    pd.testing.assert_frame_equal(quiet.loc[:1, decisions], active.loc[:1, decisions],
                                  check_exact=True)
    assert quiet.history_n.tolist() == [0, 1, 1, 2]
    assert active.history_n.tolist() == [0, 1, 5, 6]
    assert active.loc[2, 'coef_calibrated'] > quiet.loc[2, 'coef_calibrated']
