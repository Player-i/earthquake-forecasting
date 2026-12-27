from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forecast_v510 import run, verify


def test_completed_blocks_only_and_quiet_period():
    np.testing.assert_allclose(run.scales([0, 10], [20, 10]), [1., 200/220, 210/230])
    np.testing.assert_array_equal(run.scales([0, 5000], [500, 1]), [1., .6, 1.5])
    with pytest.raises(ValueError):
        run.scales([3], [0])


def test_changes_to_last_block_leave_its_own_forecast_unchanged():
    def forecast(last, multiplier):
        base = SimpleNamespace(t=np.array([-1., 0., 0., 30., last, 60., 61.]))
        samples = {key: pd.DataFrame(dict(t=[5., 40.], block=[0, 1], L=[5., 6.],
                                          is_target=False)) for key in run.SEEDS}
        values = {k: np.array([1., multiplier]) for k in samples}
        return run.state("task", base, np.array([0., 30., 60.]), samples, values)

    a, b = forecast(59., 1.), forecast(60., 9.)
    np.testing.assert_array_equal(a.previous_n, [0, 2, 2])
    np.testing.assert_array_equal(b.previous_n, [0, 2, 1])
    for key in run.SEEDS:
        np.testing.assert_array_equal(a[key][:2], b[key][:2])
        assert a[key][2] != b[key][2]


def test_reconcile_scale_scores_and_detect_misalignment():
    blocks = pd.DataFrame(dict(start=[0., 30.], events=[1, 0], v54=[-1., -3.]))
    blocks["down"] = blocks.v54 + blocks.events*np.log(.95) + .05*np.array([2., 3.])
    state = pd.DataFrame(dict(start=blocks.start, previous_n=[0, 1]))
    for key in run.SEEDS:
        state[key+"_previous_mass"] = [0., 4.]
        state[key] = [1., 201/204]
        blocks[key] = blocks.v54 - (state[key]-1.)*np.array([2., 3.])
    verify.check_paths(blocks, state)
    blocks.loc[1, "v510"] += .01
    with pytest.raises(AssertionError):
        verify.check_paths(blocks, state)


def test_published_forecasts_and_both_update_paths():
    result = verify.check(run.panel.ROOT / "results")
    assert len(result["blocks"]) == 222
    assert len(result["summary"]) == 18
