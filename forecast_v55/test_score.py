"""Check matched likelihood differences with missing targets and controls."""
import numpy as np
import pandas as pd
import pytest

from forecast_v55 import score


def example():
    frame = pd.DataFrame(dict(t=[2., .5, 1.9], is_target=[True, True, False], L=[1., 1., 2.]))
    blocks = pd.DataFrame(dict(start=[0., 1., 2., 3.], end=[1., 2., 3., 4.], events=[1, 0, 1, 0]))
    return frame, blocks


def test_empty_and_control_only_blocks():
    index = score.indices(*example())
    ref = np.array([1., 3., 4.])
    a, b = score.difference(index, 4, ref*2, ref)
    np.testing.assert_allclose(a, [np.log(2.), 0., np.log(2.), 0.])
    np.testing.assert_allclose(b, [0., 8., 0., 0.])
    np.testing.assert_array_equal(score.difference(index, 4, ref, ref), np.zeros((2, 4)))


@pytest.mark.parametrize("column,value", [("t", 4.), ("t", np.nan), ("t", -.1),
                                           ("is_target", True), ("L", 0.)])
def test_bad_inputs(column, value):
    frame, blocks = example()
    frame.loc[2, column] = value
    with pytest.raises(ValueError):
        score.indices(frame, blocks)


def test_positive_only():
    with pytest.raises(ValueError):
        score.difference(score.indices(*example()), 4, np.array([1., 0., 1.]), np.ones(3))
