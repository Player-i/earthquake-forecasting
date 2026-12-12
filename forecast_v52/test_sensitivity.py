import numpy as np
import pytest

from .queries import snap
from tools.check_v52_ties import lower


@pytest.mark.parametrize("step", [.001, .0001])
def test_tie_reversal_changes_only_boundary_reports(step):
    for anchor in (-117., 33.):
        x = anchor + step * np.array([-.51, -.5, -.49, 0, .49, .5, .51])
        np.testing.assert_allclose((snap(x, step) - lower(x, step)) / step, [0, 1, 0, 0, 0, 1, 0])
