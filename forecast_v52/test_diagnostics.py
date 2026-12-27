import numpy as np
import pandas as pd

from .diagnostics import attribute, strata
from .evaluate import ARMS


def test_new_cell_ties_and_additive_contributions():
    data = dict(name="SCEDC_20", t=np.array([1., 1., 2.]),
                la=np.array([34., 34., 34.]), lo=np.array([-117., -117., -116.]))
    frame = pd.DataFrame(dict(t=[1., 1., 2., 1.01, 1.0001], la=34.,
                              lo=[-117., -117., -116., -117., -115.],
                              is_target=[True]*3 + [False]*2, L=.5))
    split = strata(data, frame)
    np.testing.assert_array_equal(split["occupancy"]["previous"], [0, 0, 0, 1, 0])
    np.testing.assert_array_equal(split["regional_lag"]["under_1m"], [0, 0, 0, 0, 1])
    values = {k: np.ones(5) for k in ARMS}
    values["v52"] *= 2.
    table = attribute(data, frame, values)
    data = table.query("model == 'v52' and reference == 'v3'")
    np.testing.assert_allclose(data.groupby("partition").nats_per_all_events.sum(), np.log(2) - 1/3)
    assert data.query("group == 'previous'").iloc[0].nats_per_all_events < 0
