"""Offline integrity checks for ETAS training windows, inputs and stored estimates."""
import json

import numpy as np
import pandas as pd
import pytest

from stockman import catalog, fit


def test_training_frame_preserves_auxiliary_and_excludes_future():
    end = "2005-01-01"
    t = catalog.day(end)
    x = pd.DataFrame(dict(t=[0., 2., t-1/86400000, t, t+1.],
                          la=35., lo=-116., m=[4., 2.4, 2.5, 5., 7.]))
    frame = fit.training_frame(x, 2.5, end)
    assert frame.magnitude.tolist() == [4., 2.5]
    assert frame.time.tolist() == [pd.Timestamp("1981-01-01"),
                                   pd.Timestamp("2004-12-31 23:59:59.999")]
    with pytest.raises(ValueError, match="unsorted"):
        fit.training_frame(x.iloc[::-1], 2.5, end)


def test_prevent_unplanned_fitting_windows():
    with pytest.raises(ValueError):
        fit.run(30, 2020)
    with pytest.raises(ValueError):
        fit.run(15, 2005)


@pytest.mark.parametrize("year,counts", [(2005, (7698, 28416, 81433, 722)),
                                        (2014, (11154, 38433, 104917, 1082))])
def test_saved_fits_have_identical_target_sets(year, counts):
    for cut, n_aux, n_fit in zip((30, 25, 20), (1272, 4788, 12373), counts[:3], strict=True):
        row = json.loads((fit.OUT / f"{cut}_{year}.json").read_text())
        assert row["start"] == "1985-01-01"
        assert row["end"] == f"{year}-01-01"
        assert row["config_sha256"] == fit.CONFIG_SHA[cut]
        assert row["cut"] == cut/10
        assert row["m_ref"] == pytest.approx(cut/10 - .05)
        assert (row["n_aux"], row["n_train"]) == (n_aux, n_fit)
        assert (row["n_m3"], row["n_m4"]) == (counts[0], counts[-1])
        assert 0 <= row["convergence"] < .001 and row["iterations"] > 0
        assert row["theta"]["log10_iota"] is None
        assert all(np.isfinite(row["theta"][k]) for k in fit.ef.PARAMS if k != "log10_iota")
