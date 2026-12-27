import pandas as pd
import numpy as np
import pytest
from forecast_v523.cohort import DAY
from forecast_v547.panel import connected


def test_overlaps_and_repeated_sequences():
    f = pd.DataFrame(dict(event=["a","a","b","b","c","d"],lat=0.,lon=0.,radius=1.,
                          t0=[0,42,43,85,100,130]),index=[5,1,3,8,9,7])
    f.t0 *= DAY
    f["t1"] = f.t0+30*DAY
    np.testing.assert_array_equal(connected(f),[0,0,0,0,0,5])
    with pytest.raises(ValueError):
        connected(f.assign(event=None))
