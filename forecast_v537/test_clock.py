import os
from pathlib import Path

import pandas as pd
import pytest

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked
from forecast_v536.cohort import prior
from forecast_v537.cohort import screen


@pytest.mark.skipif("OAF_ARCHIVE" not in os.environ, reason="needs pinned OAF archive")
def test_six_hours():
    data = Path(os.environ["OAF_ARCHIVE"])
    v = pd.read_csv(checked(data,"versions_qc.csv.gz"), low_memory=False)
    w = pd.read_csv(checked(data,"scored.csv.gz"),
                    usecols=["vid","kind","label","mag","above_main","t0"])
    v = v[v.event.isin(prior().event) & (v.creation_time-v.ms_time == DAY//4)]
    w = w[(w.kind=="issued") & (w.label=="1 Week") & (w.mag==3) & ~w.above_main]
    issues = v.merge(w,on="vid",validate="one_to_one")
    assert len(issues)==150
    assert (issues.update_time-issues.t0).min()==12221
    assert screen(data).empty
