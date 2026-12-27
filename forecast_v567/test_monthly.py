"""Geographic and calendar-boundary tests for monthly exclusion."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path

import pandas as pd
import pytest

spec = spec_from_file_location("monthly", Path(__file__).with_name("monthly.py"))
monthly = module_from_spec(spec)
spec.loader.exec_module(monthly)


def test_monthly_half_open_circle():
    def row(start, lon):
        return dict(t0=start,t1=start+10,reg_lat=0,reg_lon=lon,reg_radius=10)
    prior = pd.DataFrame([row(0,179.99)])
    choices = pd.DataFrame([row(10,-179.99),row(9,-179.99),row(9,179),row(-10,179.99)])
    assert monthly.collisions(choices,prior).tolist()==[False, True, False, False]


@pytest.mark.skipif(not os.getenv("OAF_ARCHIVE"),reason="requires pinned metadata")
def test_monthly_pinned():
    result = monthly.run(Path(os.environ["OAF_ARCHIVE"]))
    assert result["all_windows"] == dict(windows=5019,sequences=152,short=2670,unaccounted=0)
    assert result["autumn"] == dict(windows=434,sequences=69,short=220,unaccounted=0)
    assert result["october"] == dict(windows=292,sequences=69,short=144,unaccounted=0)
