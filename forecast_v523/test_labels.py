from types import SimpleNamespace

import pandas as pd
import pytest

from forecast_v523.labels import WEEK, count_window, angle, checked


def version():
    return SimpleNamespace(event="e", all_ids='["e","alias"]', ms_id="main",
                           ms_ids='["main","original"]', reg_lat=0., reg_lon=179.99,
                           reg_radius=10., min_depth=-5., max_depth=700.)


def test_same_circle_and_window():
    def row(eid, t=0, lon=-179.99, depth=4., mag=3.95, kind="earthquake"):
        return dict(id=eid, ms=t, latitude=0., longitude=lon, depth=depth, mag=mag, type=kind,
                    q_lat=0., q_lon=179.99, q_radius=12.)
    df = pd.DataFrame([row("x", mag=2.95, depth=-5.), row("y", WEEK-1, depth=700.),
                       row("alias"), row("original"), row("main"), row("e"), row("outside", lon=179.),
                       row("prior",-1), row("later",WEEK), row("small",mag=2.949),
                       row("deep",depth=701.), row("a",kind="explosion")])
    assert angle(0.,179.99,0.,-179.99) == pytest.approx(.02)
    assert count_window(df,version(),0) == (2,1)
    assert count_window(df.assign(q_radius=9.),version(),0) is None
    assert count_window(df.assign(q_lon=175.),version(),0) is None
    assert count_window(None,version(),0) is None
    assert count_window(df.iloc[2:],version(),0) == (0,0)


def test_reject_ambiguous_id_and_vintage(tmp_path):
    df = pd.DataFrame([dict(id="x", ms=1, latitude=0., longitude=179.99, depth=2., mag=3.,
                            type="earthquake", q_lat=0., q_lon=179.99, q_radius=11.)]*2)
    with pytest.raises(ValueError, match="Ambiguous"):
        count_window(df, version(), 0)
    (tmp_path / "catalog_download.json").write_text("{}")
    with pytest.raises(ValueError, match="vintage"):
        checked(tmp_path, "catalog_download.json")
