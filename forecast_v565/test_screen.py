"""Release metadata only. No model, forecast probabilities or verification events."""
import os
from pathlib import Path

import pandas as pd
import pytest

from forecast_v565 import screen


def test_minimum_lead():
    last = screen.END - 30*screen.DAY - screen.LEAD
    assert screen.clock(last)
    assert not screen.clock(last+1)
    assert not screen.clock(screen.ms("2025-12-01"))
    assert screen.clock(screen.ms("2026-01-01"))


def test_exclusions_before_detail(tmp_path):
    f = dict(id="a", properties=dict(ids=",a,b,"), geometry=dict(coordinates=[-118,34.5,4]))
    assert screen.collect(f, {"b"}, tmp_path, False)[0]["status"]=="prior"
    assert screen.collect(f, set(), tmp_path, False)[0]["status"]=="protected_origin"


def test_exact_index_clock_and_unmatched(monkeypatch,tmp_path):
    start=screen.ms("2026-03-03")
    window=30*screen.DAY
    pairs=[("a","a",start-400000,start-300000), ("b","b",start-400000,start-299999),
           ("c","c",start-400000,start-300000), ("d","d",start-400000,start-300000)]
    def release(name,age):
        return dict(event=name,code=name,vid=name,source="us",has_fd=True,region_filled=False,
                    update_time=start-400000,cat_end=start-500000,creation_time=start-500000,
                    ms_time=start-500000-age,region_class="['SphRegionCircle']",
                    model_name="Reasenberg-Jones")
    v=pd.DataFrame([release("a",window),release("b",window),release("c",2*window)])
    pd.DataFrame([dict(vid=k,t0=start,t1=start+window,mag=m,above_main=False,label="1 Month",kind="issued")
                  for k in "abc" for m in (3,4)]).to_csv(tmp_path/"windows.csv",index=False)
    monkeypatch.setattr(screen,"checked",lambda *args: tmp_path/"windows.csv")
    result=screen.matched(tmp_path,v,pairs)
    assert result["five_minutes"]==["a"]
    assert result["short_months"]==2
    assert result["unmatched_pairs"][0]["event"]=="d"


@pytest.mark.skipif(not (os.getenv("OAF_ARCHIVE") and os.getenv("OAF_DIRECT_METADATA")),
                    reason="needs pinned archive and V5.65 external metadata cache")
def test_cached_screen():
    d=screen.run(Path(os.environ["OAF_ARCHIVE"]),Path(os.environ["OAF_DIRECT_METADATA"]))
    assert d["direct_pairs"]==1269 and d["matched"]["unmatched_pairs"]==[]
    assert d["matched"]["short_months"]==603 and d["matched"]["sequences"]==22
    assert d["matched"]["max_index_lead_ms"]==-33841 and d["matched"]["five_minutes"]==[]
