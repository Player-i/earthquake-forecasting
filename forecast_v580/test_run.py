import math
import json
from collections import Counter
from datetime import datetime,timezone
from forecast_v580.run import point_key,mag_key,poisson,report,read_catalog,YEARS,blob_hash

def test_lattice():
    assert point_key("5.5","-1.2")== (55,-12)
    assert point_key("5.599","-1.201")== (55,-13)
    assert mag_key("4.95")==50 and mag_key("5.05")==51 and mag_key("8.95")==90 and mag_key("10")==90

def test_report_and_ablation():
    key=(55,45)
    cells={key:(5.,)+(0.,)*40}
    counts={y:Counter() for y in YEARS}
    counts[2010][(key,50)]=2
    r=report(cells,counts)
    assert r["joint_support"] and r["conditional_spatial_magnitude_delta"]==0
    assert math.isclose(r["delta_nats"],2*math.log(.95)+.05*5)
    assert math.isclose(r["joint_ll_candidate"]-r["joint_ll_baseline"],r["delta_nats"])
    assert math.isclose(r["count_ll_candidate"]-r["count_ll_baseline"],r["delta_nats"])
    assert r["zero_report_bootstrap_draws"]>0
    counts[2011][(key,51)]=1
    assert not report(cells,counts)["joint_support"]

def test_catalog_bounds():
    key=(55,45); t=int(datetime(2015,1,1,tzinfo=timezone.utc).timestamp()*1000)
    data=json.dumps({"catalog":[["a",t,4.5,5.5,1,4.95]]}).encode()
    assert read_catalog(data,{key:None})[2015][(key,50)]==1
    import unittest
    with unittest.TestCase().assertRaises(ValueError):
        read_catalog(data,{(56,45):None})
    with unittest.TestCase().assertRaises(ValueError):
        read_catalog(json.dumps({"catalog":[["a",t,4.5,5.5,-1,4.95]]}).encode(),{key:None})

def test_zero_events_and_hash():
    r=report({(55,45):(10.,)+(0.,)*40},{y:Counter() for y in YEARS})
    assert r["gain_per_report"] is None and r["zero_report_bootstrap_draws"]==10000
    assert poisson(0,0)==0 and poisson(1,0)==-math.inf
    assert blob_hash(b"")=="e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"

if __name__=="__main__":
    for k,v in sorted(globals().copy().items()):
        if k.startswith("test_"):
            v(); print("PASS",k)
