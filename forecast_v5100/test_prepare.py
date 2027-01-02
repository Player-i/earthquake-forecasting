import csv
from pathlib import Path
import tempfile
import unittest
from forecast_v5100 import prepare
from forecast_v5100.acquire import ROLLINS_COLUMNS

ACTIVE={(1799,-400),(1800,-400)}
def row(y,**kw):
    a=dict(id=f"e{y}",eventtype="earthquake",year=y,month=1,day=1,hour=0,min=0,sec="0.1",
           lat_GN="-40",lon_GN="179.95",depth_GN="39.999",mag_GN="4.95")
    a.update(kw);return a

def fixture(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=ROLLINS_COLUMNS);w.writeheader();w.writerows(rows)
    return p

def years():return [row(y) for y in range(2014,2022)]


class CalibrationTests(unittest.TestCase):
    def test_calibration_support_and_date(self):
        rows=years()+[row(2013),row(2022),row(2014,id="wrap",lon_GN="-180",mag_GN="9.9"),
                     row(2014,id="nonquake",eventtype="quarry blast"),
                     row(2014,id="outside",lon_GN="179.89"),row(2014,id="deep",depth_GN="40"),
                     row(2014,id="small",mag_GN="4.9499")]
        with tempfile.TemporaryDirectory() as d:
            n,by,coverage=prepare.calibration_count(fixture(Path(d)/"c.csv",rows),ACTIVE)
        self.assertEqual((n,by["2014"],coverage["2014"]),(9,2,5))
    def test_bad_fields_fail(self):
        for extra,msg in [(row(2014),"duplicate"),(row(2014,id="?",eventtype=""),"event type"),
                          (row(2014,id="?",mag_GN="nan"),"non-finite"),(row(2014,id="?",sec="60"),"UTC time")]:
            with self.subTest(msg=msg), tempfile.TemporaryDirectory() as d:
                with self.assertRaisesRegex(ValueError,msg):
                    prepare.calibration_count(fixture(Path(d)/"c.csv",years()+[extra]),ACTIVE)
    def test_missing_year_fails(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"missing eligible calibration year"):
                prepare.calibration_count(fixture(Path(d)/"c.csv",years()[:-1]),ACTIVE)
