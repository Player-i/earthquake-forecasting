import unittest
from decimal import Decimal as D
from forecast_v596.prepare import (parse_nodes,parse_native,event_key,calibration_count,
                                    mask_from_rates,native_fingerprint,MCOUNT)
def mock_model(rate="1",flag="1",upper="10",cell=(1798,-420)):
    x,y=cell
    return "".join(f"{D(x)/10} {D(x+1)/10} {D(y)/10} {D(y+1)/10} 0 40 {D('4.95')+D(k)/10} {D('4.95')+D(k+1)/10 if k<MCOUNT-1 else upper} {rate} {flag}\n" for k in range(MCOUNT)).encode()
def cat(ids):
    hdr="\t".join(f"col{i}" for i in range(14))
    rr=[]
    for ident,t,lat,lon,depth,mag in ids:
        q=["0"]*14
        q[0]=ident;q[1]=t;q[2]=lat;q[3]=lon;q[11]=mag;q[13]=depth
        rr.append("\t".join(q))
    return (hdr+"\n"+"\n".join(rr)+"\n").encode()
class TestNative(unittest.TestCase):
    def test_geometry_mask_matches(self):
        cells=parse_nodes(b"179.85 -41.95\n")
        self.assertEqual(cells,{(1798,-420)})
        rates,terminal=parse_native(mock_model(),cells)
        self.assertEqual(len(rates),41)
        self.assertEqual(terminal,D("10"))
        self.assertEqual(mask_from_rates(rates),cells)
        self.assertEqual(native_fingerprint(rates),native_fingerprint(dict(reversed(list(rates.items())))))
    def test_antimeridian(self):
        cells=parse_nodes(b"-179.95 -41.95\n")
        self.assertEqual(cells,{(1800,-420)})
        self.assertEqual(event_key("-179.99","-41.99","39.999","4.95",cells),(1800,-420,0))
        self.assertEqual(event_key("180.01","-41.99","0","11.0",cells),(1800,-420,40))
        self.assertIsNone(event_key("180.10","-41.99","0","5",cells))
        self.assertIsNone(event_key("180.01","-41.99","40","5",cells))
        self.assertIsNone(event_key("180.01","-41.99","0","4.949999",cells))
    def test_reject_wrong_support(self):
        c={(1798,-420)}
        for invalid in (mock_model(flag="0"),mock_model(upper="8.95"),mock_model(rate="-1"),
                        mock_model()+mock_model(),mock_model().splitlines()[0]+b"\n"):
            with self.subTest(size=len(invalid)),self.assertRaises(ValueError):parse_native(invalid,c)
    def test_calibration_exact_window(self):
        c={(1798,-420)}
        z=cat([("old","20131231235959","-41.99","179.8","10","5"),
               ("one","20140101000000","-41.99","179.8","10","5"),
               ("deep","20190101000000","-41.99","179.8","40","5"),
               ("last","20211231235959","-41.99","179.8","0","4.95"),
               ("new","20220101000000","-41.99","179.8","0","5")])
        self.assertEqual(calibration_count(z,c),2)
        with self.assertRaises(ValueError):calibration_count(cat([("same","20140101000000","-41.99","179.8","0","5")]*2),c)

if __name__=="__main__":unittest.main()
