import math
import unittest
from forecast_v576.run import DAYS,daily,rates_bounds,summary,inside,recount_original,recount_membership,START,validate_header,MAGS
class TestV576(unittest.TestCase):
    def test_scalar_formula_bounds_and_identity(self):
        lo,mid,hi=daily(3,.2)
        self.assertLess(lo,mid);self.assertLess(mid,hi)
        self.assertAlmostEqual(mid,3*math.log(.95)+.05*.2)
        self.assertEqual(daily(3,.2,1),(0.,0.,0.))
        with self.assertRaises(ValueError): daily(1,0.)
        with self.assertRaises(ValueError): daily(1,.2,.90)
    def test_rate_rounding_bounds(self):
        lo,hi=rates_bounds(1.2345)
        self.assertLess(lo,1.23445);self.assertGreater(hi,1.23455)
        self.assertEqual(rates_bounds(0)[0],0)
    def test_zero_counts_and_missing_mask(self):
        totals={i:.3 for i in DAYS};counts=dict.fromkeys(range(90),0)
        s=summary(counts,totals)
        self.assertEqual(s["available_days"],85)
        self.assertEqual(s["n_bootstrap_zero_report"],10000)
        self.assertIsNone(s["per_report"])
        self.assertAlmostEqual(s["per_day"]["gain"],math.exp(.015))
        self.assertFalse(s["gate_1_30"])
        with self.assertRaises(ValueError):summary(counts,totals|{0:.2})
    def test_target_filters(self):
        t=int(START.timestamp()*1000)
        catalog={"catalog":[["a",t,30.01,-119.99,1,3.95],["b",t+86400000,30,-120,29.9,4],
                  ["c",t,30.01,-119.99,30,4],["d",t,30.01,-119.99,1,3.94],["e",t,30.1,-119.99,1,4],["f",t,30.01,-119.99,1,9.05]]}
        a=recount_original(catalog,{(-1200,300)})
        test={"testing":{"id":["a","b"],"t":[t,t+86400000],"lat":[30.01,30.],"lon":[-119.99,-120.],"depth":[1,29.9],"mag":[3.95,4],"w":[[0],[1]],"n":2,
                         "filters":{"region":"california_relm_region","mag_min":3.95,"mag_max":8.95,"depth_min":0,"depth_max":30}}}
        self.assertEqual(a,recount_membership(test))
        self.assertEqual(len(a[0]),1);self.assertEqual(len(a[1]),1)
        self.assertFalse(inside(-119.9,30.1,{(-1200,300)}))
    def test_header_guards(self):
        h={"model":"m0","window":"w3","mags":MAGS,"n_cells":7682,"grid":"region","data":"forecasts/m0_w3.bin","totals":[.3]+[0.]*50,"vmin":-12.,"vmax":-1.}
        self.assertEqual(validate_header(h,3),.3);h["grid"]="other"
        with self.assertRaises(ValueError):validate_header(h,3)
if __name__=="__main__":unittest.main()
