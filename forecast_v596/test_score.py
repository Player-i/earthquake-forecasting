import math,unittest
from collections import Counter
from forecast_v596.score import *
class TestScore(unittest.TestCase):
    def test_mixture_identity_and_integration(self):
        p={(1,2,3):.3,(1,2,4):.7}
        r=score_day(p,Counter({(1,2,3):2}),.4)
        self.assertAlmostEqual(r["joint"], -.4 + 2*math.log(.12)-math.lgamma(3))
        self.assertAlmostEqual(r["joint"],r["spatial"]+r["conditional_magnitude"])
        self.assertEqual(mixture(p,p),p)
        with self.assertRaises(ValueError):score_day(p,Counter({(1,2,5):1}),.1)
    def test_paired_and_quiet(self):
        p={(1,2,3):.3,(1,2,4):.7};q={(1,2,3):.8,(1,2,4):.2}
        days=[Counter() for _ in range(NDAYS)]
        days[0]=Counter({(1,2,3):1});days[15]=Counter({(1,2,4):1})
        x=calculate(p,q,days,20)
        self.assertEqual(x["reports"],2)
        for r in x["mixture_vs"].values():
            self.assertAlmostEqual(r["count_delta_nats"],0)
            self.assertAlmostEqual(r["quiet_day_delta_nats"],0)
            self.assertAlmostEqual(r["spatial_delta_nats"],0)
        self.assertFalse(x["diagnostic_1_30_gate"])
