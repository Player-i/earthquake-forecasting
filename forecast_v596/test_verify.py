import math
import unittest
from collections import Counter
from forecast_v596.verify import independent_calculate,compare,NDAYS,NCAL
from forecast_v596 import score

class TestIndependent(unittest.TestCase):
    def test_direct_exact_ratios_and_match(self):
        k1,k2,k3=(1,2,0),(1,2,1),(3,4,0)
        p={k1:1,k2:1,k3:2};q={k1:3,k2:2,k3:1}
        rows=[Counter() for _ in range(NDAYS)]
        rows[0]={k1:2,k2:1,k3:1};rows[7]={k1:1};rows[-1]={k3:1}
        x=independent_calculate(p,q,rows,7)
        expected=(3*math.log(.375/.25)+math.log((.25+1/3)/2/.25)+2*math.log((.5+1/6)/2/.5))
        self.assertAlmostEqual(x["mixture_vs"]["PPE"]["joint_delta_nats"],expected,places=12)
        self.assertEqual(x["mixture_vs"]["PPE"]["quiet_day_delta_nats"],0.)
        self.assertEqual(x["reports"],6)
        compare(x,score.calculate(p,q,rows,7))

    def test_identity_and_zero_report_draws(self):
        k=(1,2,0)
        rows=[{} for j in range(NDAYS)]
        rows[-1]={k:2}
        x=independent_calculate({k:2},{k:2},rows,NCAL)
        self.assertEqual(x["mixture_vs"]["SUP"]["per_report_paired_95"],[1.,1.])
        self.assertGreater(x["mixture_vs"]["SUP"]["zero_report_draws"],0)
        self.assertFalse(x["advancement_gate"])
        compare(x,score.calculate({k:2},{k:2},rows,NCAL))

    def test_fail_closed(self):
        rows=[{} for j in range(NDAYS)]
        rows[0]={(1,2,0):1}
        with self.assertRaises(ValueError):
            independent_calculate({(1,2,0):0},{(1,2,0):1},rows,3)
        with self.assertRaises(ValueError):
            compare({"test":1.0},{"test":1.1})
