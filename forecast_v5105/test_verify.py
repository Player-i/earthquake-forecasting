"""Synthetic arithmetic only; no source or target files."""
import math
import unittest
from copy import deepcopy

from forecast_v5105.verify import compute, verify


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.keys = [(0,0,0), (0,0,1), (1,0,0), (1,0,1)]
        self.p = dict(zip(self.keys, [0.2,0.3,0.1,0.4]))
        self.c = dict(zip(self.keys, [0.24,0.36,0.08,0.32]))
        self.a = dict(zip(self.keys, [0.22,0.33,0.09,0.36]))
        self.arms = {"baseline":self.p,"candidate":self.c,"ablation":self.a}
        self.counts = [{self.keys[0]:2,self.keys[1]:1,self.keys[3]:1},
                       {},{self.keys[2]:1}]
        self.means = [0.4,0.8,0.3]

    def primary(self):
        # Direct floating-point product-of-Poisson likelihood, independent
        # of the Decimal conditional-multinomial implementation.
        def score(p):
            v = {k:0. for k in ["joint","count","spatial","conditional_magnitude"]}
            q = {}
            for k,x in p.items(): q[k[:-1]] = q.get(k[:-1],0.) + x
            for row,lam in zip(self.counts,self.means):
                n = sum(row.values())
                v["joint"] += sum(-lam*x + row.get(k,0)*math.log(lam*x)
                                  - math.lgamma(row.get(k,0)+1) for k,x in p.items())
                cs = {key: sum(cnt for k,cnt in row.items() if k[:-1]==key) for key in q}
                v["spatial"] += sum(-lam*x + cs[k]*math.log(lam*x)-math.lgamma(cs[k]+1)
                                    for k,x in q.items())
                v["count"] += -lam + n*math.log(lam)-math.lgamma(n+1)
            v["conditional_magnitude"] = v["joint"]-v["spatial"]
            return v
        arms = {k:score(p) for k,p in self.arms.items()}
        ctr = {}
        n = sum(sum(row.values()) for row in self.counts)
        for name in ("candidate","ablation"):
            delta = {f"delta_{k}":v-arms["baseline"][k] for k,v in arms[name].items()}
            delta["gain_per_event"] = math.exp(delta["delta_joint"]/n) if n else None
            ctr[name] = delta
        return {"events":n,"days":len(self.counts),"common_expected_count":sum(self.means),
                "arms":arms,"contrasts":ctr}

    def test_independent_agreement(self):
        result = verify(self.primary(),self.arms,self.counts,self.means)
        self.assertTrue(result["verified"])
        self.assertLess(result["max_absolute_error"],1e-12)

    def test_unchanged_conditional_magnitude(self):
        result = compute(self.arms,self.counts,self.means)
        for v in result["contrasts"].values():
            self.assertAlmostEqual(v["delta_count"],0)
            self.assertAlmostEqual(v["delta_conditional_magnitude"],0)
            self.assertAlmostEqual(v["delta_joint"],v["delta_spatial"])

    def test_primary_corruption_fails(self):
        wrong = self.primary()
        wrong["arms"]["candidate"]["joint"] += .1
        with self.assertRaisesRegex(ValueError,"mismatch"):
            verify(wrong,self.arms,self.counts,self.means)

    def test_quiet_days(self):
        result = compute(self.arms,[{},{}],0.2)
        self.assertEqual(result["events"],0)
        self.assertEqual(result["days"],2)
        self.assertAlmostEqual(result["arms"]["candidate"]["joint"],-.4)
        self.assertIsNone(result["contrasts"]["candidate"]["gain_per_event"])

    def test_zero_probability_or_bad_mass_fails(self):
        z = deepcopy(self.arms);z["candidate"][self.keys[0]]=0;z["candidate"][self.keys[3]]+=.24
        with self.assertRaisesRegex(ValueError,"zero-probability"):
            compute(z,self.counts,self.means)
        z = deepcopy(self.arms);z["candidate"][self.keys[0]]+=.1
        with self.assertRaisesRegex(ValueError,"sum to one"):
            compute(z,self.counts,self.means)

    def test_invalid_count_or_calendar_fails(self):
        with self.assertRaisesRegex(ValueError,"invalid target count"):
            compute(self.arms,[{self.keys[0]:-1}],.1)
        with self.assertRaisesRegex(ValueError,"length mismatch"):
            compute(self.arms,self.counts,[1.])

    def test_already_spatial_keys(self):
        p={(0,0):.3,(1,1):.7}
        q={(0,0):.5,(1,1):.5}
        r=compute({"baseline":p,"candidate":q},[{(0,0):1}],.5)
        self.assertAlmostEqual(r["arms"]["candidate"]["conditional_magnitude"],0)


if __name__ == "__main__":
    unittest.main()
