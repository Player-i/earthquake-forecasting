"""Synthetic tests; no catalog reads or network access."""
from copy import deepcopy
import math
import unittest

import numpy as np

from forecast_v5105.verify import compute as independent_compute, verify
from forecast_v5109.score import compute, bootstrap, spatial_bootstrap, loo
from forecast_v5108.prepare import U


class ScoreTest(unittest.TestCase):
    def setUp(self):
        # Spatial cells in three disjoint macrocells, plus a zero-rate cell.
        self.a = (-100*U, 0, 0)
        self.am = (-100*U, 0, 1)
        self.b = (-60*U, 0, 0)
        self.bm = (-60*U, 0, 1)
        self.c = (0, 0, 0)
        self.z = (60*U, 0, 0)
        keys = (self.a,self.am,self.b,self.bm,self.c,self.z)
        self.arms = {
            "baseline":dict(zip(keys,[.12,.18,.08,.32,.30,0])),
            "candidate":dict(zip(keys,[.20,.30,.06,.24,.20,0])),
            "quarter":dict(zip(keys,[.16,.24,.07,.28,.25,0])),
        }
        self.rows = [{} for _ in range(30)]
        self.rows[0] = {self.a:2,self.am:1,self.bm:1}
        self.rows[8] = {self.c:1}
        self.rows[29] = {self.a:1}
        self.mean = .2

    def run_score(self, rows=None, arms=None):
        return compute(self.arms if arms is None else arms,
                       self.rows if rows is None else rows,self.mean,width=2*U)

    def test_30_days_independent_arithmetic(self):
        r = self.run_score()
        a = verify(r,self.arms,self.rows,self.mean)
        self.assertTrue(a["verified"])
        self.assertLess(a["max_absolute_error"],1e-10)
        self.assertEqual(r["events"],6)
        self.assertEqual(r["days"],30)
        self.assertEqual(r["resampling"]["temporal_block_days"],[7,7,7,7,2])
        self.assertEqual(r["resampling"]["geographic_blocks"],4)
        c = r["contrasts"]["candidate"]
        # Four A observations, one B observation, one C observation.
        d = 4*math.log(.50/.30)+math.log(.30/.40)+math.log(.20/.30)
        self.assertAlmostEqual(c["delta_joint"],d)
        q = r["candidate_vs_quarter"]
        self.assertAlmostEqual(q["delta_joint"],4*math.log(.50/.40)
                               +math.log(.30/.35)+math.log(.20/.25))
        # Verify candidate-vs-quarter against independent Decimal recompute
        # with quarter as reference (not only algebra of baseline point results).
        second = independent_compute({"quarter":self.arms["quarter"],
                                      "candidate":self.arms["candidate"]},
                                     self.rows,self.mean,baseline="quarter")
        for k,v in second["contrasts"]["candidate"].items():
            self.assertAlmostEqual(q[k],v)
        self.assertAlmostEqual(c["gain_per_event"],math.exp(d/6))
        self.assertAlmostEqual(c["gain_per_day"],math.exp(d/30))
        self.assertEqual(c["active"]["days"],3)
        self.assertEqual(c["quiet"]["days"],27)
        self.assertEqual(c["quiet"]["delta_joint"],0)
        self.assertEqual(r["ablation"]["count_only_delta_joint"],0)
        self.assertEqual(r["ablation"]["conditional_magnitude_only_delta_joint"],0)

    def test_empty_calendar_keeps_integral(self):
        r = self.run_score([{} for _ in range(30)])
        for a in r["arms"].values():
            self.assertAlmostEqual(a["joint"],-6)
            self.assertAlmostEqual(a["count"],-6)
        c = r["contrasts"]["candidate"]
        self.assertIsNone(c["gain_per_event"])
        for k in ("temporal","geographic"):
            self.assertIsNone(c[k]["gain_per_event_95"])
            self.assertEqual(c[k]["zero_report_draws"],10_000)
        self.assertEqual(c["temporal"]["gain_per_day_95"],[1.,1.])
        self.assertFalse(r["gates"]["combined_advancement"])

    def test_spatial_integral_includes_quiet_blocks(self):
        # Two regions with different expected counts: resampling first twice
        # and second twice exercises duplicated exposure and quiet penalties.
        idx = np.asarray([[0,0],[0,1],[1,1]])
        d1 = math.log(2) - 2
        d2 = 2.0  # No observed events in second region, but integral improves.
        got = spatial_bootstrap(idx,[d1,d2],10,[1,0])
        self.assertEqual(got["valid_per_event_draws"],2)
        self.assertEqual(got["zero_report_draws"],1)
        expected = np.exp(np.quantile([d1,d1+d2],[.025,.975]))
        np.testing.assert_allclose(got["gain_per_event_95"],expected)
        # Always include the third all-quiet draw for the per-day CI.
        ex = np.exp(np.quantile([2*d1/10,(d1+d2)/10,2*d2/10],[.025,.975]))
        np.testing.assert_allclose(got["gain_per_day_95"],ex)

    def test_temporal_variable_exposure_and_loo(self):
        idx = np.asarray([[0,0],[0,1],[1,1]])
        got = bootstrap(idx,[1.,-2.],[7,2],[1,0])
        self.assertEqual(got["zero_report_draws"],1)
        ex = np.exp(np.quantile([2/14,-1/9,-4/4],[.025,.975]))
        np.testing.assert_allclose(got["gain_per_day_95"],ex)
        omitted = loo([1.,-2.],[7,2],[1,0])
        self.assertEqual(omitted["valid_omissions"],1)
        np.testing.assert_allclose(omitted["gain_per_event_range"],[math.e,math.e])

    def test_deterministic_shared_draws_and_identical_arms(self):
        a = {k:self.arms["baseline"].copy() for k in self.arms}
        r = self.run_score(arms=a)
        self.assertEqual(r,self.run_score(arms=a))
        c = r["contrasts"]["candidate"]
        self.assertEqual(c["temporal"]["gain_per_event_95"],[1,1])
        self.assertEqual(c["geographic"]["gain_per_event_95"],[1,1])
        self.assertFalse(r["gates"]["primary_temporal_advancement"])
        self.assertGreater(c["geographic"]["zero_report_draws"],0)

    def test_sparse_positive_point_does_not_advance(self):
        rows = [{} for _ in range(30)]
        rows[0] = {self.a:1}
        r = self.run_score(rows)
        c = r["contrasts"]["candidate"]
        self.assertGreater(c["gain_per_event"],1)
        self.assertTrue(r["gates"]["both_point_and_active"])
        self.assertGreater(c["temporal"]["zero_report_draws"],0)
        self.assertGreater(c["geographic"]["zero_report_draws"],0)
        self.assertFalse(r["gates"]["both_temporal_intervals_valid_nondegenerate"])
        self.assertFalse(r["gates"]["both_geographic_intervals_valid_nondegenerate"])
        self.assertFalse(r["gates"]["combined_advancement"])

    def test_zero_occupied_and_bad_domain_fail(self):
        a = deepcopy(self.arms)
        a["candidate"][self.a] = 0.
        a["candidate"][self.am] = .5
        with self.assertRaisesRegex(ValueError,"zero-probability"):
            self.run_score(arms=a)
        with self.assertRaisesRegex(ValueError,"zero-probability"):
            self.run_score([{self.z:1}])
        with self.assertRaisesRegex(ValueError,"out-of-domain"):
            self.run_score([{(3,4,5):1}])
        a = deepcopy(self.arms)
        del a["quarter"][self.z]
        with self.assertRaisesRegex(ValueError,"domain mismatch"):
            self.run_score(arms=a)

    def test_invalid_counts_and_probability_mass_fail(self):
        for n in (-1,True,.5):
            with self.assertRaisesRegex(ValueError,"invalid target count"):
                self.run_score([{self.a:n}])
        bad = deepcopy(self.arms)
        bad["quarter"][self.a] += .01
        with self.assertRaisesRegex(ValueError,"not normalized"):
            self.run_score(arms=bad)
        with self.assertRaisesRegex(ValueError,"empty assessment calendar"):
            self.run_score([])

    def test_nonmatching_conditional_magnitude_fails(self):
        a = deepcopy(self.arms)
        a["candidate"][self.a] += .1
        a["candidate"][self.am] -= .1
        with self.assertRaisesRegex(ValueError,"conditional-magnitude ablation differs"):
            self.run_score(arms=a)


if __name__ == "__main__":
    unittest.main()
