"""Tiny invented unit fixtures only; no scenario generation or assessment."""
import math
import unittest

import numpy as np
from scipy.integrate import quad

from forecast_v5113.completeness import CountPrediction, Delays, ObservationLaw, Recovery, Report
from forecast_v5113.geometry import Cell, Source, masses_on_mask
from forecast_v5114.joint import JointPrediction, conditional_spatial_probabilities, joint_arms


class JointTest(unittest.TestCase):
    def test_normalizes_over_count_and_allocation(self):
        pred = JointPrediction(CountPrediction(2.0, 3.0, 1.0), (0.4, 0.6))
        total = math.fsum(math.exp(pred.log_probability((i, n-i)))
                          for n in range(100) for i in range(n+1))
        self.assertAlmostEqual(total, 1.0, places=13)
        self.assertAlmostEqual(sum(pred.cell_means), pred.regional_mean, places=14)

    def test_zero_counts_and_zero_exposure(self):
        p = JointPrediction(CountPrediction(2.0, 3.0, 1.0), (0.4, 0.6))
        self.assertAlmostEqual(p.log_probability((0, 0)), 2 * math.log(0.75))
        self.assertAlmostEqual(p.log_probability((0, 0)), p.independent_log_probability((0, 0)))
        p0 = JointPrediction(CountPrediction(2.0, 3.0, 0.0), (0.4, 0.6))
        self.assertEqual(p0.log_probability((0, 0)), 0.0)
        self.assertEqual(p0.independent_log_probability((0, 0)), 0.0)
        self.assertEqual(p0.log_probability((0, 1)), -math.inf)
        self.assertEqual(p0.independent_log_probability((0, 1)), -math.inf)

    def test_integrated_formula_matches_numerical_gamma_integral(self):
        a, b, f = 2.2, 1.7, 1.1
        p = (0.1, 0.4, 0.5)
        pred = JointPrediction(CountPrediction(a, b, f), p)
        for counts in ((0, 0, 0), (1, 0, 2), (3, 4, 0)):
            def integrand(amplitude):
                gamma = b**a / math.gamma(a) * amplitude**(a-1) * math.exp(-b*amplitude)
                pmf = math.prod(math.exp(-amplitude*f*v) * (amplitude*f*v)**n / math.factorial(n)
                                for n, v in zip(counts, p))
                return gamma * pmf
            numerical = math.log(quad(integrand, 0, np.inf, epsabs=1e-13)[0])
            self.assertAlmostEqual(pred.log_probability(counts), numerical, places=10)
            self.assertAlmostEqual(pred.independent_log_probability(counts), numerical, places=10)

    def test_invalid_counts_fail_closed(self):
        p = JointPrediction(CountPrediction(2.0, 3.0, 1.0), (0.4, 0.6))
        for counts in ((1,), (1, 2, 3), (1.0, 2), (False, 1), (-1, 2),
                       (np.uint64(2**64-1), 0), (2**53-1, 1), (np.nan, 0), ([1], [0])):
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    p.log_probability(counts)
                with self.assertRaises(ValueError):
                    p.independent_log_probability(counts)

    def test_invalid_allocation_fails(self):
        count = CountPrediction(2.0, 3.0, 1.0)
        for probs in ((), (0.5, 0.0, 0.5), (0.6, 0.6), (1.2, -0.2), (math.nan, 0.5)):
            with self.assertRaises(ValueError):
                JointPrediction(count, probs)

    @staticmethod
    def fixture():
        cells = tuple(Cell(x, x+3, y, y+3) for x in (-4.5,-1.5,1.5) for y in (-4.5,-1.5,1.5))
        parent = Source(0.0, 0.0, 0.0, 0.01, 1.0, 4.0, "tiny_parent")
        history = [Source(float(x), 0.0, -1.0, -0.8, 0.0, 4.0, f"tiny_{x}")
                   for x in (-4,-2,2,4)]
        return parent, cells, history

    def test_geometry_probabilities_and_conservation(self):
        parent, cells, history = self.fixture()
        probs = conditional_spatial_probabilities(parent, cells, history, 2.0, 2.0)
        raw = masses_on_mask(parent, cells, history, q=2)
        for arm, p in probs.items():
            self.assertAlmostEqual(math.fsum(p), 1.0, places=13)
            self.assertAlmostEqual(math.fsum(raw[arm]), math.fsum(raw["isotropic"]), places=13)
            np.testing.assert_allclose(p, raw[arm] / sum(raw[arm]), rtol=1e-13)
        self.assertGreater(probs["aligned"][1], probs["aligned"][3])
        self.assertLess(probs["rotated"][1], probs["rotated"][3])

    def test_causal_geometry(self):
        parent, cells, history = self.fixture()
        original = conditional_spatial_probabilities(parent, cells, history, 2.0, 2.0)
        # Even though context is known at issue, its release was too late
        # for the parent orientation; malformed spatial values are ignored.
        late = Source(float("nan"), 0.0, -1.0, 0.01, 0.0, 4.0, "ignored")
        self.assertEqual(original, conditional_spatial_probabilities(parent, cells, history + [late], 2.0, 2.0))
        with self.assertRaises(ValueError):
            conditional_spatial_probabilities(parent, cells, history, 0.01, 2.0)
        with self.assertRaises(ValueError):
            conditional_spatial_probabilities(parent, cells, history + history[:1], 2.0, 2.0)

    def test_factorial_arms_share_report_population(self):
        spatial = {"isotropic": (0.5, 0.5), "aligned": (0.6, 0.4), "rotated": (0.4, 0.6)}
        law = ObservationLaw(Recovery((0, 1), (0.5, 1)), Delays((0, 1), (0.5, 0.5)), -1)
        reports = [Report("a", 0.2, 0.2)]
        arms = joint_arms(reports, spatial, 2, 2, 5, 6, law)
        self.assertEqual(len(set(p.count.exposure for p in arms.values())), 1)
        self.assertEqual(arms["baseline"].count, arms["geometry_only"].count)
        self.assertEqual(arms["completeness_only"].count, arms["joint"].count)
        self.assertEqual(arms["joint"].count, arms["rotation"].count)
        self.assertEqual(arms["geometry_only"].probability, arms["joint"].probability)
        self.assertEqual(arms["baseline"].probability, arms["completeness_only"].probability)
        self.assertGreater(arms["joint"].regional_mean, arms["baseline"].regional_mean)
        for arm in arms.values():
            self.assertAlmostEqual(sum(arm.cell_means), arm.regional_mean)
        # Future report with invalid origin cannot leak into current score.
        self.assertEqual(arms, joint_arms(reports + [Report("late", 99, 2)], spatial, 2, 2, 5, 6, law))

    def test_wrong_native_geometry_vectors(self):
        spatial = {"isotropic": (0.5, 0.5), "aligned": (0.6, 0.4), "rotated": (1.0,)}
        law = ObservationLaw(Recovery((0,), (1,)), Delays((0,), (1,)), -1)
        with self.assertRaises(ValueError):
            joint_arms([], spatial, 2, 2, 5, 6, law)
