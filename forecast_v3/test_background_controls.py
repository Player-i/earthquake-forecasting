"""Regression tests for sampling the v3 background in a bounded zone."""
import unittest

import numpy as np
from shapely.geometry import box

from forecast_v3 import ceiling


class BackgroundControlsTest(unittest.TestCase):
    def draw(self, fractions, poly, seed=311, max_tries=200):
        # No triggering. The equally weighted centers are 111 km apart,
        # with 1 km standard deviation, so a latitude of 0.5 separates them.
        bg = dict(w=np.ones(2), la=np.array([0., 1.]), lo=np.zeros(2), bw_sq=1.)
        g = {"fin_gauss": lambda *args: np.array(fractions)}
        zd = dict(par=(1.,) * 8, t=np.empty(0))
        ex = dict(poly=poly, bm=bg)
        return ceiling.sample_controls(g, zd, ex, 0., 1., 1 / 24, 20_000,
                                       np.random.default_rng(seed), max_tries=max_tries)

    def test_half_clipped_component(self):
        # A half-plane through the first center keeps 1/2 of its mass and
        # effectively all of the second. The first must account for 1/3.
        t, la, lo, total = self.draw([0.5, 1.], box(0., -1., 2., 1.))
        self.assertEqual(total, 1.5)
        self.assertEqual(len(t), 30_000)
        self.assertTrue((la >= 0.).all())
        self.assertAlmostEqual(np.mean(la < 0.5), 1 / 3, delta=0.02)

    def test_unclipped_components(self):
        t, la, lo, total = self.draw([1., 1.], box(-1., -1., 2., 1.))
        self.assertEqual(total, 2.)
        self.assertEqual(len(t), 40_000)
        self.assertAlmostEqual(np.mean(la < 0.5), 0.5, delta=0.02)

    def test_exhausted_retries(self):
        with self.assertRaisesRegex(RuntimeError, "background controls"):
            self.draw([0.5, 1.], box(2., -1., 3., 1.), max_tries=1)


if __name__ == "__main__":
    unittest.main()
