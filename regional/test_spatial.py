"""Synthetic checks for the regional mark transfer. No catalog inputs."""
import unittest

import numpy as np
import pandas as pd

from escalation.spatial import DAY, MARKS, PM, global_probs
from regional.spatial import PRIOR_COUNT, mark_laws, predict


class RegionalSpatialTest(unittest.TestCase):
    def setUp(self):
        self.f = pd.DataFrame(dict(id=[17, 11, 19, 13, 23], region=list("EDABC"),
                                   age=2., start=2.025, mag=4.5, radius=10.,
                                   n3=1, lat=34., lon=-117., ms_time=30 * DAY))
        self.h = pd.DataFrame(dict(id=self.f.id, ms=2 * DAY, mag=3.3, r=1.))
        self.train = self.f.assign(id=np.arange(5), ms_time=0, t1=int(9.025 * DAY))
        self.hist = self.h.assign(id=self.train.id)
        self.after = pd.DataFrame(dict(id=[0, 0, 1], ms=[2 * DAY + 1, 9 * DAY, 4 * DAY],
                                       mag=[3.95, 5., 3.2]))

    def test_frozen_fallback_and_order(self):
        f = self.f.assign(radius=[10., 25., 15., 100., 10.],
                          start=[2., 2.01, 2.04, 2.025, 2. + 1 / DAY])
        got = predict(f, self.h.iloc[::-1], self.train.iloc[:0], self.hist, self.after)
        pd.testing.assert_frame_equal(got, global_probs(f, self.h), atol=1e-13, rtol=0.)

    def test_training_only_and_network_isolation(self):
        laws = mark_laws(self.train, self.hist, self.after)
        q = (2 + PRIOR_COUNT * PM[MARKS >= 4].sum()) / (3 + PRIOR_COUNT)
        self.assertAlmostEqual(laws["E"][MARKS >= 4].sum(), q)
        p = predict(self.f, self.h, self.train, self.hist, self.after)
        changed = self.after.copy()
        changed.loc[changed.id == 0, "mag"] = 3.1
        changed.loc[len(changed)] = [17, 3 * DAY, 8.]
        other = predict(self.f, self.h, self.train, self.hist, changed)
        pd.testing.assert_frame_equal(p.iloc[1:], other.iloc[1:])
        self.assertGreater(p.e4.iat[0], other.e4.iat[0])
        self.assertTrue((p.e4 > p.e5).all() and (p.e5 > p.e6).all() and (p.e6 > 0).all())

    def test_reject_invalid_clocks_and_overlapping_data(self):
        for ms in (2 * DAY, self.train.t1.iat[0]):
            with self.assertRaises(ValueError):
                mark_laws(self.train, self.hist, self.after.assign(ms=ms))
        with self.assertRaises(ValueError):
            predict(self.f, self.h.assign(ms=2 * DAY + 1), self.train, self.hist, self.after)
        with self.assertRaises(ValueError):
            predict(self.f, self.h, self.f, self.h, self.after)
        with self.assertRaises(ValueError):
            predict(self.f, self.h, self.train.assign(t1=31 * DAY), self.hist, self.after)


if __name__ == "__main__":
    unittest.main()
