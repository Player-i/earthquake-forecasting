"""Synthetic checks for the final head-to-head scoring inputs."""
import unittest

import numpy as np
import pandas as pd

from forecast_v4.h2h import h2h


class InputIntegrityTest(unittest.TestCase):
    period = "test_1983_1991"
    main = ("B", "S", "ETAS-STAI", "Nandan", "BE", "ETAS-ensemble", "final", "v4")

    def make(self, names, delay=1 / 24, period=None, **changes):
        period = period or self.period
        a, b = h2h.PERIODS[period]
        row = dict(zone=0, zname="z", id="q1", t=a + 1., la=4., lo=5., mag=7.1)
        row.update(changes)
        inp = h2h.H2HInputs(period, a, b, delay, ["z"], [1.], [5.], h2h.block_bounds(a, b), pd.DataFrame([row]))
        for name in names:
            inp.add(name, [0.], np.ones((1, inp.nb)))
        return inp

    def test_incompatible_targets(self):
        for col, value in (("id", "q2"), ("la", 12.), ("lo", -8.), ("mag", 6.1), ("mag", 7.2)):
            with self.subTest(col=col, value=value), self.assertRaisesRegex(ValueError, "targets"):
                h2h.merge_inputs([self.make(["A"]), self.make(["B"], **{col: value})])

    def test_development_rounding(self):
        dev = "dev_2010_2019"
        a = self.make(["A"], period=dev)
        h2h.merge_inputs([a, self.make(["B"], period=dev, mag=7.12)])
        with self.assertRaisesRegex(ValueError, "targets"):
            h2h.merge_inputs([a, self.make(["B"], period=dev, mag=7.3)])
        with self.assertRaisesRegex(ValueError, "targets"):
            h2h.merge_inputs([self.make(["A"], period=dev, mag=6.96), self.make(["B"], period=dev, mag=6.94)])

    def test_primary_requires_both_external_models(self):
        main = self.make(self.main)
        extra = [self.make(["RECAST"]), self.make(["FERN+"])]
        for partial in ([main], [main, extra[0]], [main, extra[1]]):
            with self.assertRaisesRegex(ValueError, "missing pre-registered models"):
                h2h.merge_final_inputs(partial, self.period, 1 / 24)
        merged = h2h.merge_final_inputs([main, *extra], self.period, 1 / 24)
        self.assertEqual(len(merged.models), 10)

    def test_secondary_does_not_require_neural_baselines(self):
        main = self.make(self.main, delay=1.)
        h2h.merge_final_inputs([main], self.period, 1.)
        with self.assertRaisesRegex(ValueError, "period or delay"):
            h2h.merge_final_inputs([main], self.period, 0.)
        with self.assertRaisesRegex(ValueError, "period or delay"):
            h2h.merge_final_inputs([main], "test_1992_1999", 1.)


if __name__ == "__main__":
    unittest.main()
