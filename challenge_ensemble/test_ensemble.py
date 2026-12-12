"""Independent identities, analytic examples, and archive checks."""

import csv
import math
import unittest
from decimal import Decimal as D, localcontext
from itertools import product

from .bounds import certify, optimize
from .replay import DEEP, ETAS, RESULTS, WINDOWS, inputs, sequential


def logsum(values):
    m = max(values)
    return m + math.log(math.fsum(math.exp(v - m) for v in values))


class EnsembleTests(unittest.TestCase):
    def test_static_symmetric_and_bad_witness(self):
        # Symmetry and concavity put an exact optimum at (1/2, 1/2).
        scores = [(D(-5), D(-2)), (D(-2), D(-5))]
        with localcontext() as ctx:
            ctx.prec = 90
            truth = 2 * ((D(-2).exp() + D(-5).exp()) / 2).ln()
        weights, low, high = optimize(scores)
        self.assertEqual(weights, (D('.5'), D('.5')))
        self.assertLessEqual(low, truth)
        self.assertGreaterEqual(high, truth)
        # Even at a suboptimal support point, the certificate must enclose
        # the true optimum. Test close to, and on, the simplex boundary.
        for x in (D('0'), D('.15'), D('.498'), D('.999999'), D('1')):
            a, b = certify(scores, (x, 1 - x))
            self.assertLessEqual(a, truth)
            self.assertGreaterEqual(b, truth)

    def test_static_vertex_and_duplicate_experts(self):
        scores = [(D(-10000), D(-1), D(-1)), (D(-20000), D(-2), D(-2))]
        _, low, high = optimize(scores)
        self.assertLessEqual(low, -3)
        self.assertEqual(high, -3)
        self.assertLess(high - low, D('1e-6'))

    def test_invalid_certificate(self):
        scores = [(D(-1), D(-2))]
        for w in [('0', '0'), ('1.01', '-.01'), ('0', '1.00000000000000000000000000001'),
                  ('NaN', '0'), ('0',)]:
            with self.assertRaises(ValueError):
                certify(scores, tuple(map(D, w)))

    def test_fixed_share_equals_sum_over_all_switch_paths(self):
        share = D(1) / 12
        scores = [tuple(map(D, s)) for s in ((0, -4), (-1, -2), (-7, 0), (-2, -3))]
        paths = []
        for path in product(range(2), repeat=4):
            p = .5
            for a, b in zip(path, path[1:]):
                p *= (11 / 12 if a == b else 0) + 1 / 24
            paths.append(math.log(p) + float(sum(x[j] for x, j in zip(scores, path))))
        seq = sequential(scores, share)
        self.assertAlmostEqual(float(sum(x[0] for x in seq)), logsum(paths), places=12)
        replaced = scores[:2] + [(D(-99), D(-78))]
        self.assertEqual(seq[2][1], sequential(replaced, share)[2][1])
        self.assertEqual(seq[:2], sequential(scores[:2], share))

    def test_every_published_certificate_and_oracle(self):
        # This reads the posted witnesses and calls no optimizer. Check
        # zero-share Bayes via the telescoping marginal likelihood identity.
        panels = inputs()
        visited = set()
        with (RESULTS / 'challenge_ensemble' / 'summary.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                key = row['dataset'], row['pool'], row['window']
                self.assertNotIn(key, visited)
                visited.add(key)
                names = ETAS + DEEP if row['pool'] == '8' else ETAS
                self.assertEqual(len(names), int(row['pool']))
                xs = [tuple(r[k] for k in names) for r in panels[row['dataset']]]
                window = WINDOWS[row['window']]
                w = tuple(D(row['w_' + k]) for k in names)
                low, high = certify(xs[window], w)
                self.assertEqual((low, high), (D(row['constant_lower']), D(row['constant_upper'])))
                self.assertLess(high - low, D('1e-9'))
                oracle = sum(map(max, xs[window]))
                self.assertEqual(oracle, D(row['oracle']))
                self.assertLessEqual(high, oracle)
                self.assertGreaterEqual(high, max(sum(x) for x in zip(*xs[window])))
                for v in ('v510', 'repeat'):
                    scores = [r[v] for r in panels[row['dataset']][window]]
                    n = int(row['events'])
                    self.assertEqual(sum(scores), D(row[v]))
                    self.assertEqual(sum(x > max(s) for x, s in zip(scores, xs[window])),
                                     int(row[v + '_wins']))
                    self.assertAlmostEqual(math.exp(float((sum(scores) - oracle) / n)),
                                           float(row[v + '_vs_oracle']), places=12)

                def marginal(end):
                    totals = [float(sum(x)) for x in zip(*xs[:end])]
                    return logsum(totals) - math.log(len(names)) if totals else 0.

                self.assertAlmostEqual(marginal(window.stop) - marginal(window.start),
                                       float(row['bayes']), places=9)
        self.assertEqual(len(visited), 16)


if __name__ == '__main__':
    unittest.main()
