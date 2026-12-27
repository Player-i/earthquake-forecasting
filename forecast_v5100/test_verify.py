"""Synthetic independent verifier checks; no archived rates/catalogs."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from forecast_v5100 import verify as v
from forecast_v596 import score


class TestIndependent(unittest.TestCase):
    def setUp(self):
        self.cells = {(1800, -420), (1799, -420), (1800, -421)}
        self.row = v.Report('2026p000001', v.utc_time('2026-07-01T00:00:00Z'),
                            v.D('-180'), v.D('-42.0'), v.D('39.999'), v.D('4.95'), 'earthquake', 'M')

    def test_exact_boundary_geometry(self):
        self.assertEqual(v.report_bin(self.row, self.cells), (1800, -420, 0))
        self.assertEqual(v.report_bin(replace(self.row, longitude=v.D('179.999')), self.cells), (1799, -420, 0))
        self.assertEqual(v.report_bin(replace(self.row, latitude=v.D('-42.001')), self.cells), (1800, -421, 0))
        self.assertEqual(v.report_bin(replace(self.row, magnitude=v.D('8.95')), self.cells), (1800, -420, 40))
        self.assertEqual(v.report_bin(replace(self.row, magnitude=v.D('12.0')), self.cells), (1800, -420, 40))
        self.assertIsNone(v.report_bin(replace(self.row, magnitude=v.D('4.949')), self.cells))
        self.assertIsNone(v.report_bin(replace(self.row, depth_km=v.D(40)), self.cells))
        self.assertIsNone(v.report_bin(replace(self.row, depth_km=v.D('-0.001')), self.cells))
        self.assertIsNone(v.report_bin(replace(self.row, time=v.utc_time('2026-11-01T00:00:00Z')), self.cells))

    def test_membership_no_dropping(self):
        for rival, message in [(replace(self.row, magnitude=v.D('5.05')), 'bin'),
                               (replace(self.row, time=v.utc_time('2026-07-02T00:00:00Z')), 'day'),
                               (replace(self.row, eventtype='other event'), 'ID'),
                               (replace(self.row, depth_km=v.D('40.0')), 'ID')]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    v.reconcile([self.row], [rival], self.cells)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            v.reconcile([self.row, self.row], [self.row], self.cells)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            v.reconcile([self.row], [], self.cells)
        for unknown in ('unknown', ''):
            with self.assertRaisesRegex(ValueError, 'event type'):
                v.reconcile([replace(self.row, eventtype=unknown)], [], self.cells)
            with self.assertRaisesRegex(ValueError, 'event type'):
                v.event_type(unknown)

    def test_representation_diagnostics_and_type_filter(self):
        q = replace(self.row, longitude=v.D('180'), latitude=v.D('-41.999'),
                    time=v.utc_time('2026-07-01T00:00:00.002Z'), depth_km=v.D('39.998'),
                    magnitude=v.D('4.96'), magtype='ML')
        non = replace(self.row, ident='2026p000002', eventtype='quarry blast')
        rows, meta = v.reconcile([self.row, non], [q, non], self.cells)
        self.assertEqual(rows[0], Counter({(1800, -420, 0): 1}))
        self.assertEqual(sum(map(bool, rows)), 1)
        self.assertEqual(meta['non_earthquake_physically_eligible_WFS_excluded'], 1)
        self.assertEqual(meta['full_field_representation_differences'], {
            'origin_time': 1, 'depth_km': 1, 'magnitude': 1, 'magnitude_type': 1, 'latitude': 1, 'longitude': 0})
        self.assertFalse(meta['target_records_emitted'])

    def test_independent_preference_and_units(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            w, f = root/'w.csv', root/'f.xml'
            w.write_text('publicid,origintime,longitude,latitude,depth,magnitude,eventtype,magnitudetype\n'
                         '2026p000001,2026-07-01T00:00:00Z,180,-42,39.999,4.95,earthquake,M\n')
            f.write_text('''<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2" xmlns="http://quakeml.org/xmlns/bed/1.2">
            <eventParameters><event publicID="smi:test/event/2026p000001"><type>earthquake</type>
            <preferredOriginID>origin1</preferredOriginID><preferredMagnitudeID>mag1</preferredMagnitudeID>
            <origin publicID="irrelevant"><depth><value>40000</value></depth></origin>
            <origin publicID="origin1"><time><value>2026-07-01T00:00:00Z</value></time>
            <latitude><value>-42</value></latitude><longitude><value>-180</value></longitude><depth><value>39999</value></depth></origin>
            <magnitude publicID="irrelevant"><mag><value>5.5</value></mag></magnitude>
            <magnitude publicID="mag1"><mag><value>4.95</value></mag><type>M</type></magnitude>
            </event></eventParameters></q:quakeml>''')
            days, meta = v.independent_membership(w, f, self.cells)
            self.assertEqual(days[0], Counter({(1800, -420, 0): 1}))
            self.assertEqual(meta['full_field_representation_differences']['depth_km'], 0)
            f.write_text(f.read_text().replace('mag1</preferredMagnitudeID>', 'missing</preferredMagnitudeID>'))
            with self.assertRaisesRegex(ValueError, 'ambiguous preferred'):
                v.independent_membership(w, f, self.cells)

    def test_full_joint_and_conditional_replay(self):
        k0, k1, k2 = (1800,-420,0), (1800,-420,1), (1799,-420,0)
        p, q = {k0:1, k1:2, k2:3}, {k0:8, k1:2, k2:2}
        days = [Counter() for _ in range(v.NDAYS)]
        days[0] = Counter({k0:2, k1:1})
        days[8] = Counter({k2:3})
        days[-1] = Counter({k0:1, k2:1})
        primary = score.calculate(p,q,days,17)
        other = v.independent_calculate(p,q,days,17)
        v.compare(other, primary)
        cond = v.conditional_check(p, q, days)
        self.assertFalse(cond['absolute_joint_poisson_score_computed'])
        self.assertFalse(cond['rate_calibration_computed'])
        v.check_primary_contrasts(cond, primary)
        # Explicit count cancellation: changing a common exposure cannot
        # change the matched mark contrasts, even though absolute scores shift.
        primary2 = score.calculate(p,q,days,901)
        v.check_primary_contrasts(cond, primary2)
        self.assertNotEqual(primary['absolute_scores'],primary2['absolute_scores'])
        # The result is invariant to independent raw rate normalization.
        scaled = v.conditional_check({k: 10*r for k,r in p.items()}, {k: 20*r for k,r in q.items()}, days)
        v.compare(scaled,cond)
        primary['mixture_vs']['PPE']['per_report_gain'] += .01
        with self.assertRaisesRegex(ValueError,'per_report_gain'):
            v.check_primary_contrasts(cond,primary)

    def test_quiet_only_and_zero_support(self):
        cells = {(1800,-420,0):1, (1800,-420,1):0}
        empty = [Counter() for _ in range(v.NDAYS)]
        v.compare(v.independent_calculate(cells,cells,empty,1), score.calculate(cells,cells,empty,1))
        empty[0][(1800,-420,1)] = 1
        with self.assertRaisesRegex(ValueError,'positive common support'):
            v.conditional_check(cells,cells,empty)


if __name__ == '__main__':
    unittest.main()
