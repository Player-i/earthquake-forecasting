import datetime as dt
import gzip
import math
from pathlib import Path
import tempfile
import unittest

from forecast_v5108.ndk import read_ndk


def record(*, when="2023/01/01", time="01:20:05.4", event_id="C202301010120A",
           solution="S-20230522125201", depth=45.0, lat=13.76, lon=-89.08,
           moment=1.312, exp=24):
    # Synthetic fields; no test observation, catalog or model data.
    a = f"PDE  {when:10} {time:10}  13.78  -88.78 193.1 5.0 0.0 SYNTHETIC"
    b = f"{event_id:16}B:  4    4  40 S: 27   33  50 M:  0    0   0 CMT: 1 TRIHD:  0.6"
    c = f"CENTROID:     -0.3 0.9 {lat:6.2f} 0.06 {lon:7.2f} 0.09 {depth:5.1f} 12.5 FREE {solution}"
    d = f"{exp:02d}  0.838 0.201 -0.005 0.231 -0.833 0.270  1.050 0.121 -0.369 0.161  0.044 0.240"
    e = f"V10   1.581 56  12  -0.537 23 140  -1.044 24 241   {moment:5.3f}   9 29  142 133 72   66"
    # The fixed-width formatter for line three follows the published
    # documentation (1-58 fields, 60-63 depth type, 65-80 timestamp).
    mark = c[:c.index(" FREE")]
    c = mark.ljust(59) + "FREE " + solution
    # Scalar moment must be at positions 50–56, independent of axis spacing.
    e = e[:48].ljust(49) + f"{moment:7.3f}" + " " + "  9  29 142 133  72  66"
    return "".join(s.ljust(80) + "\n" for s in (a, b, c, d, e))


class NDKTest(unittest.TestCase):
    def consume(self, text, *, suffix=".ndk", **kwargs):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ("synthetic" + suffix)
            if suffix == ".gz":
                with gzip.open(p, "wt", encoding="ascii", newline="\n") as f:
                    f.write(text)
            else:
                p.write_text(text, encoding="ascii")
            return list(read_ndk(p, **kwargs))

    def test_reference_utc_centroid_and_mw(self):
        e, = self.consume(record())
        self.assertEqual(e.origin, dt.datetime(2023,1,1,1,20,5,400000, tzinfo=dt.timezone.utc))
        self.assertEqual((e.lat, e.lon, e.depth), (13.76,-89.08,45.0))
        self.assertAlmostEqual(e.mw, (2/3)*(math.log10(1.312)+24-16.1))

    def test_gzip(self):
        self.assertEqual(len(self.consume(record(), suffix=".gz")), 1)

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.consume(record() + record())

    def test_incomplete_and_wrong_width(self):
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.consume("\n".join(record().splitlines()[:4])+"\n")
        with self.assertRaisesRegex(ValueError, "80-character"):
            self.consume(record().replace("SYNTHETIC", "SYNTH"))

    def test_quick_and_old_gate(self):
        with self.assertRaisesRegex(ValueError, "nonfinal"):
            self.consume(record(solution="Q-20230101202020"))
        old = record(when="2001/01/01", event_id="C200101010120A",solution="O-20030101202020")
        with self.assertRaisesRegex(ValueError, "nonfinal"):
            self.consume(old)
        self.assertEqual(len(self.consume(old, final_since=dt.date(2016,1,1))), 1)
        with self.assertRaisesRegex(ValueError, "nonfinal"):
            self.consume(record(solution="O-20030101202020"),final_since=dt.date(2016,1,1))

    def test_reference_date_selection_ignores_old_mark_layout(self):
        legacy=record(when="2001/01/01", solution="Q-20230101202020").splitlines()
        # Five-line structure and reference date remain; all other fields invalid.
        legacy[1:]=["unsupported legacy"]*4
        newer=record(when="2017/01/01", event_id="C201701010120A")
        out=self.consume("\n".join(legacy)+"\n"+newer,
                         start=dt.date(2016,1,1),end=dt.date(2021,1,1),
                         source_end=dt.date(2021,1,1))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].origin.date(), dt.date(2017,1,1))

    def test_fail_outside_declared_source_scope(self):
        with self.assertRaisesRegex(ValueError, "declared source bounds"):
            self.consume(record(), start=dt.date(2016,1,1),end=dt.date(2021,1,1),
                         source_end=dt.date(2021,1,1))
        with self.assertRaisesRegex(ValueError, "declared source bounds"):
            self.consume(record(when="2023/02/01"), source_start=dt.date(2023,1,1),
                         source_end=dt.date(2023,2,1))

    def test_selected_date_start_inclusive_end_exclusive(self):
        self.assertEqual(len(self.consume(record(),start=dt.date(2023,1,1),
                                          end=dt.date(2023,1,2))),1)
        self.assertEqual(len(self.consume(record(),start=dt.date(2022,1,1),
                                          end=dt.date(2023,1,1))),0)

    def test_seconds_60_same_day_carry(self):
        e, = self.consume(record(time="01:20:60.0"))
        self.assertEqual(e.origin, dt.datetime(2023,1,1,1,21,tzinfo=dt.timezone.utc))
        e, = self.consume(record(time="01:59:60.0"))
        self.assertEqual(e.origin, dt.datetime(2023,1,1,2,0,tzinfo=dt.timezone.utc))

    def test_clock_audit_and_integer_sixty(self):
        audit = {}
        e, = self.consume(record(time="01:20:60"), clock_audit=audit)
        self.assertEqual(e.origin.minute, 21)
        self.assertEqual(audit, {"same_day_carries": 1})
        self.consume(record(), clock_audit=audit)
        self.assertEqual(audit, {"same_day_carries": 1})

    def test_seconds_60_cross_date_fails(self):
        for day in ("2023/01/01", "2023/01/31", "2023/12/31"):
            with self.assertRaisesRegex(ValueError, "seconds=60"):
                self.consume(record(when=day,time="23:59:60.0"))

    def test_invalid_seconds_not_normalized(self):
        for t in ("01:20:60.1", "01:20:61.0", "01:60:60.0", "24:00:60.0"):
            with self.assertRaisesRegex(ValueError, "invalid reference UTC time"):
                self.consume(record(time=t))

    def test_invalid_moment_and_location(self):
        for txt in [record(moment=0), record(lat=95), record(depth=-1)]:
            with self.assertRaises(ValueError):
                self.consume(txt)


if __name__ == "__main__":
    unittest.main()
