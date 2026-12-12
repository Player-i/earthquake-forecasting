"""Run via python -m unittest discover -s <script directory> -p test_verify_scores.py."""
import csv
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import verify_scores as audit
else:
    import verify_scores as audit


class ScoreChecks(unittest.TestCase):
    # Running from the repository root keeps the verifier location independent.
    folder = Path("results/v5.10")

    def test_frozen_results(self):
        result = audit.verify(self.folder)["six_etas"]
        for task, wins in zip(audit.TASKS, (73, 72, 58)):
            row = result["tasks"][task]
            self.assertEqual(row["best_rival"], "adaptive_online")
            self.assertEqual(row["complete_30d"], dict(wins=wins, total=73))
            self.assertEqual(row["complete_180d"], dict(wins=12, total=12))
        self.assertAlmostEqual(result["median_gain"], 1.40639440861663)
        omitted = result["omit_180d"]
        self.assertEqual(omitted["windows"], 68)
        self.assertAlmostEqual(omitted["min_median_gain"], 1.38378292453394)
        self.assertAlmostEqual(omitted["max_median_gain"], 1.42158620719865)

    def test_score_winners_can_change(self):
        rows = [dict(events=1, v510=0., a=1., b=-2.) if i % 2 == 0 else
                dict(events=1, v510=0., a=-2., b=1.) for i in range(74)]
        result = audit.evaluate({"case": rows}, ("a", "b"))["tasks"]["case"]
        self.assertEqual(result["complete_30d"]["wins"], 0)
        self.assertEqual(result["complete_180d"]["wins"], 12)
        self.assertGreater(result["gain"], 1)

    def test_additional_rival_tie_and_malformed_inputs(self):
        source = self.folder / "comparison/blocks.csv"
        rows = audit.read_csv(source, audit.KEYS)
        keys = (*audit.KEYS, "outside")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rivals.csv"

            def write(**changes):
                with path.open("w", newline="") as output:
                    writer = csv.DictWriter(output, fieldnames=keys)
                    writer.writeheader()
                    for i, row in enumerate(rows):
                        record = {k: row[k] for k in audit.KEYS}
                        record["outside"] = row["v510"]
                        if i == 1:
                            record.update(changes)
                        writer.writerow(record)

            write()
            expanded = audit.verify(self.folder, path)["expanded"]
            self.assertEqual(expanded["median_gain"], 1.)
            self.assertEqual(expanded["tasks"]["SCEDC_20"]["complete_30d"]["wins"], 0)
            for change in (dict(events=113), dict(events=-1), dict(events=2.5),
                           dict(start=14244), dict(end=14305), dict(outside="nan")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    write(**change)
                    audit.verify(self.folder, path)

    def test_update_must_use_completed_history(self):
        records = audit.panels(self.folder / "comparison/blocks.csv")["SCEDC_20"]
        old = audit.panels(self.folder / "benchmark/blocks.csv")["SCEDC_20"]
        states = audit.panels(self.folder / "benchmark/state.csv", state=True)["SCEDC_20"]
        states[1]["previous_n"] += 1
        with self.assertRaisesRegex(ValueError, "previous count"):
            audit.replay(records, old, states)
        states[1]["previous_n"] -= 1
        records[0]["adaptive_scale"] = records[1]["adaptive_scale"]
        with self.assertRaisesRegex(ValueError, "multiplier"):
            audit.replay(records, old, states)
        records[0]["adaptive_scale"] = 1
        records[-1]["regional_online"] += 1
        with self.assertRaisesRegex(ValueError, "updated score"):
            audit.replay(records, old, states)


if __name__ == "__main__":
    unittest.main()
