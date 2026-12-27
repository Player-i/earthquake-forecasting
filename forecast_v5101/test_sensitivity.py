import unittest
from collections import Counter
from forecast_v596 import score
from forecast_v5101.sensitivity import sensitivity

class TestSensitivity(unittest.TestCase):
    def test_count_sensitivity_matches(self):
        p={(1,2,3):2.,(1,2,4):1.}
        q={(1,2,3):1.,(1,2,4):2.}
        days=[Counter() for _ in range(score.NDAYS)]
        days[0]=Counter({(1,2,3):2})
        days[60]=Counter({(1,2,4):1})
        a=score.calculate(p,q,days,300)
        s=sensitivity(p,q,days,300,{"hypothetical_extra_rows":100},a)
        self.assertEqual(s["hypothetical_calibration_rows"],400)
        self.assertTrue(s["paired_contrasts_and_gates_unchanged"])
        self.assertTrue(s["scenario_not_true_earthquake_rate_bound"])
    def test_negative_sensitivity_rejected(self):
        with self.assertRaises(ValueError):
            sensitivity({}, {}, [], 5,{"hypothetical_extra_rows":-1},{})
