"""Unit checks on invented observations only; no assessment comparison."""
import math

import unittest
from contextlib import contextmanager


class _Approx:
    def __init__(self, expected, abs=1e-12):
        self.expected, self.abs = expected, abs

    def __eq__(self, actual):
        return math.isclose(actual, self.expected, rel_tol=1e-10, abs_tol=self.abs)


@contextmanager
def raises(exc, match=None):
    test = unittest.TestCase()
    with (test.assertRaisesRegex(exc, match) if match else test.assertRaises(exc)):
        yield


def approx(expected, abs=1e-12):
    return _Approx(expected, abs)


from forecast_v5113.completeness import (
    DETECTION_FLOOR,
    CountPrediction,
    Delays,
    IDENTITY_RECOVERY,
    IMMEDIATE_DELAY,
    ObservationLaw,
    Recovery,
    Report,
    forecast_arms,
    omori_exposure,
    reporting_exposure,
    visible_count,
)


def fixture():
    law = ObservationLaw(
        Recovery((0, 1, 3), (0.1, 0.6, 1)),
        Delays((0, 1), (0.5, 0.5)),
        known_at=-10,
    )
    reports = [Report("a", 0.2, 0.5), Report("b", 1.1, 2.0)]
    return law, reports


def test_recovery_saturates_and_recovers_monotonically():
    rec = Recovery((0, 0.5, 2, 4), (0, 0.1, 0.8, 1))
    assert rec.floor_active
    assert rec.probability == (0.25, 0.25, 0.8, 1.0)
    assert [rec.at(x) for x in (0, 0.5, 1.9, 2, 4, 99)] == [0.25, 0.25, 0.25, 0.8, 1.0, 1.0]
    assert not IDENTITY_RECOVERY.floor_active


def test_exact_recovery_delay_integral_against_closed_form():
    rec = Recovery((0, 1, 3), (0.1, 0.5, 1.0))
    delay = Delays((0, 1), (0.5, 0.5))
    c = 0.05
    early = 0.25 * math.log((1 + c) / c)
    # 0-delay exposure through 2.5; one-day delay through 1.5.
    a = early + 0.5 * math.log((2.5 + c) / (1 + c))
    b = early + 0.5 * math.log((1.5 + c) / (1 + c))
    expected = 0.5 * a + 0.5 * b
    assert reporting_exposure(0, 3, 2.5, c, rec, delay) == approx(expected, abs=1e-14)


def test_exact_exposure_matches_independent_midpoint_quadrature():
    rec = Recovery((0, 0.5, 2), (0.3, 0.75, 1.0))
    delay = Delays((0.5, 1), (0.4, 0.6))
    # Integrand knots lie on the midpoint mesh boundaries.
    n = 40_000
    width = 4 / n
    expected = math.fsum(
        rec.at((k + 0.5) * width)
        * delay.cdf(3 - (k + 0.5) * width)
        / ((k + 0.5) * width + 0.05)
        * width
        for k in range(n)
    )
    assert reporting_exposure(0, 4, 3, 0.05, rec, delay) == approx(expected, abs=2e-7)


def test_delay_visibility_exposure_not_full_window():
    delay = Delays((1.0,), (1.0,))
    assert reporting_exposure(0, 2, 2, 0.05, IDENTITY_RECOVERY, delay) == approx(omori_exposure(0, 1))
    assert reporting_exposure(2, 3, 2.9, 0.05, IDENTITY_RECOVERY, delay) == 0
    assert reporting_exposure(0, 2, 3, 0.05, IDENTITY_RECOVERY, delay) == approx(omori_exposure(0, 2))


def test_no_lookahead_and_no_duplicate_reports():
    law, early = fixture()
    a = forecast_arms(early, 3, 5, 12, 13, law)
    # Late records are ignored before examining event identity/chronology.
    augmented = early + [
        Report("a", 0.2, 0.6),  # duplicate visible record; one count
        Report("a", 99, 3.01),  # post-issue revision; ignored
        Report("c", 1.5, 3.0),  # strict availability guard
        Report("d", 3.5, 4.0),  # not yet visible
        Report("e", 6.0, 6.1),  # target event; invisible at issue
    ]
    b = forecast_arms(augmented, 3, 5, 12, 13, law)
    assert a == b
    assert all(arm.visible_reports == 2 for arm in a.values())
    assert all(arm.posterior_shape == 2.25 for arm in a.values())


def test_availability_and_origin_fail_closed():
    law, early = fixture()
    with raises(ValueError, match="conflicting"):
        visible_count(early + [Report("a", 0.21, 0.7)], 3)
    with raises(ValueError, match="chronological"):
        visible_count([Report("z", 2.0, 1.0)], 3)
    with raises(ValueError, match="chronological"):
        visible_count([Report("mainshock", 0.0, 0.1)], 3)
    with raises(ValueError, match="strictly before"):
        forecast_arms(early, 3, 5, 12, 14, ObservationLaw(law.recovery, law.delays, 3))
    only_delayed = ObservationLaw(IDENTITY_RECOVERY, Delays((1,), (1,)), -1)
    with raises(ValueError, match="delay support"):
        visible_count([Report("impossible", 2.9, 2.95)], 3, only_delayed)


def test_detection_correction_monotone_with_lower_detection_and_capped():
    rule = Delays((0, 0.5), (0.5, 0.5))
    reports = [Report("a", 0.1, 0.2), Report("b", 0.9, 1.0), Report("c", 1.0, 1.1)]
    results = [
        forecast_arms(reports, 4, 5, 12, 13, ObservationLaw(Recovery((0,), (q,)), rule, -1))
        for q in (1.0, 0.7, 0.25, 0.0)
    ]
    means = [r["corrected"].posterior_productivity_mean for r in results]
    assert means[0] < means[1] < means[2] == means[3]
    for r in results:
        h = r["corrected"].history_exposure
        h0 = r["no_detection_correction"].history_exposure
        assert DETECTION_FLOOR * h0 - 1e-14 <= h <= h0 + 1e-14
        assert r["corrected"].posterior_productivity_mean / r["no_detection_correction"].posterior_productivity_mean <= 1 / DETECTION_FLOOR


def test_history_only_ablations_share_reporting_and_physical_exposures():
    law = ObservationLaw(Recovery((0.0,), (0.5,)), Delays((1.0,), (1.0,)), -1)
    arms = forecast_arms([Report("a", 0.2, 1.2)], 2, 3, 5, 5, law)
    assert len({a.reported.exposure for a in arms.values()}) == 1
    assert len({a.physical_diagnostic.exposure for a in arms.values()}) == 1
    assert arms["corrected"].history_exposure == approx(0.5 * omori_exposure(0, 1))
    assert arms["no_detection_correction"].history_exposure == approx(omori_exposure(0, 1))
    assert arms["no_delay_correction"].history_exposure == approx(0.5 * omori_exposure(0, 2))
    assert arms["complete_history"].history_exposure == approx(omori_exposure(0, 2))
    assert arms["corrected"].reported.exposure == approx(0.5 * omori_exposure(3, 4))
    assert arms["corrected"].physical_diagnostic.exposure == approx(omori_exposure(3, 5))
    assert arms["corrected"].reported.mean < arms["corrected"].physical_diagnostic.mean


def test_identity_recovers_original_complete_omori_gamma_poisson():
    law = ObservationLaw(IDENTITY_RECOVERY, IMMEDIATE_DELAY, -1)
    arms = forecast_arms([Report("a", 0.1, 0.1)], 2, 3, 5, 5, law)
    assert len(set(arms.values())) == 1
    arm = arms["corrected"]
    a, b = 1.25, 2 + math.log(41)
    f = math.log((5 + 0.05) / (3 + 0.05))
    assert arm.posterior_shape == a
    assert arm.posterior_rate == approx(b)
    assert arm.reported.probability_any == approx(1 - (b / (b + f)) ** a)


def test_predictive_count_distribution_normalizes_and_matches_moments():
    pred = CountPrediction(2.25, 3.0, 1.25)
    p = [math.exp(pred.log_probability(k)) for k in range(200)]
    assert math.fsum(p) == approx(1, abs=1e-12)
    assert math.fsum(k * v for k, v in enumerate(p)) == approx(pred.mean, abs=1e-12)
    assert math.fsum((k - pred.mean) ** 2 * v for k, v in enumerate(p)) == approx(pred.variance, abs=1e-12)
    assert 1 - p[0] == approx(pred.probability_any)
    silent = CountPrediction(1.25, 2, 0)
    assert silent.log_probability(0) == 0 and silent.log_probability(1) == -math.inf
    assert silent.mean == silent.variance == silent.probability_any == 0


def test_invalid_observation_definitions_fail_closed():
    for factory in [
    lambda: Recovery((0, 1), (0.5, 0.4)),
    lambda: Recovery((0, 0), (0.25, 1)),
    lambda: Recovery((1,), (0.5,)),
    lambda: Recovery((0,), (1.01,)),
    lambda: Delays((0,), (0.8,)),
    lambda: Delays((-1,), (1,)),
    lambda: Delays((0, 0), (0.5, 0.5)),
    lambda: CountPrediction(1, 0, 0.5),
    lambda: omori_exposure(2, 1),
    ]:
        with raises(ValueError):
            factory()


def test_gap_and_deadline_do_not_update_productivity():
    law, reports = fixture()
    a = forecast_arms(reports, 3, 4, 5, 5, law)["corrected"]
    b = forecast_arms(reports, 3, 7, 8, 20, law)["corrected"]
    assert (a.visible_reports, a.history_exposure, a.posterior_shape, a.posterior_rate) == (
        b.visible_reports, b.history_exposure, b.posterior_shape, b.posterior_rate
    )
    with raises(ValueError, match="require issue"):
        forecast_arms(reports, 3, 2, 5, 7, law)
    with raises(ValueError, match="require issue"):
        forecast_arms(reports, 3, 4, 5, 4.9, law)


def load_tests(loader, suite, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    )
