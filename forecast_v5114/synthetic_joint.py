"""Frozen synthetic V5.114 factorial experiment; no real data or fitted weights.

Run only after the protocol and source are committed. Outputs aggregate scores
and intervals, not synthetic reports or per-sequence outcomes.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np

from forecast_v5113.completeness import (
    Delays, IDENTITY_RECOVERY, ObservationLaw, Recovery, Report,
    omori_exposure, reporting_exposure,
)
from forecast_v5113.geometry import Cell, Source
from forecast_v5114.joint import conditional_spatial_probabilities, joint_arms

ISSUE = START = 3.0
END, VERIFY = 10.0, 11.0
C, ALPHA, BETA, Q = 0.05, 8.0, 2.0, 2.0
CALIBRATION, ASSESSMENT, BOOTSTRAP = 64, 256, 2000
SCENARIOS = (
    ("aligned_correct_law", "aligned", False),
    ("isotropic_correct_law", "isotropic", False),
    ("rotated_correct_law", "rotated", False),
    ("aligned_wrong_history_detection_law", "aligned", True),
)
COMPARISONS = (
    ("joint", "baseline"), ("joint", "geometry_only"),
    ("joint", "completeness_only"), ("joint", "rotation"),
    ("geometry_only", "baseline"), ("completeness_only", "baseline"),
)
LAW = ObservationLaw(Recovery((0.0, 0.5, 2.0), (0.25, 0.5, 1.0)),
                     Delays((0.0, 0.25, 1.0), (0.55, 0.30, 0.15)), -1.0)


def spatial_fixture():
    cells = tuple(Cell(x, x + 6, y, y + 6)
                  for x in (-9, -3, 3) for y in (-9, -3, 3))
    parent = Source(0.0, 0.0, 0.0, 0.01, 1.0, 4.0, "parent")
    history = tuple(Source(float(x), 0.0, -10.0, -9.0, 0.0, 4.0, f"context_{x}")
                    for i in range(2, 17, 2) for x in (-i, i))
    return conditional_spatial_probabilities(parent, cells, history, ISSUE, Q)


def sample(rng, truth_probability, wrong_history_detection, future_exposure):
    # Productivity is per finite mask. Preissue history and future targets
    # are independent conditional on this shared random productivity.
    amplitude = rng.gamma(ALPHA, 1 / BETA)
    total_history = int(rng.poisson(amplitude * omori_exposure(0.0, ISSUE, C)))
    origins = C * np.expm1(rng.random(total_history) * math.log1p(ISSUE / C))
    recovery = IDENTITY_RECOVERY if wrong_history_detection else LAW.recovery
    detected = rng.random(total_history) < np.array([recovery.at(float(t)) for t in origins])
    delays = rng.choice(LAW.delays.days, size=total_history, p=LAW.delays.mass)
    available = origins + delays
    # Generate histories observation-thinned, not imputed or backfilled.
    reports = [Report(f"invented_{i}", float(t), float(a))
               for i, (t, a, keep) in enumerate(zip(origins, available, detected))
               if keep and a < ISSUE]
    total_future = int(rng.poisson(amplitude * future_exposure))
    counts = rng.multinomial(total_future, truth_probability)
    return reports, counts


def comparison(delta, report_counts, indices):
    n = int(sum(report_counts))
    if n <= 0:
        raise ArithmeticError("undefined assessment per-report denominator")
    totals = np.sum(delta[indices], axis=1)
    denominators = np.sum(report_counts[indices], axis=1)
    usable = denominators > 0
    gains = np.exp(totals[usable] / denominators[usable])
    if not np.any(usable):
        raise ArithmeticError("no defined bootstrap per-report ratios")
    return {
        "delta_nats": float(np.sum(delta)),
        "delta_nats_per_sequence": float(np.mean(delta)),
        "delta_nats_per_sequence_95": [float(v) for v in np.quantile(totals / len(delta), [0.025, 0.975])],
        "gain_per_report": math.exp(float(np.sum(delta)) / n),
        "gain_per_report_95": [float(v) for v in np.quantile(gains, [0.025, 0.975])],
        "undefined_draws": int(np.sum(~usable)),
    }


def run():
    spatial = spatial_fixture()
    exposure = reporting_exposure(START, END, VERIFY, C, LAW.recovery, LAW.delays)
    # Same future population even under wrong *historical* law. Every
    # future origin is after full recovery, and worst delay ends by VERIFY.
    if not math.isclose(exposure, omori_exposure(START, END, C), abs_tol=1e-12):
        raise ArithmeticError("future exposure must match every scenario")
    out = []
    for i, (name, truth, wrong) in enumerate(SCENARIOS):
        cal_seed, assessment_seed = np.random.SeedSequence(5114 + i).spawn(2)
        cal_rng, assessment_rng = np.random.default_rng(cal_seed), np.random.default_rng(assessment_seed)
        calibration_visible, calibration_targets = 0, 0
        # No fit, selection, or use of these draws in the assessment code.
        for _ in range(CALIBRATION):
            reports, y = sample(cal_rng, spatial[truth], wrong, exposure)
            calibration_visible += len(reports)
            calibration_targets += int(sum(y))
        scores, means = {}, {}
        reports_count = []
        max_error = 0.0
        assessed_visible = 0
        for _ in range(ASSESSMENT):
            observed, y = sample(assessment_rng, spatial[truth], wrong, exposure)
            assessed_visible += len(observed)
            reports_count.append(int(sum(y)))
            predictions = joint_arms(observed, spatial, ISSUE, START, END, VERIFY,
                                     LAW, alpha=ALPHA, beta=BETA, c=C)
            for arm, prediction in predictions.items():
                score = prediction.log_probability(y)
                check = prediction.independent_log_probability(y)
                error = abs(score - check)
                if not math.isfinite(error) or error > 1e-10:
                    raise ArithmeticError("joint integrated likelihood disagrees with direct formula")
                max_error = max(max_error, error)
                scores.setdefault(arm, []).append(score)
                means[arm] = means.get(arm, 0.0) + prediction.regional_mean
        report_counts = np.array(reports_count, dtype=np.int64)
        boot = np.random.default_rng(15114 + i).integers(0, ASSESSMENT, size=(BOOTSTRAP, ASSESSMENT))
        comp = {f"{a}_vs_{b}": comparison(np.array(scores[a]) - np.array(scores[b]), report_counts, boot)
                for a, b in COMPARISONS}
        out.append({
            "scenario": name,
            "calibration_sequences": CALIBRATION,
            "calibration_visible_history_reports": calibration_visible,
            "calibration_target_reports": calibration_targets,
            "assessment_sequences": ASSESSMENT,
            "assessment_visible_history_reports": assessed_visible,
            "assessment_target_reports": int(np.sum(report_counts)),
            "assessment_zero_report_sequences": int(np.sum(report_counts == 0)),
            "total_log_likelihood_nats": {a: math.fsum(v) for a, v in scores.items()},
            "expected_report_counts": means,
            "comparisons": comp,
            "max_independent_score_error": max_error,
        })
    return {
        "status": "synthetic_only_complete",
        "real_catalog_values_read": False,
        "actual_assessment_score": None,
        "limitation": "Invented single-parent finite-mask Gamma-Poisson process. No real earthquake data, fitted V5 weights, independent operational forecast or real skill estimate. True geometry deliberately equals one of the fixed arms; shared regional productivity and spatially uniform observation law are simulation assumptions.",
        "scenarios": out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    path.write_text(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
