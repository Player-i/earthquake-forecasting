"""Fast tests for the pinned transfer and its independently checkable ledger."""
import csv

import numpy as np
import pandas as pd
import pytest

from . import geonet, verify


def test_raw_threshold_is_before_rounding_and_only_earthquakes_are_used():
    csv_text = """publicid,eventtype,origintime,latitude,longitude,magnitude
c,other,2016-01-01T00:00:00.000Z,-40,170,4.1
b,earthquake,2017-01-01T00:00:00.000Z,-40,170,4.15
a,earthquake,2016-01-01T00:00:00.000Z,-40,170,4.0
d,earthquake,2018-01-01T00:00:00.000Z,-40,170,3.999
e,earthquake,2026-01-01T00:00:00.000Z,-40,170,7.9
f,earthquake,2016-01-01T00:00:00.000Z,-48.01,170,5.2
"""
    kept = list(csv.DictReader(geonet.filtered(csv_text.encode()).decode().splitlines()))
    assert [(r["Id"], r["magnitude"]) for r in kept] == [("a", "4.0"), ("b", "4.2")]


def test_pinned_extract_and_score_identifiers():
    best, ratio = verify.verify(verify.RESULTS)
    assert best == "adaptive"
    assert ratio == pytest.approx(1.33248400486845)


def test_reject_catalog_revision(tmp_path):
    changed = tmp_path/"catalog.csv"
    changed.write_bytes(geonet.checked() + b"\n")
    with pytest.raises(ValueError, match="Different GeoNet"):
        geonet.checked(changed)


@pytest.mark.parametrize("field", ["events", "v510_previous_mass", "repeat_scale",
                                   "adaptive_online", "regional", "log_factor"])
def test_detect_altered_scores_or_inputs(field):
    def rows(name):
        with (verify.RESULTS/name).open() as f:
            return list(csv.DictReader(f))

    ledger = rows("blocks.csv")
    ledger[4][field] = str(float(ledger[4][field])+.1)
    with pytest.raises(ValueError, match="Mismatch"):
        verify.audit(ledger, rows("summary.csv"))


def test_refit_excludes_evaluation_data_and_bootstrap_matches():
    from . import run

    data, history = run.catalog()
    assert len(history) == 5192
    assert history.time.max() < pd.Timestamp("2016-01-01")
    assert len(data["test_idx"]) == 2414
    blocks = pd.read_csv(verify.RESULTS/"blocks.csv")
    summary = pd.read_csv(verify.RESULTS/"summary.csv")
    pd.testing.assert_frame_equal(run.summarize(blocks), summary, atol=1e-9, rtol=0)
    np.testing.assert_allclose(blocks.control_mass.sum(), blocks.regional_exposure.sum(), rtol=1e-8)


def test_independent_assessment_and_deleting_one_group():
    from . import assessment, run

    blocks = pd.read_csv(verify.RESULTS/"blocks.csv")
    controls = pd.read_csv(verify.RESULTS/"assessment.csv")
    assert controls["count"].sum() == 52177
    ratios = assessment.ratios(blocks, controls)
    assert ratios == pytest.approx({"v510": 1.35057358, "repeat": 1.35460637}, rel=1e-7)
    # Delete one consecutive group at a time while keeping the fitted paths.
    grouped = blocks.groupby(np.arange(len(blocks))//6).sum(numeric_only=True)
    omitted = grouped.sum() - grouped
    best = omitted[list(run.RIVALS)].max(axis=1)
    gains = np.exp((omitted.v510 - best)/omitted.events)
    np.testing.assert_allclose([gains.min(), gains.max()], [1.31709408, 1.34407647])
