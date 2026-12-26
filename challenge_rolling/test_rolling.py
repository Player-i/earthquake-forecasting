"""Offline regression checks for the refitted ETAS comparison."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from . import report

HERE = Path(__file__).resolve().parent
OUT = report.RESULTS / "challenge_rolling"


def blocks():
    return pd.read_csv(OUT/"blocks.csv", float_precision="round_trip")


def test_replay():
    rows = report.verify(OUT)
    assert list(rows.events) == [1050, 169, 32]
    assert list(rows.best_rival) == ["refit_adaptive_online", "refit_adaptive_online",
                                    "refit_adaptive"]
    np.testing.assert_allclose(rows.gain, [1.251405804, 1.104769867, 1.187734751], atol=1.e-8)
    assert rows.low_180d.iloc[0] > 1.
    assert rows.low_180d.iloc[1:].isna().all()


@pytest.mark.parametrize("key", report.BASES)
def test_predict_then_update(key):
    ledger = blocks()
    seen = mass = 0.
    for i, row in ledger.iterrows():
        if i in (0, 74):
            recent = exposure = 0.
        for suffix, n, q in (("_online", seen, mass), ("_reset", recent, exposure)):
            expected = max(.6, min(1.5, (200+n)/(200+q)))
            np.testing.assert_allclose(row[key+suffix+"_scale"], expected, rtol=1.e-11)
            count = row[key+"_exposure"]
            fitted = row[key]+count+row.events*np.log(expected)-expected*count
            np.testing.assert_allclose(row[key+suffix], fitted, rtol=1.e-11)
        seen += row.events
        recent += row.events
        mass += count
        exposure += count
    assert (ledger[key+"_reset_scale"][:74] == ledger[key+"_online_scale"][:74]).all()
    assert ledger[key+"_reset_scale"].iloc[74] == 1.
    assert ledger[key+"_online_scale"].iloc[74] != 1.


def test_fit_boundaries_and_hashes():
    record = json.loads((OUT/"manifest.json").read_text())
    assert report.digests([HERE/p for p in record["sources"]]) == record["sources"]
    assert [r["fit_reports"] for r in record["fits"]] == [13217, 14267]
    for year, fit in zip((2020, 2026), record["fits"], strict=True):
        assert fit["fit_end_exclusive"] == f"{year}-01-01 00:00:00"
        assert pd.Timestamp(fit["max_origin"]) < pd.Timestamp(fit["fit_end_exclusive"])
        assert fit["adaptive"]["k"] == 5
        assert fit["adaptive"]["floor"] == .05


def test_last_partial_period():
    ledger = blocks()
    assert ledger.end.iloc[73] - ledger.start.iloc[73] == 2.
    assert ledger.events.iloc[73] == 0
    for k in report.EXTRA:
        assert ledger[k].iloc[73] < 0.


def test_reject_changed_input():
    rows = blocks()
    rows.loc[4, "events"] += 1
    with pytest.raises(ValueError, match="Panel mismatch"):
        report.summarize(rows)
    rows = blocks()
    rows.loc[20, "refit_adaptive_online"] -= 1.
    with pytest.raises(AssertionError):
        report.summarize(rows)


def test_history_and_geometry_diagnostics():
    result = json.loads((OUT/"audit.json").read_text())
    check = result["prefix"]
    assert check["sampled_events"] == (blocks().events > 0).sum()
    assert check["closed_blocks"] == 85 and check["calibration_controls"] == 6256
    assert check["max_abs_difference"] < 1.e-9
    ledger = pd.concat([pd.read_csv(p) for p in report.INPUTS[1:]], ignore_index=True)
    for r in result["geometry"]:
        sub = ledger[(ledger.dataset == "SCEDC_30") & (ledger.start >= r["start"]) &
                     (ledger.end <= r["end"])]
        assert sub.events.sum() == r["events"]
        np.testing.assert_allclose(sub[r["model"]+"_exposure"].sum(), r["original"],
                                   rtol=1.e-8)
        delta = (r["spherical"] - r["original"])/r["events"]
        assert abs(delta) < 0.0002
        np.testing.assert_allclose(r["difference_per_report"], delta, atol=1.e-10)
