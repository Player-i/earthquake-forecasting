"""Rebuild the published estimates from the station masks in normal CI."""
import json

import numpy as np
import pandas as pd

from .archive import ROOT, WEIGHTS, digest, panel
from .analysis import expand, calibration, summarize
from .experiment import design


def test_published_experiment():
    out = ROOT.parent / "results/v5.3"
    manifest = json.loads((out / "manifest.json").read_text())
    events = panel()
    assert manifest["experiment"] == "v5.3"
    assert manifest["weights"] == WEIGHTS
    files = {e["event"]+".csv" for e in events}
    assert set(manifest["outputs"]) == (files | {"calibration.json", "curves.csv",
                                                "quality.csv", "scores.csv", "summary.csv"})
    for name, h in manifest["outputs"].items():
        assert digest(out / name) == h
    for name, h in manifest["sources"].items():
        assert digest(ROOT / name) == h
    ledger = []
    for e, planned in design(events):
        table = pd.read_csv(out / (e["event"]+".csv"), float_precision="round_trip")
        for group in ("control", "post"):
            actual = table[table.background == group][["bin_start", "delay_samples", "lead_samples"]]
            np.testing.assert_array_equal(actual.to_numpy(), planned)
        ledger.append(table)
    outcomes = expand(pd.concat(ledger, ignore_index=True), events)
    assert len(outcomes) == 15360
    curves, summary = summarize(outcomes)
    scores, params = calibration(outcomes)
    for label, result in (("curves", curves), ("summary", summary), ("scores", scores)):
        published = pd.read_csv(out / (label + ".csv"), float_precision="round_trip")
        pd.testing.assert_frame_equal(result, published, check_dtype=False, atol=1e-6, rtol=1e-6)
    stored = json.loads((out / "calibration.json").read_text())
    for det, models in params.items():
        for kind, values in models.items():
            for key, value in values.items():
                np.testing.assert_allclose(value, stored[det][kind][key], atol=1e-5, rtol=1e-5)
