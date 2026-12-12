"""Offline verification on published ledgers and intentionally broken copies."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from forecast_v55 import verify


def test_detector_replay():
    assert verify.check_detector("v5.5") == 80
    if (verify.RESULTS / "v5.6/detection").is_dir():
        assert verify.check_detector("v5.6") == 80


@pytest.fixture
def single(tmp_path):
    original = verify.RESULTS / "v5.5/benchmark"
    meta = json.loads((original / "manifest.json").read_text())
    dataset = "SCEDC_30"
    meta["tasks"] = {dataset: meta["tasks"][dataset]}
    for filename in meta["outputs"]:
        table = pd.read_csv(original / filename, float_precision="round_trip")
        path = tmp_path / filename
        table[table.dataset == dataset].to_csv(path, index=False)
        meta["outputs"][filename] = sha256(path.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    return tmp_path


def test_partial_requires_exact_tasks(single):
    with pytest.raises(ValueError, match="tasks"):
        verify.check_benchmark(single)
    assert verify.check_benchmark(single, ["SCEDC_30"]) == 6


def test_source_and_output_hashes(single):
    meta = json.loads((single / "manifest.json").read_text())
    for part in ("sources", "outputs"):
        changed = {**meta, part: {**meta[part], next(iter(meta[part])): "0"*64}}
        (single / "manifest.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="changed file"):
            verify.check_benchmark(single, ["SCEDC_30"])


@pytest.mark.parametrize("table,column", [
    ("summary", "gain"), ("summary", "low_30d"), ("summary", "high_180d"),
    ("effects", "event_reward"), ("effects", "count_charge"), ("effects", "total_nats"),
    ("blocks", "v54"), ("blocks", "adaptive"), ("blocks", "events"),
])
def test_rehashed_inconsistency(single, table, column):
    path = single / f"{table}.csv"
    frame = pd.read_csv(path, float_precision="round_trip")
    frame.loc[0, column] += 1
    frame.to_csv(path, index=False)
    meta = json.loads((single / "manifest.json").read_text())
    meta["outputs"][path.name] = sha256(path.read_bytes()).hexdigest()
    (single / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises((ValueError, AssertionError)):
        verify.check_benchmark(single, ["SCEDC_30"])
