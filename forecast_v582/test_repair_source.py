from pathlib import Path
import json

import pytest

from forecast_v578 import audit_source as frozen
from .repair_source import REPAIRS, INHERITED, _prior_rows, _copy_verified, run


def _synthetic_prior():
    rows = [{"name": name, "status": "ok"} for name in INHERITED]
    rows += [{"name": name, "status": "blocked", "url": frozen.SOURCES[name][0],
              "error": "HTTP Error 404: Not Found"} for name in REPAIRS]
    return {"status": "blocked", "assessment_score": None,
            "actual_artifact_transform_authenticated": False, "source_access": rows}


def test_only_exporter_path_changes():
    assert len(INHERITED) == 23
    assert len(REPAIRS) == 2
    for name, (url, digest) in REPAIRS.items():
        assert frozen.SOURCES[name][0].replace("web_export.py", "web/export.py") == url
        assert frozen.SOURCES[name][1] == digest
        assert url.endswith("floatcsep/postprocess/web/export.py")


def test_prior_inventory_rejects_ambiguity():
    p = _synthetic_prior()
    assert len(_prior_rows(p)) == 25
    p["source_access"].append(p["source_access"][0])
    with pytest.raises(ValueError):
        _prior_rows(p)


def test_prior_cache_hash_and_size_required(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"synthetic source")
    data = a.read_bytes()
    row = {"size": len(data), "sha256": frozen.sha256(data)}
    _copy_verified(a, b, row)
    assert a.read_bytes() == b.read_bytes()
    a.write_bytes(b"modified source")
    with pytest.raises(ValueError):
        _copy_verified(a, b, row)


def test_missing_prior_remains_blocked(tmp_path):
    result = run(tmp_path / "absent.json", tmp_path / "old", tmp_path / "new")
    assert result["status"] == "blocked"
    assert result["assessment_score"] is None
    assert result["actual_artifact_transform_authenticated"] is False
    assert not result["repair_access"]
    assert not (tmp_path / "new").exists()
    json.dumps(result)
