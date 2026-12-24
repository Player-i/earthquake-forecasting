import ast
import json
import pytest

from .audit_source import (
    SOURCES, _checked_expr, _synthetic_scale, _tree_entry, git_blob, run,
    verify_sources,
)


def test_allowlisted_source_names_and_git_blob():
    assert len(SOURCES) == 16
    for url, digest in SOURCES.values():
        assert url.startswith("https://raw.githubusercontent.com/")
        assert len(digest) == 64
        assert url.endswith((".py", ".yml"))
        assert "catalog.json" not in url and ".hdf5" not in url
    assert git_blob(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_synthetic_arithmetic_checks_exact_ast():
    loader = ast.parse("""
time_horizon = decimal_year(end_date) - decimal_year(start_date)
scale = time_horizon / fc_unit if fc_unit else 1.0
""")
    result = _synthetic_scale(loader)
    assert result["windows"] == 90
    assert result["unit_none_identity"]
    assert result["unit_1_min"] == pytest.approx(1/365, abs=5e-13)
    assert result["unit_1_max"] == pytest.approx(1/365, abs=5e-13)
    with pytest.raises(ValueError):
        _checked_expr(ast.parse("scale = malicious()"), "scale = time_horizon / fc_unit if fc_unit else 1.0")


def test_tree_metadata_fails_closed():
    sha = "a" * 40
    entry = {"path": "models.yml", "sha": sha, "type": "blob"}
    tree = {"tree": [entry], "truncated": False}
    assert _tree_entry(tree, "models.yml", "blob") == sha
    assert _tree_entry(tree, "config.yml", "blob") is None
    for bad in (
        {"tree": [entry, entry]},
        {"tree": [entry], "truncated": True},
        {"tree": [dict(entry, sha="../unauthorized")]},
        {"tree": [dict(entry, type="tree")]},
    ):
        with pytest.raises(ValueError):
            _tree_entry(bad, "models.yml", "blob")


def test_replay_missing_sources_blocks_without_scoring(tmp_path):
    result = run(tmp_path, collect=False)
    assert result["status"] == "blocked"
    assert result["actual_artifact_transform_authenticated"] is False
    assert result["assessment_score"] is None
    assert all(row["status"] == "blocked" for row in result["source_access"])
    assert not list(tmp_path.iterdir())
    json.dumps(result)


def test_byte_pins_require_exact_sources():
    with pytest.raises(ValueError):
        verify_sources({name: b"" for name in SOURCES})
