"""Synthetic release checks. No archive or catalog is needed."""
from hashlib import sha256
import pytest
from tools.check_release import FLAG, check

def test_no_assessment_files_in_development(tmp_path):
    path = "scores.csv"
    (tmp_path / path).write_bytes(b"fixture")
    closed = {"archive.csv": sha256(b"fixture").hexdigest()}
    for item in [FLAG, path, "archive.csv", "results/new/evaluation/y.csv", "local.csv"]:
        with pytest.raises(ValueError):
            check(tmp_path, {item}, closed, {"local.csv"}, False)
    (tmp_path / path).write_bytes(b"other")
    check(tmp_path, {path}, closed, {"local.csv"}, False)

def test_replay_needs_complete_pinned_files(tmp_path):
    closed = {"archive.csv": sha256(b"fixture").hexdigest()}
    files = {FLAG, *closed}
    (tmp_path / "archive.csv").write_bytes(b"fixture")
    check(tmp_path, files, closed, set(), True)
    for subset in [{FLAG}, {"archive.csv"}]:
        with pytest.raises(ValueError):
            check(tmp_path, subset, closed, set(), True)
    (tmp_path / "archive.csv").write_bytes(b"different")
    with pytest.raises(ValueError):
        check(tmp_path, files, closed, set(), True)
