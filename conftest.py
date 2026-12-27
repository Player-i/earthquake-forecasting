"""Bootstrap the repository's offline test environment."""
import os
from pathlib import Path

import pytest

# Load the installed-layout packages before pytest imports their nested
# test directories as namespace packages of the same names.
import etasfast
import fastprecursor

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("QUAKE_ROOT", str(ROOT))
os.environ.setdefault("QUAKE_WORKDIR", str(ROOT / ".cache" / "test-work"))

# These replay tests read historical outcomes in the evaluation checkout.
# Preserve the complete tests there. Never fetch a missing label in CI.
REPLAYS = {
    "acquisition/test_collect.py": {"test_historical"},
    "challenge_transfer/test_geonet.py": {
        "test_pinned_extract_and_score_identifiers", "test_reject_catalog_revision",
        "test_detect_altered_scores_or_inputs", "test_refit_excludes_evaluation_data_and_bootstrap_matches",
    },
    "challenge_transfer/test_refit.py": {"test_geonet_cold_replication"},
    "chron/test_engine.py": {
        "test_all_rounds_lock_and_locality", "test_external_absent_and_bounds",
        "test_future_changes_are_invisible", "test_issue_order_does_not_control_history",
    },
    "crossfield/test_search.py": {"test_export_matches_every_forecast"},
    "globalbench/test_benchmark.py": {"test_replay_entire_holdout"},
    "independent/test_checks.py": {"test_arithmetic"},
    "m4/test_model.py": {
        "test_path_uses_only_mature_active_labels", "test_recalibration_matches_direct_optimizer",
        "test_no_external_training_and_no_inactive_changes",
    },
    "m4binary/test_coverage.py": {"test_saved_coverage"},
    "m4binary/test_search.py": {
        "test_original_lock_and_structure", "test_first_crossing",
        "test_forward_counts_and_arithmetic", "test_excluded_label_cannot_influence_step_selection",
    },
    "stockman/test_calibrate.py": {"test_calibrated_ledger_coverage"},
}


def pytest_addoption(parser):
    parser.addoption("--closed-replay", action="store_true", help="Enable the archive-only replay checks")


def pytest_collection_modifyitems(config, items):
    archive = config.getoption("--closed-replay")
    if archive and not (ROOT / "CLOSED_ASSESSMENT.md").is_file():
        raise pytest.UsageError("Use the separate evaluation checkout and its replay script")
    agency = Path(os.environ["QUAKE_WORKDIR"]) / "adaptive/agency"
    for item in items:
        name = item.path.relative_to(ROOT).as_posix()
        if not archive and item.name.split("[")[0] in REPLAYS.get(name, ()):
            item.add_marker(pytest.mark.skip(reason="Closed assessment archive required"))
        if name in ("ranking/test_bayes.py", "adaptive/test_rj.py") and not agency.exists():
            item.add_marker(pytest.mark.skip(reason="Install OpenSHA reference files per adaptive/RJ.md"))

@pytest.fixture(autouse=True)
def portable_cascade(request, monkeypatch):
    """Use the verified pre-2017 release snapshot for Cascade's synthetic cutoff test."""
    if (request.node.path == ROOT / "cascade/test_cascade.py"
            and request.node.name == "test_synthetic_cutoff"):
        from cascade.portable import __main__ as portable
        monkeypatch.setattr(portable.search, "data", portable.inputs)
        monkeypatch.setattr(portable.search, "rule", portable.parent_snapshot)
        monkeypatch.setattr(portable.frozen, "rule", portable.parent_snapshot)
