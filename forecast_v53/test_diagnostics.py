"""Check the separately identified post hoc study and plot."""
import pandas as pd

from .archive import ROOT, digest, panel
from tools.plot_v53 import svg


def test_side_artifacts():
    output = ROOT.parent / "results/v5.3"
    checks = (output / "diagnostics/SHA256SUMS").read_text().splitlines()
    assert len(checks) == 2
    for line in checks:
        expected, path = line.split()
        assert digest(ROOT.parent / path) == expected
    assert (output / "recovery.svg").read_text() == svg(output)
    table = pd.read_csv(output / "diagnostics/amplitude.csv")
    keys = ["event", "detector", "background", "bin_start"]
    assert not table.duplicated(keys).any()
    assert set(table.event) == {e["event"] for e in panel() if e["split"] == "test"}
    assert set(table.detector) == {"phase", "trigger"}
    assert set(table.background) == {"control", "post"}
    assert set(table.bin_start) == {10, 30, 60, 180, 600}
    assert len(table) == 80 and table.n.eq(16).all()
    assert table.drop(columns=keys).apply(lambda col: col.between(0, 16)).all().all()
