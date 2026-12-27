"""Check matched block coverage, calibration and the paired comparison table."""
from pathlib import Path

from .deep_report import report


def test_m3_external_replay():
    root = Path(__file__).resolve().parents[1]/'results'
    report(root/'forecast_external/deep', root/'v5.10/comparison/blocks.csv',
           root/'forecast_external/transfer/blocks.csv', check=True)
