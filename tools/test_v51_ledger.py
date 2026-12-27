"""Check the published v5.1 ledger from a clean checkout without downloaded catalogs."""
from tools.verify_v51 import verify


def test_v51_paired_scores():
    rows = verify()
    assert set(rows.dataset) == {
        "SCEDC_20", "SCEDC_25", "SCEDC_30", "ComCat_25", "WHITE_06", "SanJac_10", "SaltonSea_10"
    }
    assert len(rows) == 35
