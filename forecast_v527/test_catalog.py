from datetime import date
import pytest

from forecast_v527 import catalog


def test_epochs_and_frozen_alignment():
    dates = [date(y,1,1) for y in (1981,1985,2014,2020,2026)] + [date(2026,12,1)]
    assert [(d-dates[0]).days for d in dates] == catalog.EDGES
    assert list(catalog.annual()) == list(range(2020,2027))
    assert list(map(sum,catalog.COUNTS.values())) == [139511,52191,15708]


def test_reject_corrupt_download(tmp_path):
    (tmp_path / "SCEDC_catalog.csv").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Wrong catalog"):
        catalog.source(tmp_path,catalog.NPP,catalog.NPP_SHA)


def test_no_raw_exports_to_project():
    with pytest.raises(ValueError, match="outside"):
        catalog.export(catalog.ROOT / "results" / "v5.27")
