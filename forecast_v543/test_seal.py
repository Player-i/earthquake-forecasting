from unittest.mock import Mock
import pandas as pd
import pytest
from forecast_v543 import replay


def test_full_panel_clock(monkeypatch, tmp_path):
    d = replay.eligible()
    boundary = pd.Timestamp("2027-01-10T04:00:00Z").value
    monkeypatch.setattr(replay,"time_ns",lambda:boundary-1)
    remote = Mock()
    monkeypatch.setattr(replay,"get_labels",remote)
    with pytest.raises(ValueError,match="sealed"):
        replay.collect(d,tmp_path)
    with pytest.raises(ValueError,match="sealed"):
        replay.score(d,tmp_path,False)
    remote.assert_not_called()
    monkeypatch.setattr(replay,"time_ns",lambda:boundary)
    replay.require_mature(d)


def test_reject_early_subset():
    with pytest.raises(ValueError,match="entire sealed panel"):
        replay.require_mature(replay.eligible().iloc[:1])
