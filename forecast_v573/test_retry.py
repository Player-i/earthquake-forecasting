import pandas as pd
import pytest
from pathlib import Path
from hashlib import sha256
from forecast_v573.run import ROOT,PIN,validate

def test_access_lock_and_guard(tmp_path):
    p=ROOT/"results/v5.72/access.csv"
    assert sha256(p.read_bytes()).hexdigest()==PIN
    d=pd.read_csv(p)
    assert d.status.value_counts().to_dict()=={"ok":13,"failed":1}
    assert d[d.status=="failed"].http_status.item()==429
    with pytest.raises(FileNotFoundError):
        validate(p,tmp_path)
