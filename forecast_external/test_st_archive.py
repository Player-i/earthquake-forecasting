"""Exercise the upstream integrity checks on tiny, local synthetic tables."""

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from . import st_archive as st
from . import st_audit


def frame():
    return pd.DataFrame({
        "index": range(5),
        "time_days": [1., 2., 3., 4., 5.],
        "longitude": -117., "latitude": 34., "x": 0., "y": 0., "magnitude": 3.,
        "step": [None, "train", "val", "test", None],
        "logli_t": -1., "logli_s": -2., "logli_ts": -3.,
        "loglam_t": 0., "loglam_ts": -2., "intlam": 1.,
    })


def test_pinned_loader(tmp_path, monkeypatch):
    table = frame()
    folder = tmp_path / "csv"
    folder.mkdir()
    path = folder / "toy_neural_neural_neural.csv"
    table.to_csv(path, index=False)
    monkeypatch.setitem(st.SHA256, "toy", sha256(path.read_bytes()).hexdigest())
    monkeypatch.setitem(st.PANELS, "toy", (1, 1, 1, 1, 1, -3.))
    assert st.read(tmp_path, "toy").step.eq("test").sum() == 1
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        st.read(tmp_path, "toy")


@pytest.mark.parametrize("column,value", [
    ("time_days", 3.), ("step", "val"), ("index", 1), ("logli_ts", 0.),
    ("logli_t", np.nan), ("intlam", .5), ("latitude", np.inf),
])
def test_invalid_targets(monkeypatch, column, value):
    table = frame()
    monkeypatch.setitem(st.PANELS, "toy", (1, 1, 1, 1, 1, -3.))
    table.loc[3, column] = value
    with pytest.raises(ValueError):
        st._validate(table, "toy")


def test_projection_and_snapshot_match():
    raw = frame().assign(time=["1981", "1982", "1983", "2015", "2016"],
                         latitude=[34., 35., 36., 34., 36.])
    old = raw.copy()
    old["index"] += 100
    old.loc[0, "longitude"] += .001
    old.loc[2, "magnitude"] += .1
    assert st_audit.shift_counts(old, raw) == {
        "repeated_in_test": {"matched": 1, "changed": 1},
        "unique_throughout": {"matched": 1, "changed": 0},
    }
    t = frame()
    st_audit.check_projection(t, (34., -117.))
    t.loc[4, "x"] += .001
    with pytest.raises(ValueError, match="projection"):
        st_audit.check_projection(t, (34., -117.))
