"""Independently replay the versioned score tables in CI."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from tools.verify_v52 import DEFAULT, verify


def test_published_scores():
    stats = verify()
    assert len(stats) == 105
    assert set(stats.dataset) == {"ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30",
                                  "WHITE_06", "SanJac_10", "SaltonSea_10"}
    # Jensen's inequality and the linear count correction constrain every pool.
    table = stats[stats.reference == "adaptive"].pivot(index="dataset", columns="model", values="nats")
    average = table[["geometry", "recovery", "context"]].mean(axis=1)
    assert (table.v52 >= average - 1e-12).all()


def test_side_checks():
    folder = DEFAULT / "diagnostics"
    listed = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        listed[Path(name).name] = digest
    assert set(listed) == {"null.csv", "ties.csv"}
    for name, digest in listed.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    null = pd.read_csv(folder / "null.csv")
    assert null.seed.tolist() == [1003, 2003, 3003]
    assert np.isfinite(null.to_numpy()).all()
    shifted = pd.read_csv(folder / "ties.csv")
    assert len(shifted) == 15 and shifted.changed_test_cells.eq(861).all()
    np.testing.assert_allclose(np.exp(shifted.nats), shifted.gain, rtol=1e-10)
