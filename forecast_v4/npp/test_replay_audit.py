"""Checks that require no external catalogs."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npp


def test_zero_background_draws():
    la, lo = npp.Base.uniform_in_region(None, 0, np.random.default_rng(1))
    assert la.size == lo.size == 0


def test_identity_correction():
    block = np.random.default_rng(104).integers(0, 25, 10000)
    base = np.full(25, 80.)
    L = np.full(block.size, .2)
    G = np.ones(block.size)
    corrected = npp.corrected_integrals(base, block, L, G)
    np.testing.assert_array_equal(corrected, base)
    assert npp.fixed_count_se(L * (G - 1), 2000) == 0.
    assert npp.block_boot(base - corrected, base) == (0., [0., 0.])


def test_total_conservation():
    rng = np.random.default_rng(1)
    block = rng.integers(0, 4, size=200)
    G = rng.lognormal(size=200)
    L = np.full(200, .5)
    base = np.full(4, 25.)
    estimate = npp.corrected_integrals(base, block, L, G)
    np.testing.assert_allclose(estimate.sum(), np.sum(L * G))
    np.testing.assert_allclose(npp.fixed_count_se(L * (G - 1), 100),
                               np.std(G, ddof=1) / np.sqrt(200))


def test_missing_step_fails_before_fitting(tmp_path):
    import run_adaptive
    with pytest.raises(FileNotFoundError, match="rescore_frozen"):
        run_adaptive.main(str(tmp_path), "SCEDC_30")
