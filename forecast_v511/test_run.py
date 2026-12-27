"""Count ablation and ledger integrity checks."""
import numpy as np
import pytest

from . import run


def original():
    return run.prior.read(run.prior.DEFAULT/"weeks.csv")


def test_ledger_and_selection():
    table = run.verify()
    assert len(table) == 6
    assert table.events.eq(107).all()
    best = table.iloc[2]
    earlier = run.prior.read(run.prior.DEFAULT/"summary.csv").iloc[-1]
    assert best.selected == earlier.best_rival
    for key in ("gain", "low", "high"):
        assert best[key] == pytest.approx(earlier[key], abs=1e-12)


def test_quiet_weeks_retain_integrals():
    w = run.ablate(original())
    quiet = w[w.events == 0]
    assert len(quiet) == 6
    for k in run.BASELINES:
        np.testing.assert_allclose(quiet[k], -quiet[k+"_exposure"])
        np.testing.assert_allclose(quiet["v510_vs_"+k], quiet[k+"_exposure"]-quiet.v510_exposure)


@pytest.mark.parametrize("field", ["repeat_scale", "v510_exposure", "repeat_mc_var", "log_multiplier"])
def test_disagreement_rejected(field):
    w = original()
    w.loc[1, field] += .01
    with pytest.raises(AssertionError):
        run.ablate(w)
