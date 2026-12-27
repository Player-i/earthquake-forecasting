"""Regression checks that require neither a network connection nor model fitting."""
import numpy as np
import pytest

from . import replay, scoreboard


def test_independent_replication():
    rows, errors, stats = replay.replay()
    replay.compare(stats, replay.read(replay.HERE/"summary.csv"))
    assert len(stats) == 24 and len(rows) == 86
    assert max(errors.values()) < 1.e-7
    assert errors["v510"] < 1.e-8
    assert sum(b["events"] == 0 for b in rows) == 2


@pytest.mark.parametrize("field", ["v510_previous", "repeat_scale", "base_exposure",
                                   "v510_increment_104", "events", "start", "adaptive"])
def test_corrupt_history(field):
    data = replay.read(replay.HERE/"ledger.csv")
    data[73][field] = str(float(data[73][field])+2)
    with pytest.raises(ValueError):
        replay.validate(data, replay.reference())


def test_preserve_quiet_blocks_and_fixed_rival():
    a = [{"events": 1, "v510": -3., "A": -2., "B": -6.},
         {"events": 0, "v510": -1., "A": -4., "B": -1.}]
    result = scoreboard.window_stats(a, ("A", "B"))
    assert result["strongest"] == "A"
    assert result["gain"] == pytest.approx(np.exp(2.))
    assert result["v510_rank"] == 1
    assert result["low"] == ""


def test_rerank_in_each_draw():
    # The two competitors exchange places between resampled windows.
    draws = np.array([[1., 0., -1., -2.], [1., 0., -2., 1.]])
    np.testing.assert_allclose(scoreboard.ratio(draws), np.exp([1., -1.]))
    with pytest.raises(ValueError):
        scoreboard.ratio(np.zeros(4))


def test_aligned_rejects_partial_or_shifted_data():
    x, _, _ = replay.replay()
    b = replay.read(replay.ROOT/"challenge_rolling/blocks.csv")
    with pytest.raises(ValueError):
        scoreboard.aligned(x, b[:-1], scoreboard.REFIT)
    with pytest.raises(ValueError):
        scoreboard.aligned(x, b[::-1], scoreboard.REFIT)
    b[0]["refit_regional"] = "nan"
    with pytest.raises(ValueError):
        scoreboard.aligned(x, b, scoreboard.REFIT)


def test_full_table_and_integration_sensitivity():
    stats = scoreboard.check()
    expanded = [s for s in stats if s["group"] == "expanded"]
    assert len(stats) == 20 and len(expanded) == 4
    assert [x["entries"] for x in expanded] == [23]*4
    assert [x["v510_rank"] for x in expanded] == [1, 4, 1, 4]
    for x in expanded[::2]:
        assert x["low"] < 1 < x["high"]
    for x in expanded[1::2]:
        assert x["gain"] < 1 and x["low"] == ""


def test_all_draws_match_their_recorded_sufficient_stats():
    from challenge_ml import report as ml
    from challenge_recent import report as recent
    originals, _ = ml.reconstruct(replay.ROOT/"challenge_ml")
    additions = recent.ledger(replay.ROOT/"challenge_recent")
    for key in ("v510", "dense_v510"):
        np.testing.assert_allclose(originals[key], additions[key], rtol=0., atol=1.e-9)
