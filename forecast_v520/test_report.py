"""Synthetic checks that do not depend on the outcome of either winter."""
import numpy as np
import pandas as pd
import pytest

from forecast_v520 import report


def mock_weeks():
    stamps = {(r["issue"], r["side"]): r["utc"] for r in report.schedule() if r["side"] != "label"}
    rows = []
    for j, ((issue, side), stamp) in enumerate(stamps.items()):
        i = j // 2
        n = i % 3
        r = dict(issue=issue, side=side, events=n, snapshot=stamp, latest_origin="2024-12-20",
                 assessment_seed=946000+i, check_seed=1046000+i, max_cell_error=.0001,
                 regional_reward=-10*n, log_multiplier=n)
        for name in report.BASES:
            r[name + "_scale"] = .8
            r[name + "_exposure"] = 1.
            r[name] = -10*n - 1.
            r[name + "_online"] = -10*n + n*np.log(.8) - .8
        for name, s, q in (("v510", .7, 2.), ("repeat", .6, 2.), ("check", .7, 3.)):
            if name != "check":
                r[name + "_scale"] = s
            r[name + "_exposure"] = s*q
            r[name] = -9*n + n*np.log(s) - s*q
        rows.append(r)
    return pd.DataFrame(rows)


def test_cartesian_draws():
    one, both = report.draws(False), report.draws(True)
    assert one.shape == (125, 5) and both.shape == (15625, 10)
    np.testing.assert_array_equal(one[:, 1:4:2], (one[:, :4:2]+1) % 5)
    assert set(map(tuple, both)) == {tuple(a)+tuple(b+5) for a in one for b in one}


def test_check_assessment_uses_own_mass_and_quiet_penalties(tmp_path):
    mock_weeks().to_csv(tmp_path/"weeks.csv", index=False)
    table = report.report(tmp_path, write=True)
    assert len(table) == 27
    assert report.report(tmp_path).equals(table)
    rows = table.query("panel=='combined' and contrast=='late' and reference=='fixed_095'")
    for r in rows.itertuples():
        q = 30 if r.model == "check" else 20
        s = .6 if r.model == "repeat" else .7
        assert r.reference_expected == pytest.approx(.95*q)
        assert r.delta_nats == pytest.approx(9*np.log(s/.95) - (s-.95)*q)
    with pytest.raises(FileExistsError):
        report.report(tmp_path, write=True)


def test_selection_in_each_draw_and_quiet_week():
    n = np.array([0, 1, 1])
    ix = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [0, 1, 2]])
    q = np.ones(3)
    a = np.array([-1., 0., -5.])
    b = np.array([-1., -4., 0.])
    row, winner = report.contrast(n, (np.zeros(3), q), [(a, q), (b, q)], ix)
    assert winner == 1 and row["excluded_draws"] == 1
    assert row["gain"] == pytest.approx(np.exp(5/2))
    assert row["low"] == pytest.approx(1.)
    assert row["high"] == pytest.approx(np.percentile([1., 1., np.exp(5/2)], 97.5))


@pytest.mark.parametrize("key,value", [("events", 8), ("snapshot", "2024-12-29T00:00:00+00:00"),
                                      ("assessment_seed", 1046000), ("max_cell_error", .002)])
def test_reject_broken_pairs(key, value):
    data = mock_weeks()
    data.loc[0, key] = value
    with pytest.raises(ValueError):
        report.summary(data)
