import numpy as np
import pytest

from . import independent, report


def test_rebuild_both_sides():
    table = report.report()
    for side in ("early","late"):
        rows = table.query("panel=='all' and block==2 and side==@side")
        assert len(rows) == 7 and set(rows.events) == {182}
        for row, pair in zip(rows.itertuples(), independent.audit(side).values(), strict=True):
            np.testing.assert_allclose([row.delta_nats, row.gain], pair, atol=1e-9, rtol=0)
    assert (table.low <= table.high).all()


def test_quiet_day_pays_heldout_mass():
    late = report.ledgers()["late"]
    d = late[late.events==0]
    assert len(d) > 0
    _, _, (score, mu), (_, target) = next(report.arms(d))
    np.testing.assert_allclose(mu, target*d.check_exposure/d.v510_exposure)
    np.testing.assert_allclose(score, -mu)
    assert not np.allclose(mu, target)


def test_no_observed_count_in_multiplier():
    d = report.ledgers()["late"]
    expected = next(report.arms(d))[2][1]
    # Add a synthetic unit-intensity event and update the archived log rewards
    # consistently for each scale. The integrated penalty must remain unchanged.
    changed = d.assign(events=d.events+1, v510=d.v510+np.log(d.v510_scale),
                       check=d.check+np.log(d.v510_scale), repeat=d.repeat+np.log(d.repeat_scale))
    np.testing.assert_array_equal(expected, next(report.arms(changed))[2][1])
    with pytest.raises(ValueError):
        next(report.arms(d.assign(check_exposure=0)))


@pytest.mark.parametrize("block", [2,4])
def test_paired_circular_weeks(block):
    ix = report.draws(72, block)
    assert ix.shape == (10000, 72)
    assert (np.diff(ix.reshape(-1,block),axis=1)%72==1).all()
