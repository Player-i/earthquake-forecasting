"""Check concentration and averaging using exact synthetic scores."""
import numpy as np
import pandas as pd
import pytest

from forecast_v54 import diagnostics


def test_averaging_identity_and_exclusion():
    arms = ["geometry", "recovery", "context", "spatial", "visibility", "joint"]
    weights = np.array([[1, 1, 1, .5, 2, 4]]*6 + [[2]*6])
    frame = pd.DataFrame(np.log(weights), columns=arms)
    frame["dataset"], frame["events"] = "toy", 1
    frame["v52"] = np.log(weights[:, :3].mean(1))
    frame["v54"] = np.log(weights.mean(1))
    row = diagnostics.benchmark(frame).iloc[0]
    assert row.gain == pytest.approx(np.exp(row.component_nats + row.averaging_nats))
    assert row.averaging_nats > 0 and row.omit_gain == pytest.approx(1)
    frame.loc[0, "v54"] = -2
    with pytest.raises(ValueError, match="averaging"):
        diagnostics.benchmark(frame)


def test_concentration_keeps_quiet_days():
    rows = []
    for day, n, delta in [("2025-04-01", 1, .3), ("2025-04-02", 0, -.1),
                          ("2025-05-01", 2, .05)]:
        for model, change in [("base", 0), ("candidate", delta)]:
            rows.append(dict(sequence=day[:7], date=day, n=n, horizon=7,
                             model=model, cutoff=3., full=change-2.))
    result = diagnostics.concentration(pd.DataFrame(rows), "candidate", "base")
    np.testing.assert_allclose(result.delta, [.2, .05])
    np.testing.assert_allclose(result.gain_excluding_month, np.exp([.025, .2]))
