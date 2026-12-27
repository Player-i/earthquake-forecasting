"""No external recordings, ObsPy, SeisBench or PyTorch needed for these tests."""
import numpy as np
import pandas as pd
import pytest

from .analysis import expand, fit
from .archive import panel, source
from .experiment import LEVELS, SAMPLES, batches, design, inject, make_probe
from .pickers import masks


def test_panel_and_sources():
    events = panel()
    assert len({s for e in events for s in e["sites"]}) == 24
    assert events[4]["name"] == "Ridgecrest"
    _, _, post = source(events[0], "DNR", "post")
    _, _, control = source(events[0], "DNR", "control")
    assert (post-control).total_seconds() == 7*86400


def test_shams_and_independent_scaling():
    w = np.ones((3, SAMPLES))
    probe = make_probe(np.random.default_rng(15).normal(size=(3, SAMPLES)), 1000)
    assert np.allclose(probe[:, [0, -1]], 0.)
    copies = inject(w, probe, 1100, 3.)
    np.testing.assert_array_equal(w, copies[0])
    np.testing.assert_allclose(copies[1]-w, (copies[2]-w)/2, atol=1e-15)
    copies[1] *= 3.
    np.testing.assert_array_equal(copies[0], w)
    with pytest.raises(ValueError):
        inject(w, probe, 2000, 1.)


def test_future_samples_cannot_change_noise_feature():
    signals = np.random.default_rng(4).normal(size=(3, 10000))
    waves = {k: (signals, 3000) for k in ("post", "control")}
    sites = [(waves, np.ones((3, 1200)), i, 1.) for i in [330, 399, 474]]
    trial = [(10, 1500, 800)]
    before = list(batches(sites, 4., trial))
    signals[:, 4500:] += 1e6
    after = list(batches(sites, 4., trial))
    for (a, arrivals, x), (b, _, y) in zip(before, after):
        assert a == b
        np.testing.assert_array_equal(arrivals, [1130, 1199, 1274])
        assert not np.array_equal(x, y)


def test_tolerance_and_station_masks():
    candidates = [np.array([50]), np.array([151]), np.array([251]), np.array([200]),
                  np.array([]), np.array([300])]
    assert masks(candidates, [100, 200, 300], 2).tolist() == [1, 6]


def test_sham_match_cannot_create_a_second_vote():
    events = panel()[:1]
    ledger = []
    for e, trials in design(events):
        for start, delay, lead in trials:
            for role in ("control", "post"):
                row = dict(event=e["event"], split=e["split"], background=role,
                           bin_start=start, delay_samples=delay, lead_samples=lead, noise_ratio=1.)
                for name in ("phase", "trigger"):
                    row.update({name + str(i): 1 if i == 0 else 3 for i in range(len(LEVELS))})
                ledger.append(row)
    df = pd.DataFrame(ledger)
    outcomes = expand(df, events)
    assert outcomes.raw.eq(1).all() and outcomes.recovered.eq(0).all()
    with pytest.raises(ValueError, match="calibration"):
        fit(outcomes.assign(split="test"), "noise")
    df.loc[0, "lead_samples"] += 1
    with pytest.raises(ValueError, match="Unpaired"):
        expand(df, events)
