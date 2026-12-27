"""Small offline checks independent of any earthquake data or fitted forecasts."""
import numpy as np
import pandas as pd
import pytest

from stockman.summary import paired, summarize


def ledger():
    rows = []
    for cut, model_gains in ((3., [0, .05, .10, .02]), (2., [.2, .3, .5, .22])):
        for model, delta in zip(("etas", "initial", "climbed", "calibrated"), model_gains):
            for i, count in enumerate((1, 0, 0, 2, 1, 0, 0)):
                # Every model pays for quiet blocks, including a short tail.
                mass = 1 + (model == "climbed" and i == 6) * .4
                rows.append(dict(period="official", target=3., cut=cut, model=model,
                                 block=i, start=i*30, end=min(30*i+30, 185), n=count,
                                 reward=count*(-7 + delta), temporal_reward=count*(-3 + delta/4),
                                 expected=mass, expected_1=mass-.02, expected_2=mass+.02))
    return pd.DataFrame(rows).sample(frac=1, random_state=2)


def test_scores_and_gap():
    a, b = summarize(ledger())
    assert len(a) == 8
    assert len(b) == 18
    np.testing.assert_allclose(a.temporal + a.spatial, a.joint)
    np.testing.assert_allclose(b.temporal_delta + b.spatial_delta, b.nats_per_event, atol=1e-13)
    np.testing.assert_allclose(np.sqrt(b.gain_1 * b.gain_2), b.gain)
    # Four events, seven charges. Extra charge of 0.4 on the final quiet block.
    x = a[(a.cut == 2) & (a.model == "climbed")].iloc[0]
    assert x.n == 4 and x.blocks == 7
    assert x.joint == pytest.approx(-6.5 - 7.4/4)
    assert x.temporal == pytest.approx(-3 + .5/4 - 7.4/4)
    x = b[(b.cut == 2) & (b.model == "climbed") & (b.reference == "etas")]
    assert x[x.ref_cut == 3].iloc[0].log_gap_recovered == pytest.approx(.5)
    assert x[x.ref_cut == 3].iloc[0].gain == pytest.approx(np.exp(.4))
    assert x[x.ref_cut == 2].iloc[0].gain == pytest.approx(np.exp(.2))


def test_partial_initial_stage():
    d = ledger()
    scores, comparisons = summarize(d[(d.cut == 2) & d.model.isin(["etas", "initial"])])
    assert len(scores) == 2 and len(comparisons) == 1


def test_intervals_use_paired_blocks():
    out = paired([0, 0, .6, 0, 0, .3, 0, 0], [0, 0, 2, 0, 0, 1, 0, 0])
    for col in ["gain", "lo2", "hi2", "lo6", "hi6"]:
        assert out[col] == pytest.approx(np.exp(.3))
    with pytest.raises(ValueError):
        paired([-1, 1], [0, 0])


def test_reject_unpaired_data():
    d = ledger()
    with pytest.raises(ValueError, match="duplicate"):
        summarize(pd.concat([d, d[:1]]))
    with pytest.raises(ValueError, match="Noncontiguous"):
        summarize(d[d.block != 3])
    with pytest.raises(ValueError, match="Missing model"):
        summarize(d[(d.cut != 2) | (d.model != "etas")])
    d.loc[0, "n"] += 1
    with pytest.raises(ValueError, match="Unpaired"):
        summarize(d)
    d.loc[0, "expected_1"] += 1
    with pytest.raises(ValueError, match="integration streams"):
        summarize(d)
