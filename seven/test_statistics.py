"""Synthetic calendar-block forecasts. No catalog or fit is required."""

import numpy as np
import pandas as pd
import pytest

from seven.statistics import SEED, summarize


def _blocks(counts, cuts=(3,)):
    records = []
    for cut in cuts:
        for model in ("etas", "calibrated", "v3"):
            for i, n in enumerate(counts):
                reward = n * ({"etas": 0, "calibrated": -1, "v3": 2}[model] + (3 - cut))
                expected = 3 if model == "v3" and not n else 1
                spread = 0.5 if model == "v3" else 0.25
                records.append(dict(catalog="A", period="p", cut=cut, target=4, model=model,
                                    block=i, start=30.0*i, end=30.0*(i+1), n=n, reward=reward,
                                    expected=expected, expected_1=expected-spread,
                                    expected_2=expected+spread))
    return pd.DataFrame(records)


def test_include_quiet_exposure_and_match_streams():
    scores, pairs = summarize(_blocks([1, 0, 3]))
    v3 = scores.set_index("model").loc["v3"]
    assert (v3.n_blocks, v3.n_active, v3.n) == (3, 2, 4)
    assert (v3.reward, v3.expected, v3.nats, v3.nats_per_target) == (8, 5, 3, 0.75)
    contrast = pairs.set_index("ref").loc["etas"]
    assert (contrast.delta_nats, contrast.delta_per_target) == (6, 1.5)
    np.testing.assert_allclose(
        [contrast.gain, contrast.gain_1, contrast.gain_2],
        np.exp([1.5, 1.5 + 0.75/4, 1.5 - 0.75/4]),
    )
    assert pairs.set_index("ref").loc["calibrated"].delta_nats == 10
    assert contrast.status_2 == contrast.status_6 == "short_panel"
    assert pd.isna(contrast.worst_drop6_gain)


def test_separate_panels_and_compare_only_matched_history_cuts():
    a = _blocks([1, 0, 1], (2, 2.5, 3))
    b = _blocks([6, 4], (2.5,))
    blocks = pd.concat([a, b.assign(catalog="B"), b.assign(period="q"), b.assign(target=5)])
    scores, pairs = summarize(blocks)
    assert len(scores) == 9 + 3 * 3
    assert len(pairs) == 3 * 2 + 2 * 3 + 3 * 2
    history = pairs.query("cut != ref_cut")
    assert (history.model == history.ref).all()
    assert (history.ref_cut == 3).all()
    assert (history.n == 2).all()
    np.testing.assert_allclose(history.delta_per_target, 3 - history.cut)
    assert (pairs.query("n == 10").model == "v3").all()
    shuffled = blocks.sample(frac=1, random_state=42)
    for original, reordered in zip((scores, pairs), summarize(shuffled)):
        pd.testing.assert_frame_equal(original, reordered)


@pytest.mark.parametrize(("size", "counts"), [
    (2, [1, 2, 0, 1, 1, 0, 3, 0, 1, 2, 1, 0, 1]),
    (6, [1, 2, 0, 1, 1, 0, 3, 0, 1, 2, 1, 0, 1]),
    (2, [1, 0, 0, 0, 0] * 4),  # some resamples have no targets
])
def test_paired_circular_bootstrap_including_partial_final_run(size, counts):
    counts = np.array(counts)
    row = summarize(_blocks(counts))[1].iloc[0]
    # Construct the calendar one column at a time from independently drawn starts.
    rng = np.random.default_rng([SEED, size])
    starts = rng.integers(len(counts), size=(10_000, int(np.ceil(len(counts)/size))))
    n = np.zeros(10_000)
    net = np.zeros(10_000)
    for t in range(len(counts)):
        block = (starts[:, t//size] + t%size) % len(counts)
        n += counts[block]
        net += np.where(counts[block] > 0, 2*counts[block], -2)
    assert row[f"status_{size}"] == "ok"
    keep = n > 0
    assert row[f"n_valid_{size}"] == keep.sum()
    np.testing.assert_allclose([row[f"lo_{size}"], row[f"hi_{size}"]],
                               np.percentile(np.exp(net[keep] / n[keep]), [2.5, 97.5]))


def test_worst_omitted_span_is_chronological_and_recomputes_denominator():
    data = _blocks([1] * 13)
    inside = data.block.between(3, 8)
    data.loc[inside & (data.model == "v3"), "reward"] = 6
    row = summarize(data)[1].iloc[0]
    assert (row.worst_drop6_start, row.worst_drop6_end) == (90, 270)
    assert row.worst_drop6_gain == pytest.approx(np.exp(2))


def test_empty_target_panel_retains_net_totals():
    scores, pairs = summarize(_blocks([0] * 16))
    assert scores.set_index("model").loc["v3"].nats == -48
    assert scores.nats_per_target.isna().all()
    assert (pairs.delta_nats == -32).all()
    assert pairs[["delta_per_target", "gain", "gain_1", "gain_2", "worst_drop6_gain"]].isna().all().all()
    for size in (2, 6):
        assert (pairs[f"status_{size}"] == "no_targets").all()
        assert (pairs[f"n_valid_{size}"] == 0).all()
        assert pairs[[f"lo_{size}", f"hi_{size}"]].isna().all().all()


@pytest.mark.parametrize(("counts", "status"), [
    ([1] + [0]*14 + [1], "clustered_targets"),
    ([1] + [0]*7 + [1] + [0]*7, "sparse_draws"),
    ([1]*16, "degenerate"),
])
def test_sparse_and_constant_gains_do_not_produce_false_precision(counts, status):
    row = summarize(_blocks(counts))[1].iloc[0]
    assert row.status_2 == status
    if status == "degenerate":
        assert row.n_valid_2 == 10_000
    else:
        assert 0 < row.n_valid_2 < 9500
    assert np.isnan(row.lo_2) and np.isnan(row.hi_2)


@pytest.mark.parametrize("change", ["missing", "duplicate", "model_n", "cut_n", "gap"])
def test_reject_misalignment(change):
    blocks = _blocks([1, 0, 1, 1], (2, 3))
    if change == "missing":
        blocks = blocks.drop(index=1)
    elif change == "duplicate":
        blocks = pd.concat([blocks, blocks.iloc[:1]])
    elif change == "model_n":
        blocks.loc[0, "n"] += 1
    elif change == "cut_n":
        blocks.loc[blocks.cut == 2, "n"] += 1
    else:
        blocks = blocks[blocks.block != 1]
    with pytest.raises(ValueError, match="block"):
        summarize(blocks)
