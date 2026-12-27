"""Offline verification from the experiment artifacts. No model imports."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/stockman"


def read(name):
    return pd.read_csv(OUT/name, float_precision="round_trip")


def check_hash(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed input {path}")


def intervals(d, n):
    """Independently sum possible circular segments before drawing blocks."""
    rng = np.random.default_rng(527)
    values = []
    for length in (2, 6):
        full, remainder = divmod(len(n), length)
        index = rng.integers(len(n), size=(10_000, full+int(remainder > 0)))
        def total(x):
            y = np.stack([np.roll(x, -i) for i in range(length)]).cumsum(0)
            sums = y[-1, index[:, :full]].sum(1)
            if remainder:
                sums += y[remainder-1, index[:, -1]]
            return sums
        events = total(n)
        keep = events > 0
        values.extend(np.quantile(np.exp(total(d)[keep]/events[keep]), [.025, .975]))
    return values


def verify():
    selection = json.loads((OUT/"selection.json").read_text())
    check_hash(OUT/"initial_hashes.json", selection["baseline"])
    for f, digest in json.loads((OUT/"initial_hashes.json").read_text()).items():
        check_hash(ROOT/f, digest)
    check_hash(ROOT/"stockman/climb.py", selection["code"])
    check_hash(OUT/"rounds.csv", selection["rounds"])
    rounds = read("rounds.csv")
    np.testing.assert_array_equal(rounds["round"], np.arange(1, 31))
    np.testing.assert_array_equal(rounds.weight, selection["weights"])
    np.testing.assert_array_equal(rounds.accepted, rounds.weight > 0)
    np.testing.assert_allclose(rounds.before.to_numpy()[1:], rounds.incumbent.to_numpy()[:-1])
    np.testing.assert_allclose(rounds.incumbent, rounds[list(selection["initial"])].mean(axis=1))
    np.testing.assert_allclose(rounds.before.iloc[0], np.mean(list(selection["initial"].values())))
    for k, v in selection["final"].items():
        np.testing.assert_allclose(rounds[k].iloc[-1], v)
    assert rounds.weight.between(0, 1).all()
    assert (rounds.incumbent >= rounds.before).all()
    assert ((rounds.incumbent - rounds.before >= selection["min_step"]) == rounds.accepted).all()

    expected = {"official": ("2014-01-01", "2020-01-01", 2063, 195),
                "later": ("2020-01-01", "2026-01-01", 1050, 100),
                "continuation": ("2026-01-01", "2026-12-01", 169, 18)}
    scores, comparisons, ledger = map(read, ("scores.csv", "comparisons.csv", "blocks.csv"))
    groups = {}
    keys = ["period", "target", "cut", "model"]
    for key, frame in ledger.groupby(keys):
        period, target, cut, name = key
        a, z, n3, n4 = expected[period]
        days = lambda date: (pd.Timestamp(date)-pd.Timestamp("1981-01-01")).days
        edges = np.r_[np.arange(days(a), days(z), 30), days(z)]
        f = frame.sort_values("block").reset_index(drop=True)
        np.testing.assert_array_equal(f.start, edges[:-1])
        np.testing.assert_array_equal(f.end, edges[1:])
        assert f.n.sum() == (n3 if target == 3 else n4)
        assert (f.expected > 0).all()
        np.testing.assert_allclose(f.expected, (f.expected_1+f.expected_2)/2)
        np.testing.assert_allclose(f.loc[f.n == 0, ["reward", "temporal_reward"]], 0.)
        groups[key] = f
    assert len(groups) == len(scores) == 60 and not scores.duplicated(keys).any()
    assert len(comparisons) == 147
    for s in scores.itertuples():
        f = groups[s.period, s.target, s.cut, s.model]
        expected_count = f.expected.sum()
        ll = f.reward.sum()-expected_count
        tll = f.temporal_reward.sum()-expected_count
        np.testing.assert_allclose([s.expected, s.log_score, s.joint, s.temporal, s.spatial],
                                   [expected_count, ll, ll/s.n, tll/s.n, (ll-tll)/s.n])
    for s in comparisons.itertuples():
        a = groups[s.period, s.target, s.cut, s.model]
        b = groups[s.period, s.target, s.ref_cut, s.reference]
        np.testing.assert_array_equal(a.n, b.n)
        d = (a.reward-a.expected)-(b.reward-b.expected)
        n = int(a.n.sum())
        assert s.n == n
        np.testing.assert_allclose([s.nats, s.nats_per_event, s.gain, s.temporal_delta+s.spatial_delta],
                                   [d.sum(), d.sum()/n, np.exp(d.sum()/n), d.sum()/n], atol=1e-10)
        np.testing.assert_allclose([s.lo2, s.hi2, s.lo6, s.hi6],
                                   intervals(d.to_numpy(), a.n.to_numpy()), atol=1e-10)
    print(f"Verified all 30 search decisions, {len(groups)} scores and {len(comparisons)} contrasts.")


if __name__ == "__main__":
    verify()
