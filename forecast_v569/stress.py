"""Post-hoc missing-report sensitivity on prior, locked monthly panels only."""
import argparse
import collections
import hashlib
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v564.audit import outcomes, read, release, rows

PINS = {
    63: "2c2517f6e577f9c97b183ff3e4195910ed29b65f3e44f9a36921338b01b7a927",
    64: "03fdd66ef898a0cee72140deec989043b2493fee784a0bb0a9beb517f4cd3ece",
}
TARGETS = "c580beae67340e2b01617ede302ff8f6f00afcbff27c982cb9d1b49769aa4cf5"


def logs(pair):
    a, b = pair
    if not 0 <= b <= a <= 1:
        raise ValueError("incoherent probabilities")
    p = np.maximum([1-a, a-b, b], 1e-6)
    return np.log(p / p.sum())


def reductions(delta, labels, mc, restricted=True):
    """At most one class change per affected window, upward only."""
    y = np.asarray(labels)
    m = np.asarray(mc)
    if (y.ndim != 1 or not len(y) or m.shape != y.shape or
            delta.shape != (len(y), 3) or not np.isin(y, [0, 1, 2]).all() or
            not np.isfinite(delta).all() or not np.isfinite(m).all()):
        raise ValueError("bad panel")
    classes = np.arange(3)
    eligible = (classes > y[:, None])
    if restricted:
        eligible &= np.array([np.inf, 2.95, 3.95]) < m[:, None]
    current = delta[np.arange(len(y)), y.astype(int)]
    worst = np.where(eligible | (classes == y[:, None]), delta, np.inf).min(axis=1)
    return current, current - worst


def curve(current, loss):
    ordered = np.sort(loss, axis=-1)[..., ::-1]
    unchanged = np.sum(current, axis=-1, keepdims=True)
    steps = np.concatenate([np.zeros_like(unchanged), ordered.cumsum(axis=-1)], axis=-1)
    return np.exp((unchanged - steps) / current.shape[-1])


def paired(current, loss):
    """Exact ordered bootstrap via multiplicities. Re-optimize each draw."""
    n = len(current)
    groups = list(itertools.combinations_with_replacement(range(n), n))
    weights = np.array([
        math.factorial(n) // math.prod(math.factorial(k)
                                       for k in collections.Counter(g).values())
        for g in groups
    ])
    if weights.sum() != n**n:
        raise ValueError("incomplete bootstrap")
    estimates = curve(current[np.array(groups)], loss[np.array(groups)])
    bounds = []
    for x in estimates.T:
        order = x.argsort()
        ix = np.searchsorted(weights[order].cumsum(), np.array([0.025, 0.975])*n**n)
        bounds.append(x[order[ix]])
    return np.array(bounds)


def first_at_most(gains, target):
    return next((i for i, x in enumerate(gains) if x <= target), -1)


def evaluate(version, work, data):
    if not __debug__:
        raise RuntimeError("audit requires assertions")
    root = Path("results") / f"v5.{version}"
    manifest = root/"manifest.csv"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == PINS[version]
    if version == 64:
        assert hashlib.sha256((root/"responses.csv").read_bytes()).hexdigest() == TARGETS
    issues = rows(manifest)
    n = len(issues)
    assert len({r["event"] for r in issues}) == n and n in (5, 9)
    forecasts = [release(r, work) for r in issues]
    mc = [read(work/"raw"/r["update_time"]/"forecast.json", r["forecast_sha256"])
          ["model"]["parameters"]["Mcat"] for r in issues]
    labels = outcomes(version, work, root, issues, forecasts, data)
    for key, name in [("nested", "V5.29"), ("candidate", "V5.63")]:
        delta = np.array([logs(p[key])-logs(p["usgs"]) for p, _ in forecasts])
        [prior] = [r for r in rows(root/"summary.csv")
                   if r["reference"] == "usgs" and r["target"] == "joint" and
                   r["model"] == key and r["panel"] == "all"]
        assert int(prior["groups"]) == int(prior["decisions"]) == n
        assert sum(y >= 1 for y in labels) == int(prior["m3_hits"])
        assert sum(y >= 2 for y in labels) == int(prior["m4_hits"])
        for restricted in [True, False]:
            current, loss = reductions(delta, labels, mc, restricted)
            gains = curve(current, loss)
            assert abs(gains[0] - float(prior["gain"])) < 1e-10
            bounds = paired(current, loss)
            for k, (gain, (low, high)) in enumerate(zip(gains, bounds, strict=True)):
                yield dict(panel=f"V5.{version}", model=name, reference="issued_USGS",
                           scenario="below_Mcat" if restricted else "unrestricted",
                           n=n, budget=k, worst_gain=gain, low=low, high=high,
                           first_le_130=first_at_most(gains, 1.30),
                           first_le_parity=first_at_most(gains, 1.0))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work63", "work64", "output"):
        args.add_argument(name, type=Path)
    opt = args.parse_args()
    result = pd.DataFrame([r for v, w in [(63, opt.work63), (64, opt.work64)]
                           for r in evaluate(v, w, opt.data)])
    result.to_csv(opt.output, index=False, mode="x", float_format="%.10g")
    print(result[result.budget == 1].to_string(index=False))
