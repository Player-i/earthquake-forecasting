"""Fixed-issuance six-arm pooling on integrated native cell expected counts.

This is an adapter contract, not the fitted V5 ensemble. All inputs are
expected counts over one common fixed horizon and native reporting cells.
No network, training data, real catalog or target access.
"""
from dataclasses import dataclass
from math import lgamma, fsum, log
import numpy as np

ARMS = ("geometry", "recovery", "context", "spatial", "visibility", "joint")
HISTORY = 8
TEMPERATURE = 16.0
UNIFORM_HALF = .5


def need(condition, message):
    if not condition:
        raise ValueError(message)


def clock(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


@dataclass(frozen=True)
class Forecast:
    issue: int
    start: int
    end: int
    source_stamp: int
    cells: tuple
    rates: np.ndarray


@dataclass(frozen=True)
class Closed:
    forecast: Forecast
    release: int
    counts: np.ndarray


def native_rates(f):
    need(all(clock(x) for x in (f.issue, f.start, f.end, f.source_stamp))
         and f.source_stamp < f.issue <= f.start < f.end, "noncausal forecast clock")
    need(type(f.cells) is tuple and len(f.cells) > 0
         and len(set(f.cells)) == len(f.cells), "native cell inventory")
    a = np.asarray(f.rates, dtype=float)
    need(a.shape == (len(ARMS), len(f.cells)) and np.isfinite(a).all()
         and (a > 0).all(), "nonpositive or mismatched arm rates")
    return a


def target_counts(x, cells):
    y = np.asarray(x)
    need(y.dtype.kind in ("i", "u") and y.ndim == 1 and len(y) == cells
         and (y >= 0).all() and (y <= np.iinfo(np.int64).max).all(),
         "invalid native cell counts")
    return y.astype(np.int64)


def integrated_ll(rates, counts):
    """Integrated independent cell-Poisson log likelihood including zeros."""
    a = np.asarray(rates, dtype=float)
    need(a.ndim >= 1 and np.isfinite(a).all() and (a > 0).all(), "invalid integrated rates")
    y = target_counts(counts, a.shape[-1])
    fac = fsum(lgamma(int(n)+1) for n in y)
    with np.errstate(over="ignore", invalid="ignore"):
        ll = (np.log(a)*y - a).sum(axis=-1) - fac
    need(np.isfinite(ll).all(), "nonfinite integrated score")
    return ll


def independent_ll(rates, counts):
    """Poisson total + conditional multinomial; independent scalar arithmetic."""
    a = np.asarray(rates, dtype=float)
    y = target_counts(counts, len(a))
    need(a.ndim == 1 and np.isfinite(a).all() and (a > 0).all(), "invalid independent rates")
    total = fsum(map(float, a))
    n = sum(map(int, y))
    ll_n = n*log(total)-total-lgamma(n+1)
    ll_m = lgamma(n+1) - fsum(lgamma(int(z)+1) for z in y)
    ll_m += fsum(int(z)*log(float(v)/total) for z,v in zip(y,a) if z)
    return ll_n + ll_m


def forecast(current, history):
    """Use only complete prior label releases strictly before current.issue.

    Caller must independently authenticate source and release timestamps,
    construct exact matching native reporting cells, and enforce as-of access.
    A future or tied label release is ignored *before* label values are read.
    """
    a = native_rates(current)
    ready = []
    seen = set()
    windows = []
    for old in history:
        f = old.forecast
        need(f.issue < current.issue and f.end <= current.start, "overlapping or future forecast")
        need(f.issue not in seen, "duplicate previous issue")
        seen.add(f.issue)
        windows.append((f.start, f.end))
        need(f.cells == current.cells, "reporting cells differ")
        need(clock(old.release) and old.release >= f.end, "invalid label release timestamp")
        if old.release < current.issue and f.end <= current.issue:
            ready.append(old)
    windows.sort()
    need(all(a0[1] <= b0[0] for a0,b0 in zip(windows,windows[1:])), "overlapping previous windows")
    ready.sort(key=lambda x: x.forecast.issue)
    ready = ready[-HISTORY:]
    centered = []
    for old in ready:
        b = native_rates(old.forecast)
        v = integrated_ll(b, old.counts)
        with np.errstate(over="ignore", invalid="ignore"):
            offset = v - v.mean()
        need(np.isfinite(offset).all(), "nonfinite historical score offset")
        centered.append(offset)
    if centered:
        with np.errstate(over="ignore", invalid="ignore"):
            logits = np.sum(centered, axis=0) / TEMPERATURE
        need(np.isfinite(logits).all(), "nonfinite historical logits")
        z = np.exp(logits - logits.max())
        w = UNIFORM_HALF/len(ARMS) + (1-UNIFORM_HALF)*z/z.sum()
    else:
        w = np.full(len(ARMS),1/len(ARMS),dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        equal = a.mean(axis=0)
        pooled = w @ a
        equal_total, pooled_total = equal.sum(), pooled.sum()
        need(np.isfinite(equal_total) and np.isfinite(pooled_total)
             and equal_total > 0 and pooled_total > 0,
             "nonfinite or nonpositive pooled exposure")
        count_matched = pooled * (equal_total/pooled_total)
    need(all(np.isfinite(v).all() and (v > 0).all()
             for v in (equal, pooled, count_matched)),
         "nonfinite or nonpositive pooled forecast")
    return {"candidate":pooled,"equal":equal,"count_matched":count_matched,
            "weights":w,"prior_releases":len(ready)}
