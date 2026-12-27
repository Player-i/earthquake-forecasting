"""Offline OpenSHA Bayesian Reasenberg–Jones replay with fixed Mc. See BAYES.md."""
import os
from pathlib import Path

import numpy as np

from adaptive import rj


_MC = 3.
_HISTORY_DAYS = 2.
_HISTORY_MS = 172_800_000


def _counts(f, h):
    """Count the same nominal M3+ reports used by the other study models."""
    if f["id"].isna().any() or h["id"].isna().any():
        raise ValueError("Missing seed id")
    ms, mag = h[["ms", "mag"]].to_numpy(dtype=float).T
    if not np.isfinite([ms, mag]).all() or np.any((ms <= 0) | (ms > _HISTORY_MS)):
        raise ValueError("Expected finite observations in the first 48 hours after the seed")
    if np.any(mag < _MC - .05):
        raise ValueError("Expected nominal M3+ observations")
    sizes = h.groupby("id", sort=False).size()
    return sizes.reindex(f["id"], fill_value=0).to_numpy(dtype=float)


def _integral(start, duration, params):
    """Integral of (t+c)^(-p), with time in days."""
    t = start + params["cValue"]
    z = 1. - params["pValue"]
    log_ratio = np.log1p(duration / t)
    return log_ratio if z == 0. else t ** z * np.expm1(z * log_ratio) / z


def _posterior(mag, n, params):
    # getPDF_a() uses all 401 entries, including the generic model's tails.
    a = rj._A
    variance = (params["aValue_sigma0"] ** 2
                + params["aValue_sigma1"] ** 2 / 10. ** np.maximum(mag, 6.))
    log_prior = -.5 * (a - params["aValue_mean"]) ** 2 / variance[:, None]

    # All event time terms in the log likelihood are constant across a.
    exposure = _integral(0., _HISTORY_DAYS, params)
    mu = exposure * 10. ** (a + params["bValue"] * (mag[:, None] - _MC))
    log_weight = log_prior + n[:, None] * a * np.log(10.) - mu
    w = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)

    # apcFinish clips at most 1e-4 of posterior mass, preserving tied groups.
    ordered = np.sort(w, axis=1)
    first = (ordered.cumsum(axis=1) <= 1.e-4).sum(axis=1)
    cutoff = ordered[np.arange(len(n)), first]
    w[w < cutoff[:, None]] = 0.
    return w / w.sum(axis=1, keepdims=True)


def _forecast(mag, start, n, params):
    w = _posterior(mag, n, params)
    exposure = _integral(start, 7., params)
    shift = params["bValue"] * (mag[:, None] - rj._THRESHOLDS)
    mu = exposure[:, None, None] * 10. ** (rj._A + shift[:, :, None])
    return np.einsum("ij,ikj->ik", w, -np.expm1(-mu)).clip(0., 1.)


def predict(f, h):
    """Return weekly P(any M4+, M5+, M6+) in seed row order.

    f supplies id, mag, lat, lon and forecast start in days since the seed.
    h supplies id, ms since the seed and mag, already restricted to the study
    radius and the first 48 hours. An empty history is informative.
    """
    mag, lat, lon, start = f[["mag", "lat", "lon", "start"]].to_numpy(dtype=float).T
    if not np.isfinite([mag, lat, lon, start]).all() or np.any(start < _HISTORY_DAYS):
        raise ValueError("Expected finite seed data and forecast start at or after 48 hours")
    if np.any((abs(lat) > 90.) | (lon < -180.) | (lon > 360.)):
        raise ValueError("Expected latitude in [-90, 90] and longitude in [-180, 360]")
    n = _counts(f, h)
    root = Path(os.environ.get("QUAKE_WORKDIR", Path(__file__).resolve().parents[2] / "quake-work"))
    offsets, codes, params = rj._tables(root / "adaptive" / "agency")
    regimes = rj._regime_ids(lat, lon, offsets, codes)
    out = np.empty((len(f), 3))
    for code in np.unique(regimes):
        rows = np.flatnonzero(regimes == code)
        for i in range(0, len(rows), 1024):
            idx = rows[i:i + 1024]
            out[idx] = _forecast(mag[idx], start[idx], n[idx], params[code])
    return out
