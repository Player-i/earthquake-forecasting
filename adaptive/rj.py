"""Offline OpenSHA generic Reasenberg–Jones replay for the three study regions.

See RJ.md for provenance, resource setup and scope. No forecast-time downloads.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np


# STREC numerical order in TectonicRegimeTable, aliases from OAFTectonicRegime.
_REGIMES = (
    "ANSR-DEEPCON", "ANSR-HOTSPOT", "ANSR-OCEANBD", "ANSR-SHALCON",
    "ANSR-ABSLDEC", "ANSR-ABSLOCB", "ANSR-ABSLSHC", "SCR-ABVSLAB",
    "SCR-GENERIC", "SOR-ABVSLAB", "SOR-GENERIC", "SZ-GENERIC",
    "SZ-INLBACK", "SZ-ONSHORE", "SZ-OUTERTR",
)
_HASHES = {
    "TectonicRegimeTable.dat":
        "0d000db92492359dc77767020103e4f0e7f0f067f660ce79f1df68ff8dc30de6",
    "GenericRJ_ParametersFetch.json":
        "c95bdc46e57ca62da76c4ec7111d6248d20123ef98cbef281afe83fa964665cf",
}
_A = -4.5 + 0.01 * np.arange(401)
_THRESHOLDS = np.array([4., 5., 6.])


def _read(folder, name):
    path = folder / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See adaptive/RJ.md for setup.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _HASHES[name]:
        raise ValueError(f"Unexpected OpenSHA resource checksum for {path}")
    return raw


@lru_cache(maxsize=1)
def _tables(folder):
    params = json.loads(_read(folder, "GenericRJ_ParametersFetch.json"))
    by_name = {r["regime"]: r["params"] for r in params["regimes"]}

    # First 15 lines count cells. Each latitude then has a run count, the
    # starting columns, and the regime codes. Flatten for one binary search.
    lines = _read(folder, "TectonicRegimeTable.dat").splitlines()[15:]
    offsets, codes = [], []
    for row in range(3601):
        offsets.extend(row * 7201 + int(c) for c in lines[3 * row + 1].split())
        codes.extend(map(int, lines[3 * row + 2].split()))
    return np.array(offsets), np.array(codes), [by_name[k] for k in _REGIMES]


def _regime_ids(lat, lon, offsets, codes):
    lon = np.where(lon > 180., lon - 360., lon)
    if np.any((lat >= 32) & (lat <= 43) & (lon >= -125.5) & (lon <= -114)):
        raise ValueError("Replay excludes California, which has special regional overrides")
    # Java Math.round for the nonnegative grid coordinates, including ties.
    row = np.floor((lat + 90.) / 180. * 3600. + .5).astype(int)
    col = np.floor((lon + 180.) / 360. * 7200. + .5).astype(int)
    return codes[np.searchsorted(offsets, row * 7201 + col, side="right") - 1]


def _weights(mag, params):
    sigma = np.sqrt(params["aValue_sigma0"] ** 2
                    + params["aValue_sigma1"] ** 2 / 10. ** np.maximum(mag, 6.))
    w = np.exp(-(_A - params["aValue_mean"]) ** 2 / (2. * sigma[:, None] ** 2))
    w /= w.sum(axis=1, keepdims=True)
    # RJ_AftershockModel.apcFinish removes at most 0.0001 mass, smallest
    # weights first. Keep the entire tied group that would exceed this limit.
    ordered = np.sort(w, axis=1)
    first_kept = (ordered.cumsum(axis=1) <= 1.e-4).sum(axis=1)
    cutoff = ordered[np.arange(len(mag)), first_kept]
    w[w < cutoff[:, None]] = 0.
    return w / w.sum(axis=1, keepdims=True)


def _forecast(mag, start, params):
    w = _weights(mag, params)
    t = start + params["cValue"]
    z = 1. - params["pValue"]
    log_ratio = np.log1p(7. / t)
    integral = log_ratio if z == 0. else t ** z * np.expm1(z * log_ratio) / z
    # Average P(N>=1 | a), retaining both productivity and Poisson uncertainty.
    shift = params["bValue"] * (mag[:, None] - _THRESHOLDS)
    expected = integral[:, None, None] * 10. ** (_A + shift[:, :, None])
    return np.einsum("ij,ikj->ik", w, -np.expm1(-expected)).clip(0., 1.)


def predict(f):
    """Return unrounded weekly P(any M4+, M5+, M6+) in input row order.

    Required columns are seed mag, lat, lon and start in days after the seed.
    Counts and depth do not enter this generic forecast.
    """
    mag, lat, lon, start = f[["mag", "lat", "lon", "start"]].to_numpy(dtype=float).T
    if not np.isfinite([mag, lat, lon, start]).all() or np.any(start < 0.):
        raise ValueError("Expected finite seed data and nonnegative start")
    if np.any((abs(lat) > 90.) | (lon < -180.) | (lon > 360.)):
        raise ValueError("Expected latitude in [-90, 90] and longitude in [-180, 360]")
    root = Path(os.environ.get("QUAKE_WORKDIR", Path(__file__).resolve().parents[2] / "quake-work"))
    offsets, codes, params = _tables(root / "adaptive" / "agency")
    ids = _regime_ids(lat, lon, offsets, codes)
    out = np.empty((len(f), 3))
    for code in np.unique(ids):
        rows = np.flatnonzero(ids == code)
        for i in range(0, len(rows), 1024):
            idx = rows[i:i + 1024]
            out[idx] = _forecast(mag[idx], start[idx], params[code])
    return out
