"""Sensitivity of released triggering mass to IDs added in later catalogs.

Fit on historical pairs only. Later-only IDs measure catalog backfill, including
changes in classification or identity. They cannot identify undetected quakes.
"""
import numpy as np
from scipy.spatial import cKDTree


AGE_HI = np.array([1., 7., 30.])
MAG_LO = np.array([1.5, 2.5, 4.])
SHAPE = (len(AGE_HI), len(MAG_LO), 2, 2)
CHORD = 2 * np.sin(20 / (2 * 6371))  # 20 km on the unit sphere


def _mass(age, mag):
    return 10 ** (0.8 * (np.clip(mag, 1.5, 6.5) - 1.5)) * (
        (age + 0.02) ** -0.1 - (age + 1.02) ** -0.1)


# Pool toward no correction with 100 sources at each bin's minimum mass.
PRIOR = np.broadcast_to(
    100 * _mass(AGE_HI[:, None], MAG_LO)[..., None, None], SHAPE).ravel()


def _sources(frame, known=None):
    if frame.eid.isna().any() or frame.eid.duplicated().any():
        raise ValueError("Expected unique event IDs within a release")
    data = frame[["age", "mag", "lat", "lon"]].to_numpy(dtype=float)
    if not np.isfinite(data).all() or np.any((data[:, 0] <= 0) | (data[:, 0] > 30)):
        raise ValueError("Expected finite history with ages in (0, 30] days")
    include = data[:, 1] >= MAG_LO[0]
    if known is not None:
        # Match against every early ID, including those below threshold.
        include &= ~frame.eid.isin(known).to_numpy()
    return data[include]


def _xyz(events):
    lat, lon = np.radians(events[:, 2:]).T
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))


def _cells(early, sources):
    """Both local features use the release available at the forecast issue."""
    age, mag = sources[:, :2].T
    xyz, query = _xyz(early), _xyz(sources)
    busy = cKDTree(xyz).query_ball_point(query, CHORD, return_length=True) >= 20
    after = np.zeros(len(age), dtype=bool)
    for j in np.flatnonzero(early[:, 1] >= 4):
        elapsed = early[j, 0] - age
        recent = (elapsed > 0) & (elapsed <= 1)
        after[recent] |= np.linalg.norm(query[recent] - xyz[j], axis=1) <= CHORD
    return np.ravel_multi_index((np.searchsorted(AGE_HI, age),
                                 np.searchsorted(MAG_LO[1:], mag, side="right"),
                                 busy, after), SHAPE)


def fit(pairs):
    """Sum early and later-only triggering mass for each calibration stratum."""
    totals = np.zeros((2, PRIOR.size))
    for early, later in pairs:
        observed = _sources(early)
        added = _sources(later, early.eid)
        for row, sources in zip(totals, (observed, added)):
            np.add.at(row, _cells(observed, sources), _mass(*sources[:, :2].T))
    return totals


def _multipliers(model):
    observed, added = model
    return 1 + np.where(observed > 0, np.minimum(1, added / (observed + PRIOR)), 0)


def factor(model, early):
    """Return a multiplier per released row. Never introduce another source."""
    observed = _sources(early)
    result = np.ones(len(early))
    result[early.mag.to_numpy() >= MAG_LO[0]] = _multipliers(model)[_cells(observed, observed)]
    return result


def describe(model):
    """JSON-ready record of every fitted cell, including unsupported ones."""
    factors = _multipliers(model)
    return [dict(age_max_days=float(AGE_HI[a]), mag_min=float(MAG_LO[m]),
                 busy=bool(busy), after=bool(after),
                 early_mass=float(model[0, i]), later_only_mass=float(model[1, i]),
                 prior_mass=float(PRIOR[i]), factor=float(factors[i]))
            for i, (a, m, busy, after) in enumerate(np.ndindex(SHAPE))]
