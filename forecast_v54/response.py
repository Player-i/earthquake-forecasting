"""Horizontal changes between SCEDC releases, conditional on retaining an ID.

The unchanged component is a point mass. Approximate each of the other
two groups by an isotropic, zero-mean Gaussian with its observed second
moment. These are revisions to reported coordinates, not absolute errors.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


CAP_KM = 15.
PRIOR = 50.
FIELDS = ("age_days", "quality", "nph", "mag")


def _features(frame):
    """Use issue-time information only. Preserve row order, ignoring index labels."""
    age, nph, mag = frame[["age", "nph", "mag"]].to_numpy(float).T
    if (not np.isfinite([age, nph, mag]).all() or (age <= 0).any()
            or (age > 30).any() or (nph < 0).any()):
        raise ValueError("Invalid age, phase count or magnitude")
    q = frame.quality.astype("string")
    return pd.DataFrame({
        "age_days": np.select([age < 2, age < 7], ["<2", "[2,7)"], default=">=7"),
        "quality": q.where(q.isin(list("ABCD")), "other").to_numpy(),
        "nph": np.where(nph < 20, "<20", ">=20"),
        "mag": np.where(mag < 2, "<2", ">=2"),
    })


def _matches(early, later):
    for events in (early, later):
        if events.eid.isna().any() or not events.eid.is_unique:
            raise ValueError("Missing or duplicate event ID within a snapshot")
    common = early.merge(later[["eid", "lat", "lon"]], on="eid", suffixes=("", "_later"),
                         how="inner", validate="one_to_one")
    coords = common[["lat", "lon", "lat_later", "lon_later"]].to_numpy(float)
    if not np.isfinite(coords).all() or (np.abs(coords) > [90, 180, 90, 180]).any():
        raise ValueError("Invalid coordinates in matched reports")
    lat, lon, lat2, lon2 = np.radians(coords).T
    h = np.sin((lat2-lat)/2)**2 + np.cos(lat)*np.cos(lat2)*np.sin((lon2-lon)/2)**2
    return _features(common).assign(km=2*6371*np.arcsin(np.sqrt(h.clip(0, 1))))


@dataclass(frozen=True)
class Estimate:
    counts: np.ndarray
    weights: np.ndarray
    # Unconditional contribution of each component to per-axis variance.
    moments: np.ndarray

    def sigma(self):
        return np.sqrt(np.divide(self.moments, self.weights,
                                 out=np.zeros(3), where=self.weights > 0))


@dataclass(frozen=True)
class Response:
    estimates: dict
    pairs: int
    clipped: int


def _groups(features, depth):
    if depth == 0:
        yield (), np.arange(len(features))
    else:
        groups = features.groupby(list(FIELDS[:depth]), sort=True).indices
        for key, idx in groups.items():
            yield key if isinstance(key, tuple) else (key,), idx


def fit(pairs):
    """One observation per matched ID per issue in caller-supplied training pairs."""
    frames = [_matches(early, later) for early, later in pairs]
    if not frames or not any(map(len, frames)):
        raise ValueError("No matched training reports")
    data = pd.concat(frames, ignore_index=True)
    km = data.km.to_numpy()
    component = np.searchsorted([0., 1.], km, side="left")
    variance = np.minimum(km, CAP_KM)**2 / 2
    estimates = {}
    for depth in range(len(FIELDS)+1):
        for key, idx in _groups(data, depth):
            counts = np.bincount(component[idx], minlength=3)
            total = np.bincount(component[idx], weights=variance[idx], minlength=3)
            if not key:
                estimates[key] = Estimate(counts, counts/len(idx), total/len(idx))
                continue
            # Pool frequencies and second moments jointly. A rare component
            # receives only its share of the parent's equivalent observations.
            parent = estimates[key[:-1]]
            weights = (counts + PRIOR*parent.weights) / (len(idx)+PRIOR)
            moments = (total + PRIOR*parent.moments) / (len(idx)+PRIOR)
            estimates[key] = Estimate(counts, weights, moments)
    return Response(estimates, len(frames), int((km > CAP_KM).sum()))


def mixture(model, early):
    """Return two (sources, 3) arrays. Add sigma² to triggering variance."""
    weights = np.empty((len(early), 3))
    sigma_km = np.empty_like(weights)
    for key, idx in _groups(_features(early), len(FIELDS)):
        while key not in model.estimates:
            key = key[:-1]
        row = model.estimates[key]
        weights[idx], sigma_km[idx] = row.weights, row.sigma()
    return weights, sigma_km


def describe(model):
    """JSON-ready record of the global estimate and all observed subgroups."""
    rows = [dict(group=dict(zip(FIELDS, key)), counts=row.counts.tolist(),
                 weights=row.weights.tolist(), sigma_km=row.sigma().tolist())
            for key, row in model.estimates.items()]
    return dict(training_pairs=model.pairs, matched=int(model.estimates[()].counts.sum()),
                clipped=model.clipped, cap_km=CAP_KM, parent_count=PRIOR,
                components=["unchanged", "(0,1] km", ">1 km"], estimates=rows)
