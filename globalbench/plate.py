"""Regional tectonic context from Bird (2003), doi:10.1029/2001GC000252.

PB2002 data courtesy of Peter Bird, Hugo Ahlenius (Nordpil) and csterling,
https://opendatacommons.org/licenses/by/1-0/.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def _xyz(lat, lon):
    lat = np.deg2rad(np.asarray(lat, dtype=float))
    lon = np.deg2rad(np.asarray(lon, dtype=float))
    return np.column_stack((np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon), np.sin(lat)))


def _nearest(points, start, end):
    """Return angular distance in radians and index of the nearest minor arc."""
    if not len(points):
        return np.empty(0), np.empty(0, dtype=int)
    midpoint = start + end
    midpoint /= np.linalg.norm(midpoint, axis=1, keepdims=True)
    tree = cKDTree(midpoint)
    # Chord length increases with angular distance. The closest midpoint is
    # an upper bound on the closest arc distance. By the triangle inequality,
    # the winning midpoint is at most one half-step farther than that bound.
    radius = np.linalg.norm(midpoint - start, axis=1).max()
    limit = tree.query(points)[0] + radius + 1e-12
    groups = tree.query_ball_point(points, limit, return_sorted=False)
    counts = np.array([len(g) for g in groups])
    row = np.repeat(np.arange(len(points)), counts)
    step = np.concatenate(groups)

    # The nearest point on the supporting great circle is inside the step
    # only when it lies forward of the start and backward of the end.
    normal = np.cross(start, end)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    p = points[row]
    # Treat sub-micrometre roundoff at shared vertices as an endpoint.
    forward = (p * np.cross(normal, start)[step]).sum(axis=1)
    backward = (p * np.cross(end, normal)[step]).sum(axis=1)
    inside = (forward > 1e-13) & (backward > 1e-13)
    cross_track = np.abs((p * normal[step]).sum(axis=1))
    endpoint = np.minimum(np.linalg.norm(p - start[step], axis=1),
                          np.linalg.norm(p - end[step], axis=1))
    angle = np.where(inside, np.arcsin(np.minimum(cross_track, 1)),
                     2 * np.arcsin(np.minimum(endpoint / 2, 1)))
    best = np.minimum.reduceat(angle, counts.cumsum() - counts)
    # Shared endpoints can tie. Use the first step in file order.
    winner = np.full(len(points), len(start), dtype=int)
    tied = angle == best[row]
    np.minimum.at(winner, row[tied], step[tied])
    return best, winner


def enrich(frame, path):
    """Add nearest PB2002 step distance (km), classes and velocities (mm/yr)."""
    # Fixed byte fields in PB2002_steps_desc.txt, converted to zero-based slices.
    steps = pd.read_fwf(
        path, header=None,
        colspecs=[(12, 20), (21, 28), (29, 37), (38, 45),
                  (56, 61), (66, 72), (73, 79), (92, 95)],
        names=["lon0", "lat0", "lon1", "lat1", "speed", "divergence", "shear", "kind"],
    )
    angle, idx = _nearest(_xyz(frame["lat"], frame["lon"]),
                          _xyz(steps.lat0, steps.lon0), _xyz(steps.lat1, steps.lon1))
    nearest = steps.iloc[idx]
    kind = nearest.kind.to_numpy()
    # CCB and OCB (non-subduction convergent steps) have all flags off.
    return frame.assign(
        border=np.rad2deg(angle) * 111.12,
        subduction=(kind == "SUB").astype(int),
        transform=np.isin(kind, ["CTF", "OTF"]).astype(int),
        spreading=np.isin(kind, ["CRB", "OSR"]).astype(int),
        speed=nearest.speed.to_numpy(),
        convergence=-nearest.divergence.to_numpy(),
        shear=nearest.shear.to_numpy(),
    )
