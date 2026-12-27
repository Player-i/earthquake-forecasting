"""Evaluate every learned multiplier at one canonical coordinate per reporting cell."""
import numpy as np

from forecast_v5.learner import npp


def resolution(name):
    # Chosen reporting bins in degrees. They do not measure physical location error.
    return .001 if name.startswith(("SCEDC", "ComCat")) else .0001


def snap(x, step):
    # Decimal half-cells go toward +infinity, including for negative longitudes.
    return step * np.floor(np.asarray(x, float) / step + .5 + 1e-9)


def area_km2(coords):
    """Physical area for a simple polygon with straight edges in lat, lon."""
    a, b = np.radians(np.asarray(coords)).T
    a1 = np.roll(a, -1)
    # Integrate sin(latitude) d(longitude) exactly around the ring.
    mean = np.sin((a + a1) / 2) * np.sinc((a1 - a) / (2 * np.pi))
    return npp.RE**2 * abs(np.dot(mean - mean.mean(), np.roll(b, -1) - b))


def make_base(data, fit):
    base = npp.Base(data, params=fit["theta"], m_ref=fit["m_ref"])
    # Preserve the fitted daily count under the spherical area measure used by
    # the uniform sampler and by the quadrature, including at the boundary.
    base.mu = base.bg_day_R / area_km2(data["poly_xy"])
    return base


def rows(base, start, end, draws, seed):
    controls = base.sample_controls(start, end, draws, np.random.default_rng(seed))
    if controls["n"] != round(draws * controls["Lam"]):
        raise ValueError("Incomplete ETAS control draw")
    ids = np.flatnonzero((base.t >= start) & (base.t < end))
    t = np.r_[base.t[ids], controls["t"]]
    step = resolution(base.dat["name"])
    la = snap(np.r_[base.la[ids], controls["la"]], step)
    lo = snap(np.r_[base.lo[ids], controls["lo"]], step)
    frame = npp.features(base, t, la, lo, groups=("cat", "base", "loc"))
    frame["is_target"] = np.arange(len(t)) < len(ids)
    frame["t"], frame["la"], frame["lo"] = t, la, lo
    frame["L"] = controls["L"]
    frame["ev"] = np.r_[ids, np.full(controls["n"], -1)]
    return frame
