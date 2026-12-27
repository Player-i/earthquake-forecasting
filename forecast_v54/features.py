"""Fixed sensitivity features for the V5.2 catalog replay.

The blur scales and missing-parent assumptions are hypotheses. They do not
use later releases, waveform labels or the query's magnitude or event flag.
"""
import numpy as np
import pandas as pd


SPATIAL = (
    "blur_log_mass", "blur_mid_contrast", "blur_broad_contrast",
    "blur_concentration", "blur_offset", "blur_log_age",
)
VISIBILITY = (
    "visibility_gap", "visibility_survivors", "visibility_exceptions",
    "visibility_count_deficit", "visibility_productivity_deficit", "visibility_past_gap",
)
_LAGS = np.arange(1, 97)
_BATCH = 2048
_KM = 6378.1 * np.pi / 180


def _history(catalog, query, stops):
    t, la, lo, _ = catalog
    qt, qla, qlo = query
    ids = stops[:, None] - _LAGS
    seen = ids >= 0
    ids[~seen] = 0  # placeholder, always masked
    age = np.where(seen, qt[:, None] - t[ids], 0.)
    y = _KM * (la[ids] - qla[:, None])
    x = _KM * (lo[ids] - qlo[:, None]) * np.cos(np.radians(qla[:, None]))
    return ids, seen, age, x, y, x*x + y*y


def _gap(dm, seen, age, r2):
    # Adapt the time law in Helmstetter et al. (2006) with local attenuation
    # and a finite cap. The absolute minimum here is the task's own cutoff.
    d = dm - 4.5 - .75 * np.log10(np.maximum(age, 1 / 86400.))
    d -= .5 * np.log10(1 + r2 / 400.)
    return np.clip(np.where(seen, d, 0.).max(axis=1), 0., 1.5)


def _past_gaps(catalog, mc, end):
    """Threshold at each past report, based only on strictly older reports."""
    t, la, lo, m = catalog
    stops = np.searchsorted(t, t[:end], side="left")
    gap = np.zeros(end)
    for first in range(0, end, _BATCH):
        s = slice(first, min(first + _BATCH, end))
        ids, seen, age, _, _, r2 = _history(catalog, (t[s], la[s], lo[s]), stops[s])
        gap[s] = _gap(m[ids] - mc, seen, age, r2)
    return gap


def _spatial(m, prod, age, x, y, r2):
    # Convolve a source footprint with three isotropic location errors.
    source = .01 * 10.**(m - 2.)
    weight = prod * (age + 1 / 1440.)**-1.1 / (2 * np.pi)

    def kernel(sigma):
        var = source + sigma**2
        return weight / var * np.exp(-.5 * r2 / var)

    narrow, mid, broad = kernel(.25), kernel(1.5), kernel(5.)
    mixture = .6 * narrow + .3 * mid + .1 * broad
    total = mixture.sum(1)
    log_core = np.log1p(narrow.sum(1))
    # Negligible support far from every recent source defaults to zero.
    share = mixture / (total[:, None] + 1e-24)
    offset = np.hypot((share*x).sum(1), (share*y).sum(1))
    offset /= np.sqrt((share*r2).sum(1) + .05**2)
    return (np.log1p(total), np.log1p(mid.sum(1)) - log_core,
            np.log1p(broad.sum(1)) - log_core, (share**2).sum(1),
            offset, (share * np.log1p(age * 86400.)).sum(1))


def _visibility(dm, prod, seen, age, r2, past):
    # Under a Gutenberg-Richter tail with b=1, each survivor of a gap d
    # represents 10**d - 1 hidden events in expectation. Integrating
    # 10**(.8*m) against that tail over [0,d) gives the missing productivity
    # per survivor below. Events contradicting the threshold are kept separate.
    local = seen * np.exp(-r2 / 50.) / (1 + 24 * age)
    above = dm >= past
    survivors = local * (above & (past > 0))
    exceptions = local * ~above
    factor = 10.**past
    missing = (survivors * (factor - 1)).sum(1)
    deficit = (survivors * 5 * factor * (1 - 10.**(-.2 * past))).sum(1)
    support = 1 + local.sum(1)
    return (_gap(dm, seen, age, r2), np.log1p(survivors.sum(1)),
            np.log1p(exceptions.sum(1)), np.log1p(missing / support),
            np.log1p(deficit / (1 + (local * prod).sum(1))),
            (local * past).sum(1) / support)


def augment(base, frame):
    """Return twelve new columns for canonical cell centers, with time in days."""
    catalog = tuple(np.asarray(a, dtype=float) for a in (base.t, base.la, base.lo, base.m))
    query = tuple(frame[c].to_numpy(dtype=float) for c in ("t", "la", "lo"))
    t, _, _, m = catalog
    if any(a.shape != t.shape for a in catalog) or t.ndim != 1 or np.any(np.diff(t) < 0):
        raise ValueError("Expected a sorted catalog with matching one-dimensional arrays")
    if not np.isfinite(base.mc) or not all(np.isfinite(a).all() for a in catalog + query):
        raise ValueError("Non-finite input")
    stops = np.searchsorted(t, query[0], side="left")
    columns = SPATIAL + VISIBILITY
    out = np.zeros((len(frame), len(columns)))
    end = int(stops.max(initial=0))
    if end:
        gap = _past_gaps(catalog, base.mc, end)
        prod = 10.**(.8 * np.clip(m[:end] - base.mc, 0., 5.))
        for start in range(0, len(frame), _BATCH):
            s = slice(start, start + _BATCH)
            ids, seen, age, x, y, r2 = _history(catalog, tuple(a[s] for a in query), stops[s])
            marks = m[ids]
            productivity = prod[ids] * seen
            spatial = _spatial(marks, productivity, age, x, y, r2)
            visibility = _visibility(marks - base.mc, productivity, seen, age, r2, gap[ids])
            out[s] = np.column_stack(spatial + visibility)
    return pd.DataFrame(out, index=frame.index, columns=columns)
