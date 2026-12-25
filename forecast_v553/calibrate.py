"""V5.53: pre-2026 weekly categorical calibration.

The only fitted quantities are two log-odds shifts per model, reconstructed
in memory from pinned earlier decisions. No assessment labels enter training.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked
from forecast_v531.cohort import aliases
from forecast_v536.replay import source
from forecast_v539.replay import attach
from forecast_v547.model import forecast
from forecast_v547.panel import connected
from forecast_v551.verify import issue, verify

ROOT = Path(__file__).resolve().parents[1]
TRAIN_END = pd.Timestamp("2025-12-01").value // 10**6
ASSESS_START = pd.Timestamp("2026-01-01").value // 10**6
WEEK = 7 * DAY
MIN_LEAD = 300_000
SIGMA = .75
PINS = {
    44: "e672ea84cb8b09752a9519f98bb00977d60bbff40497b88fe7c08e8a70079e44",
    49: "d02423a8af7ee9f0c37281dff2bbe4cdf583ee6561df045d6d194c481ee5e0a8",
}


@dataclass(frozen=True)
class Fit:
    mixture: tuple
    usgs: tuple
    aliases: frozenset
    diagnostics: dict


def training_windows(root=ROOT):
    """Metadata filter only; old manifests are immutable calibration sources."""
    pieces = []
    for v, pin in PINS.items():
        path = Path(root) / "results" / f"v5.{v}" / "manifest.csv"
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("Historical calibration manifest changed")
        m = pd.read_csv(path, keep_default_na=False)
        select = ((m.status == "ok") & (m.update_time <= m.index_time)
                  & (m.t0-m.index_time >= MIN_LEAD) & (m.t1 <= TRAIN_END)
                  & (m.t1 + 28*DAY <= ASSESS_START) & (m.t1-m.t0 == WEEK))
        pieces.append(m[select].assign(version=v))
    out = pd.concat(pieces, ignore_index=True)
    if out.empty or not out.vid.is_unique:
        raise ValueError("Missing or repeated historical calibration decisions")
    return out


def remove_late_revisions(meta, data):
    """Conservatively exclude prior windows with any query event revised in 2026.

    This checks the pinned catalog's update timestamps only. The archive is
    still a later snapshot and cannot recover records deleted after 2025.
    """
    cols = ["query_event", "time", "updated"]
    r = pd.read_csv(checked(data, "comcat_region_extracts.csv.gz"), usecols=cols)
    r = r[r.query_event.isin(meta.event)].copy()
    r["ms"] = pd.to_datetime(r.time, format="ISO8601", utc=True).astype("int64") // 10**6
    r["revision"] = pd.to_datetime(r.updated, format="ISO8601", utc=True,
                                    errors="coerce")
    groups = dict(iter(r.groupby("query_event")))
    keep = []
    for row in meta.itertuples():
        if row.event not in groups:
            raise ValueError("Missing calibration catalog query")
        part = groups[row.event]
        part = part[(part.ms >= row.t0) & (part.ms < row.t1)]
        keep.append(not part.revision.isna().any()
                    and (part.revision <= pd.Timestamp("2026-01-01", tz="UTC")).all())
    out = meta[np.asarray(keep)].reset_index(drop=True)
    if out.empty:
        raise ValueError("No historical calibration labels survive revision guard")
    return out


def _logits(p3, p4):
    a, b = np.asarray(p3, float), np.asarray(p4, float)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite([a,b]).all() or \
            not ((0 <= b) & (b <= a) & (a <= 1)).all():
        raise ValueError("Invalid three-category probabilities")
    # Same category floor as the frozen evaluation. Ratios do not depend
    # on the common normalization of these masses.
    p0 = np.maximum(1-a, 1e-6)
    p1 = np.maximum(a-b, 1e-6)
    p2 = np.maximum(b, 1e-6)
    return np.log(p1+p2)-np.log(p0), np.log(p2)-np.log(p1)


def corrected(p3, p4, shift):
    """Apply continuation-ratio shifts and return coherent P(M≥3), P(M≥4)."""
    a, b = _logits(p3, p4)
    delta = np.asarray(shift, float)
    if delta.shape != (2,) or not np.isfinite(delta).all():
        raise ValueError("Invalid calibration shifts")
    q3 = expit(a + delta[0])
    q4 = q3 * expit(b + delta[1])
    return q3, q4


def _shift(offset, y, weight):
    if len(y) == 0:
        return 0.
    # The monotone first-order condition for penalized binary logistic
    # likelihood with offset. Gaussian prior supplies finite optimum even
    # under complete separation or sparse large events.
    def gradient(c):
        return float(np.dot(weight, expit(offset+c)-y)+c/SIGMA**2)
    bound = 1 + SIGMA**2 * float(weight.sum())
    return float(brentq(gradient, -bound, bound, xtol=1e-13, rtol=1e-14))


def fit_offsets(p3, p4, y3, y4, weight):
    a,b = _logits(p3,p4)
    u,v,w = [np.asarray(x,float) for x in (y3,y4,weight)]
    if len(a) == 0 or not (a.shape == u.shape == v.shape == w.shape) or \
            not np.isin(u,[0,1]).all() or not np.isin(v,[0,1]).all() or \
            not (v <= u).all() or not np.isfinite(w).all() or not (w>0).all():
        raise ValueError("Invalid calibration labels or weights")
    active = u == 1
    return _shift(a,u,w), _shift(b[active],v[active],w[active])


def fit(data, raw):
    """Fit exclusively on the two pinned, matured, previously scored weekly cohorts."""
    data, raw = Path(data), Path(raw)
    meta0 = training_windows()
    meta = remove_late_revisions(meta0, data)
    cases = [issue(r, raw, forecast) for r in meta.itertuples()]
    frame = attach(pd.DataFrame([a for a,b in cases]), [b for a,b in cases])
    if not frame.vid.reset_index(drop=True).equals(meta.vid):
        raise ValueError("Calibration decisions out of order")
    verify(data, meta, frame)
    # Equal prior mass per connected mainshock/circle cluster; total weight
    # equals number of clusters so the regularizer remains interpretable.
    g = connected(frame)
    _, i = np.unique(g, return_inverse=True)
    w = 1 / np.bincount(i)[i]
    y3,y4 = frame.y3, frame.y4
    old = fit_offsets(frame.mixture3, frame.mixture4, y3, y4, w)
    usgs = fit_offsets(frame.usgs3, frame.usgs4, y3, y4, w)
    versions = source(data)
    known_ids = set()
    for vid in meta.vid:
        known_ids.update(aliases(versions.loc[vid]))
    return Fit(old, usgs, frozenset(known_ids), {
        "reserved_calibration_decisions": len(meta0),
        "late_revision_exclusions": len(meta0)-len(meta),
        "calibration_decisions": len(meta),
        "calibration_sequences": meta.event.nunique(),
        "calibration_groups": len(np.unique(g)),
        "calibration_m3_hits": int(y3.sum()),
        "calibration_m4_hits": int(y4.sum()),
    })


def apply(frame, fitted, data):
    """Return augmented assessment predictions without accessing any target labels.

    Requires assessment time and distinct mainshock aliases. Does not use
    y3/y4 even if present; callers should invoke before independent recount.
    """
    if frame.empty or not frame.vid.is_unique or (frame.t0 < ASSESS_START).any() or \
            not (frame.t1-frame.t0 == WEEK).all():
        raise ValueError("Assessment outside frozen 2026 weekly task")
    versions = source(Path(data))
    for vid,event in frame[["vid","event"]].itertuples(index=False, name=None):
        ids = aliases(versions.loc[vid])
        if event not in ids or ids & fitted.aliases:
            raise ValueError("Assessment sequence overlaps calibration")
    out = frame.copy()
    a,b = fitted.mixture
    for key, shift, base in (
            ("candidate", (a,b), "mixture"),
            ("active_only", (a,0.), "mixture"),
            ("mark_only", (0.,b), "mixture"),
            ("cal_usgs", fitted.usgs, "usgs")):
        out[key+"3"], out[key+"4"] = corrected(out[base+"3"],out[base+"4"],shift)
    return out
