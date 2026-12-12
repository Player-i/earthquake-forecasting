"""How much better could any linear detector do on these data? (cross-validated)

For the earthquakes that carry most of the information, take the paper's null windows,
split them in time (first half of the year trains, second half tests), and compare the
test-set signal-to-noise ratio of the tuned PMF's spatial weights with:
  - k learned noise patterns (EOFs) projected out in addition to the uniform common mode
  - the optimal weights for the full estimated spatial covariance (Ledoit-Wolf shrinkage)
and the tuned temporal filter (AR(1) whitened template) with the optimal filter for the
estimated temporal covariance of the network's combined series.

SNR^2 is information; the precursor moment a detector needs scales as 1 / SNR, so a gain
of G in SNR^2 is sqrt(G) in moment. 10x in moment needs 100x in SNR^2.

Usage: python -I headroom.py
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys

import numpy as np
from sklearn.covariance import LedoitWolf

sys.path.insert(0, REPO_ROOT + "/fastprecursor")
sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from fastprecursor.pmf import _templates                                 # noqa: E402
from realpipe import WORK, L, load_events, load_quakes, event_grid        # noqa: E402
from realfar import rms_noise                                             # noqa: E402

A = np.exp(-(L - 1 - np.arange(L)) / 15.6)              # the planted precursor shape
F = A - A.mean()                                          # its white-noise matched filter


def window_stats(U, ends):
    """(n_win, n_st, 2) matched-filter statistic per station window; NaN if incomplete."""
    out = np.full((len(ends), U.shape[0], 2), np.nan)
    for i, e in enumerate(ends):
        W = U[:, e - L:e, :].astype(np.float64)
        ok = ~np.isnan(W).any(axis=(1, 2))
        out[i, ok] = np.einsum("t,stc->sc", F, W[ok])
    return out


def gls_weights(g, Wd, C):
    """Weights W(g - C b) of the GLS slip estimate with nuisance basis C (n, 2, p)."""
    if C.shape[2] == 0:
        return Wd * g
    M = np.einsum("kci,kc,kcj->ij", C, Wd, C)
    v = np.einsum("kci,kc,kc->i", C, Wd, g)
    b = np.linalg.lstsq(M, v, rcond=None)[0]
    return Wd * (g - C @ b)


def snr2(w, g, X):
    """Test-set SNR^2 of weights w (flattened) on data X (n_win, 2n)."""
    w = w.ravel()
    return (w @ g.ravel()) ** 2 / np.var(X @ w)


def spatial(ev, U, cand, s):
    n = U.shape[0]
    M = window_stats(U, cand)
    frac = (~np.isnan(M[:, :, 0])).mean(0)
    info = (ev["g"] ** 2 / s ** 2).sum(1)                 # signal information per station
    ranked = [k for k in np.argsort(-info) if frac[k] >= 0.7]
    sel, rows = np.array([], dtype=int), np.zeros(len(M), bool)
    for N in (60, 45, 30, 20, 14, 10, 8, 6):
        sel = np.array(ranked[:N], dtype=int)
        if len(sel) < 6:
            continue
        rows = ~np.isnan(M[:, sel, 0]).any(1)
        if rows.sum() >= 150:
            break
    if rows.sum() < 100 or len(sel) < 6:
        return None
    X = M[rows][:, sel, :].reshape(rows.sum(), -1)
    g = ev["g"][sel]
    Wd = 1.0 / s[sel] ** 2
    half = len(X) // 2
    Xtr, Xte = X[:half], X[half:]
    unif = np.zeros((len(sel), 2, 2)); unif[:, 0, 0] = 1; unif[:, 1, 1] = 1
    out = {"stations_used": int(len(sel)), "stations_total": int(n),
           "info_covered": float(info[sel].sum() / info.sum()), "windows_train": int(half),
           "windows_test": int(len(X) - half)}
    w_cur = gls_weights(g, Wd, unif)
    base = snr2(w_cur, g, Xte)
    # projector onto patterns with zero network mean per component (blind to uniform motion)
    Pi = np.eye(2 * len(sel)) - np.kron(np.ones((len(sel), len(sel))) / len(sel), np.eye(2))
    Xc = Xtr @ Pi
    # learned noise patterns (EOFs of the uniform-free training data), as extra nuisances
    _, sv, Vt = np.linalg.svd(Xc - Xc.mean(0), full_matrices=False)
    out["eof_variance_share_top5"] = (sv[:5] ** 2 / (sv ** 2).sum()).round(3).tolist()
    for k in (1, 2, 4, 8, 16):
        if k >= len(sel):
            break
        C = np.concatenate([unif, Vt[:k].reshape(k, len(sel), 2).transpose(1, 2, 0)], axis=2)
        out[f"eof{k}"] = snr2(gls_weights(g, Wd, C), g, Xte) / base
    # optimal weights for the shrunk full covariance, restricted to uniform-blind weights
    lw = LedoitWolf().fit(Xc)
    S = Pi @ lw.covariance_ @ Pi + 1e-12 * np.trace(lw.covariance_) / len(Pi) * np.eye(len(Pi))
    w_opt = Pi @ np.linalg.solve(S, Pi @ g.ravel())
    out["full_cov"] = snr2(w_opt, g, Xte) / base
    out["full_cov_on_train(optimistic)"] = snr2(w_opt, g, Xtr) / snr2(w_cur, g, Xtr)
    # how correlated is the residual noise between neighbouring stations?
    R = np.corrcoef((Xte @ Pi)[:, 0::2].T)
    lon, lat = ev["lonlat"][sel, 0], ev["lonlat"][sel, 1]
    dx = (lon[:, None] - lon[None]) * 111 * np.cos(np.radians(lat.mean()))
    dy = (lat[:, None] - lat[None]) * 111
    d = np.hypot(dx, dy)
    iu = np.triu_indices(len(sel), 1)
    for lo, hi in ((0, 30), (30, 100), (100, 300)):
        m = (d[iu] >= lo) & (d[iu] < hi)
        out[f"east_corr_{lo}-{hi}km"] = float(np.median(R[iu][m])) if m.any() else None
    return out, w_cur, sel


def temporal(U, cand, w_cur, sel, phi):
    """Optimal temporal filter for the combined series vs the tuned AR(1) template."""
    Y = []
    for e in cand:
        W = U[sel, e - L:e, :].astype(np.float64)
        if np.isnan(W).any():
            continue
        Y.append(np.einsum("sc,stc->t", w_cur, W))
    Y = np.array(Y)
    Y -= Y.mean(1, keepdims=True)
    half = len(Y) // 2
    Ytr, Yte = Y[:half], Y[half:]
    acf = np.array([np.sum(Ytr[:, :L - j] * Ytr[:, j:]) for j in range(L)]) / (L * len(Ytr))
    T = acf[np.abs(np.arange(L)[:, None] - np.arange(L)[None])]
    T += 1e-6 * acf[0] * np.eye(L)
    one = np.ones(L)
    Ti_A, Ti_1 = np.linalg.solve(T, A), np.linalg.solve(T, one)
    h_opt = Ti_A - (one @ Ti_A) / (one @ Ti_1) * Ti_1         # blind to a constant offset
    H, *_ = _templates(L, [1.3], [phi], "mean")
    h_cur = H[0]

    def s2(h, Ys):
        return (h @ A) ** 2 / np.var(Ys @ h)
    return {"windows": int(len(Y)), "optimal_vs_ar1": s2(h_opt, Yte) / s2(h_cur, Yte),
            "optimal_vs_ar1_on_train(optimistic)": s2(h_opt, Ytr) / s2(h_cur, Ytr)}


def main():
    events = load_events()
    quakes = load_quakes()
    V = [np.load(f"{WORK}/ev{k:02d}_pmfv_uniform_sid0_rms.npz") for k in range(len(events))]
    Dr = np.array([float(v["D_real"]) for v in V])
    phi = float(V[0]["phi"])
    order = [k for k in np.argsort(-Dr) if Dr[k] > 0][:16]
    res = {}
    for k in order:
        ev = events[k]
        paper = np.load(f"{WORK}/ev{k:02d}_paper.npz")
        U, _ = event_grid(ev, correct=True, quakes=quakes)
        cand = paper["cand"]
        s = rms_noise(U, cand)
        s = np.where(np.isfinite(s), np.maximum(s, 1e-4), 1e-2)
        sp = spatial(ev, U, cand, s)
        r = {"info_share": float(Dr[k] / Dr.sum())}
        if sp is not None:
            r["spatial"], w_cur, sel = sp
            r["temporal"] = temporal(U, cand, w_cur, sel, phi)
        res[ev["name"]] = r
        print(ev["name"], json.dumps(r), flush=True)
    json.dump(res, open(f"{WORK}/headroom.json", "w"), indent=1)


if __name__ == "__main__":
    main()
