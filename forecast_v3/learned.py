"""Forecast v3, step 6: the learned correction G = exp(f) on top of a stacked model S, fitted at the resolution
of single moments and places (as in step 1's ceiling) and scored exactly against S.

Controls are drawn from the baseline B's intensity (ceiling.sample_controls) and weighted by S / B at their
own place and moment, so weighted controls follow S's intensity. The score of S x G against S for M6+
targets: sum over targets (f + alpha) - sum over controls Pt6 * L * (S/B) * (e^{f + alpha} - 1), with L the
expected B count per control.
"""
import numpy as np
import pandas as pd

import ceiling as cg
import ceilfit as cf

META = ["t", "la", "lo", "is_target", "mag", "Pt5", "Pt6", "Lam_over_n", "ratio", "fold", "week", "lamS", "lamB"]


def rows_for_zone(g, zi, zm, stacked, cat45, cat40, T1, T2, delay, r, rng, slab, ga):
    """Targets (M5+) and weighted controls of one zone in [T1, T2) with every feature.
    stacked(qt, qla, qlo) -> (mu_S, lam_S): the stacked model's background and total rate at points."""
    zd, ex = zm.as_zd(), zm.as_ex()
    ct, cla, clo, Lam = cg.sample_controls(g, zd, ex, T1, T2, delay, r, rng)
    sel = (zm.t >= T1) & (zm.t < T2) & (zm.m >= 4.95)
    qt = np.concatenate([zm.t[sel], ct]); qla = np.concatenate([zm.la[sel], cla]); qlo = np.concatenate([zm.lo[sel], clo])
    is_t = np.r_[np.ones(int(sel.sum()), bool), np.zeros(ct.size, bool)]
    F = cg.tidy(cg.catalog_features(qt, qla, qlo, delay, cat45))
    F40 = cg.tidy(cg.catalog_features(qt, qla, qlo, delay, cat40))
    keep40 = [c for c in F40.columns if c.startswith(("log1p_n_", "log10_days_last", "log10_dist_"))]
    for c_ in keep40:
        F["m40_" + c_] = F40[c_].to_numpy()
    lamB = zm.mu(qla, qlo) + zm.trig(qt, qla, qlo, delay)
    muS, lamS = stacked(qt, qla, qlo)
    F["log10_lamS"] = np.log10(lamS)
    F["bshare_S"] = muS / lamS
    F["log10_muS"] = np.log10(np.maximum(muS, 1e-14))
    lon_real = ((qlo + zm.L0 + 180) % 360) - 180
    F["slab_depth"], F["slab_dip"], F["dist_trench"] = slab(qla, lon_real)
    for k, v in ga(qt, delay).items():
        F[k] = v
    F["zone"] = zi
    F["t"] = qt; F["la"] = qla; F["lo"] = qlo; F["is_target"] = is_t
    F["mag"] = np.r_[zm.m[sel], np.full(ct.size, np.nan)]
    F["Pt5"] = np.exp(-zm.beta * (5.0 - zm.mc)); F["Pt6"] = np.exp(-zm.beta * (6.0 - zm.mc))
    F["Lam_over_n"] = Lam / max(ct.size, 1)
    F["ratio"] = lamS / lamB
    F["lamS"] = lamS; F["lamB"] = lamB
    return F


def feature_cols(D):
    return [c for c in D.columns if c not in META]


def fit(D, params, mt_train=5.0, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    # features constant by construction (e.g. 1-day windows at a 1-day delay) carry no information and the
    # tree library refuses them, so they are left out; the model is otherwise unchanged
    cols = [c for c in feature_cols(D) if c == "zone" or D[c].nunique(dropna=True) >= 2]
    X = D[cols]
    y = D.is_target.to_numpy().astype(int)
    pt = D["Pt5"] if mt_train < 5.5 else D["Pt6"]
    cw = (pt * D.Lam_over_n * D.ratio).to_numpy()
    K = cw[y == 0].mean()
    w = np.where(y == 1, 1.0, cw / K)
    m = HistGradientBoostingClassifier(loss="log_loss", early_stopping=False, categorical_features=[X.columns.get_loc("zone")],
                                       random_state=seed, **params)
    m.fit(X, y, sample_weight=w)
    m.cols_ = cols
    return m, K


def f_of(m, K, D):
    p = np.clip(m.predict_proba(D[getattr(m, "cols_", None) or feature_cols(D)])[:, 1], 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p)) - np.log(K)


def alpha_for(f, D):
    t6 = (D.is_target & (D.mag >= 5.95)).to_numpy()
    c = (~D.is_target).to_numpy()
    w6 = (D.Pt6 * D.Lam_over_n * D.ratio).to_numpy()
    return float(np.log(t6.sum() / np.sum(w6[c] * np.exp(f[c]))))


def weekly_terms(f, alpha, D, T1, n_weeks):
    """Per week: sum over M6+ targets of (f + alpha), minus the controls' Pt6-weighted (e^{f+alpha} - 1)."""
    wk = np.clip(np.floor((D.t.to_numpy() - T1) / 7.0).astype(int), 0, n_weeks - 1)
    t6 = (D.is_target & (D.mag >= 5.95)).to_numpy()
    c = (~D.is_target).to_numpy()
    w6 = (D.Pt6 * D.Lam_over_n * D.ratio).to_numpy()
    d = np.bincount(wk[t6], weights=f[t6] + alpha, minlength=n_weeks)
    d -= np.bincount(wk[c], weights=w6[c] * (np.exp(f[c] + alpha) - 1.0), minlength=n_weeks)
    n = np.bincount(wk[t6], minlength=n_weeks).astype(float)
    return d, n
