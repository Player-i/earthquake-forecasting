"""Forecast v3, step 1: fit the catalog correction G = exp(f) to strong ETAS and score it (see ceiling.py).

Targets of M >= Mt_train are told from ETAS controls by boosted trees (logistic loss). Control weights
v = Pt(Mt_train) * (expected count per control) / K make the weighted log-odds equal f + ln K, so
f = logit(p) - ln K. A constant alpha, fitted on the training rows only, sets the M6+ expected count.
Score against ETAS for M >= 6 targets: S = sum over targets (f + alpha) - sum over controls of
Pt6 * (expected count per control) * (e^{f + alpha} - 1). Gain per quake = exp(S / N6).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

META = ["t", "la", "lo", "is_target", "mag", "Pt5", "Pt6", "Lam_over_n", "fold"]


def feature_cols(D):
    return [c for c in D.columns if c not in META]


def add_folds(D, T1, T2, nfold=5):
    D = D.copy()
    D["fold"] = np.clip(np.floor((D.t - T1) / ((T2 - T1) / nfold)).astype(int), 0, nfold - 1)
    return D


def rows_for(D, mt_train):
    """Training rows: controls plus targets of M >= mt_train (others dropped)."""
    keep = (~D.is_target) | (D.mag >= mt_train - 0.05)
    return D[keep]


def fit(D, mt_train, params, seed=0):
    X = D[feature_cols(D)]
    y = D.is_target.to_numpy().astype(int)
    pt = D["Pt5"] if mt_train < 5.5 else D["Pt6"]
    cw = (pt * D.Lam_over_n).to_numpy()
    K = cw[y == 0].mean()
    w = np.where(y == 1, 1.0, cw / K)
    cat = [X.columns.get_loc("zone")]
    m = HistGradientBoostingClassifier(loss="log_loss", early_stopping=False, categorical_features=cat,
                                       random_state=seed, **params)
    m.fit(X, y, sample_weight=w)
    return m, K


def f_of(model, K, D):
    p = model.predict_proba(D[feature_cols(D)])[:, 1]
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p)) - np.log(K)


def alpha_for(f, D):
    """Constant making the M6+ expected count equal the M6+ count, on the given rows."""
    t6 = (D.is_target & (D.mag >= 5.95)).to_numpy()
    c = (~D.is_target).to_numpy()
    c6 = (D.Pt6 * D.Lam_over_n).to_numpy()
    return float(np.log(t6.sum() / np.sum(c6[c] * np.exp(f[c]))))


def score6(f, D, alpha):
    t6 = (D.is_target & (D.mag >= 5.95)).to_numpy()
    c = (~D.is_target).to_numpy()
    c6 = (D.Pt6 * D.Lam_over_n).to_numpy()
    lift = f[t6] + alpha
    comp = np.sum(c6[c] * (np.exp(f[c] + alpha) - 1.0))
    return float(lift.sum() - comp), int(t6.sum()), lift, comp


def cross_validate(D, mt_train, params, nfold=5):
    """Held-out score per fold (train on the other folds, alpha from the training folds)."""
    out = []
    for k in range(nfold):
        tr, te = D[D.fold != k], D[D.fold == k]
        m, K = fit(rows_for(tr, mt_train), mt_train, params)
        a = alpha_for(f_of(m, K, tr), tr)
        s, n, lift, comp = score6(f_of(m, K, te), te, a)
        out.append(dict(fold=k, score=s, n6=n, lift_sum=float(lift.sum()), comp=comp))
    return pd.DataFrame(out)
