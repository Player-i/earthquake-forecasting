"""Pre-publication step 5: where the frozen v3's test gain over the strongest ETAS comes from. New file; the frozen
modules are imported unchanged.

Strongest ETAS per catalog: the best test total (region convention) among the benchmark's published ETAS, ETAS-free
and ETAS-adaptive (choosing the strongest comparator on test can only make v3's gain smaller).
Exact split of the total gain over bins of a covariate c(t, x):
    gain_bin = sum over test quakes in the bin of [ln rate_v3 - ln rate_E]  -  [expected_v3(bin) - expected_E(bin)]
expected_v3(bin) = w1 * sum over v3's own test controls in the bin of L * G  +  w2 * Lambda_base * (share of the
controls' L in the bin)   (v3 = w1 base x G + w2 base; the scored integral was exactly this);
expected_E(bin) = Lambda_E (exact) * share of L of the strongest ETAS's own controls (sampled from its intensity) in
the bin. The bins of each covariate add up to the total gain.
Covariates: days since the last quake of M >= mc + 2 within 20 km (none: beyond the catalogue), and the distance to
the nearest earlier quake (any M >= mc); both from the frozen C feature code. Plus tll / sll parts and the five most
important features by permutation on validation (rescore_frozen.py).
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/forecast_v4/npp")
import npp  # noqa: E402
import freefit  # noqa: E402
import adaptive as ad  # noqa: E402

TB = [(0, 1 / 24, "<1 h"), (1 / 24, 1, "1 h-1 d"), (1, 7, "1-7 d"), (7, 30, "7-30 d"), (30, 365, "30 d-1 yr"),
      (365, np.inf, ">1 yr or none")]
DB = [(0, 0.5, "<0.5 km"), (0.5, 1, "0.5-1 km"), (1, 2, "1-2 km"), (2, 5, "2-5 km"), (5, 10, "5-10 km"), (10, np.inf, ">10 km")]
C_ = npp.C_


def _feats1(B, keep, qt, qla, qlo, R=20.0, T=1e7):
    out = np.empty((qt.size, npp._lib.feat_size(1, 1)))
    npp._lib.feats(qt.size, C_(qt), C_(qla), C_(qlo), int(keep.sum()), C_(B.t[keep]), C_(B.la[keep]), C_(B.lo[keep]),
                   C_(B.m[keep]), B.mc, 1, C_([R]), 1, C_([T]), npp.KM_DEG, out)
    return out


def covariates(B, qt, qla, qlo):
    big = B.m >= B.mc + 2 - 1e-6
    o1 = _feats1(B, big, qt, qla, qlo)
    since = np.where(o1[:, 0] > 0, o1[:, 2], 1e9)              # days since the last M >= mc + 2 within 20 km (none: 1e9)
    o2 = _feats1(B, np.ones(B.t.size, bool), qt, qla, qlo)
    near = np.where(o2[:, 3] < 998, o2[:, 3], 1e9)               # km to the nearest earlier quake (none: 1e9)
    return since, near


def split(cov_ev, cov_v, cov_e, bins, dlog, Lv, Gv, w1, w2, LamB, Le, LamE):
    rows = []
    for lo_, hi_, lab in bins:
        a = (cov_ev >= lo_) & (cov_ev < hi_)
        b = (cov_v >= lo_) & (cov_v < hi_)
        c = (cov_e >= lo_) & (cov_e < hi_)
        S = float(dlog[a].sum())
        Iv = float(w1 * np.sum(Lv[b] * Gv[b]) + w2 * LamB * Lv[b].sum() / Lv.sum())
        Ie = float(LamE * Le[c].sum() / Le.sum())
        rows.append(dict(bin=lab, n_quakes=int(a.sum()), log_rate_term=S, expected_v3=Iv, expected_etas=Ie, gain_nats=S - (Iv - Ie)))
    return rows


def sample_controls_safe(B, T1, T2, r, rng):
    """npp.Base.sample_controls (frozen) with each source's window weight clipped at 0: for sources far older than the
    Omori taper the difference I(hi) - I(lo) is below rounding and can come out as -1e-17, which numpy's multinomial
    rejects (it raises; it never biases)."""
    Lbg = B.bg_day_R * (T2 - T1)
    sel = np.nonzero(B.t < T2)[0]
    lo_ = np.maximum(T1 - B.t[sel], 0.0)
    hi_ = T2 - B.t[sel]
    Ilo, Ihi = B.I(lo_), B.I(hi_)
    E = np.maximum(B.ASR[sel] * (Ihi - Ilo), 0.0)
    Ltr = float(E.sum())
    Lam = Lbg + Ltr
    n = int(round(r * Lam))
    nb = int(rng.binomial(n, Lbg / Lam))
    bla, blo = B.bg_points(nb, rng)
    bt = rng.uniform(T1, T2, bla.size)
    cnt = rng.multinomial(n - nb, E / Ltr)
    par = np.repeat(sel, cnt)
    rep = np.repeat(np.arange(sel.size), cnt)
    v = Ilo[rep] + rng.random(rep.size) * (Ihi[rep] - Ilo[rep])
    s = np.clip(B.I_inv(v), lo_[rep], hi_[rep])
    tt = B.t[par] + s
    tla, tlo = B.kernel_points(par, rng)
    ok = np.isfinite(tla)
    t_ = np.r_[bt, tt[ok]]
    return dict(t=t_, la=np.r_[bla, tla[ok]], lo=np.r_[blo, tlo[ok]], L=Lam / max(t_.size, 1), Lam=Lam, n=t_.size)


def main(W, name, seed=777):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    s5 = f"{out_dir}/step5"
    dat = npp.load(W, name)
    T_te, T_end = dat["T_test"], dat["T_end"]
    v = np.load(f"{s5}/{name}_v3test.npz")
    Ra = pd.read_csv(f"{out_dir}/results_adaptive_{name}.csv").set_index("model")
    R0 = pd.read_csv(f"{out_dir}/results_{name}.csv").set_index("model")
    cands = {"theirs": R0.loc["ETAS_region", "total"], "free": Ra.loc["ETAS_free", "total"], "adaptive": Ra.loc["ETAS_adaptive", "total"]}
    best = max(cands, key=cands.get)
    Bpub = npp.Base(dat)
    if best == "theirs":
        BE, lamE = Bpub, v["lam_pub"]
        partsE = R0.loc["ETAS_region"]
    elif best == "free":
        BE = freefit.base_from(dat, pickle.load(open(f"{s5}/{name}_free_fit.pkl", "rb")))
        lamE = v["lam_free"]
        partsE = Ra.loc["ETAS_free"]
    else:
        BE = ad.AdaptiveBase(dat, pickle.load(open(f"{s5}/{name}_adaptive_fit.pkl", "rb")))
        lamE = np.load(f"{s5}/{name}_adaptive_test.npz")["lam"]
        partsE = Ra.loc["ETAS_adaptive"]
    te = v["is_target"]
    w1, w2, w3 = v["blend_w"]
    assert w3 == 0.0
    lam_pub = v["lam_pub"]
    lam_v3 = w1 * np.exp(v["f"][te]) * lam_pub + w2 * lam_pub
    LamB = float(Bpub.expected_region([T_te, T_end])[0])
    LamE = float(BE.expected_region([T_te, T_end])[0])
    Lv, Gv = v["L"][~te], np.exp(v["f"][~te])
    n = int(te.sum())
    tot_v3 = (np.log(lam_v3).sum() - (w1 * np.sum(Lv * Gv) + w2 * LamB)) / n
    tot_E = (np.log(lamE).sum() - LamE) / n
    # the strongest ETAS's own controls (r = 5 per expected quake, as v3's)
    CE = sample_controls_safe(BE, T_te, T_end, 5.0, np.random.default_rng(seed))
    qt_ev, qla_ev, qlo_ev = v["t"][te], v["la"][te], v["lo"][te]
    s_ev, d_ev = covariates(Bpub, qt_ev, qla_ev, qlo_ev)
    s_v, d_v = covariates(Bpub, v["t"][~te], v["la"][~te], v["lo"][~te])
    s_e, d_e = covariates(Bpub, CE["t"], CE["la"], CE["lo"])
    Le = np.full(CE["t"].size, CE["L"])
    dlog = np.log(lam_v3) - np.log(lamE)
    out = []
    for kind, bins, ce, cv, cc in (("days_since_M>=mc+2_within_20km", TB, s_ev, s_v, s_e),
                                   ("km_to_nearest_earlier_quake", DB, d_ev, d_v, d_e)):
        rows = split(ce, cv, cc, bins, dlog, Lv, Gv, w1, w2, LamB, Le, LamE)
        G = sum(r["gain_nats"] for r in rows)
        for r in rows:
            r.update(dataset=name, strongest_etas=best, breakdown=kind, share_quakes=r["n_quakes"] / n,
                     gain_per_quake_in_bin=r["gain_nats"] / max(r["n_quakes"], 1), share_of_gain=r["gain_nats"] / G,
                     gain_per_test_quake=r["gain_nats"] / n)
        out += rows
    v3p = R0.loc["v3_region"]
    for part in ("tll", "sll", "total"):
        out.append(dict(dataset=name, strongest_etas=best, breakdown="temporal_spatial_parts", bin=part,
                        gain_per_test_quake=float(v3p[part] - partsE[part])))
    imp = pd.read_csv(f"{s5}/{name}_perm_importance.csv").head(5)
    for rank, r in enumerate(imp.itertuples(), 1):
        out.append(dict(dataset=name, strongest_etas=best, breakdown="permutation_importance_validation", bin=f"{rank}:{r.feature}",
                        gain_per_test_quake=float(r.drop)))
    D = pd.DataFrame(out)
    D["check_total_gain"] = tot_v3 - tot_E
    D["check_v3_total"] = tot_v3
    D["check_v3_total_scored"] = float(v3p["total"])
    D.to_csv(f"{s5}/{name}_breakdown.csv", index=False)
    return D


def write_all(W):
    s5 = f"{W}/.cache/forecast_v4/npp_bench/step5"
    parts = [pd.read_csv(f"{s5}/{n}_breakdown.csv") for n in npp.DATASETS if os.path.exists(f"{s5}/{n}_breakdown.csv")]
    D = pd.concat(parts, ignore_index=True)
    D.to_csv(f"{W}/.cache/forecast_v4/npp_bench/gain_breakdown.csv", index=False)
    return D


if __name__ == "__main__":
    main(os.environ["QUAKE_WORKDIR"], sys.argv[1])
