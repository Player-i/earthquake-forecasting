"""EarthquakeNPP, part 2: ETAS-free (free background, ETH style), the frozen v3 against it, and v3 rebuilt on it.
Frozen recipe: every choice from the catalog's own validation window; each test window scored once; region-integrated
scorer and 30-day block bootstrap as in run_npp.

ETAS-free: etasfast (the etas package's EM with free_background=True: background probabilities smoothed by a
Gaussian kernel) on the benchmark's catalog, region, Mc, rounding and windows, started from the benchmark's theta_0.
Bandwidth: the train-only fit's validation log-likelihood over 1, 2.5, 5, 10, 20 km (extended once to 0.5 or 40 km
when the best is at an end); refit on train + validation with it; scored once on the test window. The kernel's
reference magnitude is the fit's own (mc - delta_m / 2).
v3 on ETAS-free: run_npp's recipe (feature groups x tree sizes by validation gain, map and blend weights on
validation) with the train-only ETAS-free as the base for training and validation, and the train + validation
ETAS-free for the final refit and the test.
Diagnostic (no choice made from it): the benchmark's published parameters evaluated with the fit's reference
magnitude (mc - delta_m / 2) instead of mc, region convention.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/forecast_v4/npp")
import npp  # noqa: E402
import freefit  # noqa: E402
import run_npp  # noqa: E402

BWS = (1.0, 2.5, 5.0, 10.0, 20.0)
EXT = {1.0: 0.5, 20.0: 40.0}
SEED0 = 200


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def test_terms(B, dat, edges):
    """Base B on the test window: rate and region ground rate at each test quake (quakes before it by position, as
    the benchmark), per-block log-likelihood (region convention), tll, sll, total per quake."""
    idx = dat["test_idx"]
    N = B.t.size
    assert idx[-1] == N - 1 and np.all(np.diff(idx) == 1)
    ev = B.event_terms(int(idx[0]), N)
    lam, gR = ev["lam"], ev["gR"]
    nb = edges.size - 1
    bi = np.clip(np.searchsorted(edges, B.t[idx], side="right") - 1, 0, nb - 1)
    Lam_b = B.expected_region(edges)
    LL_b = np.bincount(bi, weights=np.log(lam), minlength=nb) - Lam_b
    n = idx.size
    tll = float(np.mean(np.log(gR)) - Lam_b.sum() / n)
    tot = float(LL_b.sum() / n)
    return dict(lam=lam, gR=gR, Lam_b=Lam_b, LL_b=LL_b, bi=bi, tll=tll, sll=tot - tll, total=tot)


def g_pipeline(dat, Btr, Bfin, edges, base_te):
    """run_npp's recipe on given bases; returns the test per-block log-likelihoods of base x G and of the blend,
    their tll / sll, and the validation record."""
    R_TRAIN, R_EVAL, SIZES, GROUPS = run_npp.R_TRAIN, run_npp.R_EVAL, run_npp.SIZES, run_npp.GROUPS
    t = Bfin.t
    T_tr, T_va, T_te, T_end = dat["T_train"], dat["T_val"], dat["T_test"], dat["T_end"]
    test_idx = dat["test_idx"]
    n_test = test_idx.size
    Ftr, _ = npp.rows(Btr, T_tr, T_va, R_TRAIN, SEED0 + 1, groups=("cat", "base", "loc"))
    Fva, _ = npp.rows(Btr, T_va, T_te, R_EVAL, SEED0 + 2, groups=("cat", "base", "loc"))
    nva = int(Fva.is_target.sum())
    log(f"  rows: train {len(Ftr)}, val {len(Fva)}")
    cand, models = [], {}
    for gname, groups in GROUPS.items():
        cols = npp.feat_cols(Ftr, groups)
        for sname, params in SIZES.items():
            m = npp.fit(Ftr, cols, params)
            f = npp.f_of(m, Fva) + m.alpha_
            a, b = npp.gain_terms(Fva, f)
            g = (a.sum() - b.sum()) / nva
            cand.append(dict(groups=gname, size=sname, val_gain=float(g), mc_se=float(npp.fixed_count_se(b, nva))))
            models[(gname, sname)] = (m, f)
            log(f"  G {gname:8s} {sname}: val gain over ETAS-free {g:+.4f}")
    best = max(cand, key=lambda r: r["val_gain"])
    gbest, sbest = best["groups"], best["size"]
    _, f_va = models[(gbest, sbest)]
    tv = Fva.is_target.to_numpy()
    L_va = Fva.L.to_numpy()
    lamB_va = 10 ** Fva["log10_lam_base"].to_numpy()[tv]
    GLam_va = float(np.sum(L_va[~tv] * np.exp(f_va[~tv])))
    LamB_va = float(Btr.expected_region([T_va, T_te])[0])
    C_va = float(((t >= T_tr) & (t < T_va)).sum() / (T_va - T_tr))
    sp = []
    for bw in run_npp.BWS:
        mp = npp.Map(Btr, 0.0, T_va, bw, C_va)
        sp.append(float(np.mean(np.log(mp.density(Fva.la.to_numpy()[tv], Fva.lo.to_numpy()[tv])))))
    bw_map = run_npp.BWS[int(np.argmax(sp))]
    mp = npp.Map(Btr, 0.0, T_va, bw_map, C_va)
    lamM_va = mp.rate(Fva.la.to_numpy()[tv], Fva.lo.to_numpy()[tv])
    LamM_va = C_va * (T_te - T_va)
    lamG_va = lamB_va * np.exp(f_va[tv])
    ll_B = float((np.sum(np.log(lamB_va)) - LamB_va) / nva)
    ll_G = float((np.sum(np.log(lamG_va)) - GLam_va) / nva)
    w2, ll2 = npp.fit_blend(lamG_va, lamB_va, lamM_va, GLam_va, LamB_va, LamM_va, use_map=False)
    w3, ll3 = npp.fit_blend(lamG_va, lamB_va, lamM_va, GLam_va, LamB_va, LamM_va, use_map=True)
    ll2, ll3 = ll2 / nva, ll3 / nva
    use_map = (ll3 - ll2) > run_npp.MAP_MIN_GAIN
    w = np.r_[w3] if use_map else np.r_[w2, 0.0]
    log(f"  chosen G {gbest}/{sbest}; val LL: ETAS-free {ll_B:.4f}, x G {ll_G:.4f}, blend {ll2:.4f} w {np.round(w2, 4)}, "
        f"with map ({bw_map:g} km) {ll3:.4f} -> map {'kept' if use_map else 'not kept'}")
    cols_best = models[(gbest, sbest)][0].cols_
    del Ftr, Fva, models
    gc.collect()
    Ftv, _ = npp.rows(Bfin, T_tr, T_te, R_TRAIN, SEED0 + 3, groups=("cat", "base", "loc"))
    m_fin = npp.fit(Ftv, cols_best, SIZES[sbest])
    del Ftv
    gc.collect()
    C_te = float(((t >= T_tr) & (t < T_te)).sum() / (T_te - T_tr))
    mp_te = npp.Map(Bfin, 0.0, T_te, bw_map, C_te)
    Fte, _ = npp.rows(Bfin, T_te, T_end, R_EVAL, SEED0 + 4, groups=("cat", "base", "loc"))
    te = Fte.is_target.to_numpy()
    assert np.array_equal(Fte.ev.to_numpy()[te], test_idx)
    f_te = npp.f_of(m_fin, Fte) + m_fin.alpha_
    G_ev = np.exp(f_te[te])
    tc, Lc, Gc = Fte.t.to_numpy()[~te], Fte.L.to_numpy()[~te], np.exp(f_te[~te])
    lam_te, gR_te = base_te["lam"], base_te["gR"]
    lamM_te = mp_te.rate(Bfin.la[test_idx], Bfin.lo[test_idx])
    nb = edges.size - 1
    bi = base_te["bi"]
    bc = np.clip(np.searchsorted(edges, tc, side="right") - 1, 0, nb - 1)
    LamB_b = base_te["Lam_b"]
    LamG_b = npp.corrected_integrals(LamB_b, bc, Lc, Gc)
    LamM_b = C_te * np.diff(edges)
    w1, w2_, w3_ = w
    LL_G_b = np.bincount(bi, weights=np.log(G_ev * lam_te), minlength=nb) - LamG_b
    rate_v = w1 * G_ev * lam_te + w2_ * lam_te + w3_ * lamM_te
    LL_V_b = np.bincount(bi, weights=np.log(rate_v), minlength=nb) - (w1 * LamG_b + w2_ * LamB_b + w3_ * LamM_b)
    rng = np.random.default_rng(SEED0 + 5)
    sub = np.sort(rng.choice(n_test, size=min(run_npp.N_SUB, n_test), replace=False))
    qt, qla, qlo = [], [], []
    for s_ in sub:
        i = int(test_idx[s_])
        la_, lo_ = Bfin.space_points(i, run_npp.K_SUB, rng)
        qt.append(np.full(la_.size, t[i])); qla.append(la_); qlo.append(lo_)
    Fsp = npp.features(Bfin, np.concatenate(qt), np.concatenate(qla), np.concatenate(qlo), groups=("cat", "base", "loc"))
    gbar = np.exp(npp.f_of(m_fin, Fsp) + m_fin.alpha_).reshape(-1, run_npp.K_SUB).mean(1)
    lng = np.log(gR_te)
    tll_G = float(lng.mean() + np.mean(np.log(gbar)) - LamG_b.sum() / n_test)
    ratio_V = np.log(w1 * gbar + w2_ + w3_ * C_te / gR_te[sub])
    tll_V = float(lng.mean() + ratio_V.mean() - (w1 * LamG_b + w2_ * LamB_b + w3_ * LamM_b).sum() / n_test)
    tot_G, tot_V = float(LL_G_b.sum() / n_test), float(LL_V_b.sum() / n_test)
    return dict(LL_G_b=LL_G_b, LL_V_b=LL_V_b, G=dict(tll=tll_G, sll=tot_G - tll_G, total=tot_G),
                V=dict(tll=tll_V, sll=tot_V - tll_V, total=tot_V), chosen=f"{gbest}/{sbest}", cand=cand,
                blend_w=[float(x) for x in w], use_map=bool(use_map), map_bw=bw_map,
                val_ll=dict(base=ll_B, baseG=ll_G, blend2=ll2, blend3=ll3), alpha=float(m_fin.alpha_),
                mc_se_G=npp.fixed_count_se(Lc * (Gc - 1.0), n_test),
                mc_se_V=abs(w1) * npp.fixed_count_se(Lc * (Gc - 1.0), n_test),
                tll_sub_se=float(np.std(ratio_V, ddof=1) / np.sqrt(sub.size)))


def main(W, name):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    dat = npp.load(W, name)
    cfg = dat["cfg"]
    T_va, T_te = dat["T_val"], dat["T_test"]
    blk = np.load(f"{out_dir}/blocks_{name}.npz")
    edges, n_b = blk["edges"], blk["n_b"]
    n_test = dat["test_idx"].size
    log(f"{name}: test {n_test}")
    # ---- 1. bandwidth on validation (train-only fits) -------------------------------------------------------
    fits, val = {}, {}
    val_end = npp.VAL_START[name] + " 00:00:00"

    def try_bw(bw):
        f = freefit.fit_free(W, dat, val_end, bw)
        B = freefit.base_from(dat, f)
        ll, n, Lam = freefit.window_ll(B, T_va, T_te)
        fits[bw], val[bw] = f, ll
        log(f"  bw {bw:5.1f} km: fit {f['invert_s']:.0f}s, {f['iterations']} it, NaN bg prob {f['n_nan']}; "
            f"val LL {ll:.4f} (expected {Lam:.0f} vs {n} quakes)")
        del B
        gc.collect()
    for bw in BWS:
        try_bw(bw)
    best = max(val, key=val.get)
    if best in EXT:
        try_bw(EXT[best])
        best = max(val, key=val.get)
    log(f"chosen bandwidth {best:g} km")
    # ---- 2. refit on train + validation; ETAS-free on the test window -----------------------------------------
    Ff = freefit.fit_free(W, dat, cfg["timewindow_end"], best)
    log(f"refit on train+val: {Ff['invert_s']:.0f}s, {Ff['iterations']} it, NaN bg prob {Ff['n_nan']}")
    Bfin = freefit.base_from(dat, Ff)
    Btr = freefit.base_from(dat, fits[best])
    te_free = test_terms(Bfin, dat, edges)
    assert np.array_equal(np.bincount(te_free["bi"], minlength=edges.size - 1).astype(float), n_b)
    Pfix = npp.Base(dat, m_ref=dat["mc"] - float(cfg["delta_m"]) / 2)
    te_pfix = test_terms(Pfix, dat, edges)
    del Pfix
    gc.collect()
    log(f"test: ETAS-free {te_free['total']:.4f} (tll {te_free['tll']:.4f}, sll {te_free['sll']:.4f}); published ETAS with "
        f"the fit's reference magnitude (diagnostic) {te_pfix['total']:.4f}")
    # ---- 3. v3 rebuilt on ETAS-free ---------------------------------------------------------------------------
    gp = g_pipeline(dat, Btr, Bfin, edges, te_free)
    # ---- 4. comparisons ---------------------------------------------------------------------------------------
    R0 = pd.read_csv(f"{out_dir}/results_{name}.csv").set_index("model")
    pub = R0.loc["ETAS_published"]
    LL_P_b, LL_E_b, LL_V0_b = blk["LL_P_b"], blk["LL_E_b"], blk["LL_V_b"]
    LL_F_b = te_free["LL_b"]
    gains = {}
    for key, d in (("free_vs_theirs", LL_F_b - LL_P_b), ("free_vs_theirs_region", LL_F_b - LL_E_b),
                   ("free_vs_theirs_mreffix", LL_F_b - te_pfix["LL_b"]),
                   ("v3frozen_vs_free", LL_V0_b - LL_F_b), ("v3free_vs_free", gp["LL_V_b"] - LL_F_b),
                   ("v3free_vs_theirs", gp["LL_V_b"] - LL_P_b), ("v3free_vs_theirs_region", gp["LL_V_b"] - LL_E_b),
                   ("v3free_vs_v3frozen", gp["LL_V_b"] - LL_V0_b), ("baseGfree_vs_free", gp["LL_G_b"] - LL_F_b)):
        g, ci = npp.block_boot(d, n_b)
        gains[key] = [g] + ci
    log("gains per quake: " + ", ".join(f"{k} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in gains.items()))
    rows = [dict(model="ETAS_theirs_published", tll=pub.tll, sll=pub.sll, total=pub.total),
            dict(model="ETAS_theirs_region", **{k: R0.loc["ETAS_region", k] for k in ("tll", "sll", "total")}),
            dict(model="ETAS_theirs_mreffix_region", tll=te_pfix["tll"], sll=te_pfix["sll"], total=te_pfix["total"]),
            dict(model="ETAS_free", tll=te_free["tll"], sll=te_free["sll"], total=te_free["total"]),
            dict(model="v3_frozen", **{k: R0.loc["v3_region", k] for k in ("tll", "sll", "total")}),
            dict(model="baseG_on_free", **gp["G"]),
            dict(model="v3_on_free", **gp["V"])]
    R = pd.DataFrame(rows)
    R.insert(0, "dataset", name)
    R["n_test"] = n_test
    R.to_csv(f"{out_dir}/results_freebg_{name}.csv", index=False)
    info = dict(dataset=name, n_test=n_test, bw_val_ll={str(k): v for k, v in val.items()}, chosen_bw_km=best,
                fit_trainval=dict(theta=Ff["theta"], iterations=Ff["iterations"], n_nan=Ff["n_nan"], n_hat=Ff["n_hat"],
                                  n_pairs=Ff["n_pairs"], m_ref=Ff["m_ref"]),
                fit_train=dict(theta=fits[best]["theta"], iterations=fits[best]["iterations"], n_nan=fits[best]["n_nan"]),
                gains=gains, v3free=dict(chosen=gp["chosen"], cand=gp["cand"], blend_w=gp["blend_w"], use_map=gp["use_map"],
                                         map_bw=gp["map_bw"], val_ll=gp["val_ll"], alpha=gp["alpha"], mc_se_G=gp["mc_se_G"], mc_se_V=gp["mc_se_V"],
                                         tll_sub_se=gp["tll_sub_se"]))
    json.dump(info, open(f"{out_dir}/info_freebg_{name}.json", "w"), indent=1, default=float)
    np.savez(f"{out_dir}/blocks_freebg_{name}.npz", n_b=n_b, edges=edges, LL_F_b=LL_F_b, LL_Pfix_b=te_pfix["LL_b"],
             LL_GF_b=gp["LL_G_b"], LL_VF_b=gp["LL_V_b"])
    write_summary(W)
    log(f"wrote results_freebg_{name}.csv")
    return R, info


def write_summary(W):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    out = []
    for name in npp.DATASETS:
        fr, fi = f"{out_dir}/results_freebg_{name}.csv", f"{out_dir}/info_freebg_{name}.json"
        if not (os.path.exists(fr) and os.path.exists(fi)):
            continue
        R = pd.read_csv(fr).set_index("model")
        info = json.load(open(fi))
        row = dict(dataset=name, n_test=int(info["n_test"]), chosen_bw_km=info["chosen_bw_km"])
        for key, tag in (("ETAS_theirs_published", "theirs"), ("ETAS_free", "free"), ("v3_frozen", "v3frozen"),
                         ("v3_on_free", "v3free"), ("ETAS_theirs_mreffix_region", "theirs_mreffix")):
            for col in ("tll", "sll", "total"):
                row[f"{tag}_{col}"] = R.loc[key, col]
        for k, v in info["gains"].items():
            row[f"gain_{k}"], row[f"gain_{k}_lo"], row[f"gain_{k}_hi"] = v
        row.update(v3free_chosen_G=info["v3free"]["chosen"], v3free_blend_w=" ".join(f"{x:.4f}" for x in info["v3free"]["blend_w"]),
                   v3free_map_kept=info["v3free"]["use_map"], v3free_mc_se=info["v3free"]["mc_se_G"],
                   free_nan_bg_prob=info["fit_trainval"]["n_nan"])
        out.append(row)
    S = pd.DataFrame(out)
    S.to_csv(f"{out_dir}/summary_freebg.csv", index=False)
    return S


if __name__ == "__main__":
    main(os.environ["QUAKE_WORKDIR"], sys.argv[1])
