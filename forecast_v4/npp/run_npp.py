"""EarthquakeNPP: the v3 method on one dataset, frozen recipe (choices only from that dataset's validation window).

1. benchmark ETAS reproduced on the test window (plane convention, exactly as etas.evaluation)
2. G candidates (feature groups x tree sizes) fitted on the training window, chosen by the validation gain of
   base x G over the base
3. smoothed-seismicity map bandwidth chosen by the validation spatial score; blend weights (base x G, base, map)
   fitted on validation; the map is kept only if it adds > 0.001 nats per validation quake
4. G refitted on train + validation (the window the benchmark's ETAS was fitted on); scored once on the test window
5. scores per test quake: total, tll, sll (region convention), ETAS on the same footing, block bootstrap of the gain
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/forecast_v4/npp")
import npp  # noqa: E402

SIZES = {"S": dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=1.0),
         "M": dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0),
         "L": dict(learning_rate=0.05, max_iter=800, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0)}
GROUPS = {"cat": ("cat", "base"), "cat+loc": ("cat", "base", "loc")}
BWS = (1.0, 2.5, 5.0, 10.0, 20.0)
R_TRAIN, R_EVAL = 3.0, 5.0
N_SUB, K_SUB = 2000, 256
BLOCK = 30.0
MAP_MIN_GAIN = 0.001


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def coarse_cols(cols):
    """forecast_v3's coarser scales: radii 25 and 75 km only, windows of 1 day and longer."""
    import re
    out = []
    for c in cols:
        r = re.search(r"_r(\d+(?:\.\d+)?)(?:_|$)", c)
        w = re.search(r"_(\d+)(h|d)$", c)
        if r and float(r.group(1)) not in (25.0, 75.0):
            continue
        if w and w.group(2) == "h":
            continue
        out.append(c)
    return out


def neural_scores(W, name):
    m = pd.read_csv(f"{W}/{npp.REPO_REL}/Experiments/out_metrics.csv").drop_duplicates()
    m = m[(m.dataset == name) & ~m.model.isin(["ETAS", "Poisson"])].copy()
    m["total"] = m.tll + m.sll
    g = m.groupby("model").agg(tll=("tll", "mean"), sll=("sll", "mean"), total=("total", "mean"), sd=("total", "std"),
                               n=("total", "size"))
    return g


def main(W, name, seed0=100):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    os.makedirs(out_dir, exist_ok=True)
    dat = npp.load(W, name)
    B = npp.Base(dat)
    t, N = B.t, B.t.size
    T_tr, T_va, T_te, T_end = dat["T_train"], dat["T_val"], dat["T_test"], dat["T_end"]
    test_idx = dat["test_idx"]
    n_test = test_idx.size
    log(f"{name}: {N} events, train {int(((t >= T_tr) & (t < T_va)).sum())}, val {int(((t >= T_va) & (t < T_te)).sum())}, "
        f"test {n_test}; fin mean {B.fin.mean():.4f}")

    # ---- 1. reproduction (plane convention) ------------------------------------------------------------
    i1 = int(test_idx[0])
    ev = B.event_terms(i1 - 1, N)
    sc = npp.etas_scores(B, ev, i1)
    rep = dict(tll=float(sc["TLL"].mean()), sll=float(sc["SLL"].mean()), total=float(sc["LL"].mean()))
    pub = dat["scores"]["ETAS"]
    log(f"reproduced ETAS tll {rep['tll']:.5f} sll {rep['sll']:.5f} total {rep['total']:.5f} | published tll {pub['tll']:.5f} "
        f"sll {pub['sll']:.5f} total {-pub['nll']:.5f}")
    lam_te, gR_te = sc["lam"], sc["gR"]          # base rate and region ground rate at test quakes (j < i)

    # ---- 2. G on train, chosen on validation -------------------------------------------------------------
    Ftr, _ = npp.rows(B, T_tr, T_va, R_TRAIN, seed0 + 1, groups=("cat", "base", "loc"))
    log(f"train rows {len(Ftr)} (targets {int(Ftr.is_target.sum())})")
    Fva, Cva = npp.rows(B, T_va, T_te, R_EVAL, seed0 + 2, groups=("cat", "base", "loc"))
    nva = int(Fva.is_target.sum())
    log(f"val rows {len(Fva)} (targets {nva})")
    cand = []
    models = {}
    for gname, groups in GROUPS.items():
        cols = npp.feat_cols(Ftr, groups)
        for sname, params in SIZES.items():
            m = npp.fit(Ftr, cols, params)
            f = npp.f_of(m, Fva) + m.alpha_
            a, b = npp.gain_terms(Fva, f)
            g = (a.sum() - b.sum()) / nva
            se = npp.fixed_count_se(b, nva)
            cand.append(dict(groups=gname, size=sname, val_gain=g, mc_se=se, alpha=m.alpha_))
            models[(gname, sname)] = (m, f)
            log(f"  G {gname:8s} {sname}: val gain {g:+.4f} per quake (MC se {se:.4f}), alpha {m.alpha_:+.3f}")
    cand = pd.DataFrame(cand)
    best = cand.sort_values("val_gain", ascending=False).iloc[0]
    gbest, sbest = best["groups"], best["size"]
    m_va, f_va = models[(gbest, sbest)]
    log(f"chosen G: {gbest} {sbest} (val gain {best['val_gain']:+.4f})")
    # diagnostic only (not used for any choice): forecast_v3's coarser scales (25 and 75 km, windows of 1 day and up)
    coarse = coarse_cols(npp.feat_cols(Ftr, GROUPS[gbest]))
    m_c = npp.fit(Ftr, coarse, SIZES[sbest])
    f_c = npp.f_of(m_c, Fva) + m_c.alpha_
    a_c, b_c = npp.gain_terms(Fva, f_c)
    coarse_gain = (a_c.sum() - b_c.sum()) / nva
    log(f"  diagnostic: v3 coarse scales ({len(coarse)} features) {gbest} {sbest}: val gain {coarse_gain:+.4f}")

    # ---- 3. map bandwidth and blend on validation ---------------------------------------------------------
    tv = Fva.is_target.to_numpy()
    L_va = Fva.L.to_numpy()
    lamB_va = 10 ** Fva["log10_lam_base"].to_numpy()[tv]
    GLam_va = float(np.sum(L_va[~tv] * np.exp(f_va[~tv])))
    LamB_va = float(B.expected_region([T_va, T_te])[0])
    C_va = float(((t >= T_tr) & (t < T_va)).sum() / (T_va - T_tr))
    sp = []
    for bw in BWS:
        mp = npp.Map(B, 0.0, T_va, bw, C_va)
        sp.append(float(np.mean(np.log(mp.density(Fva.la.to_numpy()[tv], Fva.lo.to_numpy()[tv])))))
    bw = BWS[int(np.argmax(sp))]
    log("map spatial score per val quake: " + ", ".join(f"{b:g} km {s:.4f}" for b, s in zip(BWS, sp)) + f" -> {bw:g} km")
    mp = npp.Map(B, 0.0, T_va, bw, C_va)
    lamM_va = mp.rate(Fva.la.to_numpy()[tv], Fva.lo.to_numpy()[tv])
    LamM_va = C_va * (T_te - T_va)
    lamG_va = lamB_va * np.exp(f_va[tv])
    ll_G = (np.sum(np.log(lamG_va)) - GLam_va) / nva
    ll_B = (np.sum(np.log(lamB_va)) - LamB_va) / nva
    w2, ll2 = npp.fit_blend(lamG_va, lamB_va, lamM_va, GLam_va, LamB_va, LamM_va, use_map=False)
    w3, ll3 = npp.fit_blend(lamG_va, lamB_va, lamM_va, GLam_va, LamB_va, LamM_va, use_map=True)
    ll2, ll3 = ll2 / nva, ll3 / nva
    use_map = (ll3 - ll2) > MAP_MIN_GAIN
    w = np.r_[w3] if use_map else np.r_[w2, 0.0]
    log(f"val LL per quake: base {ll_B:.4f}, base x G {ll_G:.4f}, blend(G, base) {ll2:.4f} w {np.round(w2, 4)}, "
        f"blend(G, base, map) {ll3:.4f} w {np.round(w3, 4)} -> map {'kept' if use_map else 'not kept'}")

    # ---- 4. refit on train + validation ------------------------------------------------------------------
    Ftv, _ = npp.rows(B, T_tr, T_te, R_TRAIN, seed0 + 3, groups=("cat", "base", "loc"))
    m_fin = npp.fit(Ftv, npp.feat_cols(Ftv, GROUPS[gbest]), SIZES[sbest])
    log(f"refit on train+val rows {len(Ftv)}: alpha {m_fin.alpha_:+.3f}")
    C_te = float(((t >= T_tr) & (t < T_te)).sum() / (T_te - T_tr))
    mp_te = npp.Map(B, 0.0, T_te, bw, C_te)

    # ---- 5. test ----------------------------------------------------------------------------------------
    Fte, Cte = npp.rows(B, T_te, T_end, R_EVAL, seed0 + 4, groups=("cat", "base", "loc"))
    te = Fte.is_target.to_numpy()
    assert np.array_equal(Fte.ev.to_numpy()[te], test_idx)
    f_te = npp.f_of(m_fin, Fte) + m_fin.alpha_
    G_ev = np.exp(f_te[te])
    tc, Lc, Gc = Fte.t.to_numpy()[~te], Fte.L.to_numpy()[~te], np.exp(f_te[~te])
    lamM_te = mp_te.rate(B.la[test_idx], B.lo[test_idx])
    edges = np.arange(T_te, T_end, BLOCK)
    edges = np.r_[edges, T_end] if edges[-1] < T_end - 1e-9 else edges
    nb = edges.size - 1
    bi = np.clip(np.searchsorted(edges, t[test_idx], side="right") - 1, 0, nb - 1)
    bc = np.clip(np.searchsorted(edges, tc, side="right") - 1, 0, nb - 1)
    n_b = np.bincount(bi, minlength=nb).astype(float)
    LamB_b = B.expected_region(edges)
    LamG_b = npp.corrected_integrals(LamB_b, bc, Lc, Gc)
    LamM_b = C_te * np.diff(edges)
    w1, w2_, w3_ = w
    rate_v3 = w1 * G_ev * lam_te + w2_ * lam_te + w3_ * lamM_te
    LL_E_b = np.bincount(bi, weights=np.log(lam_te), minlength=nb) - LamB_b
    LL_G_b = np.bincount(bi, weights=np.log(G_ev * lam_te), minlength=nb) - LamG_b
    LL_V_b = np.bincount(bi, weights=np.log(rate_v3), minlength=nb) - (w1 * LamG_b + w2_ * LamB_b + w3_ * LamM_b)
    LL_P_b = np.bincount(bi, weights=sc["LL"], minlength=nb)          # benchmark's ETAS per event (plane)
    mc_se_G = npp.fixed_count_se(Lc * (Gc - 1.0), n_test)
    tot = lambda x: float(x.sum() / n_test)
    # ground rates for tll: subsample of test quakes, points from the base's spatial density at each time
    rng = np.random.default_rng(seed0 + 5)
    sub = np.sort(rng.choice(n_test, size=min(N_SUB, n_test), replace=False))
    qt, qla, qlo = [], [], []
    for s_ in sub:
        i = int(test_idx[s_])
        la_, lo_ = B.space_points(i, K_SUB, rng)
        qt.append(np.full(K_SUB, t[i])); qla.append(la_); qlo.append(lo_)
    Fsp = npp.features(B, np.concatenate(qt), np.concatenate(qla), np.concatenate(qlo), groups=("cat", "base", "loc"))
    gbar = np.exp(npp.f_of(m_fin, Fsp) + m_fin.alpha_).reshape(-1, K_SUB).mean(1)
    lng_E = np.log(gR_te)
    tll_E = float(lng_E.mean() - LamB_b.sum() / n_test)
    sll_E = float(np.mean(np.log(lam_te) - lng_E))
    tll_G = float(lng_E.mean() + np.mean(np.log(gbar)) - LamG_b.sum() / n_test)
    ratio_V = np.log(w1 * gbar + w2_ + w3_ * C_te / gR_te[sub])
    tll_V = float(lng_E.mean() + ratio_V.mean() - (w1 * LamG_b + w2_ * LamB_b + w3_ * LamM_b).sum() / n_test)
    res = {}
    res["ETAS_published"] = dict(tll=pub["tll"], sll=pub["sll"], total=-pub["nll"])
    res["ETAS_reproduced_plane"] = rep
    res["ETAS_region"] = dict(tll=tll_E, sll=sll_E, total=tot(LL_E_b))
    res["baseG_region"] = dict(tll=tll_G, sll=tot(LL_G_b) - tll_G, total=tot(LL_G_b))
    res["v3_region"] = dict(tll=tll_V, sll=tot(LL_V_b) - tll_V, total=tot(LL_V_b))
    pois = dat["scores"]["Poisson"]
    res["Poisson_published"] = dict(tll=pois["tll"], sll=pois["sll"], total=-pois["nll"])
    gain, ci = npp.block_boot(LL_V_b - LL_E_b, n_b)
    gainG, ciG = npp.block_boot(LL_G_b - LL_E_b, n_b)
    gainP, ciP = npp.block_boot(LL_V_b - LL_P_b, n_b)
    # tll subsample error (sd of the mean of the log ratio)
    tll_se = float(np.std(ratio_V - np.log(w2_ + w1 + 0 * ratio_V), ddof=1) / np.sqrt(sub.size)) if sub.size > 1 else np.nan
    log(f"test: ETAS(region) {res['ETAS_region']['total']:.4f}, base x G {res['baseG_region']['total']:.4f}, "
        f"v3 {res['v3_region']['total']:.4f}; gain over ETAS(region) {gain:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]; "
        f"MC se of G's integral {mc_se_G:.4f}")
    neu = neural_scores(W, name)
    best_neu = neu.total.idxmax()
    rows_out = []
    for k, v in res.items():
        rows_out.append(dict(dataset=name, model=k, n_test=n_test, tll=v["tll"], sll=v["sll"], total=v["total"]))
    for k, v in neu.iterrows():
        rows_out.append(dict(dataset=name, model=f"neural_{k}_meanseeds", n_test=n_test, tll=v["tll"], sll=v["sll"],
                             total=v["total"], total_sd=v["sd"], n_seeds=int(v["n"])))
    R = pd.DataFrame(rows_out)
    R.to_csv(f"{out_dir}/results_{name}.csv", index=False)
    info = dict(dataset=name, n_test=n_test, chosen_G=f"{gbest}/{sbest}", val_candidates=cand.to_dict("records"),
                map_bw_km=bw, map_scores=dict(zip(map(str, BWS), sp)), use_map=bool(use_map), blend_w=list(map(float, w)),
                val_ll=dict(base=ll_B, baseG=ll_G, blend2=ll2, blend3=ll3), alpha_final=m_fin.alpha_,
                gain_v3_vs_ETASregion=[gain] + ci, gain_baseG_vs_ETASregion=[gainG] + ciG,
                gain_v3_vs_ETASpublished=[gainP] + ciP, mc_se_G=mc_se_G, mc_se_v3=abs(w1) * mc_se_G, tll_sub_se=tll_se,
                region_minus_plane_ETAS=res["ETAS_region"]["total"] - rep["total"],
                best_neural=best_neu, best_neural_total=float(neu.total.max()), n_blocks=int(nb),
                coarse_scales_val_gain=float(coarse_gain), n_features=len(m_fin.cols_))
    json.dump(info, open(f"{out_dir}/info_{name}.json", "w"), indent=1, default=float)
    np.savez(f"{out_dir}/blocks_{name}.npz", n_b=n_b, LL_E_b=LL_E_b, LL_G_b=LL_G_b, LL_V_b=LL_V_b, LL_P_b=LL_P_b,
             edges=edges)
    log(f"wrote results_{name}.csv; v3 total {res['v3_region']['total']:.4f} vs best neural ({best_neu}) {neu.total.max():.4f}")
    write_summary(W)
    return R, info


def write_summary(W):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    rows = []
    for name in npp.DATASETS:
        fr, fi = f"{out_dir}/results_{name}.csv", f"{out_dir}/info_{name}.json"
        if not (os.path.exists(fr) and os.path.exists(fi)):
            continue
        R = pd.read_csv(fr).set_index("model")
        info = json.load(open(fi))
        neu = R[R.index.str.startswith("neural_")]
        bn = neu.total.idxmax()
        g, lo, hi = info["gain_v3_vs_ETASregion"]
        gp, lop, hip = info["gain_v3_vs_ETASpublished"]
        row = dict(dataset=name, n_test=int(info["n_test"]))
        for key, tag in (("ETAS_published", "ETAS_theirs"), ("ETAS_reproduced_plane", "ETAS_ours_repro"),
                         ("ETAS_region", "ETAS_region"), ("v3_region", "v3")):
            for col in ("tll", "sll", "total"):
                row[f"{tag}_{col}"] = R.loc[key, col]
        row.update(gain_vs_ETAS_region=g, gain_lo=lo, gain_hi=hi, gain_vs_ETAS_published=gp, gain_pub_lo=lop,
                   gain_pub_hi=hip, best_neural_model=bn.replace("neural_", "").replace("_meanseeds", ""),
                   best_neural_total_mean=R.loc[bn, "total"], best_neural_total_sd=R.loc[bn, "total_sd"],
                   Poisson_total=R.loc["Poisson_published", "total"], baseG_total=R.loc["baseG_region", "total"],
                   chosen_G=info["chosen_G"], map_kept=info["use_map"], blend_w=" ".join(f"{x:.4f}" for x in info["blend_w"]),
                   val_gain_chosen=max(c["val_gain"] for c in info["val_candidates"]),
                   coarse_scales_val_gain=info.get("coarse_scales_val_gain", np.nan), mc_se_G=info["mc_se_G"])
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(f"{out_dir}/summary.csv", index=False)
    return S


if __name__ == "__main__":
    main(os.environ["QUAKE_WORKDIR"], sys.argv[1])
