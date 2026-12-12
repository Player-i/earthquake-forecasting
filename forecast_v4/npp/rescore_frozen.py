"""Pre-publication step 3: re-score the frozen v3 and ETAS-free test results from the frozen code
(hashes in results/npp_frozen_hashes.txt). New file; imports the frozen modules without changing them.

frozen v3: run_npp.main exactly as frozen (deterministic: fixed seeds, trees without early stopping). npp.rows, npp.fit
and npp.etas_scores are wrapped only to keep what they return (validation rows, candidate models, test rows, the
published ETAS's per-event terms) for the gain breakdown and the permutation importance; nothing is changed.
ETAS-free: bandwidth re-chosen on validation with freefit (train-only fits, run_free's grid and extension rule), refit
on train + validation, scored on the test window with run_free.test_terms.
The files reported before the fixes are copied first to reported_v1/ (never overwritten) and compared to 1e-4.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import gc
import glob
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/forecast_v4/npp")
import npp  # noqa: E402
import freefit  # noqa: E402
import run_free  # noqa: E402
import run_npp  # noqa: E402

TOL = 1e-4


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def backup(out_dir):
    bk = f"{out_dir}/reported_v1"
    os.makedirs(bk, exist_ok=True)
    pats = ("results_*.csv", "info_*.json", "blocks_*.npz", "summary*.csv")
    for pat in pats:
        for f in glob.glob(f"{out_dir}/{pat}"):
            dst = f"{bk}/{os.path.basename(f)}"
            if not os.path.exists(dst):
                shutil.copy2(f, dst)
    return bk


class Capture:
    """Keeps what the frozen functions return during run_npp.main (calls pass through unchanged)."""

    def __init__(self, dat):
        self.dat, self.models, self.val, self.test, self.sc = dat, [], None, None, None

    def __enter__(self):
        self.o_rows, self.o_fit, self.o_sc = npp.rows, npp.fit, npp.etas_scores

        def rows(B, T1, T2, r, seed, groups=("cat", "base", "loc")):
            F, C = self.o_rows(B, T1, T2, r, seed, groups=groups)
            if abs(T1 - self.dat["T_val"]) < 1e-9 and abs(T2 - self.dat["T_test"]) < 1e-9:
                self.val = F
            elif abs(T1 - self.dat["T_test"]) < 1e-9:
                self.test = F
            return F, C

        def fit(F, cols, params, seed=0):
            m = self.o_fit(F, cols, params, seed=seed)
            self.models.append(m)
            return m

        def etas_scores(B, ev, i_first):
            sc = self.o_sc(B, ev, i_first)
            self.sc = sc
            return sc
        npp.rows, npp.fit, npp.etas_scores = rows, fit, etas_scores
        return self

    def __exit__(self, *a):
        npp.rows, npp.fit, npp.etas_scores = self.o_rows, self.o_fit, self.o_sc


def perm_importance(m, F, seed=0):
    """Drop in the validation gain of base x G over the base when one feature is permuted (one permutation each)."""
    rng = np.random.default_rng(seed)
    tg = F.is_target.to_numpy()
    L = F.L.to_numpy()
    X = F[m.cols_].to_numpy(np.float32)
    nt = tg.sum()

    def gain(Xm):
        p = np.clip(m.predict_proba(Xm)[:, 1], 1e-12, 1 - 1e-12)
        f = np.log(p / (1 - p)) - np.log(m.L_) + m.alpha_
        return float((f[tg].sum() - np.sum(L[~tg] * (np.exp(f[~tg]) - 1.0))) / nt)
    g0 = gain(X)
    out = []
    for k, c in enumerate(m.cols_):
        Xp = X.copy()
        Xp[:, k] = X[rng.permutation(X.shape[0]), k]
        out.append(dict(feature=c, drop=g0 - gain(Xp)))
    return g0, pd.DataFrame(out).sort_values("drop", ascending=False)


def rescore(W, name):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    s5 = f"{out_dir}/step5"
    os.makedirs(s5, exist_ok=True)
    bk = backup(out_dir)
    dat = npp.load(W, name)
    cfg = dat["cfg"]
    # ---- frozen v3: the frozen driver, unchanged ----------------------------------------------------------------
    rep = pd.read_csv(f"{bk}/results_{name}.csv").set_index("model")
    rep_info = json.load(open(f"{bk}/info_{name}.json"))
    with Capture(dat) as cap:
        R, info = run_npp.main(W, name)
    R = R.set_index("model")
    rows = []
    for model in ("ETAS_published", "ETAS_reproduced_plane", "ETAS_region", "baseG_region", "v3_region"):
        o, n = rep.loc[model], R.loc[model]
        rows.append(dict(dataset=name, model=model, total_reported=o.total, total_rescored=n.total,
                         abs_diff=abs(n.total - o.total), match_1e4=bool(abs(n.total - o.total) < TOL),
                         tll_reported=o.tll, sll_reported=o.sll, tll_rescored=n.tll, sll_rescored=n.sll))
    same_choice = (info["chosen_G"] == rep_info["chosen_G"]) and np.allclose(info["blend_w"], rep_info["blend_w"])
    log(f"frozen v3 re-run: total {R.loc['v3_region', 'total']:.6f} vs reported {rep.loc['v3_region', 'total']:.6f}; "
        f"same validation choices {same_choice}")
    # ---- ETAS-free: bandwidth re-chosen on validation, refit, test --------------------------------------------
    repf = pd.read_csv(f"{bk}/results_freebg_{name}.csv").set_index("model")
    repf_info = json.load(open(f"{bk}/info_freebg_{name}.json"))
    val, fits = {}, {}
    val_end = npp.VAL_START[name] + " 00:00:00"

    def try_bw(bw):
        f = freefit.fit_free(W, dat, val_end, bw)
        B = freefit.base_from(dat, f)
        val[bw] = freefit.window_ll(B, dat["T_val"], dat["T_test"])[0]
        fits[bw] = dict(theta=f["theta"], iterations=f["iterations"])
        del B, f
        gc.collect()
    for bw in run_free.BWS:
        try_bw(bw)
    best = max(val, key=val.get)
    if best in run_free.EXT:
        try_bw(run_free.EXT[best])
        best = max(val, key=val.get)
    Ff = freefit.fit_free(W, dat, cfg["timewindow_end"], best)
    Bf = freefit.base_from(dat, Ff)
    edges = np.load(f"{out_dir}/blocks_{name}.npz")["edges"]
    te = run_free.test_terms(Bf, dat, edges)
    o = repf.loc["ETAS_free"]
    rows.append(dict(dataset=name, model="ETAS_free", total_reported=o.total, total_rescored=te["total"],
                     abs_diff=abs(te["total"] - o.total), match_1e4=bool(abs(te["total"] - o.total) < TOL),
                     tll_reported=o.tll, sll_reported=o.sll, tll_rescored=te["tll"], sll_rescored=te["sll"]))
    log(f"ETAS-free re-run: bandwidth {best:g} km (reported {repf_info['chosen_bw_km']:g}); total {te['total']:.6f} vs "
        f"reported {o.total:.6f}; val LL by bandwidth " + ", ".join(f"{k:g}: {v:.4f}" for k, v in sorted(val.items())))
    out = pd.DataFrame(rows)
    out["chosen"] = [info["chosen_G"]] * 5 + [f"{best:g} km"]
    out["same_validation_choice"] = [same_choice] * 5 + [best == repf_info["chosen_bw_km"]]
    out.to_csv(f"{out_dir}/results_frozen_{name}.csv", index=False)
    log(f"wrote results_frozen_{name}.csv: all totals within 1e-4: {bool(out.match_1e4.all())}")
    # ---- keep what steps 4 and 5 need --------------------------------------------------------------------------
    gnames, snames = list(run_npp.GROUPS), list(run_npp.SIZES)
    g, s = info["chosen_G"].split("/")
    m_val = cap.models[gnames.index(g) * len(snames) + snames.index(s)]
    m_fin = cap.models[-1]
    Fte = cap.test
    te_mask = Fte.is_target.to_numpy()
    f_te = npp.f_of(m_fin, Fte) + m_fin.alpha_
    np.savez(f"{s5}/{name}_v3test.npz", t=Fte.t.to_numpy(), la=Fte.la.to_numpy(), lo=Fte.lo.to_numpy(), is_target=te_mask,
             L=Fte.L.to_numpy(), ev=Fte.ev.to_numpy(), f=f_te, blend_w=np.asarray(info["blend_w"], float),
             lam_pub=cap.sc["lam"], gR_pub=cap.sc["gR"], LL_pub_plane=cap.sc["LL"], lam_free=te["lam"], gR_free=te["gR"],
             LL_free_b=te["LL_b"], edges=edges)
    pickle.dump(dict(theta=Ff["theta"], m_ref=Ff["m_ref"], bg=Ff["bg"], bw_km=best, val=val), open(f"{s5}/{name}_free_fit.pkl", "wb"))
    del Bf, Ff, te
    gc.collect()
    # permutation importance of the validation-stage G (trained on the training window) on the validation rows
    g0, imp = perm_importance(m_val, cap.val)
    imp.insert(0, "dataset", name)
    imp["val_gain_unpermuted"] = g0
    imp.to_csv(f"{s5}/{name}_perm_importance.csv", index=False)
    log(f"permutation importance (val gain {g0:+.4f}): " + ", ".join(f"{r.feature} {r.drop:+.4f}" for r in imp.head(5).itertuples()))
    return out


if __name__ == "__main__":
    rescore(os.environ["QUAKE_WORKDIR"], sys.argv[1])
