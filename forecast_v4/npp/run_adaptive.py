"""Pre-publication step 4: ETAS-adaptive (adaptive.py) per catalog. New file; frozen modules imported unchanged.

k (2, 5, 10, 20) and the floor (0.05, 0.2 km) chosen by the validation log-likelihood of the train-only fit (region
convention); one extension step where the best is at an end of the grid (k 1 or 40; floor 0.02 or 0.5 km, the other
setting kept). Refit on train + validation; scored once on the test window (run_free.test_terms: region convention,
30-day blocks). Compared with the benchmark's published ETAS, ETAS-free (step 3 re-score) and the frozen v3.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import gc
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/forecast_v4/npp")
import npp  # noqa: E402
import freefit  # noqa: E402
import run_free  # noqa: E402
import adaptive as ad  # noqa: E402

K_EXT = {2: 1, 20: 40}
F_EXT = {0.05: 0.02, 0.2: 0.5}


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def main(W, name):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    s5 = f"{out_dir}/step5"
    required = (f"{out_dir}/results_{name}.csv", f"{out_dir}/blocks_{name}.npz",
                f"{out_dir}/results_frozen_{name}.csv", f"{s5}/{name}_v3test.npz")
    missing = [p for p in required if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"Missing {missing}. Run run_npp.py, run_free.py and "
                                f"rescore_frozen.py for {name} first and wait for each to finish.")
    dat = npp.load(W, name)
    cfg = dat["cfg"]
    T_va, T_te = dat["T_val"], dat["T_test"]
    val_end = npp.VAL_START[name] + " 00:00:00"
    val, meta = {}, {}

    def try_kf(k, fl):
        if (k, fl) in val:
            return
        f = ad.fit_adaptive(W, dat, val_end, k, fl)
        B = ad.AdaptiveBase(dat, f)
        ll, n, Lam = freefit.window_ll(B, T_va, T_te)
        val[(k, fl)] = ll
        meta[(k, fl)] = dict(iterations=f["iterations"], fit_s=f["fit_s"], bw_median=f["bw_median"], nnz=f["nnz"], n_nan=f["n_nan"])
        log(f"  k {k:2d} floor {fl:4.2f} km: fit {f['fit_s']:.0f}s, {f['iterations']} it, median width {f['bw_median']:.2f} km; "
            f"val LL {ll:.4f} (expected {Lam:.0f} vs {n})")
        del B, f
        gc.collect()
    for k in ad.KGRID:
        for fl in ad.FGRID:
            try_kf(k, fl)
    kb, fb = max(val, key=val.get)
    if kb in K_EXT:
        try_kf(K_EXT[kb], fb)
    if fb in F_EXT:
        try_kf(kb, F_EXT[fb])
    kb, fb = max(val, key=val.get)
    log(f"{name}: chosen k {kb}, floor {fb} km")
    Fa = ad.fit_adaptive(W, dat, cfg["timewindow_end"], kb, fb)
    Ba = ad.AdaptiveBase(dat, Fa)
    blk = np.load(f"{out_dir}/blocks_{name}.npz")
    edges, n_b = blk["edges"], blk["n_b"]
    te = run_free.test_terms(Ba, dat, edges)
    v = np.load(f"{s5}/{name}_v3test.npz")
    LL_F_b = v["LL_free_b"]
    gains = {}
    for key, d in (("adaptive_vs_theirs", te["LL_b"] - blk["LL_P_b"]), ("adaptive_vs_theirs_region", te["LL_b"] - blk["LL_E_b"]),
                   ("adaptive_vs_free", te["LL_b"] - LL_F_b), ("v3frozen_vs_adaptive", blk["LL_V_b"] - te["LL_b"])):
        g, ci = npp.block_boot(d, n_b)
        gains[key] = [g] + ci
    R0 = pd.read_csv(f"{out_dir}/results_{name}.csv").set_index("model")
    Rf = pd.read_csv(f"{out_dir}/results_frozen_{name}.csv").set_index("model")
    rows = [dict(model="ETAS_theirs_published", **{c: R0.loc["ETAS_published", c] for c in ("tll", "sll", "total")}),
            dict(model="ETAS_free", tll=Rf.loc["ETAS_free", "tll_rescored"], sll=Rf.loc["ETAS_free", "sll_rescored"],
                 total=Rf.loc["ETAS_free", "total_rescored"]),
            dict(model="ETAS_adaptive", tll=te["tll"], sll=te["sll"], total=te["total"]),
            dict(model="v3_frozen", **{c: R0.loc["v3_region", c] for c in ("tll", "sll", "total")})]
    R = pd.DataFrame(rows)
    R.insert(0, "dataset", name)
    R["n_test"] = int(n_b.sum())
    R.to_csv(f"{out_dir}/results_adaptive_{name}.csv", index=False)
    info = dict(dataset=name, chosen_k=kb, chosen_floor_km=fb, val_ll={f"k{k}_f{fl}": v_ for (k, fl), v_ in val.items()},
                fits={f"k{k}_f{fl}": m for (k, fl), m in meta.items()}, gains=gains,
                trainval_fit=dict(theta=Fa["theta"], iterations=Fa["iterations"], n_nan=Fa["n_nan"], bw_median=Fa["bw_median"],
                                  n_hat=Fa["n_hat"], m_ref=Fa["m_ref"]))
    json.dump(info, open(f"{out_dir}/info_adaptive_{name}.json", "w"), indent=1, default=float)
    np.savez(f"{s5}/{name}_adaptive_test.npz", lam=te["lam"], gR=te["gR"], LL_b=te["LL_b"])
    pickle.dump(dict(theta=Fa["theta"], m_ref=Fa["m_ref"], comps=Fa["comps"], k=kb, floor=fb), open(f"{s5}/{name}_adaptive_fit.pkl", "wb"))
    log(f"test: ETAS-adaptive {te['total']:.4f} (tll {te['tll']:.4f}, sll {te['sll']:.4f}); " +
        ", ".join(f"{k} {v_[0]:+.4f} [{v_[1]:+.4f}, {v_[2]:+.4f}]" for k, v_ in gains.items()))
    write_summary(W)
    return R, info


def write_summary(W):
    out_dir = f"{W}/.cache/forecast_v4/npp_bench"
    out = []
    for name in npp.DATASETS:
        fr, fi = f"{out_dir}/results_adaptive_{name}.csv", f"{out_dir}/info_adaptive_{name}.json"
        if not (os.path.exists(fr) and os.path.exists(fi)):
            continue
        R = pd.read_csv(fr).set_index("model")
        info = json.load(open(fi))
        row = dict(dataset=name, n_test=int(R.n_test.iloc[0]), chosen_k=info["chosen_k"], chosen_floor_km=info["chosen_floor_km"])
        for key, tag in (("ETAS_theirs_published", "theirs"), ("ETAS_free", "free"), ("ETAS_adaptive", "adaptive"), ("v3_frozen", "v3frozen")):
            for c in ("tll", "sll", "total"):
                row[f"{tag}_{c}"] = R.loc[key, c]
        for k, v_ in info["gains"].items():
            row[f"gain_{k}"], row[f"gain_{k}_lo"], row[f"gain_{k}_hi"] = v_
        out.append(row)
    S = pd.DataFrame(out)
    S.to_csv(f"{out_dir}/summary_adaptive.csv", index=False)
    return S


if __name__ == "__main__":
    main(os.environ["QUAKE_WORKDIR"], sys.argv[1])
