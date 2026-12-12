"""v4 development, step 1b (run as a cell after dev_rows.py for "be" and "nandan"): for each base (S, Nandan-style,
BE; all fitted on 2000-2009), train G on the base's 2000-2009 rows (corr's tiny trees, baseline feature set, M5+
targets, base as offset, controls from the base's own intensity), score base x G on 2010-2019 at the 1-hour
delay (M6+, 13-week blocks, 2,000 resamples, seed 1) against B, against the base and against BE, and compare the
three base x G models pairwise (paired block bootstrap of the ratio of gains).
S's rows are corr's development rows (forecast_v4/corr/dev_build.py: .cache/forecast_v4/corr/dev_train.pkl,
dev_eval.pkl). Optional: SUFFIX (row-file tag, e.g. "_s2" for another control seed), BASES_RUN (subset).
Writes .cache/forecast_v4/v4/dev_G_{base}{SUFFIX}.pkl (G as corr's dict), dev_terms_{base}{SUFFIX}.pkl,
dev_exact_terms.pkl (exact base-against-base terms) and appends to dev_base_results.csv."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time, itertools
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/v4")
import v4lib as v4
import corr as cr

SUFFIX = globals().get("SUFFIX", "")
BASES_RUN = globals().get("BASES_RUN", ["S", "nandan", "be"])
CORR = f"{v4.W}/.cache/forecast_v4/corr"
t0 = time.time()
EDG = cr.block_bounds(v4.EV1, v4.EV2)
with threadpool_limits(1):
    C = v4.load_common()
    g, A, ZN = C["g"], C["A"], C["ZN"]
    TG = {z: v4.targets_A(A, z, g["ZMC"][z]) for z in ZN}
    # exact base-against-base terms on 2010-2019 (cached: they do not depend on controls)
    ex_path = f"{v4.OUT}/dev_exact_terms.pkl"
    if os.path.exists(ex_path):
        EX = pickle.load(open(ex_path, "rb"))
    else:
        Sb, Bb, SS = v4.dev_S_B(g, A)
        BAS = {"B": Bb, "S": Sb}
        for fam in ("nandan", "be", "stai"):
            M = v4.be_models(g, A, fam, "2000_2009")
            BAS[fam] = {z: v4.BEBase(M[z], v4.DL, g["BETA"][z]) for z in ZN}
        EX = {}
        for X, Y in itertools.permutations(BAS, 2):
            if Y not in ("B", "be", "S"):
                continue
            d, n = np.zeros(EDG.size - 1), np.zeros(EDG.size - 1)
            for z in ZN:
                dz, nz = cr.exact_terms(BAS[X][z], BAS[Y][z], TG[z], EDG, v4.DL)
                d += dz; n += nz
            EX[(X, Y)] = (d, n)
        # per-zone exact terms against B and BE (for leaving zones out)
        EXZ = {}
        for X in BAS:
            for Y in ("B", "be"):
                if X == Y:
                    continue
                EXZ[(X, Y)] = {z: cr.exact_terms(BAS[X][z], BAS[Y][z], TG[z], EDG, v4.DL) for z in ZN}
        EX["per_zone"] = EXZ
        pickle.dump(EX, open(ex_path, "wb"))
    print(f"exact terms {time.time()-t0:.0f} s", flush=True)
    for (X, Y), (d, n) in [(k, v) for k, v in EX.items() if k != "per_zone"]:
        if Y == "B":
            r = cr.summarize(f"{X}/B", d, n)
            print(f"  {X} over B: {r['gain']:.4f} ({r['lo']:.4f} to {r['hi']:.4f}), n={r['n']}")

    res, TERMS = [], {}
    for base in BASES_RUN:
        t1 = time.time()
        if base == "S":
            DTR = pd.read_pickle(f"{CORR}/dev_train{SUFFIX}.pkl")
            DEV = pd.read_pickle(f"{CORR}/dev_eval{SUFFIX}.pkl")
        else:
            DTR = pd.read_pickle(f"{v4.OUT}/dev_{base}{SUFFIX}_train.pkl")
            DEV = pd.read_pickle(f"{v4.OUT}/dev_{base}{SUFFIX}_eval.pkl")
        cols = cr.feature_cols(DTR)
        m = cr.fit(DTR, cr.TINY, cols, mt_train=5.0, seed=0)
        a = cr.alpha_for(cr.f_of(m, DTR), DTR)
        f = cr.f_of(m, DEV)
        dG, nG, vG = cr.correction_terms(f, a, DEV, EDG)
        G = dict(model=m, alpha=a, zones=list(ZN), groups=(), drop=None, delay=v4.DL, params=cr.TINY, mt_train=5.0)
        pickle.dump(G, open(f"{v4.OUT}/dev_G_{base}{SUFFIX}.pkl", "wb"))
        key = "S" if base == "S" else base
        dB, nB = EX[(key, "B")]
        assert np.allclose(nB, nG), (base, nB.sum(), nG.sum())
        dBE = EX[(key, "be")][0] if key != "be" else np.zeros_like(dG)
        TERMS[base] = dict(dG=dG, nG=nG, vG=vG, f=f, alpha=a, dXG_B=dB + dG, dXG_BE=dBE + dG, cols=m.cols_)
        pickle.dump(TERMS[base], open(f"{v4.OUT}/dev_terms_{base}{SUFFIX}.pkl", "wb"))
        rG = cr.summarize("G", dG, nG, vG); rB = cr.summarize("XG/B", dB + dG, nG); rBE = cr.summarize("XG/BE", dBE + dG, nG)
        rX = cr.summarize("X/B", dB, nB)
        # bounded control terms: largest share of one control in its block's expected M6+ count of base x G
        c = (~DEV.is_target).to_numpy()
        e = (cr.Pt_of(DEV, 6.0) * DEV.L.to_numpy())[c] * np.exp(f[c] + a)
        bi = np.clip(np.searchsorted(EDG, DEV.t.to_numpy()[c], side="right") - 1, 0, EDG.size - 2)
        share = e / np.bincount(bi, weights=e, minlength=EDG.size - 1)[bi]
        row = dict(base=base + SUFFIX, n6=int(nG.sum()), n_features=len(m.cols_), alpha=a, train_rows=len(DTR), eval_rows=len(DEV),
                   base_over_B=rX["gain"], base_lo=rX["lo"], base_hi=rX["hi"],
                   G_over_base=rG["gain"], G_lo=rG["lo"], G_hi=rG["hi"], XG_over_B=rB["gain"], XG_lo=rB["lo"], XG_hi=rB["hi"],
                   XG_over_BE=rBE["gain"], XGBE_lo=rBE["lo"], XGBE_hi=rBE["hi"], mc_se_nats_per_quake=rG["mc_se_per_quake"],
                   max_ctl_share_of_block=float(share.max()), seconds=round(time.time() - t1, 1))
        res.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

# pairwise: base1 x G over base2 x G (paired, same blocks)
pairs = []
for b1, b2 in itertools.permutations(TERMS, 2):
    d = TERMS[b1]["dXG_B"] - TERMS[b2]["dXG_B"]
    gq, ci = cr.block_ci(d, TERMS[b1]["nG"])
    pairs.append(dict(model=f"{b1}xG", ref=f"{b2}xG", gain=gq, lo=ci[0], hi=ci[1]))
    print(f"  {b1} x G over {b2} x G: {gq:.4f} ({ci[0]:.4f} to {ci[1]:.4f})")
R = pd.DataFrame(res)
path = f"{v4.OUT}/dev_base_results.csv"
if os.path.exists(path):
    R = pd.concat([pd.read_csv(path), R], ignore_index=True).drop_duplicates("base", keep="last")
R.to_csv(path, index=False)
P = pd.DataFrame(pairs)
P.to_csv(f"{v4.OUT}/dev_base_pairs{SUFFIX}.csv", index=False)
print(f"done {time.time()-t0:.0f} s")
