"""Null test of the frozen v3 recipe on EarthquakeNPP (audit).

For one catalog and replicate:
1. simulate a catalog from the benchmark's fitted ETAS as the benchmark scores it (published parameters, kernel
   reference magnitude mc, uniform background mu over the region), over [auxiliary_start, testwindow_end) and the
   benchmark's region; magnitudes: Gutenberg-Richter with the benchmark's beta above mc - delta_m / 2, rounded half up
   to delta_m, capped at the real catalog's largest magnitude; only quakes inside the region are kept (and trigger),
   as in the benchmark's model;
2. refit ETAS on the simulated train + validation with the ETH settings (etasfast, uniform background, the benchmark's
   theta_0, mc, delta_m, windows, coppersmith multiplier);
3. run the frozen recipe end to end (run_npp.main: G candidates on train, choices on validation, refit on
   train + validation, test scored once), its outputs under runs/<catalog>_rep<r>/;
4. score the true model on the same simulated test window (region convention) as an oracle;
5. append one row to <workdir>/.cache/audit/null/null_test.csv. Run replicates sequentially.

Run-time replacements in the checked-out modules (no file is edited): npp.load returns the simulated catalog,
run_npp.neural_scores returns a placeholder (no published neural scores for simulated data), run_npp.N_SUB is set
to n_sub (it only sets how many test quakes enter the tll/sll split; totals and gains do not use it).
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

# Use the checked-out code. Record the revision separately when publishing results.
FROZEN = os.path.abspath(os.path.join(REPO_ROOT, "forecast_v4", "npp"))
EF_PKG = os.path.abspath(os.path.join(REPO_ROOT, "etasfast"))
sys.dont_write_bytecode = True
for _p in (EF_PKG, FROZEN):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import etasfast as ef  # noqa: E402  imported first, so npp.Base's own etasfast import reuses this copy
import npp  # noqa: E402  checked-out copy
import run_npp  # noqa: E402  checked-out copy (reuses the npp module above)

assert os.path.abspath(ef.__file__).startswith(EF_PKG), ef.__file__
assert os.path.dirname(os.path.abspath(npp.__file__)) == FROZEN, npp.__file__
assert os.path.dirname(os.path.abspath(run_npp.__file__)) == FROZEN, run_npp.__file__
REAL_LOAD = npp.load
SIZE_BOUNDS = (0.33, 2.0)       # accepted simulated size relative to the real catalog; otherwise redraw


def _gr(n, rng, mc, dm, beta, m_cap):
    lo = mc - dm / 2
    u = rng.random(n)
    mcont = lo - np.log1p(-u * (1.0 - np.exp(-beta * (m_cap - lo)))) / beta
    k = np.floor((mcont - lo) / dm + 1e-9)
    return np.round(mc + k * dm, 6)


def simulate(dat, seed, m_cap):
    """One catalog from the benchmark's ETAS (as scored); returns (t, la, lo, m) time-sorted and the generation count."""
    Bt = npp.Base(dat)
    rng = np.random.default_rng(seed)
    mc, dm, beta, poly, T_end = dat["mc"], float(dat["cfg"]["delta_m"]), dat["beta"], dat["poly_xy"], dat["T_end"]
    nbg = int(rng.poisson(Bt.mu * dat["area"] * T_end))
    la, lo = Bt.uniform_in_region(nbg, rng)
    gens = [(rng.uniform(0.0, T_end, nbg), la, lo, _gr(nbg, rng, mc, dm, beta, m_cap))]
    P, n_tot, cap_hit = gens[0], nbg, False
    while P[0].size:
        pt, pla, plo, pm = P
        D = Bt.d * np.exp(Bt.gamma * (pm - mc))
        AS = Bt.k0 * np.exp(Bt.a * (pm - mc)) * np.pi / (Bt.rho * D ** Bt.rho)
        nk = rng.poisson(AS * Bt.I(T_end - pt))
        par = np.repeat(np.arange(pt.size), nk)
        s = Bt.I_inv(rng.random(par.size) * Bt.I(T_end - pt[par]))
        ct = pt[par] + s
        r = np.sqrt(D[par] * ((1.0 - rng.random(par.size)) ** (-1.0 / Bt.rho) - 1.0))
        th = rng.random(par.size) * 2 * np.pi
        cla = pla[par] + r * np.cos(th) / npp.KM_DEG
        clo = plo[par] + r * np.sin(th) / (npp.KM_DEG * np.cos(np.radians(pla[par])))
        ok = (ct < T_end) & np.isfinite(cla) & (np.abs(cla) < 89)
        ok[ok] = npp.pip(poly, cla[ok], clo[ok])
        P = (ct[ok], cla[ok], clo[ok], _gr(int(ok.sum()), rng, mc, dm, beta, m_cap))
        gens.append(P)
        n_tot += P[0].size
        if n_tot > SIZE_BOUNDS[1] * 1.05 * dat["t"].size:
            cap_hit = True                 # too large: stop early, the draw is rejected
            break
    t = np.concatenate([g[0] for g in gens])
    o = np.argsort(t, kind="stable")
    cat = tuple(np.concatenate([g[k] for g in gens])[o] for k in range(4))
    del Bt
    return cat, len(gens) - 1, cap_hit


def refit_etas(dat, t, la, lo, m):
    """ETAS (uniform background) refitted on the simulated train + validation with the ETH settings (etasfast)."""
    cfg = dat["cfg"]
    cat = pd.DataFrame(dict(time=dat["aux"] + pd.to_timedelta(t, unit="D"), latitude=la, longitude=lo, magnitude=m))
    z = ef.Zone(cat, dat["poly_xy"], mc=cfg["mc"], delta_m=cfg["delta_m"], auxiliary_start=cfg["auxiliary_start"],
                timewindow_start=cfg["timewindow_start"], timewindow_end=cfg["timewindow_end"],
                coppersmith_multiplier=cfg["coppersmith_multiplier"], earth_radius=6378.1)
    res = ef.fit(z, cfg["theta_0"], free_background=False)
    theta = {k: float(v) for k, v in res["theta"].items() if v is not None and k != "log10_iota"}
    info = dict(iterations=int(res["iterations"]), n_pairs=int(z.n_pairs), n_t=int(z.n_t), beta=float(res["beta"]),
                invert_s=float(res["invert_s"]), n_hat=float(res["n_hat"]))
    del z, res, cat
    gc.collect()
    return theta, info


def _neural_placeholder(W, name):
    return pd.DataFrame(dict(tll=[np.nan], sll=[np.nan], total=[-1e9], sd=[np.nan], n=[0]),
                        index=pd.Index(["placeholder"], name="model"))


def run_one(name, rep, seed, W, n_sub=250, max_redraws=6):
    t0 = time.time()
    if name not in npp.DATASETS:
        raise ValueError(f"Unknown dataset {name}")
    NULL = os.path.join(W, ".cache", "audit", "null")
    CSV = os.path.join(NULL, "null_test.csv")
    dat = REAL_LOAD(W, name)
    dm = float(dat["cfg"]["delta_m"])
    m_cap = float(dat["m"].max()) + dm / 2
    N_real = dat["t"].size
    redraws, sizes = 0, []
    while True:
        (t, la, lo, m), ngen, cap_hit = simulate(dat, seed + 100000 * redraws, m_cap)
        sizes.append(int(t.size))
        ok = (not cap_hit) and SIZE_BOUNDS[0] <= t.size / N_real <= SIZE_BOUNDS[1]
        if ok or redraws >= max_redraws:
            break
        print(f"  draw {redraws}: {t.size} events ({t.size / N_real:.2f}x real{', stopped early' if cap_hit else ''}): redraw",
              flush=True)
        redraws += 1
    if not ok:
        raise RuntimeError(f"{name}: no simulated catalog within {SIZE_BOUNDS} x real after {redraws + 1} draws: {sizes}")
    win = [int(((t >= a) & (t < b)).sum()) for a, b in ((0, dat["T_train"]), (dat["T_train"], dat["T_val"]),
                                                         (dat["T_val"], dat["T_test"]), (dat["T_test"], dat["T_end"]))]
    print(f"[{time.time() - t0:6.1f}s] {name} rep {rep} seed {seed}: simulated {t.size} events ({t.size / N_real:.2f}x real, "
          f"{ngen} generations, {redraws} redraws), aux/train/val/test {win}, max M {m.max():.1f}", flush=True)
    theta, fit_info = refit_etas(dat, t, la, lo, m)
    print(f"[{time.time() - t0:6.1f}s] refit ETAS: {fit_info['iterations']} it, {fit_info['n_pairs'] / 1e6:.1f} M pairs, "
          f"{fit_info['invert_s']:.0f} s; " + ", ".join(f"{k} {theta[k]:+.3f} (true {dat['par']['final_parameters'][k]:+.3f})"
                                                       for k in theta), flush=True)
    sim = dict(dat)
    sim.update(t=t, la=la, lo=lo, m=m, time=None, beta=fit_info["beta"])
    sim["par"] = dict(dat["par"], final_parameters=theta, beta=fit_info["beta"])
    nan3 = dict(nll=np.nan, tll=np.nan, sll=np.nan)
    sim["scores"] = {"ETAS": dict(nan3), "Poisson": dict(nan3)}
    sim["test_idx"] = np.nonzero((t >= dat["T_test"]) & (t < dat["T_end"]))[0]
    Wrun = f"{NULL}/runs/{name}_rep{rep}"
    os.makedirs(f"{Wrun}/.cache/forecast_v4/npp_bench", exist_ok=False)
    np.savez(f"{Wrun}/simulated_catalog.npz", t=t, la=la, lo=lo, m=m)
    json.dump(dict(seed=seed, redraws=redraws, draw_sizes=sizes, m_cap=m_cap, theta_refit=theta,
                   theta_true=dat["par"]["final_parameters"], fit=fit_info, windows=win),
              open(f"{Wrun}/sim_info.json", "w"), indent=1, default=float)
    old = (npp.load, run_npp.neural_scores, run_npp.N_SUB)
    npp.load = lambda W_, name_: sim
    run_npp.neural_scores = _neural_placeholder
    run_npp.N_SUB = n_sub
    try:
        R, info = run_npp.main(Wrun, name)
    finally:
        npp.load, run_npp.neural_scores, run_npp.N_SUB = old
    gc.collect()
    # oracle: the true model on the simulated test window (region convention, same blocks)
    Btrue = npp.Base(dict(sim, par=dat["par"]))
    idx = sim["test_idx"]
    ev = Btrue.event_terms(int(idx[0]), t.size)
    edges = np.load(f"{Wrun}/.cache/forecast_v4/npp_bench/blocks_{name}.npz")["edges"]
    LL_true = float((np.log(ev["lam"]).sum() - Btrue.expected_region(edges).sum()) / idx.size)
    del Btrue, ev
    Rr = R.set_index("model")
    E, V, G = (float(Rr.loc[k, "total"]) for k in ("ETAS_region", "v3_region", "baseG_region"))
    g, lo_, hi_ = info["gain_v3_vs_ETASregion"]
    w1 = float(info["blend_w"][0])
    row = dict(catalog=name, replicate=rep, n_test=int(info["n_test"]), gain_per_quake=float(g),
               mc_se=float(w1 * info["mc_se_G"]), ci_lo=float(lo_), ci_hi=float(hi_), gain_baseG=float(G - E),
               mc_se_baseG=float(info["mc_se_G"]),
               v3_minus_truth=float(V - LL_true), truth_minus_refitETAS=float(LL_true - E), chosen_G=info["chosen_G"],
               val_gain_chosen=float(max(c["val_gain"] for c in info["val_candidates"])),
               blend_w=" ".join(f"{x:.4f}" for x in info["blend_w"]), map_kept=bool(info["use_map"]),
               n_sim=int(t.size), n_real=int(N_real), redraws=int(redraws), seed=int(seed), m_cap=m_cap,
               minutes=round((time.time() - t0) / 60, 2))
    df = pd.DataFrame([row])
    if os.path.exists(CSV):
        df = pd.concat([pd.read_csv(CSV), df], ignore_index=True)
    df.to_csv(CSV, index=False)
    print(f"[{time.time() - t0:6.1f}s] {name} rep {rep}: NULL GAIN v3 - refit ETAS {g:+.4f} per quake "
          f"[{lo_:+.4f}, {hi_:+.4f}], MC se {row['mc_se']:.4f}; base x G {G - E:+.4f}; truth - refit ETAS "
          f"{LL_true - E:+.4f}; v3 - truth {V - LL_true:+.4f}; chosen {info['chosen_G']}, val gain {row['val_gain_chosen']:+.4f}",
          flush=True)
    return row
