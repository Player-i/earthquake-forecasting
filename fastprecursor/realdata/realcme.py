"""The critics' correction (Bradley & Hubbard 2023, github.com/kyleedwardbradley/precursordenoise)
on the same real data, null windows and planted signals as the paper's method and PMF.

Their script, per earthquake: average the East and North records of every station more than
200 km (great circle) from the epicenter, subtract that average from every station (near and
far), then run the paper's dot-product stack unchanged. An earthquake with fewer than 3 stations
beyond 200 km is moved out of the analysis by their script (31 of 90 here). Their post instead
describes excluding only one-station earthquakes (22) and using raw records for the rest; both
versions are run.

Null windows use the same rule per window, with the stations complete in that window.

Usage: python -I realcme.py build | analyze
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys
import time

import numpy as np

sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from realpipe import (WORK, L, ND, G_SCALE, MU_KM2, load_events, event_grid,  # noqa: E402
                      end_index)

R_EARTH = 6371.0087714
FAR_KM = 200.0


def epicentral_km(ev):
    lon, lat = ev["lonlat"][:, 0], ev["lonlat"][:, 1]
    p1, p2 = np.radians(ev["lat"]), np.radians(lat)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - ev["lon"]) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.minimum(a, 1.0)))


def cme_stacks(U, g, ends, far, min_far=3, chunk_elems=30_000_000):
    """The paper's stack after subtracting the far-station average.
    Also returns the response of the stack to a planted precursor (Qc, per unit of slip
    times the time shape) and to planted uniform network motion (Vc, per metre)."""
    n_st = U.shape[0]
    ends = np.asarray(ends, dtype=np.int64)
    n = len(ends)
    S = np.zeros((n, L)); Q = np.zeros(n); V = np.zeros((n, 2))
    Qc = np.zeros(n); Vc = np.zeros((n, 2))
    nfar = np.zeros(n, np.int64); applied = np.zeros(n, bool)
    step = max(1, chunk_elems // (n_st * L * 2))
    tt = np.arange(L)
    gg = (g ** 2).sum(1)
    for i in range(0, n, step):
        e = ends[i:i + step]
        W = U[:, (e[:, None] - L + tt[None, :]), :].astype(np.float64)   # (st, m, L, 2)
        ok = ~np.isnan(W).any(axis=(2, 3))
        fo = (ok & far[:, None]).astype(np.float64)
        nf = fo.sum(0)
        app = nf >= min_far
        cm = np.einsum("sm,smlc->mlc", fo, np.nan_to_num(W)) / np.maximum(nf, 1)[:, None, None]
        cm[~app] = 0.0
        W -= cm[None]
        ref = np.median(W[:, :, :ND, :], axis=2)
        W -= ref[:, :, None, :]
        sj2 = (W[:, :, :ND, :] ** 2).sum(axis=(2, 3))
        dot0 = np.einsum("smlc,sc->sml", np.nan_to_num(W), g)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(ok, 1.0 / sj2, 0.0)
        S[i:i + step] = np.einsum("sml,sm->ml", dot0, w)
        Qs = (w * gg[:, None]).sum(0)
        Vs = np.einsum("sm,sc->mc", w, g)
        gbar = np.einsum("sm,sc->mc", fo, g) / np.maximum(nf, 1)[:, None]
        gbar[~app] = 0.0
        Q[i:i + step] = Qs
        V[i:i + step] = Vs
        Qc[i:i + step] = Qs - (gbar * Vs).sum(1)
        Vc[i:i + step] = np.where(app[:, None], 0.0, Vs)
        nfar[i:i + step] = nf
        applied[i:i + step] = app
    return dict(S=S, Q=Q, V=V, Qc=Qc, Vc=Vc, nfar=nfar, applied=applied)


def ts_window(ev):
    """The paper's own extracted 48 h windows (the files the critics corrected)."""
    return np.stack([np.genfromtxt(f"{ev['dir']}/TS_{c}.dat")[:, 7:9] for c in ev["codes"]])


def stage_build():
    events = load_events()
    rep = []
    t_all = time.perf_counter()
    for k, ev in enumerate(events):
        paper = np.load(f"{WORK}/ev{k:02d}_paper.npz")
        U, t0 = event_grid(ev)
        end = end_index(ev["time"], t0)
        ts = ts_window(ev)
        miss = np.isnan(U[:, end - L:end]).any(axis=(1, 2))
        U[miss, end - L:end] = ts[miss]                     # as in the events stage
        far = epicentral_km(ev) > FAR_KM
        g = ev["g"]
        # unit check 1: with the correction off, the stacks equal the paper's
        chk = cme_stacks(U, g, np.r_[end, paper["cand"][:3]], far, min_far=10 ** 9)
        d1 = np.abs(chk["S"][0] - paper["S_real"]).max() / max(np.abs(paper["S_real"]).max(), 1e-300)
        d2 = 0.0 if len(paper["cand"]) == 0 else \
            np.abs(chk["S"][1:] - paper["S"][:3]).max() / max(np.abs(paper["S"][:3]).max(), 1e-300)
        real = cme_stacks(U, g, [end], far)
        cand = cme_stacks(U, g, paper["cand"], far) if len(paper["cand"]) else None
        # the critics' exact input: the paper's TS files, corrected per their script
        ts_res = cme_stacks(ts, g, [L], far)
        np.savez(f"{WORK}/ev{k:02d}_cme.npz",
                 n_st=len(ev["codes"]), n_far=int(far.sum()),
                 S_real=real["S"][0], Qc_real=real["Qc"][0], Vc_real=real["Vc"][0],
                 Q_real=real["Q"][0], applied_real=real["applied"][0], S_ts=ts_res["S"][0],
                 **({f: cand[f] for f in ("S", "Qc", "Vc", "Q", "applied", "nfar")} if cand else
                    {"S": np.zeros((0, L)), "Qc": np.zeros(0), "Vc": np.zeros((0, 2)), "Q": np.zeros(0),
                     "applied": np.zeros(0, bool), "nfar": np.zeros(0, np.int64)}))
        rep.append({"event": ev["name"], "stations": len(ev["codes"]), "far": int(far.sum()),
                    "check_real": float(d1), "check_cand": float(d2),
                    "retained": float(real["Qc"][0] / real["Q"][0]) if real["Q"][0] > 0 else None,
                    "applied_null_share": float(cand["applied"].mean()) if cand else None})
        print(f"{k:2d} {ev['name']:28s} st={len(ev['codes']):3d} far={far.sum():3d} "
              f"check={max(d1, d2):.1e} kept_signal={rep[-1]['retained']}", flush=True)
    json.dump(rep, open(f"{WORK}/cme_build_report.json", "w"), indent=1)
    print(f"done in {time.perf_counter() - t_all:.0f} s")


def stage_check_response(k=None):
    """Numerical check of the planted-signal responses on one earthquake."""
    events = load_events()
    if k is None:
        k = next(i for i, ev in enumerate(events) if ev["name"].startswith("20100404"))
    ev = events[k]
    paper = np.load(f"{WORK}/ev{k:02d}_paper.npz")
    U, t0 = event_grid(ev)
    far = epicentral_km(ev) > FAR_KM
    A = np.exp(-(L - 1 - np.arange(L)) / 15.6)
    s, kap, d = 1e5, 2e-3, np.array([0.6, 0.8])           # 1e5 m on 1 km^2 ~ 1 mm at the stations
    out = {}
    for label, add, resp in (("precursor", lambda W: W + s * ev["g"][:, None, :] * A[None, :, None],
                              lambda r: s * r["Qc"][0]),
                             ("network motion", lambda W: W + kap * d[None, None, :] * A[None, :, None],
                              lambda r: kap * (r["Vc"][0] @ d))):
        err = []
        for end in paper["cand"][:4]:
            W = U[:, end - L:end].astype(np.float64)
            base = cme_stacks(W, ev["g"], [L], far)
            got = cme_stacks(add(W), ev["g"], [L], far)["S"][0] - base["S"][0]
            want = resp(base) * A
            scale = np.abs(s * base["Q"][0] * A).max() if label == "precursor" else \
                np.abs(kap * (base["V"][0] @ d) * A).max()            # response without the correction
            err.append(np.abs(got - want).max() / scale)
        out[label] = float(max(err))
    print(ev["name"], "far stations used:", int(far.sum()), "error / uncorrected response:", out)


# ---------------------------------------------------------------- analysis
def stage_analyze():
    from realanalyze import load, draw, paper_stats, N_NULL, N_CAL, N_TRIAL, ALPHA
    rng = np.random.default_rng(7)
    P, PU, PN = load()
    C = [np.load(f"{WORK}/ev{k:02d}_cme.npz") for k in range(len(P))]
    n_ev = len(P)
    idx_null, idx_cal, idx_tr = draw(P, N_NULL, rng), draw(P, N_CAL, rng), draw(P, N_TRIAL, rng)
    A = np.exp(-(L - 1 - np.arange(L)) / 15.6)
    events = load_events()
    prev = json.load(open(f"{WORK}/real_results.json"))
    prev2 = json.load(open(f"{WORK}/real_results_2.json"))
    s_hat = prev2["implied_precursor"]["slip_m_on_1km2"]
    d_dir = [p["V_real"] / np.linalg.norm(p["V_real"]) if np.linalg.norm(p["V_real"]) > 0 else np.zeros(2)
             for p in P]
    mw = np.linspace(4.0, 7.0, 61)
    slip = 10 ** (1.5 * mw + 9.1) / MU_KM2
    kap_mm = np.geomspace(0.05, 20, 61)

    def at50(x, y):
        y = np.asarray(y)
        i = np.flatnonzero(y >= 0.5)
        if not len(i):
            return float("inf")
        i = i[0]
        if i == 0:
            return float(x[0])
        return float(x[i - 1] + (0.5 - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))

    variants = {
        "critics, as their code runs (>=3 far stations)": np.array([c["n_far"] >= 3 for c in C]),
        "critics, as their post describes (>=2 stations)": np.array([c["n_st"] >= 2 for c in C]),
    }
    res = {}
    for name, use in variants.items():
        ev_use = [e for e in range(n_ev) if use[e] and len(C[e]["S"])]

        def ssum(idx, f):
            return sum(C[e][f][idx[:, e]] for e in ev_use)

        def null_stats(idx, chunk=20_000):
            out = [paper_stats(ssum(idx[i:i + chunk], "S")) for i in range(0, len(idx), chunk)]
            return [np.concatenate([o[j] for o in out]) for j in range(3)]

        r0, s0, n0 = null_stats(idx_null)
        S_real = sum(C[e]["S_real"] for e in range(n_ev) if use[e])
        r_real, s_real, n_real = (x[0] for x in paper_stats(S_real))
        thr_r = np.quantile(r0[np.isfinite(r0)], 1 - ALPHA)
        thr_s = np.quantile(s0[np.isfinite(s0)], 1 - ALPHA)
        S_tr, Qc_tr = ssum(idx_tr, "S"), ssum(idx_tr, "Qc")
        Vd_tr = sum(C[e]["Vc"][idx_tr[:, e]] @ d_dir[e] for e in ev_use)

        def rates(resp):
            r, s, n = paper_stats(S_tr + resp[:, None] * A[None, :])
            return float(np.mean(r > thr_r)), float(np.mean(s > thr_s))

        det = {"r": [], "SNR": []}
        for s in slip:
            a, b = rates(s * Qc_tr)
            det["r"].append(a); det["SNR"].append(b)
        fa = {"r": [], "SNR": []}
        for k in kap_mm * 1e-3:
            a, b = rates(k * Vd_tr)
            fa["r"].append(a); fa["SNR"].append(b)
        # a precursor as large as the paper's stack implies, if it were real
        r_if, s_if, _ = paper_stats(S_tr + (s_hat * Qc_tr)[:, None] * A[None, :])
        Q_all = sum(P[e]["Q_real"] for e in range(n_ev))
        res[name] = {
            "events": int(use.sum()),
            "stations": int(sum(C[e]["n_st"] for e in range(n_ev) if use[e])),
            "real": {"r": float(r_real), "snr": float(s_real), "rising_points": int(n_real),
                     "paper_criterion_met": bool(r_real > 1.82 and n_real >= 23),
                     "last_2h_change_over_null_sd": float((S_real[-1] - S_real[-25]) /
                                                         np.std(np.diff(S_real[:-24], 24)))},
            "p_value_r": float((1 + (r0 >= r_real).sum()) / (1 + N_NULL)),
            "p_value_snr": float((1 + (s0 >= s_real).sum()) / (1 + N_NULL)),
            "mw_for_50pct_detection": {k: at50(mw, v) for k, v in det.items()},
            "false_alarm_at_mm": {f"{m:g}": {k: float(np.interp(m, kap_mm, v)) for k, v in fa.items()}
                                  for m in (1, 3, 5, 10)},
            "signal_kept_by_correction": float(sum(C[e]["Qc_real"] for e in range(n_ev) if use[e]) /
                                               sum(C[e]["Q_real"] for e in range(n_ev) if use[e])),
            "share_of_paper_weight_in_used_events": float(sum(P[e]["Q_real"] for e in range(n_ev)
                                                              if use[e]) / Q_all),
            "if_paper_precursor_real": {
                "P(detected at p<0.05, SNR)": float(np.mean(s_if > np.quantile(s0, 0.95))),
                "P(detected at p<0.001, SNR)": float(np.mean(s_if > thr_s)),
                "P(SNR <= observed)": float(np.mean(s_if <= s_real)),
            },
            "curves": {"mw": mw.tolist(), "detection": det, "amplitude_mm": kap_mm.tolist(),
                       "false_alarm": fa},
        }

    # PMF on one earthquake at a time (tau = 1.5 h, 3 sigma of that earthquake's own null),
    # for comparison with single-earthquake studies
    H = PU[0]["H"]; taus = PU[0]["taus"]
    j = int(np.argmin(np.abs(taus - 1.5)))
    h = (H @ A)[j]
    single = {}
    for e in range(n_ev):
        pm = PU[e]
        Dr = float(pm["D_real"])
        ok = pm["D"] > 0
        if Dr <= 0 or ok.sum() < 30:
            continue
        z = pm["Z"][ok, j] / np.sqrt(pm["D"][ok])
        s3 = 3 * z.std() * G_SCALE / (np.sqrt(Dr) * h)
        single[events[e]["name"]] = float((np.log10(s3 * MU_KM2) - 9.1) / 1.5)
    vals = np.array(list(single.values()))
    res["PMF single earthquake"] = {
        "earthquakes": len(single),
        "best": [min(single, key=single.get), min(vals)],
        "p10_median_p90": np.percentile(vals, [10, 50, 90]).tolist(),
        "tohoku": next(v for k, v in single.items() if k.startswith("20110311")),
    }
    json.dump(res, open(f"{WORK}/cme_results.json", "w"), indent=1)
    show = {k: ({kk: vv for kk, vv in v.items() if kk != "curves"} if isinstance(v, dict) else v)
            for k, v in res.items()}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    {"build": stage_build, "check": stage_check_response, "analyze": stage_analyze}[sys.argv[1]]()
