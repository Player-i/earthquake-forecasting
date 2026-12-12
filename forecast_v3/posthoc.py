"""Post-hoc checks, run after the frozen tests (not pre-registered; reported as such).

1. Monte Carlo error of the pre-registered estimate of S x G's expected count (controls drawn from B and
   weighted by lamS/lamB, which has heavy tails where S has rate that B lacks).
2. A self-normalized estimate: S's exact expected count per block times the lamS-weighted mean of
   exp(f + alpha) over the controls. exp(f + alpha) is bounded, so one control cannot dominate.
3. The constant part of the correction alone (B x exp(alpha)), to separate level from pattern.
"""
import numpy as np

import final_run as fr


def score_period_sn(g, ZMF, ZD_basic, maps, S, D, f, alpha, blend, T1, T2, delay, Mt=6.0):
    edges = fr.block_bounds(T1, T2)
    nb = edges.size - 1
    out = {k: np.zeros(nb) for k in ("final_sn", "SG_sn", "SG_mcvar", "const")}
    ws, wb, wm = blend
    for zi, (z, zm) in enumerate(ZMF.items()):
        Pt = np.exp(-zm.beta * (Mt - zm.mc))
        k = (zm.t >= T1) & (zm.t < T2) & (zm.m >= Mt - 0.05)
        qt, qla, qlo = zm.t[k], zm.la[k], zm.lo[k]
        bi = np.clip(np.searchsorted(edges, qt, side="right") - 1, 0, nb - 1)
        mu = zm.mu(qla, qlo)
        tm = zm.trig(qt, qla, qlo, delay)
        ts = zm.trig(qt, qla, qlo, delay, which="sub")
        lamB = mu + tm
        lamS = mu + S["kappa"] * (tm + S["s"] * ts)
        Dz = D[D.zone == zi]
        tz = Dz[Dz.is_target & (Dz.mag >= Mt - 0.05)]
        assert len(tz) == k.sum(), (z, len(tz), k.sum())
        lamSG = lamS * np.exp(f[tz.index.to_numpy()] + alpha)
        cbm = np.diff(zm.comp_bounds(edges, delay))
        cbs = np.diff(zm.comp_bounds(edges, delay, which="sub"))
        bg = zm.bg_day * np.diff(edges)
        EB = bg + cbm
        ES = bg + S["kappa"] * (cbm + S["s"] * cbs)
        cz = Dz[~Dz.is_target]
        ci = np.clip(np.searchsorted(edges, cz.t.to_numpy(), side="right") - 1, 0, nb - 1)
        r = cz.ratio.to_numpy()
        e = np.exp(f[cz.index.to_numpy()] + alpha)
        L = cz.Lam_over_n.to_numpy()
        num = np.bincount(ci, weights=r * e, minlength=nb)
        den = np.bincount(ci, weights=r, minlength=nb)
        ESG_sn = ES * np.where(den > 0, num / np.maximum(den, 1e-300), np.exp(alpha))
        out["SG_mcvar"] += Pt ** 2 * np.bincount(ci, weights=(L * r * e) ** 2, minlength=nb)
        smap, cref = maps[z]
        u = g["bg_density"](smap, qla, qlo)
        lam_m = cref * u
        E_m = cref * np.diff(edges)
        rate_b, Cb = ZD_basic[z]
        lam_b = rate_b(qt) * u
        E_b = Cb(edges)
        lamF = ws * lamSG + wb * lam_b + wm * lam_m
        EF = ws * ESG_sn + wb * E_b + wm * E_m
        out["final_sn"] += np.bincount(bi, weights=np.log(lamF / lamB), minlength=nb) - Pt * (EF - EB)
        out["SG_sn"] += np.bincount(bi, weights=np.log(lamSG / lamB), minlength=nb) - Pt * (ESG_sn - EB)
        out["const"] += np.bincount(bi, minlength=nb) * alpha - Pt * (np.exp(alpha) - 1.0) * EB
    return out
