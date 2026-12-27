"""Forecast v4, head-to-head (h2h) scoring harness: every model against every other model on one shared
list of target quakes in the 57 subduction zones, with 13-week block-bootstrap intervals.

Conventions (as in forecast v3):
- A model gives, for one period [T1, T2) and one reporting delay,
  (a) ln of its rate density (per day per km^2) of quakes at or above the zone's completeness mc, at each
      target quake, using only quakes reported before (target time - delay);
  (b) its expected count of quakes at or above mc in each 13-week block of the period, zone by zone, exact
      or a Monte Carlo estimate together with its variance.
  Rates of M >= Mt follow by Gutenberg-Richter: Pt_z = exp(-BETA_z (Mt - ZMC_z)).
- Targets: one shared list per zone and period, quakes of magnitude >= 5.95 (M6+) in [T1, T2), from the
  catalog given to the driver; M7+ is the subset with magnitude >= 6.95.
- Score of model X against reference Y for targets of M >= Mt:
      sum over targets of ln(rate_X / rate_Y) - sum over zones of Pt_z (E_X,z - E_Y,z),
  gain per quake = exp(score / N).
- 95% intervals: the score is split by 13-week block (final_run.block_bounds) and blocks are resampled 2,000
  times with seed 1, exactly as final_run.block_ci. Where a model gives a Monte Carlo variance for its
  expected counts, every resample also gets Gaussian noise with that variance on the model's block counts
  (a stream of the model's own, seeded by its name, so the block draws are unchanged and adding other models
  changes nothing; independent between models), and the
  Monte Carlo standard error of the score is reported in nats per quake.
- Level-matched (secondary) score: each model's rate is multiplied by one constant per period,
  c_X = N / E_X(M >= Mt), so that its expected total equals the observed total. The score of X over Y is then
      sum over targets of ln(rate_X / rate_Y) - N ln(E_X / E_Y),
  with the constants refitted inside each resample. Calibration drops out; only where and when is left.
- Zones: in how many zones with at least one target X's whole-period score over Y is positive (a tie is
  |score| < 1e-9 nats), with a two-sided sign test over the zones that are not ties.

Guard: build_inputs and run_h2h refuse a period that overlaps a test period (1983-01-01 to 2000-01-01,
and 2020-01-03 on) unless allow_test=True is passed. Development: score on [7305, 10959) only.

Model objects (run_h2h / build_inputs):
    name                                      str
    log_rate(z, t, la, lo, delay)             ndarray: ln rate density at the zone's targets (t sorted;
                                              called only for zones with targets)
    expected(z, edges, delay)                 ndarray (len(edges) - 1,) of expected M >= mc counts per
                                              block, or a tuple (E, V) with V the Monte Carlo variance
    prepare(T1, T2, delay, zones, targets)    optional, called once per build before the calls above
Adapters here: ETASModel (strong ETAS B and S from variants.ZoneModel), FnModel (any two functions),
Blend (linear pool), ControlCorrected (a base model times exp(f + alpha), f known at targets and at control
points, as forecast v3's learned correction), and forecast v3's pieces for any period: etas_final (B, S with
parents from 1973), PastMap, BasicETAS, V3Correction (S x G), v3_models (B, S, SxG, final blend).
Inputs can be saved per model and merged (save_inputs, load_inputs, merge_inputs), so models built in
different cells are scored together. run_test.py is the one-call final test; validate_dev.py the checks.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import pickle
import zlib

import numpy as np
import pandas as pd

D0 = pd.Timestamp("1990-01-01")


def td(s):
    """Days since 1990-01-01."""
    return (pd.Timestamp(s) - D0) / pd.Timedelta(days=1)


DEV = (7305.0, 10959.0)                       # 2010-01-01 to 2020-01-03: development evaluation
TEST_WINDOWS = {"1983-1991": (td("1983-01-01"), td("1992-01-01")), "1992-1999": (td("1992-01-01"), td("2000-01-01")),
                "2020-2026": (td("2020-01-03"), np.inf)}
PERIODS = {"dev_2010_2019": DEV, "test_1983_1991": TEST_WINDOWS["1983-1991"],
           "test_1992_1999": TEST_WINDOWS["1992-1999"], "test_2020_2026": (td("2020-01-03"), td("2026-12-04"))}
B_BOOT, SEED, TIE = 2000, 1, 1e-9


# ---------------------------------------------------------------------------------------------- basics
def block_bounds(T1, T2, weeks_per_block=13):
    """Block edges as forecast_v3.final_run.block_bounds (13-week blocks; the last block ends at T2)."""
    n_weeks = int(round((T2 - T1) / 7.0))
    edges = T1 + 7.0 * np.arange(0, n_weeks + 1, weeks_per_block)
    if edges[-1] < T2 - 1e-9:
        edges = np.r_[edges, T2]
    else:
        edges[-1] = T2
    return edges


def blocks_of(t, edges):
    nb = edges.size - 1
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)


def guard_period(T1, T2, allow_test=False):
    """Refuse a period that overlaps a test period unless allow_test."""
    for k, (a, b) in TEST_WINDOWS.items():
        if T1 < b and T2 > a and not allow_test:
            raise PermissionError(f"period [{T1}, {T2}) overlaps the {k} test period; pass allow_test=True only for "
                                  "the final test")


def targets_from(catalogs, zones, T1, T2, Mt=6.0):
    """Shared target list: per zone (in the given order), quakes with magnitude >= Mt - 0.05 in [T1, T2),
    sorted by time. catalogs[z]: DataFrame with t, latitude, longitude, magnitude (and id)."""
    parts = []
    for zi, z in enumerate(zones):
        c = catalogs[z]
        s = c[(c.t >= T1) & (c.t < T2) & (c.magnitude >= Mt - 0.05)].sort_values("t", kind="stable")
        parts.append(pd.DataFrame(dict(zone=np.full(len(s), zi, int), zname=z,
                                       id=s["id"].to_numpy() if "id" in s else np.arange(len(s)).astype(str),
                                       t=s.t.to_numpy(float), la=s.latitude.to_numpy(float), lo=s.longitude.to_numpy(float),
                                       mag=s.magnitude.to_numpy(float))))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------- inputs
class H2HInputs:
    """Everything the harness needs for one period and delay: zones (with BETA and ZMC), block edges, the
    shared target table, and per model ln rates at the targets and per-zone block expected counts."""

    def __init__(self, period, T1, T2, delay, zones, beta, mc, edges, targets):
        self.period, self.T1, self.T2, self.delay = str(period), float(T1), float(T2), float(delay)
        self.zones = list(zones)
        self.beta = np.asarray(beta, float)
        self.mc = np.asarray(mc, float)
        self.edges = np.asarray(edges, float)
        self.targets = targets.reset_index(drop=True)
        self.models = {}
        assert self.beta.shape == self.mc.shape == (len(self.zones),)
        assert (self.targets.t >= self.T1).all() and (self.targets.t < self.T2).all()

    @property
    def nb(self):
        return self.edges.size - 1

    def add(self, name, logr, E, V=None):
        logr, E = np.asarray(logr, float), np.asarray(E, float)
        if name in self.models:
            raise ValueError(f"model {name} already present")
        if logr.shape != (len(self.targets),):
            raise ValueError(f"{name}: {logr.shape} log rates for {len(self.targets)} targets")
        if E.shape != (len(self.zones), self.nb):
            raise ValueError(f"{name}: expected counts of shape {E.shape}, need {(len(self.zones), self.nb)}")
        if not np.isfinite(logr).all():
            bad = self.targets[~np.isfinite(logr)]
            raise ValueError(f"{name}: non-finite log rate at {len(bad)} targets, e.g. {bad.head(3).to_dict('records')}")
        if V is not None:
            V = np.asarray(V, float)
            if V.shape != E.shape or not np.isfinite(V).all() or (V < 0).any():
                raise ValueError(f"{name}: variances must match the expected counts' shape and be >= 0")
            if not V.any():
                V = None
        # a Monte Carlo estimate (V given) may be negative in a zone-block (e.g. a control-variate estimate);
        # an exact count may not, and every model's period total must be positive
        if not np.isfinite(E).all() or (V is None and (E < 0).any()) or E.sum() <= 0:
            raise ValueError(f"{name}: expected counts must be finite, >= 0 unless a Monte Carlo variance is given, "
                             "and positive in total")
        self.models[name] = dict(logr=logr, E=E, V=V)


def save_inputs(inp, path):
    with open(path, "wb") as fh:
        pickle.dump(inp.__dict__, fh)


def load_inputs(path):
    obj = H2HInputs.__new__(H2HInputs)
    with open(path, "rb") as fh:
        obj.__dict__.update(pickle.load(fh))
    return obj


def merge_inputs(inps):
    """One H2HInputs with every model, after checking that period, delay, zones, blocks and targets agree."""
    inps = [load_inputs(i) if isinstance(i, str) else i for i in inps]
    base = inps[0]
    out = H2HInputs(base.period, base.T1, base.T2, base.delay, base.zones, base.beta, base.mc, base.edges, base.targets)
    for i in inps:
        same = (i.T1 == base.T1 and i.T2 == base.T2 and abs(i.delay - base.delay) < 1e-12 and i.zones == base.zones
                and np.array_equal(i.edges, base.edges) and np.allclose(i.beta, base.beta) and np.allclose(i.mc, base.mc)
                and len(i.targets) == len(base.targets)
                and np.array_equal(i.targets.zone.to_numpy(), base.targets.zone.to_numpy())
                and np.array_equal(i.targets.id.to_numpy(), base.targets.id.to_numpy())
                and np.allclose(i.targets.t.to_numpy(), base.targets.t.to_numpy(), rtol=0, atol=1e-8)
                and np.allclose(i.targets[["la", "lo"]], base.targets[["la", "lo"]], rtol=0, atol=1e-8)
                # Development inputs may store rounded magnitudes. Even then
                # each target must be on the same side of both score cutoffs.
                and all(np.array_equal(i.targets.mag >= mt - 0.05, base.targets.mag >= mt - 0.05)
                        for mt in (6.0, 7.0))
                and np.allclose(i.targets.mag, base.targets.mag, rtol=0,
                                atol=0.05 + 1e-12 if (base.T1, base.T2) == DEV else 0.0))
        if not same:
            raise ValueError(f"inputs for {list(i.models)} do not match period, delay, zones, blocks or targets")
        for k, m in i.models.items():
            out.add(k, m["logr"], m["E"], m["V"])
    return out


def merge_final_inputs(inps, period, delay):
    """Require the pre-registered lineup and requested window before publishing final scores."""
    out = merge_inputs(inps)
    if (out.T1, out.T2) != PERIODS[period] or abs(out.delay - delay) >= 1e-12:
        raise ValueError("saved inputs do not match the requested period or delay")
    required = {"B", "S", "ETAS-STAI", "Nandan", "BE", "ETAS-ensemble", "final", "v4"}
    if abs(delay - 1 / 24) < 1e-12:
        required.update({"RECAST", "FERN+"})
    missing = required.difference(out.models)
    if missing:
        raise ValueError(f"missing pre-registered models: {sorted(missing)}")
    return out


# ---------------------------------------------------------------------------------------------- scoring
def _model_parts(inp, nm, sel, blk, zi, Pt, idx, seed, Mt, mc_in_ci):
    m = inp.models[nm]
    nb, Z = inp.nb, len(inp.zones)
    lr = m["logr"][sel]
    C = Pt[:, None] * m["E"]
    Vb = np.zeros(nb) if m["V"] is None else ((Pt ** 2)[:, None] * m["V"]).sum(0)
    noise = np.zeros(idx.shape[0])
    if mc_in_ci and Vb.any():
        # the model's own noise stream (seeded by its name), so adding or removing other models changes nothing
        nrng = np.random.default_rng([seed, 4242, int(round(Mt * 10)), zlib.crc32(nm.encode())])
        eps = np.sqrt(Vb)[None, :] * nrng.standard_normal((idx.shape[0], nb))
        noise = np.take_along_axis(eps, idx, 1).sum(1)
    C_b = C.sum(0)
    return dict(L_b=np.bincount(blk, weights=lr, minlength=nb), L_z=np.bincount(zi, weights=lr, minlength=Z),
                C_b=C_b, C_z=C.sum(1), E=float(C_b.sum()), V=float(Vb.sum()), noise=noise)


def _zone_tally(s_z, has):
    s = s_z[has]
    won, lost = int((s > TIE).sum()), int((s < -TIE).sum())
    tied = int(s.size - won - lost)
    p = np.nan
    if won + lost:
        from scipy.stats import binomtest
        p = float(binomtest(won, won + lost, 0.5).pvalue)
    return won, lost, tied, p


def score_h2h(inp, mts=(6.0, 7.0), B=B_BOOT, seed=SEED, mc_in_ci=True, names=None):
    """Tidy table: one row per (Mt, score type raw|level, model, ref) for every ordered pair of models."""
    names = list(inp.models) if names is None else list(names)
    tg = inp.targets
    nb, Z = inp.nb, len(inp.zones)
    blk_all = blocks_of(tg.t.to_numpy(), inp.edges)
    zi_all = tg.zone.to_numpy().astype(int)
    mag = tg.mag.to_numpy()
    idx = np.random.default_rng(seed).integers(0, nb, (B, nb))          # the draws of final_run.block_ci
    rows = []
    for Mt in mts:
        sel = mag >= Mt - 0.05
        blk, zi = blk_all[sel], zi_all[sel]
        Pt = np.exp(-inp.beta * (Mt - inp.mc))
        n_b = np.bincount(blk, minlength=nb).astype(float)
        n_z = np.bincount(zi, minlength=Z).astype(float)
        N = float(n_b.sum())
        Nbs = n_b[idx].sum(1)
        ok = Nbs > 0
        has = n_z > 0
        P = {nm: _model_parts(inp, nm, sel, blk, zi, Pt, idx, seed, Mt, mc_in_ci) for nm in names}
        for X in names:
            for Y in names:
                if X == Y:
                    continue
                px, py = P[X], P[Y]
                common = dict(period=inp.period, T1=inp.T1, T2=inp.T2, delay_days=inp.delay, Mt=Mt, model=X, ref=Y,
                              n_targets=int(N), n_blocks=nb, zones_with_targets=int(has.sum()), E_model=px["E"],
                              E_ref=py["E"], mc_se_nats_per_quake=float(np.sqrt(px["V"] + py["V"]) / N) if N else np.nan)
                dL_b = px["L_b"] - py["L_b"]
                # raw score
                d_b = dL_b - (px["C_b"] - py["C_b"])
                S = float(d_b.sum())
                Sbs = d_b[idx].sum(1) - px["noise"] + py["noise"]
                g = float(np.exp(S / N)) if N else np.nan
                lo, hi = (np.percentile(np.exp(Sbs[ok] / Nbs[ok]), [2.5, 97.5]) if ok.any() else (np.nan, np.nan))
                s_z = (px["L_z"] - px["C_z"]) - (py["L_z"] - py["C_z"])
                w, l_, t_, p = _zone_tally(s_z, has)
                rows.append(dict(common, score="raw", gain=g, lo=float(lo), hi=float(hi), score_nats=S, zones_won=w,
                                 zones_lost=l_, zones_tied=t_, sign_p=p, n_boot=int(ok.sum()), level_c_model=np.nan,
                                 level_c_ref=np.nan))
                # level-matched score: one constant per model and period, refitted in each resample
                if N > 0:
                    LM = float(dL_b.sum() - N * np.log(px["E"] / py["E"]))
                    EXb = px["C_b"][idx].sum(1) + px["noise"]
                    EYb = py["C_b"][idx].sum(1) + py["noise"]
                    okl = ok & (EXb > 0) & (EYb > 0)      # a resampled Monte Carlo total can, rarely, be <= 0
                    LMbs = dL_b[idx].sum(1)[okl] - Nbs[okl] * np.log(EXb[okl] / EYb[okl])
                    lo, hi = np.percentile(np.exp(LMbs / Nbs[okl]), [2.5, 97.5])
                    cx, cy = N / px["E"], N / py["E"]
                    s_z = (px["L_z"] - py["L_z"]) + n_z * np.log(cx / cy) - (cx * px["C_z"] - cy * py["C_z"])
                    w, l_, t_, p = _zone_tally(s_z, has)
                    rows.append(dict(common, score="level", gain=float(np.exp(LM / N)), lo=float(lo), hi=float(hi),
                                     score_nats=LM, zones_won=w, zones_lost=l_, zones_tied=t_, sign_p=p,
                                     n_boot=int(okl.sum()), level_c_model=cx, level_c_ref=cy))
    return pd.DataFrame(rows)


def zone_scores(inp, ref, Mt=6.0, names=None):
    """Per zone: targets and the whole-period raw score (nats) of every model against ref."""
    names = [n for n in (list(inp.models) if names is None else names) if n != ref]
    sel = inp.targets.mag.to_numpy() >= Mt - 0.05
    zi = inp.targets.zone.to_numpy()[sel].astype(int)
    Z = len(inp.zones)
    Pt = np.exp(-inp.beta * (Mt - inp.mc))
    part = lambda nm: (np.bincount(zi, weights=inp.models[nm]["logr"][sel], minlength=Z)
                       - Pt * inp.models[nm]["E"].sum(1))
    r = part(ref)
    out = pd.DataFrame(dict(zone=inp.zones, n=np.bincount(zi, minlength=Z)))
    for nm in names:
        out[nm] = part(nm) - r
    return out


def print_table(res, order=None):
    """Compact view: per period, delay and Mt, each model's expected M >= Mt count, then every pair once
    (the later model in `order` over the earlier one), raw and level-matched."""
    for (per, dl, Mt), R in res.groupby(["period", "delay_days", "Mt"], sort=False):
        names = list(order) if order else list(dict.fromkeys(R.model))
        r0 = R.iloc[0]
        print(f"== {per} | delay {dl * 24:.4g} h | M{Mt:g}+ | {r0.n_targets} targets in {r0.zones_with_targets} zones, "
              f"{r0.n_blocks} blocks ==")
        cal = R[R.score == "raw"].drop_duplicates("model").set_index("model").E_model
        print("   expected count (observed / expected): " + ", ".join(
            f"{m} {cal[m]:.1f} ({r0.n_targets / cal[m]:.3f})" for m in names if m in cal.index))
        print(f"   {'model over reference':<30}{'raw gain (95% CI)':<27}{'zones won':<16}{'level-matched (95% CI)':<27}"
              f"{'zones won':<16}{'MC se':>7}")
        for i, Y in enumerate(names):
            for X in names[i + 1:]:
                a = R[(R.model == X) & (R.ref == Y) & (R.score == "raw")]
                b = R[(R.model == X) & (R.ref == Y) & (R.score == "level")]
                if a.empty:
                    continue
                a = a.iloc[0]
                s_raw = f"{a.gain:.4f} ({a.lo:.4f}-{a.hi:.4f})"
                z_raw = f"{a.zones_won}/{a.zones_with_targets} p={a.sign_p:.2g}"
                if b.empty:
                    s_lv, z_lv = "", ""
                else:
                    b = b.iloc[0]
                    s_lv = f"{b.gain:.4f} ({b.lo:.4f}-{b.hi:.4f})"
                    z_lv = f"{b.zones_won}/{b.zones_with_targets} p={b.sign_p:.2g}"
                print(f"   {X + ' over ' + Y:<30}{s_raw:<27}{z_raw:<16}{s_lv:<27}{z_lv:<16}{a.mc_se_nats_per_quake:>7.4f}")


# ---------------------------------------------------------------------------------------------- driver
def build_inputs(models, T1, T2, delay, catalogs, zones, beta, mc, period="", allow_test=False, weeks_per_block=13,
                 verbose=True):
    """Shared targets, blocks and every model's ln rates and block expected counts for one period and delay.
    catalogs[z]: the catalog the targets come from (columns t, latitude, longitude, magnitude, id).
    beta, mc: per zone, in the order of zones (BETA in natural-log units and ZMC)."""
    import time
    guard_period(T1, T2, allow_test)
    edges = block_bounds(T1, T2, weeks_per_block)
    tg = targets_from(catalogs, zones, T1, T2)
    inp = H2HInputs(period, T1, T2, delay, zones, beta, mc, edges, tg)
    zi = tg.zone.to_numpy()
    tt, la, lo = tg.t.to_numpy(), tg.la.to_numpy(), tg.lo.to_numpy()
    for m in models:
        t0 = time.time()
        if hasattr(m, "prepare"):
            m.prepare(T1, T2, delay, zones, tg)
        logr = np.empty(len(tg))
        E = np.zeros((len(zones), inp.nb))
        V = np.zeros_like(E)
        for k, z in enumerate(zones):
            s = np.nonzero(zi == k)[0]
            if s.size:
                logr[s] = m.log_rate(z, tt[s], la[s], lo[s], delay)
            out = m.expected(z, edges, delay)
            if isinstance(out, tuple):
                E[k], V[k] = out
            else:
                E[k] = out
        inp.add(m.name, logr, E, V)
        if verbose:
            print(f"[h2h] {m.name}: {len(tg)} targets, expected M>=mc total {E.sum():.1f}, "
                  f"{'MC variance given, ' if V.any() else ''}{time.time() - t0:.0f} s", flush=True)
    return inp


def run_h2h(models, period, delay, catalogs, zones, beta, mc, mts=(6.0, 7.0), out_csv=None, allow_test=False,
            extra_inputs=(), save_path=None, order=None, verbose=True):
    """The whole head-to-head in one call: build inputs for the model objects (period: a key of PERIODS or
    (T1, T2)), merge any saved inputs of other models (paths or H2HInputs), score every pair, print the
    compact table and write the tidy CSV. Returns (results, inputs)."""
    name, (T1, T2) = (period, PERIODS[period]) if isinstance(period, str) else (f"{period[0]:g}_{period[1]:g}", period)
    inp = build_inputs(models, T1, T2, delay, catalogs, zones, beta, mc, period=name, allow_test=allow_test,
                       verbose=verbose)
    if extra_inputs:
        inp = merge_inputs([inp, *extra_inputs])
    if save_path:
        save_inputs(inp, save_path)
    res = score_h2h(inp, mts)
    if verbose:
        print_table(res, order)
    if out_csv:
        res.to_csv(out_csv, index=False)
    return res, inp


# ---------------------------------------------------------------------------------------------- adapters
def _memo(zm):
    if not hasattr(zm, "_h2h_memo"):
        zm._h2h_memo = {}
    return zm._h2h_memo


def _trig(zm, t, la, lo, delay, which):
    key = ("trig", which, float(delay), t.tobytes(), la.tobytes(), lo.tobytes())
    c = _memo(zm)
    if key not in c:
        c[key] = zm.trig(t, la, lo, delay, which=which)
    return c[key]


def _comp(zm, edges, delay, which):
    key = ("comp", which, float(delay), np.asarray(edges, float).tobytes())
    c = _memo(zm)
    if key not in c:
        c[key] = np.diff(zm.comp_bounds(np.asarray(edges, float), delay, which=which))
    return c[key]


class ETASModel:
    """Strong ETAS from forecast_v3 variants.ZoneModel objects ({zone: ZoneModel}): B with s = 0, kappa = 1;
    S (smaller quakes as triggers) with rate mu + kappa (trig_main + s trig_sub). Exact expected counts."""

    def __init__(self, name, zms, s=0.0, kappa=1.0):
        self.name, self.zms, self.s, self.kappa = name, zms, float(s), float(kappa)

    def log_rate(self, z, t, la, lo, delay):
        zm = self.zms[z]
        tr = _trig(zm, t, la, lo, delay, "main")
        if self.s:
            tr = tr + self.s * _trig(zm, t, la, lo, delay, "sub")
        return np.log(zm.mu(la, lo) + self.kappa * tr)

    def expected(self, z, edges, delay):
        zm = self.zms[z]
        E = zm.bg_day * np.diff(edges) + self.kappa * _comp(zm, edges, delay, "main")
        if self.s:
            E = E + self.kappa * self.s * _comp(zm, edges, delay, "sub")
        return E


class FnModel:
    """Any model given as two functions (and an optional prepare)."""

    def __init__(self, name, log_rate, expected, prepare=None):
        self.name, self._lr, self._ex, self._pr = name, log_rate, expected, prepare

    def prepare(self, *a):
        if self._pr is not None:
            self._pr(*a)

    def log_rate(self, z, t, la, lo, delay):
        return self._lr(z, t, la, lo, delay)

    def expected(self, z, edges, delay):
        return self._ex(z, edges, delay)


class Blend:
    """Linear pool: rate = sum_k w_k rate_k; expected = sum_k w_k E_k; Monte Carlo variance sum_k w_k^2 V_k."""

    def __init__(self, name, parts, weights):
        self.name, self.parts, self.w = name, list(parts), np.asarray(weights, float)

    def prepare(self, *a):
        for p in self.parts:
            if hasattr(p, "prepare"):
                p.prepare(*a)

    def log_rate(self, z, t, la, lo, delay):
        L = np.array([np.log(w) + p.log_rate(z, t, la, lo, delay) for p, w in zip(self.parts, self.w) if w > 0])
        mx = L.max(0)
        return mx + np.log(np.exp(L - mx).sum(0))

    def expected(self, z, edges, delay):
        E = np.zeros(len(edges) - 1)
        V = np.zeros_like(E)
        for p, w in zip(self.parts, self.w):
            if w <= 0:
                continue
            out = p.expected(z, edges, delay)
            e, v = out if isinstance(out, tuple) else (out, 0.0)
            E += w * e
            V += w * w * v
        return (E, V) if V.any() else E


class _ByPeriod:
    """Base for adapters whose state depends on the period and delay (built once in prepare)."""
    _key = None

    def prepare(self, T1, T2, delay, zones, targets):
        key = (float(T1), float(T2), float(delay), tuple(zones))
        if key != self._key:
            self._build(T1, T2, delay, list(zones), targets)
            self._key = key


class ControlCorrected:
    """base x exp(f + alpha), with f known at the targets and at control points, as forecast v3's learned
    correction. rows: a learned.rows_for_zone table (zone index into `zones`, t, is_target, Lam_over_n =
    expected reference count per control, ratio = base / reference rate at the control); f aligned with rows.
    Expected count per block (M >= mc):
      'cv'    E_base (exact) + sum over controls of L r (e^{f+alpha} - 1)   (v3 development: S x G over B)
      'plain' sum over controls of L r e^{f+alpha}                          (v3 final_run.score_period)
    with Monte Carlo variance the sum over controls of the squared terms."""

    def __init__(self, name, base, rows, f, alpha, zones, method="cv"):
        if method not in ("cv", "plain"):
            raise ValueError(method)
        self.name, self.base, self.alpha, self.method = name, base, float(alpha), method
        D = pd.DataFrame(dict(zone=rows.zone.to_numpy(), t=rows.t.to_numpy(float), is_target=rows.is_target.to_numpy(bool),
                              L=rows.Lam_over_n.to_numpy(float), r=rows.ratio.to_numpy(float), f=np.asarray(f, float)))
        self.tz, self.cz = {}, {}
        for zi, z in enumerate(zones):
            d = D[D.zone == zi]
            tgt = d[d.is_target].sort_values("t")
            self.tz[z] = (tgt.t.to_numpy(), tgt.f.to_numpy())
            c = d[~d.is_target]
            self.cz[z] = (c.t.to_numpy(), c.L.to_numpy() * c.r.to_numpy(), np.exp(c.f.to_numpy() + self.alpha))

    def prepare(self, *a):
        if hasattr(self.base, "prepare"):
            self.base.prepare(*a)

    def log_rate(self, z, t, la, lo, delay):
        tt, ff = self.tz[z]
        j = np.clip(np.searchsorted(tt, t), 0, max(tt.size - 1, 0))
        if tt.size == 0 or not np.allclose(tt[j], t, rtol=0, atol=1e-7):
            raise ValueError(f"{self.name}: targets of {z} missing from the correction's rows")
        return self.base.log_rate(z, t, la, lo, delay) + ff[j] + self.alpha

    def expected(self, z, edges, delay):
        ct, Lr, e = self.cz[z]
        nb = len(edges) - 1
        k = (ct >= edges[0]) & (ct < edges[-1])
        bi = blocks_of(ct[k], np.asarray(edges, float))
        term = Lr[k] * (e[k] - 1.0) if self.method == "cv" else Lr[k] * e[k]
        mcE = np.bincount(bi, weights=term, minlength=nb)
        V = np.bincount(bi, weights=term ** 2, minlength=nb)
        if self.method == "cv":
            out = self.base.expected(z, edges, delay)
            Eb = out[0] if isinstance(out, tuple) else out
            return Eb + mcE, V
        return mcE, V


# ---------------------------------------------------------------------------------------------- forecast v3
V3_DELAYS = {0.0: "instant", round(10 / 1440, 12): "10min", round(1 / 24, 12): "1h", 1.0: "1d"}


def v3_paths():
    import sys
    for p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast", REPO_ROOT + "/slowslip",
              REPO_ROOT + "/aicat"]:
        if p not in sys.path:
            sys.path.insert(0, p)


def etas_final(g, A, zones, s, kappa):
    """B and S for a test: the study's 2000-2019 strong-ETAS fits, every ComCat quake from 1973 at or above mc as
    a parent and M4.0 to mc as the smaller-quake triggers (forecast_v3 final.full_model)."""
    v3_paths()
    import final as fn
    zms = {z: fn.full_model(g, z, A) for z in zones}
    return ETASModel("B", zms), ETASModel("S", zms, s=s, kappa=kappa), zms


class PastMap(_ByPeriod):
    """The v3 map for a test period: 30 km Gaussian smoothing of the zone's M >= mc quakes from t0 (1973) to the
    period start, with the zone rate of that span (as run_final's 1992-1999 map)."""

    def __init__(self, name, g, zms, t0=None, bw=30.0):
        self.name, self.g, self.zms, self.t0, self.bw = name, g, zms, td("1973-01-01") if t0 is None else t0, bw

    def _build(self, T1, T2, delay, zones, targets):
        self.maps = {}
        for z in zones:
            zm = self.zms[z]
            k = (zm.t >= self.t0) & (zm.t < T1)
            la, lo = zm.la[k], zm.lo[k]
            norm = np.sum(self.g["fin_gauss"](la, lo, self.bw, zm.poly)) if k.any() else 0.0
            self.maps[z] = (dict(kind="free", la=la, lo=lo, w=np.full(la.size, 1.0 / max(norm, 1e-9)), bw_sq=self.bw ** 2),
                            k.sum() / (T1 - self.t0))

    def density(self, z, la, lo):
        return self.g["bg_density"](self.maps[z][0], la, lo)

    def log_rate(self, z, t, la, lo, delay):
        return np.log(self.maps[z][1] * self.density(z, la, lo))

    def expected(self, z, edges, delay):
        return self.maps[z][1] * np.diff(edges)


class BasicETAS:
    """Basic ETAS (time only; the study's 2000-2019 'full' parameters; parents = the ETAS parents) spread over the
    zone by a PastMap, as forecast v3 run_final.basic_fns."""

    def __init__(self, name, g, zms, pastmap):
        self.name, self.g, self.zms, self.map = name, g, zms, pastmap
        self.b = g["basic"]["full"]

    def prepare(self, *a):
        self.map.prepare(*a)

    def _par(self, z):
        b = self.b
        zm = self.zms[z]
        w = np.exp(float(b["alpha"]) * (zm.m - (self.g["ZMC"][z] - 0.05)))
        return float(b["mu"][self.g["ZN"].index(z)]), float(b["K"]), float(b["c"]), float(b["p"]), w, zm.t

    def log_rate(self, z, t, la, lo, delay):
        mu, K, c, p, w, tj = self._par(z)
        out = np.full(len(t), mu)
        for i, q in enumerate(t):
            s_ = tj < q - delay
            out[i] += K * np.sum(w[s_] * (q - tj[s_] + c) ** (-p))
        return np.log(out * self.map.density(z, la, lo))

    def expected(self, z, edges, delay):
        mu, K, c, p, w, tj = self._par(z)
        F = lambda x: (c ** (1 - p) - (x + c) ** (1 - p)) / (p - 1)
        out = np.zeros(len(edges) - 1)
        for i in range(len(edges) - 1):
            a_, b_ = edges[i], edges[i + 1]
            s_ = tj < b_ - delay
            out[i] = mu * (b_ - a_) + K * np.sum(w[s_] * (F(b_ - tj[s_]) - F(np.maximum(a_ - tj[s_], delay))))
        return out


class V3Correction(_ByPeriod):
    """Forecast v3's S x G for any period: control rows built in prepare (learned.rows_for_zone; controls about r
    per expected quake drawn from B, weighted by S / B), f from the frozen G of the delay, expected count by
    ControlCorrected ('cv' by default; v3's pre-registered scorer used 'plain')."""

    def __init__(self, name, g, A, zms, S, G_path, r=4.8, seed=13000, method="cv", slab=None, ga=None):
        self.name, self.g, self.A, self.zms, self.S, self.G_path = name, g, A, zms, S, G_path
        self.r, self.seed, self.method, self.slab, self.ga = r, seed, method, slab, ga

    def _build(self, T1, T2, delay, zones, targets):
        import time
        v3_paths()
        import ceiling as cg, final_run as fr, learned as lr
        W_ = __import__("os").environ["QUAKE_WORKDIR"]
        if self.slab is None:
            self.slab = cg.Slab(f"{W_}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
        if self.ga is None:
            self.ga = cg.GlobalActivity([fr.zone_cats(self.A, z)[0] for z in self.g["ZN"]])
        t0 = time.time()
        parts = []
        for zi, z in enumerate(zones):
            c45, c40 = fr.zone_cats(self.A, z)
            parts.append(lr.rows_for_zone(self.g, zi, self.zms[z], fr.stacked(self.zms[z], self.S.s, self.S.kappa, delay), c45,
                                          c40, T1, T2, delay, self.r, np.random.default_rng(self.seed + zi), self.slab, self.ga))
        self.rows = pd.concat(parts, ignore_index=True)
        with open(self.G_path, "rb") as fh:
            Gd = pickle.load(fh)
        self.f = lr.f_of(Gd["model"], Gd["K"], self.rows)
        self.cc = ControlCorrected(self.name, self.S, self.rows, self.f, Gd["alpha"], zones, self.method)
        print(f"[h2h] {self.name}: {len(self.rows)} rows for [{T1:g}, {T2:g}) at delay {delay:.4g} d, "
              f"{time.time() - t0:.0f} s", flush=True)

    def log_rate(self, z, t, la, lo, delay):
        return self.cc.log_rate(z, t, la, lo, delay)

    def expected(self, z, edges, delay):
        return self.cc.expected(z, edges, delay)


def v3_models(g, A, zones, delay, method="cv", seed=13000):
    """{B, S, SxG, final}: forecast v3's strong ETAS, S, S x G and the frozen final blend (chosen_v3.json), for
    any period, built from the 2000-2019 fits with parents from 1973. The final blend's map and basic ETAS use
    quakes from 1973 to the period start."""
    import json
    import os
    V3 = f"{os.environ['QUAKE_WORKDIR']}/.cache/forecast_v3"
    S_set = json.load(open(f"{V3}/final/S_settings.json"))
    chosen = json.load(open(f"{V3}/chosen_v3.json"))
    dname = V3_DELAYS[round(float(delay), 12)]
    B, S, zms = etas_final(g, A, zones, S_set["s"], S_set["kappa"])
    SG = V3Correction("SxG", g, A, zms, S, f"{V3}/final/G_{dname}.pkl", seed=seed, method=method)
    pm = PastMap("map", g, zms)
    bas = BasicETAS("basic", g, zms, pm)
    bl = chosen["upgrades"]["blend"]
    w = bl["weights"] if bl["keep"] else [1.0, 0.0, 0.0]
    return dict(B=B, S=S, SxG=SG, final=Blend("final", [SG, bas, pm], w))
