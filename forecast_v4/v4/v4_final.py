"""Forecast v4: the frozen contender v4 as a head-to-head (h2h) model object for any period and reporting delay.

Frozen settings: .cache/forecast_v4/v4/final/v4_frozen.json (written before any test-period score), with their
development evidence in .cache/forecast_v4/v4/v4_frozen_settings.md. Nothing in this module scores anything;
h2h.build_inputs refuses a test period unless allow_test=True is passed.

v4 (per zone; rate densities of quakes at or above the zone's completeness mc, per day per km^2):
    core = BE x G_delay:   rate(t, x) = BE(t, x) * exp(f_delay(t, x) + alpha_delay)
    v4   = w1 core + w2 basic ETAS + w3 map     if the development blend was kept, else core (weights frozen)
  BE       forecast_v4/be's best ETAS (Nandan-style global ETAS with BE's per-delay scale factors), refitted on
           2000-2019 (be_model.build_be(g, z, A, "2000_2019"); parents: every zone_m40 ComCat quake from 1973).
  G_delay  forecast_v4/corr's learned correction (frozen: tiny boosted trees, corr's baseline feature set, M5+
           training targets, no stacking features), trained once per delay on 2000-2019 rows (train_final):
           targets = zone_m40 quakes at or above completeness, controls drawn from BE's own intensity at that delay
           (r = 4.8 per expected quake, seed 7000 + zone index), BE as offset; features that are constant at the
           delay are dropped (corr.fit; 10 one-day-window features at the 1-day delay). Stacking features
           ln(rate_X / rate_B) of the final ETAS challengers are supported by the code but not frozen in.
  Blend    frozen weights (0.7631, 0.1673, 0.0696) on (core, basic ETAS, map), fitted on 2010-2016 and kept after
           the 2017-2019 check (see v4_frozen_settings.md).
  basic ETAS, map   h2h.BasicETAS and h2h.PastMap (forecast_v3's final blend parts: the study's 2000-2019 basic
           ETAS, and 30 km smoothing of the zone's quakes from 1973 to the period start).
  Expected counts per block: BE's exact count plus a control-variate Monte Carlo term over controls drawn from
  BE's own intensity in the period (r per expected quake, seed fixed), with its variance (the harness puts it into
  the intervals). ln rates at targets: features computed at the targets themselves (only quakes reported at least
  `delay` before each target enter).

Use (project environment; OMP_NUM_THREADS=1 recommended):
    import sys; sys.path.insert(0, REPO_ROOT + "/forecast_v4/v4"); import v4_final as vf
    V4 = vf.build(1 / 24)                        # harness object named "v4"; prepare() sets the period
    res, inp = h2h.run_h2h([..., V4], "test_1983_1991", 1 / 24, A, ZN, BETA, MC, allow_test=True)
or, with run_test.py, set EXTRA_MODELS = [vf.build(DELAY)] before exec, or save its inputs for h2h.merge_inputs /
run_test.py's EXTRA_INPUTS:
    vf.save_period_inputs("test_1983_1991", 1 / 24, path, allow_test=True)
Final G files: .cache/forecast_v4/v4/final/G_{1h,instant,10min,1d}.pkl (train_final, run once on 2000-2019).
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import v4lib as v4  # noqa: E402
import corr as cr  # noqa: E402
import h2h  # noqa: E402

FINAL = f"{v4.OUT}/final"
FROZEN = f"{FINAL}/v4_frozen.json"
R_SCORE, SEED_SCORE = 9.6, 31000        # controls per expected quake and seed of the scoring object's expected counts
R_TRAIN, SEED_TRAIN = 4.8, 7000         # training rows (as forecast_v3's final G)
_C = {}


def frozen():
    return json.load(open(FROZEN))


def common():
    """Shared data (v4lib.load_common), loaded once per process."""
    if "C" not in _C:
        _C["C"] = v4.load_common()
    return _C["C"]


def delay_name(delay):
    for k, v in v4.DELAYS.items():
        if abs(float(delay) - v) < 1e-12:
            return k
    raise ValueError(f"no frozen G for delay {delay} days (frozen: {v4.DELAYS})")


def base_models(C, delay, family="be", window="2000_2019"):
    """{zone: BEModel} and {zone: BEBase} of the base family for one delay."""
    M = v4.be_models(C["g"], C["A"], family, window)
    return M, {z: v4.BEBase(M[z], delay, C["g"]["BETA"][z]) for z in C["ZN"]}


def stack_models(C, delay, names):
    """{name: {zone: object with rate(qt, qla, qlo, delay)}} for the stacking features: B always (the reference);
    B and S = forecast_v3's final strong ETAS (2000-2019 fits, parents from 1973, S with its 2000-2019 (s, kappa));
    STAI, ND, BE = forecast_v4/be's 2000-2019 fits."""
    import final as fn
    g, A, ZN = C["g"], C["A"], C["ZN"]
    zms = {z: fn.full_model(g, z, A) for z in ZN}
    S_set = json.load(open(f"{v4.V3}/final/S_settings.json"))
    out = {"B": {z: cr.ETASBase(zms[z], 1.0, 0.0, g, "B") for z in ZN}}
    if "S" in names:
        out["S"] = {z: cr.ETASBase(zms[z], S_set["kappa"], S_set["s"], g, "S") for z in ZN}
    for fam, nm in (("stai", "STAI"), ("nandan", "ND"), ("be", "BE")):
        if nm in names:
            M = v4.be_models(g, A, fam, "2000_2019")
            out[nm] = {z: v4.BEBase(M[z], delay, g["BETA"][z]) for z in ZN}
    return out


def _stack_cols(F, lr, names):
    for nm in names:
        F[f"stk_{nm}"] = lr[nm] - lr["B"]
    return F


# ----------------------------------------------------------------------------------------------- training (once)
def train_final(dname, log=print):
    """Train G for one delay on 2000-2019 rows with the frozen settings; writes final/G_{dname}.pkl and
    final/G_{dname}_info.json. Uses only 2000-01-01 to 2020-01-01."""
    F = frozen()
    delay = v4.DELAYS[dname]
    C = common()
    g, A, ZN = C["g"], C["A"], C["ZN"]
    t0 = time.time()
    M, bases = base_models(C, delay, F["base"])
    TG = {z: v4.targets_A(A, z, g["ZMC"][z]) for z in ZN}
    D, CT = cr.build_rows(bases, TG, v4.ALL1, v4.ALL2, delay, R_TRAIN, SEED_TRAIN, C["CATS"], C["SLAB"], C["GA"], groups=(),
                          zones=ZN)
    log(f"[{dname}] rows {len(D)} ({int(D.is_target.sum())} M5+ targets), {time.time() - t0:.0f} s")
    stack = list(F["G"].get("stack", []))
    if stack:
        LR = v4.log_rates_at(D, stack_models(C, delay, stack), ZN, delay)
        D = v4.add_stack(D, LR, stack)
        log(f"[{dname}] stacking features {stack}, {time.time() - t0:.0f} s")
    cols = v4.g_cols(D) + [f"stk_{s}" for s in stack]
    m = cr.fit(D, F["G"]["params"], cols, mt_train=F["G"]["mt_train"], seed=0)
    a = cr.alpha_for(cr.f_of(m, D), D)
    dropped = [c for c in cols if c not in m.cols_]
    G = dict(model=m, alpha=a, zones=list(ZN), groups=(), drop=None, delay=delay, params=F["G"]["params"],
             mt_train=F["G"]["mt_train"], stack=stack, base=F["base"], window=(v4.ALL1, v4.ALL2), r=R_TRAIN, seed=SEED_TRAIN)
    os.makedirs(FINAL, exist_ok=True)
    pickle.dump(G, open(f"{FINAL}/G_{dname}.pkl", "wb"))
    info = dict(delay=dname, delay_days=delay, alpha=a, rows=len(D), targets_M5=int(D.is_target.sum()),
                targets_train=int((D.is_target & (D.mag >= F["G"]["mt_train"] - 0.05)).sum()),
                controls=int((~D.is_target).sum()), n_features=len(m.cols_), dropped_constant=dropped, seconds=round(time.time() - t0))
    json.dump(info, open(f"{FINAL}/G_{dname}_info.json", "w"), indent=1)
    log(f"[{dname}] {info}")
    return G, info


# ----------------------------------------------------------------------------------------------- the model object
class V4Core(h2h._ByPeriod):
    """BE x G for one delay (see the module docstring)."""

    def __init__(self, name, delay, G, C, bases, stack=None, r=R_SCORE, seed=SEED_SCORE):
        self.name, self.delay, self.G, self.C, self.bases = name, float(delay), G, C, bases
        self.stack, self.r, self.seed = stack, float(r), int(seed)
        self.ZN = list(C["ZN"])
        if abs(self.delay - G["delay"]) > 1e-12:
            raise ValueError("G was trained for another delay")

    def _check(self, delay):
        if abs(float(delay) - self.delay) > 1e-12:
            raise ValueError(f"{self.name} is built for delay {self.delay} days, asked for {delay}")

    def factor_parts(self, z, qt, qla, qlo, delay):
        """(f + alpha, base rate) at points of zone z."""
        qt, qla, qlo = (np.atleast_1d(np.asarray(x, float)) for x in (qt, qla, qlo))
        zi = self.G["zones"].index(z)
        F, mu, lam = cr.features_at(self.bases[z], zi, qt, qla, qlo, delay, *self.C["CATS"][z], self.C["SLAB"], self.C["GA"],
                                    groups=())
        if self.G.get("stack"):
            lr = {nm: np.log(M[z].rate(qt, qla, qlo, delay)) for nm, M in self.stack.items()}
            F = _stack_cols(F, lr, self.G["stack"])
        return cr.f_of(self.G["model"], F) + self.G["alpha"], lam

    def _build(self, T1, T2, delay, zones, targets):
        self._check(delay)
        t0 = time.time()
        self.ctl = {}
        for z in zones:
            Cc = cr.sample_controls(self.bases[z], T1, T2, delay, self.r, np.random.default_rng(self.seed + self.ZN.index(z)))
            e = np.zeros(0)
            if Cc["t"].size:
                fa, _ = self.factor_parts(z, Cc["t"], Cc["la"], Cc["lo"], delay)
                e = np.exp(fa)
            self.ctl[z] = (Cc["t"], Cc["L"], e)
        print(f"[v4] {self.name}: controls for [{T1:g}, {T2:g}) at delay {delay:.4g} d: "
              f"{sum(v[0].size for v in self.ctl.values())}, {time.time() - t0:.0f} s", flush=True)

    def log_rate(self, z, t, la, lo, delay):
        self._check(delay)
        fa, lam = self.factor_parts(z, t, la, lo, delay)
        return np.log(lam) + fa

    def expected(self, z, edges, delay):
        self._check(delay)
        edges = np.asarray(edges, float)
        Eb = np.diff(self.bases[z].comp_bounds(edges, delay))
        ct, L, e = self.ctl[z]
        k = (ct >= edges[0]) & (ct < edges[-1])
        bi = h2h.blocks_of(ct[k], edges)
        term = L * (e[k] - 1.0)
        nb = edges.size - 1
        return Eb + np.bincount(bi, weights=term, minlength=nb), np.bincount(bi, weights=term ** 2, minlength=nb)


def build(delay, name="v4", r=R_SCORE, seed=SEED_SCORE):
    """v4's harness object for one reporting delay (days: 1/24, 0, 10/1440 or 1); the period comes from the
    harness's prepare(T1, T2, delay, zones, targets)."""
    F = frozen()
    C = common()
    dname = delay_name(delay)
    G = pickle.load(open(f"{FINAL}/G_{dname}.pkl", "rb"))
    M, bases = base_models(C, delay, F["base"])
    stack = stack_models(C, delay, G["stack"]) if G.get("stack") else None
    keep = bool(F["blend"]["keep"])
    core = V4Core(f"{name}_core" if keep else name, delay, G, C, bases, stack, r, seed)
    if not keep:
        return core
    zms = h2h.etas_final(C["g"], C["A"], C["ZN"], 0.0, 1.0)[2]
    pm = h2h.PastMap("map", C["g"], zms)
    bas = h2h.BasicETAS("basic", C["g"], zms, pm)
    return h2h.Blend(name, [core, bas, pm], F["blend"]["weights"])


def save_period_inputs(period, delay, path, allow_test=False, name="v4"):
    """Build v4's h2h inputs for one period (a key of h2h.PERIODS or (T1, T2)) and delay, with the shared targets
    from zone_m40 (as run_test.py), and save them for h2h.merge_inputs. Returns them."""
    C = common()
    pname, (T1, T2) = (period, h2h.PERIODS[period]) if isinstance(period, str) else (f"{period[0]:g}_{period[1]:g}", period)
    V4 = build(delay, name)
    inp = h2h.build_inputs([V4], T1, T2, delay, C["A"], C["ZN"], C["BETA"], C["MC"], period=pname, allow_test=allow_test)
    h2h.save_inputs(inp, path)
    return inp
