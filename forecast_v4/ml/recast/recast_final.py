"""Final RECAST (one shared model trained on 2000-2019, recast_lib / train_final.py) as a forecast_v4 h2h model
object for any period. Nothing in this module scores anything; build_inputs refuses a test period unless
allow_test=True is passed.

The model object: rate(t, x) = R_z(t) x p_z(x | t), with R_z RECAST's intensity of M >= mc quakes in zone z
given the ComCat M >= mc quakes of the zone reported before t - delay (zone_m40, history from 1973-01-01, the
same quakes forecast_v3's final B uses as parents), and p_z(x | t) final B's spatial density at that moment
(B's rate at (t, x) over B's zone total; B from h2h.etas_final). Primary R_z ("RECAST"): E[lambda(t) | H(t - d)],
the blind window marginalised by RECAST's own dynamics (Monte Carlo); secondary ("RECAST0"): the hazard given no
quake after the last reported one. Expected counts per block: integrals of R_z (exact for RECAST0; exact plus a
quadrature/Monte Carlo blind-window term, with its variance, for RECAST). GRU states are computed in
prepare(T1, T2, ...) from quakes before T2 only.

Run in the RECAST environment (envId recast.0d15a4519f9a: torch, pytorch-lightning, etas, shapely), e.g.
    import sys; sys.path.insert(0, REPO_ROOT + "/forecast_v4/ml/recast"); import recast_final as rf
    R = rf.build(g, A)                     # or rf.build(g, A, zms=B.zms) to reuse final B's zone models
    res, inp = h2h.run_h2h([B, S, R], "test_1992_1999", 1 / 24, A, ZN, BETA, MC, allow_test=True)
or save RECAST's inputs and merge them where the other models are scored (h2h.merge_inputs, run_test.py
EXTRA_INPUTS; the merged file then needs only numpy/pandas):
    rf.save_period_inputs("test_1992_1999", 1 / 24, path, allow_test=True)
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import json
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in [HERE, REPO_ROOT + "/forecast_v4/h2h"]:
    if p not in sys.path:
        sys.path.insert(0, p)
import recast_lib as rl  # noqa: E402

W = os.environ["QUAKE_WORKDIR"]
FINAL_JSON = f"{rl.CACHE}/final.json"
T_ORIGIN = rl.td("1973-01-01")


def load_model(info_path=FINAL_JSON):
    """The final RecurrentTPP (weights and hyperparameters saved by train_final.py), in eval mode."""
    info = json.load(open(info_path))
    model = rl.eq.models.RecurrentTPP(**info["hparams"])
    model.load_state_dict(torch.load(info["state"], map_location="cpu"))
    return model.eval(), info


def final_zone_models(g, A, zones=None):
    """forecast_v3's final B zone models (2000-2019 fits, parents from 1973): h2h.etas_final."""
    import h2h
    zones = list(g["ZN"]) if zones is None else list(zones)
    S_set = json.load(open(f"{W}/.cache/forecast_v3/final/S_settings.json"))
    B, S, zms = h2h.etas_final(g, A, zones, S_set["s"], S_set["kappa"])
    return zms


def build(g, A, zms=None, name=None, blind="mc", info_path=FINAL_JSON, M_target=4000, M_int=32, seed=20231):
    """The h2h model object of the final RECAST for any period (the period is set by the harness's prepare).
    blind="mc" (primary, name "RECAST"): R_z(t) = E[lambda(t) | H(t - delay)], the blind window marginalised by
    RECAST's own dynamics (Monte Carlo; expected counts carry their Monte Carlo variance).
    blind="none" (name "RECAST0"): RECAST's hazard given the reported history and no quake since it."""
    model, info = load_model(info_path)
    if zms is None:
        zms = final_zone_models(g, A)
    ev = lambda z: rl.events_m40(A, g, z)
    if blind == "mc":
        return rl.RecastMCModel(name or "RECAST", model, zms, events=ev, mcs=g["ZMC"], t_origin=T_ORIGIN,
                                M_target=M_target, M_int=M_int, seed=seed)
    if blind == "none":
        return rl.RecastModel(name or "RECAST0", model, zms, events=ev, mcs=g["ZMC"], t_origin=T_ORIGIN)
    raise ValueError(blind)


def save_period_inputs(period, delay, path, allow_test=False, g=None, A=None, zms=None, blinds=("mc", "none")):
    """Build RECAST's h2h inputs (RECAST and RECAST0) for one period (a key of h2h.PERIODS or (T1, T2)) and delay,
    with the shared targets from zone_m40 (as run_test.py), and save them for h2h.merge_inputs. Returns them."""
    import h2h
    if g is None:
        g = {}
        exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
    if A is None:
        A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
    ZN = g["ZN"]
    BETA = np.array([g["BETA"][z] for z in ZN]); MC = np.array([g["ZMC"][z] for z in ZN])
    pname, (T1, T2) = (period, h2h.PERIODS[period]) if isinstance(period, str) else (f"{period[0]:g}_{period[1]:g}", period)
    if zms is None:
        zms = final_zone_models(g, A)
    models = [build(g, A, zms=zms, blind=b) for b in blinds]
    inp = h2h.build_inputs(models, T1, T2, delay, A, ZN, BETA, MC, period=pname, allow_test=allow_test)
    h2h.save_inputs(inp, path)
    return inp
