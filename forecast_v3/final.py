"""Forecast v3, step 8: the frozen final model on the test periods, against strong ETAS updated the same way.

Final model = blend( S x G , basic ETAS , map ) with
  S: strong ETAS (the study's 2000-2019 fits) plus the kept structural upgrades, global settings refitted on
     2000-2019 (instant likelihood of all M >= mc quakes, as in development);
  G: the learned correction for the delay in question, trained on 2000-2019 with S as offset;
  blend weights: from development (fitted 2010-2016, checked 2017-2019).
Parents: every downloaded quake from 1973 on (ComCat, depth <= 70 km, in the zone), M >= mc, and for the
sub-completeness upgrade M4.0 to mc.
"""
import json

import numpy as np

import variants as vr


def parents_from(A, z, mc, lo_mag=None):
    """Zone quakes from 1973 on with magnitude >= mc (or in [lo_mag, mc) when lo_mag is given)."""
    a = A[z]
    if lo_mag is None:
        k = a.magnitude >= mc - 0.05
    else:
        k = (a.magnitude >= lo_mag - 0.05) & (a.magnitude < mc - 0.05)
    a = a[k]
    return dict(t=a.t.to_numpy(), la=a.latitude.to_numpy(), lo=a.longitude.to_numpy(), m=a.magnitude.to_numpy(),
                id=a.id.to_numpy())


def full_model(g, z, A, with_sub=True):
    """Strong ETAS with the study's 2000-2019 fit and background, parents from 1973 on."""
    pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
    bm = g["background_model"](pj, g["FITS"])
    mc = pj["mc"]
    par = parents_from(A, z, mc)
    sub = parents_from(A, z, mc, lo_mag=4.0) if with_sub else None
    return vr.ZoneModel(g, z, pj["final_parameters"], bm["la"], bm["lo"], bm["w"], bm["bw_sq"], mc, g["BETA"][z],
                        sub=sub, parents=par)
