"""Score FERN and FERN+ against strong ETAS B (2000-2009 fit) and S on 2010-2019 (M6+, 1-hour delay) with the h2h
harness. Run in a fresh kernel of the PROJECT environment (pandas 3, scipy) after setting FERN_INPUTS (paths of
saved FERN inputs) and TAG in the cell. Writes {CACHE}/dev_scores_{TAG}.csv and dev_zone_scores_{TAG}.csv."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
if REPO_ROOT + "/forecast_v4/h2h" not in sys.path:
    sys.path.insert(0, REPO_ROOT + "/forecast_v4/h2h")
import h2h
W = os.environ["QUAKE_WORKDIR"]
CACHE = f"{W}/.cache/forecast_v4/ml/fern"
for k, v in dict(FERN_INPUTS=[], TAG="dev").items():
    globals().setdefault(k, v)
base = h2h.load_inputs(f"{W}/.cache/forecast_v4/h2h/dev_inputs_2010_2019_1h.pkl")     # B, S (2000-2009 fits), ...
assert (base.T1, base.T2) == h2h.DEV and abs(base.delay - 1 / 24) < 1e-12
inp = h2h.merge_inputs([base] + list(FERN_INPUTS))
fern_names = [n for n in inp.models if n.startswith("FERN")]
names = ["B", "S"] + fern_names
res = h2h.score_h2h(inp, names=names)
res.to_csv(f"{CACHE}/dev_scores_{TAG}.csv", index=False)
h2h.print_table(res, order=names)
zs = h2h.zone_scores(inp, "B", 6.0, ["S"] + fern_names)
zs2 = h2h.zone_scores(inp, "S", 6.0, fern_names)
zs = zs.merge(zs2.drop(columns="n").rename(columns={n: f"{n}_over_S" for n in fern_names}), on="zone")
zs.to_csv(f"{CACHE}/dev_zone_scores_{TAG}.csv", index=False)
pd.set_option("display.width", 220)
print(zs[zs.n > 0].round(2).to_string(index=False))
# calibration: expected vs observed counts (M6+ and M >= mc share of E)
Pt = np.exp(-inp.beta * (6.0 - inp.mc))
for n in names:
    E = inp.models[n]["E"]
    print(f"{n}: expected M>=mc {E.sum():.0f}, expected M6+ {(Pt[:, None] * E).sum():.1f}, observed M6+ {int((inp.targets.mag >= 5.95).sum())}")
