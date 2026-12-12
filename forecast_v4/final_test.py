"""Forecast v4 final head-to-head. Two phases, run as cells (set the names before exec):

PHASE = "inputs": PERIOD (a key of h2h.PERIODS), DELAY. Builds the frozen project-environment models (2000-2019
    fits; v3's B, S, SxG and final, ETAS-STAI, Nandan, BE, the equal-weight ETAS ensemble, v4) and saves their
    forecasts at the period's targets and their block expected counts. Scores nothing.
PHASE = "score": PERIOD, DELAY. Merges those inputs with RECAST's and FERN+'s saved inputs (1-hour delay only) and
    scores every pair once (M6+ and M7+, raw and level-matched; 13-week blocks, 2,000 resamples, seed 1).
Files: .cache/forecast_v4/final_test/inputs_main_{period}_{delay}.pkl and h2h_{period}_{delay}.csv."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys
import time
import glob

for _p in [REPO_ROOT + "/forecast_v4/v4", REPO_ROOT + "/forecast_v4/corr", REPO_ROOT + "/forecast_v4/h2h",
           REPO_ROOT + "/forecast_v4/be", REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast"]:
    if _p not in sys.path:
        sys.path.append(_p)
from threadpoolctl import threadpool_limits  # noqa: E402
import h2h  # noqa: E402
import v4lib as v4  # noqa: E402
import v4_final  # noqa: E402

W = os.environ["QUAKE_WORKDIR"]
OUT = f"{W}/.cache/forecast_v4/final_test"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
dname = v4_final.delay_name(DELAY)
T1, T2 = h2h.PERIODS[PERIOD]
main_path = f"{OUT}/inputs_main_{PERIOD}_{dname}.pkl"

if PHASE == "inputs":
    C = v4.load_common()
    g, A, ZN, BETA, MC = C["g"], C["A"], C["ZN"], C["BETA"], C["MC"]
    with threadpool_limits(1):
        V3M = h2h.v3_models(g, A, ZN, DELAY)
        STAI = v4.BEH("ETAS-STAI", v4.be_models(g, A, "stai", "2000_2019"))
        ND = v4.BEH("Nandan", v4.be_models(g, A, "nandan", "2000_2019"))
        BE = v4.BEH("BE", v4.be_models(g, A, "be", "2000_2019"))
        ENS = h2h.Blend("ETAS-ensemble", [V3M["B"], STAI, ND, BE], [0.25] * 4)
        V4M = v4_final.build(DELAY)
        print(f"[{PERIOD} {dname}] models built {time.time() - t0:.0f} s", flush=True)
        models = list(V3M.values()) + [STAI, ND, BE, ENS, V4M]
        inp = h2h.build_inputs(models, T1, T2, DELAY, A, ZN, BETA, MC, period=PERIOD, allow_test=True, verbose=False)
    h2h.save_inputs(inp, main_path)
    print(f"[{PERIOD} {dname}] inputs saved for {list(inp.models)} in {time.time() - t0:.0f} s", flush=True)

elif PHASE == "score":
    extra = sorted(glob.glob(f"{OUT}/inputs_recast_{PERIOD}_{dname}.pkl") + glob.glob(f"{OUT}/inputs_fern_{PERIOD}_{dname}.pkl"))
    inp = h2h.merge_final_inputs([main_path] + extra, PERIOD, DELAY)
    h2h.save_inputs(inp, f"{OUT}/inputs_all_{PERIOD}_{dname}.pkl")
    res = h2h.score_h2h(inp)
    res.to_csv(f"{OUT}/h2h_{PERIOD}_{dname}.csv", index=False)
    print(f"[{PERIOD} {dname}] scored {list(inp.models)} in {time.time() - t0:.0f} s", flush=True)
