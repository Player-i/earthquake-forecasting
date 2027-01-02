"""Hypothetical common exposure upper-row scenario; never estimate targets' count."""
import math
from forecast_v596 import score
from forecast_v5100 import verify


def sensitivity(p,q,days,ncal,diagnostic,primary):
    extra=diagnostic["hypothetical_extra_rows"]
    score.need(type(extra) is int and extra>=0 and ncal>0,"invalid unknown row scenario")
    n_hi=ncal+extra
    high=score.calculate(p,q,days,n_hi)
    independent_high=verify.independent_calculate(p,q,days,n_hi)
    verify.compare(independent_high,high)
    expo_days=primary["calibration_days"]; ndays=primary["assessment_days"]
    shift=primary["reports"]*math.log(n_hi/ncal)-ndays*extra/expo_days
    for arm in ("PPE","SUP","mixture"):
        for key in ("joint","count","spatial","conditional_magnitude"):
            delta=high["absolute_scores"][arm][key]-primary["absolute_scores"][arm][key]
            score.need(math.isclose(delta,0 if key=="conditional_magnitude" else shift,abs_tol=2e-8,rel_tol=2e-10),"common exposure absolute score shift mismatch")
    verify.compare(primary["mixture_vs"],high["mixture_vs"])
    for gate in ("advancement_gate","diagnostic_1_30_point_gate","diagnostic_1_30_gate"):
        score.need(primary[gate]==high[gate],"common exposure changed decision")
    return {"hypothetical_extra_rows":extra,"confirmed_calibration_reports":ncal,
            "hypothetical_calibration_rows":n_hi,"hypothetical_expected_count":high["expected_count_all_arms"],
            "all_arm_joint_count_spatial_shift_nats":shift,"absolute_scores":high["absolute_scores"],
            "paired_contrasts_and_gates_unchanged":True,"independent_high_exposure_replay":True,
            "scenario_not_true_earthquake_rate_bound":True}
