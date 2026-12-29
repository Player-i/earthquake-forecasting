"""V5.105-108 frozen static forecast: integrated marked Poisson evaluation.

Direct floating-point product-of-cell likelihoods (all days, including
zero-report days), independently checkable by forecast_v5105.verify.
All outputs are aggregates only: no per-cell probabilities, per-event
records, per-day rows, or geographic block identities/scores are emitted.
"""
from collections import Counter
from collections.abc import Mapping
from numbers import Integral, Real
import math
import numpy as np

from forecast_v5108.prepare import group

DRAWS = 10_000
SEED = 5105
BLOCK_DAYS = 7
EXPECTED_ARMS = {"baseline", "candidate", "quarter"}
METRICS = ("joint", "count", "spatial", "conditional_magnitude")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def point(delta, days, reports):
    return {
        "delta_joint": float(delta),
        "days": int(days),
        "events": int(reports),
        "gain_per_event": math.exp(float(delta) / reports) if reports else None,
        "gain_per_day": math.exp(float(delta) / days) if days else None,
    }


def quantiles(values):
    if not len(values):
        return None
    limits = np.quantile(values, [.025, .975], method="linear")
    return [math.exp(float(x)) for x in limits]


def bootstrap(indices, delta, exposure, events):
    """Paired pre-drawn block indices; ratio of sums, not mean of gains.

    Include every sampled block's integrated (expected count) penalty.
    Replicates without reports have undefined per-event ratios; keep them
    in the all-draw per-day summary and explicitly count them.
    """
    delta = np.asarray(delta, dtype=float)[indices].sum(axis=1)
    days = np.asarray(exposure, dtype=int)[indices].sum(axis=1)
    reports = np.asarray(events, dtype=int)[indices].sum(axis=1)
    need(np.all(days > 0), "empty bootstrap exposure")
    valid = reports > 0
    return {
        "draws": int(len(indices)),
        "valid_per_event_draws": int(valid.sum()),
        "zero_report_draws": int((~valid).sum()),
        "gain_per_event_95": quantiles(delta[valid] / reports[valid]),
        "gain_per_day_95": quantiles(delta / days),
    }


def spatial_bootstrap(indices, delta, days, events):
    """Resampled spatial macroregions share the entire observed calendar.

    Each region's log likelihood uses its own Poisson integral, not a
    region-renormalized forecast. Calendar exposure is held fixed across
    geography replicates (not multiplied by number of sampled regions).
    """
    d = np.asarray(delta, dtype=float)[indices].sum(axis=1)
    n = np.asarray(events, dtype=int)[indices].sum(axis=1)
    valid = n > 0
    return {
        "draws": int(len(indices)),
        "valid_per_event_draws": int(valid.sum()),
        "zero_report_draws": int((~valid).sum()),
        "gain_per_event_95": quantiles(d[valid] / n[valid]),
        "gain_per_day_95": quantiles(d / days),
    }


def loo(delta, exposure, events):
    """Leave one contiguous time block out; aggregate range only."""
    d = sum(delta) - np.asarray(delta, dtype=float)
    days = sum(exposure) - np.asarray(exposure, dtype=int)
    n = sum(events) - np.asarray(events, dtype=int)
    valid = (n > 0) & (days > 0)
    vals = d[valid] / n[valid]
    return {
        "valid_omissions": int(valid.sum()),
        "undefined_omissions": int((~valid).sum()),
        "gain_per_event_range": [math.exp(float(vals.min())), math.exp(float(vals.max()))]
        if len(vals) else None,
    }


def logpois_occupied(k, mean):
    # The total Poisson integral is handled separately, including empty cells.
    need(mean > 0 and math.isfinite(mean), "occupied zero-probability forecast cell")
    return k * math.log(mean) - math.lgamma(k + 1)


def compute(arms, daily_counts, common_lambda, *, width):
    """Compute aggregates from exact common native grid and explicit days.

    Args:
      arms: name -> native (lower longitude microdeg, lower latitude
        microdeg, magnitude-bin index) -> normalized probability.
        Exactly baseline, candidate (half update), quarter (quarter update).
      daily_counts: sequence of sparse positive integer count mappings,
        one per successive UTC reference-origin day (quiet maps are {}).
      common_lambda: single positive daily mean, calibrated before assessment.
      width: native cell width in integer microdegrees.
    Caller must enforce exact 30-day V5.105 calendar and source hash locks.
    """
    need(isinstance(arms, Mapping) and set(arms) == EXPECTED_ARMS, "unexpected forecast arms")
    need(isinstance(common_lambda, Real) and not isinstance(common_lambda, bool)
         and math.isfinite(common_lambda) and common_lambda > 0, "invalid common daily mean")
    lam = float(common_lambda)
    need(isinstance(width, Integral) and not isinstance(width, bool) and width > 0,
         "invalid native width")
    keys = set(arms["baseline"])
    need(bool(keys) and all(isinstance(k, tuple) and len(k) == 3
         and all(isinstance(i, Integral) and not isinstance(i, bool) for i in k)
         for k in keys), "invalid native reporting keys")
    # Group by source tile midpoint once; preserve all domain blocks, even
    # those with zero reports or zero forecast mass in all arms.
    gk = {k: group(k, int(width)) for k in keys}
    groups = sorted(set(gk.values()))
    group_n = Counter()
    rows = list(daily_counts)
    ndays = len(rows)
    need(ndays > 0, "empty assessment calendar")
    counts, spatial_counts, totals = [], [], []
    for row in rows:
        need(isinstance(row, Mapping), "counts must be mapping")
        sparse = {}
        sp = Counter()
        for k, n in row.items():
            need(k in keys and isinstance(n, Integral) and not isinstance(n, bool)
                 and n >= 0, "invalid target count or out-of-domain key")
            if n > 0:
                n = int(n)
                sparse[k] = n
                sp[k[:2]] += n
                group_n[gk[k]] += n
        counts.append(sparse)
        spatial_counts.append(sp)
        totals.append(sum(sparse.values()))
    report_n = sum(totals)
    count_scores = [-lam + n*math.log(lam) - math.lgamma(n+1) for n in totals]

    score = {}
    daily_joint = {}
    spatial_joint = {}
    for name in ("baseline", "candidate", "quarter"):
        p = arms[name]
        need(isinstance(p, Mapping) and set(p) == keys, "arm domain mismatch")
        need(all(isinstance(v, Real) and not isinstance(v, bool)
                 and math.isfinite(v) and v >= 0 for v in p.values()),
             "invalid forecast probability")
        mass = math.fsum(p.values())
        need(abs(mass-1.) <= 1e-10, "forecast probability mass not normalized")
        # Only correct numerical normalization, never condition on observed
        # cells or alter the scientific rate allocation. Marginalize marks.
        spatial = Counter()
        spatial_mass = Counter()
        for k, v in p.items():
            spatial[k[:2]] += v
            spatial_mass[gk[k]] += v
        daily = []
        day_sp = []
        g_ll = {g: -lam*ndays*spatial_mass[g]/mass for g in groups}
        for row, sp in zip(counts, spatial_counts):
            occupied = []
            for k, n in row.items():
                term = logpois_occupied(n, lam*p[k]/mass)
                occupied.append(term)
                g_ll[gk[k]] += term
            daily.append(-lam+math.fsum(occupied))
            day_sp.append(-lam+math.fsum(logpois_occupied(n,lam*spatial[k]/mass)
                                          for k,n in sp.items()))
        joint = math.fsum(daily)
        marginalized = math.fsum(day_sp)
        need(math.isclose(math.fsum(g_ll.values()), joint, abs_tol=5e-8, rel_tol=2e-11),
             "geographic integrated score does not reconcile")
        score[name] = {"joint":joint,"count":math.fsum(count_scores),
                       "spatial":marginalized,"conditional_magnitude":joint-marginalized}
        daily_joint[name] = np.asarray(daily)
        spatial_joint[name] = np.asarray([g_ll[g] for g in groups])

    # A single paired set of indices per resampling design is used across
    # all arm contrasts; never condition the samples on model outcomes.
    starts = list(range(0, ndays, BLOCK_DAYS))
    day_sizes = [min(BLOCK_DAYS, ndays-s) for s in starts]
    day_events = [sum(totals[s:s+BLOCK_DAYS]) for s in starts]
    gevents = [group_n[g] for g in groups]
    t_idx = np.random.default_rng(SEED).integers(len(starts), size=(DRAWS,len(starts)))
    s_idx = np.random.default_rng(SEED).integers(len(groups), size=(DRAWS,len(groups)))
    active = np.asarray(totals) > 0

    def contrast(name, ref):
        d = daily_joint[name] - daily_joint[ref]
        gd = spatial_joint[name] - spatial_joint[ref]
        bd = [math.fsum(d[s:s+BLOCK_DAYS]) for s in starts]
        aggregate = {f"delta_{m}":score[name][m]-score[ref][m] for m in METRICS}
        need(math.isclose(math.fsum(d), aggregate["delta_joint"], abs_tol=5e-8, rel_tol=2e-11),
             "daily paired contrast does not reconcile")
        need(math.isclose(math.fsum(gd), aggregate["delta_joint"], abs_tol=5e-8, rel_tol=2e-11),
             "geographic paired contrast does not reconcile")
        need(abs(aggregate["delta_count"]) <= 1e-10
             and abs(aggregate["delta_conditional_magnitude"]) <= 5e-8,
             "frozen count or conditional-magnitude ablation differs")
        aggregate.update(point(aggregate["delta_joint"], ndays, report_n))
        aggregate["active"] = point(math.fsum(d[active]), int(active.sum()), report_n)
        aggregate["quiet"] = point(math.fsum(d[~active]), int((~active).sum()), 0)
        aggregate["temporal"] = bootstrap(t_idx,bd,day_sizes,day_events)
        aggregate["geographic"] = spatial_bootstrap(s_idx,gd,ndays,gevents)
        aggregate["leave_one_time_block_out"] = loo(bd,day_sizes,day_events)
        return aggregate

    c = contrast("candidate","baseline")
    q = contrast("quarter","baseline")
    cq = contrast("candidate","quarter")
    # The count-only ablation is identical to baseline under the frozen
    # common intensity. Magnitude-only ablation also leaves the model unchanged.
    # Primary advancement uses both temporal intervals; geographic robustness
    # and a more conservative combined advancement are reported separately.
    def valid(ctr, dimension):
        interval = ctr[dimension]
        v = interval["gain_per_event_95"]
        # A reported conditional percentile interval is descriptive only when
        # any resample denominator vanishes. Also fail closed on a numerically
        # degenerate interval: distinct percentile endpoints required.
        return (interval["valid_per_event_draws"] == DRAWS
                and interval["zero_report_draws"] == 0
                and v is not None and all(math.isfinite(z) for z in v)
                and v[1] > v[0]
                and not math.isclose(v[0],v[1],rel_tol=1e-12,abs_tol=1e-12))

    def passes(ctr, dimension, threshold):
        v = ctr[dimension]["gain_per_event_95"]
        return valid(ctr,dimension) and (v[0] > threshold if threshold == 1 else v[0] >= threshold)
    compared = (c,cq)
    point_pass = all(x["gain_per_event"] is not None and x["gain_per_event"] > 1
                     and x["active"]["delta_joint"] > 0 for x in compared)
    temporal_pass = point_pass and all(passes(x,"temporal",1) for x in compared)
    geographic_pass = point_pass and all(passes(x,"geographic",1) for x in compared)
    temporal_stretch = temporal_pass and all(passes(x,"temporal",1.3) for x in compared)
    geographic_stretch = geographic_pass and all(passes(x,"geographic",1.3) for x in compared)
    return {
        "events":report_n,"days":ndays,"common_expected_count":lam*ndays,
        "arms":score,"contrasts":{"candidate":c,"quarter":q},
        "candidate_vs_quarter":cq,
        "ablation":{
            "count_only_gain_per_event":1.0 if report_n else None,
            "count_only_delta_joint":0.0,
            "conditional_magnitude_only_gain_per_event":1.0 if report_n else None,
            "conditional_magnitude_only_delta_joint":0.0,
        },
        "resampling":{
            "draws":DRAWS,"seed":SEED,"temporal_blocks":len(starts),
            "temporal_block_days":day_sizes,"geographic_blocks":len(groups),
            "quantiles":[.025,.975],
            "undefined_event_ratios":"zero-report resamples omitted only from per-event quantiles",
        },
        "gates":{
            "both_point_and_active":point_pass,
            "both_temporal_intervals_valid_nondegenerate":all(valid(x,"temporal") for x in compared),
            "both_geographic_intervals_valid_nondegenerate":all(valid(x,"geographic") for x in compared),
            "primary_temporal_advancement":temporal_pass,
            "additional_geographic_robustness":geographic_pass,
            "combined_advancement":temporal_pass and geographic_pass,
            "primary_1p30_stretch":temporal_stretch,
            "combined_1p30_stretch":temporal_stretch and geographic_stretch,
        },
    }
