"""Matched native endpoints for fixed-issue OAF comparison (no data access).

Metadata hashes/True attestations are external inputs, NOT authentication by
this module.  Scores apply only to the declared, matched aggregate reporting
cell inventory; none implies an official spatial point-process likelihood.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
import re

CLIP = 1e-6
LEAD_MS = 300_000
MAX_COUNT = (1 << 53) - 1
QUANTILE_LEVELS = (.025, .5, .975)
EXACT_MASS_KIND = "exact_authenticated_native_count_mass"


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _int(v):
    return isinstance(v, Integral) and not isinstance(v, bool)


def _clock(v):
    return type(v) is int and 0 <= v <= MAX_COUNT  # canonical JSON UTC ms, no unsigned wrap


def _finite(v):
    if not isinstance(v, Real) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except (OverflowError, TypeError, ValueError):
        return False


def _text(v):
    return type(v) is str and bool(v.strip())


def _sha(v):
    return type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) is not None


def _prob(v):
    return _finite(v) and 0 <= v <= 1


def _count(v):
    _need(_int(v) and 0 <= v <= MAX_COUNT, "invalid count")
    return int(v)


@dataclass(frozen=True)
class NativeTarget:
    """One aggregate over exactly identified original native cells.

    SHA256 fields bind the externally authenticated canonical geometry and
    exclusions (including mainshock aliases); cell IDs are not geometry
    themselves. Nominal M3/M4 are 3/4, with separately declared rounding width
    such as .05. Region/clock/depth/reporting conventions must match exactly.
    A source steward—not this data class—validates their original meaning.
    """
    start_ms: int
    end_ms: int
    verify_by_ms: int
    region_sha256: str
    native_cells: tuple[str, ...]
    min_depth_km: float
    max_depth_km: float
    thresholds: tuple[float, ...]
    magnitude_basis: str
    rounding_half_width: float
    reporting_population: str
    excluded_aliases_sha256: str
    outcome_measure: str = "recorded_earthquake_count"
    time_rule: str = "half_open_utc_ms"
    depth_rule: str = "inclusive_km"
    magnitude_rule: str = "ge_nominal_minus_rounding"

    def __post_init__(self):
        _need(all(_clock(v) for v in (self.start_ms, self.end_ms, self.verify_by_ms))
              and self.start_ms < self.end_ms <= self.verify_by_ms,
              "invalid native horizon/verification deadline")
        _need(_sha(self.region_sha256) and _sha(self.excluded_aliases_sha256),
              "missing native geometry/exclusion binding")
        _need(type(self.native_cells) is tuple and bool(self.native_cells)
              and all(_text(v) for v in self.native_cells)
              and len(set(self.native_cells)) == len(self.native_cells),
              "invalid native cell inventory")
        _need(_finite(self.min_depth_km) and _finite(self.max_depth_km)
              and self.min_depth_km <= self.max_depth_km, "invalid depth interval")
        _need(type(self.thresholds) is tuple and bool(self.thresholds)
              and all(_finite(v) for v in self.thresholds)
              and all(a < b for a, b in zip(self.thresholds, self.thresholds[1:])),
              "invalid cumulative magnitude thresholds")
        _need(_text(self.magnitude_basis) and _text(self.reporting_population)
              and _finite(self.rounding_half_width)
              and 0 <= self.rounding_half_width < .5,
              "invalid magnitude/report population semantics")
        _need(self.outcome_measure == "recorded_earthquake_count"
              and self.time_rule == "half_open_utc_ms"
              and self.depth_rule == "inclusive_km"
              and self.magnitude_rule == "ge_nominal_minus_rounding",
              "unsupported native outcome semantics")


@dataclass(frozen=True)
class Issue:
    """Externally attested fixed decision-time input/receipt binding.

    `latest_input_ms` is latest first availability of information actually
    used, not earthquake origin or current product update time. `receipt_ms`
    is the attested original public receipt (reference) or causal freeze at
    the decision clock (candidate replay); the latter is not proof of actual
    historical publication. Both use exactly the same decision clock,
    declared availability cutoff and externally verified input-set digest
    (including cohort, data source, as-of versions and availability policy).
    Each source binding independently pins its own forecast evidence.
    """
    target: NativeTarget
    decision_ms: int
    latest_input_ms: int
    receipt_ms: int
    information_cutoff_ms: int
    information_set_sha256: str
    source_binding_sha256: str
    authenticated: bool

    def __post_init__(self):
        _need(isinstance(self.target, NativeTarget), "missing native target")
        _need(self.authenticated is True and _sha(self.source_binding_sha256)
              and _sha(self.information_set_sha256), "missing external authentication/binding")
        _need(all(_clock(v) for v in (self.decision_ms, self.latest_input_ms,
                                     self.receipt_ms, self.information_cutoff_ms))
              and self.latest_input_ms <= self.information_cutoff_ms <= self.receipt_ms <= self.decision_ms
              and self.information_cutoff_ms < self.decision_ms
              and self.decision_ms + LEAD_MS <= self.target.start_ms,
              "invalid issue clock, noncausal input/receipt or insufficient lead")


@dataclass(frozen=True)
class Outcome:
    """A verified cumulative count for each nominal threshold.

    `asof_ms` identifies the authenticated frozen label snapshot through the
    exact target verification deadline, not whatever current catalog exists.
    This interface cannot audit the completeness of a source archive.
    """
    target: NativeTarget
    counts: tuple[int, ...]
    asof_ms: int
    label_binding_sha256: str
    authenticated: bool

    def __post_init__(self):
        _need(isinstance(self.target, NativeTarget), "missing outcome target")
        _need(self.authenticated is True and _sha(self.label_binding_sha256),
              "missing external verification authentication/binding")
        _need(_clock(self.asof_ms) and self.asof_ms == self.target.verify_by_ms,
              "wrong label snapshot cutoff")
        _need(type(self.counts) is tuple and len(self.counts) == len(self.target.thresholds),
              "wrong label threshold count inventory")
        vals = tuple(_count(v) for v in self.counts)
        _need(all(a >= b for a, b in zip(vals, vals[1:])), "nonnested cumulative labels")
        object.__setattr__(self, "counts", vals)


def _match(reference, candidate, labels):
    _need(isinstance(reference, Issue) and isinstance(candidate, Issue)
          and isinstance(labels, Outcome), "invalid issue/outcome interface")
    _need(reference.target == candidate.target == labels.target,
          "unmatched native target/horizon/region/depth/cells/magnitude/population")
    _need(reference.receipt_ms == reference.decision_ms == candidate.decision_ms,
          "decision must equal original reference receipt; unmatched decision clocks")
    _need(reference.information_cutoff_ms == candidate.information_cutoff_ms
          and reference.information_set_sha256 == candidate.information_set_sha256,
          "unmatched common issue-time information set or cutoff")


def _single(issue):
    _need(isinstance(issue, Issue) and len(issue.target.thresholds) == 1,
          "single threshold required for this endpoint")


def _binary_prob(p):
    _need(_prob(p), "invalid/blocked exceedance probability")
    return min(1 - CLIP, max(CLIP, float(p)))


def _binary(p, hit):
    p = _binary_prob(p)
    return (math.log(p) if hit else math.log1p(-p), (p - int(hit))**2)


def binary_pair(reference: Issue, candidate: Issue, labels: Outcome,
                reference_probability: float, candidate_probability: float):
    """Common clipped binary log/Brier score, one native threshold decision.

    Input may be published rounded P(N>=1) or analytically calculated
    challenger P(N>=1). Brier uses the same clipped probabilities. Clipping
    is predeclared, and boundary clipping is surfaced for sensitivity.
    """
    _match(reference, candidate, labels)
    _single(reference)
    hit = labels.counts[0] > 0
    ref_log, ref_brier = _binary(reference_probability, hit)
    can_log, can_brier = _binary(candidate_probability, hit)
    return {"endpoint": "binary_exceedance_per_native_decision",
            "reference_log": ref_log, "candidate_log": can_log,
            "delta_log_nats": can_log - ref_log,
            "reference_brier": ref_brier, "candidate_brier": can_brier,
            "delta_brier_lower_better": ref_brier - can_brier,
            "reference_clipped": _binary_prob(reference_probability) != reference_probability,
            "candidate_clipped": _binary_prob(candidate_probability) != candidate_probability}


def _nested_classes(probabilities):
    _need(type(probabilities) is tuple and len(probabilities) == 2
          and all(_prob(p) for p in probabilities)
          and probabilities[1] <= probabilities[0], "invalid nested exceedance marginals")
    p3, p4 = map(float, probabilities)
    raw = (1. - p3, p3 - p4, p4)
    clipped = tuple(max(CLIP, p) for p in raw)
    total = math.fsum(clipped)
    return tuple(p/total for p in clipped), any(a != b for a, b in zip(raw, clipped))


def _categorical(p, k):
    return math.log(p[k]), math.fsum((v - int(j == k))**2 for j, v in enumerate(p))


def nested_pair(reference: Issue, candidate: Issue, labels: Outcome,
                reference_probabilities, candidate_probabilities):
    """One disjoint maximum-magnitude category; never sums marginal logs.

    0 = no M3+, 1 = M3+ but no M4+, 2 = any M4+. Floor the raw mutually exclusive categories at CLIP then renormalize once
    (same floor-only convention as V5.47/V5.67).
    Multiclass Brier is the sum over the three one-hot classes, no factor 1/2.
    """
    _match(reference, candidate, labels)
    _need(reference.target.thresholds == (3., 4.), "exact nominal M3/M4 endpoints required")
    k = 2 if labels.counts[1] > 0 else (1 if labels.counts[0] > 0 else 0)
    r, r_clip = _nested_classes(reference_probabilities)
    c, c_clip = _nested_classes(candidate_probabilities)
    rlog, rb = _categorical(r, k)
    clog, cb = _categorical(c, k)
    return {"endpoint": "nested_maximum_category_per_native_decision",
            "reference_log": rlog, "candidate_log": clog, "delta_log_nats": clog-rlog,
            "reference_brier": rb, "candidate_brier": cb, "delta_brier_lower_better": rb-cb,
            "reference_classes": r, "candidate_classes": c,
            "reference_clipped": r_clip, "candidate_clipped": c_clip}


@dataclass(frozen=True)
class ExactCountMass:
    """Exact probability vector 0..K-1 plus explicit overflow class N>=K.

    The final class may be zero for genuinely finite support. A positive
    tail is a COARSENED exact-class forecast, never a complete PMF over
    individual integers. No bars, quantiles, or mean can be supplied as
    `source_kind`: exact source provenance is externally attested.
    """
    issue: Issue
    overflow_from: int
    probabilities: tuple[float, ...]
    source_kind: str
    exact_mass_authenticated: bool

    def __post_init__(self):
        _single(self.issue)
        _need(self.source_kind == EXACT_MASS_KIND and self.exact_mass_authenticated is True,
              "exact native count masses required; no bars/means/quantiles")
        _need(_int(self.overflow_from) and 1 <= self.overflow_from <= MAX_COUNT
              and type(self.probabilities) is tuple
              and len(self.probabilities) == self.overflow_from + 1,
              "incomplete exact-count inventory or absent explicit tail")
        _need(all(_prob(v) for v in self.probabilities)
              and math.isclose(math.fsum(self.probabilities), 1., rel_tol=0, abs_tol=1e-12),
              "invalid or nonnormalized native count masses")


def _logmass(p):
    return math.log(p) if p > 0 else -math.inf


def _delta(r, c):
    # A both-impossible assigned outcome remains explicitly undefined;
    # never drop the case or silently floor exact published class masses.
    return None if r == c == -math.inf else c-r


def exact_count_pair(reference: ExactCountMass, candidate: ExactCountMass, labels: Outcome):
    _need(isinstance(reference, ExactCountMass) and isinstance(candidate, ExactCountMass),
          "full authenticated exact classes required")
    _match(reference.issue, candidate.issue, labels)
    _need(reference.overflow_from == candidate.overflow_from, "unmatched exact-count/tail cells")
    count = labels.counts[0]
    k = min(count, int(reference.overflow_from))
    r = _logmass(reference.probabilities[k])
    c = _logmass(candidate.probabilities[k])
    return {"endpoint": "exact_count_classes_with_explicit_overflow",
            "reference_log": r, "candidate_log": c, "delta_log_nats": _delta(r, c),
            "overflow_hit": count >= reference.overflow_from,
            "reference_impossible": r == -math.inf, "candidate_impossible": c == -math.inf}


def _quantiles(values):
    _need(type(values) is tuple and len(values) == len(QUANTILE_LEVELS),
          "exact .025/.5/.975 native predictive quantiles required")
    v = tuple(_count(x) for x in values)
    _need(all(a <= b for a, b in zip(v, v[1:])), "nonnested count quantiles")
    return v


def _quantile_loss(count, values):
    v = _quantiles(values)
    errors = tuple(count - x for x in v)
    pinball = tuple(t*e if e >= 0 else (t-1)*e for t, e in zip(QUANTILE_LEVELS, errors))
    lower, _, upper = v
    interval = (upper-lower) + 40.*max(lower-count, 0) + 40.*max(count-upper, 0)
    return {"pinball_by_level": pinball, "mean_pinball": math.fsum(pinball)/len(pinball),
            "interval_score_95": interval, "interval_covered": lower <= count <= upper}


def quantile_pair(reference: Issue, candidate: Issue, labels: Outcome,
                  reference_quantiles, candidate_quantiles):
    """Proper quantile loss and interval score; no likelihood or multiplier.

    Exact levels must be verified in the archived product/implementation.
    Finite integer quantiles from a discrete distribution need not have
    coverage exactly .95; ties and zero widths are valid.
    """
    _match(reference, candidate, labels)
    _single(reference)
    r = _quantile_loss(labels.counts[0], reference_quantiles)
    c = _quantile_loss(labels.counts[0], candidate_quantiles)
    return {"endpoint": "count_quantile_and_interval_loss_not_likelihood",
            "levels": QUANTILE_LEVELS, "reference": r, "candidate": c,
            "delta_mean_pinball_lower_better": r["mean_pinball"]-c["mean_pinball"],
            "delta_interval_lower_better": r["interval_score_95"]-c["interval_score_95"]}


def _mean_quasi(count, expected):
    _need(_finite(expected) and expected >= 0, "invalid integrated expected count")
    if expected == 0:
        return 0. if count == 0 else -math.inf
    result = count*math.log(expected)-expected-math.lgamma(count+1)
    _need(math.isfinite(result), "nonfinite expected-count score")
    return result


def _mean_paired_delta(count, reference_mean, candidate_mean, r, c):
    # Paired score differences cancel the shared factorial. Use a small-x
    # log1p residual to retain the sign even near a very large common mean.
    a,b = float(reference_mean),float(candidate_mean)
    if not (a > 0 and b > 0):
        return _delta(r,c)
    diff = b-a
    if count == 0:
        return -diff
    x = diff/a
    if abs(x) < 1e-4:
        residual = math.fsum(((-1.0)**(k+1))*x**k/k for k in range(2,9))
        answer = math.fsum(((count-a)*x, count*residual))
    elif math.isfinite(x) and x > -.5 and x < 1.0:
        answer = math.fsum((count*math.log1p(x),-diff))
    else:
        answer = math.fsum((count*(math.log(b)-math.log(a)),-diff))
    _need(math.isfinite(answer), "nonfinite paired expected-count score")
    return answer


def expected_count_pair(reference: Issue, candidate: Issue, labels: Outcome,
                        reference_mean: float, candidate_mean: float):
    """Poisson count quasi-score of the mean, NOT exact predictive likelihood.

    Only meaningful if an authenticated source supplied integrated expected
    counts, not a reconstructed mean from exceedance/quantile summaries.
    """
    _match(reference, candidate, labels)
    _single(reference)
    r = _mean_quasi(labels.counts[0], reference_mean)
    c = _mean_quasi(labels.counts[0], candidate_mean)
    return {"endpoint": "poisson_expected_count_quasi_score_not_predictive_likelihood",
            "reference_quasi": r, "candidate_quasi": c,
            "delta_quasi": _mean_paired_delta(labels.counts[0], reference_mean, candidate_mean, r, c)}
