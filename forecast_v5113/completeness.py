"""Synthetic-testable causal observation-thinned productivity component.

One threshold (or one *exclusive* magnitude band), one known mainshock,
days relative to its origin. This models a Gamma--Poisson Omori process
subject to imperfect detection and delayed reporting, not hidden-event
identification. The observation law is externally calibrated/frozen;
neither detection nor delays can be inferred from missing reports here.
No network, file reads, or assessment outcome scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
import bisect
import math
from typing import Iterable

DETECTION_FLOOR = 0.25


def _finite(x: float, label: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x):
        raise ValueError(f"{label} must be finite numeric")
    return float(x)


def _positive(x: float, label: str) -> float:
    x = _finite(x, label)
    if not x > 0:
        raise ValueError(f"{label} must be positive")
    return x


def _nonnegative(x: float, label: str) -> float:
    x = _finite(x, label)
    if x < 0:
        raise ValueError(f"{label} must be nonnegative")
    return x


@dataclass(frozen=True)
class Recovery:
    """Piecewise-constant raw detection recovery; q_eff=max(.25,q_raw).

    Ages must start at zero and strictly increase, with nondecreasing
    probabilities in [0,1]. Last value extends forever. The .25 regularizing
    floor deliberately limits inverse-exposure inflation even when calibration
    suggests worse detection. This is a model assumption, not an observation.
    """

    ages: tuple[float, ...]
    raw_probability: tuple[float, ...]

    def __post_init__(self) -> None:
        ages = tuple(_nonnegative(a, "recovery age") for a in self.ages)
        raw = tuple(_finite(q, "detection probability") for q in self.raw_probability)
        if not ages or len(ages) != len(raw) or ages[0] != 0:
            raise ValueError("recovery requires matched nonempty knots starting at zero")
        if any(b <= a for a, b in zip(ages, ages[1:])):
            raise ValueError("recovery ages must strictly increase")
        if any(q < 0 or q > 1 for q in raw) or any(b < a for a, b in zip(raw, raw[1:])):
            raise ValueError("detection recovery must be nondecreasing in [0,1]")
        object.__setattr__(self, "ages", ages)
        object.__setattr__(self, "raw_probability", raw)

    @property
    def probability(self) -> tuple[float, ...]:
        return tuple(max(DETECTION_FLOOR, q) for q in self.raw_probability)

    @property
    def floor_active(self) -> bool:
        return any(q < DETECTION_FLOOR for q in self.raw_probability)

    def at(self, age: float) -> float:
        age = _nonnegative(age, "event age")
        k = bisect.bisect_right(self.ages, age) - 1
        return self.probability[k]


@dataclass(frozen=True)
class Delays:
    """Discrete PMF of nonnegative reporting delays, given detection."""

    days: tuple[float, ...]
    mass: tuple[float, ...]

    def __post_init__(self) -> None:
        days = tuple(_nonnegative(d, "delay") for d in self.days)
        mass = tuple(_positive(w, "delay mass") for w in self.mass)
        if not days or len(days) != len(mass):
            raise ValueError("delay PMF requires matched nonempty support and masses")
        if any(b <= a for a, b in zip(days, days[1:])):
            raise ValueError("delay support must strictly increase")
        total = math.fsum(mass)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("delay masses must sum to one")
        object.__setattr__(self, "days", days)
        object.__setattr__(self, "mass", tuple(w / total for w in mass))

    def cdf(self, elapsed: float) -> float:
        elapsed = _finite(elapsed, "elapsed time")
        n = bisect.bisect_right(self.days, elapsed)
        return min(1.0, math.fsum(self.mass[:n]))


IDENTITY_RECOVERY = Recovery((0.0,), (1.0,))
IMMEDIATE_DELAY = Delays((0.0,), (1.0,))


@dataclass(frozen=True)
class ObservationLaw:
    """Frozen detection/delay law, available by the forecast issue.

    known_at is measured in the same relative-day clock; negative values
    indicate calibration available before the mainshock. Timestamp is an
    interface gate only: independent historical provenance must be verified
    outside this numerical component before real-data comparison.
    """

    recovery: Recovery
    delays: Delays
    known_at: float

    def __post_init__(self) -> None:
        if not isinstance(self.recovery, Recovery) or not isinstance(self.delays, Delays):
            raise TypeError("observation law requires Recovery and Delays")
        object.__setattr__(self, "known_at", _finite(self.known_at, "law availability"))


@dataclass(frozen=True)
class Report:
    """One already threshold-filtered report on the same mainshock clock.

    The identifier is used only transiently for visibility/deduplication.
    No actual catalog is loaded and no identifiers are returned.
    """

    event_id: str
    origin_day: float
    available_day: float


def visible_count(reports: Iterable[Report], issue: float, law: ObservationLaw | None = None) -> int:
    """Count distinct reports with original information strictly before issue.

    Only availability timestamps of non-visible rows are inspected. Visible
    duplicate IDs with identical origin are counted once. Conflicting
    visible revisions, impossible chronology, and detected mainshock/invalid
    origins fail closed. Non-visible origin/identifier never enters the result.
    """
    issue = _positive(issue, "issue time")
    if law is not None and law.known_at >= issue:
        raise ValueError("observation law must be available strictly before issue")
    seen: dict[str, float] = {}
    for r in reports:
        if not isinstance(r, Report):
            raise TypeError("expected Report")
        available = _finite(r.available_day, "availability")
        if available >= issue:
            continue
        origin = _finite(r.origin_day, "visible origin")
        if not 0 < origin < issue or available < origin:
            raise ValueError("visible report has impossible chronological origin/availability")
        if not isinstance(r.event_id, str) or not r.event_id.strip():
            raise ValueError("visible report lacks canonical event ID")
        if law is not None and law.delays.cdf(issue - origin) == 0:
            raise ValueError("visible report lies outside modeled report-delay support at issue")
        if r.event_id in seen and seen[r.event_id] != origin:
            raise ValueError("conflicting visible origin for duplicate ID")
        seen[r.event_id] = origin
    return len(seen)


def omori_exposure(start: float, end: float, c: float = 0.05) -> float:
    """Integral of f(t)=1/(t+c), t in [start,end), in relative days."""
    start = _nonnegative(start, "window start")
    end = _nonnegative(end, "window end")
    c = _positive(c, "Omori c")
    if end < start:
        raise ValueError("window end precedes start")
    return math.log1p((end - start) / (start + c))


def _detection_exposure(start: float, end: float, c: float, recovery: Recovery) -> float:
    if end <= start:
        return 0.0
    parts = [start, *(a for a in recovery.ages if start < a < end), end]
    return math.fsum(
        recovery.at(left) * omori_exposure(left, right, c)
        for left, right in zip(parts, parts[1:])
    )


def reporting_exposure(start: float, end: float, deadline: float, c: float,
                       recovery: Recovery, delays: Delays) -> float:
    """Exact integral of f(t) q_eff(t) CDF_D(deadline-t).

    For each discrete delay d, clip the continuous event-time interval
    at deadline-d, then integrate q_eff across recovery segments exactly.
    Strict versus inclusive reporting deadline ties have zero Lebesgue
    measure in this continuous event-time exposure. Event visibility is
    enforced independently using strict issue timestamps.
    """
    start = _nonnegative(start, "window start")
    end = _nonnegative(end, "window end")
    deadline = _finite(deadline, "report deadline")
    c = _positive(c, "Omori c")
    if end < start:
        raise ValueError("window end precedes start")
    if not isinstance(recovery, Recovery) or not isinstance(delays, Delays):
        raise TypeError("exposure requires Recovery and Delays")
    return math.fsum(
        w * _detection_exposure(start, min(end, deadline - d), c, recovery)
        for d, w in zip(delays.days, delays.mass)
    )


@dataclass(frozen=True)
class CountPrediction:
    """Gamma-Poisson prediction; exposure specifies physical/reported law."""

    shape: float
    rate: float
    exposure: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _positive(self.shape, "Gamma shape"))
        object.__setattr__(self, "rate", _positive(self.rate, "Gamma rate"))
        object.__setattr__(self, "exposure", _nonnegative(self.exposure, "future exposure"))

    @property
    def mean(self) -> float:
        return self.shape * (self.exposure / self.rate)

    @property
    def variance(self) -> float:
        return self.mean * (1.0 + self.exposure / self.rate)

    @property
    def log_p_zero(self) -> float:
        return -self.shape * math.log1p(self.exposure / self.rate)

    @property
    def probability_any(self) -> float:
        return -math.expm1(self.log_p_zero)

    def log_probability(self, count: int) -> float:
        """Integrated negative-binomial log probability for exact count."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        if self.exposure == 0:
            return 0.0 if count == 0 else -math.inf
        if count == 0:
            return self.log_p_zero
        # p=rate/(rate+exposure). Avoid overflow in rate+exposure.
        log_ratio = math.log(self.exposure) - math.log(self.rate)
        # log(1-p)=-log1p(rate/exposure), computed stably from log_ratio.
        log_one_minus_p = (
            -math.log1p(math.exp(-log_ratio)) if log_ratio >= 0
            else log_ratio - math.log1p(math.exp(log_ratio))
        )
        combinatorial = math.lgamma(self.shape + count) - math.lgamma(self.shape) - math.lgamma(count + 1)
        return math.fsum((combinatorial, self.log_p_zero, count * log_one_minus_p))


@dataclass(frozen=True)
class Forecast:
    visible_reports: int
    history_exposure: float
    prior_shape: float
    prior_rate: float
    posterior_shape: float
    posterior_rate: float
    reported: CountPrediction
    physical_diagnostic: CountPrediction
    floor_active: bool

    @property
    def posterior_productivity_mean(self) -> float:
        return self.posterior_shape / self.posterior_rate


def forecast_arms(reports: Iterable[Report], issue: float, start: float, end: float,
                  verify_by: float, law: ObservationLaw, *, alpha: float = 0.25,
                  beta: float = 2.0, c: float = 0.05) -> dict[str, Forecast]:
    """Return frozen-issue predictions and matched historical-law ablations.

    All arms use the exact same visible history and common future reporting
    exposure (including modeled detection and delay through verify_by).
    A future gap is not observed, and no reports in it update the random
    productivity. Fits are conjugate for the *reported* history process.
    Physical diagnostics use the latent unconditional target exposure, never
    the reported-catalog score. The Gamma prior and law must have provenance
    independent of assessment labels in any real application.
    """
    issue = _positive(issue, "issue time")
    start = _nonnegative(start, "target start")
    end = _nonnegative(end, "target end")
    verify_by = _nonnegative(verify_by, "verification deadline")
    alpha = _positive(alpha, "prior shape")
    beta = _positive(beta, "prior rate")
    c = _positive(c, "Omori c")
    if not isinstance(law, ObservationLaw):
        raise TypeError("forecast requires frozen ObservationLaw")
    if law.known_at >= issue:
        raise ValueError("observation law must be available strictly before issue")
    if not (issue <= start < end <= verify_by):
        raise ValueError("require issue <= target start < target end <= verification deadline")
    n = visible_count(reports, issue, law)
    future = reporting_exposure(start, end, verify_by, c, law.recovery, law.delays)
    physical = omori_exposure(start, end, c)
    histories = {
        "corrected": reporting_exposure(0, issue, issue, c, law.recovery, law.delays),
        "no_detection_correction": reporting_exposure(0, issue, issue, c, IDENTITY_RECOVERY, law.delays),
        "no_delay_correction": reporting_exposure(0, issue, issue, c, law.recovery, IMMEDIATE_DELAY),
        "complete_history": omori_exposure(0, issue, c),
    }
    if n and histories["corrected"] <= 0:
        raise ValueError("visible reports but zero modeled history exposure")
    if not 0 <= future <= physical * (1 + 1e-12):
        raise ValueError("reporting exposure inconsistent with physical exposure")
    result: dict[str, Forecast] = {}
    for name, history in histories.items():
        a, b = alpha + n, beta + history
        result[name] = Forecast(n, history, alpha, beta, a, b,
                               CountPrediction(a, b, future),
                               CountPrediction(a, b, physical), law.recovery.floor_active)
    return result
