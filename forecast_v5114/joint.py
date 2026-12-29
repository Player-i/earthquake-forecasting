"""Single-parent shared-Gamma joint native-cell counts, synthetic prototype.

Relative time is days from one parent at origin zero. Productivity is a
regional (finite-mask) Gamma random variable, NOT whole-plane intensity.
Anisotropic masses are conditionalized on that same finite mask; the
Gamma-Poisson observation exposure applies identically across cells.
No real catalog loading, training, issue authentication or ETAS sum.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from operator import index
from typing import Iterable

import numpy as np

from forecast_v5113.completeness import CountPrediction, forecast_arms
from forecast_v5113.geometry import masses_on_mask

ARM_MAP = {
    "baseline": ("complete_history", "isotropic"),
    "geometry_only": ("complete_history", "aligned"),
    "completeness_only": ("corrected", "isotropic"),
    "joint": ("corrected", "aligned"),
    "rotation": ("corrected", "rotated"),
}

# All validated counts can be represented exactly by float64 before any
# numerical likelihood calculation. Python integers avoid int64 sum wrap.
MAX_COUNT = (1 << 53) - 1


def validated_counts(counts: Iterable[int], cells: int) -> tuple[int, ...]:
    out = []
    for v in counts:
        if isinstance(v, (bool, np.bool_)):
            raise ValueError("counts must be nonnegative integers")
        try:
            n = index(v)
        except TypeError as exc:
            raise ValueError("counts must be nonnegative integers") from exc
        if not 0 <= n <= MAX_COUNT:
            raise ValueError("count outside exact representable range")
        out.append(n)
    if len(out) != cells or sum(out) > MAX_COUNT:
        raise ValueError("invalid native cell count vector or total")
    return tuple(out)


def conditional_spatial_probabilities(parent, cells, history, issue, q):
    """Freeze one known parent orientation using strictly earlier context.

    An unavailable parent is invalid rather than silently producing a rate.
    Geometry's causal_shape ignores unavailable context and rejects conflicting
    eligible identities. Caller owns authentic as-of version reconstruction.
    """
    if (not math.isfinite(issue) or not math.isfinite(parent.available)
            or not parent.available < issue or parent.origin != 0
            or parent.available < parent.origin or not issue > 0):
        raise ValueError("parent must be strictly known before issue, origin zero")
    masses = masses_on_mask(parent, cells, history, q=q)
    result = {}
    for name, vector in masses.items():
        total = math.fsum(vector)
        if not 0 < total <= 1 + 1e-6:
            raise ValueError("invalid geometry mask mass")
        result[name] = tuple(float(v / total) for v in vector)
    return result


@dataclass(frozen=True)
class JointPrediction:
    count: CountPrediction
    probability: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.count, CountPrediction):
            raise ValueError("expected shared Gamma-Poisson count")
        p = tuple(float(v) for v in self.probability)
        if (not p or not all(math.isfinite(v) and 0 < v <= 1 for v in p)
                or not math.isclose(math.fsum(p), 1, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("invalid conditional spatial probabilities")
        object.__setattr__(self, "probability", p)

    @property
    def regional_mean(self) -> float:
        return self.count.mean

    @property
    def cell_means(self) -> tuple[float, ...]:
        return tuple(self.count.mean * p for p in self.probability)

    def log_probability(self, counts: Iterable[int]) -> float:
        """Count NB(total) + multinomial allocation, including zero cells."""
        y = validated_counts(counts, len(self.probability))
        n = sum(y)
        ll = self.count.log_probability(n)
        if n == 0 or ll == -math.inf:
            return ll
        allocation = math.fsum((math.lgamma(n + 1),
            *(-math.lgamma(v + 1) for v in y),
            *(v * math.log(p) for v, p in zip(y, self.probability) if v)))
        ans = math.fsum((ll, allocation))
        if not math.isfinite(ans):
            raise ArithmeticError("nonfinite joint score")
        return ans

    def independent_log_probability(self, counts: Iterable[int]) -> float:
        """Direct integral of all cells conditional on one latent productivity.

        Integrate Gamma(a,b) density times product Poisson(A*F*p_j).
        No call to NB or multinomial, and independent floating arithmetic.
        """
        y = validated_counts(counts, len(self.probability))
        a, b, exposure = self.count.shape, self.count.rate, self.count.exposure
        n = sum(y)
        if exposure == 0:
            return 0.0 if n == 0 else -math.inf
        denominator = b + exposure
        if not math.isfinite(denominator):
            raise ArithmeticError("nonfinite direct integral denominator")
        terms = [math.lgamma(a + n), -math.lgamma(a), a * math.log(b),
                 -(a + n) * math.log(denominator)]
        terms.extend(v * (math.log(exposure) + math.log(p)) - math.lgamma(v + 1)
                     for v, p in zip(y, self.probability) if v)
        ans = math.fsum(terms)
        if not math.isfinite(ans):
            raise ArithmeticError("nonfinite direct integrated score")
        return ans


def joint_arms(reports, spatial, issue, start, end, verify_by, law, *,
               alpha=8.0, beta=2.0, c=0.05):
    """Use identical observed reports and reported target exposure in all arms."""
    if set(spatial) != {"isotropic", "aligned", "rotated"}:
        raise ValueError("missing matched geometry arms")
    if len({len(v) for v in spatial.values()}) != 1:
        raise ValueError("geometry arms do not match cells")
    counts = forecast_arms(reports, issue, start, end, verify_by, law,
                           alpha=alpha, beta=beta, c=c)
    result = {name: JointPrediction(counts[cn].reported, spatial[sp])
              for name, (cn, sp) in ARM_MAP.items()}
    if len({v.count.exposure for v in result.values()}) != 1:
        raise ArithmeticError("reported target exposure not matched")
    return result
