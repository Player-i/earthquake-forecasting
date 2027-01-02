"""Independent Decimal check of integrated marked Poisson score.

A Poisson total count and conditional multinomial allocation imply the
same joint likelihood as a product of independent Poisson cell counts.
This verifier implements the former decomposition, not the primary
direct floating-point cell likelihood. No event IDs, daily values,
forecast probabilities or spatial cells are written to output.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from decimal import Decimal, localcontext, InvalidOperation
from math import isclose
from numbers import Integral
from typing import Any


D = Decimal


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _dec(value: Any) -> Decimal:
    try:
        v = D(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("invalid decimal input") from None
    _need(v.is_finite(), "nonfinite decimal input")
    return v


def _spatial_key(key: Any) -> Any:
    # Standard mark key: (longitude/latitude (or one spatial ID), magnitude).
    # Three-component tuples naturally represent (lon, lat, magnitude).
    # Explicit spatial_key is recommended for nonstandard native keys.
    return key[:-1] if isinstance(key, tuple) and len(key) >= 3 else key


def compute(arms: Mapping, daily_counts, common_lambda, *,
            spatial_key=None, baseline: str = "baseline") -> dict:
    """Return aggregate Decimal-derived scores and paired arm contrasts.

    arms: names to mappings of native space/magnitude keys -> probabilities.
    All arms must have the same keys and probabilities summing to one
    (within numerical normalization tolerance).
    daily_counts: explicit sequence of sparse count maps including quiet
    days, or mapping day key -> sparse count map.
    common_lambda: positive daily Poisson mean (scalar, aligned iterable,
    or mapping by day key).
    spatial_key: function of native key returning just the spatial cell.
    Default expects a >=3-component tuple with magnitude in the last item;
    a non-tuple or <=2-component key is treated as already spatial only.
    All results contain aggregates only, not raw observations or probabilities.
    """
    _need(isinstance(arms, Mapping) and baseline in arms and len(arms) >= 2,
          "baseline and at least one comparison arm are required")
    if isinstance(daily_counts, Mapping):
        days = list(daily_counts)
        counts = [daily_counts[day] for day in days]
    else:
        counts = list(daily_counts)
        days = list(range(len(counts)))
    _need(len(days) > 0, "empty assessment calendar")
    if isinstance(common_lambda, Mapping):
        _need(set(common_lambda) == set(days), "daily intensity calendar mismatch")
        means = [_dec(common_lambda[day]) for day in days]
    else:
        try:
            if isinstance(common_lambda, (str, bytes)):
                raise TypeError
            seq = iter(common_lambda)
        except TypeError:
            rate = _dec(common_lambda)
            means = [rate] * len(days)
        else:
            means = [_dec(v) for v in seq]
            _need(len(means) == len(days), "daily intensity length mismatch")
    _need(all(v > 0 for v in means), "daily Poisson means must be positive")
    sk = spatial_key or _spatial_key
    keys = set(arms[baseline])
    _need(bool(keys), "empty forecast domain")
    totals = []
    day_counts = []
    day_spatial = []
    for row in counts:
        _need(isinstance(row, Mapping), "counts must be sparse mappings")
        copied = {}
        projected = defaultdict(int)
        for k, v in row.items():
            _need(k in keys and isinstance(v, Integral) and not isinstance(v, bool)
                  and v >= 0, "invalid target count or out-of-domain key")
            if v:
                copied[k] = int(v)
                projected[sk(k)] += int(v)
        totals.append(sum(copied.values()))
        day_counts.append(copied)
        day_spatial.append(projected)
    n = sum(totals)
    with localcontext() as ctx:
        ctx.prec = 60
        logfact_cache = {0: D(0), 1: D(0)}

        def lf(k: int) -> Decimal:
            if k not in logfact_cache:
                logfact_cache[k] = sum((D(i).ln() for i in range(2, k + 1)), D(0))
            return logfact_cache[k]

        # Total-count log likelihood, including quiet days / full exposure.
        count_logs = [D(k) * mu.ln() - mu - lf(k)
                      for k, mu in zip(totals, means)]
        common_count = sum(count_logs, D(0))
        scores: dict[str, dict[str, Decimal]] = {}
        for name, p in arms.items():
            _need(isinstance(p, Mapping) and set(p) == keys, "arm domain mismatch")
            vals = {k: _dec(v) for k, v in p.items()}
            _need(all(v >= 0 for v in vals.values()), "negative forecast probability")
            mass = sum(vals.values(), D(0))
            _need(mass > 0 and abs(mass - D(1)) <= D("1e-10"),
                  "forecast probabilities do not sum to one")
            # Decimal renormalization removes only conversion/rounding error,
            # not scientific mass; all arms are already unit-normalized.
            spatial = defaultdict(Decimal)
            for k, v in vals.items():
                spatial[sk(k)] += v
            joint = D(0)
            sp = D(0)
            ln_mass = mass.ln()
            for k, count_log, marks, locations in zip(
                    totals, count_logs, day_counts, day_spatial):
                conditional_joint = lf(k)
                for key, cnt in marks.items():
                    v = vals[key]
                    _need(v > 0, "occupied zero-probability forecast cell")
                    conditional_joint += D(cnt) * (v.ln() - ln_mass) - lf(cnt)
                conditional_sp = lf(k)
                for key, cnt in locations.items():
                    v = spatial[key]
                    _need(v > 0, "occupied zero-probability spatial cell")
                    conditional_sp += D(cnt) * (v.ln() - ln_mass) - lf(cnt)
                joint += count_log + conditional_joint
                sp += count_log + conditional_sp
            scores[name] = {"joint": joint, "count": common_count,
                            "spatial": sp, "conditional_magnitude": joint - sp}
        contrasts = {}
        for name, score in scores.items():
            if name == baseline:
                continue
            delta = {f"delta_{metric}": score[metric] - scores[baseline][metric]
                     for metric in score}
            gain = (delta["delta_joint"] / n).exp() if n else None
            contrasts[name] = {k: float(v) for k, v in delta.items()}
            contrasts[name]["gain_per_event"] = float(gain) if gain is not None else None
        return {"events": n, "days": len(days), "common_expected_count": float(sum(means, D(0))),
                "arms": {name: {k: float(v) for k, v in score.items()}
                         for name, score in scores.items()},
                "contrasts": contrasts}


def verify(expected: Mapping, arms: Mapping, daily_counts, common_lambda, *,
           spatial_key=None, baseline: str = "baseline",
           atol: float = 5e-8, rtol: float = 2e-11) -> dict:
    """Compare aggregate primary output to independent decomposition.

    expected must include fields returned by compute; extra primary fields
    (e.g. confidence interval) are allowed. Report only verification status
    and maximum absolute numerical discrepancy, not daily rows.
    """
    actual = compute(arms, daily_counts, common_lambda,
                     spatial_key=spatial_key, baseline=baseline)
    err = 0.0

    def check(want, got):
        nonlocal err
        if isinstance(got, Mapping):
            _need(isinstance(want, Mapping) and all(k in want for k in got),
                  "primary aggregate schema mismatch")
            for k in got:
                check(want[k], got[k])
        elif got is None:
            _need(want is None, "undefined gain mismatch")
        elif isinstance(got, int):
            _need(want == got, "count/calendar aggregate mismatch")
        else:
            try:
                value = float(want)
            except (ValueError, TypeError):
                raise ValueError("primary aggregate is not numeric") from None
            err = max(err, abs(value - got))
            _need(isclose(value, got, abs_tol=atol, rel_tol=rtol),
                  "independent Decimal aggregate mismatch")
    check(expected, actual)
    return {"verified": True, "max_absolute_error": err,
            "method": "Poisson total + conditional multinomial (Decimal)"}
