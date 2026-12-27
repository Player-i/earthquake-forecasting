"""Discounted Gamma-Poisson calibration of a fixed intensity mixture."""

import math


def predict(history, ctx):
    v_weight = 0.85
    e_weight = 1.0 - v_weight
    rate = max(0.0, ctx["rate"])
    # A mean-one prior worth at least 24 events or three training months.
    prior = max(24.0, 3.0 * rate)
    count = exposure = 0.0
    for n, v, e, days in zip(
        history["n"], history["v"], history["e"], history["days"]
    ):
        # Retain evidence longer in sparse periods. The two-year activity
        # estimate changes slowly and uses only blocks preceding this one.
        half_life = 6.0 + 18.0 / (1.0 + rate / 4.0)
        months = days / 30.0
        discount = 0.5 ** (months / half_life)
        count = discount * count + n
        exposure = discount * exposure + v_weight * v + e_weight * e
        if months > 0.0:
            rate += -math.expm1(-months / 24.0) * (n / months - rate)

    scale = (prior + count) / (prior + exposure)
    scale = min(1.6, max(0.55, scale))
    return float(v_weight * scale), float(e_weight * scale)
