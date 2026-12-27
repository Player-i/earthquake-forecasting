"""Tilt M4+ odds by detection-adjusted marks and absolute M4+ productivity."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    mag, mc, n, m, age = x[["mag", "mcat", "n3", "n4", "age"]].to_numpy(float).T
    mc = np.where(np.isfinite(mc), mc, 3.0)

    # Estimate the recorded M4+ share under b=1 and smooth detection.
    # Beta prior with ten reports, centered at the catalog-specific share.
    d3 = np.arctan(10.0 ** (mc - 3))
    d4 = np.arctan(10.0 ** (mc - 4))
    share = d4 / d3
    marks = (m + 10 * share) / ((n + 10) * share)

    # Båth's gap and Omori exposure give the expected recorded M4+ count.
    # A unit-mean exponential productivity prior adds one virtual event.
    exposure = np.log1p(age / 0.01) / np.log1p(365 / 0.01)
    expected = exposure * 10.0 ** (mag - 5.2) * d4 / 10.0 ** (mc - 4)
    productivity = (1 + m) / (1 + expected)

    # When small reports are scarce, shift from mark evidence toward
    # repeated M4+ reports. Retain half the incumbent log-odds weight.
    weight = share * m / (1 + m)
    factor = np.sqrt(marks ** (1 - weight) * productivity ** weight)
    return combine(small, big * factor / (1 - big + big * factor))
