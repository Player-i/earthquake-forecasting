"""Cross-check each day-19 probability by direct quadrature in mixture fraction."""
from pathlib import Path
import sys
import math
import pandas as pd
import numpy as np
from scipy.special import logsumexp, roots_jacobi

from .cohort import DEST
from .model import predict
from .replay import inputs


def independent(times, n4, d, s, mc):
    # After absorbing integrated exposure into Gamma rates, transform
    # their standardized intensities to total and fraction. The Gamma
    # total cancels in ratios and the fraction is Beta(0.25, 0.1).
    n = len(times)
    nodes, weights = roots_jacobi(n//2+1, -.9, -.75)
    x = (nodes+1)/2
    power = 1/(np.asarray(times)+.05)

    def log_integral(q):
        r = 2 + math.log((d+.05)/.05) + q*math.log((s+7.05)/(s+.05))
        h = 35 + d + 7*q
        rates = np.outer(x/r, power) + (1-x[:,None])/h
        return logsumexp(np.log(weights)+np.log(rates).sum(axis=1)) - .25*math.log(r) - .1*math.log(h)

    fraction = (n4+.1+10.**np.clip(mc-4,-1,0))/(n+2)
    z = log_integral(0)
    return np.array([-math.expm1(log_integral(q)-z) for q in (1, fraction)])


def run(work):
    meta = pd.read_csv(DEST/"manifest.csv")
    errors = []
    for r in meta[meta.status=="ok"].itertuples():
        args = inputs(r, work/"raw")
        errors.extend(abs(independent(*args)-predict(*args)["persistent"]))
    np.testing.assert_allclose(errors, 0, atol=1e-9, rtol=0)
    print(len(errors), "probabilities checked. Max absolute error", max(errors))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
