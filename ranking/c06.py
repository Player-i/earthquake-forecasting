"""Shared correction from rescaled waiting times and local excitation."""
import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


def _features(df):
    def x(key):
        return np.asarray(df[key], dtype=float)

    n, last, mag = x("n3"), x("last"), x("mag")
    # Reference exposure on [0, 2]: uniform immigrants plus Omori offspring.
    # Downweight historic swarms by taking a geometric mean with active days.
    base = np.sqrt((x("coreDays") + 1) * (x("core730") + 1)) / 365
    base += x("core30") / 30 + x("core1") / 3
    seed = 0.1 * 10 ** (0.8 * (mag - 3))
    w = seed / (seed + base + 0.04)
    c = 0.06
    a, b = w / np.log1p(2 / c), (1 - w) / 2

    def clock(t):
        return np.clip(a * np.log1p(np.maximum(t, 0) / c) + b * t, 0, 1)

    # Conditional on n, the reference spacings are uniform order spacings.
    # Score both the right-censored interval and the last completed interval.
    end = clock(last)
    quiet = np.log1p(-n * np.log(end.clip(1e-8)))
    gap = end - clock(last - x("lastGap"))
    fast = -np.log(0.04 + n * gap)
    # Approximate expected number of pairs within minGap, including the seed.
    density2 = 2 * b * (b + w) + a**2 * (1 / c - 1 / (2 + c))
    pairs = n * (a / c + b + (n - 1) * density2) * x("minGap")
    burst = -np.log(0.04 + pairs)
    late = (x("last6") - n * (1 - clock(1.75))) / np.sqrt(1 + x("last6"))
    second = (n * clock(1) - x("d1")) / np.sqrt(1 + n - x("d1"))

    # Was the latest arrival concentrated in an already excited patch?
    jump = np.log1p(x("lastStep") / 5)
    close = np.log1p(x("meanStep") / 5) - jump
    prior = np.log1p(10 * x("historyStress"))
    here = np.log1p(10 * x("stress"))
    old = np.log1p(10 ** (0.8 * (x("nearMax") - 3)) / (1 + x("oldMaxAge")))
    # Recover the final mark exactly for one or two events or a known peak.
    mark = np.clip(x("avgmag") + x("drift") / 2, x("minmag"), x("maxmag"))
    mark = np.where(last == x("peakday"), x("maxmag"), mark)
    fresh = np.exp((last - 2) / 0.5)
    return np.column_stack([
        quiet, fast, burst, burst * (quiet - 0.65), np.log1p(x("waitingCV")),
        late, second, jump, close, close * fast, prior, here, old,
        (here - prior) * fresh, (mark - 3.45) * fresh, mark - x("avgmag"),
        np.log1p(n), np.log1p(base), w,
    ])


def predict(train, y, test):
    X, T = _features(train), _features(test)
    levels = np.arange(4, 7) - 0.05
    cols = ["r4", "r5", "r6"]
    r = train[cols].to_numpy(float).clip(1e-7, 1 - 1e-7)
    p = test[cols].to_numpy(float).clip(1e-7, 1 - 1e-7)
    _, region = np.unique(train["net"], return_inverse=True)
    observed = np.maximum(train["mag"], train["maxmag"]).to_numpy()
    future = np.maximum(test["mag"], test["maxmag"]).to_numpy()
    info = r * (1 - r)
    # One regularized Fisher step. Profile out network intercepts separately
    # for each threshold and crossing status, keeping only within-area signal.
    H = np.zeros((X.shape[1], X.shape[1]))
    score = np.zeros(X.shape[1])
    centers = np.zeros((3, 2, X.shape[1]))
    for j, k in enumerate(levels):
        for first in (0, 1):
            use = (observed < k) == first
            W, A, g = info[use, j], X[use], region[use]
            if not len(g):
                continue
            total = np.bincount(g, weights=W)
            sums = np.column_stack([np.bincount(g, weights=W * v) for v in A.T])
            centers[j, first] = sums.sum(axis=0) / W.sum()
            Z = A - (sums / total.clip(1e-12)[:, None])[g]
            residual = (y[use] >= k) - r[use, j]
            weight = 1 if first else 0.45
            score += weight * np.einsum("ij,i->j", Z, residual)
            H += weight * np.einsum("ij,ik->jk", Z, Z * W[:, None])
    mass = np.maximum(observed[:, None] < levels, 0.45) * info
    variance = np.diag(H) / max(mass.sum(), 1)
    beta = solve(H + np.diag(550 * variance + 1), score, assume_a="pos")
    shift = np.einsum("ij,j->i", T, beta)[:, None]
    center = np.einsum("ijk,k->ij", centers, beta)
    delta = shift - center[np.arange(3), (future[:, None] < levels).astype(int)]
    out = expit(logit(p) + np.clip(delta, -0.5, 0.5))
    return np.minimum.accumulate(out, axis=1)
