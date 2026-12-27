"""Pooled conditional temporal ETAS for a 7-day M4+ target.

Time is in days from the mainshock. The model is local to each supplied
catalogue aperture. Each history through day 2 is given, including the seed.
Only the subsequent point processes in training enter the likelihood.
"""
import numpy as np
from scipy.optimize import minimize

ISSUE, WEEK, TARGET, CAP = 2., 7., 3.95, 7.5
LN10 = np.log(10.)
PAIR_BUDGET = 800_000
STEPS, GAP_STEPS = 1536, 96
MAX_GAP = .043
NODES, WEIGHTS = np.polynomial.legendre.leggauss(32)


def _marks(cut, b):
    """Gutenberg-Richter law of capped marks split at the target threshold."""
    beta = b * LN10
    def part(lo, hi):
        x = lo + (hi-lo) * (1+NODES)/2
        return x, WEIGHTS * (hi-lo)/2 * beta * np.exp(-beta*x)

    small, ws = part(0., TARGET-cut)
    big, wb = part(TARGET-cut, CAP-cut)
    # The unbounded tail has constant productivity beyond CAP.
    return (LN10*np.r_[small, big, CAP-cut],
            np.r_[ws, wb, np.exp(-beta*(CAP-cut))])


def _productivity(x, marks, alpha, n):
    """Expected number of direct descendants, and log derivative in alpha."""
    v, w = marks
    u = w * np.exp(alpha*v)
    return n*np.exp(alpha*x)/u.sum(), x - (u*v).sum()/u.sum()


def _history(row):
    obs = np.asarray(row["obs"], float).reshape(-1, 2)
    if np.any((obs[:, 0] <= 0) | (obs[:, 0] > ISSUE)):
        raise ValueError("ETAS observation outside (0, 2] days")
    return np.vstack(([0., row["mag"]], obs))


def _prepare(train, cut, budget=PAIR_BUDGET):
    """Retain all parents and exposure, stratify child terms if needed."""
    sequences = []
    for row in train:
        h = _history(row)
        a = np.asarray(row["after"], float).reshape(-1, 2)
        a = a[np.argsort(a[:, 0], kind="stable")]
        end = row["start"] + WEEK
        if np.any((a[:, 0] <= ISSUE) | (a[:, 0] >= end)):
            raise ValueError("Training event outside likelihood interval")
        # Rounded ties share the same left-limit conditional intensity.
        count = len(h) + np.searchsorted(a[:, 0], a[:, 0], side="left")
        sequences.append((np.vstack((h, a)), end, a, count))

    sizes = np.array([len(s[2]) for s in sequences])
    costs = np.array([s[3].sum() for s in sequences])
    # Preserve short histories first. In long ones, sample a single child
    # per contiguous event-index stratum, with inverse inclusion weights.
    keep = sizes.copy()
    if costs.sum() > budget:
        mean = costs / np.maximum(sizes, 1)
        lo, hi = 0., mean.max()
        for _ in range(40):
            mid = (lo+hi)/2
            if (np.minimum(mid, mean)*sizes).sum() > budget:
                hi = mid
            else:
                lo = mid
        keep = np.minimum(sizes, np.maximum(1, (lo*sizes/np.maximum(mean, 1)).astype(int)))

    rng = np.random.default_rng(18371)
    parents, lags, indices, weights, counts = [], [], [], [], []
    offset = 0
    exposure = 0.
    excess = 0.
    for (events, end, a, count), k in zip(sequences, keep):
        t, m = events.T
        x = LN10 * (np.minimum(m, CAP)-cut)
        parents.append(np.column_stack((np.maximum(ISSUE-t, 0.), end-t, x)))
        exposure += end-ISSUE
        excess += (a[:, 1]-cut).sum()
        if k:
            edges = np.arange(k+1) * len(a) // k
            ix = (np.arange(k) if k == len(a) else
                  rng.integers(edges[:-1], edges[1:]))
            cnt = count[ix]
            local = np.arange(cnt.sum()) - np.repeat(cnt.cumsum()-cnt, cnt)
            indices.append(offset+local)
            lags.append(np.repeat(a[ix, 0], cnt)-t[local])
            counts.append(cnt)
            weights.append(np.diff(edges))
        offset += len(t)

    total = int(sizes.sum())
    b = float(np.clip(total/(max(excess, 1e-10)*LN10), .4, 2.)) if total else 1.
    def join(values, dtype):
        return np.concatenate(values).astype(dtype, copy=False) if values else np.empty(0, dtype)
    data = (np.vstack(parents).T, exposure, join(lags, float), join(indices, int),
            join(counts, int), join(weights, float), _marks(cut, b))
    details = dict(b=b, events=total, sampled_events=int(keep.sum()),
                   pairs_total=int(costs.sum()), pairs_used=len(data[2]),
                   sequences_sampled=int((keep < sizes).sum()))
    return data, details


def _unpack(theta):
    return np.exp(theta[0]), np.exp(theta[1]), theta[2], np.exp(theta[3]), np.exp(theta[4])


def _loss(theta, data):
    """Negative conditional time log likelihood and analytic gradient.

    mu is immigrants/day, n is the mean branching ratio, c the Omori
    offset and q = p-1. g(t)=q/c (1+t/c)^(-1-q), normalized to mass 1.
    """
    (start, end, x), exposure, lag, parent, count, weight, marks = data
    mu, n, alpha, c, q = _unpack(theta)
    k, da = _productivity(x, marks, alpha, n)
    ls, le = np.log1p(start/c), np.log1p(end/c)
    rs, re = np.exp(-q*ls), np.exp(-q*le)
    integ = k*(rs-re)
    grad = np.array([mu*exposure, integ.sum(), (integ*da).sum(),
                     (k*q*(rs*start/(start+c)-re*end/(end+c))).sum(),
                     (k*q*(re*le-rs*ls)).sum()])
    loss = mu*exposure + integ.sum()
    if count.size:
        ell = np.log1p(lag/c)
        trig = k[parent]*(q/c)*np.exp(-(1+q)*ell)
        rate = mu+np.add.reduceat(trig, count.cumsum()-count)
        loss -= (weight*np.log(rate)).sum()
        inv = weight/rate
        z = trig*np.repeat(inv, count)
        grad -= [mu*inv.sum(), z.sum(), (z*da[parent]).sum(),
                 (z*((1+q)*lag/(lag+c)-1)).sum(), (z*(1-q*ell)).sum()]
    return loss, grad


def _fit(train, cut):
    data, info = _prepare(train, cut)
    initial = [np.log(.03), np.log(.65), .75, np.log(.03), np.log(.15)]
    bounds = [np.log([1e-7, 100]), np.log([.001, .99]), (0., 1.3),
              np.log([.0002, 1.]), np.log([.03, 1.])]
    res = minimize(_loss, initial, args=(data,), method="L-BFGS-B",
                   jac=True, bounds=bounds, options={"ftol": 1e-10, "maxiter": 150})
    if not np.isfinite(res.fun):
        raise ArithmeticError("Nonfinite ETAS likelihood")
    mu, n, alpha, c, q = map(float, _unpack(res.x))
    info.update(mu=mu, n=n, alpha=alpha, c=c, p=1+q,
                converged=bool(res.success), message=str(res.message),
                iterations=int(res.nit), conditional_time_nll=float(res.fun))
    return info


def _survival_grid(info, cut, steps=STEPS, gap_steps=GAP_STEPS):
    """Branching recursion, working backwards from the end of the week.

    z(r) is the probability a random event born r days before the end
    produces a hit, including itself. Its offspring with successful
    subtrees are Poisson with mean k(m)*(g*z)(r). An in-week birth with
    m >= TARGET is itself a hit. A gap birth must succeed via offspring.
    Use midpoint values of z and exact Omori mass on each lag interval.
    """
    c, q = info["c"], info["p"]-1
    marks = _marks(cut, info["b"])
    k, _ = _productivity(marks[0], marks, info["alpha"], info["n"])
    w = marks[1]
    def cdf(t):
        return -np.expm1(-q*np.log1p(t/c))

    def solve(edges, base, size, direct):
        h = np.diff(cdf(np.r_[0., (edges[1:]+edges[:-1])/2]))
        z = np.full(len(h), direct)
        # The Lipschitz constant is at most E[k]=n <= .99, including
        # when the fitted kernel is nearly instantaneous.
        for _ in range(2600):
            intensity = base + np.convolve(h, z)[:len(z)]
            hit = -np.expm1(-intensity[:, None]*k[:size])
            new = direct+(hit*w[:size]).sum(axis=1)
            if np.max(np.abs(new-z)) < 1e-11:
                return new
            z = new
        raise ArithmeticError("ETAS survival recursion failed to converge")

    week = np.linspace(0., WEEK, steps+1)
    gap = np.linspace(0., MAX_GAP, gap_steps+1)
    z = solve(week, 0., len(NODES), w[len(NODES):].sum())
    # A gap parent may have direct offspring anywhere in the week.
    mid = (gap[1:]+gap[:-1])/2
    base = (np.diff(cdf(mid[:, None]+week))*z[::-1]).sum(axis=1)
    zg = solve(gap, base, len(k), 0.)
    return week, z, gap, zg


def _predict(test, cut, info, steps=STEPS, gap_steps=GAP_STEPS):
    week, z, gap, zg = _survival_grid(info, cut, steps, gap_steps)
    c, q = info["c"], info["p"]-1
    marks = _marks(cut, info["b"])
    prob = np.empty(len(test))
    for j, row in enumerate(test):
        delay = row["start"]-ISSUE
        if not 0. <= delay <= MAX_GAP:
            raise ValueError("Weekly start outside ETAS gap grid")
        # Chronological bins beginning at day 2. Truncate the earliest
        # gap bin to the actual delay, so no probability leaks across day 2.
        ng = np.searchsorted(gap, delay)
        edges = np.r_[0., delay-gap[ng-1:0:-1], delay+week] if ng else week
        hit = np.r_[zg[:ng][::-1], z[::-1]]
        t, mag = _history(row).T
        x = LN10*(np.minimum(mag, CAP)-cut)
        k, _ = _productivity(x, marks, info["alpha"], info["n"])
        rate = info["mu"]*(hit*np.diff(edges)).sum()
        # Integrate independent immigrant and historical offspring
        # processes against the probability that each subtree succeeds.
        for i in range(0, len(k), 256):
            lag = ISSUE-t[i:i+256, None]+edges
            survival = np.exp(-q*np.log1p(lag/c))
            mass = survival[:, :-1]-survival[:, 1:]
            rate += (k[i:i+256]*(mass*hit).sum(axis=1)).sum()
        prob[j] = -np.expm1(-rate)
    return prob


def forecast(train, test, cut):
    """Fit on train only, return per-row P(M>=3.95 in week) and diagnostics."""
    if not train or not np.isfinite(cut) or cut > TARGET:
        raise ValueError("Expected nonempty training and cut <= 3.95")
    info = _fit(train, cut)
    info.update(cut=float(cut), productivity_cap=CAP, target_mag=TARGET,
                week_bins=STEPS, gap_bins=GAP_STEPS, gap_grid_days=MAX_GAP,
                mark_quadrature_nodes_per_interval=len(NODES),
                fit="Conditional days (2, start+7). Continuous GR b from all "
                    "post-issue training marks, bounded [0.4, 2].",
                pair_budget=PAIR_BUDGET,
                sampling="Above pair budget, sample child log rates by event-index "
                         "stratum, seeded 18371. Full parent sets and exact compensators.",
                survival="Midpoint branching recursion with exact Omori bin masses "
                         "and partial first gap bin. Independent temporal apertures.")
    return _predict(test, cut, info), info
