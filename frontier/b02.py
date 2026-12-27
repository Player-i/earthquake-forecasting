"""A rupture-scale and migration correction to prior exceedance hazards."""

import numpy as np
from scipy.optimize import minimize


_LEVELS = np.array([3.95, 4.95, 5.95])
_TAIL = np.array([0.0, 1.0, 1.65])


def _features(frame, reference=None):
    def get(key):
        return np.asarray(frame[key], dtype=float)

    def hazard(prefix):
        probs = np.column_stack([get(prefix + str(k)) for k in (4, 5, 6)])
        return -np.log1p(-np.clip(probs, 1e-9, 1 - 1e-10))

    h = hazard("q")
    m = get("mag")
    peak = np.maximum(m, get("maxmag"))
    n = get("n3")
    radius = np.maximum(get("radius"), 1.)
    depth = np.maximum(get("depth"), 0.)
    common, tail, specific = [], [], []
    stats = []

    # Coefficients have unit normal priors. Scales below are prior SDs in
    # log hazard, per training SD with a floor for nearly constant inputs.
    def feature(x, scale, floor, slope=0.):
        if reference is None:
            center = np.mean(x, axis=0)
            spread = np.maximum(np.std(x, axis=0), floor)
        else:
            center, spread = reference[len(stats)]
        stats.append((center, spread))
        z = np.clip((x - center) / spread, -3.5, 3.5)
        if x.ndim == 2:
            specific.append(scale * z)
        else:
            common.append(scale * z)
            if slope:
                tail.append(slope * z)

    def rate(successes, total, parent, strength):
        return (successes + strength * parent) / (total + strength)

    # Partially pool the frequency of M4+ separately from the upper-tail
    # ratio. The latter is less sensitive to completeness right above M3.
    p4, p54, p4535 = .11, .1, .1
    for region, strength in (("netall", 500), ("wide", 120), ("local", 60)):
        p4 = rate(get(region+"4"), get(region+"3"), p4, strength)
        p54 = rate(get(region+"5"), get(region+"4"), p54, strength*.32)
        p4535 = rate(get(region+"45"), get(region+"35"), p4535, strength*.6)
        feature(np.log(p4), .042, .27, .019)
        feature(get(region+"avg"), .025, .15)
    tail_rate = .55*p54 + .45*p4535
    feature(np.log(tail_rate), .033, .22, .065)
    p35 = rate(get("local35"), get("local3"), np.sqrt(p4), 50)
    feature(np.log(p4) - 2*np.log(p35), .032, .18, .019)
    feature(np.log1p(get("local3")) - np.log1p(get("wide3")), .030, .8)
    for region in ("local", "wide", "netall"):
        trend = np.log((get(region+"30d") + 5) / (get(region+"3")*30/730 + 5))
        feature(trend, .026, .6)

    # Estimate the stationary count from occupied days as well as raw
    # counts, reducing the influence of past bursts. Compare it with the
    # recent pre-seed rate and the density of the observed sequence.
    history = {}
    for area in ("core", "near"):
        total = get(area+"730")
        month = get(area+"30")
        week = get(area+"7")
        days = get(area+"Days")
        equivalent = -732*np.log1p(-np.minimum(days, 731)/732)
        retention = np.sqrt(np.minimum(1., (equivalent+3)/(total+3)))
        quiet = (total - .75*month) * retention + .65
        local4 = rate(get(area+"4yr")*retention, total*retention, p4, 36)
        local54 = rate(get(area+"5yr"), get(area+"4yr"), tail_rate, 17)
        support = total/(total + 12)
        history[area] = quiet, local4, local54, support
        feature(np.log(quiet), .065 if area == "core" else .041, 1.0, .019)
        feature(np.log(retention), .037, .38)
        feature(np.log((month+2)/(quiet*30/730 + 2)), .046, .8)
        feature(np.log((week+1)/(month*7/30 + 1)), .032, .55)
        feature(np.log((get(area+"1")+1)/(week/7 + 1)), .027, .55)
        feature(np.log((get(area+"365")+4)/(.5*total+4)), .026, .42)
        feature(np.log1p(7/(get(area+"Last")+.2)), .034, .9)
        feature(np.log(local4/p4), .058, .23, .023)
        feature(np.log(local54/tail_rate), .025, .23, .047)
        feature(support*(get(area+"Max") - 3 - np.log10(total+1)), .037, .45, .032)

    core, core4, core54, cs = history["core"]
    near, near4, near54, ns = history["near"]
    feature(ns*(get("nearM3mean")-get("localavg")), .032, .12, .025)
    feature(np.log(core/near) - 1.5*np.log(radius/30), .042, .9)
    feature(np.log(near/(get("local3")+1)), .037, 1.0)
    expected = core*2/730
    excess = np.log((n+.35)/(expected+.35))
    feature(excess, .063, .95)
    feature(np.log((n+.5)/(get("core7")*2/7+.5)), .043, .9)
    feature((get("n4") - n*core4)/np.sqrt(1+n*core4), .037, .65, .035)
    feature((get("n35") - n*p35)/np.sqrt(1+n*p35), .029, .65, .028)

    # How much of each prior hazard could be supplied by the ambient rate?
    upper = .65*core54 + .35*near54
    bg4 = core*(.8*core4 + .2*near4)*7/730
    bg = bg4[:, None] * np.column_stack([np.ones_like(n), upper, upper**2])
    feature(np.log1p(np.minimum(bg/h, 20)), .105, .48)

    # Length increases roughly tenfold per two magnitude units. A small
    # location-error floor keeps unresolved ruptures from dominating.
    length = 3. + 10**np.clip(.5*(peak-4), -.5, 2.5)
    center = get("afRad")
    span = get("afSpan")
    many = (n-1)/(n+1)
    displacement = np.log1p(center/(length+span))
    reach = np.log1p(radius*get("radial")/length)
    spread = many*np.log1p(span/length)
    feature(reach, .068, .55, .032)
    feature(spread, .059, .42, .034)
    feature(displacement, .048, .55)
    feature(many*displacement, .046, .34, .024)
    feature(get("outer"), .041, .32)
    feature(get("peakr") - get("radial"), .031, .26)
    feature(reach*np.tanh((excess-1)/2), .045, .55)
    feature(np.log1p(near*(length/30)**1.5) - np.log(n), .036, 1.0)

    # Distinguish an off-plane cluster from the usual depth distribution.
    # Use smooth distances so tied, fixed reporting depths are unexceptional.
    afdepth = get("afDepth")
    vertical = np.log1p(np.abs(afdepth-depth)/(length+8))
    feature(np.log1p(depth/20), .042, .6, .029)
    feature(vertical, .052, .44, .024)
    feature(np.log1p(get("afSep")/(length+10)), .042, .48)
    feature(get("afFrac"), .043, .32)
    feature(vertical*displacement, .029, .52)
    for area, weight in (("core", cs), ("near", ns)):
        plane = get(area+"Depth")
        offset = np.log1p(np.abs(depth-plane)/18)
        transfer = offset - np.log1p(np.abs(afdepth-plane)/18)
        feature(weight*offset, .037, .4, .018)
        feature(weight*transfer, .036, .32)
        feature(weight*(get("afFrac")-get(area+"Frac")), .036, .27)

    # Outward propagation and growth in magnitude are more meaningful in
    # multi-event sequences. Distinguish migration from a single remote hit.
    motion = np.tanh(get("dr")*radius/(span+length))
    growth = np.tanh(get("drift"))
    feature(many*motion, .038, .26, .018)
    feature(many*growth, .031, .24, .019)
    feature(many*motion*growth, .029, .17)
    feature(many*motion*get("outer"), .029, .18)
    feature(many*(get("peakday")-1)*displacement, .028, .26)
    feature((get("recent")/n)*reach, .032, .42)
    feature(get("conc")*spread, .030, .23)

    # Conservative recalibration around the learned prior, including a
    # separate response to crossing a previously unreached magnitude.
    feature(np.log(h), .046, 1.)
    for prefix in ("et", "p"):
        feature(np.clip(np.log(hazard(prefix)/h), -3, 3), .03, .5)
    distance = _LEVELS - peak[:, None]
    feature((distance > 0).astype(float), .04, .42)
    feature(np.tanh(distance), .035, .42)
    feature(np.log1p(n), .039, .85, .026)
    feature(peak-m, .033, .48, .025)
    common.append(np.full_like(n, .115))
    tail.append(np.full_like(n, .085))
    for i in range(10):
        common.append(.075*(get("net") == i))
        tail.append(.048*(get("net") == i))
    return (np.column_stack(common), np.column_stack(tail),
            np.stack(specific, axis=2), h, distance, stats)


def _shift(beta, x, t, z):
    a, b = x.shape[1], x.shape[1] + t.shape[1]
    level = np.einsum("ij,j->i", x, beta[:a])
    slope = np.einsum("ij,j->i", t, beta[a:b])
    return (level[:, None] + slope[:, None]*_TAIL +
            np.einsum("ijk,k->ij", z, beta[b:]))


def predict(train, y, test):
    """Return nested week-ahead probabilities for M4+, M5+, M6+."""
    if len(test) == 0:
        return np.empty((0, 3))
    if len(train) == 0:
        q = np.asarray(test[["q4", "q5", "q6"]], dtype=float)
        return np.minimum.accumulate(np.clip(q, 1e-9, 1-1e-10), axis=1)
    x, t, z, h, distance, stats = _features(train)
    event = np.asarray(y)[:, None] >= _LEVELS
    weights = np.where(distance > 0, 1., .72)

    def objective(beta):
        # Bernoulli log loss with complementary log-log link and offset.
        delta = _shift(beta, x, t, z)
        hazard = h*np.exp(np.minimum(delta, 25.))
        p = -np.expm1(-hazard)
        loss = np.where(event, -np.log(p), hazard)
        score = weights*np.where(event, -hazard*np.exp(-hazard)/p, hazard)
        gradient = np.concatenate([
            np.einsum("ij,i->j", x, score.sum(axis=1)),
            np.einsum("ij,i->j", t, (score*_TAIL).sum(axis=1)),
            np.einsum("ijk,ij->k", z, score)])
        return (np.sum(loss*weights) + .5*np.sum(beta**2), gradient + beta)

    size = x.shape[1] + t.shape[1] + z.shape[2]
    fit = minimize(objective, np.zeros(size), method="L-BFGS-B", jac=True,
                   options={"maxiter": 45, "ftol": 1e-9})
    xt, tt, zt, ht, _, _ = _features(test, stats)
    delta = _shift(fit.x, xt, tt, zt)
    corrected = ht*np.exp(1.45*np.tanh(.88*delta/1.45))
    result = np.clip(-np.expm1(-corrected), 1e-9, 1-1e-10)
    return np.minimum.accumulate(result, axis=1)
