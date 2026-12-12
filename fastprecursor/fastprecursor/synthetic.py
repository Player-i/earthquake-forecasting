"""Synthetic GPS data shaped like the paper's dataset, for testing and benchmarking.

Each station series gets: a reference offset and a plate-motion trend, white noise,
a station random walk, a random walk shared by all stations of the same event
(common-mode noise), and gaps (short dropouts and multi-day outages). Optionally a
small exponential precursor is injected before each event along g, so the real-event
stack has something to find.
"""
from __future__ import annotations

import numpy as np

from .core import StackProblem, WINDOW_48H

EPOCHS_PER_DAY = 288


def make_problem(n_events=90, n_series=3026, n_epochs=180 * EPOCHS_PER_DAY, window=WINDOW_48H,
                 seed=0, white_mm=3.0, station_rw_mm_per_day=0.3, common_rw_mm_per_day=1.0,
                 gaps_per_day=0.05, precursor_mm=0.0, precursor_tau_epochs=15.6,
                 dtype=np.float32):
    """Return (problem, event_ends). event_ends[e] is the window end (origin epoch) of event e."""
    rng = np.random.default_rng(seed)
    T = n_epochs

    # stations per event: uneven, like the real data (one event can have hundreds)
    sizes = rng.multinomial(n_series - n_events, rng.dirichlet(np.full(n_events, 0.6))) + 1
    event = np.repeat(np.arange(n_events), sizes)
    station = np.arange(n_series)
    event_ends = rng.integers(window + 10, T - 10, size=n_events)

    # weights g / s^2: random direction, |g| log-uniform, noise level 2-6 mm
    ang = rng.uniform(0, 2 * np.pi, n_series)
    gmag = 10 ** rng.uniform(-3, -1, n_series)
    g = np.stack([np.cos(ang), np.sin(ang)], axis=1) * gmag[:, None]
    s = rng.uniform(2e-3, 6e-3, n_series)
    weight = g / s[:, None] ** 2
    ghat = g / gmag[:, None]

    U = np.empty((n_series, T, 2), dtype=dtype)
    t_years = np.arange(T, dtype=np.float64) / (EPOCHS_PER_DAY * 365.25)
    step_c = common_rw_mm_per_day * 1e-3 / np.sqrt(EPOCHS_PER_DAY)
    step_s = station_rw_mm_per_day * 1e-3 / np.sqrt(EPOCHS_PER_DAY)
    for e in range(n_events):
        rows = np.flatnonzero(event == e)
        common = np.cumsum(rng.standard_normal((T, 2)) * step_c, axis=0)
        for k in rows:
            offset = rng.uniform(-0.5, 0.5, 2)
            vel = rng.uniform(-0.08, 0.08, 2)                      # m / yr
            x = offset + t_years[:, None] * vel + common
            x += np.cumsum(rng.standard_normal((T, 2)) * step_s, axis=0)
            x += rng.standard_normal((T, 2)) * (white_mm * 1e-3)
            if precursor_mm:
                end = event_ends[e]
                tt = np.arange(-24, 0)
                bump = precursor_mm * 1e-3 * np.exp(tt / precursor_tau_epochs)
                x[end - 24:end] += bump[:, None] * ghat[k]
            U[k] = x

    # gaps: short dropouts (mean 6 epochs) and outages of 1 to 3 days
    n_gaps = rng.poisson(gaps_per_day * T / EPOCHS_PER_DAY, n_series)
    for k in range(n_series):
        for _ in range(n_gaps[k]):
            length = rng.geometric(1 / 6) if rng.random() < 0.75 else rng.integers(288, 865)
            a = rng.integers(0, T)
            U[k, a:a + length] = np.nan

    return StackProblem(U=U, station=station, event=event, weight=weight, window=window), event_ends


def make_realistic(n_events=60, n_series=2000, n_days=60, window=WINDOW_48H, seed=0,
                   white_mm=(3.0, 7.0), cmn_mm=3.0, cmn_hours=1.0, cmn_gradient=0.2,
                   multipath_mm=3.0, station_rw_mm_per_day=0.5, gaps_per_day=0.05,
                   thrust_fraction=0.75, repeat_s=86154.0, min_lead_days=9, dtype=np.float32):
    """Synthetic data with the noise sources that matter for this problem.

    Geometry: each event gets a mechanism (75% subduction-style thrusts with stations on
    the hanging-wall side only, 25% strike-slip with stations all around), stations at
    15-450 km, and templates g from an Okada point source (unit max per event).
    Noise per station: white (3-7 mm), slow random walk, multipath that repeats every
    GPS ground-track repeat (`repeat_s`), and common-mode noise shared by all stations of
    an event (AR(1), `cmn_hours` correlation, amplitude varying by +/-`cmn_gradient`
    across 500 km). Gaps as in make_problem.

    Returns (problem, info). problem.weight is g / s^2 (the paper's weights). info holds
    g, s, xy (km from epicenter), event_ends and the mechanisms.
    """
    from .greens import okada_point
    rng = np.random.default_rng(seed)
    T = n_days * EPOCHS_PER_DAY
    sizes = rng.multinomial(n_series - 2 * n_events, rng.dirichlet(np.full(n_events, 0.6))) + 2
    event = np.repeat(np.arange(n_events), sizes)
    station = np.arange(n_series)
    lead = min_lead_days * EPOCHS_PER_DAY
    event_ends = rng.integers(max(window, lead) + 10, T - 10, size=n_events)

    g = np.zeros((n_series, 2))
    xy = np.zeros((n_series, 2))
    mech = []
    for e in range(n_events):
        rows = np.flatnonzero(event == e)
        thrust = rng.random() < thrust_fraction
        strike = rng.uniform(0, 360)
        if thrust:
            dip, rake, depth = rng.uniform(10, 25), rng.uniform(75, 105), rng.uniform(10, 40)
            az = np.radians(strike + 90 + rng.uniform(-80, 80, len(rows)))   # hanging-wall side
        else:
            dip, rake, depth = rng.uniform(70, 90), rng.choice([0.0, 180.0]) + rng.uniform(-15, 15), \
                rng.uniform(5, 20)
            az = rng.uniform(0, 2 * np.pi, len(rows))
        r = 10 ** rng.uniform(np.log10(15), np.log10(450), len(rows))
        xy[rows] = np.stack([r * np.sin(az), r * np.cos(az)], axis=1)
        ue, un, _ = okada_point(xy[rows, 0], xy[rows, 1], depth, strike, dip, rake)
        gg = np.stack([ue, un], axis=1)
        g[rows] = gg / np.abs(gg).max()
        mech.append({"thrust": bool(thrust), "strike": strike, "dip": dip, "rake": rake, "depth": depth})

    s = rng.uniform(white_mm[0], white_mm[1], n_series) * 1e-3
    weight = g / s[:, None] ** 2

    # multipath: a smooth periodic pattern per station, period = ground-track repeat
    n_grid = 2880
    k = np.arange(8, 97)
    phase_all = ((np.arange(T) * 300.0) % repeat_s) / repeat_s * n_grid
    i0 = np.floor(phase_all).astype(np.int64) % n_grid
    fr = phase_all - np.floor(phase_all)
    grid_phi = np.arange(n_grid) / n_grid

    U = np.empty((n_series, T, 2), dtype=dtype)
    t_years = np.arange(T) / (EPOCHS_PER_DAY * 365.25)
    rho = np.exp(-1.0 / (cmn_hours * 12.0))
    step_s = station_rw_mm_per_day * 1e-3 / np.sqrt(EPOCHS_PER_DAY)
    for e in range(n_events):
        rows = np.flatnonzero(event == e)
        from scipy.signal import lfilter
        z = rng.standard_normal((T, 2)) * np.sqrt(1 - rho**2)
        z[0] = rng.standard_normal(2)
        cm = lfilter([1.0], [1.0, -rho], z, axis=0) * (cmn_mm * 1e-3)   # AR(1) common mode
        ang = rng.uniform(0, 2 * np.pi)
        for kk in rows:
            scale = 1.0 + cmn_gradient * (xy[kk, 0] * np.cos(ang) + xy[kk, 1] * np.sin(ang)) / 500.0
            x = rng.uniform(-0.5, 0.5, 2) + t_years[:, None] * rng.uniform(-0.08, 0.08, 2)
            x = x + cm * scale
            x += np.cumsum(rng.standard_normal((T, 2)) * step_s, axis=0)
            x += rng.standard_normal((T, 2)) * s[kk]
            for c in range(2):
                amp = rng.standard_normal(len(k)) / np.sqrt(k)
                ph = rng.uniform(0, 2 * np.pi, len(k))
                pat = (amp[:, None] * np.cos(2 * np.pi * k[:, None] * grid_phi[None, :] + ph[:, None])).sum(0)
                pat *= multipath_mm * 1e-3 / pat.std()
                x[:, c] += (1 - fr) * pat[i0] + fr * pat[(i0 + 1) % n_grid]
            U[kk] = x

    n_gaps = rng.poisson(gaps_per_day * T / EPOCHS_PER_DAY, n_series)
    for kk in range(n_series):
        for _ in range(n_gaps[kk]):
            length = rng.geometric(1 / 6) if rng.random() < 0.75 else rng.integers(288, 865)
            a = rng.integers(0, T)
            U[kk, a:a + length] = np.nan

    prob = StackProblem(U=U, station=station, event=event, weight=weight, window=window)
    info = {"g": g, "s": s, "xy": xy, "event_ends": event_ends, "mechanisms": mech}
    return prob, info


def write_kenv(path, site, sec_j2000, east, north, up, sig=(0.0057, 0.0069, 0.0217)):
    """Write a file in NGL's 17-column .kenv layout (used to test the converter)."""
    import datetime as dt
    j2000 = dt.datetime(2000, 1, 1, 12, 0, 0)
    head = ("site sec-J2000 __MJD year mm dd doy s-day ___e-ref(m) ___n-ref(m) ___v-ref(m) "
            "_e-mean(m) _n-mean(m) _v-mean(m) sig_e(m) sig_n(m) sig_v(m)")
    lines = [head]
    em, nm, um = np.nanmean(east), np.nanmean(north), np.nanmean(up)
    for s, e, n, u in zip(sec_j2000, east, north, up):
        if np.isnan(e) or np.isnan(n):
            continue
        t = j2000 + dt.timedelta(seconds=int(s))
        mjd = (t.date() - dt.date(1858, 11, 17)).days
        sday = t.hour * 3600 + t.minute * 60 + t.second
        lines.append(f"{site} {int(s)} {mjd} {t.year} {t.month} {t.day} {t.timetuple().tm_yday} {sday} "
                     f"{e:.6f} {n:.6f} {u:.6f} {e - em:.6f} {n - nm:.6f} {u - um:.6f} "
                     f"{sig[0]:.6f} {sig[1]:.6f} {sig[2]:.6f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
