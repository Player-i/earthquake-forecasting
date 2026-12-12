"""Pair windows and add one multistation probe at a time to fresh copies."""
from datetime import datetime

import numpy as np
from scipy.signal import butter, sosfilt

from .archive import FS, station_data

BINS = ((10, 30), (30, 60), (60, 180), (180, 600), (600, 1200))
REPEATS = 16
LEVELS = (0., .5, 1., 2., 4., 8., 16.)
SAMPLES = 3001
PRE = 60
BAND = butter(3, [2, 18], fs=FS, btype="bandpass", output="sos")


def design(events):
    rng = np.random.default_rng(5301)
    for event in events:
        trials = []
        for start, end in BINS:
            bounds = np.linspace(start*FS, end*FS, REPEATS+1, dtype=int)
            delays = rng.integers(bounds[:-1], bounds[1:])
            leads = rng.integers(7*FS, 10*FS, size=REPEATS)
            trials.extend((start, int(d), int(l)) for d, l in zip(delays, leads))
        yield event, trials


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def band(x):
    # Remove only the first sample and filter forward to prevent signal leakage.
    return sosfilt(BAND, x - x[..., :1], axis=-1)


def make_probe(trace, arrival):
    """Keep the P onset, S energy and early coda. Remove DC and taper both ends."""
    probe = trace[:, arrival-PRE:arrival+1140].copy()
    if probe.shape != (3, 1200):
        raise ValueError("Truncated template")
    probe -= probe[:, :40].mean(axis=-1, keepdims=True)
    probe[:, :40] *= np.sin(np.linspace(0., np.pi/2, 40))**2
    probe[:, -150:] *= np.cos(np.linspace(0., np.pi/2, 150))**2
    return probe


def prepare(folder, event):
    sites, quality = [], []
    for station, meta in event["sites"].items():
        waves = station_data(folder, event, station)
        raw, zero = waves.pop("tpl")
        origin = datetime.fromisoformat(event["template"]["time"]).replace(tzinfo=None)
        lag = round((datetime.fromisoformat(meta["pick"]) - origin).total_seconds()*FS)
        if not 0 < lag < 8*FS:
            raise ValueError("Template travel time outside supported window")
        pick = zero + lag
        probe = make_probe(raw, pick)
        p = rms(band(probe[0])[PRE:PRE+FS])
        noise = rms(band(raw[0])[pick-1100:pick-100])
        control, i = waves["control"]
        # A disjoint two-minute interval before the week-earlier comparison.
        ref = np.median(rms(band(control[0])[i-150*FS:i-30*FS].reshape(120, FS)))
        if not (0 < ref and 0 < noise and p > 0):
            raise ValueError("Invalid template or background amplitude")
        quality.append(dict(event=event["event"], station=station, lag_samples=lag,
                            template_snr=p/noise, reference_rms=ref, p_ratio=p/ref))
        sites.append((waves, probe, lag, ref))
    scale = np.median([q["p_ratio"] for q in quality])
    return sites, scale, quality


def inject(window, probe, p_index, scale):
    """All levels share the exact original, including the zero-amplitude sham."""
    start = p_index - PRE
    if start < 0 or start + probe.shape[1] > window.shape[1]:
        raise ValueError("Injection outside the detector window")
    copies = np.repeat(window[None, :, :], len(LEVELS), axis=0)
    copies[:, :, start:start+probe.shape[1]] += np.asarray(LEVELS)[:, None, None]*probe/scale
    return copies


def batches(sites, scale, trials):
    for start, delay, lead in trials:
        for background in ("control", "post"):
            windows, arrivals, ratios = [], [], []
            for waves, probe, lag, ref in sites:
                signal, origin = waves[background]
                first = origin + delay - lead
                window = signal[:, first:first+SAMPLES]
                if first < 0 or window.shape != (3, SAMPLES):
                    raise ValueError("Incomplete window")
                # The feature uses only original samples strictly before the
                # artificial source time, even before the first station arrival.
                ratios.append(rms(band(window[0, :lead])[-500:])/ref)
                arrivals.append(lead + lag)
                windows.append(inject(window, probe, lead + lag, scale))
            ratio = float(np.median(ratios))
            if not np.isfinite(ratio) or ratio <= 0:
                raise ValueError("Invalid pre-injection noise")
            meta = dict(background=background, bin_start=start, delay_samples=delay,
                        lead_samples=lead, noise_ratio=ratio)
            yield meta, np.asarray(arrivals), np.stack(windows)
