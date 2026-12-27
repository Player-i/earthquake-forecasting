"""Paired, regional point-process scores. All log scores are in nats."""
import numpy as np
import pandas as pd

from .learner import npp


def adaptive_blocks(work, data, edges, config):
    # Use rate() rather than event_terms() so simultaneous events cannot see each other.
    import adaptive

    fit = adaptive.fit_adaptive(work, data, data["cfg"]["timewindow_end"],
                                config["chosen_k"], config["chosen_floor_km"])
    base = adaptive.AdaptiveBase(data, fit)
    idx = data["test_idx"]
    times = base.t[idx]
    rate, _ = base.rate(times, base.la[idx], base.lo[idx])
    return np.histogram(times, edges, weights=np.log(rate))[0] - base.expected_region(edges)


def score_blocks(data, base, frame, edges, adaptive_ll, v3, v5):
    """All models share one strictly ordered information set and the same windows."""
    target = frame.is_target.to_numpy()
    idx = data["test_idx"]
    if not np.array_equal(frame.ev.to_numpy()[target], idx):
        raise ValueError("Test event IDs do not match")
    for column in ("t", "la", "lo"):
        if not np.array_equal(frame[column].to_numpy()[target], data[column][idx]):
            raise ValueError("Test event times or locations do not match")
    time = frame.t.to_numpy()
    block = np.searchsorted(edges, time, side="right") - 1
    if np.any((block < 0) | (block >= len(edges) - 1)):
        raise ValueError("Query outside the test period")
    n = np.bincount(block[target], minlength=len(edges)-1)
    log_rate = np.log(10.) * frame.log10_lam_base.to_numpy()[target]
    expected = base.expected_region(edges)
    if len(adaptive_ll) != len(n) or not np.all(np.isfinite(adaptive_ll)):
        raise ValueError("Invalid adaptive reference")
    L = frame.L.to_numpy()[~target]
    if not np.isclose(L.sum(), expected.sum(), rtol=1e-8):
        raise ValueError("Sampling weights do not integrate to the base count")

    def events(weights):
        return np.bincount(block[target], weights=weights, minlength=len(n))

    regional = events(log_rate) - expected
    blocks = pd.DataFrame(dict(dataset=data["name"], start=edges[:-1], end=edges[1:],
                               events=n, regional=regional, adaptive=adaptive_ll))
    for name, multiplier in (("v3", v3), ("v5", v5)):
        if multiplier.shape != time.shape or not np.all(np.isfinite(multiplier) & (multiplier > 0)):
            raise ValueError(f"Invalid {name} multipliers")
        count = npp.corrected_integrals(expected, block[~target], L, multiplier[~target])
        blocks[name] = events(log_rate + np.log(multiplier[target])) - count
    error = {}
    for model, ref, delta in [("v3", "regional", v3 - 1), ("v3", "adaptive", v3 - 1),
                              ("v5", "regional", v5 - 1), ("v5", "adaptive", v5 - 1),
                              ("v5", "v3", v5 - v3)]:
        error[(model, ref)] = npp.fixed_count_se(L * delta[~target], int(n.sum()))
    return blocks, error


def summarize(blocks, error):
    """Reuse the same block draws across all comparisons within each window."""
    n = blocks.events.to_numpy()
    if blocks.dataset.nunique() != 1 or n.sum() <= 0:
        raise ValueError("Expected one nonempty task")
    out = []
    for (model, ref), se in error.items():
        diff = (blocks[model] - blocks[ref]).to_numpy()
        row = dict(dataset=blocks.dataset.iloc[0], model=model, reference=ref, events=int(n.sum()),
                   nats=diff.sum()/n.sum(), gain=np.exp(diff.sum()/n.sum()), mc_se_nats=se)
        for size in (1, 6):
            start = np.arange(0, len(n), size)
            gain, (low, high) = npp.block_boot(np.add.reduceat(diff, start), np.add.reduceat(n, start),
                                               B=2000, seed=1)
            if not np.all(np.isfinite([gain, low, high, se])):
                raise ValueError("Non-finite estimate or empty bootstrap resample")
            row[f"low_{size * 30}d"] = np.exp(low)
            row[f"high_{size * 30}d"] = np.exp(high)
        out.append(row)
    return pd.DataFrame(out)
