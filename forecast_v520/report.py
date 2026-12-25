"""Check the New Year ledgers and compute paired integrated log-score contrasts."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v520.releases import schedule

DEST = Path(__file__).resolve().parents[1] / "results" / "v5.20"
BASES = ("regional", "adaptive", "refit_regional", "refit_adaptive")
ETAS = [name + suffix for name in BASES for suffix in ("", "_online")]
ONLINE = "refit_adaptive_online"


def draws(combined):
    """One row per equally probable tuple of starts, independent by winter."""
    starts = np.array(list(product(range(5), repeat=3)))
    ix = ((starts[:, :, None] + [0, 1]) % 5).reshape(-1, 6)[:, :5]
    if not combined:
        return ix
    return np.column_stack((np.repeat(ix, len(ix), axis=0), np.tile(ix + 5, (len(ix), 1))))


def validate(d):
    stamps = {(r["issue"], r["side"]): r["utc"] for r in schedule() if r["side"] != "label"}
    if list(zip(d.issue, d.side)) != list(stamps):
        raise ValueError("Unexpected calendar or unpaired issues")
    if not (pd.to_datetime(d.snapshot, utc=True) == pd.to_datetime(list(stamps.values()), utc=True)).all():
        raise ValueError("Wrong release time")
    if not (pd.to_datetime(d.latest_origin, format="mixed", utc=True) < pd.to_datetime(d.snapshot, utc=True)).all():
        raise ValueError("Invalid history")
    n = d.events.to_numpy()
    if (not np.isfinite(n).all() or (n < 0).any() or (n != n.astype(int)).any()
            or not np.array_equal(n[::2], n[1::2])):
        raise ValueError("Invalid or unmatched counts")
    seeds = d[["assessment_seed", "check_seed"]].to_numpy()
    wanted = np.repeat(np.arange(10), 2)[:, None] + [946000, 1046000]
    if not np.array_equal(seeds, wanted):
        raise ValueError("Unpaired or reused assessment streams")
    if not d.max_cell_error.between(0, .001).all():
        raise ValueError("Cell integration error")
    for key in (*BASES, "v510", "repeat", "check"):
        q = d[key + "_exposure"]
        s = d[("v510" if key == "check" else key) + "_scale"]
        if (not np.isfinite(q).all() or (q <= 0).any() or not s.between(.6, 1.5).all()
                or not np.isfinite(d[key]).all()):
            raise ValueError("Invalid exposure, scale or score")
        if key in BASES:
            wanted = d[key] + n * np.log(s) - (s - 1) * q
            np.testing.assert_allclose(d[key + "_online"], wanted, rtol=0, atol=1e-9)
        else:
            wanted = d.regional_reward + d.log_multiplier + n * np.log(s) - q
            np.testing.assert_allclose(d[key], wanted, rtol=0, atol=1e-9)
        np.testing.assert_allclose((d[key] + q)[n == 0], 0, atol=1e-10)
    np.testing.assert_allclose(d.regional_reward, d.regional + d.regional_exposure, atol=1e-9, rtol=0)
    np.testing.assert_allclose(d.repeat_exposure / d.repeat_scale,
                               d.v510_exposure / d.v510_scale, atol=1e-9, rtol=0)


def arm(d, key, fixed=None):
    """Return weekly integrated log scores and expected counts."""
    raw = key.removesuffix("_online")
    mu = d[raw + "_exposure"].to_numpy()
    score = d[key].to_numpy()
    if fixed is not None:
        scale = d[("v510" if key == "check" else key) + "_scale"].to_numpy()
        ratio = fixed / scale
        return score + d.events.to_numpy() * np.log(ratio) - mu * (ratio - 1), mu * ratio
    if raw != key:
        mu = mu * d[raw + "_scale"].to_numpy()
    return score, mu


def comparisons(late, early):
    v = arm(late, "v510")
    for stream in ("v510", "repeat", "check"):
        yield "late", stream, "fixed_095", arm(late, stream), [arm(late, stream, .95)]
    yield "late", "v510", "unscaled", v, [arm(late, "v510", 1.)]
    yield "late", "v510", ONLINE, v, [arm(late, ONLINE)]
    yield "late", "v510", "best_etas", v, [arm(late, key) for key in ETAS]
    for key in ("v510", ONLINE):
        yield "late_vs_early", key, key, arm(late, key), [arm(early, key)]
    yield "early", "v510", "fixed_095", arm(early, "v510"), [arm(early, "v510", .95)]


def contrast(n, model, controls, ix):
    scores, mu = model
    rivals, expected = np.stack(controls).transpose(1, 2, 0)
    winner = int(rivals.sum(axis=0).argmax())
    baseline = rivals[:, winner].sum()
    difference = scores.sum() - baseline

    def gains(indices):
        counts = n[indices].sum(axis=1)
        # One ETAS choice per resample, never a different winner each week.
        delta = scores[indices].sum(axis=1) - rivals[indices].sum(axis=1).max(axis=1)
        keep = counts > 0
        return np.exp(delta[keep] / counts[keep])

    samples = gains(ix)
    low, high = np.percentile(samples, [2.5, 97.5]) if samples.size else (np.nan, np.nan)
    deletions = gains(np.array([np.delete(np.arange(len(n)), i) for i in range(len(n))]))
    return dict(weeks=len(n), events=int(n.sum()), expected=mu.sum(),
                reference_expected=expected[:, winner].sum(), model_nats=scores.sum(),
                reference_nats=baseline, delta_nats=difference,
                gain=np.exp(difference / n.sum()) if n.sum() else np.nan,
                low=low, high=high, draws=len(ix), excluded_draws=len(ix) - len(samples),
                leave_min=deletions.min() if deletions.size else np.nan,
                leave_max=deletions.max() if deletions.size else np.nan,
                excluded_deletions=len(n) - len(deletions)), winner


def summary(d):
    validate(d)
    rows = []
    for panel, subset in (("2024-25", d.iloc[:10]), ("2025-26", d.iloc[10:]), ("combined", d)):
        early, late = subset.iloc[::2], subset.iloc[1::2]
        ix = draws(panel == "combined")
        for side, key, ref, model, controls in comparisons(late, early):
            result, winner = contrast(late.events.to_numpy(), model, controls, ix)
            rows.append(dict(panel=panel, contrast=side, model=key, reference=ref,
                             selected=ETAS[winner] if ref == "best_etas" else ref, **result))
    return pd.DataFrame(rows)


def report(folder=DEST, write=False):
    result = summary(pd.read_csv(folder / "weeks.csv", float_precision="round_trip"))
    path = folder / "summary.csv"
    if write:
        result.to_csv(path, index=False, mode="x")
    pd.testing.assert_frame_equal(result, pd.read_csv(path), rtol=1e-10, atol=1e-10)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEST)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    print(report(args.folder, args.write).to_string(index=False))
