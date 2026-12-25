"""Weekly count matching with disjoint normalization and evaluation queries."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
PINS = {
    "v5.15": "2e8cbb5770b0c455dace7a2297abf84843c57000423b70528406bc51722b84dd",
    "v5.14": "c4c50d1beae06d5c129f5bd48f517006a8585c374b4f94a4b64df9771e36ab52",
    "v5.20": "e641e539aade875d640798b3ce4ccec795590ea0e7c186e4edb31e1b72bde46b",
}


def ledgers():
    tables = []
    for name, digest in PINS.items():
        path = ROOT / name / "weeks.csv"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Weekly ledger changed")
        tables.append(pd.read_csv(path, float_precision="round_trip").assign(source=name))
    full = pd.concat(tables, ignore_index=True)
    sides = {}
    for side, lag in (("late", 0), ("early", 1)):
        d = full.loc[full.side == side].sort_values("issue").reset_index(drop=True)
        dates = pd.date_range("2024-09-15", periods=72, freq="7D", tz="UTC")
        cutoff = dates - pd.Timedelta(days=lag)
        stamp = pd.to_datetime(d.snapshot, utc=True, format="mixed")
        origin = pd.to_datetime(d.latest_origin, utc=True, format="mixed")
        if (not pd.to_datetime(d.issue, utc=True).equals(pd.Series(dates))
                or not ((origin < stamp) & (stamp < cutoff) &
                        (stamp >= cutoff - pd.Timedelta(hours=36))).all()):
            raise ValueError("Release chronology")
        if (len(set(d.assessment_seed) | set(d.check_seed)) != 144 or
                not d.max_cell_error.between(0, .001).all()):
            raise ValueError("Integration design")
        sides[side] = d
    for field in ("events", "assessment_seed", "check_seed"):
        if not sides["early"][field].equals(sides["late"][field]):
            raise ValueError("Mismatched issues")
    return sides


def scale(n, score, exposure, factor):
    return score + n*np.log(factor) - (factor-1)*exposure, exposure*factor


def arms(d):
    n = d.events.to_numpy()
    a, b = d.v510_exposure.to_numpy(), d.check_exposure.to_numpy()
    e = (d.refit_adaptive_scale*d.refit_adaptive_exposure).to_numpy()
    if not np.isfinite([a,b,e]).all() or np.min([a,b,e]) <= 0:
        raise ValueError("Nonpositive integral")
    baseline = d.refit_adaptive_online.to_numpy(), e
    original_a, original_b = (d.v510.to_numpy(), a), (d.check.to_numpy(), b)
    matched = scale(n, *original_b, e/a)
    reverse = scale(n, *original_a, e/b)
    np.testing.assert_allclose(original_a[0]+a, original_b[0]+b, atol=1e-9, rtol=0)
    # Calibration changes only a scalar. Carry it through the B penalty too.
    k = (d.repeat_scale/d.v510_scale).to_numpy()
    repeat_a = d.repeat_exposure.to_numpy()
    repeat_b = d.repeat.to_numpy()+repeat_a-k*b
    np.testing.assert_allclose(matched, scale(n, repeat_b, k*b, e/repeat_a), atol=1e-9, rtol=0)
    yield "matched_B", "ETAS", matched, baseline
    yield "reverse_A", "ETAS", reverse, baseline
    yield "matched_B", "original_B", matched, original_b
    yield "reverse_A", "original_A", reverse, original_a
    yield "original_B", "ETAS", original_b, baseline
    for name, c in (("fixed_B", .95), ("unscaled_B", 1.)):
        yield name, "ETAS", scale(n, *original_b, c/d.v510_scale.to_numpy()), baseline


def draws(size, block):
    starts = np.random.default_rng(521).integers(size, size=(10000, (size+block-1)//block))
    return ((starts[:,:,None]+np.arange(block)) % size).reshape(10000, -1)[:, :size]


def summarize(d, panel, side, block):
    n = d.events.to_numpy()
    ix = draws(len(d), block)
    counts = n[ix].sum(axis=1)
    keep = counts > 0
    month = d.issue.str[:7].to_numpy()
    for key, ref, (l1, q1), (l0, q0) in arms(d):
        delta = l1-l0
        samples = np.exp(delta[ix].sum(axis=1)[keep]/counts[keep])
        lo, hi = np.percentile(samples,[2.5,97.5])
        deletions = [np.exp(delta[month!=m].sum()/n[month!=m].sum())
                     for m in np.unique(month) if n[month!=m].sum()]
        yield dict(panel=panel, side=side, block=block, model=key, reference=ref,
                   weeks=len(d), events=n.sum(), expected=q1.sum(), baseline_expected=q0.sum(),
                   delta_nats=delta.sum(), gain=np.exp(delta.sum()/n.sum()), low=lo, high=hi,
                   excluded=int((~keep).sum()), leave_min=min(deletions), leave_max=max(deletions))


def report(folder=ROOT/"v5.21", write=False):
    sides = ledgers()
    d = sides["late"]
    results = list(summarize(d, "all", "late", 2))
    results.extend(summarize(d, "all", "late", 4))
    results.extend(summarize(sides["early"], "all", "early", 2))
    results.extend(summarize(d[d.issue!="2025-02-16"], "omit_feb16", "late", 2))
    # Additional diagnostic only. Feb 21's truncated file fed the Feb 23 early issue.
    early = sides["early"]
    results.extend(summarize(early[early.issue!="2025-02-23"], "posthoc_omit_feb23", "early", 2))
    for source in PINS:
        results.extend(summarize(d[d.source==source], source, "late", 2))
    frame = pd.DataFrame(results)
    path = folder / "summary.csv"
    if write:
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, mode="x")
    pd.testing.assert_frame_equal(frame, pd.read_csv(path), atol=1e-10, rtol=1e-10)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"v5.21")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = report(args.folder,args.write)
    print(result[(result.index < 7) | ((result.model=="matched_B") &
                                        (result.reference=="ETAS"))].to_string(index=False))
