"""Standard-library replay of paired V5.21 point estimates from weekly ledgers."""
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from math import exp, fsum, isclose, isfinite, log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
PINS = {
    "v5.15": "2e8cbb5770b0c455dace7a2297abf84843c57000423b70528406bc51722b84dd",
    "v5.14": "c4c50d1beae06d5c129f5bd48f517006a8585c374b4f94a4b64df9771e36ab52",
    "v5.20": "e641e539aade875d640798b3ce4ccec795590ea0e7c186e4edb31e1b72bde46b",
}


def check(x, y):
    if not isfinite(x) or not isclose(x, y, abs_tol=1e-9, rel_tol=0):
        raise ValueError(f"Score identity failed: {x} vs {y}")


def week(row):
    """Rebuild from unscaled event rewards and held-out regional integrals."""
    n = int(row["events"])
    learned = float(row["regional_reward"]) + float(row["log_multiplier"])
    scale = float(row["v510_scale"])
    a = float(row["v510_exposure"]) / scale
    b = float(row["check_exposure"]) / scale
    check(a, float(row["repeat_exposure"]) / float(row["repeat_scale"]))
    raw = float(row["refit_adaptive_exposure"])
    reward = float(row["refit_adaptive"]) + raw
    s = float(row["refit_adaptive_scale"])
    target = raw * s
    etas = reward + n * log(s) - target
    check(etas, float(row["refit_adaptive_online"]))
    if n == 0:
        check(learned, 0)
        check(reward, 0)

    def integrate(multiplier, exposure):
        return learned + n * log(multiplier) - multiplier * exposure

    original_a, original_b = integrate(scale, a), integrate(scale, b)
    check(original_a, float(row["v510"]))
    check(original_b, float(row["check"]))
    primary = integrate(target / a, b)
    reverse = integrate(target / b, a)
    return {"primary_etas": primary - etas, "reverse_etas": reverse - etas,
            "primary_original": primary - original_b, "reverse_original": reverse - original_a,
            "original_etas": original_b - etas, "fixed_etas": integrate(.95, b) - etas,
            "unscaled_etas": integrate(1., b) - etas}


def audit(side="late"):
    """Return name -> (delta nats, gain per report) for all 72 issues."""
    rows = []
    for version, pin in PINS.items():
        path = ROOT / version / "weeks.csv"
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("Weekly ledger changed")
        with path.open(newline="") as f:
            rows.extend(r for r in csv.DictReader(f) if r["side"] == side)
    rows.sort(key=lambda r: r["issue"])
    start = datetime(2024, 9, 15, tzinfo=timezone.utc)
    seeds = set()
    if len(rows) != 72:
        raise ValueError("Incomplete calendar")
    for i, r in enumerate(rows):
        issue = start + timedelta(weeks=i)
        cutoff = issue - timedelta(days=int(side == "early"))
        stamp = datetime.fromisoformat(r["snapshot"].replace("Z", "+00:00"))
        origin = datetime.fromisoformat(r["latest_origin"]).replace(tzinfo=timezone.utc)
        if not (str(issue.date()) == r["issue"] and origin < stamp < cutoff <= stamp + timedelta(hours=36)):
            raise ValueError("Invalid issue history")
        seeds.update((r["assessment_seed"], r["check_seed"]))
    if len(seeds) != 144:
        raise ValueError("Overlapping integration streams")
    scores = [week(r) for r in rows]
    n = sum(int(r["events"]) for r in rows)
    result = {}
    for key in scores[0]:
        delta = fsum(w[key] for w in scores)
        result[key] = delta, exp(delta / n)
    return result


if __name__ == "__main__":
    for side in ("late", "early"):
        for key, (delta, gain) in audit(side).items():
            print(side, key, f"{delta:.10f}", f"{gain:.10f}")
