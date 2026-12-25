"""Recompute the cold rerun with standard Python, independently of model code."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
HERE = ROOT / "challenge_replication"
ETAS = ("regional", "regional_online", "adaptive", "adaptive_online",
        "supplied", "supplied_online")
SEEDS = ("104", "93001", "93002", "93003", "93004")
STREAMS = ("v510", "repeat")
WINDOWS = (("2020-25", slice(0, 74)), ("2026-Jan-Nov", slice(74, 86)))


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def reference(root=ROOT):
    early = read(root/"v5.10/comparison/blocks.csv")
    later = read(root/"forecast_external/transfer/blocks.csv")
    return [r for r in early+later if r["dataset"] == "SCEDC_30"]


def validate(rows, prior, tolerance=1.e-6):
    """Check each trial against matched ETAS baselines, both paths and all updates."""
    edges = [*range(14244, 16436, 30), *range(16436, 16740, 30), 16740, 16770]
    if len(rows) != 86 or len(prior) != 86:
        raise ValueError("Expected the complete 86-block panel")
    seen = 0
    mass = dict.fromkeys(STREAMS, 0.)
    maxima = dict.fromkeys((*STREAMS, *ETAS), 0.)
    out = []
    for i, (r, ref) in enumerate(zip(rows, prior, strict=True)):
        v = {k: float(x) for k, x in r.items()}
        if not all(map(math.isfinite, v.values())):
            raise ValueError("Nonfinite score")
        n = int(r["events"])
        if (n < 0 or n != int(ref["events"]) or v["start"] != edges[i]
                or v["end"] != edges[i+1] or float(ref["start"]) != edges[i]
                or float(ref["end"]) != edges[i+1]):
            raise ValueError(f"Calendar or report mismatch at block {i}")
        scores = {key: v[key] for key in ETAS}
        if abs(v["base_reward"] - v["base_exposure"] - v["regional"]) > 1.e-8:
            raise ValueError("Regional log-score identity failed")
        for key in STREAMS:
            addition = v[key+"_previous"]
            if (i and addition <= 0) or (i == 0 and addition != 0):
                raise ValueError("Invalid closed-block exposure")
            mass[key] += addition
            rate = min(1.5, max(.6, (200+seen)/(200+mass[key])))
            if abs(v[key+"_scale"]-rate) > 1.e-10:
                raise ValueError(f"Scale mismatch at block {i}")
            reward = v["base_reward"]+v["log_multiplier"]+n*math.log(rate)
            if n == 0 and abs(reward) > 1.e-9:
                raise ValueError("Quiet block assigned event reward")
            for seed in SEEDS:
                scores[key+"_"+seed] = (reward-v["base_exposure"]-v[key+"_increment_"+seed])
            scores[key+"_mean"] = math.fsum(scores[key+"_"+s] for s in SEEDS[1:])/4
            scores[key] = scores[key+"_104"]
        for key in maxima:
            expected = float(ref[key])
            if not math.isfinite(expected):
                raise ValueError("Nonfinite reference")
            maxima[key] = max(maxima[key], abs(scores[key]-expected))
            if maxima[key] > tolerance:
                raise ValueError(f"Original result drift at block {i}, {key}: {maxima[key]}")
        out.append(dict(start=edges[i], end=edges[i+1], events=n, **scores))
        seen += n
    if seen != 1219 or sum(r["events"] for r in out[:74]) != 1050:
        raise ValueError("Incorrect number of reports")
    return out, maxima


def summarize(rows):
    result = []
    for window, index in WINDOWS:
        blocks = rows[index]
        n = sum(r["events"] for r in blocks)
        rival = max(ETAS, key=lambda k: math.fsum(b[k] for b in blocks))
        for stream in STREAMS:
            for trial in (*SEEDS, "mean"):
                k = stream+"_"+trial
                delta = math.fsum(r[k]-r[rival] for r in blocks)
                result.append(dict(window=window, path=stream, trial=trial, events=n,
                                   rival=rival, delta_nats=delta, gain=math.exp(delta/n)))
    return result


def replay(folder=HERE):
    fit = json.loads((folder/"fit.json").read_text())
    if (fit["dataset"] != "SCEDC_30" or len(fit["inputs"]) != 33 or
            fit["draws"] != {s: [7053, 911] if s=="104" else [28212, 3642] for s in SEEDS}):
        raise ValueError("Incorrect experimental inputs")
    rows, errors = validate(read(folder/"ledger.csv"), reference())
    return rows, errors, summarize(rows)


def write(path, rows):
    with path.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compare(table, archive):
    for a, b in zip(table, archive, strict=True):
        if set(a) != set(b):
            raise ValueError("Inconsistent output columns")
        for k, x in a.items():
            if isinstance(x, str):
                ok = x == b[k]
            else:
                ok = math.isclose(x, float(b[k]), rel_tol=1.e-12, abs_tol=1.e-10)
            if not ok:
                raise ValueError(f"Summary mismatch for {k}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true", help="Create summary.csv for a fresh run")
    args = parser.parse_args()
    rows, differences, stats = replay(args.folder)
    filename = args.folder/"summary.csv"
    if args.write:
        if filename.exists():
            parser.error("Use a directory without a summary.csv")
        write(filename, stats)
    compare(stats, read(filename))
    print("Maximum block error per score in nats", differences)
    for row in stats:
        if row["path"] == "v510":
            print(row["window"], row["trial"], row["rival"], f"{row['gain']:.8f}x")
