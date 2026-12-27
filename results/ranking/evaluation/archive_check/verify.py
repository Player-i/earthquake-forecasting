"""Run python3 verify.py to audit all point estimates in comparisons.csv.

Only the two adjacent CSV files and Python's standard library are needed.
The bootstrap limits (low and high) are outside this point-estimate check.
"""
import csv
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODELS = ("frozen", "bayes")
STUDIES = {"regional", "adaptive", "frontier", "ranking"}
FLAGS = {"True": True, "False": False}


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def collect(rows):
    groups = defaultdict(list)
    cases, studies, networks = set(), set(), set()
    for row in rows:
        case = int(row["case"])
        if case in cases:
            raise ValueError(f"Duplicate case {case}")
        cases.add(case)
        study, region = row["study"], row["region"]
        studies.add(study)
        networks.add(region)
        subsets = ["all_records", study, region]
        if FLAGS[row["disjoint"]]:
            subsets.append("disjoint")
        for k in ("4", "5", "6"):
            if not FLAGS[row["below" + k]]:
                continue
            y = int(row["y" + k])
            probs = tuple(float(row[m + k]) for m in MODELS)
            if y not in (0, 1) or not all(0 <= p <= 1 for p in probs):
                raise ValueError(f"Invalid outcome or probability in case {case}, M{k}")
            record = (region, y, probs)
            for subset in subsets:
                groups[subset, k].append(record)
    if studies != STUDIES or len(networks) != 12:
        raise ValueError(f"Unexpected archive coverage: {sorted(studies)}, {sorted(networks)}")
    return groups, len(cases)


def log_loss(y, p):
    p = min(1 - 1e-6, max(1e-6, p))
    return -math.log(p) if y else -math.log1p(-p)


def concordance(rows, j):
    # Sort only negatives. For each positive, both insertion points are
    # within its network. Count all pairs before forming a single ratio.
    negatives = defaultdict(list)
    for region, y, probs in rows:
        if not y:
            negatives[region].append(probs[j])
    for values in negatives.values():
        values.sort()
    pairs = wins = ties = 0
    for region, y, probs in rows:
        if y:
            values = negatives[region]
            left = bisect_left(values, probs[j])
            pairs += len(values)
            wins += left
            ties += bisect_right(values, probs[j]) - left
    return pairs, (wins + ties / 2) / pairs if pairs else None, ties


def score(rows):
    n = len(rows)
    result = {"n": n, "hits": sum(y for _, y, _ in rows)}
    ties = {}
    for j, model in enumerate(MODELS):
        result[model + "_expected"] = math.fsum(p[j] for _, _, p in rows)
        result[model + "_loss"] = math.fsum(log_loss(y, p[j]) for _, y, p in rows) / n
        pairs, auc, ties[model] = concordance(rows, j)
        result["pairs"] = pairs
        result[model + "_within_auc"] = auc
    result["reduction_pct"] = 100 * (1 - result["frozen_loss"] / result["bayes_loss"])
    return result, ties


def verify():
    groups, count = collect(read_csv("paired.csv"))
    seen = set()
    errors = []
    for row in read_csv("comparisons.csv"):
        key = (row["subset"], row["k"])
        if key in seen or key not in groups:
            raise ValueError(f"Duplicate or unrecognized comparison {key}")
        seen.add(key)
        result, ties = score(groups[key])
        for field, expected in result.items():
            raw = row[field]
            if expected is None:
                matches = raw == ""
            elif isinstance(expected, int):
                matches = int(raw) == expected
            else:
                matches = math.isclose(float(raw), expected, rel_tol=1e-12, abs_tol=1e-12)
            if not matches:
                errors.append(f"{key} {field}: reported {raw!r}, recomputed {expected!r}")
        if key[0] == "all_records":
            ratio = result["bayes_loss"] / result["frozen_loss"]
            print(f"M{key[1]}+  hits {result['hits']}/{result['n']}  "
                  f"Bayes/frozen loss {ratio:.6f}  pairs {result['pairs']}  "
                  f"ties (frozen, Bayes) {ties['frozen']}, {ties['bayes']}")
    if groups.keys() != seen:
        errors.append(f"Missing comparisons: {sorted(groups.keys() - seen)}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"PASS. {count} cases, {len(seen)} comparisons. All point estimates agree.")


if __name__ == "__main__":
    verify()
