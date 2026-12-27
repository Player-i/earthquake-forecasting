"""Verify first-crossing rank point estimates from anonymous.csv, without resampling."""

import csv
import math
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODELS = (
    "model", "prior", "fixed", "history", "regional", "temporal", "calibrated", "context",
    "matched", "spatial", "global_etas", "global_blend", "generic_rj", "bayes_rj",
)


def read(name):
    with (HERE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def concordance(groups):
    """Each eligible event/non-event pair has equal weight, even across groups."""
    credit = pairs = 0
    for group in groups:
        events = [p for p, y in group if y == 1]
        quiet = [p for p, y in group if y == 0]
        pairs += len(events) * len(quiet)
        for p in events:
            for q in quiet:
                credit += 2 * (p > q) + (p == q)
    return credit / (2 * pairs), pairs


def top(groups, percent):
    reviewed = 0
    hits = 0.0
    for group in groups:
        slots = (percent * len(group) + 99) // 100
        cutoff = sorted(p for p, _ in group)[-slots]
        above = [y for p, y in group if p > cutoff]
        tied = [y for p, y in group if p == cutoff]
        reviewed += slots
        hits += sum(above) + sum(tied) * (slots - len(above)) / len(tied)
    return reviewed, hits


def recompute(rows):
    within, ranking = {}, {}
    for k in "456":
        eligible = [r for r in rows if r["below" + k] == "True"]
        total = sum(int(r["y" + k]) for r in eligible)
        if not 0<total<len(eligible):
            for model in MODELS:within[k,model]=dict(pairs=0,empty_draws=20000,resamples=0)
            continue
        for model in MODELS:
            networks = defaultdict(list)
            for row in eligible:
                p = float(row[model + k])
                y = int(row["y" + k])
                if not 0 <= p <= 1 or y not in (0, 1):
                    raise ValueError(f"Invalid input for case {row['case']}, {model}, M{k}")
                networks[row["region"]].append((p, y))

            auc, pairs = concordance(networks.values())
            within[k, model] = dict(within_auc=auc, pairs=pairs)

            # The quota report uses the same clipping limits as the log score.
            clipped = [
                [(min(1 - 1e-6, max(1e-6, p)), y) for p, y in group]
                for group in networks.values()
            ]
            pooled = [pair for group in clipped for pair in group]
            for mode, groups in (("pooled", [pooled]), ("within_network", clipped)):
                auc, _ = concordance(groups)
                for percent in (1, 5, 10):
                    reviewed, hits = top(groups, percent)
                    ranking[k, model, mode, str(percent)] = dict(
                        auc=auc, reviewed=reviewed, total_events=total,
                        events_in_top=hits, precision=hits / reviewed, recall=hits / total,
                    )
        for model in MODELS:
            within[k, model]["difference"] = (
                within[k, "model"]["within_auc"] - within[k, model]["within_auc"]
            )
    return within, ranking


def compare(name, keys, expected):
    errors = []
    seen = set()
    for row in read(name):
        key = tuple(row[field] for field in keys)
        if key in seen:
            errors.append(f"{name} {key} duplicate row")
        seen.add(key)
        if key not in expected:
            errors.append(f"{name} {key} unexpected row")
            continue
        for field, value in expected[key].items():
            if not math.isclose(float(row[field]), value, rel_tol=0, abs_tol=1e-12):
                errors.append(f"{name} {key} {field} reported {row[field]}, computed {value}")
    for key in sorted(expected.keys() - seen):
        errors.append(f"{name} {key} missing row")
    return errors


def main():
    within, ranking = recompute(read("anonymous.csv"))
    keys = ("k", "model")
    errors = compare("within_network.csv", keys, within)
    errors += compare("ranking.csv", keys + ("ranking", "top_pct"), ranking)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Point estimates verified for {len(within)} within_network.csv rows "
          f"and {len(ranking)} ranking.csv rows.")


if __name__ == "__main__":
    main()
