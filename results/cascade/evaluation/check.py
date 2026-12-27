"""Check the released tables using only Python and NumPy.

Run python check.py to check both stages, or pass replication or transfer.
The inputs are anonymous.csv, scores.csv and effects.csv under each stage.
The script is read-only. It verifies scoring, not the source catalogs or forecasts.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPEATS = 20_000
MODELS = {"replication": ("base", "chain"), "transfer": ("base", "chain", "candidate")}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def match(path, expected, keys):
    """Enforce one row per key, including empty AUC fields for undefined scores."""
    remaining = {tuple(r[k] for k in keys): r for r in expected}
    if len(remaining) != len(expected):
        raise ValueError(f"Repeated expected key for {path}")
    for record in read(path):
        key = tuple(record[k] for k in keys)
        if key not in remaining:
            raise ValueError(f"{path}: extra or duplicate row {key}")
        target = remaining.pop(key)
        if record.keys() != target.keys():
            raise ValueError(f"{path}: incorrect fields for {key}")
        for field, value in target.items():
            raw = record[field]
            if value is None:
                ok = raw == ""
            elif isinstance(value, str):
                ok = raw == value
            else:
                ok = math.isclose(float(raw), value, rel_tol=1e-10, abs_tol=1e-9)
            if not ok:
                raise ValueError(f"{path}: {key} {field} expected {value}, found {raw}")
    if remaining:
        raise ValueError(f"{path}: missing rows {list(remaining)}")


def weights(rng, n):
    return rng.multinomial(n, np.full(n, 1 / n), size=REPEATS)


def loss_samples(loss, group):
    # Each draw reuses the same block counts across all forecasts.
    totals = np.vstack([loss[group == i].sum(axis=0) for i in np.unique(group)])
    sample = weights(np.random.default_rng(72601), len(totals)) @ totals
    return 100 * (sample[:, :1] - sample) / sample[:, :1]


def ranking(y, p, region, quarter):
    """Count tied quota hits and compute concordance from negative score ranks."""
    models = p.shape[1]
    top = np.zeros(models)
    wins = np.zeros(models)
    slots = pairs = 0
    resampled_pairs = np.zeros(REPEATS)
    resampled_wins = np.zeros((REPEATS, models))
    rng = np.random.default_rng(31107)
    for site in np.unique(region):
        use = region == site
        hits = y[use]
        risk = p[use]
        k = math.ceil(len(hits) / 10)
        slots += k
        threshold = np.sort(risk, axis=0)[-k]
        higher, tied = risk > threshold, risk == threshold
        share = (k - higher.sum(axis=0)) / tied.sum(axis=0)
        top += higher[hits].sum(axis=0) + share * tied[hits].sum(axis=0)

        # Include every observed quarter, even in regions with no usable pairs.
        q, ix = np.unique(quarter[use], return_inverse=True)
        w = weights(rng, len(q))
        pos = ix[hits]
        neg = ix[~hits]
        if not len(pos) or not len(neg):
            continue
        pairs += len(pos) * len(neg)
        resampled_pairs += (w @ np.bincount(pos, minlength=len(q))) * (
            w @ np.bincount(neg, minlength=len(q))
        )
        # For each positive, the mean of its left and right insertion ranks
        # counts lower negatives and gives half credit to tied negatives.
        neg_blocks = np.unique(neg)
        neg_weights = w[:, neg_blocks]
        for j in range(models):
            ranks = []
            for b in neg_blocks:
                ordered = np.sort(risk[~hits, j][neg == b])
                ranks.append(sum(np.searchsorted(ordered, risk[hits, j], side=s)
                                 for s in ("left", "right")) / 2)
            ranks = np.array(ranks)
            wins[j] += ranks.sum()
            for a in np.unique(pos):
                by_quarter = ranks[:, pos == a].sum(axis=1)
                resampled_wins[:, j] += w[:, a] * np.einsum("ij,j->i", neg_weights, by_quarter)
    valid = resampled_pairs > 0
    changes = (resampled_wins[valid] - resampled_wins[valid, :1]) / resampled_pairs[valid, None]
    return slots, top, pairs, wins, changes


def compute(rows, tag, subset, scores, effects):
    names = MODELS[tag]
    region = np.array([r["region"] for r in rows])
    quarter = np.array([r["quarter"] for r in rows])
    blocks, index = np.unique(np.char.add(region, quarter), return_inverse=True)
    p = np.array([[float(r[m]) for m in names] for r in rows])
    if not np.all((0 < p) & (p < 1)):
        raise ValueError(f"Invalid probability in {tag} {subset}")
    y = np.array([bool(int(r["y"])) for r in rows])
    loss = np.where(y[:, None], -np.log(p), -np.log1p(-p))
    totals = loss.sum(axis=0)
    area_draws = loss_samples(loss, index)
    calendar_draws = loss_samples(loss, quarter)
    slots, top, pairs, wins, auc_draws = ranking(y, p, region, quarter)
    for j, model in enumerate(names):
        key = dict(stage=tag, subset=subset, model=model, n=len(rows),
                   hits=int(y.sum()), quarters=len(blocks))
        scores.append(dict(**key, expected=p[:, j].sum(), loss=totals[j] / len(y),
                           brier=np.mean((p[:, j] - y) ** 2), hit_loss=loss[y, j].sum(),
                           negative_loss=loss[~y, j].sum(), slots=slots, top_hits=top[j],
                           pairs=pairs, auc=wins[j] / pairs if pairs else None))
        if j == 0:
            continue
        reduction = 100 * (totals[0] - totals[j]) / totals[0]
        metrics = [("loss_reduction_pct", reduction, area_draws[:, j]),
                   ("calendar_reduction_pct", reduction, calendar_draws[:, j])]
        if pairs:
            metrics.append(("auc_change", (wins[j] - wins[0]) / pairs, auc_draws[:, j]))
        for metric, point, draws in metrics:
            lo, hi, adj_lo, adj_hi = np.quantile(draws, [.025, .975, .0125, .9875])
            effects.append(dict(**key, metric=metric, draws=len(draws), estimate=point,
                                low=lo, high=hi, adjusted_low=adj_lo, adjusted_high=adj_hi))


def check(tag):
    folder = ROOT / tag
    rows = read(folder / "anonymous.csv")
    if not rows or sorted(int(r["case"]) for r in rows) != list(range(1, len(rows) + 1)):
        raise ValueError(f"Empty or invalid case index in {tag}")
    for row in rows:
        if (row["y"] not in ("0", "1") or not row["region"] or not row["quarter"]
                or any(row[k] not in ("True", "False") for k in ("single", "disjoint"))):
            raise ValueError(f"Invalid case in {tag}: {row['case']}")
    groups = {"pooled": rows,
              "disjoint": [r for r in rows if r["disjoint"] == "True"],
              "single": [r for r in rows if r["single"] == "True"],
              "multiple": [r for r in rows if r["single"] == "False"]}
    for site in sorted({r["region"] for r in rows}):
        groups[site] = [r for r in rows if r["region"] == site]
    scores, effects = [], []
    for subset, group in groups.items():
        if group:
            compute(group, tag, subset, scores, effects)
    keys = ("stage", "subset", "model")
    match(folder / "scores.csv", scores, keys)
    match(folder / "effects.csv", effects, keys + ("metric",))
    print(f"{tag} verified {len(rows)} cases, {len(scores)} scores and {len(effects)} effects")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", nargs="?", choices=MODELS)
    stage = cli.parse_args().stage
    for name in ([stage] if stage else MODELS):
        check(name)
