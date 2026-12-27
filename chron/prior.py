"""Chronological refits of two proposal libraries informed by development.

These historical controls reuse the original ideas, never the selected
weights. Both calibrations and search decisions use only mature outcomes.
"""
import numpy as np
import pandas as pd

from m4 import model, search as joint
from m4binary import search as binary
from oaf import score


def _joint(x, p, y, u):
    """The final row is the new forecast. Only the preceding rows have labels."""
    early = x.split.eq("dev").to_numpy()[:-1]
    periods = [m for m in (early, ~early) if m.any()]
    ref = score.scores(u, y)[0][:, [0, 2]]

    def gains(q):
        d = score.scores(q[:-1], y)[0][:, [0, 2]] - ref
        return np.concatenate([d.mean(0), *(d[m].mean(0) for m in periods)])

    old = gains(p)
    rejected = 0
    for i in range(1, 30):
        if rejected == 6 or (np.exp(old[0]) >= 1.30 and old[1] >= 0):
            break
        q, _ = joint.propose(i, x, p)
        choices = []
        for w in joint.WEIGHT:
            z = (1 - w) * p + w * q
            g = gains(z)
            if joint.admissible(g - old):
                choices.append((g[:2].mean(), g, z))
        if choices:
            _, old, p = max(choices, key=lambda c: c[0])
            rejected = 0
        else:
            rejected += 1
    return p[-1, 1]


def _binary(x, p, y, u):
    """Use the original masked replay with the new issue explicitly unscored."""
    train = np.arange(len(x)) < len(y)
    # The original API needs aligned arrays even for held-out predictions.
    # No outcome or reference for the new row is passed to this function.
    dataset = (x, x.split.eq("dev").to_numpy(), np.r_[y, np.nan], np.r_[u, np.nan], p)
    return binary.run(dataset, 25, train=train)[1][-1]


def replay(x, y, u):
    """Return M4+ controls in input order for aligned active development rows."""
    y, u = np.asarray(y), np.asarray(u)
    if y.shape != (len(x), 2) or u.shape != y.shape:
        raise ValueError("Expected aligned M3+/M4+ pairs")
    if not x.id.is_unique or not x.n3.ge(1).all() or not x.split.isin(["dev", "test"]).all():
        raise ValueError("Expected unique active development rows")
    if not x.cat_end.lt(x.t1).all():
        raise ValueError("Issue must precede the end of its target")

    cutoff = x.cat_end.to_numpy()
    ready = x.t1.to_numpy() + 28 * model.DAY
    order = np.argsort(cutoff, kind="stable")
    corrected = np.empty((len(x), 2))
    prior29 = np.empty(len(x))
    prior25 = np.empty(len(x))
    for j in order:
        train = order[ready[order] <= cutoff[j]]
        labels = y[train]
        if not np.isin(labels, [0, 1]).all() or (labels[:, 1] > labels[:, 0]).any():
            raise ValueError("Invalid mature labels")
        labels = labels.astype(int)
        # One point on model.prior_path, without fitting any later dates.
        beta = model.fit(x.iloc[train], labels[:, 1])
        path = pd.DataFrame([[cutoff[j], *beta]], columns=["eligible_ms", *model.COEFS])
        corrected[j] = model.correct(x.iloc[[j]], path)[0]
        if not train.size:
            prior29[j] = prior25[j] = corrected[j, 1]
            continue

        rows = np.r_[train, j]
        batch = x.iloc[rows]
        prior29[j] = _joint(batch, corrected[rows], labels, u[train])
        # Each earlier row retains the 29-stage forecast made at its own cutoff.
        prior25[j] = _binary(batch, prior29[rows], labels[:, 1], u[train, 1])

    return pd.DataFrame({"id": x.id.to_numpy(), "prior29": prior29, "prior25": prior25})
