"""Fit separate V3 corrections to fixed targets under each ETAS history."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast_v4.npp import npp
from .panel import path, KSPACE


def read_features(z, period, cut, spatial, extended):
    frame = pd.DataFrame(z["X"], columns=z["cols"])
    if extended:
        with np.load(path(period, cut, ("_space" if spatial else "")+"_extra")) as extra:
            other = pd.DataFrame(extra["X"], columns=extra["cols"])
            if len(other) != len(frame):
                raise ValueError("Misaligned feature tables")
            frame = pd.concat([frame, other], axis=1)
    return frame


class Panel:
    """One common target definition, history, and set of quadrature points."""

    def __init__(self, period, target, cut, extended=True, spatial=False):
        self.period, self.target, self.cut = period, target, cut
        with np.load(path(period, cut)) as z:
            # These indices select scored targets, never history features.
            m = z["m"]
            keep = m >= target
            self.n = n = int(keep.sum())
            self.edges, self.sizes = z["edges"], z["sizes"]
            self.q = q = z["probs"][target-3]
            self.mass, self.cell, self.ground = q*z["mass"], q*z["cell"][keep], q*z["ground"][keep]
            rows = np.r_[np.flatnonzero(keep), np.arange(len(m), len(z["q"]))]
            self.x = read_features(z, period, cut, False, extended).iloc[rows].reset_index(drop=True)
            self.xyz = z["q"][rows]
            self.ids = z["ids"]
        self.block = np.searchsorted(self.edges, self.xyz[:, 0], side="right") - 1
        if self.block.min() < 0 or self.block.max() >= len(self.mass):
            raise ValueError("Query outside score window")
        if n + sum(self.sizes) != len(self.x):
            raise ValueError("Bad control count")
        self.counts = np.bincount(self.block[:n], minlength=len(self.mass))
        if period in ("train", "refit"):
            self.x["is_target"] = np.arange(len(self.x)) < n
            self.x["L"] = self.mass.sum()/self.sizes.sum()
        else:
            if spatial:
                with np.load(path(period, cut, "_space")) as z:
                    np.testing.assert_array_equal(self.ids, z["ids"])
                    space = read_features(z, period, cut, True, extended)
                    self.space = space[np.repeat(keep, KSPACE)].reset_index(drop=True)
            self.weights = np.zeros(len(self.x))
            self.slices = []
            i = n
            for size in self.sizes:
                s = slice(i, i+size)
                group = self.block[s]
                counts = np.bincount(group, minlength=len(self.mass))
                if not counts.min():
                    raise ValueError("Missing integration stratum")
                self.weights[s] = self.mass[group]/counts[group]/len(self.sizes)
                self.slices.append(s)
                i += size

    def gain(self, g):
        """Per-target joint score gain vs ETAS, with a full-window count charge."""
        return (np.log(g[:self.n]).sum() - self.weights @ (g-1))/self.n

    def ledger(self, name, g, space):
        """Two independent exposure streams, shared for paired comparisons."""
        n, block, mass = self.n, self.block, self.mass
        if len(self.slices) != 2:
            raise ValueError("Assessment requires two streams")
        def group(b, a):
            return np.bincount(b, weights=a, minlength=len(mass))
        charges = [group(block[s], 2*self.weights[s]*g[s]) for s in self.slices]
        reward = group(block[:n], np.log(self.cell*g[:n]))
        # Conditional locations give E_ETAS[G|t]. Use a two-half jackknife
        # to remove the leading finite-sample bias of log(mean G).
        means = space.reshape(n, 2, KSPACE//2).mean(axis=2)
        lg = 2*np.log(means.mean(axis=1)) - np.log(means).mean(axis=1)
        time = group(block[:n], np.log(self.ground)+lg)
        out = pd.DataFrame(dict(period=self.period, cut=self.cut/10, target=self.target,
                                model=name, block=np.arange(len(mass)), start=self.edges[:-1],
                                end=self.edges[1:], n=self.counts, reward=reward,
                                expected=np.mean(charges, axis=0), temporal_reward=time,
                                expected_1=charges[0], expected_2=charges[1]))
        check = (out.reward.sum()-out.expected.sum()-np.log(self.cell).sum()+mass.sum())/n
        np.testing.assert_allclose(check, self.gain(g), atol=1e-10)
        return out


@dataclass(frozen=True)
class Tree:
    group: str = "base"
    steps: int = 400
    leaves: int = 15
    minimum: int = 200
    l2: float = 1.
    rate: float = .05
    seed: int = 0
    fraction: float = 1.

    def columns(self, frame):
        names = [c for c in frame if c not in npp.META]
        def use(c):
            if c.startswith("geom_"):
                return self.group in ("geo", "both", "noloc", "compact")
            if c.startswith("recent_"):
                return self.group in ("recent", "both", "noloc", "compact")
            if c in ("lat", "lon"):
                return self.group not in ("noloc", "catalog")
            if self.group == "compact":
                return c.endswith("_base") or c.startswith(("lrate_", "log10_last_"))
            return True
        return [c for c in names if use(c)]

    def fit(self, panel):
        if panel.period not in ("train", "refit"):
            raise ValueError("Only training periods can be fitted")
        params = dict(learning_rate=self.rate, max_iter=self.steps, max_leaf_nodes=self.leaves,
                      min_samples_leaf=self.minimum, l2_regularization=self.l2,
                      max_features=self.fraction)
        return npp.fit(panel.x, self.columns(panel.x), params, seed=self.seed)


def predict(tree, frame):
    return np.exp(npp.f_of(tree, frame) + tree.alpha_)


def start(tree, frame):
    return .10 + .90*predict(tree, frame)
