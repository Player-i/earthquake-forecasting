"""Independent CPU implementation of the ST-NKF neural kernels from Zhan et al.

The panel's pre-2014 prefix alone is used here. See PROTOCOL.md for the
adaptations, including the finite-radius fitting approximation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

HISTORY = 1142
KM = np.deg2rad(6371.) * np.array([np.cos(np.deg2rad(34.5)), 1.])
SIZE = 2048
GRID = np.r_[0., np.geomspace(1.e-11, 4., SIZE)]
MAG = np.arange(30, 101) / 10


def index(x):
    """Nearest positive log-grid point, reserving index zero for zero age."""
    if x.min() < 0. or x.max() > GRID[-1]:
        raise ValueError("Off training grid")
    j = np.log(np.maximum(x, GRID[1])/GRID[1])/np.log(GRID[-1]/GRID[1])
    return np.where(x == 0, 0, 1+np.rint(j*(SIZE-1))).astype(np.int32)


def network(bias, seed):
    layers = nn.ModuleList()
    for n, m in zip([1]+[32]*5, [32]*5+[1]):
        layer = nn.Linear(n, m, bias=bias)
        g = torch.Generator().manual_seed(seed)
        nn.init.xavier_uniform_(layer.weight, generator=g)
        layer.weight.data.abs_()
        if bias:
            nn.init.zeros_(layer.bias)
        layers.append(layer)
    return layers


def kernel(layers, x):
    """Value and derivative of the monotone CDF with respect to input."""
    y = x[:, None]
    slope = torch.ones_like(y)
    for layer in layers:
        y = torch.tanh(layer(y))
        slope = layer(slope)*(1.-y*y)
    return y.flatten(), slope.flatten()


def productivity(layers, m):
    y = m[:, None]
    for layer in layers[:-1]:
        y = torch.tanh(layer(y))
    return nn.functional.softplus(layers[-1](y)).flatten()


class Kernels(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.time = network(False, seed)
        self.space = network(False, seed)
        self.mark = network(True, seed)

    def tables(self, norm):
        t, r, m = norm
        grid = torch.tensor(GRID, dtype=torch.float32)
        cdf, dt = kernel(self.time, grid)
        _, dr = kernel(self.space, grid)
        kappa = productivity(self.mark, torch.tensor(MAG/m, dtype=torch.float32))
        return dt/t, dr/(r*2*np.pi*(grid*r).clamp_min(.025)), kappa, cdf

    @torch.no_grad()
    def project(self):
        for layer in (*self.time, *self.space, *self.mark):
            layer.weight.clamp_(min=0.)


def pairs(t, xy, i, j):
    ids = np.arange(i, j)[:, None] + np.arange(-HISTORY, 0)
    dt = t[i:j, None] - t[ids]
    d = xy[i:j, None] - xy[ids]
    return ids, dt, np.hypot(d[..., 0], d[..., 1])


def design(panel):
    t = panel["t"]
    a, b, c = np.searchsorted(t, panel["split"])
    if [a, b, c] != [1272, 8970, 12426] or (np.diff(t[:c]) <= 0).any():
        raise ValueError("Unexpected chronology")
    t = t[:c]
    xy = panel["xy"][:c]*KM
    m = panel["m"][:c]
    max_t = (t[a:b]-t[a-HISTORY:b-HISTORY]).max()
    max_r = max(pairs(t, xy, i, min(i+256, b))[2].max() for i in range(a, b, 256))
    norm = float(max_t), float(max_r), float(m[:b-1].max())
    area = np.prod(np.diff(panel["bounds"], axis=0)*KM)
    rows = np.empty((c-a, 3, HISTORY), np.int32)
    for i in range(a, c, 256):
        j = min(i+256, c)
        ids, dt, dist = pairs(t, xy, i, j)
        rows[i-a:j-a, 0] = index(dt/max_t)
        rows[i-a:j-a, 1] = index(np.maximum(dist, .025)/max_r)
        rows[i-a:j-a, 2] = np.rint(m[ids]*10).astype(np.int32)-30
    if rows[:, 2].min() < 0 or rows[:, 2].max() >= len(MAG):
        raise ValueError("Unexpected training magnitude")
    return norm, float(area), torch.from_numpy(rows), [
        exposure(t, m, i, j, max_t, a) for i, j in [(a, b), (b, c)]]


def exposure(t, m, i, j, max_t, a):
    # Sum the per-event compensators by source instead of by target.
    # Each source is active only up to the arrival of its 1142nd successor.
    source = np.arange(i-HISTORY, j-1)
    left = np.maximum(t[i-1], t[source])
    right = t[np.minimum(source+HISTORY, j-1)]
    x = np.stack([index((right-t[source])/max_t), index((left-t[source])/max_t),
                  np.rint(10*m[source]).astype(np.int32)-30])
    return i-a, j-a, float(t[j-1]-t[i-1]), torch.from_numpy(x).long()


def trigger(table, rows):
    dt, dr, kappa, _ = table
    u, v, w = rows.unbind(1)
    return (dt[u]*dr[v]*kappa[w]).sum(1)


def penalty(table, panel):
    i, j, _, x = panel
    high, low, m = x.unbind()
    _, _, kappa, cdf = table
    return ((cdf[high]-cdf[low])*kappa[m]).sum()/(j-i)


def seed_fit(seed, design, epochs=60):
    torch.manual_seed(seed)
    norm, area, rows, (fit, val) = design
    model = Kernels(seed)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    _, n, days, _ = fit
    mu = n/(days*area)
    trace = []
    best = None
    for epoch in range(1, epochs+1):
        for ids in torch.randperm(n).split(128):
            opt.zero_grad(set_to_none=True)
            tab = model.tables(norm)
            value = trigger(tab, rows.index_select(0, ids))
            # Exact grid compensator on every step with a minibatch event term.
            loss = penalty(tab, fit)-torch.log(mu+value).mean()
            loss.backward()
            opt.step()
            model.project()
        with torch.no_grad():
            tab = model.tables(norm)
            intensity = torch.cat([trigger(tab, x) for x in rows.split(256)]).double()
            mu = max(float((mu/(mu+intensity[:n])).sum())/(area*days), 1e-9)
            def criterion(part):
                i, j, duration, _ = part
                return float(penalty(tab, part) + mu*area*duration/(j-i)
                             - torch.log(mu+intensity[i:j]).mean())
            train_loss, val_loss = criterion(fit), criterion(val)
            if not np.isfinite([train_loss, val_loss, mu]).all():
                raise ValueError("Invalid loss")
            trace.append([epoch, train_loss, val_loss, mu])
            print(seed, epoch, train_loss, val_loss, mu, flush=True)
            if best is None or val_loss < best["loss"]:
                weights = {k:v.tolist() for k, v in model.state_dict().items()}
                best = dict(seed=seed, epoch=epoch, loss=val_loss, mu=mu,
                            norm=norm, weights=weights)
            elif epoch-best["epoch"] >= 20:
                break
    return best, trace


def train(path, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(path) as panel:
        arrays = design(panel)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    records = []
    for seed in (1, 2, 3):
        fit, trace = seed_fit(seed, arrays)
        out = folder/f"seed{seed}.json"
        out.write_text(json.dumps(fit, separators=(",", ":"))+"\n")
        records.append(dict(seed=seed, epoch=fit["epoch"], loss=fit["loss"],
                            sha256=hashlib.sha256(out.read_bytes()).hexdigest(), trace=trace))
    selected = min(records, key=lambda r:r["loss"])["seed"]
    (folder/"training.json").write_text(json.dumps(
        dict(selected=selected, torch=torch.__version__, records=records), indent=2)+"\n")
    print("Selected", selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    train(args.panel, args.folder)
